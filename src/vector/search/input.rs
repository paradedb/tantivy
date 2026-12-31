use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::index::{SegmentId, SegmentReader};
use crate::query::Weight;
use crate::schema::Field;
use crate::vector::filter::{DocFilter, FilterMatches};
use crate::vector::router::candidate::RankedCluster;
use crate::vector::search::segment::plan::{located_cap, PlanReport, ScanInput};
use crate::vector::search::source::controller::{SharedVectorWork, WorkBudget, WorkUnits};
use crate::vector::telemetry::{measure, StageTotals};
use crate::vector::{ProbeParams, VectorFilterStrategy};
use crate::{DocId, Result, SegmentOrdinal, TantivyError};

/// A segment handle shared by preparation, routing and scanning.
/// Construct from `(ordinal, &reader)`, then pass it to the builder's `prepare` method.
/// Preparation attaches scan state and omits segments with no work.
#[derive(Clone)]
pub struct VectorSegment {
    /// Ordinal in the caller's segment snapshot; never renumber after filtering.
    pub ordinal: SegmentOrdinal,
    /// Segment to search.
    pub reader: SegmentReader,
    /// Coarse partition centroid in the indexed vector field's coordinate space.
    pub partition_centroid: Option<Arc<[f32]>>,
    pub(crate) scan: Option<ScanInput>,
    pub(crate) rejected_docs: Option<Arc<[DocId]>>,
}

impl From<(SegmentOrdinal, &SegmentReader)> for VectorSegment {
    fn from((ordinal, reader): (SegmentOrdinal, &SegmentReader)) -> Self {
        Self {
            ordinal,
            reader: reader.clone(),
            partition_centroid: None,
            scan: None,
            rejected_docs: None,
        }
    }
}

/// A cluster address within the segment snapshot used to prepare the search.
pub type ClusterRef = (SegmentOrdinal, u32);

/// Query-wide work accounting, independent of the serialized routing candidates.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct VectorSearchBudget {
    pub(crate) clusters: usize,
    /// Rows across the snapshot's clusters, a replicated segment's second copies included.
    pub(crate) rows: usize,
    pub(crate) work: WorkBudget,
}

impl VectorSearchBudget {
    /// Resolves the global ceiling and minimum once over the complete search snapshot.
    pub fn for_segments(
        field: Field,
        params: &ProbeParams,
        segments: &[VectorSegment],
    ) -> Result<Self> {
        let mut clusters = 0;
        let mut rows = 0;
        for segment in segments {
            let vectors = segment.reader.vector_index(field)?;
            if let Some(index) = vectors.index() {
                clusters += index.num_clusters();
                rows += index.num_rows();
            }
        }
        let (total, n_avg, x) = params.resolved_work_budget(clusters, rows)?;
        Ok(Self {
            clusters,
            rows,
            work: WorkBudget {
                total: WorkUnits::new(total),
                per_cluster: WorkUnits::new(x),
                per_row: WorkUnits::new(if n_avg > 0.0 { (1.0 - x) / n_avg } else { 0.0 }),
            },
        })
    }
}

impl VectorSegment {
    pub(crate) fn rejected_docs(&self) -> &[DocId] {
        self.rejected_docs.as_deref().unwrap_or_default()
    }

    pub(crate) fn routed(&self) -> bool {
        matches!(self.scan, Some(ScanInput::Routed { .. }))
    }
}

/// Evaluated filters and resolved budgets. Empty segments are absent from the work list.
/// Keep this state on the worker that evaluated the filters; routing candidates and budgets
/// can cross processes. It is scoped to one field, filter, top-k window and segment snapshot.
#[derive(Clone)]
pub struct PreparedVectorSearch {
    pub(crate) field: Field,
    pub(crate) filter_strategy: VectorFilterStrategy,
    pub(crate) top_n: usize,
    pub(crate) budget: VectorSearchBudget,
    /// Rows across the prepared segments' clusters, a replicated segment's second copies included.
    pub(crate) rows: usize,
    pub(crate) segments: Vec<VectorSegment>,
    pub(crate) scope: HashMap<SegmentOrdinal, (SegmentId, usize, StageTotals)>,
}

impl PreparedVectorSearch {
    pub(crate) fn prepare(
        field: Field,
        top_n: usize,
        params: &ProbeParams,
        weight: &dyn Weight,
        segments: &[VectorSegment],
        budget: VectorSearchBudget,
        mut on_segment: impl FnMut(SegmentOrdinal),
    ) -> Result<Self> {
        let filter_strategy = params.filter_strategy()?;
        let mut prepared = Self {
            field,
            filter_strategy,
            top_n,
            budget,
            rows: 0,
            segments: Vec::new(),
            scope: HashMap::new(),
        };
        for segment in segments {
            if prepared.scope.contains_key(&segment.ordinal) {
                return Err(TantivyError::InvalidArgument(
                    "duplicate vector segment ordinal".into(),
                ));
            }
            let (result, totals) = measure(|| -> Result<_> {
                let vectors = segment.reader.vector_index(field)?;
                let max_doc = segment.reader.max_doc();
                let (scan, cap) = if let Some(index) = vectors.index() {
                    prepared.rows += index.num_rows();
                    if top_n == 0 || max_doc == 0 || index.num_clusters() == 0 {
                        (None, 0)
                    } else {
                        let work = WorkBudget {
                            total: budget.work.total
                                * (index.num_clusters() as f64 / budget.clusters.max(1) as f64),
                            ..budget.work
                        };
                        let x = work.per_cluster.get();
                        let n_avg = (1.0 - x) / work.per_row.get();
                        let cap = located_cap(params.located, max_doc, work.total.get(), n_avg, x);
                        let report = PlanReport {
                            segment_rows: index.num_rows(),
                            segment_clusters: index.num_clusters(),
                            planned_clusters: 0,
                            located_cap: cap,
                        };
                        let source = filter_strategy.prepare_segment(
                            weight,
                            &segment.reader,
                            &vectors,
                            cap,
                        )?;
                        let scan = match source {
                            FilterMatches::Routed(filter) if !filter.is_empty() => {
                                Some(ScanInput::Routed {
                                    filter,
                                    budget: work,
                                    report,
                                })
                            }
                            FilterMatches::Located(docs) if !docs.is_empty() => {
                                Some(ScanInput::Located {
                                    docs,
                                    budget: work,
                                    report,
                                })
                            }
                            _ => None,
                        };
                        (scan, cap)
                    }
                } else if top_n == 0 || max_doc == 0 {
                    (None, 0)
                } else {
                    let FilterMatches::Routed(filter) =
                        filter_strategy.prepare_segment(weight, &segment.reader, &vectors, 0)?
                    else {
                        unreachable!()
                    };
                    (
                        (!filter.is_empty()).then_some(ScanInput::Flat { filter }),
                        0,
                    )
                };
                Ok((scan, cap))
            });
            on_segment(segment.ordinal);
            let (scan, cap) = result?;
            prepared
                .scope
                .insert(segment.ordinal, (segment.reader.segment_id(), cap, totals));
            if let Some(scan) = scan {
                let mut segment = segment.clone();
                segment.scan = Some(scan);
                prepared.segments.push(segment);
            }
        }
        Ok(prepared)
    }

    /// Nonempty segments, including located and flat scans.
    pub fn segments(&self) -> &[VectorSegment] {
        &self.segments
    }

    /// Only the segments that require centroid ranking.
    pub fn routing_segments(&self) -> Vec<VectorSegment> {
        self.segments
            .iter()
            .filter(|s| s.routed())
            .cloned()
            .collect()
    }

    /// Global accounting to use when ranking or preparing other workers' assignments.
    pub fn budget(&self) -> VectorSearchBudget {
        self.budget
    }

    /// Observed selectivity across the segments that require routing.
    pub fn match_fraction(&self) -> f64 {
        if let Some(estimate) = self.filter_strategy.routing_selectivity() {
            return estimate;
        }
        let mut matched = 0.0;
        let mut docs = 0u64;
        for segment in &self.segments {
            if let Some(ScanInput::Routed { filter, .. }) = &segment.scan {
                matched += filter.match_fraction(segment.reader.max_doc())
                    * f64::from(segment.reader.max_doc());
                docs += u64::from(segment.reader.max_doc());
            }
        }
        matched / docs.max(1) as f64
    }

    /// Attaches this worker's ordered candidates. Routed segments with no candidates are
    /// omitted unless Late may expand their routing; located and flat scans need no candidates.
    /// Candidate ordinals must use the original prepared snapshot, and each cluster may occur
    /// only once. Independent workers must supply the same work counter; `None` scans one global
    /// order in this process.
    pub fn with_candidates(
        mut self,
        candidates: Vec<RankedCluster>,
        shared_work: Option<Arc<dyn SharedVectorWork>>,
    ) -> Result<VectorScanInputs> {
        let cluster_counts: HashMap<_, _> = self
            .segments
            .iter()
            .filter_map(|s| match &s.scan {
                Some(ScanInput::Routed { report, .. }) => {
                    Some((s.ordinal, report.segment_clusters))
                }
                _ => None,
            })
            .collect();
        let mut seen = HashSet::new();
        let mut routed = HashMap::<_, usize>::new();
        for candidate in &candidates {
            let (ordinal, cluster) = candidate.node;
            let clusters = cluster_counts.get(&ordinal).ok_or_else(|| {
                TantivyError::InvalidArgument(
                    "candidate belongs to a segment that was not prepared for routing".into(),
                )
            })?;
            if cluster as usize >= *clusters || !seen.insert(candidate.node) {
                return Err(TantivyError::InvalidArgument(
                    "invalid or duplicate routing cluster".into(),
                ));
            }
            *routed.entry(ordinal).or_default() += 1;
        }
        // A routed segment the ranking gave no cluster has nothing to scan; its plan still reports.
        let unplanned = self
            .segments
            .iter()
            .filter(|s| !routed.contains_key(&s.ordinal))
            .filter_map(|s| match &s.scan {
                Some(ScanInput::Routed { report, .. }) => Some((s.ordinal, *report)),
                _ => None,
            })
            .collect();
        self.segments
            .retain(|s| !s.routed() || routed.contains_key(&s.ordinal) || matches!(&s.scan, Some(ScanInput::Routed { filter, .. }) if matches!(filter, DocFilter::Shortlist)));
        for segment in &mut self.segments {
            if let Some(ScanInput::Routed { budget, report, .. }) = &mut segment.scan {
                report.planned_clusters = routed.get(&segment.ordinal).copied().unwrap_or_default();
                if shared_work.is_some() {
                    budget.total = self.budget.work.total;
                }
            }
        }
        let widen_rank_start = candidates.iter().map(|c| c.rank).max().map_or_else(
            || self.budget.clusters.min(u32::MAX as usize) as u32,
            |rank| rank.saturating_add(1),
        );
        Ok(VectorScanInputs {
            prepared: self,
            candidates,
            unplanned,
            routing_stats: HashMap::new(),
            shared_work,
            widen_rank_start,
        })
    }
}

/// Complete scan work: evaluated filters, budgets and an explicit ranked candidate list.
/// Construct with [`PreparedVectorSearch::with_candidates`]. There is no implicit routing.
#[derive(Clone)]
pub struct VectorScanInputs {
    pub(crate) prepared: PreparedVectorSearch,
    pub(crate) candidates: Vec<RankedCluster>,
    /// Plans of the routed segments that received no candidate.
    pub(crate) unplanned: HashMap<SegmentOrdinal, PlanReport>,
    pub(crate) routing_stats: HashMap<SegmentOrdinal, crate::vector::VectorRoutingStats>,
    pub(crate) shared_work: Option<Arc<dyn SharedVectorWork>>,
    pub(crate) widen_rank_start: u32,
}

impl VectorScanInputs {
    /// Attaches optional producer telemetry separately from the candidate payload.
    pub fn with_routing_statistics(
        mut self,
        stats: Vec<crate::vector::VectorRoutingStats>,
    ) -> Self {
        self.routing_stats = stats.into_iter().map(|s| (s.segment_ordinal, s)).collect();
        self
    }

    /// Sets the starting global rank for local shortlist widening when this worker received only a
    /// subset of the query's globally routed candidates.
    pub fn with_widen_rank_start(mut self, rank: u32) -> Self {
        let floor = self
            .candidates
            .iter()
            .map(|c| c.rank)
            .max()
            .map_or(0, |r| r.saturating_add(1));
        self.widen_rank_start = rank.max(floor);
        self
    }

    /// Segments with executable work, retaining their original ordinals.
    pub fn segments(&self) -> &[VectorSegment] {
        self.prepared.segments()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collector::{Collector, TopDocs};
    use crate::schema::Metric;
    use crate::vector::test_support::{DocsWeight, FixtureSpec};
    use crate::vector::{LocatedPath, TopClustersBySimilarityCollector};

    #[test]
    fn shared_work_uses_unused_budget_with_skewed_filters() -> Result<()> {
        let fixtures = [true, false]
            .map(|dense| {
                FixtureSpec::clustered(Metric::L2, 32, 32, 4096)
                    .label("matches", |i| dense && i % 2 == 0)
                    .build()
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let searchers = fixtures
            .iter()
            .map(|f| f.index.reader().map(|r| r.searcher()))
            .collect::<Result<Vec<_>>>()?;
        let segments = searchers
            .iter()
            .enumerate()
            .map(|(i, s)| VectorSegment::from((i as u32, s.segment_reader(0))))
            .collect::<Vec<_>>();
        let field = fixtures[0].field;
        let filter = fixtures[0].filter("matches");
        let weight = fixtures[0].weight(&filter)?;
        for max_probe in [20, 30, 40, 64] {
            let params = ProbeParams {
                max_probe,
                located: LocatedPath::Off,
                ..Default::default()
            };
            let query = vec![0.0f32; 32];
            let builder = TopDocs::with_limit(10)
                .order_by_similarity(field, query.clone())
                .with_probe_params(params.clone());
            let budget = VectorSearchBudget::for_segments(field, &params, &segments)?;
            let prepared = builder.prepare(weight.as_ref(), &segments, budget, |_| {})?;
            let router = TopClustersBySimilarityCollector::new(field, query, params, 0.25)?
                .with_budget(budget);
            let candidates = router.collect_segments(&segments, |_| {})?;
            let work: Arc<dyn SharedVectorWork> =
                Arc::new(crate::vector::AtomicVectorWork::default());
            let routed = prepared.routing_segments();
            assert_eq!(candidates.len(), 64);
            let candidates = candidates
                .into_iter()
                .filter(|c| routed.iter().any(|s| s.ordinal == c.node.0))
                .collect();
            let collector =
                builder.build(prepared.with_candidates(candidates, Some(work.clone()))?);
            let fruit = collector.merge_fruits(collector.collect_segments(
                weight.as_ref(),
                &segments,
                |_| {},
            )?)?;
            assert_eq!(
                fruit
                    .stats
                    .iter()
                    .map(|s| s.candidates_scored)
                    .sum::<usize>(),
                2048
            );
            assert!(
                (work.charged() - fruit.stats.iter().map(|s| s.work_charged).sum::<f64>()).abs()
                    < 1e-5
            );
            assert!(work.charged() < max_probe as f64);
            assert!(fruit
                .stats
                .iter()
                .all(|s| s.termination != crate::vector::ProbeTermination::Ceiling));
        }
        Ok(())
    }

    #[test]
    fn empty_and_located_segments_need_no_candidates() -> Result<()> {
        let fixture = FixtureSpec::clustered(Metric::L2, 32, 8, 384)
            .segments(3)
            .label("few", |i| i % 128 < 2)
            .paged()
            .build()?;
        let searcher = fixture.index.reader()?.searcher();
        let segments = searcher
            .segment_readers()
            .iter()
            .enumerate()
            .map(|(i, reader)| VectorSegment::from((i as u32, reader)))
            .collect::<Vec<_>>();
        for segment in &segments {
            segment.reader.vector_index(fixture.field)?;
        }
        for (label, empty) in [("absent", true), ("few", false)] {
            let filter = fixture.filter(label);
            let weight = fixture.weight(&filter)?;
            let query = vec![0.0f32; 32];
            let builder = TopDocs::with_limit(5).order_by_similarity(fixture.field, query.clone());
            let budget = VectorSearchBudget::for_segments(
                fixture.field,
                &ProbeParams::default(),
                &segments,
            )?;
            fixture.clear_reads();
            let prepared = builder.prepare(weight.as_ref(), &segments, budget, |_| {})?;
            assert!(prepared.routing_segments().is_empty());
            assert_eq!(prepared.segments().is_empty(), empty);
            assert!(fixture.centroid_reads().is_empty());
            let inputs = prepared.with_candidates(Vec::new(), None)?;
            let active = inputs.segments();
            assert_eq!(active.is_empty(), empty);
            let active = active.iter().map(|s| s.ordinal).collect::<Vec<_>>();
            let collector = builder.build(inputs);
            let readers = segments
                .iter()
                .filter(|s| active.contains(&s.ordinal))
                .cloned()
                .collect::<Vec<_>>();
            let fruit = collector.merge_fruits(collector.collect_segments(
                weight.as_ref(),
                &readers,
                |_| {},
            )?)?;
            if empty {
                assert!(fixture.reads().is_empty());
            }
            assert_eq!(fruit.results, fixture.oracle(&filter, &query, 5)?);
            assert!(fruit.stats.iter().all(|s| s.planned_clusters == 0));
        }
        Ok(())
    }

    #[test]
    fn distributed_budget_decides_bypass_before_routing() -> Result<()> {
        let fixture = FixtureSpec::clustered(Metric::L2, 32, 8, 256)
            .segments(2)
            .build()?;
        let searcher = fixture.index.reader()?.searcher();
        let segments = searcher
            .segment_readers()
            .iter()
            .enumerate()
            .map(|(i, reader)| VectorSegment::from((i as u32, reader)))
            .collect::<Vec<_>>();
        let params = ProbeParams {
            max_probe: 2,
            ..Default::default()
        };
        let builder = TopDocs::with_limit(5)
            .order_by_similarity(fixture.field, vec![0.0f32; 32])
            .with_probe_params(params.clone());
        let segment = &segments[0];
        let local_budget = VectorSearchBudget::for_segments(
            fixture.field,
            &params,
            std::slice::from_ref(segment),
        )?;
        let cap =
            (local_budget.work.total.get() / local_budget.work.per_row.get()).floor() as usize;
        let weight = DocsWeight {
            max_doc: segment.reader.max_doc(),
            docs: (0..cap as u32).collect(),
        };
        let local =
            builder.prepare(&weight, std::slice::from_ref(segment), local_budget, |_| {})?;
        assert!(local.routing_segments().is_empty());
        let budget = VectorSearchBudget::for_segments(fixture.field, &params, &segments)?;
        let distributed =
            builder.prepare(&weight, std::slice::from_ref(segment), budget, |_| {})?;
        assert_eq!(distributed.routing_segments().len(), 1);
        let Some(ScanInput::Routed {
            filter: DocFilter::Docs(matches),
            ..
        }) = &distributed.segments[0].scan
        else {
            panic!("routed filter")
        };
        assert_eq!(matches.len(), cap);
        Ok(())
    }

    #[test]
    fn candidate_addresses_and_snapshot_are_validated() -> Result<()> {
        let fixture = FixtureSpec::clustered(Metric::L2, 32, 8, 128).build()?;
        let searcher = fixture.index.reader()?.searcher();
        let segments = [VectorSegment::from((7, searcher.segment_reader(0)))];
        let params = ProbeParams {
            located: LocatedPath::Off,
            ..Default::default()
        };
        let query = vec![0.0f32; 32];
        let builder = TopDocs::with_limit(5)
            .order_by_similarity(fixture.field, query.clone())
            .with_probe_params(params.clone());
        let weight = fixture.all()?;
        let budget = VectorSearchBudget::for_segments(fixture.field, &params, &segments)?;
        let prepared = builder.prepare(weight.as_ref(), &segments, budget, |_| {})?;
        let router = TopClustersBySimilarityCollector::new(fixture.field, query, params, 1.0)?;
        let candidates = router.collect_segments(&prepared.routing_segments(), |_| {})?;
        assert!(candidates.iter().all(|c| c.node.0 == 7));
        let mut invalid = candidates.clone();
        invalid[0].node.0 = 0;
        assert!(prepared.clone().with_candidates(invalid, None).is_err());
        let mut invalid = candidates.clone();
        invalid[0].node.1 = u32::MAX;
        assert!(prepared.clone().with_candidates(invalid, None).is_err());
        let mut invalid = candidates.clone();
        invalid.push(candidates[0]);
        assert!(prepared.clone().with_candidates(invalid, None).is_err());
        assert!(prepared
            .clone()
            .with_candidates(Vec::new(), None)?
            .segments()
            .is_empty());
        let collector = builder.build(prepared.with_candidates(candidates, None)?);
        assert!(collector
            .collect_segment(weight.as_ref(), 0, &segments[0].reader)
            .is_err());
        let other = FixtureSpec::clustered(Metric::L2, 32, 8, 256)
            .segments(2)
            .build()?;
        let other_searcher = other.index.reader()?.searcher();
        let other_segment = other_searcher
            .segment_readers()
            .iter()
            .find(|s| s.segment_id() != segments[0].reader.segment_id())
            .unwrap();
        assert!(collector
            .collect_segment(weight.as_ref(), 7, other_segment)
            .is_err());
        let fruit = collector.collect_segment(weight.as_ref(), 7, &segments[0].reader)?;
        assert_eq!(collector.merge_fruits(vec![fruit])?.results.len(), 5);
        Ok(())
    }

    #[test]
    fn shared_work_preserves_serial_clusters_in_any_segment_order() -> Result<()> {
        let fixture = FixtureSpec::clustered(Metric::L2, 32, 16, 2048)
            .segments(2)
            .label("matches", |i| i % 4 == 0)
            .build()?;
        let searcher = fixture.index.reader()?.searcher();
        let segments: Vec<_> = searcher
            .segment_readers()
            .iter()
            .enumerate()
            .map(|(i, reader)| VectorSegment::from((i as u32, reader)))
            .collect();
        let filter = fixture.filter("matches");
        let weight = fixture.weight(&filter)?;
        let query = vec![0.0f32; 32];
        let params = ProbeParams {
            max_probe: 6,
            located: LocatedPath::Off,
            adaptive_probing: None,
            ..Default::default()
        };
        let builder = TopDocs::with_limit(10)
            .order_by_similarity(fixture.field, query.clone())
            .with_probe_params(params.clone());
        let budget = VectorSearchBudget::for_segments(fixture.field, &params, &segments)?;
        let prepared = builder.prepare(weight.as_ref(), &segments, budget, |_| {})?;
        let router = TopClustersBySimilarityCollector::new(
            fixture.field,
            query.clone(),
            params.clone(),
            prepared.match_fraction(),
        )?
        .with_budget(budget)
        .without_candidate_limit();
        let candidates = router.collect_segments(&prepared.routing_segments(), |_| {})?;
        let serial_collector = builder
            .clone()
            .build(prepared.clone().with_candidates(candidates.clone(), None)?);
        let serial = serial_collector.merge_fruits(serial_collector.collect_segments(
            weight.as_ref(),
            &segments,
            |_| {},
        )?)?;
        let serial_opened =
            |ord: usize| serial.stats[ord].postings_row + serial.stats[ord].postings_skipped;
        assert!(serial_opened(0) > 0 && serial_opened(1) > 0);

        for order in [[0usize, 1], [1, 0]] {
            let work: Arc<dyn SharedVectorWork> =
                Arc::new(crate::vector::AtomicVectorWork::default());
            let mut fruits = Vec::new();
            for &ord in &order {
                let seg = &segments[ord];
                let seg_prepared =
                    builder.prepare(weight.as_ref(), std::slice::from_ref(seg), budget, |_| {})?;
                let seg_candidates = candidates
                    .iter()
                    .filter(|c| c.node.0 == seg.ordinal)
                    .copied()
                    .collect();
                let seg_collector = builder
                    .clone()
                    .build(seg_prepared.with_candidates(seg_candidates, Some(work.clone()))?);
                fruits.push(seg_collector.collect_segment(
                    weight.as_ref(),
                    seg.ordinal,
                    &seg.reader,
                )?);
            }
            let distributed = serial_collector.merge_fruits(fruits)?;
            for ord in 0..2 {
                let parallel_opened =
                    distributed.stats[ord].postings_row + distributed.stats[ord].postings_skipped;
                assert!(
                    parallel_opened >= serial_opened(ord),
                    "order={order:?} seg={ord}: parallel opened {parallel_opened} < serial {}",
                    serial_opened(ord)
                );
            }
            assert_eq!(distributed.results.len(), serial.results.len());
            for (p, s) in distributed.results.iter().zip(serial.results.iter()) {
                assert!(
                    p.0 >= s.0,
                    "order={order:?}: distributed {p:?} worse than serial {s:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn shortlist_widening_starts_after_last_global_rank() -> Result<()> {
        let fixture = FixtureSpec::clustered(Metric::L2, 64, 16, 1024)
            .segments(2)
            .schedule(&[1])
            .label("matches", |i| i % 20 == 0)
            .build()?;
        let searcher = fixture.index.reader()?.searcher();
        let segments: Vec<_> = searcher
            .segment_readers()
            .iter()
            .enumerate()
            .map(|(ord, reader)| VectorSegment::from((ord as u32, reader)))
            .collect();
        let filter = fixture.filter("matches");
        let weight = fixture.weight(&filter)?;
        let mut query = vec![0.0; 64];
        query[0] = 1.0;
        let params = ProbeParams {
            max_probe: 4,
            located: LocatedPath::Off,
            filter_strategy: Some(VectorFilterStrategy::Post {
                stage: crate::vector::PostFilterStage::AfterQuantizedScoring,
                estimated_selectivity: 0.05,
            }),
            ..Default::default()
        };
        let builder = TopDocs::with_limit(50)
            .order_by_similarity(fixture.field, query.clone())
            .with_probe_params(params.clone());
        let budget = VectorSearchBudget::for_segments(fixture.field, &params, &segments)?;
        let seg0_router = TopClustersBySimilarityCollector::new(
            fixture.field,
            query.clone(),
            params.clone(),
            1.0,
        )?
        .with_budget(budget);
        let seg0_ranked = seg0_router.collect_segments(&segments[..1], |_| {})?;
        let seg1_router =
            TopClustersBySimilarityCollector::new(fixture.field, query.clone(), params, 1.0)?
                .with_budget(budget);
        let seg1_ranked = seg1_router.collect_segments(&segments[1..], |_| {})?;
        assert!(seg0_ranked.len() >= 4 && !seg1_ranked.is_empty());

        let cases: [(&str, Vec<RankedCluster>, usize); 2] = [
            (
                "empty_segment_widens",
                seg0_ranked[..4]
                    .iter()
                    .enumerate()
                    .map(|(rank, c)| RankedCluster {
                        rank: rank as u32,
                        ..*c
                    })
                    .collect(),
                4,
            ),
            (
                "partial_segment_widens",
                std::iter::once(RankedCluster {
                    rank: 0,
                    ..seg1_ranked[0]
                })
                .chain(
                    seg0_ranked[..3]
                        .iter()
                        .enumerate()
                        .map(|(i, c)| RankedCluster {
                            rank: (i + 1) as u32,
                            ..*c
                        }),
                )
                .collect(),
                3,
            ),
        ];

        for (name, candidates, expected_seg0_opened) in cases {
            let global_next_rank = candidates
                .iter()
                .map(|c| c.rank)
                .max()
                .map_or(0, |r| r.saturating_add(1));

            let prepared = builder.prepare(weight.as_ref(), &segments, budget, |_| {})?;
            let work: Arc<dyn SharedVectorWork> =
                Arc::new(crate::vector::AtomicVectorWork::default());
            let collector = builder.clone().build(
                prepared
                    .clone()
                    .with_candidates(candidates.clone(), Some(work))?,
            );
            let seg1_fruit = collector.merge_fruits(vec![collector.collect_segment(
                weight.as_ref(),
                segments[1].ordinal,
                &segments[1].reader,
            )?])?;
            let seg0_fruit = collector.merge_fruits(vec![collector.collect_segment(
                weight.as_ref(),
                segments[0].ordinal,
                &segments[0].reader,
            )?])?;
            assert!(
                seg1_fruit.stats[0].postings_row > 0,
                "{name}: seg1 should have widened"
            );
            assert_eq!(
                seg0_fruit.stats[0].postings_row, expected_seg0_opened,
                "{name}: shared inputs seg1 widening starved seg0"
            );

            if name == "empty_segment_widens" {
                let work: Arc<dyn SharedVectorWork> =
                    Arc::new(crate::vector::AtomicVectorWork::default());
                let collector = builder
                    .clone()
                    .build(prepared.with_candidates(candidates.clone(), Some(work))?);
                let seg0_fruit = collector.merge_fruits(vec![collector.collect_segment(
                    weight.as_ref(),
                    segments[0].ordinal,
                    &segments[0].reader,
                )?])?;
                let seg1_fruit = collector.merge_fruits(vec![collector.collect_segment(
                    weight.as_ref(),
                    segments[1].ordinal,
                    &segments[1].reader,
                )?])?;
                assert_eq!(seg0_fruit.stats[0].postings_row, expected_seg0_opened);
                assert_eq!(
                    seg1_fruit.stats[0].postings_row, 0,
                    "{name}: seg1 should not widen after global ranks exhausted budget"
                );
            }

            for explicit_start in [Some(global_next_rank), None] {
                if explicit_start.is_none() && name != "empty_segment_widens" {
                    continue;
                }
                let work: Arc<dyn SharedVectorWork> =
                    Arc::new(crate::vector::AtomicVectorWork::default());
                let mut per_seg = Vec::new();
                for ord in [1usize, 0] {
                    let seg = &segments[ord];
                    let seg_prepared = builder.prepare(
                        weight.as_ref(),
                        std::slice::from_ref(seg),
                        budget,
                        |_| {},
                    )?;
                    let seg_candidates: Vec<_> = candidates
                        .iter()
                        .filter(|c| c.node.0 == seg.ordinal)
                        .copied()
                        .collect();
                    let mut inputs =
                        seg_prepared.with_candidates(seg_candidates, Some(work.clone()))?;
                    if let Some(start) = explicit_start {
                        inputs = inputs.with_widen_rank_start(start);
                    }
                    let seg_collector = builder.clone().build(inputs);
                    let fruit =
                        seg_collector.merge_fruits(vec![seg_collector.collect_segment(
                            weight.as_ref(),
                            seg.ordinal,
                            &seg.reader,
                        )?])?;
                    per_seg.push(fruit);
                }
                assert!(
                    per_seg[0].stats[0].postings_row > 0,
                    "{name} ({explicit_start:?}): seg1 should have widened"
                );
                assert_eq!(
                    per_seg[1].stats[0].postings_row, expected_seg0_opened,
                    "{name} ({explicit_start:?}): distributed seg1 widening starved seg0"
                );
            }
        }
        Ok(())
    }
}
