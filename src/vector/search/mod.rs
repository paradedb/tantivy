//! Per-segment vector search.
//!
//! A segment without a [`ClusterIndex`] iterates the filter doc by doc and scores every vector
//! exactly. An IVF segment is planned, then scanned over its cluster source.

pub(crate) mod cluster_source;
pub(crate) mod input;
pub(crate) mod interval;
pub(crate) mod prepared;
pub(crate) mod scan;
pub(crate) mod segment;
pub(crate) mod source;

use std::sync::{Arc, Mutex};

use crate::collector::sort_key::{Comparator, NaturalComparator};
use crate::collector::{
    AtomicSharedThreshold, SegmentSortKeyComputer, SharedThreshold, TopNComputer,
};
use crate::query::Weight;
use crate::schema::Field;
use crate::vector::filter::DocFilter;
use crate::vector::params::ProbeParams;
use crate::vector::router::global::GlobalRanking;
use crate::vector::router::{RouterIter, RoutingParams};
use crate::vector::search::input::VectorSegment;
use crate::vector::search::prepared::{QuantizedQueryCtx, ScoringQuery, VectorQuery};
use crate::vector::search::scan::bound::{ByGroup, GroupKey, PruningBound, TopK};
use crate::vector::search::scan::heap::{tie_break_key, GroupHits, TieBreakHits};
use crate::vector::search::scan::keys::{DistinctReport, GroupKeys, NoKeys, RowKeys};
#[cfg(test)]
use crate::vector::search::scan::plan::PlanOverride;
use crate::vector::search::scan::{ScanConfig, SegmentScan};
use crate::vector::search::segment::plan::ScanInput;
use crate::vector::search::source::controller::{
    extension, widened, SharedVectorWork, WorkUnits, DISTINCT_STRETCH_CAP,
};
use crate::vector::search::source::matches::MatchClusters;
use crate::vector::search::source::router::RouterClusters;
use crate::vector::search::source::SourceReport;
#[cfg(test)]
use crate::vector::stats::ProbeStats;
use crate::vector::stats::SegmentReport;
use crate::vector::storage::centroids::ClusterIndex;
use crate::vector::storage::reader::VectorIndexReader;
#[cfg(test)]
use crate::vector::telemetry::measure;
use crate::vector::telemetry::{enter_vector_stage, StageTotals};
#[cfg(test)]
use crate::vector::tie_break::NoTieBreak;
use crate::vector::{Candidate, RouterMetrics, VectorElement, VectorFilterStrategy, VectorStage};
use crate::{DocAddress, Result, Score, SegmentOrdinal, SegmentReader, TantivyError};

/// Per-segment vector search state: the segment's [`VectorIndexReader`] and the prepared query.
/// Build via [`SegmentSearcher::for_segment`].
pub(crate) struct SegmentSearcher<T: VectorElement> {
    reader: Arc<VectorIndexReader>,
    query: Arc<VectorQuery<T>>,
    /// `None` when the segment is not quantized or quantized scanning is off.
    quantized: Option<Arc<QuantizedQueryCtx>>,
    probe_params: ProbeParams,
    segment: VectorSegment,
    ranked: Vec<Candidate>,
    routing_metrics: RouterMetrics,
    pub(crate) shared_work: Option<Arc<dyn SharedVectorWork>>,
    /// Exact scores segments of this collector have finished. The scan seeds its TopK from them
    /// (partial k). `None` seeds nothing.
    pub(crate) collector_topk: Option<Arc<Mutex<TopK>>>,
    /// The column a distinct search keys its results by, with the finished segments' groups that
    /// seed its bound; `None` keeps one hit per row.
    distinct: Option<(Field, Arc<Mutex<TopK<ByGroup>>>)>,
    /// The threshold this scan publishes. Defaults to a process-local
    /// [`AtomicSharedThreshold`] until the collector installs its shared slot.
    pub(crate) shared_topk_threshold: Arc<dyn SharedThreshold<Score>>,
    #[cfg(test)]
    pub(crate) plan_override: Option<PlanOverride>,
    #[cfg(test)]
    pub(crate) admission_pruning_disabled: bool,
}

impl<T: VectorElement> SegmentSearcher<T> {
    // --- Construction ---

    /// Opens `field`'s vector reader for a prepared segment.
    pub(crate) fn for_segment(
        segment: VectorSegment,
        field: Field,
        query: Arc<VectorQuery<T>>,
        quantized: Option<Arc<QuantizedQueryCtx>>,
        probe_params: ProbeParams,
    ) -> crate::Result<Self> {
        if segment.scan.is_none() {
            return Err(TantivyError::InvalidArgument(
                "vector scan requires a prepared segment".into(),
            ));
        }
        Ok(Self {
            reader: segment.reader.vector_index(field)?,
            query,
            quantized,
            probe_params,
            segment,
            ranked: Vec::new(),
            routing_metrics: RouterMetrics::Exact { visited_count: 0 },
            collector_topk: None,
            distinct: None,
            shared_work: None,
            shared_topk_threshold: Arc::new(AtomicSharedThreshold::default()),
            #[cfg(test)]
            plan_override: None,
            #[cfg(test)]
            admission_pruning_disabled: false,
        })
    }

    /// Seeds the segment [`PruningBound`] from `collector_topk` and publishes through
    /// `shared_topk_threshold`.
    pub(crate) fn with_collector_topk(
        mut self,
        collector_topk: Arc<Mutex<TopK>>,
        shared_topk_threshold: Arc<dyn SharedThreshold<Score>>,
    ) -> Self {
        self.collector_topk = Some(collector_topk);
        self.shared_topk_threshold = shared_topk_threshold;
        self
    }

    /// Keeps one hit per value of `field`, seeding the bound from `collector_groups`.
    pub(crate) fn with_distinct(
        mut self,
        distinct: Option<(Field, Arc<Mutex<TopK<ByGroup>>>)>,
    ) -> Self {
        self.distinct = distinct;
        self
    }

    /// The key reader of a distinct search on this segment.
    pub(crate) fn group_keys(&self) -> Option<crate::Result<GroupKeys>> {
        self.distinct
            .as_ref()
            .map(|(field, _)| GroupKeys::open(&self.segment.reader, *field))
    }

    pub(crate) fn with_candidates(
        mut self,
        ranked: Vec<Candidate>,
        metrics: Option<RouterMetrics>,
    ) -> Self {
        self.ranked = ranked;
        self.routing_metrics = metrics.unwrap_or_else(|| {
            self.reader
                .index()
                .map_or(RouterMetrics::Exact { visited_count: 0 }, |index| {
                    index.opened_router().kind().empty_metrics()
                })
        });
        self
    }

    /// The query as this segment scores it.
    pub(crate) fn scoring_query(&self) -> ScoringQuery<'_, T> {
        ScoringQuery {
            query: &self.query,
            quantized: self.quantized.as_deref(),
        }
    }

    pub(crate) fn collect_filter_matches(&mut self, weight: &dyn Weight) -> Result<()> {
        if !self
            .probe_params
            .filter_strategy()?
            .filters_routed_clusters()
        {
            return Ok(());
        }
        if let Some(ScanInput::Routed { filter, .. }) = &mut self.segment.scan {
            if let Some(matches) = self
                .probe_params
                .filter_strategy()?
                .filter_routed_clusters(
                    weight,
                    &self.segment.reader,
                    &self.reader,
                    self.ranked.iter().copied(),
                )?
            {
                *filter = matches;
            }
        }
        Ok(())
    }

    pub(crate) fn late_filter<'a>(
        &'a self,
        weight: &'a dyn Weight,
    ) -> Option<(&'a dyn Weight, &'a SegmentReader, VectorFilterStrategy)> {
        if matches!(
            &self.segment.scan,
            Some(ScanInput::Routed {
                filter: DocFilter::Shortlist,
                ..
            })
        ) {
            Some((
                weight,
                &self.segment.reader,
                self.probe_params.filter_strategy().unwrap(),
            ))
        } else {
            None
        }
    }

    pub(crate) fn reader(&self) -> &VectorIndexReader {
        &self.reader
    }

    pub(crate) fn segment_ord(&self) -> SegmentOrdinal {
        self.segment.ordinal
    }

    // --- Search ---

    /// Returns the segment's top vector matches and the probe statistics of a measured search.
    ///
    /// # Errors
    ///
    /// Returns an error when segment vector data cannot be opened or scored.
    #[cfg(test)]
    pub(crate) fn top_n(
        &self,
        top_n: usize,
        weight: &dyn Weight,
    ) -> crate::Result<(Vec<(Score, DocAddress)>, ProbeStats)> {
        let (searched, totals) =
            measure(|| self.top_n_by(top_n, &mut NoTieBreak, NaturalComparator, weight));
        let (hits, _, report) = searched?;
        Ok((
            hits.into_iter()
                .map(|((score, ()), address)| (score, address))
                .collect(),
            ProbeStats::new(report, totals),
        ))
    }

    /// The top matches by `(similarity, tie_break)`, each hit's group under a distinct search,
    /// and the segment's report; the tie-break takes part in the heap's eviction, so it decides
    /// which documents tied at the k-th place survive. A distinct search returns the best hit of
    /// each of the `top_n` best groups.
    ///
    /// # Errors
    /// Returns an error when segment vector data cannot be opened or scored.
    pub(crate) fn top_n_by<K, CTail>(
        &self,
        top_n: usize,
        tie_break: &mut K,
        tie_comparator: CTail,
        weight: &dyn Weight,
    ) -> crate::Result<(TieBreakHits<K>, Vec<GroupKey>, SegmentReport)>
    where
        K: SegmentSortKeyComputer,
        CTail: Comparator<K::SegmentSortKey>,
    {
        match self.segment.scan.as_ref().expect("prepared segment") {
            ScanInput::Flat { filter } => {
                let (hits, groups, rows_read, distinct) =
                    self.flat_top_n(filter, top_n, tie_break, tie_comparator, weight)?;
                Ok((
                    hits,
                    groups,
                    SegmentReport::Flat {
                        rows_read,
                        distinct,
                    },
                ))
            }
            input => {
                let index = self.reader.index().expect("IVF input");
                match &self.distinct {
                    None => self.search_ivf(
                        index,
                        input,
                        top_n,
                        (tie_break, tie_comparator),
                        weight,
                        NoKeys,
                        self.collector_topk.as_deref(),
                    ),
                    Some((field, groups)) => self.search_ivf(
                        index,
                        input,
                        top_n,
                        (tie_break, tie_comparator),
                        weight,
                        GroupKeys::open(&self.segment.reader, *field)?,
                        Some(groups),
                    ),
                }
            }
        }
    }

    /// Ranks the segment's clusters again from scratch, the best `window` of them, for
    /// `clusters` to probe; clusters it opened stay skipped.
    fn rerank(&self, index: &ClusterIndex, clusters: &mut RouterClusters<'_>, window: usize) {
        let ranking = GlobalRanking::from(
            &[Some(index.opened_router())],
            &[self.segment.partition_centroid.as_deref()],
            &self.query,
            RoutingParams {
                k: window,
                rerank_factor: self.probe_params.router_rerank_factor,
                min_beam_fraction: self.probe_params.router_min_beam_fraction,
                aps: self.probe_params.router_aps,
                flat: self.probe_params.router_flat,
            },
            &mut [StageTotals::default()],
            &mut |_| {},
        );
        clusters.replace_ranking(RouterIter::new(
            ranking
                .clusters
                .into_iter()
                .map(|(_, c)| Candidate {
                    node: c.node.into(),
                    sim: c.sim,
                })
                .collect(),
            ranking.metrics[0],
        ));
    }

    /// Runs the extension rounds of a distinct scan whose pass ended on the budget or an exhausted
    /// ranking: each grants the extra work [`extension`] allows from the scan's duplicate ratio,
    /// widens the ranking to match and runs the scan again over the clusters not yet opened. A
    /// second round runs only while fewer than `top_n` groups are held; the budget never passes
    /// [`DISTINCT_STRETCH_CAP`] times the first.
    fn extend_distinct<K, C, G>(
        &self,
        index: &ClusterIndex,
        scan: &mut SegmentScan<'_, T, K, C, G>,
        clusters: &mut RouterClusters<'_>,
        mut window: usize,
    ) -> crate::Result<()>
    where
        K: SegmentSortKeyComputer,
        C: Comparator<K::SegmentSortKey>,
        G: RowKeys,
    {
        let base = clusters.budget();
        let top_n = scan.top_n();
        for round in 0..2 {
            let spent = clusters.exhausted();
            if scan.rate_stopped()
                || (!spent && window >= index.num_clusters())
                || (round > 0 && scan.slots() >= top_n)
            {
                break;
            }
            let room = base.get() * DISTINCT_STRETCH_CAP - clusters.budget().get();
            let Some(extra) = extension(base, scan.slots(), top_n, scan.duplicates().ratio())
                .map(|extra| WorkUnits::new(extra.get().min(room)))
                .filter(|extra| extra.get() > 0.0)
            else {
                break;
            };
            let before = clusters.budget();
            clusters.extend(extra);
            scan.record_extension(1, extra);
            window = widened(window, before, clusters.budget(), index.num_clusters());
            self.rerank(index, clusters, window);
            scan.run(clusters)?;
        }
        Ok(())
    }

    /// Scans one prepared IVF segment and returns its hits, their groups and stage reports. Rows
    /// take their slot identity from `keys`; `seed` holds finished segments' exact top-k.
    #[allow(clippy::too_many_arguments)]
    fn search_ivf<K, C, G>(
        &self,
        index: &ClusterIndex,
        input: &ScanInput,
        top_n: usize,
        (tie_break, tie_comparator): (&mut K, C),
        weight: &dyn Weight,
        keys: G,
        seed: Option<&Mutex<TopK<G::By>>>,
    ) -> crate::Result<(TieBreakHits<K>, Vec<GroupKey>, SegmentReport)>
    where
        K: SegmentSortKeyComputer,
        C: Comparator<K::SegmentSortKey>,
        G: RowKeys,
    {
        let init = enter_vector_stage(VectorStage::ScanInit);
        let capacity = input.capacity_hint();
        let report = match input {
            ScanInput::Routed { report, .. } | ScanInput::Located { report, .. } => *report,
            ScanInput::Flat { .. } => unreachable!(),
        };
        let adaptive_probing = matches!(input, ScanInput::Routed { .. })
            .then_some(self.probe_params.adaptive_probing)
            .flatten();
        let config = ScanConfig {
            adaptive_probing,
            source_may_repeat_docs: matches!(input, ScanInput::Routed { .. }),
            top_n,
            capacity,
            exact_plan: self.probe_params.exact_plan,
            #[cfg(test)]
            plan_override: self.plan_override,
            #[cfg(test)]
            admission_pruning_disabled: self.admission_pruning_disabled,
        };
        let mut bound = PruningBound::new(top_n, Arc::clone(&self.shared_topk_threshold));
        if let Some(seed) = seed {
            bound.seed(&seed.lock().unwrap());
        }
        let mut scan = SegmentScan::new(
            &self.reader,
            index,
            self.scoring_query(),
            config,
            bound,
            keys,
            self.segment.ordinal,
            tie_break,
            tie_comparator,
        )?
        .with_late_filter(self.late_filter(weight));
        drop(init);
        let source = match input.clone() {
            ScanInput::Routed { filter, budget, .. } => {
                let mut clusters = RouterClusters::from_ranked(
                    &self.reader,
                    RouterIter::new(
                        self.ranked
                            .iter()
                            .map(|c| Candidate {
                                sim: c.sim,
                                node: c.node.into(),
                            })
                            .collect(),
                        self.routing_metrics,
                    ),
                    budget,
                    filter,
                    &self.segment.reader,
                    self.shared_work.clone(),
                )
                .with_docs_for(G::DISTINCT);
                scan.run(&mut clusters)?;
                let mut window = self.ranked.len().max(1);
                while scan.needs_more_matches()
                    && !clusters.exhausted()
                    && window < index.num_clusters()
                {
                    window = window.saturating_mul(2).min(index.num_clusters());
                    self.rerank(index, &mut clusters, window);
                    scan.run(&mut clusters)?;
                }
                if G::DISTINCT {
                    self.extend_distinct(index, &mut scan, &mut clusters, window)?;
                }
                SourceReport::Router(clusters.finish())
            }
            ScanInput::Located { docs, budget, .. } => {
                let mut clusters =
                    MatchClusters::locate(&self.reader, docs, &self.segment.reader, budget)?;
                scan.run(&mut clusters)?;
                SourceReport::Matches(clusters.finish())
            }
            ScanInput::Flat { .. } => unreachable!(),
        };
        let (hits, groups, scan) = scan.finish(self.segment.ordinal)?;
        Ok((
            hits,
            groups,
            SegmentReport::Ivf {
                plan: report,
                source,
                scan: Box::new(scan),
            },
        ))
    }

    // --- Flat scan ---

    /// Scores every filtered, alive document with a vector from one row read; returns the hits,
    /// their groups under a distinct search, and the rows read.
    fn flat_top_n<K, CTail>(
        &self,
        filter: &DocFilter,
        top_n: usize,
        tie_break: &mut K,
        tie_comparator: CTail,
        weight: &dyn Weight,
    ) -> crate::Result<(TieBreakHits<K>, Vec<GroupKey>, usize, DistinctReport)>
    where
        K: SegmentSortKeyComputer,
        CTail: Comparator<K::SegmentSortKey>,
    {
        if let Some(keys) = self.group_keys() {
            return self.flat_groups(filter, top_n, tie_break, tie_comparator, weight, keys?);
        }
        let init = enter_vector_stage(VectorStage::ScanInit);
        let mut topn =
            TopNComputer::new_with_comparator(top_n, (NaturalComparator, tie_comparator));
        let mut rows_read = 0usize;
        drop(init);
        let scan = enter_vector_stage(VectorStage::ExactScan);
        let docs = self.probe_params.filter_strategy()?.flat_matches(
            weight,
            &self.segment.reader,
            filter,
        )?;
        for doc in docs {
            let Some(vbytes) = self.reader.vector_bytes(doc)? else {
                continue;
            };
            rows_read += 1;
            let score = self.query.score_row(&vbytes).score();
            if let Some(key) = tie_break_key(&topn, tie_break, score, doc) {
                topn.push(key, doc);
            }
        }
        drop(scan);
        let segment_ord = self.segment.ordinal;
        let _assembly = enter_vector_stage(VectorStage::ResultAssembly);
        let hits = topn
            .into_sorted_vec()
            .into_iter()
            .map(|cd| (cd.sort_key, DocAddress::new(segment_ord, cd.doc)))
            .collect();
        Ok((hits, Vec::new(), rows_read, DistinctReport::default()))
    }

    /// [`Self::flat_top_n`] keeping the best hit of each of the `top_n` best groups; a row's key
    /// is read only when its score can place.
    fn flat_groups<K, CTail>(
        &self,
        filter: &DocFilter,
        top_n: usize,
        tie_break: &mut K,
        tie_comparator: CTail,
        weight: &dyn Weight,
        mut keys: GroupKeys,
    ) -> crate::Result<(TieBreakHits<K>, Vec<GroupKey>, usize, DistinctReport)>
    where
        K: SegmentSortKeyComputer,
        CTail: Comparator<K::SegmentSortKey>,
    {
        let init = enter_vector_stage(VectorStage::ScanInit);
        let mut groups = GroupHits::new(top_n, tie_comparator);
        let mut rows_read = 0usize;
        drop(init);
        let scan = enter_vector_stage(VectorStage::ExactScan);
        let docs = self.probe_params.filter_strategy()?.flat_matches(
            weight,
            &self.segment.reader,
            filter,
        )?;
        for doc in docs {
            let Some(vbytes) = self.reader.vector_bytes(doc)? else {
                continue;
            };
            rows_read += 1;
            let score = self.query.score_row(&vbytes).score();
            if groups.excludes(score) {
                continue;
            }
            let group = GroupKeys::group(keys.of_doc(doc)?);
            groups.push(group, tie_break, score, doc);
        }
        drop(scan);
        let segment_ord = self.segment.ordinal;
        let _assembly = enter_vector_stage(VectorStage::ResultAssembly);
        let (hits, groups): (TieBreakHits<K>, Vec<GroupKey>) = groups
            .into_sorted_vec()
            .into_iter()
            .map(|(group, hit)| ((hit.sort_key, DocAddress::new(segment_ord, hit.doc)), group))
            .unzip();
        let distinct = DistinctReport {
            groups: groups.len(),
            ..keys.report()
        };
        Ok((hits, groups, rows_read, distinct))
    }
}
