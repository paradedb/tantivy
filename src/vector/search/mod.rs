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

use crate::collector::sort_key::Comparator;
#[cfg(test)]
use crate::collector::sort_key::NaturalComparator;
use crate::collector::{
    AtomicSharedThreshold, RejectedDocCursor, SegmentSortKeyComputer, SharedThreshold,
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
use crate::vector::search::scan::heap::{ResultHeap, TieBreakHits};
use crate::vector::search::scan::keys::{DistinctKey, DistinctReport, GroupKeys, NoKeys, RowKeys};
#[cfg(test)]
use crate::vector::search::scan::plan::PlanOverride;
use crate::vector::search::scan::{ScanConfig, SegmentScan};
use crate::vector::search::segment::plan::ScanInput;
use crate::vector::search::source::controller::SharedVectorWork;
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
#[cfg(test)]
use crate::DocAddress;
use crate::{Result, Score, SegmentOrdinal, SegmentReader, TantivyError};

/// A flat scan's hits, their keys, the rows read and what reading keys cost.
type FlatHits<K> = (
    TieBreakHits<K>,
    Vec<GroupKey>,
    usize,
    Option<DistinctReport>,
);

/// Per-segment vector search state: the segment's [`VectorIndexReader`] and the prepared query.
/// Build via [`SegmentSearcher::for_segment`].
pub(crate) struct SegmentSearcher<T: VectorElement> {
    reader: Arc<VectorIndexReader>,
    query: Arc<VectorQuery<T>>,
    /// `None` when the segment is not quantized or quantized scanning is off.
    quantized: Option<Arc<QuantizedQueryCtx>>,
    probe_params: ProbeParams,
    segment: VectorSegment,
    ranked: Vec<(Candidate, u32)>,
    widen_rank_start: u32,
    routing_metrics: RouterMetrics,
    pub(crate) shared_work: Option<Arc<dyn SharedVectorWork>>,
    /// Exact scores segments of this collector have finished. The scan seeds its TopK from them
    /// (partial k). `None` seeds nothing.
    pub(crate) collector_topk: Option<Arc<Mutex<TopK>>>,
    /// The key column of a distinct search and the best exact score per key from segments its
    /// collector has finished; the scan then keeps one hit per key and seeds its bound from them.
    distinct: Option<(DistinctKey, Arc<Mutex<TopK<ByGroup>>>)>,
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
            widen_rank_start: 0,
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

    /// Keeps one hit per value of the key column, seeding the bound from the keys' top-k.
    pub(crate) fn with_distinct(
        mut self,
        distinct: Option<(DistinctKey, Arc<Mutex<TopK<ByGroup>>>)>,
    ) -> Self {
        self.distinct = distinct;
        self
    }

    pub(crate) fn with_candidates(
        mut self,
        ranked: Vec<(Candidate, u32)>,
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

    pub(crate) fn with_widen_rank_start(mut self, rank: u32) -> Self {
        self.widen_rank_start = rank;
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
                    self.ranked.iter().map(|&(c, _)| c),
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

    /// The top matches by `(similarity, tie_break)`, each match's key under a distinct search, and
    /// the segment's report; the tie-break takes part in the heap's eviction, so it decides which
    /// documents tied at the k-th place survive. A distinct search returns the best match of each
    /// of the `top_n` best keys.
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
        let order = (tie_break, tie_comparator);
        match &self.distinct {
            None => self.search(top_n, order, weight, NoKeys, self.collector_topk.as_deref()),
            Some((key, seed)) => {
                let keys = {
                    let _init = enter_vector_stage(VectorStage::ScanInit);
                    GroupKeys::open(&self.segment.reader, *key)?
                };
                let seed =
                    (!key.uses_local_keys(self.segment.reader.schema())).then_some(seed.as_ref());
                self.search(top_n, order, weight, keys, seed)
            }
        }
    }

    /// [`Self::top_n_by`] with rows' slot identities read by `keys` and the bound seeded from
    /// `seed`.
    fn search<K, CTail, G>(
        &self,
        top_n: usize,
        order: (&mut K, CTail),
        weight: &dyn Weight,
        keys: G,
        seed: Option<&Mutex<TopK<G::By>>>,
    ) -> crate::Result<(TieBreakHits<K>, Vec<GroupKey>, SegmentReport)>
    where
        K: SegmentSortKeyComputer,
        CTail: Comparator<K::SegmentSortKey>,
        G: RowKeys,
    {
        match self.segment.scan.as_ref().expect("prepared segment") {
            ScanInput::Flat { filter } => {
                let (hits, hit_keys, rows_read, distinct) =
                    self.flat_top_n(filter, top_n, order, weight, keys)?;
                let report = match distinct {
                    Some(distinct) => SegmentReport::FlatDistinct {
                        rows_read,
                        distinct,
                    },
                    None => SegmentReport::Flat { rows_read },
                };
                Ok((hits, hit_keys, report))
            }
            input => self.search_ivf(
                self.reader.index().expect("IVF input"),
                input,
                top_n,
                order,
                weight,
                keys,
                seed,
            ),
        }
    }

    /// Scans one prepared IVF segment and returns its hits, their keys and stage reports.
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
            (tie_break, tie_comparator),
        )?
        .with_late_filter(self.late_filter(weight));
        drop(init);
        let source = match input.clone() {
            ScanInput::Routed { filter, budget, .. } => {
                let mut clusters = RouterClusters::from_ranked(
                    &self.reader,
                    RouterIter::with_ranks(
                        self.ranked
                            .iter()
                            .map(|&(c, rank)| {
                                (
                                    Candidate {
                                        sim: c.sim,
                                        node: c.node.into(),
                                    },
                                    rank,
                                )
                            })
                            .collect(),
                        self.routing_metrics,
                    ),
                    budget,
                    filter,
                    &self.segment.reader,
                    self.shared_work.clone(),
                )
                .with_rejected_docs(self.segment.rejected_docs())
                .with_doc_ids_for(G::KEYED);
                scan.run(&mut clusters)?;
                let mut window = self.ranked.len().max(1);
                let mut next_widen_rank = self
                    .ranked
                    .iter()
                    .map(|&(_, rank)| rank)
                    .max()
                    .map_or(self.widen_rank_start, |rank| {
                        rank.saturating_add(1).max(self.widen_rank_start)
                    });
                while scan.needs_more_matches()
                    && !clusters.exhausted_at(next_widen_rank)
                    && window < index.num_clusters()
                {
                    window = window.saturating_mul(2).min(index.num_clusters());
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
                    let widened = ranking
                        .clusters
                        .into_iter()
                        .map(|(_, c)| {
                            let rank = next_widen_rank;
                            next_widen_rank = next_widen_rank.saturating_add(1);
                            (
                                Candidate {
                                    node: c.node.into(),
                                    sim: c.sim,
                                },
                                rank,
                            )
                        })
                        .collect();
                    clusters.replace_ranking(RouterIter::with_ranks(widened, ranking.metrics[0]));
                    scan.run(&mut clusters)?;
                }
                SourceReport::Router(clusters.finish())
            }
            ScanInput::Located { docs, budget, .. } => {
                let mut clusters = MatchClusters::locate(
                    &self.reader,
                    docs,
                    &self.segment.reader,
                    budget,
                    self.segment.rejected_docs(),
                )?;
                scan.run(&mut clusters)?;
                SourceReport::Matches(clusters.finish())
            }
            ScanInput::Flat { .. } => unreachable!(),
        };
        let (hits, hit_keys, scan) = scan.finish(self.segment.ordinal)?;
        Ok((
            hits,
            hit_keys,
            SegmentReport::Ivf {
                plan: report,
                source,
                scan: Box::new(scan),
            },
        ))
    }

    // --- Flat scan ---

    /// Scores every filtered, alive document with a vector from one row read; returns the hits,
    /// their keys, the rows read and what reading keys cost. A row's key is read only when its
    /// score can place.
    fn flat_top_n<K, CTail, G>(
        &self,
        filter: &DocFilter,
        top_n: usize,
        (tie_break, tie_comparator): (&mut K, CTail),
        weight: &dyn Weight,
        mut keys: G,
    ) -> crate::Result<FlatHits<K>>
    where
        K: SegmentSortKeyComputer,
        CTail: Comparator<K::SegmentSortKey>,
        G: RowKeys,
    {
        let init = enter_vector_stage(VectorStage::ScanInit);
        let mut topn = G::Hits::<K, CTail>::new(top_n, tie_comparator);
        let mut rows_read = 0usize;
        drop(init);
        let scan = enter_vector_stage(VectorStage::ExactScan);
        let docs = self.probe_params.filter_strategy()?.flat_matches(
            weight,
            &self.segment.reader,
            filter,
        )?;
        let rejected = self.segment.rejected_docs();
        let mut rejected = (!rejected.is_empty()).then(|| RejectedDocCursor::new(rejected));
        for doc in docs {
            if rejected.as_mut().is_some_and(|cursor| cursor.contains(doc)) {
                continue;
            }
            let Some(vbytes) = self.reader.vector_bytes(doc)? else {
                continue;
            };
            rows_read += 1;
            let score = self.query.score_row(&vbytes).score();
            if topn.excludes(score) {
                continue;
            }
            let by = keys.read(doc)?;
            if !keys.accepts(by) {
                continue;
            }
            topn.add_ascending(by, (score, tie_break.segment_sort_key(doc, score)), doc);
        }
        drop(scan);
        let _assembly = enter_vector_stage(VectorStage::ResultAssembly);
        let (hits, hit_keys) = topn.into_hits(self.segment.ordinal);
        let distinct = keys.report().map(|reads| DistinctReport {
            groups: hit_keys.len(),
            ..reads
        });
        Ok((hits, hit_keys, rows_read, distinct))
    }
}
