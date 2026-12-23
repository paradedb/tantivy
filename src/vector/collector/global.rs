//! A search over several segments under one cluster ranking, one work budget and one top k.
//!
//! [`search_global`] is the procedure: flat segments finish first, every IVF segment gets a source
//! of rows, located segments are scanned whole, and the ranked clusters are then scanned in order
//! until the budget is spent, one after the other or in [`waves`]. [`Shared`] is what the scans of
//! all segments work against; [`Shared::lend`] lends it to one scan at a time.

mod waves;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use super::{exact_hits, TopDocsByVectorSimilarity};
use crate::collector::sort_key::Comparator;
use crate::collector::{SegmentSortKeyComputer, SortKeyComputer};
use crate::query::Weight;
use crate::vector::filter::DocFilter;
use crate::vector::router::global::GlobalRanking;
use crate::vector::router::RoutingParams;
use crate::vector::search::cluster_source::ClusterSource;
use crate::vector::search::scan::bound::{GroupKey, PruningBound, TopK, Unique};
use crate::vector::search::scan::heap::TieBreakHits;
use crate::vector::search::scan::keys::RowKeys;
use crate::vector::search::scan::{
    best_estimates, best_estimates_first, RateApsState, ScanConfig, ScanReport, SegmentScan,
};
use crate::vector::search::segment::plan::{PlanReport, ScanInput};
use crate::vector::search::source::controller::{
    ProbeTermination, WorkBudget, WorkMeter, WorkUnits,
};
use crate::vector::search::source::matches::MatchClusters;
use crate::vector::search::source::router::RouterClusters;
use crate::vector::search::source::SourceReport;
use crate::vector::search::SegmentSearcher;
use crate::vector::stats::SegmentReport;
use crate::vector::storage::look_ahead::LookAhead;
use crate::vector::storage::metadata::VectorColMetadata;
use crate::vector::storage::reader::VectorIndexReader;
use crate::vector::telemetry::{enter_vector_stage, measure, StageTotals};
use crate::vector::{Candidate, VectorElement, VectorSegment, VectorStage};
use crate::{DocId, Result};

/// A cluster ranked for the search: its segment's position and the router's candidate.
type RankedCluster = (usize, Candidate);

/// A finished segment: its hits, their keys, and its report.
type SegmentHits<K> = (TieBreakHits<K>, Vec<GroupKey>, SegmentReport);

/// The scan of one segment, with the collector's tie-break.
type Scan<'a, T, S, G> =
    SegmentScan<'a, T, <S as SortKeyComputer>::Child, <S as SortKeyComputer>::Comparator, G>;

/// What a segment's scan is opened from.
type PendingScan<'a, K> = (ScanConfig, &'a mut K);

/// Opens the scan of the segment at a position.
type OpenScan<'a, T, S, G> =
    dyn Fn(usize, PendingScan<'a, <S as SortKeyComputer>::Child>) -> Result<Scan<'a, T, S, G>> + 'a;

/// Where an IVF segment's rows come from.
#[allow(clippy::large_enum_variant)]
enum GlobalSource<'a> {
    Router(RouterClusters<'a>),
    RouterBypass(MatchClusters<'a>),
}

/// One IVF segment of the search.
struct GlobalSegment<'a, T, S, G>
where
    T: VectorElement,
    S: SortKeyComputer,
    G: RowKeys,
{
    reader: &'a VectorIndexReader,
    segment: &'a VectorSegment,
    plan: PlanReport,
    source: GlobalSource<'a>,
    /// Taken when the segment's first cluster is scanned.
    pending: Option<PendingScan<'a, S::Child>>,
    scan: Option<Scan<'a, T, S, G>>,
}

/// What the scans of a search work against together.
struct Shared<By: Unique> {
    /// The top k the pruning threshold is read from; `None` while each scan keeps its own.
    topk: Option<TopK<By>>,
    /// The refinement schedule and admission rate over the ranked clusters.
    rate: Option<RateApsState>,
    /// Hints each pass's reads, over the clusters of every segment.
    ahead: LookAhead,
    meter: WorkMeter,
    /// Whether the pruning threshold is made of exact scores: a full top k holds them, or a wave
    /// that reached a threshold has ended. Until then the rows that hold the top k's places, of
    /// segments scanned without routing too, may be there by their quantized bounds.
    exact_threshold: bool,
    /// Whether the admission rate ended the search before its budget.
    recall_reached: bool,
}

/// How far a walk over ranked clusters has hinted: one past the last cluster of each kind.
#[derive(Default)]
struct HintedClusters {
    /// Clusters whose opening reads are hinted.
    opened: usize,
    /// Clusters whose rows are checked by document and whose kept rows are hinted.
    checked: usize,
}

struct GlobalSearch<'r, 'a, T, S, G>
where
    T: VectorElement,
    S: SortKeyComputer + Send + Sync + 'static,
    G: RowKeys,
{
    collector: &'a TopDocsByVectorSimilarity<T, S>,
    weight: &'a dyn Weight,
    vectors: &'a [Arc<VectorIndexReader>],
    inputs: &'a [VectorSegment],
    /// The segments by position; `None` for one that finished without an IVF scan.
    segments: Vec<Option<GlobalSegment<'a, T, S, G>>>,
    open_scan: &'r OpenScan<'a, T, S, G>,
    shared: Shared<G::By>,
    /// Hints the kept rows of clusters whose rows are checked by document; off when none are.
    checked_ahead: LookAhead,
    totals: &'r mut [StageTotals],
    on_segment: &'r mut dyn FnMut(usize),
}

/// Searches multiple segments with a shared cluster order, work budget, and top-k score threshold.
/// Returns each segment's hits, their keys and statistics so the collector can combine the
/// results. `seed` holds the finished segments' exact top-k under the slot identity `open_keys`
/// reads for each segment.
#[allow(clippy::too_many_arguments)]
pub(super) fn search_global<T, S, G>(
    collector: &TopDocsByVectorSimilarity<T, S>,
    weight: &dyn Weight,
    vectors: &[Arc<VectorIndexReader>],
    segments: &[VectorSegment],
    tie_breaks: &mut [S::Child],
    totals: &mut [StageTotals],
    on_segment: &mut dyn FnMut(usize),
    seed: Option<&Mutex<TopK<G::By>>>,
    open_keys: &dyn Fn(usize) -> Result<G>,
) -> Result<Vec<SegmentHits<S::Child>>>
where
    T: VectorElement,
    S: SortKeyComputer + Send + Sync + 'static,
    G: RowKeys,
{
    let top_n = collector.segment_top_n();
    let prepared = &collector.inputs.prepared;
    let searchers: Vec<OnceLock<Result<SegmentSearcher<T>>>> =
        (0..vectors.len()).map(|_| OnceLock::new()).collect();
    let searcher = |i: usize| {
        searchers[i]
            .get_or_init(|| collector.segment_searcher(segments[i].ordinal))
            .as_ref()
            .map_err(Clone::clone)
    };
    let mut topk = seed.map(|seed| seed.lock().unwrap().clone());

    // --- Segments without an IVF scan ---
    let mut inputs = Vec::with_capacity(vectors.len());
    let mut finished = Vec::with_capacity(vectors.len());
    for (i, (segment, tie_break)) in segments.iter().zip(tie_breaks.iter_mut()).enumerate() {
        let segment_inputs = prepared
            .segments
            .iter()
            .find(|s| s.ordinal == segment.ordinal);
        let input = segment_inputs.map(|s| s.scan.as_ref().expect("prepared segment"));
        let (result, measured) = measure(|| -> Result<_> {
            Ok(match input {
                Some(ScanInput::Flat { .. }) => {
                    let (hits, keys, report) = searcher(i)?.top_n_by(
                        top_n,
                        tie_break,
                        collector.tie_break.comparator(),
                        weight,
                    )?;
                    if let Some(topk) = &mut topk {
                        topk.merge_exact(exact_hits::<G, _>(&hits, &keys));
                    }
                    (None, Some((hits, keys, report)))
                }
                Some(input) => (Some(input.clone()), None),
                // Routing time is already in this segment's totals.
                None => {
                    let report = unscanned_report(collector, segment);
                    (None, Some((Vec::new(), Vec::new(), report)))
                }
            })
        });
        totals[i].append(&measured);
        on_segment(i);
        let (input, result) = result?;
        inputs.push(input.zip(segment_inputs.map(|s| s.rejected_docs())));
        finished.push(result);
    }

    // --- IVF segments ---
    let mut reserved = WorkUnits::ZERO;
    let mut open = Vec::with_capacity(vectors.len());
    for (i, ((reader, input), tie_break)) in vectors
        .iter()
        .zip(inputs)
        .zip(tie_breaks.iter_mut())
        .enumerate()
    {
        let (result, measured) = measure(|| {
            let _init = enter_vector_stage(VectorStage::ScanInit);
            input
                .map(|(input, rejected_docs)| {
                    if let ScanInput::Located { budget, .. } = &input {
                        reserved += budget.total;
                    }
                    GlobalSegment::open(
                        collector,
                        reader,
                        &segments[i],
                        input,
                        rejected_docs,
                        tie_break,
                    )
                })
                .transpose()
        });
        totals[i].append(&measured);
        on_segment(i);
        open.push(result?);
    }

    let budget = global_budget(collector, vectors, segments);
    let open_scan = |i: usize, (config, tie_break)| {
        let _init = enter_vector_stage(VectorStage::ScanInit);
        let searcher = searcher(i)?;
        SegmentScan::new(
            searcher.reader(),
            searcher.reader().index().unwrap(),
            searcher.scoring_query(),
            config,
            PruningBound::new(top_n, Arc::clone(&searcher.shared_topk_threshold)),
            open_keys(i)?,
            searcher.segment_ord(),
            (tie_break, collector.tie_break.comparator()),
        )
        .map(|scan| scan.with_late_filter(searcher.late_filter(weight)))
    };
    let prefetch = collector.probe_params.prefetch;
    let checks_rows = open.iter().flatten().any(
        |segment| matches!(&segment.source, GlobalSource::Router(source) if source.checks_rows()),
    );
    let mut search = GlobalSearch {
        collector,
        weight,
        vectors,
        inputs: segments,
        segments: open,
        open_scan: &open_scan,
        shared: Shared {
            exact_threshold: topk.as_ref().is_some_and(|topk| topk.len() >= top_n),
            topk,
            rate: None,
            ahead: prefetch.look_ahead(),
            meter: WorkMeter::new(
                WorkBudget {
                    total: WorkUnits::new((budget.total.get() - reserved.get()).max(0.0)),
                    ..budget
                },
                None,
            ),
            recall_reached: false,
        },
        checked_ahead: match checks_rows {
            true => prefetch.look_ahead(),
            false => LookAhead::new(0),
        },
        totals,
        on_segment,
    };
    search.scan_located()?;
    search.scan_routed(ranked_clusters(collector, segments))?;
    search.finish(&mut finished)?;
    Ok(finished.into_iter().map(Option::unwrap).collect())
}

/// The report of a segment that is not scanned: the global ranking gave it no cluster, or nothing
/// in it could match.
fn unscanned_report<T, S>(
    collector: &TopDocsByVectorSimilarity<T, S>,
    segment: &VectorSegment,
) -> SegmentReport
where
    T: VectorElement,
    S: SortKeyComputer + Send + Sync + 'static,
{
    let inputs = &collector.inputs;
    match inputs.unplanned.get(&segment.ordinal) {
        Some(plan) => SegmentReport::Unplanned {
            plan: *plan,
            routing: inputs
                .routing_stats
                .get(&segment.ordinal)
                .map(|s| s.metrics),
        },
        None => SegmentReport::Empty {
            located_cap: inputs.prepared.scope[&segment.ordinal].1,
        },
    }
}

/// The prepared budget, or the share of it that `segments` hold by rows.
fn global_budget<T, S>(
    collector: &TopDocsByVectorSimilarity<T, S>,
    vectors: &[Arc<VectorIndexReader>],
    segments: &[VectorSegment],
) -> WorkBudget
where
    T: VectorElement,
    S: SortKeyComputer + Send + Sync + 'static,
{
    let prepared = &collector.inputs.prepared;
    let holds = |ordinal| segments.iter().any(|segment| segment.ordinal == ordinal);
    let rows: usize = if prepared.segments.iter().all(|s| holds(s.ordinal)) {
        prepared.rows
    } else {
        let indexes = vectors.iter().filter_map(|reader| reader.index());
        indexes.map(|index| index.num_rows()).sum()
    };
    let mut budget = prepared.budget.work;
    budget.total = budget.total * (rows as f64 / prepared.budget.rows.max(1) as f64);
    budget
}

/// The collector's ranked clusters that lie in `segments`.
fn ranked_clusters<T, S>(
    collector: &TopDocsByVectorSimilarity<T, S>,
    segments: &[VectorSegment],
) -> Vec<RankedCluster>
where
    T: VectorElement,
    S: SortKeyComputer + Send + Sync + 'static,
{
    let positions: HashMap<_, _> = segments.iter().map(|s| s.ordinal).zip(0..).collect();
    let candidates = collector.inputs.candidates.iter();
    candidates
        .filter_map(|c| {
            let node = c.node.1;
            let position = *positions.get(&c.node.0)?;
            Some((position, Candidate { sim: c.sim, node }))
        })
        .collect()
}

impl<'a, T, S, G> GlobalSegment<'a, T, S, G>
where
    T: VectorElement,
    S: SortKeyComputer + Send + Sync + 'static,
    G: RowKeys,
{
    /// Opens the source of the rows `input` plans; the scan is opened with its first cluster.
    fn open(
        collector: &TopDocsByVectorSimilarity<T, S>,
        reader: &'a VectorIndexReader,
        segment: &'a VectorSegment,
        input: ScanInput,
        rejected_docs: &'a [DocId],
        tie_break: &'a mut S::Child,
    ) -> Result<Self> {
        let params = &collector.probe_params;
        let routed = matches!(&input, ScanInput::Routed { .. });
        let config = ScanConfig {
            adaptive_probing: routed.then_some(params.adaptive_probing).flatten(),
            source_may_repeat_docs: routed,
            prefetch: params.prefetch,
            top_n: collector.segment_top_n(),
            capacity: input.capacity_hint(),
            exact_plan: params.exact_plan,
            #[cfg(test)]
            plan_override: None,
            #[cfg(test)]
            admission_pruning_disabled: false,
        };
        let (plan, source) = match input {
            ScanInput::Routed {
                filter,
                budget,
                report,
                ..
            } => {
                let routing = collector.inputs.routing_stats.get(&segment.ordinal);
                let metrics = routing.map(|s| s.metrics).unwrap_or_else(|| {
                    let index = reader.index().unwrap();
                    index.opened_router().kind().empty_metrics()
                });
                let clusters =
                    RouterClusters::for_global(reader, budget, filter, &segment.reader, metrics)
                        .with_rejected_docs(rejected_docs)
                        .with_doc_ids_for(G::KEYED)
                        .with_layer0_reads(
                            collector.max_scan_levels > 0 && reader.has_quantized_storage(),
                        );
                (report, GlobalSource::Router(clusters))
            }
            ScanInput::Located {
                docs,
                budget,
                report,
                ..
            } => {
                let clusters =
                    MatchClusters::locate(reader, docs, &segment.reader, budget, rejected_docs)?;
                (report, GlobalSource::RouterBypass(clusters))
            }
            ScanInput::Flat { .. } => unreachable!("a flat segment has no IVF scan"),
        };
        Ok(Self {
            reader,
            segment,
            plan,
            source,
            pending: Some((config, tie_break)),
            scan: None,
        })
    }

    /// Scores layer 0 of `cluster`, whose scan is started. Returns whether it had rows to score.
    fn probe(&mut self, cluster: Candidate, shared: &mut Shared<G::By>) -> Result<bool> {
        let (GlobalSource::Router(source), Some(scan)) = (&mut self.source, &mut self.scan) else {
            unreachable!("a ranked cluster's segment is routed and its scan is started")
        };
        let _stage = enter_vector_stage(scan.shortlist_stage());
        shared.lend(scan, |scan, meter| {
            meter.open();
            let Some(rows) = source.probe_global(cluster)? else {
                return Ok(false);
            };
            let scored = scan.shortlist(&rows)?;
            source.admitted(scored)?;
            meter.rows(scored);
            Ok(true)
        })
    }

    /// Asks the admission rate whether the clusters not opened yet hold too few of the top k to go
    /// on.
    fn check_recall(&mut self, shared: &mut Shared<G::By>) {
        if let Some(scan) = &mut self.scan {
            shared.recall_reached = shared.lend(scan, |scan, meter| scan.recall_reached(meter));
        }
    }

    /// Ends the segment's walk and scan. A segment no cluster was opened of has no hits.
    fn finish(self, shared: &Shared<G::By>, max_layers: usize) -> Result<SegmentHits<S::Child>> {
        let source = match self.source {
            GlobalSource::Router(source) => {
                let mut report = source.finish();
                let probed = report.counters.postings_row + report.counters.postings_skipped;
                let clusters = self.reader.index().unwrap().num_clusters();
                report.probe.termination = if shared.recall_reached {
                    ProbeTermination::QuantizedRecall
                } else if shared.meter.exhausted() && probed < clusters {
                    ProbeTermination::Ceiling
                } else {
                    ProbeTermination::Exhausted
                };
                SourceReport::Router(report)
            }
            GlobalSource::RouterBypass(source) => SourceReport::Matches(source.finish()),
        };
        let (hits, keys, scan) = match self.scan {
            Some(scan) => scan.finish(self.segment.ordinal)?,
            None => {
                let layers = match self.reader.metadata() {
                    Some(VectorColMetadata::Quantized { layers, .. }) => {
                        max_layers.min(layers.len())
                    }
                    _ => 0,
                };
                let report = ScanReport {
                    layers: vec![Default::default(); layers],
                    ..Default::default()
                };
                (Vec::new(), Vec::new(), report)
            }
        };
        let report = SegmentReport::Ivf {
            plan: self.plan,
            source,
            scan: Box::new(scan),
        };
        Ok((hits, keys, report))
    }
}

impl<By: Unique> Shared<By> {
    /// Runs `step` on `scan` with the shared top k, rate and look-ahead in place of the scan's own.
    fn lend<'a, T, K, C, G, R>(
        &mut self,
        scan: &mut SegmentScan<'a, T, K, C, G>,
        step: impl FnOnce(&mut SegmentScan<'a, T, K, C, G>, &mut WorkMeter) -> R,
    ) -> R
    where
        T: VectorElement,
        K: SegmentSortKeyComputer,
        C: Comparator<K::SegmentSortKey>,
        G: RowKeys<By = By>,
    {
        scan.swap_shared(self.topk.as_mut(), &mut self.rate, &mut self.ahead);
        let result = step(scan, &mut self.meter);
        scan.swap_shared(self.topk.as_mut(), &mut self.rate, &mut self.ahead);
        result
    }
}

impl<'a, T, S, G> GlobalSearch<'_, 'a, T, S, G>
where
    T: VectorElement,
    S: SortKeyComputer + Send + Sync + 'static,
    G: RowKeys,
{
    // --- Stages ---

    /// Scans every row of the segments whose matches are located.
    fn scan_located(&mut self) -> Result<()> {
        for i in 0..self.segments.len() {
            if !self.has_source(i, |source| matches!(source, GlobalSource::RouterBypass(_))) {
                continue;
            }
            self.measured(i, |search| {
                search.start_scan(i)?;
                let (segment, shared) = search.segment(i);
                let (GlobalSource::RouterBypass(source), Some(scan)) =
                    (&mut segment.source, &mut segment.scan)
                else {
                    unreachable!("a located segment whose scan is started")
                };
                shared.lend(scan, |scan, _| scan.shortlist_all(source))
            })?;
        }
        Ok(())
    }

    /// Scans the ranked clusters. A filter over the shortlist can reject every candidate of the
    /// first routing window, so each window's filtering and exact scoring complete before the
    /// search decides whether it needs more clusters.
    fn scan_routed(&mut self, mut clusters: Vec<RankedCluster>) -> Result<()> {
        let late_filter = self.collector.inputs.prepared.segments.iter().any(|s| {
            matches!(&s.scan, Some(ScanInput::Routed { filter, .. }) if matches!(filter, DocFilter::Shortlist))
        });
        if self.collector.segment_top_n() > 0 && !late_filter && self.shared.topk.is_some() {
            let adaptive = self.collector.probe_params.adaptive_probing.is_some();
            self.shared.rate = Some(RateApsState::new(adaptive));
        }
        self.hint_lookups(&clusters);
        let waves = self.collector.probe_params.scan_waves;
        if waves == 0 {
            self.filter_routed(&clusters)?;
        }
        let indexes = self.vectors.iter().filter_map(|reader| reader.index());
        let every_cluster = indexes.map(|index| index.num_clusters()).sum();
        let mut window = clusters.len().max(1);
        let mut visited = HashSet::new();
        loop {
            if late_filter {
                // Larger routing windows include the clusters ranked before.
                clusters.retain(|&(i, cluster)| visited.insert((i, cluster.node)));
            }
            match waves {
                0 => self.scan_in_turn(&clusters, late_filter)?,
                _ => self.scan_in_waves(&clusters, waves)?,
            }
            if !late_filter
                || self.shared.meter.exhausted()
                || self.filled()
                || window >= every_cluster
            {
                return Ok(());
            }
            // The filtered top-k is still underfilled. Widen the routing window while preserving
            // accepted hits and the work already charged to the shared search budget.
            window = window.saturating_mul(2).min(every_cluster);
            clusters = self.rank(window)?;
            self.hint_lookups(&clusters);
        }
    }

    /// Scans `clusters` one after the other, then takes the candidates of all of them through the
    /// later stages.
    fn scan_in_turn(&mut self, clusters: &[RankedCluster], late_filter: bool) -> Result<()> {
        self.shortlist(clusters, late_filter)?;
        self.each_scan(|scan| scan.narrow_shortlist())?;
        if best_estimates_first() {
            self.refine_best()?;
        }
        self.each_scan(|scan| scan.score_shortlist())
    }

    /// Checks a filter that runs before scoring over the documents of `clusters`.
    fn filter_routed(&mut self, clusters: &[RankedCluster]) -> Result<()> {
        let strategy = self.collector.inputs.prepared.filter_strategy;
        let prefetch = self.collector.probe_params.prefetch;
        if !strategy.filters_routed_clusters() || self.shared.meter.exhausted() {
            return Ok(());
        }
        for i in 0..self.segments.len() {
            if !self.has_source(i, |source| matches!(source, GlobalSource::Router(_))) {
                continue;
            }
            let own = clusters
                .iter()
                .filter_map(|&(j, cluster)| (i == j).then_some(cluster));
            self.measured(i, |search| {
                let weight = search.weight;
                let (segment, _) = search.segment(i);
                let docs = &segment.segment.reader;
                let matches =
                    strategy.filter_routed_clusters(weight, docs, segment.reader, own, prefetch)?;
                if let (Some(matches), GlobalSource::Router(source)) =
                    (matches, &mut segment.source)
                {
                    source.set_filter(matches, docs);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Scores layer 0 of `clusters` in rank order until the budget is spent or the admission rate
    /// says the rest hold too few of the top k. Scores the best candidates exactly each time a
    /// refinement is due.
    fn shortlist(&mut self, clusters: &[RankedCluster], late_filter: bool) -> Result<()> {
        let mut hinted = HintedClusters::default();
        for (position, &(i, cluster)) in clusters.iter().enumerate() {
            if self.shared.meter.exhausted() || self.shared.recall_reached {
                break;
            }
            self.measured(i, |search| {
                search.start_scan(i)?;
                search.hint_ahead(clusters, position, &mut hinted)?;
                let (segment, shared) = search.segment(i);
                if segment.probe(cluster, shared)? {
                    segment.check_recall(shared);
                }
                Ok(())
            })?;
            let rate = self.shared.rate.as_mut();
            if !late_filter
                && !self.shared.recall_reached
                && rate.is_some_and(|rate| rate.refinement_due())
            {
                self.refine_best()?;
                let (segment, shared) = self.segment(i);
                segment.check_recall(shared);
            }
        }
        Ok(())
    }

    /// Scores the best estimates of all scans exactly. A scored row leaves its scan's shortlist.
    fn refine_best(&mut self) -> Result<()> {
        let best = best_estimates(self.scans(), self.collector.segment_top_n());
        self.each_scan(|scan| scan.refine_topk(&best))
    }

    /// Ranks the best `k` clusters of the routed segments.
    fn rank(&mut self, k: usize) -> Result<Vec<RankedCluster>> {
        let params = &self.collector.probe_params;
        let routers: Vec<_> = self
            .segments
            .iter()
            .map(|segment| match segment {
                Some(GlobalSegment {
                    reader,
                    source: GlobalSource::Router(_),
                    ..
                }) => Some(reader.index().unwrap().opened_router()),
                _ => None,
            })
            .collect();
        let partitions: Vec<_> = self
            .inputs
            .iter()
            .map(|segment| segment.partition_centroid.as_deref())
            .collect();
        let metric = self.vectors[0].options().metric();
        let query = self.collector.vector_query(metric)?;
        let ranking = GlobalRanking::from(
            &routers,
            &partitions,
            &query,
            RoutingParams {
                k,
                rerank_factor: params.router_rerank_factor,
                min_beam_fraction: params.router_min_beam_fraction,
                aps: params.router_aps,
                flat: params.router_flat,
                prefetch: params.prefetch,
            },
            self.totals,
            &mut self.on_segment,
        );
        Ok(ranking.clusters)
    }

    /// Ends the scans and writes each segment's hits and report to its place in `finished`.
    fn finish(self, finished: &mut [Option<SegmentHits<S::Child>>]) -> Result<()> {
        let max_layers = self.collector.max_scan_levels;
        for (i, segment) in self.segments.into_iter().enumerate() {
            let Some(segment) = segment else { continue };
            let (result, measured) = measure(|| segment.finish(&self.shared, max_layers));
            self.totals[i].append(&measured);
            (self.on_segment)(i);
            finished[i] = Some(result?);
        }
        Ok(())
    }

    // --- Steps ---

    /// Whether the search needs no more clusters to fill its top k.
    fn filled(&self) -> bool {
        match &self.shared.topk {
            Some(topk) => topk.kth_lower().is_some(),
            None => self.scans().any(|scan| !scan.needs_more_matches()),
        }
    }

    /// Whether the segment at `i` has an IVF scan over a source `of` accepts.
    fn has_source(&self, i: usize, of: impl Fn(&GlobalSource<'a>) -> bool) -> bool {
        matches!(&self.segments[i], Some(segment) if of(&segment.source))
    }

    /// The scans started so far.
    fn scans(&self) -> impl Iterator<Item = &Scan<'a, T, S, G>> {
        let segments = self.segments.iter().flatten();
        segments.filter_map(|segment| segment.scan.as_ref())
    }

    /// The IVF segment at `i` and what its scan shares with the others.
    fn segment(&mut self, i: usize) -> (&mut GlobalSegment<'a, T, S, G>, &mut Shared<G::By>) {
        let segment = self.segments[i].as_mut().expect("an IVF segment");
        (segment, &mut self.shared)
    }

    /// Opens the scan of the segment at `i` unless it is open.
    fn start_scan(&mut self, i: usize) -> Result<()> {
        let segment = self.segments[i].as_mut().expect("an IVF segment");
        if let Some(pending) = segment.pending.take() {
            segment.scan = Some((self.open_scan)(i, pending)?);
        }
        Ok(())
    }

    /// Hints the reads that find `clusters` in their files.
    fn hint_lookups(&self, clusters: &[RankedCluster]) {
        let mut ahead = self.collector.probe_params.prefetch.look_ahead();
        ahead.hint_all(clusters.len(), |at| {
            let (i, cluster) = clusters[at];
            self.vectors[i].prefetch_lookup(cluster.node as usize)
        });
    }

    /// Hints the reads of the cluster at `position` of `clusters` and of those after it, of
    /// whichever segments. Which payload a cluster needs is known once its rows are checked, so a
    /// second look-ahead reads the DocIds the first one hinted and hints the rows they keep.
    fn hint_ahead(
        &mut self,
        clusters: &[RankedCluster],
        position: usize,
        hinted: &mut HintedClusters,
    ) -> Result<()> {
        if !self.collector.probe_params.prefetch.enabled() {
            return Ok(());
        }
        let segment = self.segments[clusters[position].0].as_ref();
        let scan = segment.and_then(|segment| segment.scan.as_ref());
        let _stage = scan.map(|scan| enter_vector_stage(scan.shortlist_stage()));
        self.hint_opening(clusters, position, position, &mut hinted.opened);
        let limit = self.shared.meter.clusters_after_next();
        let mut started = Ok(());
        let mut ahead = std::mem::replace(&mut self.checked_ahead, LookAhead::new(0));
        ahead.advance(&mut hinted.checked, position, clusters.len(), limit, |at| {
            self.hint_opening(clusters, position, at, &mut hinted.opened);
            let (i, cluster) = clusters[at];
            if started.is_ok() {
                started = self.start_scan(i);
            }
            let (segment, _) = self.segment(i);
            let (GlobalSource::Router(source), Some(scan)) =
                (&mut segment.source, &mut segment.scan)
            else {
                return false;
            };
            source.checks_rows()
                && source
                    .gate_ahead(cluster)
                    .is_some_and(|rows| scan.prefetch(&rows))
        });
        self.checked_ahead = ahead;
        started
    }

    /// Hints what the scan reads of every cluster it opens, for the cluster at `from` and those
    /// after it, while the one at `position` is scanned.
    fn hint_opening(
        &mut self,
        clusters: &[RankedCluster],
        position: usize,
        from: usize,
        hinted: &mut usize,
    ) {
        if !self.collector.probe_params.probe_look_ahead().enabled() {
            return;
        }
        let limit = self.shared.meter.clusters_after_next();
        let limit = limit.saturating_sub(from - position);
        let segments = &self.segments;
        let ahead = &mut self.shared.ahead;
        ahead.advance(hinted, from, clusters.len(), limit, |next| {
            let (i, next) = clusters[next];
            matches!(&segments[i], Some(GlobalSegment { source: GlobalSource::Router(source), .. })
                if source.open_reads().prefetch(next.node as usize))
        });
    }

    /// Runs `step` on every started scan in turn, each with the shared state.
    fn each_scan(
        &mut self,
        mut step: impl FnMut(&mut Scan<'a, T, S, G>) -> Result<()>,
    ) -> Result<()> {
        for i in 0..self.segments.len() {
            if !matches!(&self.segments[i], Some(segment) if segment.scan.is_some()) {
                continue;
            }
            self.measured(i, |search| {
                let (segment, shared) = search.segment(i);
                let scan = segment.scan.as_mut().expect("a started scan");
                shared.lend(scan, |scan, _| step(scan))
            })?;
        }
        Ok(())
    }

    /// Runs `step` on behalf of the segment at `i` and charges what it takes to that segment.
    fn measured<R>(&mut self, i: usize, step: impl FnOnce(&mut Self) -> Result<R>) -> Result<R> {
        let (result, measured) = measure(|| step(self));
        self.totals[i].append(&measured);
        (self.on_segment)(i);
        result
    }
}
