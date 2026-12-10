//! Per-segment probe statistics: assembled once from the stage reports and the stage clock, and
//! serialized flat for EXPLAIN. [`ProbeStats::absorb`] folds repeat probes of one segment and
//! [`ProbeSummary`] sums segments under named counters.

use crate::vector::router::RouterMetrics;
use crate::vector::search::scan::bound::ExactMerge;
use crate::vector::search::scan::keys::DistinctReport;
use crate::vector::search::scan::ScanReport;
#[cfg(test)]
use crate::vector::search::scan::ScanTrace;
use crate::vector::search::segment::plan::PlanReport;
use crate::vector::search::source::controller::ProbeTermination;
use crate::vector::search::source::matches::MatchReport;
use crate::vector::search::source::router::RouterReport;
use crate::vector::search::source::SourceReport;
use crate::vector::telemetry::StageTotals;
use crate::vector::{VectorIoStats, VectorStage};

// --- Layers ---

/// One quantized layer's instrumentation.
#[derive(Debug, Default)]
pub(crate) struct LayerProbeStats {
    /// Always zero: sign-plane scoring reads codes in place at any alignment and has no
    /// owned-word fallback left to count. Still serialized because paradedb and pdbench check
    /// the Segment Info key set.
    pub(crate) sign_word_fallbacks: u64,
    /// Reads charged to the layer's scan.
    pub(crate) io: VectorIoStats,
    scan_ns: u64,
    boundary_ns: u64,
    /// Rows the layer scored, excluding replica copies dropped before layer 0.
    scored: usize,
    admission_pruned: usize,
    survivors: usize,
    sparse_clusters: usize,
    full_clusters: usize,
    exact_clusters: usize,
    exact_rows: usize,
    recheck_dropped: usize,
}

#[cfg(test)]
impl LayerProbeStats {
    /// Nanoseconds scanning the layer.
    pub(crate) fn scan_ns(&self) -> u64 {
        self.scan_ns
    }

    /// Nanoseconds in the layer's boundary.
    pub(crate) fn boundary_ns(&self) -> u64 {
        self.boundary_ns
    }

    /// Candidates the layer scored.
    pub(crate) fn scored(&self) -> usize {
        self.scored
    }

    /// Rows admission pruning dropped before they became candidates.
    pub(crate) fn admission_pruned(&self) -> usize {
        self.admission_pruned
    }

    /// Candidates left after the layer's boundary.
    pub(crate) fn survivors(&self) -> usize {
        self.survivors
    }

    /// Clusters read sparsely at this layer.
    pub(crate) fn sparse_clusters(&self) -> usize {
        self.sparse_clusters
    }

    /// Clusters read as a whole band at this layer.
    pub(crate) fn full_clusters(&self) -> usize {
        self.full_clusters
    }

    /// Clusters scored exactly, and finished, at this layer.
    pub(crate) fn exact_clusters(&self) -> usize {
        self.exact_clusters
    }

    /// Rows scored exactly, and finished, at this layer.
    pub(crate) fn exact_rows(&self) -> usize {
        self.exact_rows
    }

    /// Survivors of the previous boundary the layer dropped before reading them.
    pub(crate) fn recheck_dropped(&self) -> usize {
        self.recheck_dropped
    }
}

/// Per-layer instrumentation, flattened on the wire as `layer{i}_*` and `boundary{i}_ns`.
#[derive(Debug, Default)]
pub(crate) struct LayerProbeStatsSet(Vec<LayerProbeStats>);

#[cfg(test)]
impl LayerProbeStatsSet {
    /// Layer `layer`'s stats, when the scan reached it.
    pub(crate) fn get(&self, layer: usize) -> Option<&LayerProbeStats> {
        self.0.get(layer)
    }
}

impl serde::Serialize for LayerProbeStatsSet {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where S: serde::Serializer {
        use serde::ser::SerializeMap;

        let mut map = serializer.serialize_map(None)?;
        for (index, layer) in self.0.iter().enumerate() {
            map.serialize_entry(
                &format!("layer{index}_sign_word_fallbacks"),
                &layer.sign_word_fallbacks,
            )?;
            serialize_prefixed(&layer.io, &format!("layer{index}"), &mut map)?;
            map.serialize_entry(&format!("layer{index}_scan_ns"), &layer.scan_ns)?;
            map.serialize_entry(&format!("layer{index}_scored"), &layer.scored)?;
            if index == 0 {
                map.serialize_entry("layer0_admission_pruned", &layer.admission_pruned)?;
            } else {
                map.serialize_entry(
                    &format!("layer{index}_recheck_dropped"),
                    &layer.recheck_dropped,
                )?;
            }
            map.serialize_entry(&format!("layer{index}_survivors"), &layer.survivors)?;
            map.serialize_entry(
                &format!("layer{index}_sparse_clusters"),
                &layer.sparse_clusters,
            )?;
            map.serialize_entry(&format!("layer{index}_full_clusters"), &layer.full_clusters)?;
            map.serialize_entry(
                &format!("layer{index}_exact_clusters"),
                &layer.exact_clusters,
            )?;
            map.serialize_entry(&format!("layer{index}_exact_rows"), &layer.exact_rows)?;
            map.serialize_entry(&format!("boundary{index}_ns"), &layer.boundary_ns)?;
        }
        map.end()
    }
}

// --- Serialization ---

fn serialize_prefixed<M>(io: &VectorIoStats, prefix: &str, map: &mut M) -> Result<(), M::Error>
where M: serde::ser::SerializeMap {
    map.serialize_entry(&format!("{prefix}_reads"), &io.reads)?;
    map.serialize_entry(&format!("{prefix}_bytes_read"), &io.bytes_read)?;
    map.serialize_entry(&format!("{prefix}_storage_blocks"), &io.storage_blocks)
}

fn serialize_io<S>(io: &VectorIoStats, prefix: &str, serializer: S) -> Result<S::Ok, S::Error>
where S: serde::Serializer {
    use serde::ser::SerializeMap;

    let mut map = serializer.serialize_map(Some(3))?;
    serialize_prefixed(io, prefix, &mut map)?;
    map.end()
}

fn serialize_exact_io<S>(io: &VectorIoStats, serializer: S) -> Result<S::Ok, S::Error>
where S: serde::Serializer {
    serialize_io(io, "exact", serializer)
}

fn serialize_locate_io<S>(io: &VectorIoStats, serializer: S) -> Result<S::Ok, S::Error>
where S: serde::Serializer {
    serialize_io(io, "locate", serializer)
}

fn serialize_centroid_io<S>(io: &VectorIoStats, serializer: S) -> Result<S::Ok, S::Error>
where S: serde::Serializer {
    serialize_io(io, "centroid", serializer)
}

/// Flat numeric fields survive ParadeDB's accumulation of repeated Top-K calls
/// and parallel-worker segment reports. Keep parent traversal out of the leaf
/// shortlist funnel: approximate members = pruned + exact rerank inputs.
fn serialize_routing<S>(routing: &Option<RouterMetrics>, serializer: S) -> Result<S::Ok, S::Error>
where S: serde::Serializer {
    use serde::ser::SerializeMap;

    let mut map = serializer.serialize_map(None)?;
    match routing {
        Some(RouterMetrics::QuantizedStacked {
            candidate_count,
            lists_scanned,
            approximate_scored,
            approximate_members_scored,
            exact_scored,
        }) => {
            map.serialize_entry("routing_kind", "quantized_stacked")?;
            map.serialize_entry("routing_mode", "hierarchical")?;
            map.serialize_entry("routing_lists_scanned", lists_scanned)?;
            map.serialize_entry("routing_approximate_scored", approximate_scored)?;
            map.serialize_entry(
                "routing_approximate_members_scored",
                approximate_members_scored,
            )?;
            // Exceptional non-finite queries bypass approximate scoring and
            // rerank all raw rows; they have no approximate pruning.
            map.serialize_entry(
                "routing_approximate_pruned",
                &approximate_members_scored.saturating_sub(*exact_scored),
            )?;
            map.serialize_entry("routing_exact_scored", exact_scored)?;
            map.serialize_entry("routing_exact_pruned", &(exact_scored - candidate_count))?;
            map.serialize_entry("routing_candidate_count", candidate_count)?;
        }
        Some(RouterMetrics::Stacked {
            candidate_count,
            lists_scanned,
            members_scored,
        }) => {
            map.serialize_entry("routing_kind", "stacked")?;
            map.serialize_entry("routing_mode", "hierarchical")?;
            map.serialize_entry("routing_lists_scanned", lists_scanned)?;
            map.serialize_entry("routing_exact_scored", members_scored)?;
            map.serialize_entry("routing_candidate_count", candidate_count)?;
        }
        Some(RouterMetrics::Exact { visited_count }) => {
            map.serialize_entry("routing_kind", "exact")?;
            map.serialize_entry("routing_mode", "flat")?;
            map.serialize_entry("routing_exact_scored", visited_count)?;
            map.serialize_entry("routing_candidate_count", visited_count)?;
        }
        None => {}
    }
    map.end()
}

/// Where a segment's layer-0 clusters came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, serde::Serialize)]
pub(crate) enum AccessPath {
    /// The router's ranking, gated by the filter bitset.
    #[default]
    Routed,
    /// The filter's own matches, located through the document location map.
    Located,
}

/// Which kind of segment search produced a [`ProbeStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SegmentScanKind {
    /// An IVF segment whose clusters were probed.
    Ivf,
    /// An IVF segment the global ranking gave no cluster.
    Unplanned,
    /// A segment without an IVF index, scanned row by row.
    Flat,
    /// A segment where nothing could match.
    #[default]
    Empty,
}

// --- Probe stats ---

/// One segment's vector search statistics. [`ProbeStats::absorb`] folds a repeat probe of the
/// segment in; [`ProbeSummary::add`] sums segments.
#[derive(Debug, Default, serde::Serialize)]
pub struct ProbeStats {
    /// Which kind of segment search reported these statistics.
    #[serde(skip)]
    pub kind: SegmentScanKind,
    /// Rows shortlisted from the source, including replica copies dropped before scoring.
    pub candidates_scored: usize,
    /// Rows the routed source admitted and charged, a replicated document's second copy included.
    pub layer0_eligible: usize,
    /// Rows dropped at admission as the second copy of a document an earlier cluster held.
    pub replication_dropped: usize,
    /// Routed clusters opened with no eligible row.
    pub clusters_skipped_empty: usize,
    /// Reads for exact scoring: full-precision rows and the DocIds they need.
    #[serde(flatten, serialize_with = "serialize_exact_io")]
    pub exact_io: VectorIoStats,
    /// The segment's located-path cap in matches; 0 with the located path off.
    pub located_cap: usize,
    /// Where this segment's layer-0 clusters came from.
    pub(crate) access_path: AccessPath,
    /// Live filter matches with a vector, on the located path.
    pub located_matches: usize,
    /// Live filter matches without a vector, on the located path.
    pub located_absent: usize,
    /// Clusters holding a located match.
    pub located_clusters: usize,
    /// Nanoseconds locating filter matches through the location map.
    pub locate_ns: u64,
    /// Reads of the location map.
    #[serde(flatten, serialize_with = "serialize_locate_io")]
    pub locate_io: VectorIoStats,
    /// Nanoseconds reading centroid rows for clusters with an unknown centroid score.
    pub centroid_ns: u64,
    /// Reads of centroid rows, one per row.
    #[serde(flatten, serialize_with = "serialize_centroid_io")]
    pub centroid_io: VectorIoStats,
    /// Per-layer counters of a quantized scan.
    #[serde(flatten)]
    pub(crate) layers: LayerProbeStatsSet,
    #[cfg(test)]
    #[serde(skip)]
    pub(crate) quantized_trace: ScanTrace,
    /// Rows scored at full precision, on every path.
    pub exact_rows: usize,
    /// Survivors of the last boundary dropped before the exact phase read them.
    pub exact_recheck_dropped: usize,
    /// Thresholds this segment's scan stored in the query participants' shared slot.
    pub cross_bound_publishes: usize,
    /// Nanoseconds initializing the scan.
    pub scan_init_ns: u64,
    /// Nanoseconds evaluating the filter.
    pub non_vector_search_ns: u64,
    /// Nanoseconds preparing the query.
    pub query_prep_ns: u64,
    /// Nanoseconds ranking clusters and gating rows.
    pub routing_ns: u64,
    /// Nanoseconds in full-precision admission or the flat scan, outside exact reads and scoring.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exact_scan_ns: Option<u64>,
    /// Nanoseconds assembling results, including unattributed time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result_assembly_ns: Option<u64>,
    /// Nanoseconds reading rows and DocIds for exact scoring.
    pub exact_fetch_ns: u64,
    /// Nanoseconds scoring rows exactly.
    pub exact_score_ns: u64,
    /// Rows the routed gate looked at.
    pub vectors_visited: usize,
    /// Rows the gate rejected by the filter.
    pub pruned_filter: usize,
    /// Rows the gate rejected as deleted.
    pub pruned_dead: usize,
    /// Clusters admitted with at least one row.
    pub postings_row: usize,
    /// Clusters opened that contributed no row.
    pub postings_skipped: usize,
    /// The router's counters, serialized as additive `routing_*` fields.
    #[serde(flatten, serialize_with = "serialize_routing")]
    pub routing: Option<RouterMetrics>,
    /// Centroids scored while ranking.
    pub routing_visited_count: usize,
    /// How the routed probe loop stopped.
    pub termination: ProbeTermination,
    /// Work units the probe loop charged. Held in `f64` so repeat probes sum without rounding
    /// back to the loop's `f32`.
    pub work_charged: f64,
    /// The work budget the probe loop ran against, in work units; 0 when no loop ran.
    pub work_budget: f64,
    /// Routed clusters assigned to this segment before probing; 0 for flat or located scans.
    pub planned_clusters: usize,
    /// Exact scores of this segment's results offered to the query's shared bound.
    pub shared_bound_offers: usize,
    /// Offers that moved the shared bound's k-th.
    pub shared_bound_tightenings: usize,
    /// Vector rows in the segment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segment_rows: Option<usize>,
    /// IVF clusters in the segment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segment_clusters: Option<usize>,
    /// Groups among the segment's hits under a distinct key; zero and omitted otherwise.
    #[serde(skip_serializing_if = "is_zero")]
    pub distinct_groups: usize,
    /// Rows whose distinct key was read.
    #[serde(skip_serializing_if = "is_zero")]
    pub distinct_key_reads: usize,
    /// Text or bytes keys decoded from the term dictionary and hashed.
    #[serde(skip_serializing_if = "is_zero")]
    pub distinct_term_decodes: usize,
    /// First offers to the bound whose key took a slot.
    #[serde(skip_serializing_if = "is_zero")]
    pub distinct_new: usize,
    /// First offers to the bound whose key was already held.
    #[serde(skip_serializing_if = "is_zero")]
    pub distinct_dup: usize,
    /// Extension rounds the probe ran after its own pass.
    #[serde(skip_serializing_if = "is_zero")]
    pub distinct_rounds: usize,
    /// Work units the extension rounds were granted.
    #[serde(skip_serializing_if = "is_zero_work")]
    pub distinct_extra_work: f64,
}

fn is_zero<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

fn is_zero_work(value: &f64) -> bool {
    *value == 0.0
}

// --- Segment report ---

/// What one segment search reports; its statistics are built from it once its measure ends.
pub(crate) enum SegmentReport {
    /// A segment without an IVF index: rows scored by the flat scan.
    Flat {
        rows_read: usize,
        distinct: DistinctReport,
    },
    /// Nothing could match; the located cap still reports.
    Empty { located_cap: usize },
    /// A routed IVF segment the global ranking gave no cluster: nothing was probed, but its plan
    /// and its router's work still report.
    Unplanned {
        plan: PlanReport,
        routing: Option<RouterMetrics>,
    },
    /// An IVF segment search: its plan, cluster source and scan. The scan's report is boxed, so
    /// the enum stays close to the size of its other variants.
    Ivf {
        plan: PlanReport,
        source: SourceReport,
        scan: Box<ScanReport>,
    },
}

impl ProbeStats {
    /// Statistics of one segment search from its report and the totals of its measure.
    pub(crate) fn new(report: SegmentReport, totals: StageTotals) -> Self {
        let mut stats = match report {
            SegmentReport::Flat {
                rows_read,
                distinct,
            } => {
                let mut stats = Self {
                    kind: SegmentScanKind::Flat,
                    exact_rows: rows_read,
                    exact_scan_ns: Some(0),
                    ..Self::default()
                };
                stats.record_distinct(distinct);
                stats.record_io(&totals);
                stats
            }
            SegmentReport::Empty { located_cap } => Self {
                kind: SegmentScanKind::Empty,
                located_cap,
                ..Self::default()
            },
            SegmentReport::Unplanned { plan, routing } => {
                let mut stats = Self {
                    kind: SegmentScanKind::Unplanned,
                    segment_rows: Some(plan.segment_rows),
                    segment_clusters: Some(plan.segment_clusters),
                    planned_clusters: plan.planned_clusters,
                    located_cap: plan.located_cap,
                    ..Self::default()
                };
                if let Some(routing) = routing {
                    stats.record_routing(routing);
                }
                stats
            }
            SegmentReport::Ivf { plan, source, scan } => Self::ivf(plan, source, *scan, &totals),
        };
        // Every segment search reports its result assembly, an empty one included.
        stats.result_assembly_ns = Some(0);
        stats.apply_timings(&totals);
        stats
    }

    /// Statistics of an IVF segment search from each stage's report, timings aside.
    fn ivf(plan: PlanReport, source: SourceReport, scan: ScanReport, totals: &StageTotals) -> Self {
        let full_precision = scan.layers.is_empty();
        let mut stats = Self {
            kind: SegmentScanKind::Ivf,
            candidates_scored: scan.candidates_scored,
            exact_rows: scan.exact_rows,
            exact_recheck_dropped: scan.exact_recheck_dropped,
            replication_dropped: scan.replication_dropped,
            cross_bound_publishes: scan.cross_bound_publishes,
            layers: LayerProbeStatsSet(
                scan.layers
                    .iter()
                    .enumerate()
                    .map(|(layer, report)| LayerProbeStats {
                        io: totals.io(VectorStage::LayerScan(layer as u8)),
                        scored: report.scored,
                        admission_pruned: report.admission_pruned,
                        survivors: report.survivors,
                        sparse_clusters: report.sparse_clusters,
                        full_clusters: report.full_clusters,
                        exact_clusters: report.exact_clusters,
                        exact_rows: report.exact_rows,
                        recheck_dropped: report.recheck_dropped,
                        ..LayerProbeStats::default()
                    })
                    .collect(),
            ),
            #[cfg(test)]
            quantized_trace: *scan.trace,
            exact_scan_ns: full_precision.then_some(0),
            segment_rows: Some(plan.segment_rows),
            segment_clusters: Some(plan.segment_clusters),
            planned_clusters: plan.planned_clusters,
            located_cap: plan.located_cap,
            ..Self::default()
        };
        stats.record_distinct(scan.distinct);
        match source {
            SourceReport::Router(routed) => stats.record_routed(routed),
            SourceReport::Matches(matches) => stats.record_matches(matches),
        }
        if scan.recall_reached {
            stats.termination = ProbeTermination::QuantizedRecall;
        }
        stats.record_io(totals);
        debug_assert_eq!(
            stats.centroid_io.reads, scan.centroid_reads as u64,
            "one read per centroid row"
        );
        stats
    }

    fn record_distinct(&mut self, report: DistinctReport) {
        self.distinct_groups = report.groups;
        self.distinct_key_reads = report.key_reads;
        self.distinct_term_decodes = report.term_decodes;
        self.distinct_new = report.new;
        self.distinct_dup = report.dup;
        self.distinct_rounds = report.rounds;
        self.distinct_extra_work = report.extra_work;
    }

    fn record_routed(&mut self, report: RouterReport) {
        let RouterReport {
            counters,
            routing,
            probe,
        } = report;
        self.layer0_eligible = counters.eligible;
        self.clusters_skipped_empty = counters.clusters_skipped_empty;
        self.vectors_visited = counters.vectors_visited;
        self.pruned_filter = counters.pruned_filter;
        self.pruned_dead = counters.pruned_dead;
        self.postings_row = counters.postings_row;
        self.postings_skipped = counters.postings_skipped;
        self.record_routing(routing);
        self.termination = probe.termination;
        self.work_charged = f64::from(probe.work_charged);
        self.work_budget = f64::from(probe.work_budget);
    }

    fn record_routing(&mut self, routing: RouterMetrics) {
        self.routing = Some(routing);
        self.routing_visited_count = match routing {
            RouterMetrics::Stacked {
                candidate_count, ..
            } => candidate_count,
            RouterMetrics::Exact { visited_count } => visited_count,
            RouterMetrics::QuantizedStacked {
                candidate_count, ..
            } => candidate_count,
        };
    }

    fn record_matches(&mut self, report: MatchReport) {
        self.access_path = AccessPath::Located;
        self.located_matches = report.matches;
        self.located_absent = report.absent;
        self.located_clusters = report.clusters;
        self.vectors_visited = report.matches + report.dead;
        self.pruned_dead = report.dead;
        self.postings_row = report.clusters;
        self.work_charged = f64::from(report.work_charged);
        self.work_budget = f64::from(report.work_budget);
    }

    fn record_io(&mut self, totals: &StageTotals) {
        let (fetch, score) = (
            totals.io(VectorStage::ExactFetch),
            totals.io(VectorStage::ExactScore),
        );
        self.exact_io = VectorIoStats {
            reads: fetch.reads + score.reads,
            bytes_read: fetch.bytes_read + score.bytes_read,
            storage_blocks: fetch.storage_blocks + score.storage_blocks,
        };
        self.locate_io = totals.io(VectorStage::Locate);
        self.centroid_io = totals.io(VectorStage::Centroid);
    }

    /// Sets every timing field from `totals`; optional timings stay absent when unset.
    fn apply_timings(&mut self, totals: &StageTotals) {
        self.scan_init_ns = totals.time_ns(VectorStage::ScanInit);
        self.non_vector_search_ns = totals.time_ns(VectorStage::NonVectorSearch);
        self.query_prep_ns = totals.time_ns(VectorStage::QueryPrep);
        self.routing_ns = totals.time_ns(VectorStage::Routing);
        self.locate_ns = totals.time_ns(VectorStage::Locate);
        self.centroid_ns = totals.time_ns(VectorStage::Centroid);
        self.exact_fetch_ns = totals.time_ns(VectorStage::ExactFetch);
        self.exact_score_ns = totals.time_ns(VectorStage::ExactScore);
        if let Some(exact_scan_ns) = self.exact_scan_ns.as_mut() {
            *exact_scan_ns = totals.time_ns(VectorStage::ExactScan);
        }
        if let Some(result_assembly_ns) = self.result_assembly_ns.as_mut() {
            *result_assembly_ns =
                totals.time_ns(VectorStage::ResultAssembly) + totals.time_ns(VectorStage::Other);
        }
        for (layer, stats) in self.layers.0.iter_mut().enumerate() {
            stats.scan_ns = totals.time_ns(VectorStage::LayerScan(layer as u8));
            stats.boundary_ns = totals.time_ns(VectorStage::Boundary(layer as u8));
        }
    }

    /// Records what the segment's exact scores did to the collector top-k.
    pub(crate) fn record_shared_offer(&mut self, merge: ExactMerge) {
        self.shared_bound_offers = merge.offers;
        self.shared_bound_tightenings = merge.tightenings;
    }

    /// Adds the result-assembly time of the merge, measured after the segment's statistics were
    /// built.
    pub(crate) fn add_assembly(&mut self, totals: &StageTotals) {
        let extra =
            totals.time_ns(VectorStage::ResultAssembly) + totals.time_ns(VectorStage::Other);
        self.result_assembly_ns = Some(self.result_assembly_ns.unwrap_or(0) + extra);
    }

    /// Zeroes every timing field, keeping which optional timings are present.
    #[cfg(test)]
    pub(crate) fn clear_stage_timings(&mut self) {
        self.apply_timings(&StageTotals::default());
    }

    /// Clusters the probe loop opened: `postings_row + postings_skipped`.
    #[inline]
    pub fn clusters_probed(&self) -> usize {
        self.postings_row + self.postings_skipped
    }

    /// Nanoseconds across every stage the segment search timed.
    pub fn elapsed_ns(&self) -> u64 {
        let layers = self.layers.0.iter().fold(0u64, |total, layer| {
            total
                .saturating_add(layer.scan_ns)
                .saturating_add(layer.boundary_ns)
        });
        [
            self.scan_init_ns,
            self.non_vector_search_ns,
            self.query_prep_ns,
            self.routing_ns,
            self.locate_ns,
            self.centroid_ns,
            self.exact_fetch_ns,
            self.exact_score_ns,
            self.exact_scan_ns.unwrap_or(0),
            self.result_assembly_ns.unwrap_or(0),
        ]
        .into_iter()
        .fold(layers, u64::saturating_add)
    }
}

// --- Repeat probes ---

/// Folding a later value of one counter into an earlier one.
trait Absorb {
    fn absorb(&mut self, later: Self);
}

impl Absorb for usize {
    fn absorb(&mut self, later: Self) {
        *self = self.saturating_add(later);
    }
}

impl Absorb for u64 {
    fn absorb(&mut self, later: Self) {
        *self = self.saturating_add(later);
    }
}

impl Absorb for f64 {
    fn absorb(&mut self, later: Self) {
        *self += later;
    }
}

/// An optional timing is present once either probe measured it.
impl Absorb for Option<u64> {
    fn absorb(&mut self, later: Self) {
        *self = match (*self, later) {
            (Some(earlier), Some(later)) => Some(earlier.saturating_add(later)),
            (earlier, None) => earlier,
            (None, later) => later,
        };
    }
}

impl Absorb for VectorIoStats {
    fn absorb(&mut self, later: Self) {
        self.reads.absorb(later.reads);
        self.bytes_read.absorb(later.bytes_read);
        self.storage_blocks.absorb(later.storage_blocks);
    }
}

impl Absorb for LayerProbeStats {
    fn absorb(&mut self, later: Self) {
        let LayerProbeStats {
            sign_word_fallbacks,
            io,
            scan_ns,
            boundary_ns,
            scored,
            admission_pruned,
            survivors,
            sparse_clusters,
            full_clusters,
            exact_clusters,
            exact_rows,
            recheck_dropped,
        } = later;
        self.sign_word_fallbacks.absorb(sign_word_fallbacks);
        self.io.absorb(io);
        self.scan_ns.absorb(scan_ns);
        self.boundary_ns.absorb(boundary_ns);
        self.scored.absorb(scored);
        self.admission_pruned.absorb(admission_pruned);
        self.survivors.absorb(survivors);
        self.sparse_clusters.absorb(sparse_clusters);
        self.full_clusters.absorb(full_clusters);
        self.exact_clusters.absorb(exact_clusters);
        self.exact_rows.absorb(exact_rows);
        self.recheck_dropped.absorb(recheck_dropped);
    }
}

/// Layers both probes reached add; layers only the later probe reached are appended.
impl Absorb for LayerProbeStatsSet {
    fn absorb(&mut self, later: Self) {
        for (index, layer) in later.0.into_iter().enumerate() {
            match self.0.get_mut(index) {
                Some(earlier) => earlier.absorb(layer),
                None => self.0.push(layer),
            }
        }
    }
}

/// Router counters add when both probes routed. A segment's router kind is fixed by its index,
/// so two probes of one segment never report different kinds; the later report wins if they do.
impl Absorb for Option<RouterMetrics> {
    fn absorb(&mut self, later: Self) {
        use RouterMetrics::{Exact, QuantizedStacked, Stacked};
        *self = match (*self, later) {
            (
                Some(Stacked {
                    candidate_count,
                    lists_scanned,
                    members_scored,
                }),
                Some(Stacked {
                    candidate_count: later_candidates,
                    lists_scanned: later_lists,
                    members_scored: later_members,
                }),
            ) => Some(Stacked {
                candidate_count: candidate_count.saturating_add(later_candidates),
                lists_scanned: lists_scanned.saturating_add(later_lists),
                members_scored: members_scored.saturating_add(later_members),
            }),
            (
                Some(QuantizedStacked {
                    candidate_count,
                    lists_scanned,
                    approximate_scored,
                    approximate_members_scored,
                    exact_scored,
                }),
                Some(QuantizedStacked {
                    candidate_count: later_candidates,
                    lists_scanned: later_lists,
                    approximate_scored: later_approximate,
                    approximate_members_scored: later_members,
                    exact_scored: later_exact,
                }),
            ) => Some(QuantizedStacked {
                candidate_count: candidate_count.saturating_add(later_candidates),
                lists_scanned: lists_scanned.saturating_add(later_lists),
                approximate_scored: approximate_scored.saturating_add(later_approximate),
                approximate_members_scored: approximate_members_scored
                    .saturating_add(later_members),
                exact_scored: exact_scored.saturating_add(later_exact),
            }),
            (
                Some(Exact { visited_count }),
                Some(Exact {
                    visited_count: later,
                }),
            ) => Some(Exact {
                visited_count: visited_count.saturating_add(later),
            }),
            (earlier, None) => earlier,
            (_, later) => later,
        };
    }
}

impl ProbeStats {
    /// Folds a later probe of the same segment into this one.
    ///
    /// Counters and timings add; `segment_rows` and `segment_clusters` describe the segment and
    /// keep the larger value; `termination` and `access_path` take the later probe's. The kind
    /// is `Ivf` once either probe searched clusters, otherwise the later probe's.
    pub fn absorb(&mut self, later: ProbeStats) {
        let ProbeStats {
            kind,
            candidates_scored,
            layer0_eligible,
            replication_dropped,
            clusters_skipped_empty,
            exact_io,
            located_cap,
            access_path,
            located_matches,
            located_absent,
            located_clusters,
            locate_ns,
            locate_io,
            centroid_ns,
            centroid_io,
            layers,
            #[cfg(test)]
            quantized_trace,
            exact_rows,
            exact_recheck_dropped,
            cross_bound_publishes,
            scan_init_ns,
            non_vector_search_ns,
            query_prep_ns,
            routing_ns,
            exact_scan_ns,
            result_assembly_ns,
            exact_fetch_ns,
            exact_score_ns,
            vectors_visited,
            pruned_filter,
            pruned_dead,
            postings_row,
            postings_skipped,
            routing,
            routing_visited_count,
            termination,
            work_charged,
            work_budget,
            planned_clusters,
            shared_bound_offers,
            shared_bound_tightenings,
            segment_rows,
            segment_clusters,
            distinct_groups,
            distinct_key_reads,
            distinct_term_decodes,
            distinct_new,
            distinct_dup,
            distinct_rounds,
            distinct_extra_work,
        } = later;
        if self.kind != SegmentScanKind::Ivf {
            self.kind = kind;
        }
        self.candidates_scored.absorb(candidates_scored);
        self.layer0_eligible.absorb(layer0_eligible);
        self.replication_dropped.absorb(replication_dropped);
        self.clusters_skipped_empty.absorb(clusters_skipped_empty);
        self.exact_io.absorb(exact_io);
        self.located_cap.absorb(located_cap);
        self.access_path = access_path;
        self.located_matches.absorb(located_matches);
        self.located_absent.absorb(located_absent);
        self.located_clusters.absorb(located_clusters);
        self.locate_ns.absorb(locate_ns);
        self.locate_io.absorb(locate_io);
        self.centroid_ns.absorb(centroid_ns);
        self.centroid_io.absorb(centroid_io);
        self.layers.absorb(layers);
        #[cfg(test)]
        {
            self.quantized_trace = quantized_trace;
        }
        self.exact_rows.absorb(exact_rows);
        self.exact_recheck_dropped.absorb(exact_recheck_dropped);
        self.cross_bound_publishes.absorb(cross_bound_publishes);
        self.scan_init_ns.absorb(scan_init_ns);
        self.non_vector_search_ns.absorb(non_vector_search_ns);
        self.query_prep_ns.absorb(query_prep_ns);
        self.routing_ns.absorb(routing_ns);
        self.exact_scan_ns.absorb(exact_scan_ns);
        self.result_assembly_ns.absorb(result_assembly_ns);
        self.exact_fetch_ns.absorb(exact_fetch_ns);
        self.exact_score_ns.absorb(exact_score_ns);
        self.vectors_visited.absorb(vectors_visited);
        self.pruned_filter.absorb(pruned_filter);
        self.pruned_dead.absorb(pruned_dead);
        self.postings_row.absorb(postings_row);
        self.postings_skipped.absorb(postings_skipped);
        self.routing.absorb(routing);
        self.routing_visited_count.absorb(routing_visited_count);
        self.termination = termination;
        self.work_charged.absorb(work_charged);
        self.work_budget.absorb(work_budget);
        self.planned_clusters.absorb(planned_clusters);
        self.shared_bound_offers.absorb(shared_bound_offers);
        self.shared_bound_tightenings
            .absorb(shared_bound_tightenings);
        self.segment_rows = self.segment_rows.max(segment_rows);
        self.segment_clusters = self.segment_clusters.max(segment_clusters);
        self.distinct_groups = self.distinct_groups.max(distinct_groups);
        self.distinct_key_reads.absorb(distinct_key_reads);
        self.distinct_term_decodes.absorb(distinct_term_decodes);
        self.distinct_new.absorb(distinct_new);
        self.distinct_dup.absorb(distinct_dup);
        self.distinct_rounds.absorb(distinct_rounds);
        self.distinct_extra_work.absorb(distinct_extra_work);
    }
}

// --- Summary across segments ---

/// One quantized layer's share of a [`ProbeSummary`].
#[derive(Debug, Default, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
struct LayerSummary {
    scored: u64,
    scan_ns: u64,
}

/// Vector search statistics summed over segments, each segment added once.
///
/// [`ProbeSummary::fields`] names every counter; displays and transports are built from it.
#[derive(Debug, Default, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProbeSummary {
    segments_ivf: u64,
    segments_flat: u64,
    segments_empty: u64,
    clusters_probed: u64,
    clusters_total: u64,
    stop_recall: u64,
    stop_budget: u64,
    stop_exhausted: u64,
    layers: Vec<LayerSummary>,
    rows_full_precision: u64,
    rows_flat: u64,
    rows_visited: u64,
    rows_pruned_filter: u64,
    rows_pruned_deleted: u64,
    access_routed: u64,
    access_located: u64,
    work_charged: f64,
    work_budget: f64,
    time_filter_ns: u64,
    time_routing_ns: u64,
    time_full_precision_fetch_ns: u64,
    time_full_precision_score_ns: u64,
    time_flat_scan_ns: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    distinct_groups: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    distinct_key_reads: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    distinct_term_decodes: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    distinct_new: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    distinct_dup: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    distinct_rounds: u64,
    #[serde(default, skip_serializing_if = "is_zero_work")]
    distinct_extra_work: f64,
}

/// A summed counter's value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProbeValue {
    /// A count of segments, clusters or rows.
    Count(u64),
    /// Probe work, in average-cluster units.
    Work(f64),
    /// Elapsed time in nanoseconds.
    Nanos(u64),
}

/// One named counter of a [`ProbeSummary`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeField {
    /// The counter's group, in title case, such as `Rows Scored`.
    pub group: &'static str,
    /// The counter's name within its group, in snake case, such as `quantized_layer_0`.
    pub name: String,
    /// The counter's value.
    pub value: ProbeValue,
    /// Whether the counter is a detail shown only on request.
    pub detail: bool,
}

const SEGMENTS: &str = "Segments";
const CLUSTERS: &str = "Clusters";
const STOP: &str = "Stop";
const ROWS_SCORED: &str = "Rows Scored";
const ROWS_VISITED: &str = "Rows Visited";
const ACCESS: &str = "Access";
const WORK: &str = "Work";
const TIME: &str = "Time";
const DISTINCT: &str = "Distinct";
const QUANTIZED_LAYER: &str = "quantized_layer_";

fn count(value: usize) -> u64 {
    value as u64
}

impl ProbeSummary {
    /// The group holding rows scored per layer, where a display shows the quantization schedule.
    pub const ROWS_SCORED: &'static str = ROWS_SCORED;

    /// Every group [`ProbeSummary::fields`] uses, in display order.
    pub const GROUPS: [&'static str; 9] = [
        SEGMENTS,
        CLUSTERS,
        STOP,
        ROWS_SCORED,
        ROWS_VISITED,
        ACCESS,
        WORK,
        TIME,
        DISTINCT,
    ];

    /// Adds one segment's final stats. A segment is added once.
    ///
    /// `Unplanned` segments count as IVF segments; stop reasons count `Ivf` searches only, since an
    /// unplanned segment ran no probe loop.
    pub fn add(&mut self, stats: &ProbeStats) {
        let ivf = match stats.kind {
            SegmentScanKind::Ivf | SegmentScanKind::Unplanned => {
                self.segments_ivf += 1;
                true
            }
            SegmentScanKind::Flat => {
                self.segments_flat += 1;
                false
            }
            SegmentScanKind::Empty => {
                self.segments_empty += 1;
                false
            }
        };
        if stats.kind == SegmentScanKind::Ivf {
            match stats.termination {
                ProbeTermination::QuantizedRecall => self.stop_recall += 1,
                ProbeTermination::Ceiling => self.stop_budget += 1,
                ProbeTermination::Exhausted => self.stop_exhausted += 1,
            }
        }
        if ivf {
            match stats.access_path {
                AccessPath::Routed => self.access_routed += 1,
                AccessPath::Located => self.access_located += 1,
            }
            self.rows_full_precision += count(stats.exact_rows);
        }
        if stats.kind == SegmentScanKind::Flat {
            self.rows_flat += count(stats.exact_rows);
            self.time_flat_scan_ns += stats.exact_scan_ns.unwrap_or(0);
        }
        self.clusters_probed += count(stats.clusters_probed());
        self.clusters_total += count(stats.segment_clusters.unwrap_or(0));
        self.ensure_layers(stats.layers.0.len());
        for (summary, layer) in self.layers.iter_mut().zip(&stats.layers.0) {
            summary.scored += count(layer.scored);
            summary.scan_ns += layer.scan_ns;
        }
        self.rows_visited += count(stats.vectors_visited);
        self.rows_pruned_filter += count(stats.pruned_filter);
        self.rows_pruned_deleted += count(stats.pruned_dead);
        self.work_charged += stats.work_charged;
        self.work_budget += stats.work_budget;
        self.time_filter_ns += stats.non_vector_search_ns;
        self.time_routing_ns += stats.routing_ns;
        self.time_full_precision_fetch_ns += stats.exact_fetch_ns;
        self.time_full_precision_score_ns += stats.exact_score_ns;
        self.distinct_groups += count(stats.distinct_groups);
        self.distinct_key_reads += count(stats.distinct_key_reads);
        self.distinct_term_decodes += count(stats.distinct_term_decodes);
        self.distinct_new += count(stats.distinct_new);
        self.distinct_dup += count(stats.distinct_dup);
        self.distinct_rounds += count(stats.distinct_rounds);
        self.distinct_extra_work += stats.distinct_extra_work;
    }

    /// Whether any segment searched with a distinct key.
    fn distinct(&self) -> bool {
        self.distinct_groups
            + self.distinct_key_reads
            + self.distinct_new
            + self.distinct_dup
            + self.distinct_rounds
            > 0
            || self.distinct_extra_work > 0.0
    }

    /// Adds a summary of other segments.
    pub fn merge(&mut self, other: &ProbeSummary) {
        for field in other.fields() {
            self.add_field(&field);
        }
    }

    /// Lists at least `layers` quantized layers in [`ProbeSummary::fields`], zero where no segment
    /// reached them.
    pub fn ensure_layers(&mut self, layers: usize) {
        if self.layers.len() < layers {
            self.layers.resize(layers, LayerSummary::default());
        }
    }

    /// Whether no segment was added.
    pub fn is_empty(&self) -> bool {
        self.segments_ivf + self.segments_flat + self.segments_empty == 0
    }

    /// Every counter with its group and name, in display order. The distinct counters are listed
    /// only for a distinct search.
    pub fn fields(&self) -> Vec<ProbeField> {
        let field = |group, name: &str, value, detail| ProbeField {
            group,
            name: name.to_string(),
            value,
            detail,
        };
        let layer = |index: usize| format!("{QUANTIZED_LAYER}{index}");
        let mut fields = vec![
            field(SEGMENTS, "ivf", ProbeValue::Count(self.segments_ivf), false),
            field(
                SEGMENTS,
                "flat",
                ProbeValue::Count(self.segments_flat),
                false,
            ),
            field(
                SEGMENTS,
                "empty",
                ProbeValue::Count(self.segments_empty),
                false,
            ),
            field(
                CLUSTERS,
                "probed",
                ProbeValue::Count(self.clusters_probed),
                false,
            ),
            field(
                CLUSTERS,
                "total",
                ProbeValue::Count(self.clusters_total),
                false,
            ),
            field(STOP, "recall", ProbeValue::Count(self.stop_recall), false),
            field(STOP, "budget", ProbeValue::Count(self.stop_budget), false),
            field(
                STOP,
                "exhausted",
                ProbeValue::Count(self.stop_exhausted),
                false,
            ),
        ];
        for (index, summary) in self.layers.iter().enumerate() {
            fields.push(field(
                ROWS_SCORED,
                &layer(index),
                ProbeValue::Count(summary.scored),
                false,
            ));
        }
        fields.extend([
            field(
                ROWS_SCORED,
                "full_precision",
                ProbeValue::Count(self.rows_full_precision),
                false,
            ),
            field(
                ROWS_SCORED,
                "flat",
                ProbeValue::Count(self.rows_flat),
                false,
            ),
            field(
                ROWS_VISITED,
                "total",
                ProbeValue::Count(self.rows_visited),
                true,
            ),
            field(
                ROWS_VISITED,
                "filter",
                ProbeValue::Count(self.rows_pruned_filter),
                true,
            ),
            field(
                ROWS_VISITED,
                "deleted",
                ProbeValue::Count(self.rows_pruned_deleted),
                true,
            ),
            field(
                ACCESS,
                "routed",
                ProbeValue::Count(self.access_routed),
                true,
            ),
            field(
                ACCESS,
                "located",
                ProbeValue::Count(self.access_located),
                true,
            ),
            field(WORK, "charged", ProbeValue::Work(self.work_charged), true),
            field(WORK, "budget", ProbeValue::Work(self.work_budget), true),
            field(TIME, "filter", ProbeValue::Nanos(self.time_filter_ns), true),
            field(
                TIME,
                "routing",
                ProbeValue::Nanos(self.time_routing_ns),
                true,
            ),
        ]);
        for (index, summary) in self.layers.iter().enumerate() {
            fields.push(field(
                TIME,
                &layer(index),
                ProbeValue::Nanos(summary.scan_ns),
                true,
            ));
        }
        fields.extend([
            field(
                TIME,
                "full_precision_fetch",
                ProbeValue::Nanos(self.time_full_precision_fetch_ns),
                true,
            ),
            field(
                TIME,
                "full_precision_score",
                ProbeValue::Nanos(self.time_full_precision_score_ns),
                true,
            ),
            field(
                TIME,
                "flat_scan",
                ProbeValue::Nanos(self.time_flat_scan_ns),
                true,
            ),
        ]);
        if self.distinct() {
            fields.extend([
                field(
                    DISTINCT,
                    "groups",
                    ProbeValue::Count(self.distinct_groups),
                    false,
                ),
                field(DISTINCT, "new", ProbeValue::Count(self.distinct_new), false),
                field(DISTINCT, "dup", ProbeValue::Count(self.distinct_dup), false),
                field(
                    DISTINCT,
                    "rounds",
                    ProbeValue::Count(self.distinct_rounds),
                    false,
                ),
                field(
                    DISTINCT,
                    "extra_work",
                    ProbeValue::Work(self.distinct_extra_work),
                    true,
                ),
                field(
                    DISTINCT,
                    "key_reads",
                    ProbeValue::Count(self.distinct_key_reads),
                    true,
                ),
                field(
                    DISTINCT,
                    "term_decodes",
                    ProbeValue::Count(self.distinct_term_decodes),
                    true,
                ),
            ]);
        }
        fields
    }

    /// The summary whose [`ProbeSummary::fields`] are `fields`, adding fields that repeat.
    /// Unknown fields are ignored.
    pub fn from_fields(fields: impl IntoIterator<Item = ProbeField>) -> Self {
        let mut summary = Self::default();
        for field in fields {
            summary.add_field(&field);
        }
        summary
    }

    /// Adds one named counter's value to the matching counter.
    fn add_field(&mut self, field: &ProbeField) {
        let (count, work, nanos) = match field.value {
            ProbeValue::Count(value) => (value, 0.0, 0),
            ProbeValue::Work(value) => (0, value, 0),
            ProbeValue::Nanos(value) => (0, 0.0, value),
        };
        let layer = field
            .name
            .strip_prefix(QUANTIZED_LAYER)
            .and_then(|index| index.parse::<usize>().ok());
        if let Some(index) = layer {
            self.ensure_layers(index + 1);
            match field.group {
                ROWS_SCORED => self.layers[index].scored += count,
                TIME => self.layers[index].scan_ns += nanos,
                _ => {}
            }
            return;
        }
        let target = match (field.group, field.name.as_str()) {
            (SEGMENTS, "ivf") => &mut self.segments_ivf,
            (SEGMENTS, "flat") => &mut self.segments_flat,
            (SEGMENTS, "empty") => &mut self.segments_empty,
            (CLUSTERS, "probed") => &mut self.clusters_probed,
            (CLUSTERS, "total") => &mut self.clusters_total,
            (STOP, "recall") => &mut self.stop_recall,
            (STOP, "budget") => &mut self.stop_budget,
            (STOP, "exhausted") => &mut self.stop_exhausted,
            (ROWS_SCORED, "full_precision") => &mut self.rows_full_precision,
            (ROWS_SCORED, "flat") => &mut self.rows_flat,
            (ROWS_VISITED, "total") => &mut self.rows_visited,
            (ROWS_VISITED, "filter") => &mut self.rows_pruned_filter,
            (ROWS_VISITED, "deleted") => &mut self.rows_pruned_deleted,
            (ACCESS, "routed") => &mut self.access_routed,
            (ACCESS, "located") => &mut self.access_located,
            (WORK, "charged") => {
                self.work_charged += work;
                return;
            }
            (WORK, "budget") => {
                self.work_budget += work;
                return;
            }
            (TIME, "filter") => &mut self.time_filter_ns,
            (TIME, "routing") => &mut self.time_routing_ns,
            (TIME, "full_precision_fetch") => &mut self.time_full_precision_fetch_ns,
            (TIME, "full_precision_score") => &mut self.time_full_precision_score_ns,
            (TIME, "flat_scan") => &mut self.time_flat_scan_ns,
            (DISTINCT, "groups") => &mut self.distinct_groups,
            (DISTINCT, "new") => &mut self.distinct_new,
            (DISTINCT, "dup") => &mut self.distinct_dup,
            (DISTINCT, "rounds") => &mut self.distinct_rounds,
            (DISTINCT, "key_reads") => &mut self.distinct_key_reads,
            (DISTINCT, "term_decodes") => &mut self.distinct_term_decodes,
            (DISTINCT, "extra_work") => {
                self.distinct_extra_work += work;
                return;
            }
            _ => return,
        };
        *target += count + nanos;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::vector::search::scan::LayerReport;
    use crate::vector::search::source::controller::ProbeOutcome;
    use crate::vector::search::source::router::RouterCounters;

    fn keys(stats: &ProbeStats) -> BTreeSet<String> {
        serde_json::to_value(stats)
            .unwrap()
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect()
    }

    fn routed() -> SourceReport {
        SourceReport::Router(RouterReport {
            counters: RouterCounters::default(),
            routing: RouterMetrics::Exact { visited_count: 7 },
            probe: ProbeOutcome::default(),
        })
    }

    const COMMON: &[&str] = &[
        "candidates_scored",
        "layer0_eligible",
        "clusters_skipped_empty",
        "exact_reads",
        "exact_bytes_read",
        "exact_storage_blocks",
        "located_cap",
        "access_path",
        "located_matches",
        "located_absent",
        "located_clusters",
        "locate_ns",
        "locate_reads",
        "locate_bytes_read",
        "locate_storage_blocks",
        "centroid_ns",
        "centroid_reads",
        "centroid_bytes_read",
        "centroid_storage_blocks",
        "exact_rows",
        "exact_recheck_dropped",
        "replication_dropped",
        "cross_bound_publishes",
        "scan_init_ns",
        "non_vector_search_ns",
        "query_prep_ns",
        "routing_ns",
        "result_assembly_ns",
        "exact_fetch_ns",
        "exact_score_ns",
        "vectors_visited",
        "pruned_filter",
        "pruned_dead",
        "postings_row",
        "postings_skipped",
        "routing_visited_count",
        "termination",
        "work_charged",
        "work_budget",
        "planned_clusters",
        "shared_bound_offers",
        "shared_bound_tightenings",
    ];

    fn expected(extra: &[&str], layers: usize) -> BTreeSet<String> {
        let mut keys: BTreeSet<String> = COMMON
            .iter()
            .chain(extra)
            .map(|key| key.to_string())
            .collect();
        for layer in 0..layers {
            for suffix in [
                "sign_word_fallbacks",
                "reads",
                "bytes_read",
                "storage_blocks",
                "scan_ns",
                "scored",
                "survivors",
                "sparse_clusters",
                "full_clusters",
                "exact_clusters",
                "exact_rows",
            ] {
                keys.insert(format!("layer{layer}_{suffix}"));
            }
            keys.insert(format!("boundary{layer}_ns"));
        }
        if layers > 0 {
            keys.insert("layer0_admission_pruned".to_string());
        }
        for layer in 1..layers {
            keys.insert(format!("layer{layer}_recheck_dropped"));
        }
        keys
    }

    /// The serialized keys of each kind of segment search: IO flattened per stage, layer keys only
    /// for a quantized scan, and optional keys only when set.
    #[test]
    fn probe_stats_keys() {
        let plan = PlanReport {
            segment_rows: 100,
            segment_clusters: 5,
            planned_clusters: 3,
            located_cap: 0,
        };
        let quantized = ScanReport {
            layers: vec![LayerReport::default(); 2],
            ..ScanReport::default()
        };
        let segment = [
            "segment_rows",
            "segment_clusters",
            "routing_kind",
            "routing_mode",
            "routing_exact_scored",
            "routing_candidate_count",
        ];
        let ivf = |scan| SegmentReport::Ivf {
            plan,
            source: routed(),
            scan: Box::new(scan),
        };
        let stats = ProbeStats::new(ivf(quantized), StageTotals::default());
        assert_eq!(keys(&stats), expected(&segment, 2));
        assert_eq!(serde_json::to_value(&stats).unwrap()["planned_clusters"], 3);
        let layer = stats.layers.get(1).unwrap();
        assert_eq!((layer.scan_ns(), layer.boundary_ns()), (0, 0));
        let full_precision = [&segment[..], &["exact_scan_ns"]].concat();
        assert_eq!(
            keys(&ProbeStats::new(
                ivf(ScanReport::default()),
                StageTotals::default()
            )),
            expected(&full_precision, 0)
        );
        let flat = ProbeStats::new(
            SegmentReport::Flat {
                rows_read: 3,
                distinct: DistinctReport::default(),
            },
            StageTotals::default(),
        );
        assert_eq!(keys(&flat), expected(&["exact_scan_ns"], 0));
        assert_eq!(serde_json::to_value(&flat).unwrap()["planned_clusters"], 0);
        let empty = ProbeStats::new(
            SegmentReport::Empty { located_cap: 0 },
            StageTotals::default(),
        );
        assert_eq!(keys(&empty), expected(&[], 0));
        assert_eq!(serde_json::to_value(&empty).unwrap()["planned_clusters"], 0);
        let unplanned = ProbeStats::new(
            SegmentReport::Unplanned {
                plan: PlanReport {
                    planned_clusters: 0,
                    ..plan
                },
                routing: Some(RouterMetrics::Exact { visited_count: 5 }),
            },
            StageTotals::default(),
        );
        assert_eq!(
            keys(&unplanned),
            expected(
                &[
                    "segment_rows",
                    "segment_clusters",
                    "routing_kind",
                    "routing_mode",
                    "routing_exact_scored",
                    "routing_candidate_count",
                ],
                0
            )
        );
        let json = serde_json::to_value(&unplanned).unwrap();
        assert_eq!(
            (&json["segment_clusters"], &json["planned_clusters"]),
            (&serde_json::json!(5), &serde_json::json!(0))
        );
        assert_eq!(json["routing_mode"], "flat");
        assert_eq!(json["access_path"], "Routed");
        assert_eq!(unplanned.routing_visited_count, 5);
    }

    #[test]
    fn routing_funnel_is_flat_and_separates_parent_scores_from_member_pruning() {
        let stats = ProbeStats {
            routing: Some(RouterMetrics::QuantizedStacked {
                candidate_count: 3,
                lists_scanned: 4,
                approximate_scored: 32,
                approximate_members_scored: 24,
                exact_scored: 6,
            }),
            ..ProbeStats::default()
        };
        let json = serde_json::to_value(&stats).unwrap();
        assert_eq!(json["routing_kind"], "quantized_stacked");
        assert_eq!(json["routing_mode"], "hierarchical");
        assert_eq!(json["routing_lists_scanned"], 4);
        assert_eq!(json["routing_approximate_scored"], 32);
        assert_eq!(json["routing_approximate_members_scored"], 24);
        assert_eq!(json["routing_approximate_pruned"], 18);
        assert_eq!(json["routing_exact_scored"], 6);
        assert_eq!(json["routing_exact_pruned"], 3);
        assert_eq!(json["routing_candidate_count"], 3);
        assert!(json.get("routing").is_none());

        let fallback = ProbeStats {
            routing: Some(RouterMetrics::QuantizedStacked {
                candidate_count: 3,
                lists_scanned: 0,
                approximate_scored: 0,
                approximate_members_scored: 0,
                exact_scored: 96,
            }),
            ..ProbeStats::default()
        };
        let json = serde_json::to_value(&fallback).unwrap();
        assert_eq!(json["routing_approximate_pruned"], 0);
        assert_eq!(json["routing_exact_scored"], 96);
        assert_eq!(json["routing_exact_pruned"], 93);
    }

    // --- Repeat probes and summaries ---

    fn plan() -> PlanReport {
        PlanReport {
            segment_rows: 100,
            segment_clusters: 5,
            planned_clusters: 3,
            located_cap: 0,
        }
    }

    /// A quantized IVF probe that opened `opened` clusters, one of them empty, and stopped on
    /// `termination`.
    fn ivf(opened: usize, termination: ProbeTermination) -> ProbeStats {
        let layer = |scored| LayerReport {
            scored,
            survivors: scored / 2,
            ..LayerReport::default()
        };
        let source = SourceReport::Router(RouterReport {
            counters: RouterCounters {
                postings_row: opened - 1,
                postings_skipped: 1,
                clusters_skipped_empty: 1,
                vectors_visited: 40,
                pruned_filter: 7,
                pruned_dead: 2,
                eligible: 31,
            },
            routing: RouterMetrics::QuantizedStacked {
                candidate_count: 3,
                lists_scanned: 2,
                approximate_scored: 30,
                approximate_members_scored: 20,
                exact_scored: 6,
            },
            probe: ProbeOutcome {
                termination,
                work_charged: 0.1,
                work_budget: 0.2,
            },
        });
        let scan = ScanReport {
            candidates_scored: 31,
            recall_reached: termination == ProbeTermination::QuantizedRecall,
            layers: vec![layer(31), layer(12)],
            exact_rows: 4,
            ..ScanReport::default()
        };
        let mut stats = ProbeStats::new(
            SegmentReport::Ivf {
                plan: plan(),
                source,
                scan: Box::new(scan),
            },
            StageTotals::default(),
        );
        stats.non_vector_search_ns = 11;
        stats.routing_ns = 13;
        stats.exact_fetch_ns = 17;
        stats.exact_score_ns = 19;
        stats.layers.0[0].scan_ns = 23;
        stats.layers.0[1].scan_ns = 29;
        stats
    }

    fn flat(rows_read: usize) -> ProbeStats {
        let mut stats = ProbeStats::new(
            SegmentReport::Flat {
                rows_read,
                distinct: DistinctReport::default(),
            },
            StageTotals::default(),
        );
        stats.exact_scan_ns = Some(31);
        stats
    }

    fn empty() -> ProbeStats {
        ProbeStats::new(
            SegmentReport::Empty { located_cap: 0 },
            StageTotals::default(),
        )
    }

    fn unplanned() -> ProbeStats {
        ProbeStats::new(
            SegmentReport::Unplanned {
                plan: PlanReport {
                    planned_clusters: 0,
                    ..plan()
                },
                routing: Some(RouterMetrics::Exact { visited_count: 5 }),
            },
            StageTotals::default(),
        )
    }

    fn located() -> ProbeStats {
        let mut stats = ProbeStats::new(
            SegmentReport::Ivf {
                plan: plan(),
                source: SourceReport::Matches(MatchReport {
                    matches: 6,
                    absent: 1,
                    clusters: 2,
                    dead: 1,
                    work_charged: 0.5,
                    work_budget: 1.0,
                }),
                scan: Box::new(ScanReport {
                    exact_rows: 6,
                    ..ScanReport::default()
                }),
            },
            StageTotals::default(),
        );
        stats.termination = ProbeTermination::Ceiling;
        stats
    }

    fn value(fields: &[ProbeField], group: &str, name: &str) -> ProbeValue {
        fields
            .iter()
            .find(|field| field.group == group && field.name == name)
            .unwrap_or_else(|| panic!("{group} {name}"))
            .value
    }

    /// Each kind of segment search lands in its own counters.
    #[test]
    fn summary_adds_each_kind() {
        let mut summary = ProbeSummary::default();
        for stats in [
            ivf(4, ProbeTermination::QuantizedRecall),
            flat(9),
            empty(),
            unplanned(),
            located(),
        ] {
            summary.add(&stats);
        }
        let fields = summary.fields();
        let count = |group, name| value(&fields, group, name);
        use ProbeValue::{Count, Nanos, Work};
        assert_eq!(count("Segments", "ivf"), Count(3));
        assert_eq!(count("Segments", "flat"), Count(1));
        assert_eq!(count("Segments", "empty"), Count(1));
        assert_eq!(count("Clusters", "probed"), Count(4 + 2));
        assert_eq!(count("Clusters", "total"), Count(5 * 3));
        assert_eq!(count("Stop", "recall"), Count(1));
        assert_eq!(count("Stop", "budget"), Count(1));
        assert_eq!(count("Stop", "exhausted"), Count(0));
        assert_eq!(count("Rows Scored", "quantized_layer_0"), Count(31));
        assert_eq!(count("Rows Scored", "quantized_layer_1"), Count(12));
        assert_eq!(count("Rows Scored", "full_precision"), Count(4 + 6));
        assert_eq!(count("Rows Scored", "flat"), Count(9));
        assert_eq!(count("Rows Visited", "total"), Count(40 + 7));
        assert_eq!(count("Rows Visited", "filter"), Count(7));
        assert_eq!(count("Rows Visited", "deleted"), Count(2 + 1));
        assert_eq!(count("Access", "routed"), Count(2));
        assert_eq!(count("Access", "located"), Count(1));
        assert_eq!(
            count("Work", "charged"),
            Work(f64::from(0.1f32) + f64::from(0.5f32))
        );
        assert_eq!(count("Time", "filter"), Nanos(11));
        assert_eq!(count("Time", "quantized_layer_1"), Nanos(29));
        assert_eq!(count("Time", "full_precision_fetch"), Nanos(17));
        assert_eq!(count("Time", "flat_scan"), Nanos(31));
        assert!(!summary.is_empty());
        assert!(ProbeSummary::default().is_empty());
    }

    /// A repeat probe adds counters, keeps the segment's size and takes the later stop reason.
    #[test]
    fn absorb_folds_repeat_probes() {
        let mut stats = unplanned();
        stats.absorb(ivf(4, ProbeTermination::Ceiling));
        stats.absorb(ivf(3, ProbeTermination::QuantizedRecall));
        assert_eq!(stats.kind, SegmentScanKind::Ivf);
        assert_eq!(stats.termination, ProbeTermination::QuantizedRecall);
        assert_eq!(stats.clusters_probed(), 4 + 3);
        assert_eq!(stats.candidates_scored, 62);
        assert_eq!(stats.layers.get(1).unwrap().scored(), 24);
        assert_eq!(stats.layers.get(0).unwrap().scan_ns(), 46);
        assert_eq!(stats.segment_clusters, Some(5));
        assert_eq!(stats.planned_clusters, 6);
        assert_eq!(stats.work_charged, 2.0 * f64::from(0.1f32));
        assert_eq!(stats.result_assembly_ns, Some(0));
        assert_eq!(stats.elapsed_ns(), 2 * (11 + 13 + 17 + 19 + 23 + 29));
        let json = serde_json::to_value(&stats).unwrap();
        assert_eq!(json["routing_kind"], "quantized_stacked");
        assert_eq!(json["routing_approximate_pruned"], 28);
        assert_eq!(json["routing_exact_pruned"], 6);

        let mut flat = flat(9);
        flat.absorb(self::flat(2));
        assert_eq!(flat.kind, SegmentScanKind::Flat);
        assert_eq!((flat.exact_rows, flat.exact_scan_ns), (11, Some(62)));
        assert_eq!(flat.segment_rows, None);

        let mut saturated = ProbeStats {
            candidates_scored: usize::MAX,
            ..ProbeStats::default()
        };
        saturated.absorb(ProbeStats {
            candidates_scored: 1,
            ..ProbeStats::default()
        });
        assert_eq!(saturated.candidates_scored, usize::MAX);
    }

    /// Summing two halves and merging them equals summing every segment at once.
    #[test]
    fn merge_of_halves_equals_adding_all() {
        let segments = [
            flat(9),
            ivf(4, ProbeTermination::Exhausted),
            empty(),
            located(),
            unplanned(),
            ivf(2, ProbeTermination::Ceiling),
        ];
        let mut all = ProbeSummary::default();
        segments.iter().for_each(|stats| all.add(stats));
        let (left, right) = segments.split_at(2);
        let mut merged = ProbeSummary::default();
        left.iter().for_each(|stats| merged.add(stats));
        let mut other = ProbeSummary::default();
        right.iter().for_each(|stats| other.add(stats));
        merged.merge(&other);
        assert_eq!(merged, all);
    }

    /// The counter names, in display order, with their detail flag.
    #[test]
    fn fields_are_named() {
        let mut summary = ProbeSummary::default();
        summary.ensure_layers(2);
        let names: Vec<_> = summary
            .fields()
            .into_iter()
            .map(|field| (field.group, field.name, field.detail))
            .collect();
        let expected = [
            ("Segments", "ivf", false),
            ("Segments", "flat", false),
            ("Segments", "empty", false),
            ("Clusters", "probed", false),
            ("Clusters", "total", false),
            ("Stop", "recall", false),
            ("Stop", "budget", false),
            ("Stop", "exhausted", false),
            ("Rows Scored", "quantized_layer_0", false),
            ("Rows Scored", "quantized_layer_1", false),
            ("Rows Scored", "full_precision", false),
            ("Rows Scored", "flat", false),
            ("Rows Visited", "total", true),
            ("Rows Visited", "filter", true),
            ("Rows Visited", "deleted", true),
            ("Access", "routed", true),
            ("Access", "located", true),
            ("Work", "charged", true),
            ("Work", "budget", true),
            ("Time", "filter", true),
            ("Time", "routing", true),
            ("Time", "quantized_layer_0", true),
            ("Time", "quantized_layer_1", true),
            ("Time", "full_precision_fetch", true),
            ("Time", "full_precision_score", true),
            ("Time", "flat_scan", true),
        ]
        .map(|(group, name, detail)| (group, name.to_string(), detail));
        assert_eq!(names, expected);
        let groups: Vec<_> = names.iter().map(|(group, ..)| *group).collect();
        assert!(ProbeSummary::GROUPS
            .iter()
            .filter(|&&group| group != DISTINCT)
            .all(|group| groups.contains(group)));
    }

    /// A distinct search lists its counters in their own group, and they round-trip.
    #[test]
    fn distinct_fields_are_listed_for_a_distinct_search() {
        let mut stats = flat(9);
        stats.distinct_groups = 3;
        stats.distinct_key_reads = 9;
        stats.distinct_new = 3;
        stats.distinct_dup = 6;
        stats.distinct_rounds = 1;
        stats.distinct_extra_work = 2.5;
        let mut summary = ProbeSummary::default();
        summary.add(&stats);
        let distinct: Vec<_> = summary
            .fields()
            .into_iter()
            .filter(|field| field.group == DISTINCT)
            .map(|field| (field.name, field.value))
            .collect();
        assert_eq!(
            distinct,
            [
                ("groups", ProbeValue::Count(3)),
                ("new", ProbeValue::Count(3)),
                ("dup", ProbeValue::Count(6)),
                ("rounds", ProbeValue::Count(1)),
                ("extra_work", ProbeValue::Work(2.5)),
                ("key_reads", ProbeValue::Count(9)),
                ("term_decodes", ProbeValue::Count(0)),
            ]
            .map(|(name, value)| (name.to_string(), value))
        );
        assert_eq!(ProbeSummary::from_fields(summary.fields()), summary);
        assert!(!ProbeSummary::default()
            .fields()
            .iter()
            .any(|field| field.group == DISTINCT));
        let json = serde_json::to_string(&summary).unwrap();
        assert_eq!(
            serde_json::from_str::<ProbeSummary>(&json).unwrap(),
            summary
        );
        let ungrouped = serde_json::to_string(&ProbeSummary::default()).unwrap();
        assert!(!ungrouped.contains("distinct"), "{ungrouped}");
    }

    /// A summary rebuilt from its fields equals the summary.
    #[test]
    fn fields_round_trip() {
        let mut summary = ProbeSummary::default();
        for stats in [
            ivf(4, ProbeTermination::QuantizedRecall),
            flat(9),
            empty(),
            located(),
        ] {
            summary.add(&stats);
        }
        assert_eq!(ProbeSummary::from_fields(summary.fields()), summary);
        assert_eq!(
            ProbeSummary::from_fields(ProbeSummary::default().fields()),
            ProbeSummary::default()
        );
    }
}
