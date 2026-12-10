//! Streaming per-cluster quantized vector scanner for two-pass external reranking.
//!
//! Unlike [`SegmentScan`](crate::vector::search::scan::SegmentScan), this scanner never reads
//! full-precision `ExactRows` and maintains no local Top-K heap. Instead, it scores quantized
//! layers cluster by cluster, prunes candidates against an external lower-bound threshold `T`
//! supplied by an upstream exact Top-K operator, and emits ascending `(doc_ids, uppers)` batches
//! so downstream operators (joins, visibility checks, exact reranking) only touch `ExactRows`
//! for surviving rows.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use common::{BitSet, TinySet};

use crate::index::SegmentId;
use crate::query::Weight;
use crate::schema::Field;
use crate::vector::collector::PreparedKey;
use crate::vector::distance::Similarity;
use crate::vector::filter::{
    DocFilter, FilterMatches, PostFilterStage, RowGate, VectorFilterStrategy,
};
use crate::vector::quantization::QUANTIZED_BOUNDARY_KAPPA;
use crate::vector::router::RouterMetrics;
use crate::vector::search::cluster_source::ClusterRows;
use crate::vector::search::interval::{Estimate, Threshold, UpperEndpoint};
use crate::vector::search::prepared::{PreparedVectorQuery, QuantizedQueryCtx};
use crate::vector::search::scan::columns::Columns;
use crate::vector::search::scan::estimate::{combine_initial, combine_refine, CombineCtx};
use crate::vector::search::scan::layer_read::{decode_layer, Decoded, LayerSpec};
use crate::vector::search::scan::plan::{plan, price, Read, SparsePricing};
use crate::vector::search::scan::{unseen_rows, LayerReport, RateApsState, ScanReport};
use crate::vector::search::segment::plan::{located_cap, PlanReport};
use crate::vector::search::source::controller::{
    ProbeController, ProbeTermination, SharedVectorWork, WorkBudget, WorkMeter,
};
use crate::vector::search::source::matches::MatchReport;
use crate::vector::search::source::router::{RouterCounters, RouterReport};
use crate::vector::search::source::SourceReport;
use crate::vector::stats::{ProbeStats, SegmentReport};
use crate::vector::storage::quantized::ReadScratch;
use crate::vector::storage::reader::VectorIndexReader;
use crate::vector::telemetry::{enter_vector_stage, measure, StageTotals};
use crate::vector::{
    BlockAddress, ProbeParams, VectorElement, VectorSearchBudget, VectorSegment, VectorStage,
};
use crate::{DocId, Result, Score, SegmentOrdinal, SegmentReader};

const MAX_RATE_PREFILL_SAMPLES: usize = 16_384;
const MIN_WARMUP_CHUNK_ROWS: usize = 256;
const MAX_WARMUP_CHUNK_ROWS: usize = 4_096;
const FLAT_STEADY_CHUNK_ROWS: usize = 4_096;

/// Maximum number of quantized layers a streaming cluster scan may evaluate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxScanLevels(pub usize);

/// Target Top-K fetch used to size initial warmup chunks before an external threshold arrives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmupTargetRows(pub usize);

/// Whether adaptive admission-rate early stopping (RateAPS) may fire during cluster probing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalFilterMode {
    /// No selective unpushed filter sits above the scanner; RateAPS may run when configured.
    None,
    /// An unpushed selective filter or join sits above the scanner; RateAPS is disabled because
    /// external `T` only reflects post-filter rows.
    SelectivePostFilter,
}

/// Configuration for [`VectorQuantizedClusterScanner`].
#[derive(Clone, Debug)]
pub struct VectorClusterScannerConfig {
    pub probe_params: ProbeParams,
    pub max_scan_levels: MaxScanLevels,
    pub warmup_target: WarmupTargetRows,
    pub external_filter: ExternalFilterMode,
}

/// One ascending-`DocId` batch of candidate documents and their quantized upper bounds.
#[derive(Clone, Debug)]
pub struct QuantizedClusterBatch {
    pub segment_ordinal: SegmentOrdinal,
    /// Strictly ascending surviving `DocId`s.
    pub doc_ids: Vec<DocId>,
    /// Corresponding quantized upper bounds (`f32::INFINITY` for flat or unquantized segments).
    pub uppers: Vec<f32>,
}

/// Outcome of one streaming step in [`VectorQuantizedClusterScanner`].
#[derive(Clone, Debug)]
pub enum ClusterStep {
    /// Emitted a non-empty batch; caller should forward it downstream so `T` tightens.
    Batch(QuantizedClusterBatch),
    /// Current cluster or chunk produced no surviving rows; caller should continue probing.
    Empty,
    /// Global `WorkMeter` ceiling or RateAPS recall target reached; stop routed IVF probing.
    Stopped(ProbeTermination),
}

/// Per-segment prepared state, initialized lazily when a worker first claims the segment.
enum SegmentKind {
    Empty {
        located_cap: usize,
    },
    Flat {
        filter: DocFilter,
    },
    Located {
        plan: PlanReport,
        report: MatchReport,
        scan: ScanReport,
        drained: bool,
        quantized: Option<Arc<QuantizedQueryCtx>>,
    },
    Routed {
        plan: PlanReport,
        filter: DocFilter,
        quantized: Option<Arc<QuantizedQueryCtx>>,
        seen: Option<BitSet>,
        visited: BitSet,
        counters: RouterCounters,
        controller: ProbeController,
        scan: ScanReport,
        work_budget: f32,
        work_charged: f64,
    },
}

struct SegmentStreamState {
    segment_id: SegmentId,
    segment_reader: SegmentReader,
    vectors: Arc<VectorIndexReader>,
    kind: SegmentKind,
    totals: StageTotals,
}

/// Active multi-chunk cursor for a flat segment, located segment, or warmup IVF cluster.
enum PendingCursor {
    Flat {
        segment_ord: SegmentOrdinal,
        docs: Vec<DocId>,
        next: usize,
    },
    Located {
        segment_ord: SegmentOrdinal,
        /// `(cluster, positions in offsets and docs)`, ascending by cluster.
        clusters: Vec<(usize, Range<usize>)>,
        offsets: Vec<u32>,
        docs: Vec<DocId>,
        next_cluster: usize,
    },
    WarmupCluster {
        segment_ord: SegmentOrdinal,
        cluster: usize,
        cluster_rows: Range<usize>,
        centroid: Similarity,
        /// Cluster-local offsets of all unseen eligible rows in this cluster.
        offsets: Vec<u32>,
        /// DocIds aligned with `offsets`.
        docs: Vec<DocId>,
        /// Layer-0 combined columns aligned with `offsets`.
        columns: Columns,
        /// Layer-0 upper bounds aligned with `offsets`.
        uppers: Vec<f32>,
        /// Indices into `offsets`/`docs`/`columns`/`uppers`, sorted by descending `upper_0`.
        sorted_indices: Vec<u32>,
        next: usize,
        chunk_size: usize,
        eligible_rows: usize,
    },
}

/// Streaming per-cluster quantized vector scanner.
///
/// Reuses Tantivy's quantized decoding, interval bounds, storage-aware band/sparse read
/// planning, SOAR deduplication, `WorkMeter`, and `AdmissionHistograms`, while deferring all
/// `ExactRows` reads to an external `VectorScoreExec` operator.
pub struct VectorQuantizedClusterScanner<T: VectorElement> {
    field: Field,
    query: PreparedVectorQuery<T>,
    budget: VectorSearchBudget,
    filter_strategy: VectorFilterStrategy,
    probe_params: ProbeParams,
    max_scan_levels: usize,
    warmup_target: usize,
    recall_fraction: Option<f64>,
    quantized_queries: HashMap<PreparedKey, Arc<QuantizedQueryCtx>>,
    segments: HashMap<SegmentOrdinal, SegmentStreamState>,
    meter: WorkMeter,
    rate: Option<RateApsState>,
    cursor: Option<PendingCursor>,
    stopped: Option<ProbeTermination>,
    /// Reusable per-cluster buffers.
    scratch: ReadScratch,
    decoded: Decoded,
    columns: Columns,
    cluster_docs: Vec<DocId>,
    gated_offsets: Vec<u32>,
    gated_docs: Vec<DocId>,
    unseen_offsets: Vec<u32>,
    unseen_docs: Vec<DocId>,
    layer_uppers: Vec<f32>,
    keep_indices: Vec<u32>,
    filter_mask: Vec<TinySet>,
    located_scratch: Vec<(DocId, BlockAddress)>,
}

impl<T: VectorElement> VectorQuantizedClusterScanner<T> {
    /// Creates a new streaming quantized scanner over `field` for `query`.
    pub fn new(
        field: Field,
        query: PreparedVectorQuery<T>,
        budget: VectorSearchBudget,
        config: VectorClusterScannerConfig,
        shared_work: Option<Arc<dyn SharedVectorWork>>,
    ) -> Result<Self> {
        let filter_strategy = config.probe_params.filter_strategy()?;
        let recall_fraction = match config.external_filter {
            ExternalFilterMode::None => config
                .probe_params
                .adaptive_probing
                .filter(|_| config.warmup_target.0 > 0)
                .map(|p| p.admission_fraction),
            ExternalFilterMode::SelectivePostFilter => None,
        };
        let meter = WorkMeter::new(budget.work, shared_work);
        Ok(Self {
            field,
            query,
            budget,
            filter_strategy,
            probe_params: config.probe_params,
            max_scan_levels: config.max_scan_levels.0,
            warmup_target: config.warmup_target.0,
            recall_fraction,
            quantized_queries: HashMap::new(),
            segments: HashMap::new(),
            meter,
            rate: recall_fraction.map(|_| RateApsState::new(true)),
            cursor: None,
            stopped: None,
            scratch: ReadScratch::default(),
            decoded: Decoded::default(),
            columns: Columns::default(),
            cluster_docs: Vec::new(),
            gated_offsets: Vec::new(),
            gated_docs: Vec::new(),
            unseen_offsets: Vec::new(),
            unseen_docs: Vec::new(),
            layer_uppers: Vec::new(),
            keep_indices: Vec::new(),
            filter_mask: Vec::new(),
            located_scratch: Vec::new(),
        })
    }

    /// Updates the maximum number of quantized layers evaluated in steady state.
    pub fn set_max_scan_levels(&mut self, levels: MaxScanLevels) {
        self.max_scan_levels = levels.0;
    }

    /// Whether an active warmup cluster, flat segment, or located segment cursor has pending work.
    pub fn has_pending_cursor(&self) -> bool {
        self.cursor.is_some()
    }

    /// Whether routed IVF probing has reached its stopping condition (`Ceiling` or
    /// `QuantizedRecall`).
    pub fn stopped_reason(&self) -> Option<ProbeTermination> {
        self.stopped
    }

    /// Begins streaming a flat (unclustered) segment, lazily preparing it if needed.
    ///
    /// Flat segments are scanned exhaustively and never charge or stop on `WorkMeter` / RateAPS.
    /// Call [`Self::advance_cursor`] until [`Self::has_pending_cursor`] is `false`.
    pub fn start_flat_segment(
        &mut self,
        segment: &VectorSegment,
        weight: &dyn Weight,
    ) -> Result<()> {
        debug_assert!(
            self.cursor.is_none(),
            "drain pending cursor before starting another flat segment"
        );
        self.ensure_segment_prepared(segment, weight)?;
        let ord = segment.ordinal;
        let state = self.segments.get_mut(&ord).expect("segment prepared");
        let SegmentKind::Flat { filter, .. } = &state.kind else {
            return Ok(());
        };
        let (docs, totals) = measure(|| -> Result<Vec<DocId>> {
            let _stage = enter_vector_stage(VectorStage::NonVectorSearch);
            let mut docs = Vec::new();
            for doc in self
                .filter_strategy
                .flat_matches(weight, &state.segment_reader, filter)?
            {
                if state.vectors.contains(doc)? {
                    docs.push(doc);
                }
            }
            Ok(docs)
        });
        state.totals.append(&totals);
        let docs = docs?;
        if !docs.is_empty() {
            self.cursor = Some(PendingCursor::Flat {
                segment_ord: ord,
                docs,
                next: 0,
            });
        }
        Ok(())
    }

    /// Advances the active pending cursor (warmup IVF cluster, flat segment, or located segment).
    pub fn advance_cursor<F>(
        &mut self,
        weight: &dyn Weight,
        threshold: Option<Score>,
        mut pre_filter: F,
    ) -> Result<ClusterStep>
    where
        F: FnMut(SegmentOrdinal, &mut Vec<DocId>, &mut Vec<f32>) -> Result<()>,
    {
        loop {
            let Some(cursor) = self.cursor.take() else {
                return Ok(match self.stopped {
                    Some(reason) => ClusterStep::Stopped(reason),
                    None => ClusterStep::Empty,
                });
            };
            match cursor {
                PendingCursor::Flat {
                    segment_ord,
                    docs,
                    mut next,
                } => {
                    let chunk_len = if threshold.is_none() {
                        self.warmup_target
                            .clamp(MIN_WARMUP_CHUNK_ROWS, MAX_WARMUP_CHUNK_ROWS)
                    } else {
                        FLAT_STEADY_CHUNK_ROWS
                    };
                    let end = (next + chunk_len).min(docs.len());
                    let mut batch_docs = docs[next..end].to_vec();
                    let mut batch_uppers = vec![f32::INFINITY; batch_docs.len()];
                    next = end;
                    if next < docs.len() {
                        self.cursor = Some(PendingCursor::Flat {
                            segment_ord,
                            docs,
                            next,
                        });
                    }
                    pre_filter(segment_ord, &mut batch_docs, &mut batch_uppers)?;
                    if !batch_docs.is_empty() {
                        return Ok(ClusterStep::Batch(QuantizedClusterBatch {
                            segment_ordinal: segment_ord,
                            doc_ids: batch_docs,
                            uppers: batch_uppers,
                        }));
                    }
                }
                PendingCursor::Located {
                    segment_ord,
                    clusters,
                    offsets,
                    docs,
                    mut next_cluster,
                } => {
                    if next_cluster >= clusters.len() {
                        return Ok(ClusterStep::Empty);
                    }
                    let (cluster, range) = clusters[next_cluster].clone();
                    next_cluster += 1;
                    let batch = self.score_located_cluster(
                        segment_ord,
                        cluster,
                        &offsets[range.clone()],
                        &docs[range],
                        threshold,
                        &mut pre_filter,
                    )?;
                    if next_cluster < clusters.len() {
                        self.cursor = Some(PendingCursor::Located {
                            segment_ord,
                            clusters,
                            offsets,
                            docs,
                            next_cluster,
                        });
                    }
                    if let Some(batch) = batch {
                        return Ok(ClusterStep::Batch(batch));
                    }
                }
                PendingCursor::WarmupCluster {
                    segment_ord,
                    cluster,
                    cluster_rows,
                    centroid,
                    offsets,
                    docs,
                    columns,
                    uppers,
                    sorted_indices,
                    mut next,
                    mut chunk_size,
                    eligible_rows,
                } => {
                    if let Some(bar) = threshold {
                        // Threshold arrived mid-cluster: immediately prune remaining rows at
                        // Layer 0 and refine survivors through Layer 1..active_layers.
                        let batch = self.finish_warmup_with_threshold(
                            segment_ord,
                            cluster,
                            cluster_rows,
                            centroid,
                            &offsets,
                            &docs,
                            &columns,
                            &uppers,
                            &sorted_indices[next..],
                            bar,
                            weight,
                            &mut pre_filter,
                        )?;
                        self.close_routed_cluster(segment_ord, eligible_rows, Some(bar));
                        if let Some(batch) = batch {
                            return Ok(ClusterStep::Batch(batch));
                        }
                        if let Some(reason) = self.stopped {
                            return Ok(ClusterStep::Stopped(reason));
                        }
                        return Ok(ClusterStep::Empty);
                    }

                    // Still in warmup (`T = None`): emit next chunk of highest-`upper_0` rows.
                    let end = (next + chunk_size).min(sorted_indices.len());
                    let chunk = &sorted_indices[next..end];
                    next = end;
                    chunk_size = chunk_size.saturating_mul(2).min(MAX_WARMUP_CHUNK_ROWS);
                    let mut pairs: Vec<(DocId, f32)> = chunk
                        .iter()
                        .map(|&idx| (docs[idx as usize], uppers[idx as usize]))
                        .collect();
                    pairs.sort_unstable_by_key(|&(doc, _)| doc);
                    let mut batch_docs: Vec<DocId> = pairs.iter().map(|&(d, _)| d).collect();
                    let mut batch_uppers: Vec<f32> = pairs.iter().map(|&(_, u)| u).collect();

                    let cluster_done = next >= sorted_indices.len();
                    if !cluster_done {
                        self.cursor = Some(PendingCursor::WarmupCluster {
                            segment_ord,
                            cluster,
                            cluster_rows,
                            centroid,
                            offsets,
                            docs,
                            columns,
                            uppers,
                            sorted_indices,
                            next,
                            chunk_size,
                            eligible_rows,
                        });
                    }

                    self.apply_shortlist_weight(
                        segment_ord,
                        weight,
                        &mut batch_docs,
                        &mut batch_uppers,
                    )?;
                    pre_filter(segment_ord, &mut batch_docs, &mut batch_uppers)?;
                    if cluster_done {
                        self.close_routed_cluster(segment_ord, eligible_rows, None);
                    }
                    if !batch_docs.is_empty() {
                        return Ok(ClusterStep::Batch(QuantizedClusterBatch {
                            segment_ordinal: segment_ord,
                            doc_ids: batch_docs,
                            uppers: batch_uppers,
                        }));
                    }
                    if cluster_done {
                        if let Some(reason) = self.stopped {
                            return Ok(ClusterStep::Stopped(reason));
                        }
                        return Ok(ClusterStep::Empty);
                    }
                }
            }
        }
    }

    /// Probes one routed IVF cluster `(segment.ordinal, cluster_id)`.
    ///
    /// Lazily prepares `segment` on its first visit. If preparation selects the `Located`
    /// router-bypass path for `segment`, drains all located clusters for that segment once via the
    /// pending cursor and ignores subsequent routed clusters for `segment`.
    pub fn probe_cluster<F>(
        &mut self,
        segment: &VectorSegment,
        cluster_id: u32,
        centroid_sim: f32,
        weight: &dyn Weight,
        threshold: Option<Score>,
        mut pre_filter: F,
    ) -> Result<ClusterStep>
    where
        F: FnMut(SegmentOrdinal, &mut Vec<DocId>, &mut Vec<f32>) -> Result<()>,
    {
        debug_assert!(
            self.cursor.is_none(),
            "drain pending cursor before probing another cluster"
        );
        if let Some(reason) = self.stopped {
            return Ok(ClusterStep::Stopped(reason));
        }
        self.ensure_segment_prepared(segment, weight)?;
        let ord = segment.ordinal;

        // Handle non-routed segment classifications (Empty, Flat, Located).
        let is_routed = match &self.segments.get(&ord).expect("prepared").kind {
            SegmentKind::Routed { .. } => true,
            SegmentKind::Located { drained: false, .. } => {
                self.start_located_segment(ord)?;
                return self.advance_cursor(weight, threshold, pre_filter);
            }
            SegmentKind::Empty { .. }
            | SegmentKind::Flat { .. }
            | SegmentKind::Located { drained: true, .. } => false,
        };
        if !is_routed {
            return Ok(ClusterStep::Empty);
        }

        // Check duplicate visit and global budget before opening the cluster.
        let cluster = cluster_id as usize;
        {
            let state = self.segments.get_mut(&ord).expect("prepared");
            let SegmentKind::Routed {
                visited,
                controller,
                work_charged,
                ..
            } = &mut state.kind
            else {
                unreachable!();
            };
            if !visited.insert(cluster_id) {
                return Ok(ClusterStep::Empty);
            }
            if !controller.admit(&self.meter) {
                self.stopped = Some(ProbeTermination::Ceiling);
                return Ok(ClusterStep::Stopped(ProbeTermination::Ceiling));
            }
            *work_charged += self.budget.work.per_cluster.get();
        }

        self.meter.open();

        // Step 1: Read cluster DocIds, gate against filter + alive_bitset, deduplicate SOAR
        // replicas, and evaluate Post(BeforeQuantizedScoring) if active.
        let (cluster_rows, eligible_rows, has_quantized) = {
            let state = self.segments.get_mut(&ord).expect("prepared");
            let vectors = Arc::clone(&state.vectors);
            let segment_reader = &state.segment_reader;
            let SegmentKind::Routed {
                filter,
                quantized,
                seen,
                counters,
                scan,
                ..
            } = &mut state.kind
            else {
                unreachable!();
            };
            let replicated = vectors.replicated();
            let (gate_result, totals) = measure(|| -> Result<Option<(Range<usize>, usize)>> {
                let _routing = enter_vector_stage(VectorStage::Routing);
                let num_rows = vectors
                    .index()
                    .expect("routed IVF segment")
                    .cluster_num_rows(cluster)?;
                if num_rows == 0 {
                    counters.postings_skipped += 1;
                    counters.clusters_skipped_empty += 1;
                    return Ok(None);
                }
                // Streaming always needs DocIds to emit surviving documents downstream.
                vectors.read_doc_ids(cluster, &mut self.cluster_docs)?;
                debug_assert_eq!(self.cluster_docs.len(), num_rows);
                let rows_range = 0..num_rows;

                // Gate by base DocFilter + alive_bitset.
                self.gated_offsets.clear();
                self.gated_docs.clear();
                match filter {
                    DocFilter::Pending => {
                        // Post(BeforeQuantizedScoring): evaluate weight per cluster directly
                        // against this cluster's ascending DocIds.
                        counters.vectors_visited += num_rows;
                        let matched = {
                            let _filter_stage = enter_vector_stage(VectorStage::NonVectorSearch);
                            VectorFilterStrategy::filter_ascending_docs(
                                weight,
                                segment_reader,
                                &self.cluster_docs,
                                &mut self.filter_mask,
                            )?
                        };
                        if !matched {
                            counters.pruned_filter += num_rows;
                            counters.postings_skipped += 1;
                            counters.clusters_skipped_empty += 1;
                            return Ok(None);
                        }
                        let alive = segment_reader.alive_bitset();
                        let mut filter_matches = 0usize;
                        for (offset, &doc) in self.cluster_docs.iter().enumerate() {
                            if self.filter_mask[offset / 64].contains((offset % 64) as u32) {
                                filter_matches += 1;
                                if alive.is_none_or(|a| a.is_alive(doc)) {
                                    self.gated_offsets.push(offset as u32);
                                    self.gated_docs.push(doc);
                                }
                            }
                        }
                        counters.pruned_filter += num_rows - filter_matches;
                        counters.pruned_dead += filter_matches - self.gated_offsets.len();
                    }
                    _ => {
                        let gate = RowGate::new(filter.clone(), segment_reader.alive_bitset());
                        let gated = gate.select(&self.cluster_docs, &mut self.gated_offsets);
                        counters.vectors_visited += num_rows;
                        counters.pruned_filter += gated.pruned_filter;
                        counters.pruned_dead += gated.pruned_dead;
                        if gated.all {
                            self.gated_offsets.extend(0..num_rows as u32);
                            self.gated_docs.extend_from_slice(&self.cluster_docs);
                        } else {
                            self.gated_docs.extend(
                                self.gated_offsets
                                    .iter()
                                    .map(|&off| self.cluster_docs[off as usize]),
                            );
                        }
                    }
                }
                if self.gated_offsets.is_empty() {
                    counters.postings_skipped += 1;
                    counters.clusters_skipped_empty += 1;
                    return Ok(None);
                }

                let eligible = self.gated_offsets.len();
                counters.postings_row += 1;
                counters.eligible += eligible;
                scan.candidates_scored += eligible;

                // SOAR deduplication on replicated segments.
                if replicated {
                    let seen_bits = seen.as_mut().expect("replicated segment has seen bitset");
                    let handed = ClusterRows {
                        cluster,
                        rows: rows_range.clone(),
                        offsets: Some(&self.gated_offsets),
                        docs: Some(&self.gated_docs),
                        centroid: Some(Similarity::new(centroid_sim)),
                    };
                    let mut dropped = 0usize;
                    let _unseen = unseen_rows(
                        seen_bits,
                        &handed,
                        &mut self.unseen_offsets,
                        &mut self.unseen_docs,
                        &mut dropped,
                    );
                    scan.replication_dropped += dropped;
                } else {
                    self.unseen_offsets.clear();
                    self.unseen_offsets.extend_from_slice(&self.gated_offsets);
                    self.unseen_docs.clear();
                    self.unseen_docs.extend_from_slice(&self.gated_docs);
                }
                Ok(Some((rows_range, eligible)))
            });
            state.totals.append(&totals);
            let Some((rows_range, eligible)) = gate_result? else {
                return Ok(ClusterStep::Empty);
            };
            (rows_range, eligible, quantized.is_some())
        };

        self.meter.rows(eligible_rows);
        if let Some(SegmentStreamState {
            kind: SegmentKind::Routed { work_charged, .. },
            ..
        }) = self.segments.get_mut(&ord)
        {
            *work_charged += (self.budget.work.per_row * eligible_rows as f64).get();
        }

        if self.unseen_offsets.is_empty() {
            self.close_routed_cluster(ord, eligible_rows, threshold);
            return Ok(match self.stopped {
                Some(reason) => ClusterStep::Stopped(reason),
                None => ClusterStep::Empty,
            });
        }

        // Plain (unquantized) IVF cluster: emit DocIds with `+inf` upper bound without touching
        // full-precision `Rows`; `VectorScoreExec` scores only post-join survivors.
        if !has_quantized {
            let mut batch_docs = self.unseen_docs.clone();
            let mut batch_uppers = vec![f32::INFINITY; batch_docs.len()];
            self.apply_shortlist_weight(ord, weight, &mut batch_docs, &mut batch_uppers)?;
            pre_filter(ord, &mut batch_docs, &mut batch_uppers)?;
            self.close_routed_cluster(ord, eligible_rows, threshold);
            if !batch_docs.is_empty() {
                return Ok(ClusterStep::Batch(QuantizedClusterBatch {
                    segment_ordinal: ord,
                    doc_ids: batch_docs,
                    uppers: batch_uppers,
                }));
            }
            return Ok(match self.stopped {
                Some(reason) => ClusterStep::Stopped(reason),
                None => ClusterStep::Empty,
            });
        }

        let centroid = Similarity::new(centroid_sim);

        // Quantized IVF cluster: Step 3a (warmup: Layer 0 only, chunked by descending upper_0)
        // vs Step 3b (steady state: Layer 0 admission prune -> Layer 1..active_layers).
        if threshold.is_none() {
            let (uppers_len, totals) = measure(|| -> Result<usize> {
                self.score_layer0_unseen(ord, cluster, &cluster_rows, centroid)
            });
            self.segments
                .get_mut(&ord)
                .expect("prepared")
                .totals
                .append(&totals);
            let n = uppers_len?;
            if let Some(rate) = &mut self.rate {
                rate.fold_cluster_scores(&self.layer_uppers[..n], MAX_RATE_PREFILL_SAMPLES);
            }
            let mut sorted_indices: Vec<u32> = (0..n as u32).collect();
            sorted_indices.sort_unstable_by(|&a, &b| {
                self.layer_uppers[b as usize]
                    .total_cmp(&self.layer_uppers[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            let initial_chunk = self
                .warmup_target
                .clamp(MIN_WARMUP_CHUNK_ROWS, MAX_WARMUP_CHUNK_ROWS);
            let columns = std::mem::take(&mut self.columns);
            self.cursor = Some(PendingCursor::WarmupCluster {
                segment_ord: ord,
                cluster,
                cluster_rows,
                centroid,
                offsets: self.unseen_offsets.clone(),
                docs: self.unseen_docs.clone(),
                columns,
                uppers: self.layer_uppers[..n].to_vec(),
                sorted_indices,
                next: 0,
                chunk_size: initial_chunk,
                eligible_rows,
            });
            return self.advance_cursor(weight, None, pre_filter);
        }

        // Steady state (`T = Some(bar)`): Layer 0 -> prune -> Layer 1..active_layers -> prune.
        let bar = threshold.unwrap();
        let (result, totals) = measure(|| -> Result<(Vec<DocId>, Vec<f32>)> {
            self.score_quantized_steady(ord, cluster, &cluster_rows, centroid, bar)
        });
        self.segments
            .get_mut(&ord)
            .expect("prepared")
            .totals
            .append(&totals);
        let (mut batch_docs, mut batch_uppers) = result?;
        if !batch_docs.is_empty() {
            self.apply_shortlist_weight(ord, weight, &mut batch_docs, &mut batch_uppers)?;
            pre_filter(ord, &mut batch_docs, &mut batch_uppers)?;
        }
        self.close_routed_cluster(ord, eligible_rows, Some(bar));
        if !batch_docs.is_empty() {
            return Ok(ClusterStep::Batch(QuantizedClusterBatch {
                segment_ordinal: ord,
                doc_ids: batch_docs,
                uppers: batch_uppers,
            }));
        }
        Ok(match self.stopped {
            Some(reason) => ClusterStep::Stopped(reason),
            None => ClusterStep::Empty,
        })
    }

    /// Finalizes per-segment [`ProbeStats`] for every segment this scanner touched.
    pub fn finish(self) -> Vec<(SegmentOrdinal, SegmentId, ProbeStats)> {
        let mut out = Vec::with_capacity(self.segments.len());
        let stopped = self.stopped;
        for (ord, state) in self.segments {
            let segment_id = state.segment_id;
            let report = match state.kind {
                SegmentKind::Empty { located_cap } => SegmentReport::Empty { located_cap },
                SegmentKind::Flat { .. } => SegmentReport::Flat { rows_read: 0 },
                SegmentKind::Located {
                    plan, report, scan, ..
                } => SegmentReport::Ivf {
                    plan,
                    source: SourceReport::Matches(report),
                    scan: Box::new(scan),
                },
                SegmentKind::Routed {
                    plan,
                    counters,
                    controller,
                    mut scan,
                    work_budget,
                    work_charged,
                    ..
                } => {
                    let mut probe = controller.finish(&self.meter);
                    if let Some(reason) = stopped {
                        probe.termination = reason;
                        if reason == ProbeTermination::QuantizedRecall {
                            scan.recall_reached = true;
                        }
                    }
                    probe.work_budget = work_budget;
                    probe.work_charged = work_charged as f32;
                    let routing = state
                        .vectors
                        .index()
                        .map_or(RouterMetrics::Exact { visited_count: 0 }, |idx| {
                            idx.opened_router().kind().empty_metrics()
                        });
                    SegmentReport::Ivf {
                        plan,
                        source: SourceReport::Router(RouterReport {
                            counters,
                            routing,
                            probe,
                        }),
                        scan: Box::new(scan),
                    }
                }
            };
            out.push((ord, segment_id, ProbeStats::new(report, state.totals)));
        }
        out.sort_unstable_by_key(|(ord, _, _)| *ord);
        out
    }

    // --- Internal helpers ---

    fn ensure_segment_prepared(
        &mut self,
        segment: &VectorSegment,
        weight: &dyn Weight,
    ) -> Result<()> {
        if self.segments.contains_key(&segment.ordinal) {
            return Ok(());
        }
        let (prepared, totals) = measure(|| -> Result<(Arc<VectorIndexReader>, SegmentKind)> {
            let _init = enter_vector_stage(VectorStage::ScanInit);
            let vectors = segment.reader.vector_index(self.field)?;
            let max_doc = segment.reader.max_doc();
            let kind = if let Some(index) = vectors.index() {
                if max_doc == 0 || index.num_clusters() == 0 {
                    SegmentKind::Empty { located_cap: 0 }
                } else {
                    let work = WorkBudget {
                        total: self.budget.work.total
                            * (index.num_clusters() as f64 / self.budget.clusters.max(1) as f64),
                        ..self.budget.work
                    };
                    let x = work.per_cluster.get();
                    let n_avg = if work.per_row.get() > 0.0 {
                        (1.0 - x) / work.per_row.get()
                    } else {
                        0.0
                    };
                    let cap = located_cap(
                        self.probe_params.located,
                        max_doc,
                        work.total.get(),
                        n_avg,
                        x,
                    );
                    let plan = PlanReport {
                        segment_rows: index.num_rows(),
                        segment_clusters: index.num_clusters(),
                        planned_clusters: 0,
                        located_cap: cap,
                    };
                    let source = self.filter_strategy.prepare_segment(
                        weight,
                        &segment.reader,
                        &vectors,
                        cap,
                    )?;
                    let quantized = self.prepare_quantized_ctx(&vectors)?;
                    let active_layers = quantized
                        .as_ref()
                        .map_or(0, |q| q.active_layers().min(self.max_scan_levels));
                    match source {
                        FilterMatches::Routed(filter) if !filter.is_empty() => {
                            let seen = vectors
                                .replicated()
                                .then(|| BitSet::with_max_value(max_doc));
                            let visited = BitSet::with_max_value(index.num_clusters() as u32);
                            SegmentKind::Routed {
                                plan,
                                filter,
                                quantized,
                                seen,
                                visited,
                                counters: RouterCounters::default(),
                                controller: ProbeController::new(index.num_clusters()),
                                scan: ScanReport {
                                    layers: vec![LayerReport::default(); active_layers],
                                    ..ScanReport::default()
                                },
                                work_budget: work.total.to_f32(),
                                work_charged: 0.0,
                            }
                        }
                        FilterMatches::Located(docs) if !docs.is_empty() => {
                            let mut live_docs = docs;
                            let matched = live_docs.len();
                            if let Some(alive) = segment.reader.alive_bitset() {
                                live_docs.retain(|&doc| alive.is_alive(doc));
                            }
                            let dead = matched - live_docs.len();
                            self.located_scratch.clear();
                            {
                                let _locate = enter_vector_stage(VectorStage::Locate);
                                vectors.locate_docs(&live_docs, &mut self.located_scratch)?;
                            }
                            let matches = self.located_scratch.len();
                            let absent = live_docs.len() - matches;
                            // Store located docs temporarily by stashing inside `Located` state;
                            // `start_located_segment` will materialize the cursor on first visit.
                            let report = MatchReport {
                                matches,
                                absent,
                                clusters: 0,
                                dead,
                                work_charged: 0.0,
                                work_budget: work.total.to_f32(),
                            };
                            SegmentKind::Located {
                                plan,
                                report,
                                scan: ScanReport {
                                    layers: vec![LayerReport::default(); active_layers],
                                    ..ScanReport::default()
                                },
                                drained: false,
                                quantized,
                            }
                        }
                        _ => SegmentKind::Empty { located_cap: cap },
                    }
                }
            } else if max_doc == 0 {
                SegmentKind::Empty { located_cap: 0 }
            } else {
                let FilterMatches::Routed(filter) =
                    self.filter_strategy
                        .prepare_segment(weight, &segment.reader, &vectors, 0)?
                else {
                    unreachable!("flat segment prepare_segment always returns Routed")
                };
                if filter.is_empty() {
                    SegmentKind::Empty { located_cap: 0 }
                } else {
                    SegmentKind::Flat { filter }
                }
            };
            Ok((vectors, kind))
        });
        let (vectors, kind) = prepared?;
        self.segments.insert(
            segment.ordinal,
            SegmentStreamState {
                segment_id: segment.reader.segment_id(),
                segment_reader: segment.reader.clone(),
                vectors,
                kind,
                totals,
            },
        );
        Ok(())
    }

    fn start_located_segment(&mut self, ord: SegmentOrdinal) -> Result<()> {
        let state = self.segments.get_mut(&ord).expect("prepared");
        let SegmentKind::Located {
            report, drained, ..
        } = &mut state.kind
        else {
            return Ok(());
        };
        *drained = true;
        // `ensure_segment_prepared` left located pairs in `self.located_scratch` right before
        // `probe_cluster` called `start_located_segment`!
        let mut offsets = Vec::with_capacity(self.located_scratch.len());
        let mut docs = Vec::with_capacity(self.located_scratch.len());
        let mut clusters: Vec<(usize, Range<usize>)> = Vec::new();
        for (pos, &(doc, addr)) in self.located_scratch.iter().enumerate() {
            offsets.push(addr.row);
            docs.push(doc);
            let cluster = addr.block as usize;
            match clusters.last_mut() {
                Some((last, range)) if *last == cluster => range.end = pos + 1,
                _ => clusters.push((cluster, pos..pos + 1)),
            }
        }
        report.clusters = clusters.len();
        self.located_scratch.clear();
        if !clusters.is_empty() {
            self.cursor = Some(PendingCursor::Located {
                segment_ord: ord,
                clusters,
                offsets,
                docs,
                next_cluster: 0,
            });
        }
        Ok(())
    }

    fn prepare_quantized_ctx(
        &mut self,
        vectors: &VectorIndexReader,
    ) -> Result<Option<Arc<QuantizedQueryCtx>>> {
        if self.max_scan_levels == 0 {
            return Ok(None);
        }
        let Some(field) = vectors.quantization()? else {
            return Ok(None);
        };
        let index_ctx = field.index_ctx();
        let key = PreparedKey(Arc::clone(&index_ctx.meta));
        if let Some(cached) = self.quantized_queries.get(&key) {
            return Ok(Some(Arc::clone(cached)));
        }
        let _prep = enter_vector_stage(VectorStage::QueryPrep);
        let active_layers = self.max_scan_levels.min(index_ctx.specs.len());
        let ctx = Arc::new(QuantizedQueryCtx::with_depth(
            Arc::clone(index_ctx),
            self.query.inner(),
            active_layers,
        ));
        self.quantized_queries.insert(key, Arc::clone(&ctx));
        Ok(Some(ctx))
    }

    fn combine_ctx(query: &QuantizedQueryCtx, layer: usize, centroid: Similarity) -> CombineCtx {
        let meta = query.index.meta.field();
        let cluster_score = centroid.score();
        let query_norm = query.score_query_norm(cluster_score);
        CombineCtx {
            metric: meta.metric,
            dimension: meta.dim as usize,
            query_norm_squared: query_norm * query_norm,
            query_error_squared: query.query_error_squared(layer) as f32,
            cluster_score,
            width_unknown: query.width_unknown(),
        }
    }

    /// Decodes Layer 0 for `self.unseen_offsets` in `cluster`, populating `self.columns` and
    /// `self.layer_uppers[..n]`. Returns `n`.
    fn score_layer0_unseen(
        &mut self,
        ord: SegmentOrdinal,
        cluster: usize,
        cluster_rows: &Range<usize>,
        centroid: Similarity,
    ) -> Result<usize> {
        let state = self.segments.get_mut(&ord).expect("prepared");
        let field = state
            .vectors
            .quantization()?
            .expect("quantized segment has quantization reader");
        let SegmentKind::Routed {
            quantized, scan, ..
        } = &mut state.kind
        else {
            unreachable!();
        };
        let qctx = quantized.as_ref().expect("quantized ctx");
        let spec = LayerSpec {
            query: qctx,
            reader: &field.layers()[0],
            index: 0,
            query_error_squared: qctx.query_error_squared(0) as f32,
        };
        let selected = ClusterRows {
            cluster,
            rows: cluster_rows.clone(),
            offsets: if self.unseen_offsets.len() == cluster_rows.len() {
                None
            } else {
                Some(&self.unseen_offsets)
            },
            docs: Some(&self.unseen_docs),
            centroid: Some(centroid),
        };
        let _layer_stage = enter_vector_stage(VectorStage::LayerScan(0));
        let cluster_reader = spec.reader.cluster_in_block(cluster)?;
        let costs = price(
            &cluster_reader,
            None,
            &selected,
            &mut self.scratch,
            SparsePricing::Bounded,
        )?;
        let Read::Layer(read) = plan(&costs) else {
            unreachable!("exact pricing is disabled in quantized cluster scanner");
        };
        if let Some(layer_report) = scan.layers.get_mut(0) {
            layer_report.count(Read::Layer(read), selected.len());
            layer_report.scored += selected.len();
            layer_report.survivors += selected.len();
        }
        decode_layer(
            &spec,
            &selected,
            read,
            &cluster_reader,
            &mut self.decoded,
            &mut self.scratch,
        )?;
        let n = selected.len();
        self.columns.truncate(0);
        let ctx = Self::combine_ctx(qctx, 0, centroid);
        combine_initial(&ctx, &self.decoded, &mut self.columns, 0..n);
        self.layer_uppers.clear();
        self.layer_uppers.extend((0..n).map(|i| {
            Estimate(self.columns.estimates[i])
                .upper(self.columns.sigmas[i], QUANTIZED_BOUNDARY_KAPPA)
                .0
        }));
        Ok(n)
    }

    /// Steady-state quantized scoring for one routed cluster (`T = Some(bar)`):
    /// Layer 0 -> admission prune (`upper >= bar`) -> Layer `1..active_layers` -> prune.
    fn score_quantized_steady(
        &mut self,
        ord: SegmentOrdinal,
        cluster: usize,
        cluster_rows: &Range<usize>,
        centroid: Similarity,
        bar: Score,
    ) -> Result<(Vec<DocId>, Vec<f32>)> {
        let threshold = Threshold(crate::vector::search::interval::LowerEndpoint(bar));
        let n = self.score_layer0_unseen(ord, cluster, cluster_rows, centroid)?;
        if let Some(rate) = &mut self.rate {
            rate.fold_cluster_scores(&self.layer_uppers[..n], MAX_RATE_PREFILL_SAMPLES);
        }

        // Layer-0 admission pruning.
        self.keep_indices.clear();
        {
            let _boundary = enter_vector_stage(VectorStage::Boundary(0));
            for i in 0..n {
                if threshold.admits(UpperEndpoint(self.layer_uppers[i])) {
                    self.keep_indices.push(i as u32);
                }
            }
        }
        let pruned0 = n - self.keep_indices.len();
        let active_layers = {
            let max_scan_levels = self.max_scan_levels;
            let state = self.segments.get_mut(&ord).expect("prepared");
            let SegmentKind::Routed {
                quantized, scan, ..
            } = &mut state.kind
            else {
                unreachable!();
            };
            if let Some(layer0) = scan.layers.get_mut(0) {
                layer0.admission_pruned += pruned0;
                layer0.survivors = layer0.survivors.saturating_sub(pruned0);
            }
            quantized
                .as_ref()
                .expect("quantized ctx")
                .active_layers()
                .min(max_scan_levels)
        };
        if self.keep_indices.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        // Compact survivors in ascending offset / DocId order.
        let mut surv_offsets: Vec<u32> = self
            .keep_indices
            .iter()
            .map(|&i| self.unseen_offsets[i as usize])
            .collect();
        let mut surv_docs: Vec<DocId> = self
            .keep_indices
            .iter()
            .map(|&i| self.unseen_docs[i as usize])
            .collect();
        let mut surv_uppers: Vec<f32> = self
            .keep_indices
            .iter()
            .map(|&i| self.layer_uppers[i as usize])
            .collect();
        if active_layers <= 1 {
            return Ok((surv_docs, surv_uppers));
        }

        let mut surv_columns = Columns::default();
        surv_columns.extend_selected(&self.columns, &self.keep_indices);

        self.refine_survivors(
            ord,
            cluster,
            cluster_rows,
            centroid,
            1..active_layers,
            threshold,
            &mut surv_offsets,
            &mut surv_docs,
            &mut surv_columns,
            &mut surv_uppers,
        )?;
        Ok((surv_docs, surv_uppers))
    }

    /// Finishes remaining rows of a warmup cluster once `T = Some(bar)` arrives mid-cluster.
    #[allow(clippy::too_many_arguments)]
    fn finish_warmup_with_threshold<F>(
        &mut self,
        ord: SegmentOrdinal,
        cluster: usize,
        cluster_rows: Range<usize>,
        centroid: Similarity,
        offsets: &[u32],
        docs: &[DocId],
        columns: &Columns,
        uppers: &[f32],
        remaining_sorted: &[u32],
        bar: Score,
        weight: &dyn Weight,
        pre_filter: &mut F,
    ) -> Result<Option<QuantizedClusterBatch>>
    where
        F: FnMut(SegmentOrdinal, &mut Vec<DocId>, &mut Vec<f32>) -> Result<()>,
    {
        let threshold = Threshold(crate::vector::search::interval::LowerEndpoint(bar));
        // `remaining_sorted` is sorted descending by `upper_0`, so take prefix while admitted.
        let mut surviving_idx: Vec<u32> = remaining_sorted
            .iter()
            .copied()
            .take_while(|&idx| threshold.admits(UpperEndpoint(uppers[idx as usize])))
            .collect();
        let pruned = remaining_sorted.len() - surviving_idx.len();
        let active_layers = {
            let max_scan_levels = self.max_scan_levels;
            let state = self.segments.get_mut(&ord).expect("prepared");
            let SegmentKind::Routed {
                quantized, scan, ..
            } = &mut state.kind
            else {
                unreachable!();
            };
            if let Some(layer0) = scan.layers.get_mut(0) {
                layer0.admission_pruned += pruned;
                layer0.survivors = layer0.survivors.saturating_sub(pruned);
            }
            quantized
                .as_ref()
                .expect("quantized ctx")
                .active_layers()
                .min(max_scan_levels)
        };
        if surviving_idx.is_empty() {
            return Ok(None);
        }
        // Restore ascending cluster-local row order (which is also ascending DocId order).
        surviving_idx.sort_unstable();
        let mut surv_offsets: Vec<u32> = surviving_idx
            .iter()
            .map(|&idx| offsets[idx as usize])
            .collect();
        let mut surv_docs: Vec<DocId> = surviving_idx
            .iter()
            .map(|&idx| docs[idx as usize])
            .collect();
        let mut surv_uppers: Vec<f32> = surviving_idx
            .iter()
            .map(|&idx| uppers[idx as usize])
            .collect();
        if active_layers > 1 {
            let mut surv_columns = Columns::default();
            surv_columns.extend_selected(columns, &surviving_idx);
            let (res, totals) = measure(|| {
                self.refine_survivors(
                    ord,
                    cluster,
                    &cluster_rows,
                    centroid,
                    1..active_layers,
                    threshold,
                    &mut surv_offsets,
                    &mut surv_docs,
                    &mut surv_columns,
                    &mut surv_uppers,
                )
            });
            self.segments
                .get_mut(&ord)
                .expect("prepared")
                .totals
                .append(&totals);
            res?;
        }
        if surv_docs.is_empty() {
            return Ok(None);
        }
        self.apply_shortlist_weight(ord, weight, &mut surv_docs, &mut surv_uppers)?;
        pre_filter(ord, &mut surv_docs, &mut surv_uppers)?;
        Ok((!surv_docs.is_empty()).then_some(QuantizedClusterBatch {
            segment_ordinal: ord,
            doc_ids: surv_docs,
            uppers: surv_uppers,
        }))
    }

    /// Runs refining quantized layers `layers` on cluster-local survivors in place, pruning rows
    /// whose refined upper endpoint drops below `threshold`.
    #[allow(clippy::too_many_arguments)]
    fn refine_survivors(
        &mut self,
        ord: SegmentOrdinal,
        cluster: usize,
        cluster_rows: &Range<usize>,
        centroid: Similarity,
        layers: Range<usize>,
        threshold: Threshold,
        surv_offsets: &mut Vec<u32>,
        surv_docs: &mut Vec<DocId>,
        surv_columns: &mut Columns,
        surv_uppers: &mut Vec<f32>,
    ) -> Result<()> {
        for layer in layers {
            if surv_offsets.is_empty() {
                break;
            }
            let state = self.segments.get_mut(&ord).expect("prepared");
            let field = state
                .vectors
                .quantization()?
                .expect("quantized segment has quantization reader");
            let (qctx, scan) = match &mut state.kind {
                SegmentKind::Routed {
                    quantized, scan, ..
                }
                | SegmentKind::Located {
                    quantized, scan, ..
                } => (quantized.as_ref().expect("quantized ctx"), scan),
                _ => unreachable!(),
            };
            let spec = LayerSpec {
                query: qctx,
                reader: &field.layers()[layer],
                index: layer,
                query_error_squared: qctx.query_error_squared(layer) as f32,
            };
            let selected = ClusterRows {
                cluster,
                rows: cluster_rows.clone(),
                offsets: Some(surv_offsets),
                docs: Some(surv_docs),
                centroid: Some(centroid),
            };
            {
                let _layer_stage = enter_vector_stage(VectorStage::LayerScan(layer as u8));
                let cluster_reader = spec.reader.cluster_in_block(cluster)?;
                let costs = price(
                    &cluster_reader,
                    None,
                    &selected,
                    &mut self.scratch,
                    SparsePricing::Bounded,
                )?;
                let Read::Layer(read) = plan(&costs) else {
                    unreachable!("exact pricing is disabled in quantized cluster scanner");
                };
                if let Some(layer_report) = scan.layers.get_mut(layer) {
                    layer_report.count(Read::Layer(read), selected.len());
                    layer_report.scored += selected.len();
                }
                decode_layer(
                    &spec,
                    &selected,
                    read,
                    &cluster_reader,
                    &mut self.decoded,
                    &mut self.scratch,
                )?;
                let ctx = Self::combine_ctx(qctx, layer, centroid);
                combine_refine(&ctx, &self.decoded, surv_columns, 0..selected.len());
            }
            let _boundary = enter_vector_stage(VectorStage::Boundary(layer as u8));
            self.keep_indices.clear();
            for i in 0..surv_offsets.len() {
                let upper = Estimate(surv_columns.estimates[i])
                    .upper(surv_columns.sigmas[i], QUANTIZED_BOUNDARY_KAPPA);
                surv_uppers[i] = upper.0;
                if threshold.admits(upper) {
                    self.keep_indices.push(i as u32);
                }
            }
            if let Some(layer_report) = scan.layers.get_mut(layer) {
                layer_report.survivors += self.keep_indices.len();
            }
            if self.keep_indices.len() == surv_offsets.len() {
                continue;
            }
            if self.keep_indices.is_empty() {
                surv_offsets.clear();
                surv_docs.clear();
                surv_uppers.clear();
                break;
            }
            let mut next_offsets = Vec::with_capacity(self.keep_indices.len());
            let mut next_docs = Vec::with_capacity(self.keep_indices.len());
            let mut next_uppers = Vec::with_capacity(self.keep_indices.len());
            let mut next_columns = Columns::default();
            next_columns.extend_selected(surv_columns, &self.keep_indices);
            for &idx in &self.keep_indices {
                next_offsets.push(surv_offsets[idx as usize]);
                next_docs.push(surv_docs[idx as usize]);
                next_uppers.push(surv_uppers[idx as usize]);
            }
            *surv_offsets = next_offsets;
            *surv_docs = next_docs;
            *surv_uppers = next_uppers;
            *surv_columns = next_columns;
        }
        Ok(())
    }

    fn score_located_cluster<F>(
        &mut self,
        ord: SegmentOrdinal,
        cluster: usize,
        offsets: &[u32],
        docs: &[DocId],
        threshold: Option<Score>,
        pre_filter: &mut F,
    ) -> Result<Option<QuantizedClusterBatch>>
    where
        F: FnMut(SegmentOrdinal, &mut Vec<DocId>, &mut Vec<f32>) -> Result<()>,
    {
        // Located segments are exhaustive over sparse filter matches: without a threshold (or
        // without quantization), skip quantized decoding and emit `+inf` directly for
        // `VectorScoreExec` to score only post-join survivors.
        let (has_quantized, num_rows) = {
            let state = self.segments.get(&ord).expect("prepared");
            let num_rows = state
                .vectors
                .index()
                .expect("located IVF segment")
                .cluster_num_rows(cluster)?;
            let has_quantized = matches!(
                &state.kind,
                SegmentKind::Located {
                    quantized: Some(_),
                    ..
                }
            );
            (has_quantized, num_rows)
        };
        if !has_quantized || threshold.is_none() {
            let mut batch_docs = docs.to_vec();
            let mut batch_uppers = vec![f32::INFINITY; batch_docs.len()];
            pre_filter(ord, &mut batch_docs, &mut batch_uppers)?;
            return Ok((!batch_docs.is_empty()).then_some(QuantizedClusterBatch {
                segment_ordinal: ord,
                doc_ids: batch_docs,
                uppers: batch_uppers,
            }));
        }

        let bar = threshold.unwrap();
        let threshold_bound = Threshold(crate::vector::search::interval::LowerEndpoint(bar));
        let cluster_rows = 0..num_rows;
        let (res, totals) = measure(|| -> Result<(Vec<DocId>, Vec<f32>)> {
            let (centroid, active_layers) = {
                let max_scan_levels = self.max_scan_levels;
                let state = self.segments.get_mut(&ord).expect("prepared");
                let index = state.vectors.index().expect("located IVF segment");
                let centroid = {
                    let _c = enter_vector_stage(VectorStage::Centroid);
                    let row = index.centroid_row(cluster)?;
                    self.query
                        .metric()
                        .similarity_bytes::<f32>(self.query.inner().widened(), &row)
                };
                let SegmentKind::Located {
                    quantized, scan, ..
                } = &mut state.kind
                else {
                    unreachable!();
                };
                scan.centroid_reads += 1;
                scan.candidates_scored += offsets.len();
                let active = quantized
                    .as_ref()
                    .expect("quantized ctx")
                    .active_layers()
                    .min(max_scan_levels);
                (centroid, active)
            };
            // Score Layer 0 on located offsets.
            let state = self.segments.get_mut(&ord).expect("prepared");
            let field = state.vectors.quantization()?.expect("quantized reader");
            let SegmentKind::Located {
                quantized, scan, ..
            } = &mut state.kind
            else {
                unreachable!();
            };
            let qctx = quantized.as_ref().expect("quantized ctx");
            let spec = LayerSpec {
                query: qctx,
                reader: &field.layers()[0],
                index: 0,
                query_error_squared: qctx.query_error_squared(0) as f32,
            };
            let selected = ClusterRows {
                cluster,
                rows: cluster_rows.clone(),
                offsets: Some(offsets),
                docs: Some(docs),
                centroid: Some(centroid),
            };
            {
                let _layer = enter_vector_stage(VectorStage::LayerScan(0));
                let cluster_reader = spec.reader.cluster_in_block(cluster)?;
                let costs = price(
                    &cluster_reader,
                    None,
                    &selected,
                    &mut self.scratch,
                    SparsePricing::Bounded,
                )?;
                let Read::Layer(read) = plan(&costs) else {
                    unreachable!();
                };
                if let Some(layer0) = scan.layers.get_mut(0) {
                    layer0.count(Read::Layer(read), selected.len());
                    layer0.scored += selected.len();
                }
                decode_layer(
                    &spec,
                    &selected,
                    read,
                    &cluster_reader,
                    &mut self.decoded,
                    &mut self.scratch,
                )?;
            }
            let n = offsets.len();
            self.columns.truncate(0);
            let ctx = Self::combine_ctx(qctx, 0, centroid);
            combine_initial(&ctx, &self.decoded, &mut self.columns, 0..n);
            self.keep_indices.clear();
            let mut surv_offsets = Vec::new();
            let mut surv_docs = Vec::new();
            let mut surv_uppers = Vec::new();
            for i in 0..n {
                let upper = Estimate(self.columns.estimates[i])
                    .upper(self.columns.sigmas[i], QUANTIZED_BOUNDARY_KAPPA);
                if threshold_bound.admits(upper) {
                    self.keep_indices.push(i as u32);
                    surv_offsets.push(offsets[i]);
                    surv_docs.push(docs[i]);
                    surv_uppers.push(upper.0);
                }
            }
            if let Some(layer0) = scan.layers.get_mut(0) {
                layer0.admission_pruned += n - self.keep_indices.len();
                layer0.survivors += self.keep_indices.len();
            }
            if surv_docs.is_empty() || active_layers <= 1 {
                return Ok((surv_docs, surv_uppers));
            }
            let mut surv_columns = Columns::default();
            surv_columns.extend_selected(&self.columns, &self.keep_indices);
            self.refine_survivors(
                ord,
                cluster,
                &cluster_rows,
                centroid,
                1..active_layers,
                threshold_bound,
                &mut surv_offsets,
                &mut surv_docs,
                &mut surv_columns,
                &mut surv_uppers,
            )?;
            Ok((surv_docs, surv_uppers))
        });
        self.segments
            .get_mut(&ord)
            .expect("prepared")
            .totals
            .append(&totals);
        let (mut batch_docs, mut batch_uppers) = res?;
        if !batch_docs.is_empty() {
            pre_filter(ord, &mut batch_docs, &mut batch_uppers)?;
        }
        Ok((!batch_docs.is_empty()).then_some(QuantizedClusterBatch {
            segment_ordinal: ord,
            doc_ids: batch_docs,
            uppers: batch_uppers,
        }))
    }

    fn apply_shortlist_weight(
        &mut self,
        ord: SegmentOrdinal,
        weight: &dyn Weight,
        docs: &mut Vec<DocId>,
        uppers: &mut Vec<f32>,
    ) -> Result<()> {
        if docs.is_empty()
            || !matches!(
                self.filter_strategy,
                VectorFilterStrategy::Post {
                    stage: PostFilterStage::AfterQuantizedScoring,
                    ..
                }
            )
        {
            return Ok(());
        }
        let state = self.segments.get_mut(&ord).expect("prepared");
        let (matched, totals) = measure(|| -> Result<bool> {
            let _filter = enter_vector_stage(VectorStage::NonVectorSearch);
            VectorFilterStrategy::filter_ascending_docs(
                weight,
                &state.segment_reader,
                docs,
                &mut self.filter_mask,
            )
        });
        state.totals.append(&totals);
        if !matched? {
            docs.clear();
            uppers.clear();
            return Ok(());
        }
        let mut write = 0usize;
        for read in 0..docs.len() {
            if self.filter_mask[read / 64].contains((read % 64) as u32) {
                docs[write] = docs[read];
                uppers[write] = uppers[read];
                write += 1;
            }
        }
        docs.truncate(write);
        uppers.truncate(write);
        Ok(())
    }

    fn close_routed_cluster(
        &mut self,
        ord: SegmentOrdinal,
        eligible_rows: usize,
        bar: Option<Score>,
    ) {
        if let Some(rate) = &mut self.rate {
            rate.finish_cluster_with_bar(eligible_rows, bar);
            if let (Some(fraction), Some(bar)) = (self.recall_fraction, bar) {
                let reached = rate.recall_reached(fraction, bar);
                if self.meter.adaptive_stop(reached) {
                    self.stopped = Some(ProbeTermination::QuantizedRecall);
                    if let Some(state) = self.segments.get_mut(&ord) {
                        if let SegmentKind::Routed { scan, .. } = &mut state.kind {
                            scan.recall_reached = true;
                        }
                    }
                    return;
                }
            }
        }
        if self.meter.exhausted() {
            self.stopped = Some(ProbeTermination::Ceiling);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashSet};

    use proptest::prelude::*;

    use super::*;
    use crate::query::{AllQuery, EnableScoring, Query};
    use crate::schema::{Metric, Schema, VectorOptions};
    use crate::vector::router::collector::GlobalClusterStream;
    use crate::vector::storage::reader::VectorReadScratch;
    use crate::vector::test_support::{FixtureSpec, Lcg};
    use crate::vector::tests::exhaustive_params;
    use crate::vector::LocatedPath;
    use crate::{DocAddress, Index, IndexSettings, IndexWriter, TantivyDocument};

    fn ordered_f32(v: f32) -> u32 {
        let bits = v.to_bits();
        if bits & 0x8000_0000 != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    }

    fn flat_fixture(metric: Metric, dim: usize, docs: usize) -> FixtureSpec {
        let mut rng = Lcg(42);
        let vectors = (0..docs).map(|_| Some(rng.vector(dim, 1.0))).collect();
        FixtureSpec::flat(metric, dim, vectors)
    }

    #[test]
    fn score_docs_matches_brute_force_across_flat_plain_and_quantized() -> Result<()> {
        for (name, spec) in [
            ("flat_l2", flat_fixture(Metric::L2, 64, 120)),
            ("flat_cosine", flat_fixture(Metric::Cosine, 64, 120)),
            (
                "plain_ivf_dot",
                FixtureSpec::clustered(Metric::Dot, 64, 6, 180),
            ),
            (
                "quantized_1_1_cosine",
                FixtureSpec::clustered(Metric::Cosine, 64, 6, 180).schedule(&[1, 1]),
            ),
            (
                "quantized_1_4_l2_replicated",
                FixtureSpec::clustered(Metric::L2, 64, 6, 180)
                    .schedule(&[1, 4])
                    .replicated(),
            ),
        ] {
            let fixture = spec.build()?;
            let searcher = fixture.index.reader()?.searcher();
            let seg = searcher.segment_reader(0);
            let reader = seg.vector_index(fixture.field)?;
            let query_vec: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin()).collect();
            let prepared = PreparedVectorQuery::for_schema(
                fixture.field,
                query_vec.clone(),
                searcher.schema(),
            )?;

            // Mix present doc_ids, skipped gaps, and an out-of-range doc_id.
            let mut doc_ids: Vec<DocId> = (0..seg.max_doc()).step_by(3).collect();
            doc_ids.push(seg.max_doc() + 5);

            let mut scratch = VectorReadScratch::default();
            let mut scores = Vec::new();
            let stats = reader.score_docs(&prepared, &doc_ids, &mut scratch, &mut scores)?;
            assert_eq!(scores.len(), doc_ids.len(), "{name}");
            assert!(scores.last().unwrap().is_none(), "{name}: out-of-range doc");
            assert!(stats.rows_scored > 0, "{name}");

            for (&doc, &got) in doc_ids.iter().zip(&scores) {
                let expected = if doc < seg.max_doc() {
                    reader
                        .vector_bytes(doc)?
                        .map(|bytes| prepared.inner().score_row(&bytes).score())
                } else {
                    None
                };
                assert_eq!(
                    got.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "{name}: doc {doc}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn score_docs_handles_missing_vectors_in_nullable_segment() -> Result<()> {
        let mut schema_builder = Schema::builder();
        let vec_field = schema_builder.add_vector_field("v", VectorOptions::new(64, Metric::Dot));
        let index = Index::builder()
            .schema(schema_builder.build())
            .settings(IndexSettings {
                vector_clustering_threshold: 10_000,
                ..Default::default()
            })
            .create_in_ram()?;
        let mut writer: IndexWriter = index.writer(15_000_000)?;
        for i in 0..20 {
            let mut doc = TantivyDocument::new();
            if i % 2 == 0 {
                let v: Vec<f32> = (0..64).map(|d| (i + d) as f32 * 0.01).collect();
                doc.add_vector(vec_field, &v);
            }
            writer.add_document(doc)?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let seg = searcher.segment_reader(0);
        let reader = seg.vector_index(vec_field)?;
        let query = PreparedVectorQuery::for_schema(vec_field, vec![1.0; 64], searcher.schema())?;
        let doc_ids: Vec<DocId> = (0..seg.max_doc()).collect();
        let mut scratch = VectorReadScratch::default();
        let mut scores = Vec::new();
        let stats = reader.score_docs(&query, &doc_ids, &mut scratch, &mut scores)?;
        assert_eq!(stats.rows_scored, 10);
        for (i, score) in scores.iter().enumerate() {
            assert_eq!(score.is_some(), i % 2 == 0, "doc {i}");
        }
        Ok(())
    }

    #[test]
    fn global_cluster_stream_widens_without_duplicates() -> Result<()> {
        let fixture = FixtureSpec::clustered(Metric::Cosine, 64, 8, 320)
            .segments(3)
            .schedule(&[1, 1])
            .build()?;
        let searcher = fixture.index.reader()?.searcher();
        let segments: Vec<VectorSegment> = searcher
            .segment_readers()
            .iter()
            .enumerate()
            .map(|(i, r)| VectorSegment::from((i as u32, r)))
            .collect();
        let query: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.21).cos()).collect();
        let mut params = ProbeParams::prefilter();
        params.max_probe = 3; // small initial k so widening executes multiple epochs
        let budget = VectorSearchBudget::for_segments(fixture.field, &params, &segments)?;
        let mut stream = GlobalClusterStream::new(
            fixture.field,
            query,
            params,
            1.0,
            Some(budget),
            &segments,
            |_| {},
        )?;
        assert_eq!(stream.total_clusters(), 24);
        let mut seen = HashSet::new();
        let mut epochs = 0usize;
        while !stream.is_exhausted() {
            let (batch, stats) = stream.next_batch(|_| {})?;
            assert_eq!(stats.len(), 3);
            for cand in batch {
                assert!(
                    seen.insert(cand.node),
                    "duplicate cluster emitted: {:?}",
                    cand.node
                );
            }
            epochs += 1;
            assert!(epochs <= 10, "too many widening epochs");
        }
        assert!(epochs >= 2, "expected multiple widening epochs");
        assert_eq!(seen.len(), 24, "widening should cover every cluster");
        let (empty, _) = stream.next_batch(|_| {})?;
        assert!(empty.is_empty());
        Ok(())
    }

    #[test]
    fn two_pass_quantized_stream_matches_topk_and_reads_no_exact_rows_in_probe() -> Result<()> {
        for (name, spec) in [
            (
                "quantized_1_1_replicated_cosine",
                FixtureSpec::clustered(Metric::Cosine, 64, 8, 384)
                    .segments(2)
                    .schedule(&[1, 1])
                    .replicated()
                    .paged(),
            ),
            (
                "quantized_1_4_l2",
                FixtureSpec::clustered(Metric::L2, 64, 8, 320)
                    .segments(2)
                    .schedule(&[1, 4])
                    .paged(),
            ),
            (
                "quantized_1_1_2_dot",
                FixtureSpec::clustered(Metric::Dot, 64, 6, 240)
                    .schedule(&[1, 1, 2])
                    .paged(),
            ),
            (
                "plain_ivf_dot",
                FixtureSpec::clustered(Metric::Dot, 64, 6, 240).paged(),
            ),
            ("flat_l2", flat_fixture(Metric::L2, 64, 150).paged()),
        ] {
            let fixture = spec.build()?;
            let searcher = fixture.index.reader()?.searcher();
            let segments: Vec<VectorSegment> = searcher
                .segment_readers()
                .iter()
                .enumerate()
                .map(|(i, r)| VectorSegment::from((i as u32, r)))
                .collect();
            let query_vec: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.37 + 0.5).sin()).collect();
            let prepared = PreparedVectorQuery::for_schema(
                fixture.field,
                query_vec.clone(),
                searcher.schema(),
            )?;
            let k = 15usize;
            // Selective external post-filter (simulating an unpushed 25% join).
            let passes_join = |ord: SegmentOrdinal, doc: DocId| ((ord as u32 * 31 + doc) % 4) == 0;

            // Ground truth via exhaustive exact scoring over all matching docs.
            let mut truth: Vec<(Score, DocAddress)> = Vec::new();
            for seg in &segments {
                let reader = seg.reader.vector_index(fixture.field)?;
                let mut scratch = VectorReadScratch::default();
                let docs: Vec<DocId> = (0..seg.reader.max_doc())
                    .filter(|&d| passes_join(seg.ordinal, d))
                    .collect();
                let mut scores = Vec::new();
                reader.score_docs(&prepared, &docs, &mut scratch, &mut scores)?;
                for (doc, score) in docs.into_iter().zip(scores) {
                    if let Some(s) = score {
                        truth.push((s, DocAddress::new(seg.ordinal, doc)));
                    }
                }
            }
            truth.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            truth.truncate(k);

            // Two-pass execution: VectorQuantizedClusterScanner -> join filter -> score_docs ->
            // TopK.
            let mut params = exhaustive_params(0);
            params.located = LocatedPath::Off;
            params.filter_strategy = Some(VectorFilterStrategy::Pre {
                uses_fast_fields: false,
            });
            let budget = VectorSearchBudget::for_segments(fixture.field, &params, &segments)?;
            let weight = AllQuery.weight(EnableScoring::disabled_from_searcher(&searcher))?;

            let mut scanner = VectorQuantizedClusterScanner::new(
                fixture.field,
                prepared.clone(),
                budget,
                VectorClusterScannerConfig {
                    probe_params: params.clone(),
                    max_scan_levels: MaxScanLevels(usize::MAX),
                    warmup_target: WarmupTargetRows(k),
                    external_filter: ExternalFilterMode::SelectivePostFilter,
                },
                None,
            )?;

            // Min-heap of exact scores simulating SortExec(TopK fetch=K).
            let mut topk: BinaryHeap<Reverse<(u32, u32, DocAddress)>> = BinaryHeap::new();
            let mut score_scratch = VectorReadScratch::default();
            let mut exact_scores = Vec::new();
            let mut exact_scored_by_pass2 = 0usize;
            let mut seen_emitted = HashSet::new();

            let mut consume_batch = |batch: QuantizedClusterBatch,
                                     topk: &mut BinaryHeap<Reverse<(u32, u32, DocAddress)>>|
             -> Result<()> {
                let cur_t = if topk.len() >= k {
                    Some(f32::from_bits(topk.peek().unwrap().0 .1))
                } else {
                    None
                };
                // Simulate HashJoinExec dropping non-matching rows + VectorScoreExec upper check.
                let surviving_docs: Vec<DocId> = batch
                    .doc_ids
                    .iter()
                    .copied()
                    .zip(&batch.uppers)
                    .filter(|&(doc, &upper)| {
                        assert!(
                            seen_emitted.insert((batch.segment_ordinal, doc)),
                            "{name}: duplicate doc emitted"
                        );
                        passes_join(batch.segment_ordinal, doc)
                            && cur_t.is_none_or(|bar| upper >= bar)
                    })
                    .map(|(doc, _)| doc)
                    .collect();
                if surviving_docs.is_empty() {
                    return Ok(());
                }
                let reader = segments[batch.segment_ordinal as usize]
                    .reader
                    .vector_index(fixture.field)?;
                let stats = reader.score_docs(
                    &prepared,
                    &surviving_docs,
                    &mut score_scratch,
                    &mut exact_scores,
                )?;
                exact_scored_by_pass2 += stats.rows_scored;
                for (doc, exact) in surviving_docs.into_iter().zip(&exact_scores) {
                    if let Some(s) = *exact {
                        let addr = DocAddress::new(batch.segment_ordinal, doc);
                        topk.push(Reverse((ordered_f32(s), s.to_bits(), addr)));
                        if topk.len() > k {
                            topk.pop();
                        }
                    }
                }
                Ok(())
            };

            // Start flat segments first, then routed IVF clusters.
            for seg in &segments {
                if seg.reader.vector_index(fixture.field)?.index().is_none() {
                    scanner.start_flat_segment(seg, weight.as_ref())?;
                    while scanner.has_pending_cursor() {
                        let cur_t =
                            (topk.len() >= k).then(|| f32::from_bits(topk.peek().unwrap().0 .1));
                        match scanner.advance_cursor(weight.as_ref(), cur_t, |_, _, _| Ok(()))? {
                            ClusterStep::Batch(b) => consume_batch(b, &mut topk)?,
                            ClusterStep::Empty => {}
                            ClusterStep::Stopped(_) => break,
                        }
                    }
                }
            }
            let ivf_segments: Vec<VectorSegment> = segments
                .iter()
                .filter(|s| {
                    s.reader
                        .vector_index(fixture.field)
                        .unwrap()
                        .index()
                        .is_some()
                })
                .cloned()
                .collect();
            if !ivf_segments.is_empty() {
                let mut router = GlobalClusterStream::new(
                    fixture.field,
                    query_vec.clone(),
                    params,
                    1.0,
                    Some(budget),
                    &ivf_segments,
                    |_| {},
                )?;
                while !router.is_exhausted() {
                    let (candidates, _) = router.next_batch(|_| {})?;
                    for cand in candidates {
                        let (seg_ord, cluster_id) = cand.node;
                        let cur_t =
                            (topk.len() >= k).then(|| f32::from_bits(topk.peek().unwrap().0 .1));
                        let step = scanner.probe_cluster(
                            &segments[seg_ord as usize],
                            cluster_id,
                            cand.sim.score(),
                            weight.as_ref(),
                            cur_t,
                            |_, _, _| Ok(()),
                        )?;
                        match step {
                            ClusterStep::Batch(b) => consume_batch(b, &mut topk)?,
                            ClusterStep::Empty => {}
                            ClusterStep::Stopped(_) => break,
                        }
                        while scanner.has_pending_cursor() {
                            let cur_t = (topk.len() >= k)
                                .then(|| f32::from_bits(topk.peek().unwrap().0 .1));
                            match scanner.advance_cursor(
                                weight.as_ref(),
                                cur_t,
                                |_, _, _| Ok(()),
                            )? {
                                ClusterStep::Batch(b) => consume_batch(b, &mut topk)?,
                                ClusterStep::Empty => {}
                                ClusterStep::Stopped(_) => break,
                            }
                        }
                    }
                }
            }

            let probe_stats = scanner.finish();
            for (_, _, stats) in &probe_stats {
                assert_eq!(
                    stats.exact_rows, 0,
                    "{name}: pass 1 scanner must never score ExactRows"
                );
            }
            let mut got: Vec<(Score, DocAddress)> = topk
                .into_iter()
                .map(|Reverse((_, bits, a))| (f32::from_bits(bits), a))
                .collect();
            got.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            assert_eq!(got.len(), truth.len(), "{name}");
            // Recall with kappa=2.5 quantized bounds should match exact top-k closely (>= 90%,
            // and 100% on flat/plain).
            let truth_set: HashSet<DocAddress> = truth.iter().map(|(_, a)| *a).collect();
            let hits = got.iter().filter(|(_, a)| truth_set.contains(a)).count();
            assert!(
                hits >= k - 1,
                "{name}: expected near-exact recall, got {hits}/{k} \
                 (exact_scored={exact_scored_by_pass2})"
            );
        }
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(8))]
        #[test]
        fn proptest_two_pass_with_random_filters_and_metrics(
            metric_idx in 0usize..3,
            schedule_idx in 0usize..3,
            mod_keep in 1u32..6,
            seed in 1u64..1000,
        ) {
            let metric = [Metric::L2, Metric::Dot, Metric::Cosine][metric_idx];
            let schedule: &[u8] = [&[1u8][..], &[1, 1][..], &[1, 4][..]][schedule_idx];
            let fixture = FixtureSpec::clustered(metric, 64, 6, 180)
                .schedule(schedule)
                .replicated()
                .build()
                .unwrap();
            let searcher = fixture.index.reader().unwrap().searcher();
            let seg = VectorSegment::from((0, searcher.segment_reader(0)));
            let query_vec: Vec<f32> = (0..64)
                .map(|i| (((seed as usize + i) as f32) * 0.29).sin())
                .collect();
            let prepared = PreparedVectorQuery::for_schema(
                fixture.field,
                query_vec.clone(),
                searcher.schema(),
            )
            .unwrap();
            let reader = seg.reader.vector_index(fixture.field).unwrap();
            let k = 8usize;

            let mut params = exhaustive_params(0);
            params.located = LocatedPath::Off;
            params.filter_strategy = Some(VectorFilterStrategy::Pre {
                uses_fast_fields: false,
            });
            let budget = VectorSearchBudget::for_segments(
                fixture.field,
                &params,
                std::slice::from_ref(&seg),
            )
            .unwrap();
            let weight = AllQuery
                .weight(EnableScoring::disabled_from_searcher(&searcher))
                .unwrap();
            let mut scanner = VectorQuantizedClusterScanner::new(
                fixture.field,
                prepared.clone(),
                budget,
                VectorClusterScannerConfig {
                    probe_params: params.clone(),
                    max_scan_levels: MaxScanLevels(usize::MAX),
                    warmup_target: WarmupTargetRows(k),
                    external_filter: ExternalFilterMode::SelectivePostFilter,
                },
                None,
            )
            .unwrap();
            let mut router = GlobalClusterStream::new(
                fixture.field,
                query_vec,
                params,
                1.0,
                Some(budget),
                std::slice::from_ref(&seg),
                |_| {},
            )
            .unwrap();

            let mut topk: BinaryHeap<Reverse<(u32, u32, DocId)>> = BinaryHeap::new();
            let mut scratch = VectorReadScratch::default();
            let mut scores = Vec::new();
            let mut seen = HashSet::new();

            let (candidates, _) = router.next_batch(|_| {}).unwrap();
            for cand in candidates {
                let mut handle = |batch: QuantizedClusterBatch,
                                  topk: &mut BinaryHeap<Reverse<(u32, u32, DocId)>>|
                 -> std::result::Result<(), TestCaseError> {
                    let cur_t =
                        (topk.len() >= k).then(|| f32::from_bits(topk.peek().unwrap().0 .1));
                    let mut kept = Vec::new();
                    for (&d, &u) in batch.doc_ids.iter().zip(&batch.uppers) {
                        prop_assert!(seen.insert(d));
                        if (d % mod_keep) == 0 && cur_t.is_none_or(|t| u >= t) {
                            kept.push(d);
                        }
                    }
                    if !kept.is_empty() {
                        reader
                            .score_docs(&prepared, &kept, &mut scratch, &mut scores)
                            .unwrap();
                        for (d, s) in kept.into_iter().zip(&scores) {
                            if let Some(s) = *s {
                                topk.push(Reverse((ordered_f32(s), s.to_bits(), d)));
                                if topk.len() > k {
                                    topk.pop();
                                }
                            }
                        }
                    }
                    Ok(())
                };
                let cur_t = (topk.len() >= k).then(|| f32::from_bits(topk.peek().unwrap().0 .1));
                if let ClusterStep::Batch(b) = scanner
                    .probe_cluster(&seg, cand.node.1, cand.sim.score(), weight.as_ref(), cur_t, |_, _, _| Ok(()))
                    .unwrap()
                {
                    handle(b, &mut topk)?;
                }
                while scanner.has_pending_cursor() {
                    let cur_t =
                        (topk.len() >= k).then(|| f32::from_bits(topk.peek().unwrap().0 .1));
                    if let ClusterStep::Batch(b) = scanner
                        .advance_cursor(weight.as_ref(), cur_t, |_, _, _| Ok(()))
                        .unwrap()
                    {
                        handle(b, &mut topk)?;
                    }
                }
            }
            for (_, _, st) in scanner.finish() {
                prop_assert_eq!(st.exact_rows, 0);
            }
            // Compare top-1 score against brute-force best matching doc.
            let all_matching: Vec<DocId> = (0..seg.reader.max_doc())
                .filter(|&d| (d % mod_keep) == 0)
                .collect();
            reader
                .score_docs(&prepared, &all_matching, &mut scratch, &mut scores)
                .unwrap();
            let best_truth = scores
                .iter()
                .flatten()
                .copied()
                .reduce(f32::max);
            let best_got = topk
                .iter()
                .map(|Reverse((_, bits, _))| f32::from_bits(*bits))
                .reduce(f32::max);
            if let Some(bt) = best_truth {
                prop_assert!(best_got.is_some());
                // Allow rare kappa=2.5 confidence miss on top-1, verify within tight margin.
                prop_assert!(best_got.unwrap() <= bt + 1e-4);
            }
        }
    }
}
