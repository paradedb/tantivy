//! The IVF segment scan: shortlists each cluster a source supplies, narrows the quantized
//! shortlist layer by layer under one pruning bound, and scores what is left exactly.

pub(crate) mod bound;
pub(crate) mod columns;
pub(crate) mod estimate;
mod exact;
pub(crate) mod heap;
pub(crate) mod histogram;
pub(crate) mod keys;
pub(crate) mod layer_read;
pub(crate) mod plan;
pub(crate) mod rate;

#[cfg(test)]
use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;

use common::BitSet;

use self::bound::{Candidate, GroupKey, PruningBound, TopK};
use self::columns::{Columns, QuantizedCandidates};
use self::estimate::{combine_initial, combine_refine, CombineCtx};
use self::exact::ExactScorer;
use self::heap::TieBreakHits;
use self::histogram::Fold;
use self::keys::{DistinctReport, NoKeys, RowKeys};
use self::layer_read::{decode_layer, Decoded, LayerRead, LayerSpec};
#[cfg(test)]
use self::plan::{forced_plan, PlanOverride};
use self::plan::{price, Read, ReadCosts, SparsePricing};
use self::rate::AdmissionHistograms;
use crate::collector::sort_key::Comparator;
use crate::collector::SegmentSortKeyComputer;
use crate::docset::BLOCK_WINDOW;
use crate::error::DataCorruption;
use crate::query::Weight;
use crate::schema::Metric;
use crate::vector::distance::Similarity;
use crate::vector::filter::{ShortlistFilter, MAX_SHORTLIST_FILTER_BATCH_SIZE};
use crate::vector::params::Prefetch;
use crate::vector::router::candidate::Candidate as RankedCandidate;
use crate::vector::search::cluster_source::{ClusterRows, ClusterSource};
use crate::vector::search::interval::{Estimate, Threshold, UpperEndpoint};
use crate::vector::search::prepared::{QuantizedQueryCtx, ScoringQuery};
use crate::vector::search::source::controller::WorkMeter;
use crate::vector::storage::centroids::ClusterIndex;
use crate::vector::storage::look_ahead::LookAhead;
use crate::vector::storage::quantized::{
    QuantizedClusterReader, QuantizedFieldReader, ReadScratch,
};
use crate::vector::storage::reader::VectorIndexReader;
use crate::vector::telemetry::enter_vector_stage;
use crate::vector::write::RowAddress;
use crate::vector::{BlockAddress, VectorElement, VectorFilterStrategy, VectorStage};
use crate::{DocId, Result, SegmentOrdinal, SegmentReader};

// --- Contracts ---

#[cfg(test)]
thread_local! {
    /// Scores mostly unseen replicated clusters row by row on this thread, so tests can compare
    /// that path with the whole-band one.
    pub(crate) static WHOLE_BAND_ADMISSION_OFF: Cell<bool> = const { Cell::new(false) };
    /// Scores the narrowed shortlist in cluster order without first scoring the best estimates,
    /// on this thread, so tests can compare the two exact-phase orders.
    pub(crate) static BEST_ESTIMATES_FIRST_OFF: Cell<bool> = const { Cell::new(false) };
}

/// Whether the exact phase scores the best `top_n` estimates before the rest of the shortlist:
/// with the top-k filled by the likeliest hits first, the threshold is at its tightest when the
/// remaining survivors are rechecked, so fewer of them are read and scored.
pub(crate) fn best_estimates_first() -> bool {
    #[cfg(test)]
    if BEST_ESTIMATES_FIRST_OFF.with(Cell::get) {
        return false;
    }
    true
}

/// The `limit` candidates with the best estimates across `scans`, ties broken by address.
pub(crate) fn best_estimates<'s, 'a: 's, T, K, C, G>(
    scans: impl IntoIterator<Item = &'s SegmentScan<'a, T, K, C, G>>,
    limit: usize,
) -> Vec<Candidate>
where
    T: VectorElement,
    K: SegmentSortKeyComputer + 's,
    C: Comparator<K::SegmentSortKey> + 's,
    G: RowKeys + 's,
{
    let mut candidates: Vec<_> = scans
        .into_iter()
        .flat_map(|scan| scan.refinement_candidates(limit))
        .collect();
    if candidates.len() > limit {
        candidates.select_nth_unstable_by(limit, |a, b| {
            b.bound
                .estimate()
                .total_cmp(&a.bound.estimate())
                .then_with(|| a.address.cmp(&b.address))
        });
        candidates.truncate(limit);
    }
    candidates
}

/// Sizes for one segment scan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScanConfig {
    pub(crate) top_n: usize,
    /// Upper bound on rows admitted, for sizing the candidate columns.
    pub(crate) capacity: usize,
    /// Whether a cluster's rows may be scored exactly before the exact phase.
    pub(crate) exact_plan: bool,
    pub(crate) adaptive_probing: Option<crate::vector::AdaptiveProbeParams>,
    /// Whether the source may hand over a document twice: a routed source on a replicated segment.
    /// A located batch holds one primary row per document.
    pub(crate) source_may_repeat_docs: bool,
    /// How the scan hints the reads ahead of the one it makes.
    pub(crate) prefetch: Prefetch,
    #[cfg(test)]
    pub(crate) plan_override: Option<PlanOverride>,
    /// Disables layer-0 admission pruning, which never changes results; equivalence tests flip it.
    #[cfg(test)]
    pub(crate) admission_pruning_disabled: bool,
}

/// Per-layer counts of a quantized scan.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LayerReport {
    /// Candidates the layer scored.
    pub(crate) scored: usize,
    /// Rows dropped at admission because their interval could no longer reach the running top-k;
    /// layer 0 only.
    pub(crate) admission_pruned: usize,
    /// Candidates left after the layer's boundary.
    pub(crate) survivors: usize,
    /// Clusters read sparsely at this layer.
    pub(crate) sparse_clusters: usize,
    /// Clusters read as a whole band at this layer.
    pub(crate) full_clusters: usize,
    /// Clusters planned exact, and finished, at this layer.
    pub(crate) exact_clusters: usize,
    /// Rows planned exact at this layer, excluding copies dropped before scoring.
    pub(crate) exact_rows: usize,
    /// Survivors of the previous boundary dropped before this layer read them, because the
    /// pruning threshold rose past their upper endpoint; refining layers only.
    pub(crate) recheck_dropped: usize,
}

impl LayerReport {
    /// Counts one cluster's `rows` read as `read`.
    fn count(&mut self, read: Read, rows: usize) {
        match read {
            Read::Exact => {
                self.exact_clusters += 1;
                self.exact_rows += rows;
            }
            Read::Layer(LayerRead::Sparse) => self.sparse_clusters += 1,
            Read::Layer(LayerRead::Band) => self.full_clusters += 1,
        }
    }
}

/// What a finished scan reports.
#[derive(Debug, Default)]
pub(crate) struct ScanReport {
    /// Rows shortlisted from the source.
    pub(crate) candidates_scored: usize,
    pub(crate) recall_reached: bool,
    /// One per active layer on a quantized segment; empty at full precision.
    pub(crate) layers: Vec<LayerReport>,
    /// Rows scored at full precision.
    pub(crate) exact_rows: usize,
    /// Survivors of the last boundary dropped before the exact phase read them.
    pub(crate) exact_recheck_dropped: usize,
    /// Rows dropped at admission as the second copy of a document an earlier cluster held.
    pub(crate) replication_dropped: usize,
    /// Thresholds the scan stored in the participants' slot.
    pub(crate) cross_bound_publishes: usize,
    /// Centroid rows read for shortlisted clusters without a centroid score.
    pub(crate) centroid_reads: usize,
    /// The keys among the hits and what reading keys cost; `None` without a key.
    pub(crate) distinct: Option<DistinctReport>,
    #[cfg(test)]
    pub(crate) trace: Box<ScanTrace>,
}

/// Rows each stage of a scan scored and kept, by (block, local row).
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct ScanTrace {
    /// Rows shortlisted at layer 0.
    pub(crate) scored_rows: Vec<BlockAddress>,
    pub(crate) boundary_rows: Vec<Vec<BlockAddress>>,
    /// `(row, estimate bits)` after the shortlist and after each refining layer.
    pub(crate) estimate_rows: Vec<Vec<(BlockAddress, u32)>>,
    /// `(row, [raw prefix, base, estimate, sigma] bits)` at the same points.
    pub(crate) layer_columns: Vec<Vec<(BlockAddress, [u32; 4])>>,
    /// Rows scored in the exact phase.
    pub(crate) exact_phase_rows: Vec<BlockAddress>,
    pub(crate) refined_topk_rows: Vec<BlockAddress>,
    /// Every exact score the scan computed, in order.
    pub(crate) exact_scores: Vec<f32>,
    /// Clusters whose unseen rows were scored from the whole band.
    pub(crate) whole_band_admissions: usize,
    /// `(row, layer-0 upper endpoint)` of every row admission compared with a threshold.
    pub(crate) admission_uppers: Vec<(BlockAddress, f32)>,
    /// `(row, upper endpoint)` of every row the late filter refined, after its last layer.
    pub(crate) late_filter_uppers: Vec<(BlockAddress, f32)>,
}

// --- Quantized state ---

/// The quantized cascade's state: the candidate blocks and what reading and combining them needs.
struct QuantizedState<'a, G: RowKeys> {
    /// The active layers, in scan order.
    layers: Vec<LayerSpec<'a>>,
    /// The widened query: what the router scores centroids with.
    widened: &'a [f32],
    metric: Metric,
    dimension: usize,
    candidates: QuantizedCandidates<G>,
    decoded: Decoded,
    /// Scratch for one cluster's combined columns while admission filters them.
    admission_columns: Columns,
    /// Scratch for the admitted row indices of one cluster.
    admission_keep: Vec<u32>,
    /// Scratch for the upper endpoints of one cluster's unseen rows.
    admission_upper: Vec<f32>,
    /// Rows the layer-0 kernel scored, replicas included, before admission pruning.
    layer0_scored: usize,
    /// Whether the candidates still have to pass a filter, so none may take a slot of the bound.
    late_filter: bool,
    /// Rows admission pruning dropped.
    layer0_admission_pruned: usize,
    /// The reader exact reads are priced through; `None` with the exact plan off.
    exact: Option<&'a VectorIndexReader>,
    index: &'a ClusterIndex,
    segment_ord: SegmentOrdinal,
    /// Centroid rows read for clusters without a centroid score.
    centroid_reads: usize,
    #[cfg(test)]
    whole_band_admissions: usize,
    #[cfg(test)]
    admission_uppers: Vec<(BlockAddress, f32)>,
    #[cfg(test)]
    plan_override: Option<PlanOverride>,
    #[cfg(test)]
    admission_pruning_disabled: bool,
}

impl<'a, G: RowKeys> QuantizedState<'a, G> {
    fn new(
        query: &'a QuantizedQueryCtx,
        widened: &'a [f32],
        field: &'a QuantizedFieldReader,
        reader: &'a VectorIndexReader,
        index: &'a ClusterIndex,
        segment_ord: SegmentOrdinal,
        config: &ScanConfig,
    ) -> Self {
        let meta = query.index.meta.field();
        Self {
            layers: (0..query.active_layers())
                .map(|index| LayerSpec {
                    query,
                    reader: &field.layers()[index],
                    index,
                    query_error_squared: query.query_error_squared(index) as f32,
                })
                .collect(),
            widened,
            metric: meta.metric,
            dimension: meta.dim as usize,
            candidates: QuantizedCandidates::with_capacity(config.capacity),
            decoded: Decoded::default(),
            admission_columns: Columns::default(),
            admission_keep: Vec::new(),
            admission_upper: Vec::new(),
            layer0_scored: 0,
            late_filter: false,
            layer0_admission_pruned: 0,
            exact: config.exact_plan.then_some(reader),
            index,
            segment_ord,
            centroid_reads: 0,
            #[cfg(test)]
            whole_band_admissions: 0,
            #[cfg(test)]
            admission_uppers: Vec::new(),
            #[cfg(test)]
            plan_override: config.plan_override,
            #[cfg(test)]
            admission_pruning_disabled: config.admission_pruning_disabled,
        }
    }

    /// The plan for `costs` of `selected` at `layer`, or a test's override.
    fn choose(&self, costs: &ReadCosts, selected: &ClusterRows<'_>, layer: usize) -> Read {
        #[cfg(test)]
        return forced_plan(costs, self.plan_override, selected.cluster, layer);
        #[cfg(not(test))]
        {
            let _ = (selected, layer);
            plan::plan(costs)
        }
    }

    /// Prices the rows of `selected` at `layer`, and exactly when the exact plan is on, and plans
    /// their read. Returns the plan and the cluster resolved for it, which the read reuses. A
    /// sparse plan leaves its rows and code runs in `scratch` for the read.
    fn read_plan(
        &self,
        selected: &ClusterRows<'_>,
        layer: usize,
        scratch: &mut ReadScratch,
    ) -> crate::Result<(Read, QuantizedClusterReader<'a>)> {
        self.read_plan_as(None, selected, layer, scratch)
    }

    /// [`Self::read_plan`], or the read `hinted` for a cluster of which `selected` are the rows
    /// left. Fewer rows can plan another read, which nothing would have asked storage for.
    fn read_plan_as(
        &self,
        hinted: Option<Read>,
        selected: &ClusterRows<'_>,
        layer: usize,
        scratch: &mut ReadScratch,
    ) -> crate::Result<(Read, QuantizedClusterReader<'a>)> {
        let cluster = self.layers[layer]
            .reader
            .cluster_in_block(selected.cluster)?;
        match (hinted, selected.offsets) {
            (Some(read @ (Read::Exact | Read::Layer(LayerRead::Band))), _) => {
                return Ok((read, cluster));
            }
            (Some(read), Some(offsets)) => {
                cluster.sparse_cost(offsets, scratch)?;
                return Ok((read, cluster));
            }
            _ => {}
        }
        let costs = price(
            &cluster,
            self.exact,
            selected,
            scratch,
            self.sparse_pricing(),
        )?;
        Ok((self.choose(&costs, selected, layer), cluster))
    }

    /// Hints the read planned for the rows of `selected` at `layer`, or their exact rows where the
    /// plan scores them directly, through `exact`. Returns whether storage started any I/O.
    /// Overwrites the plan in `scratch`.
    fn prefetch_layer(
        &self,
        selected: &ClusterRows<'_>,
        layer: usize,
        exact: impl FnOnce(&ClusterRows<'_>, &mut ReadScratch) -> bool,
        scratch: &mut ReadScratch,
    ) -> bool {
        self.prefetch_planned(selected, layer, exact, scratch).1
    }

    /// [`Self::prefetch_layer`], which also returns the read it hinted.
    fn prefetch_planned(
        &self,
        selected: &ClusterRows<'_>,
        layer: usize,
        exact: impl FnOnce(&ClusterRows<'_>, &mut ReadScratch) -> bool,
        scratch: &mut ReadScratch,
    ) -> (Option<Read>, bool) {
        // An error here is met again, and reported, by the read.
        let Ok((read, cluster)) = self.read_plan(selected, layer, scratch) else {
            return (None, false);
        };
        let started = match read {
            Read::Exact => exact(selected, scratch),
            Read::Layer(LayerRead::Band) => cluster.prefetch_band(),
            Read::Layer(LayerRead::Sparse) => cluster.prefetch_sparse(&scratch.runs),
        };
        (Some(read), started)
    }

    /// How sparse reads are priced: in full when a test forces plans, so a forced sparse read
    /// finds its price.
    fn sparse_pricing(&self) -> SparsePricing {
        #[cfg(test)]
        if self.plan_override.is_some() {
            return SparsePricing::Full;
        }
        SparsePricing::Bounded
    }

    /// How `layer`'s decoded rows combine into estimates around `centroid`, the query's centroid
    /// score.
    fn combine_ctx(&self, layer: usize, centroid: Similarity) -> CombineCtx {
        let spec = &self.layers[layer];
        let cluster_score = centroid.score();
        let query_norm = spec.query.score_query_norm(cluster_score);
        CombineCtx {
            metric: self.metric,
            dimension: self.dimension,
            query_norm_squared: query_norm * query_norm,
            query_error_squared: spec.query_error_squared,
            cluster_score,
            width_unknown: spec.query.width_unknown(),
        }
    }

    /// Scores unseen rows on layer 0 and admits those that can reach the pruning threshold. Every
    /// row's survival score goes to `fold`, pruned or not. `handed` is the cluster as the source
    /// handed it, before a replicated segment's seen rows were dropped from `rows`.
    #[allow(clippy::too_many_arguments)]
    fn admit(
        &mut self,
        rows: &ClusterRows<'_>,
        handed: &ClusterRows<'_>,
        read: LayerRead,
        cluster: &QuantizedClusterReader<'_>,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
        scratch: &mut ReadScratch,
        fold: Option<Fold<'_>>,
    ) -> crate::Result<()> {
        let centroid = match rows.centroid {
            Some(centroid) => centroid,
            None => self.read_centroid(rows.cluster)?,
        };
        // The threshold as of the clusters admitted so far, before this cluster's rows enter.
        let prior = self.admission_threshold(bound);
        if let Some(threshold) = prior.filter(|_| scores_whole_band(rows, handed, read)) {
            let unseen = UnseenRows {
                whole: handed,
                unseen: rows,
            };
            return self.admit_unseen_from_band(
                unseen, cluster, centroid, threshold, bound, keys, scratch, fold,
            );
        }
        let spec = self.layers[0];
        decode_layer(&spec, rows, read, cluster, &mut self.decoded, scratch)?;
        self.layer0_scored += rows.len();
        let ctx = self.combine_ctx(0, centroid);
        match prior {
            Some(threshold) => {
                combine_initial(
                    &ctx,
                    &self.decoded,
                    &mut self.admission_columns,
                    0..rows.len(),
                );
                if let Some(mut fold) = fold {
                    let columns = &self.admission_columns;
                    fold.upper_endpoints(
                        &columns.estimates[..rows.len()],
                        &columns.sigmas[..rows.len()],
                        self.candidates.kappa(),
                    );
                }
                self.select_admitted(rows, threshold);
                let at = self.candidates.push_selected(
                    rows,
                    centroid,
                    &self.admission_columns,
                    &self.admission_keep,
                );
                self.layer0_admission_pruned += rows.len() - at.len();
                self.offer_admitted(at, bound, keys)?;
            }
            None => {
                let at = self.candidates.push_block(rows, centroid);
                combine_initial(
                    &ctx,
                    &self.decoded,
                    &mut self.candidates.columns,
                    at.clone(),
                );
                if let Some(mut fold) = fold {
                    let columns = &self.candidates.columns;
                    fold.upper_endpoints(
                        &columns.estimates[at.clone()],
                        &columns.sigmas[at.clone()],
                        self.candidates.kappa(),
                    );
                }
                self.offer_admitted(at, bound, keys)?;
            }
        }
        Ok(())
    }

    /// Offers the block just admitted at `at` to `bound`, after reading the keys of its rows the
    /// bound would not turn away. Under a late filter nothing is offered and no key is read: only
    /// rows matching the filter may take a slot.
    fn offer_admitted(
        &mut self,
        at: Range<usize>,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
    ) -> crate::Result<()> {
        if self.late_filter {
            return Ok(());
        }
        self.candidates
            .read_keys(self.candidates.blocks() - 1, bound, keys)?;
        bound.offer(
            self.candidates
                .entries(at, self.segment_ord)
                .filter(|candidate| keys.accepts(candidate.by)),
        );
        Ok(())
    }

    /// Admits the unseen rows of a whole cluster read as a band: the band is decoded and combined
    /// whole through the contiguous kernel and batch decoders, and a row is kept when it is unseen
    /// and its upper endpoint reaches `threshold`. Each row's estimate, sigma, fold score and
    /// candidate entry are the ones the per-row path computes; the seen rows' sidecars are decoded
    /// and validated too.
    #[allow(clippy::too_many_arguments)]
    fn admit_unseen_from_band(
        &mut self,
        rows: UnseenRows<'_, '_>,
        cluster: &QuantizedClusterReader<'_>,
        centroid: Similarity,
        threshold: Threshold,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
        scratch: &mut ReadScratch,
        fold: Option<Fold<'_>>,
    ) -> crate::Result<()> {
        let UnseenRows { whole, unseen } = rows;
        let offsets = unseen
            .offsets
            .expect("the unseen rows of a whole cluster carry offsets");
        let spec = self.layers[0];
        decode_layer(
            &spec,
            whole,
            LayerRead::Band,
            cluster,
            &mut self.decoded,
            scratch,
        )?;
        self.layer0_scored += unseen.len();
        let ctx = self.combine_ctx(0, centroid);
        combine_initial(
            &ctx,
            &self.decoded,
            &mut self.admission_columns,
            0..whole.len(),
        );
        let kappa = self.candidates.kappa();
        let columns = &self.admission_columns;
        // Unseen rows only, in row order: the scores and order the per-row path folds.
        self.admission_upper.clear();
        self.admission_upper.extend(offsets.iter().map(|&row| {
            let row = row as usize;
            Estimate(columns.estimates[row])
                .upper(columns.sigmas[row], kappa)
                .0
        }));
        if let Some(mut fold) = fold {
            fold.scores(&self.admission_upper);
        }
        self.admission_keep.clear();
        self.admission_keep.extend(
            offsets
                .iter()
                .zip(&self.admission_upper)
                .filter(|&(_, &upper)| threshold.admits(UpperEndpoint(upper)))
                .map(|(&row, _)| row),
        );
        #[cfg(test)]
        self.admission_uppers.extend(
            offsets
                .iter()
                .zip(&self.admission_upper)
                .map(|(&row, &upper)| (BlockAddress::new(whole.cluster as u32, row), upper)),
        );
        let at = self.candidates.push_selected(
            whole,
            centroid,
            &self.admission_columns,
            &self.admission_keep,
        );
        self.layer0_admission_pruned += unseen.len() - at.len();
        self.offer_admitted(at, bound, keys)?;
        #[cfg(test)]
        {
            self.whole_band_admissions += 1;
        }
        Ok(())
    }

    /// Fills `admission_keep` with rows whose upper endpoint reaches `threshold`.
    fn select_admitted(&mut self, rows: &ClusterRows<'_>, threshold: Threshold) {
        debug_assert_eq!(self.admission_columns.estimates.len(), rows.len());
        let kappa = self.candidates.kappa();
        self.admission_keep.clear();
        for index in 0..rows.len() {
            let estimate = Estimate(self.admission_columns.estimates[index]);
            let sigma = self.admission_columns.sigmas[index];
            let upper = estimate.upper(sigma, kappa);
            if threshold.admits(upper) {
                self.admission_keep.push(index as u32);
            }
        }
        #[cfg(test)]
        for (index, row) in rows.local_rows().enumerate() {
            let upper = Estimate(self.admission_columns.estimates[index])
                .upper(self.admission_columns.sigmas[index], kappa);
            self.admission_uppers
                .push((BlockAddress::new(rows.cluster as u32, row as u32), upper.0));
        }
    }

    /// The threshold admission prunes at: the shared slot, or `None` when unset / pruning is off.
    fn admission_threshold(&mut self, bound: &mut PruningBound<G::By>) -> Option<Threshold> {
        #[cfg(test)]
        if self.admission_pruning_disabled {
            return None;
        }
        bound
            .shared_threshold()
            .map(|score| Threshold(crate::vector::search::interval::LowerEndpoint(score)))
    }

    /// Refines block `b`'s candidates with `layer`, read as `read` from `cluster`.
    fn refine(
        &mut self,
        layer: usize,
        b: usize,
        read: LayerRead,
        cluster: &QuantizedClusterReader<'_>,
        scratch: &mut ReadScratch,
    ) -> crate::Result<()> {
        let spec = self.layers[layer];
        decode_layer(
            &spec,
            &self.candidates.rows(b),
            read,
            cluster,
            &mut self.decoded,
            scratch,
        )?;
        let block = self.candidates.block(b);
        let (centroid, at) = (block.centroid, block.at.clone());
        let ctx = self.combine_ctx(layer, centroid);
        combine_refine(&ctx, &self.decoded, &mut self.candidates.columns, at);
        Ok(())
    }

    /// Drops block `b`'s candidates whose upper endpoint fell below the shared slot since the last
    /// boundary, before the block is read; returns the rows dropped.
    fn recheck(&mut self, b: usize, bound: &mut PruningBound<G::By>) -> usize {
        let segment_ord = self.segment_ord;
        match bound.shared_threshold() {
            Some(kth) => self.candidates.recheck(
                b,
                Threshold(crate::vector::search::interval::LowerEndpoint(kth)),
                |row, by| bound.counts(row_address(segment_ord, row), by, kth),
            ),
            None => 0,
        }
    }

    /// The query's similarity to `cluster`'s centroid, from its stored row, scored as the router
    /// scores it.
    fn read_centroid(&mut self, cluster: usize) -> crate::Result<Similarity> {
        let _centroid = enter_vector_stage(VectorStage::Centroid);
        let row = self.index.centroid_row(cluster)?;
        self.centroid_reads += 1;
        Ok(self.metric.similarity_bytes::<f32>(self.widened, &row))
    }

    /// Records the candidates `layer` scored and prunes them at its boundary. The candidates the
    /// bound would not turn away are offered first, their keys read where unread.
    fn prune(
        &mut self,
        layer: usize,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
        report: &mut ScanReport,
    ) -> crate::Result<()> {
        // Layer 0's kernel scores every admitted row; admission pruning drops rows before they
        // become candidates, so the scored count keeps its own counter.
        if layer == 0 {
            report.layers[0].admission_pruned = self.layer0_admission_pruned;
            report.layers[0].scored = self.layer0_scored;
        } else {
            report.layers[layer].scored = self.candidates.len();
        }
        #[cfg(test)]
        {
            // Layer 0's candidates are listed in admission order, later layers' in row order.
            let row_order = layer > 0;
            report
                .trace
                .estimate_rows
                .push(self.candidates.estimate_trace(row_order));
            report
                .trace
                .layer_columns
                .push(self.candidates.column_trace(row_order));
        }
        let _boundary = enter_vector_stage(VectorStage::Boundary(layer as u8));
        if !self.late_filter {
            if G::KEYED {
                for b in 0..self.candidates.blocks() {
                    self.candidates.read_keys(b, bound, keys)?;
                }
            }
            bound.offer(
                self.candidates
                    .live_offers(self.segment_ord)
                    .into_iter()
                    .filter(|candidate| keys.accepts(candidate.by)),
            );
        }
        let kth = bound.shared_threshold();
        let segment_ord = self.segment_ord;
        let counted =
            |row, by| kth.is_some_and(|kth| bound.counts(row_address(segment_ord, row), by, kth));
        self.candidates.band_by(
            kth.map(|score| Threshold(crate::vector::search::interval::LowerEndpoint(score))),
            |row, by| {
                // At layer 0 the bound holds each row at the lower endpoint of the interval
                // tested here, so a counted row always reaches the threshold.
                debug_assert!(
                    layer > 0 || !counted(row, by),
                    "layer 0 dropped counted {row:?}"
                );
                layer > 0 && counted(row, by)
            },
            |by| keys.accepts(by),
        );
        report.layers[layer].survivors = self.candidates.len();
        #[cfg(test)]
        report
            .trace
            .boundary_rows
            .push(self.candidates.row_addresses());
        Ok(())
    }
}

/// The address of `row` in segment `segment_ord`.
#[inline]
fn row_address(segment_ord: SegmentOrdinal, row: BlockAddress) -> RowAddress {
    RowAddress {
        segment_ord,
        block_address: row,
    }
}

/// A whole cluster as the source handed it, and its rows not seen in earlier clusters.
#[derive(Clone, Copy)]
struct UnseenRows<'r, 'a> {
    whole: &'r ClusterRows<'a>,
    unseen: &'r ClusterRows<'a>,
}

/// Whether `rows`, the unseen rows of the whole cluster `handed`, are scored from the whole band:
/// the band is read anyway, and with at least three in four rows unseen the contiguous kernel and
/// batch decoders over every row cost less than gathering the unseen ones.
fn scores_whole_band(rows: &ClusterRows<'_>, handed: &ClusterRows<'_>, read: LayerRead) -> bool {
    #[cfg(test)]
    if WHOLE_BAND_ADMISSION_OFF.with(Cell::get) {
        return false;
    }
    read == LayerRead::Band
        && handed.offsets.is_none()
        && rows.offsets.is_some()
        && 4 * rows.len() >= 3 * handed.len()
}

// --- Segment scan ---

/// A routed scan's progress across clusters: the schedule of the refinements that tighten the
/// pruning threshold during probing and, when the RateAPS is on, the admission-rate measurement.
#[derive(Default)]
pub(crate) struct RateApsState {
    /// Whether survival scores are measured; off, only the refinement schedule is kept.
    measures_admission: bool,
    /// Survival scores seen before the fill; they size the grid and nothing else.
    prefill: Vec<f32>,
    rows: usize,
    histograms: Option<AdmissionHistograms>,
    /// The row count the next refinement is due at; zero until the pruning threshold exists.
    next_refinement: usize,
}

impl RateApsState {
    /// The refinement schedule, with the admission-rate measurement when `measures_admission`.
    pub(crate) fn new(measures_admission: bool) -> Self {
        Self {
            measures_admission,
            ..Self::default()
        }
    }

    pub(crate) fn refinement_due(&mut self) -> bool {
        if self.next_refinement == 0 || self.rows < self.next_refinement {
            return false;
        }
        self.next_refinement = self.rows.saturating_mul(2);
        true
    }
}

/// Some of a scan's candidates, by block.
#[derive(Default)]
struct BestRows {
    /// A block, and where its rows lie in `offsets` and `at`, and in `docs`.
    selections: Vec<(usize, Range<usize>, Range<usize>)>,
    offsets: Vec<u32>,
    /// The rows' documents, for the blocks that hold their candidates'.
    docs: Vec<DocId>,
    /// The rows' places among their block's candidates.
    at: Vec<usize>,
}

impl BestRows {
    /// The rows of the `selection`-th entry of `selections`, picked from `candidates`.
    fn rows<'s, G: RowKeys>(
        &'s self,
        candidates: &'s QuantizedCandidates<G>,
        selection: usize,
    ) -> ClusterRows<'s> {
        let (b, rows, docs) = self.selections[selection].clone();
        let group = candidates.rows(b);
        ClusterRows {
            offsets: Some(&self.offsets[rows]),
            docs: group.docs.map(|_| &self.docs[docs]),
            ..group
        }
    }
}

/// The rows of `rows` whose document `unseen` accepts, written to `offsets` and `docs`. It is asked
/// once per row, in order.
fn unseen_rows<'s>(
    mut unseen: impl FnMut(DocId) -> bool,
    rows: &ClusterRows<'_>,
    offsets: &'s mut Vec<u32>,
    docs: &'s mut Vec<DocId>,
) -> ClusterRows<'s> {
    let row_docs = rows
        .docs
        .expect("a replicated segment's rows carry their doc ids");
    debug_assert_eq!(row_docs.len(), rows.len());
    offsets.clear();
    docs.clear();
    offsets.resize(row_docs.len(), 0);
    docs.resize(row_docs.len(), 0);
    // Each row is written at the next free slot, which advances only for an unseen document, so the
    // loop has no branch on it.
    let mut kept = 0usize;
    let mut keep = |offset: u32, doc: DocId| {
        let fresh = unseen(doc);
        offsets[kept] = offset;
        docs[kept] = doc;
        kept += usize::from(fresh);
    };
    match rows.offsets {
        None => {
            for (offset, &doc) in (0u32..).zip(row_docs) {
                keep(offset, doc);
            }
        }
        Some(selected) => {
            for (&offset, &doc) in selected.iter().zip(row_docs) {
                keep(offset, doc);
            }
        }
    }
    offsets.truncate(kept);
    docs.truncate(kept);
    ClusterRows {
        cluster: rows.cluster,
        rows: rows.rows.clone(),
        offsets: Some(&offsets[..]),
        docs: Some(&docs[..]),
        centroid: rows.centroid,
    }
}

/// A late filter opened over a wave's candidates, before it is checked.
pub(crate) struct WaveFilter {
    pub(crate) filter: ShortlistFilter,
    /// The candidates the filter was opened with, by document.
    candidates: Vec<(DocId, BlockAddress)>,
}

/// One segment's IVF scan. A cluster source supplies each cluster's rows; the scan shortlists them
/// under the segment's quantization, keeps the pruning bound, and scores what is left exactly.
pub(crate) struct SegmentScan<'a, T, K, C, G = NoKeys>
where
    T: VectorElement,
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
    G: RowKeys,
{
    exact: ExactScorer<'a, T, K, C, G>,
    /// The segment's pruning bound.
    bound: PruningBound<G::By>,
    /// Reads the slot identity of the rows offered to the bound.
    keys: G,
    /// The quantized cascade; `None` scores every shortlisted row exactly.
    quantized: Option<QuantizedState<'a, G>>,
    scratch: ReadScratch,
    /// The documents held by the clusters opened so far, on a routed scan of a replicated segment:
    /// a document's second copy is dropped before scoring, so each document is decided by the
    /// first opened cluster holding it and never reaches the bound or the heap twice.
    seen: Option<BitSet>,
    /// While a wave is hinted, `seen` as it will be when each of its clusters is scored: the
    /// documents of the clusters hinted before it as well. A read is planned for the documents
    /// left to score, so a hint planned for more of them may name a read the scan does not
    /// make.
    seen_in_wave: Option<BitSet>,
    /// Rows dropped as a document's second copy.
    replication_dropped: usize,
    /// A replicated cluster's rows left after dropping previously encountered documents.
    unseen_offsets: Vec<u32>,
    unseen_docs: Vec<DocId>,
    /// The candidate blocks by cluster id, which is row order; set when the shortlist closes.
    by_cluster: Vec<usize>,
    /// The refinement schedule and admission-rate measurement. The scan's own is `None` unless the
    /// RateAPS is on; a global search swaps in the one its segments share.
    rate: Option<RateApsState>,
    recall_fraction: Option<f64>,
    /// The hits the scan returns; the exact phase scores this many best estimates first.
    top_n: usize,
    report: ScanReport,
    late_filter: Option<(&'a dyn Weight, &'a SegmentReader, VectorFilterStrategy)>,
    reader: &'a VectorIndexReader,
    /// What the boundaries of the waves that ended counted, by layer.
    ended: Vec<LayerReport>,
    /// Hints each pass's reads ahead of it; a global search swaps in the one its segments share.
    ahead: LookAhead,
    /// Hints the late filter's checks.
    filter_ahead: LookAhead,
    /// The read hinted for each of `by_cluster` at the layer a wave reads next.
    hinted_reads: Vec<Option<Read>>,
}

impl<'a, T, K, C, G> SegmentScan<'a, T, K, C, G>
where
    T: VectorElement,
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
    G: RowKeys,
{
    /// Fails with `DataCorruption` when a quantized query meets a segment without quantized slots.
    pub(crate) fn new(
        reader: &'a VectorIndexReader,
        index: &'a ClusterIndex,
        query: ScoringQuery<'a, T>,
        config: ScanConfig,
        bound: PruningBound<G::By>,
        keys: G,
        segment_ord: SegmentOrdinal,
        (tie_break, tie_comparator): (&'a mut K, C),
    ) -> crate::Result<Self> {
        let quantized = if let Some(quantized) = query.quantized {
            let field = reader.quantization()?.ok_or_else(|| {
                DataCorruption::comment_only("quantized query requires quantized slots")
            })?;
            Some(QuantizedState::new(
                quantized,
                query.query.widened(),
                field,
                reader,
                index,
                segment_ord,
                &config,
            ))
        } else {
            None
        };
        let layers = quantized.as_ref().map_or(0, |state| state.layers.len());
        let recall_fraction = config
            .adaptive_probing
            .filter(|_| config.top_n > 0)
            .map(|p| p.admission_fraction);
        Ok(Self {
            late_filter: None,
            reader,
            ahead: config.prefetch.look_ahead(),
            filter_ahead: config.prefetch.look_ahead(),
            ended: vec![LayerReport::default(); layers],
            hinted_reads: Vec::new(),
            exact: ExactScorer::new(
                reader,
                query.query,
                config.top_n,
                segment_ord,
                tie_break,
                tie_comparator,
            ),
            bound,
            keys,
            quantized,
            scratch: ReadScratch::default(),
            seen: (reader.replicated() && config.source_may_repeat_docs)
                .then(|| BitSet::with_max_value(reader.max_doc())),
            seen_in_wave: None,
            replication_dropped: 0,
            unseen_offsets: Vec::new(),
            unseen_docs: Vec::new(),
            by_cluster: Vec::new(),
            recall_fraction,
            rate: recall_fraction.map(|_| RateApsState::new(true)),
            top_n: config.top_n,
            report: ScanReport {
                layers: vec![LayerReport::default(); layers],
                ..ScanReport::default()
            },
        })
    }

    pub(crate) fn with_late_filter(
        mut self,
        filter: Option<(&'a dyn Weight, &'a SegmentReader, VectorFilterStrategy)>,
    ) -> Self {
        if filter.is_some() {
            self.recall_fraction = None;
            self.rate = None;
        }
        if let Some(state) = &mut self.quantized {
            state.late_filter = filter.is_some();
            if state.late_filter {
                state.exact = None;
            }
        }
        self.late_filter = filter;
        self
    }

    pub(crate) fn needs_more_matches(&self) -> bool {
        self.late_filter.is_some() && self.bound.shared_threshold().is_none()
    }

    /// Swaps the top k, unless `topk` is `None`, the rate and the look-ahead the scan works
    /// against with those of a search over several segments.
    pub(crate) fn swap_shared(
        &mut self,
        topk: Option<&mut TopK<G::By>>,
        rate: &mut Option<RateApsState>,
        ahead: &mut LookAhead,
    ) {
        if let Some(topk) = topk {
            self.bound.swap_topk(topk);
        }
        std::mem::swap(&mut self.rate, rate);
        std::mem::swap(&mut self.ahead, ahead);
    }

    /// Scores one segment: shortlists each cluster `source` supplies, narrows the shortlist one
    /// quantized layer at a time, then scores what is left exactly, the best estimates first.
    pub(crate) fn run(&mut self, source: &mut impl ClusterSource) -> crate::Result<()> {
        self.shortlist_all(source)?;
        self.narrow_shortlist()?;
        if best_estimates_first() {
            let best = self.refinement_candidates(self.top_n);
            self.refine_topk(&best)?;
        }
        self.score_shortlist()
    }

    /// Scores layer 0 of each cluster `source` supplies until it stops or the admission rate says
    /// the rest hold too few of the top k.
    pub(crate) fn shortlist_all(&mut self, source: &mut impl ClusterSource) -> crate::Result<()> {
        let _stage = enter_vector_stage(self.shortlist_stage());
        let (mut served, mut hinted) = (0, 0);
        loop {
            self.look_ahead(source, served, &mut hinted);
            let Some(rows) = source.next()? else {
                break;
            };
            served += 1;
            let scored = self.shortlist(&rows)?;
            source.admitted(scored)?;
            if self.recall_reached(source.work_meter()) {
                break;
            }
        }
        Ok(())
    }

    /// Hints the layer-0 reads of the cluster `source` returns next and of those after it, where
    /// the source gives their rows ahead of their turn. `served` clusters came before; `hinted` is
    /// the walk's cursor.
    fn look_ahead(&mut self, source: &mut impl ClusterSource, served: usize, hinted: &mut usize) {
        let mut ahead = std::mem::replace(&mut self.ahead, LookAhead::new(0));
        ahead.advance(hinted, served, usize::MAX, usize::MAX, |item| {
            source
                .peek(item - served)
                .is_some_and(|rows| self.prefetch(&rows))
        });
        self.ahead = ahead;
    }

    /// Starts hinting the clusters of a wave, which [`Self::prefetch`] is then given in the order
    /// they are scored.
    pub(crate) fn start_wave_hints(&mut self) {
        self.seen_in_wave.clone_from(&self.seen);
    }

    /// Ends the hints [`Self::start_wave_hints`] started.
    pub(crate) fn end_wave_hints(&mut self) {
        self.seen_in_wave = None;
    }

    /// Hints the read [`Self::shortlist`] would plan for `rows`, less the documents scored already
    /// or, while a wave is hinted, scored by then; returns whether storage started any I/O.
    pub(crate) fn prefetch(&mut self, rows: &ClusterRows<'_>) -> bool {
        let Some(state) = &self.quantized else {
            return false;
        };
        let (offsets, docs) = (&mut self.unseen_offsets, &mut self.unseen_docs);
        let unseen = match (&mut self.seen_in_wave, &self.seen) {
            (Some(seen), _) => Some(unseen_rows(|doc| seen.insert(doc), rows, offsets, docs)),
            (None, Some(seen)) => Some(unseen_rows(|doc| !seen.contains(doc), rows, offsets, docs)),
            (None, None) => None,
        };
        let selected = unseen
            .as_ref()
            .filter(|unseen| unseen.len() != rows.len())
            .unwrap_or(rows);
        selected.len() > 0
            && state.prefetch_layer(
                selected,
                0,
                |rows, scratch| self.exact.prefetch(rows, scratch),
                &mut self.scratch,
            )
    }

    /// Readies `by_cluster` for a pass whose reads are hinted: drops the candidates the pruning
    /// threshold has risen past, then the blocks left without any, so the look-ahead counts
    /// clusters the pass reads. Returns the rows dropped.
    fn drop_unread(&mut self) -> usize {
        let mut dropped = 0;
        if let (true, Some(state)) = (self.ahead.enabled(), &mut self.quantized) {
            self.by_cluster.retain(|&b| {
                dropped += state.recheck(b, &mut self.bound);
                state.candidates.rows(b).len() > 0
            });
        }
        dropped
    }

    /// Whether a filter runs over the shortlist, after quantized scoring.
    pub(crate) fn filters_shortlist(&self) -> bool {
        self.late_filter.is_some()
    }

    /// Whether rows are pruned against a threshold.
    pub(crate) fn has_threshold(&self) -> bool {
        self.bound.shared_threshold().is_some()
    }

    /// Whether the scan's admission rate may end the search before its budget is spent.
    pub(crate) fn stops_early(&self) -> bool {
        self.recall_fraction.is_some()
    }

    pub(crate) fn recall_reached(&mut self, meter: &mut WorkMeter) -> bool {
        let reached = self
            .recall_fraction
            .zip(self.bound.shared_threshold())
            .and_then(|(fraction, bar)| {
                self.rate
                    .as_ref()?
                    .histograms
                    .as_ref()?
                    .reading(bar)
                    .map(|reading| reading.reached(fraction))
            })
            .unwrap_or(false);
        let reached = meter.adaptive_stop(reached);
        self.report.recall_reached |= reached;
        reached
    }

    /// Prunes the shortlist at layer 0's boundary, then refines and prunes it with each later
    /// quantized layer. What survives is scored by [`Self::score_shortlist`].
    pub(crate) fn narrow_shortlist(&mut self) -> crate::Result<()> {
        self.close_shortlist()?;
        if self.late_filter.is_some() {
            return self.filter_shortlist();
        }
        for layer in self.refining_layers() {
            self.narrow(layer)?;
        }
        Ok(())
    }

    pub(crate) fn refinement_candidates(&self, limit: usize) -> Vec<Candidate> {
        let Some(state) = &self.quantized else {
            return Vec::new();
        };
        if state.late_filter {
            return Vec::new();
        }
        let mut candidates = state.candidates.live_candidates(state.segment_ord);
        if let Some(bar) = self.bound.shared_threshold() {
            candidates.retain(|candidate| candidate.bound.estimate() > bar);
        }
        if candidates.len() > limit {
            candidates.select_nth_unstable_by(limit, |a, b| {
                b.bound
                    .estimate()
                    .total_cmp(&a.bound.estimate())
                    .then_with(|| a.address.cmp(&b.address))
            });
            candidates.truncate(limit);
        }
        candidates
    }

    /// The candidates of this scan named in `top`, by block.
    fn best_rows(&mut self, top: &[Candidate]) -> BestRows {
        let mut best = BestRows::default();
        let Some(state) = &mut self.quantized else {
            return best;
        };
        let mut rows: Vec<_> = top
            .iter()
            .filter(|candidate| candidate.address.segment_ord == state.segment_ord)
            .map(|candidate| candidate.address.block_address)
            .collect();
        if rows.is_empty() {
            return best;
        }
        rows.sort_unstable();
        state.candidates.order_by_cluster(&mut self.by_cluster);
        let BestRows {
            selections,
            offsets,
            docs,
            at,
        } = &mut best;
        selections.reserve(self.by_cluster.len().min(rows.len()));
        offsets.reserve(rows.len());
        docs.reserve(rows.len());
        at.reserve(rows.len());
        for &b in &self.by_cluster {
            let group = state.candidates.rows(b);
            let group_offsets = group.offsets.unwrap();
            let (first, first_doc) = (offsets.len(), docs.len());
            // `rows` is in block, then row order, so a block's own are together. Their doc ids come
            // with them when the block holds its candidates'.
            let start = rows.partition_point(|row| {
                (row.block as usize, row.row as usize) < (group.cluster, group.rows.start)
            });
            for row in rows[start..].iter().take_while(|row| {
                row.block as usize == group.cluster && (row.row as usize) < group.rows.end
            }) {
                let offset = row.row - group.rows.start as u32;
                if let Ok(place) = group_offsets.binary_search(&offset) {
                    offsets.push(offset);
                    at.push(place);
                    if let Some(group_docs) = group.docs {
                        docs.push(group_docs[place]);
                    }
                }
            }
            if offsets.len() > first {
                selections.push((b, first..offsets.len(), first_doc..docs.len()));
            }
        }
        best
    }

    /// Hints the exact rows of the candidates in `top`, or the DocIds columns of the clusters
    /// whose documents are not in hand; [`Self::prefetch_best_exact`] then hints those clusters'
    /// rows.
    pub(crate) fn prefetch_best(&mut self, top: &[Candidate]) {
        let best = self.best_rows(top);
        let Some(state) = &self.quantized else {
            return;
        };
        for selection in 0..best.selections.len() {
            let rows = best.rows(&state.candidates, selection);
            self.exact.prefetch(&rows, &mut self.scratch);
        }
    }

    /// Hints the exact rows of the candidates named in `top` whose documents are not in hand:
    /// reads and keeps each such cluster's DocIds column first.
    pub(crate) fn prefetch_best_exact(&mut self, top: &[Candidate]) -> crate::Result<()> {
        let best = self.best_rows(top);
        let Some(state) = &self.quantized else {
            return Ok(());
        };
        for selection in 0..best.selections.len() {
            let rows = best.rows(&state.candidates, selection);
            let _fetch = enter_vector_stage(VectorStage::ExactFetch);
            if rows.docs.is_none() && self.exact.keep_cluster_docs(rows.cluster)? {
                self.exact.prefetch(&rows, &mut self.scratch);
            }
        }
        Ok(())
    }

    /// Scores the candidates named in `top` exactly, ahead of the rest, to raise the pruning
    /// threshold.
    pub(crate) fn refine_topk(&mut self, top: &[Candidate]) -> crate::Result<()> {
        let best = self.best_rows(top);
        let Some(state) = &mut self.quantized else {
            return Ok(());
        };
        // The rest of a refined cluster is scored later; its DocIds column is kept for that pass.
        self.exact.keep_doc_ids(true);
        let mut hinted = 0;
        let mut held = Vec::new();
        for (position, (b, rows, _)) in best.selections.iter().enumerate() {
            let candidates = &state.candidates;
            self.ahead.advance(
                &mut hinted,
                position,
                best.selections.len(),
                usize::MAX,
                |next| {
                    self.exact
                        .prefetch(&best.rows(candidates, next), &mut self.scratch)
                },
            );
            let group_held = candidates.held(*b);
            held.clear();
            held.extend(
                best.at[rows.clone()]
                    .iter()
                    .map(|&at| group_held.map_or(G::UNREAD, |held| held[at])),
            );
            let selected = best.rows(candidates, position);
            let scored = self.exact.score(
                &selected,
                Some(&held),
                &mut self.scratch,
                &mut self.bound,
                &mut self.keys,
                None,
            )?;
            self.report.exact_rows += scored;
            #[cfg(test)]
            self.report.trace.refined_topk_rows.extend(
                selected
                    .local_rows()
                    .map(|row| BlockAddress::new(selected.cluster as u32, row as u32)),
            );
            state
                .candidates
                .remove_rows(*b, &best.offsets[rows.clone()]);
        }
        self.exact.keep_doc_ids(false);
        Ok(())
    }

    fn filter_shortlist(&mut self) -> Result<()> {
        let (weight, reader, strategy) = self.late_filter.unwrap();
        let state = self
            .quantized
            .as_mut()
            .expect("post-filtering requires quantization");
        let threshold = self.bound.shared_threshold();
        // Visit the most promising upper bounds first. Only matching, exact-scored candidates
        // may raise the shared threshold; rejected neighbors must never prune valid results.
        let mut queue = BinaryHeap::from(
            self.by_cluster
                .iter()
                .flat_map(|&block| {
                    let candidates = &state.candidates;
                    candidates
                        .block(block)
                        .at
                        .clone()
                        .map(move |index| (block, index, candidates.upper(index)))
                })
                .filter(|(_, _, upper)| threshold.is_none_or(|bar| upper.0 >= bar))
                .map(|(block, index, upper)| RankedCandidate {
                    sim: Similarity::new(upper.0),
                    node: Reverse((block, index)),
                })
                .collect::<Vec<_>>(),
        );
        let mut batch = Vec::new();
        let mut refined = Vec::new();
        let mut indexed = Vec::new();
        let mut offsets = Vec::new();
        let mut indices = Vec::new();
        let mut doc_cache = HashMap::<usize, Vec<DocId>>::new();
        let mut next_offsets = Vec::new();
        let batch_size = strategy.shortlist_batch_size(self.top_n).max(1);
        while queue.peek().is_some_and(|next| {
            self.bound
                .shared_threshold()
                .is_none_or(|bar| next.sim.score() >= bar)
        }) {
            batch.clear();
            let threshold = self.bound.shared_threshold();
            while batch.len() < batch_size {
                let Some(next) = queue.peek() else {
                    break;
                };
                if threshold.is_some_and(|bar| next.sim.score() < bar) {
                    break;
                }
                batch.push(queue.pop().unwrap().node.0);
            }
            // Group each score-ranked batch by block so quantization reads stay contiguous.
            batch.sort_unstable();
            refined.clear();
            let groups: Vec<_> = batch.chunk_by(|a, b| a.0 == b.0).collect();
            let mut hinted = 0;
            for (position, &group) in groups.iter().enumerate() {
                self.ahead
                    .advance(&mut hinted, position, groups.len(), usize::MAX, |next| {
                        let group = groups[next];
                        let rows = state.candidates.rows(group[0].0);
                        let first = state.candidates.block(group[0].0).at.start;
                        next_offsets.clear();
                        next_offsets
                            .extend(group.iter().map(|&(_, i)| rows.offsets.unwrap()[i - first]));
                        let selected = ClusterRows {
                            offsets: Some(&next_offsets),
                            docs: None,
                            ..rows
                        };
                        (1..state.layers.len()).fold(false, |started, layer| {
                            state.prefetch_layer(
                                &selected,
                                layer,
                                |rows, scratch| self.exact.prefetch(rows, scratch),
                                &mut self.scratch,
                            ) | started
                        })
                    });
                let b = group[0].0;
                let block = state.candidates.block(b);
                let cluster = block.cluster;
                let centroid = block.centroid;
                let first = block.at.start;
                let rows = state.candidates.rows(b);
                offsets.clear();
                offsets.extend(group.iter().map(|&(_, i)| rows.offsets.unwrap()[i - first]));
                // The block's doc ids, one per candidate, where the source handed them.
                let block_docs = rows.docs;
                let selected = ClusterRows {
                    offsets: Some(&offsets),
                    docs: None,
                    ..rows
                };
                state.admission_columns.truncate(0);
                indices.clear();
                indices.extend(group.iter().map(|&(_, i)| i as u32));
                state
                    .admission_columns
                    .extend_selected(&state.candidates.columns, &indices);
                // Tighten the bounds through the remaining quantized layers before fetching doc
                // IDs or evaluating the filter. Full-precision scoring waits for filter matches.
                for layer in 1..state.layers.len() {
                    let _layer = enter_vector_stage(VectorStage::LayerScan(layer as u8));
                    let (read, view) = state.read_plan(&selected, layer, &mut self.scratch)?;
                    let Read::Layer(read) = read else {
                        unreachable!("post-filtering defers exact scoring");
                    };
                    self.report.layers[layer].scored += selected.len();
                    self.report.layers[layer].count(Read::Layer(read), selected.len());
                    decode_layer(
                        &state.layers[layer],
                        &selected,
                        read,
                        &view,
                        &mut state.decoded,
                        &mut self.scratch,
                    )?;
                    let ctx = state.combine_ctx(layer, centroid);
                    combine_refine(
                        &ctx,
                        &state.decoded,
                        &mut state.admission_columns,
                        0..selected.len(),
                    );
                    if layer + 1 < state.layers.len() {
                        self.report.layers[layer].survivors += selected.len();
                    }
                }
                for (i, &offset) in offsets.iter().enumerate() {
                    let upper = Estimate(state.admission_columns.estimates[i])
                        .upper(state.admission_columns.sigmas[i], state.candidates.kappa());
                    #[cfg(test)]
                    self.report
                        .trace
                        .late_filter_uppers
                        .push((BlockAddress::new(cluster as u32, offset), upper.0));
                    if threshold.is_none_or(|bar| upper.0 >= bar) {
                        let doc = match block_docs {
                            Some(docs) => docs[group[i].1 - first],
                            None => {
                                let docs = doc_cache.entry(cluster).or_default();
                                if docs.is_empty() {
                                    self.reader.read_doc_ids(cluster, docs)?;
                                }
                                docs[offset as usize]
                            }
                        };
                        refined.push(RankedCandidate {
                            sim: Similarity::new(upper.0),
                            node: Reverse((doc, BlockAddress::new(cluster as u32, offset))),
                        });
                    }
                }
            }
            if self.report.layers.len() > 1 {
                self.report.layers.last_mut().unwrap().survivors += refined.len();
            }
            // Restore score order after block-local refinement, then recheck the threshold as
            // each batch's matching exact scores improve the shared top-k. Before
            // `shared_threshold` is populated, no candidate can prune early, so size
            // warmup chunks up to the remaining slots needed for `top_n` (capped at
            // `BLOCK_WINDOW`) to amortize filter setup and `seek_danger_batch` without
            // overshooting exact vector reads.
            refined.sort_unstable_by_key(|candidate| Reverse(*candidate));
            let mut refined_offset = 0;
            while refined_offset < refined.len() {
                let threshold = self.bound.shared_threshold();
                let chunk_len = if threshold.is_some() {
                    MAX_SHORTLIST_FILTER_BATCH_SIZE
                } else {
                    let remaining = self.top_n.saturating_sub(self.bound.len());
                    remaining.clamp(MAX_SHORTLIST_FILTER_BATCH_SIZE, BLOCK_WINDOW as usize)
                };
                let end = (refined_offset + chunk_len).min(refined.len());
                let candidates = &refined[refined_offset..end];
                refined_offset = end;
                indexed.clear();
                indexed.extend(
                    candidates
                        .iter()
                        .take_while(|next| threshold.is_none_or(|bar| next.sim.score() >= bar))
                        .map(|next| next.node.0),
                );
                if indexed.is_empty() {
                    break;
                }
                strategy.filter_shortlist(weight, reader, &mut indexed, &mut self.filter_ahead)?;
                self.report.exact_rows += self.exact.score_candidates(
                    &indexed,
                    &mut self.scratch,
                    &mut self.bound,
                    &mut self.keys,
                    &mut self.ahead,
                )?;
                #[cfg(test)]
                self.report
                    .trace
                    .refined_topk_rows
                    .extend(indexed.iter().map(|&(_, address)| address));
            }
        }
        for &b in &self.by_cluster {
            state.candidates.retire(b);
        }
        Ok(())
    }

    // --- Waves ---

    /// Opens the late filter over every candidate of the wave whose upper endpoint reaches the
    /// pruning threshold; `None` without a late filter.
    pub(crate) fn open_late_filter(&mut self) -> crate::Result<Option<WaveFilter>> {
        let (Some((weight, segment, _)), Some(state)) = (self.late_filter, &mut self.quantized)
        else {
            return Ok(None);
        };
        let _filter = enter_vector_stage(VectorStage::NonVectorSearch);
        let mut candidates = Vec::with_capacity(state.candidates.len());
        let mut column = Vec::new();
        for b in 0..state.candidates.blocks() {
            state.recheck(b, &mut self.bound);
            let rows = state.candidates.rows(b);
            let offsets = rows.offsets.expect("a block's rows carry their offsets");
            let address = |row: u32| BlockAddress::new(rows.cluster as u32, row);
            match rows.docs {
                Some(docs) => {
                    candidates.extend(docs.iter().zip(offsets).map(|(&d, &row)| (d, address(row))))
                }
                None if offsets.is_empty() => {}
                None => {
                    self.reader.read_doc_ids(rows.cluster, &mut column)?;
                    candidates.extend(
                        offsets
                            .iter()
                            .map(|&row| (column[row as usize], address(row))),
                    );
                }
            }
        }
        let filter = ShortlistFilter::open(weight, segment, &mut candidates)?;
        Ok(Some(WaveFilter { filter, candidates }))
    }

    /// Checks the late filter over the wave's candidates and keeps those that match, which may then
    /// take slots of the bound.
    pub(crate) fn apply_late_filter(&mut self, filter: WaveFilter) {
        let _filter = enter_vector_stage(VectorStage::NonVectorSearch);
        let state = self
            .quantized
            .as_mut()
            .expect("a late filter needs quantization");
        let WaveFilter {
            filter,
            mut candidates,
        } = filter;
        filter.retain_matches(&mut candidates);
        candidates.sort_unstable_by_key(|&(_, address)| address);
        let mut kept = Vec::new();
        for b in 0..state.candidates.blocks() {
            let cluster = state.candidates.block(b).cluster as u32;
            let first = candidates.partition_point(|(_, address)| address.block < cluster);
            kept.clear();
            kept.extend(
                candidates[first..]
                    .iter()
                    .take_while(|(_, address)| address.block == cluster)
                    .map(|(_, address)| address.row),
            );
            state.candidates.keep_rows(b, &kept);
        }
        state.late_filter = false;
    }

    /// Drops the candidates the pruning threshold has risen past, then hints `layer`'s codes of the
    /// others, or their exact rows where the plan scores them directly. Exact rows whose documents
    /// are not in hand are hinted by their cluster's DocIds column; [`Self::prefetch_exact_rows`]
    /// hints the rows themselves once that column is in.
    pub(crate) fn prefetch_narrow(&mut self, layer: usize) {
        let Some(state) = &mut self.quantized else {
            return;
        };
        self.hinted_reads.clear();
        for &b in &self.by_cluster {
            self.report.layers[layer].recheck_dropped += state.recheck(b, &mut self.bound);
            let rows = state.candidates.rows(b);
            let mut read = None;
            if rows.len() > 0 {
                (read, _) = state.prefetch_planned(
                    &rows,
                    layer,
                    |rows, scratch| self.exact.prefetch(rows, scratch),
                    &mut self.scratch,
                );
            }
            self.hinted_reads.push(read);
        }
    }

    /// Hints the exact rows that `layer` reads, of the candidates whose documents are not in hand:
    /// reads and keeps each such cluster's DocIds column first. At `layer` past the last, the rows
    /// are those of the exact phase.
    pub(crate) fn prefetch_exact_rows(&mut self, layer: usize) -> crate::Result<()> {
        let Some(state) = &mut self.quantized else {
            return Ok(());
        };
        for &b in &self.by_cluster {
            let rows = state.candidates.rows(b);
            if rows.len() == 0 || rows.docs.is_some() {
                continue;
            }
            if layer < state.layers.len() {
                let (read, _) = state.read_plan(&rows, layer, &mut self.scratch)?;
                if read != Read::Exact {
                    continue;
                }
            }
            let _fetch = enter_vector_stage(VectorStage::ExactFetch);
            if self.exact.keep_cluster_docs(rows.cluster)? {
                self.exact.prefetch(&rows, &mut self.scratch);
            }
        }
        Ok(())
    }

    /// Drops the candidates the pruning threshold has risen past, then hints the exact rows of the
    /// others, or the DocIds columns of those whose documents are not in hand.
    pub(crate) fn prefetch_survivors(&mut self) {
        let Some(state) = &mut self.quantized else {
            return;
        };
        for &b in &self.by_cluster {
            self.report.exact_recheck_dropped += state.recheck(b, &mut self.bound);
            let rows = state.candidates.rows(b);
            if rows.len() > 0 {
                self.exact.prefetch(&rows, &mut self.scratch);
            }
        }
    }

    /// Ends a wave whose candidates are all scored exactly or dropped: empties the shortlist for
    /// the next one and keeps what its boundaries counted.
    pub(crate) fn end_wave(&mut self) {
        let Some(state) = &mut self.quantized else {
            return;
        };
        state.candidates.clear();
        state.late_filter = self.late_filter.is_some();
        self.by_cluster.clear();
        self.exact.drop_kept_docs();
        for (index, (layer, ended)) in self
            .report
            .layers
            .iter_mut()
            .zip(&mut self.ended)
            .enumerate()
        {
            // Layer 0's scored rows are counted over the whole scan.
            if index > 0 {
                ended.scored += std::mem::take(&mut layer.scored);
            }
            ended.survivors += std::mem::take(&mut layer.survivors);
        }
    }

    /// The stage the shortlist is built in: layer 0, or the exact scan at full precision.
    pub(crate) fn shortlist_stage(&self) -> VectorStage {
        match self.quantized {
            Some(_) => VectorStage::LayerScan(0),
            None => VectorStage::ExactScan,
        }
    }

    /// Orders the candidate blocks by cluster and prunes the shortlist at layer 0's boundary.
    pub(crate) fn close_shortlist(&mut self) -> crate::Result<()> {
        let Some(state) = &mut self.quantized else {
            return Ok(());
        };
        state.candidates.order_by_cluster(&mut self.by_cluster);
        state.prune(0, &mut self.bound, &mut self.keys, &mut self.report)
    }

    /// The quantized layers after layer 0; none at full precision.
    pub(crate) fn refining_layers(&self) -> Range<usize> {
        1..self
            .quantized
            .as_ref()
            .map_or(1, |state| state.layers.len())
    }

    /// Adds a cluster's rows to the shortlist: scored immediately at full precision or when an
    /// exact read is strictly cheaper than the layer-0 read, otherwise as quantized candidates.
    /// Returns eligible rows, including duplicate copies, for probe-budget accounting.
    pub(crate) fn shortlist(&mut self, rows: &ClusterRows<'_>) -> crate::Result<usize> {
        let _stage = enter_vector_stage(self.shortlist_stage());
        let len = rows.len();
        debug_assert!(len > 0, "empty clusters never reach the scan");
        #[cfg(test)]
        self.report.trace.scored_rows.extend(
            rows.local_rows()
                .map(|row| BlockAddress::new(rows.cluster as u32, row as u32)),
        );
        let unseen = self.seen.as_mut().map(|seen| {
            let unseen = unseen_rows(
                |doc| seen.insert(doc),
                rows,
                &mut self.unseen_offsets,
                &mut self.unseen_docs,
            );
            self.replication_dropped += len - unseen.len();
            unseen
        });
        let selected = unseen
            .as_ref()
            .filter(|unseen| unseen.len() != len)
            .unwrap_or(rows);
        if selected.len() > 0 {
            // Planned and priced on the rows left to score; `len` stays the probe charge.
            let (read, cluster) = match &self.quantized {
                Some(state) => {
                    let (read, cluster) = state.read_plan(selected, 0, &mut self.scratch)?;
                    (read, Some(cluster))
                }
                None => (Read::Exact, None),
            };
            if self.quantized.is_some() {
                self.report.layers[0].count(read, selected.len());
            }
            let fold = self
                .rate
                .as_mut()
                .filter(|rate| rate.measures_admission)
                .map(|rate| match &mut rate.histograms {
                    None => Fold::Prefill(&mut rate.prefill),
                    Some(histograms) => {
                        let grid = histograms.grid();
                        Fold::Binned(histograms.cluster_mut(), grid)
                    }
                });
            match read {
                Read::Exact => {
                    self.report.exact_rows += self.exact.score(
                        selected,
                        None,
                        &mut self.scratch,
                        &mut self.bound,
                        &mut self.keys,
                        fold,
                    )?;
                }
                Read::Layer(read) => {
                    if let (Some(state), Some(cluster)) = (&mut self.quantized, &cluster) {
                        state.admit(
                            selected,
                            rows,
                            read,
                            cluster,
                            &mut self.bound,
                            &mut self.keys,
                            &mut self.scratch,
                            fold,
                        )?;
                    }
                }
            }
        }
        self.report.candidates_scored += len;
        self.close_rate_cluster(len);
        Ok(len)
    }

    /// Ends a cluster of `len` rows for the refinement schedule and the admission-rate
    /// measurement. Once the shared pruning threshold exists, the first refinement is scheduled
    /// and, when admission is measured, the grid is set from it and every survival score so far.
    fn close_rate_cluster(&mut self, len: usize) {
        let Some(rate) = &mut self.rate else {
            return;
        };
        rate.rows += len;
        if let Some(histograms) = &mut rate.histograms {
            histograms.finish_cluster(len);
            return;
        }
        if rate.next_refinement > 0 {
            return;
        }
        let Some(bar) = self.bound.shared_threshold() else {
            return;
        };
        let w0 = rate.rows;
        rate.next_refinement = w0.saturating_mul(2);
        if rate.measures_admission {
            rate.histograms = Some(AdmissionHistograms::at_fill(bar, &rate.prefill, w0));
            rate.prefill = Vec::new();
        }
    }

    /// Refines each block's surviving candidates with `layer`, cluster by cluster, then prunes them
    /// at the layer's boundary. Each block first drops the candidates the pruning threshold has
    /// risen past, so its read is planned and priced on the rest. A block whose survivors are
    /// cheaper to read exactly is scored immediately and retired before the boundary, so no row
    /// counts both as an interval and as an exact score.
    pub(crate) fn narrow(&mut self, layer: usize) -> crate::Result<()> {
        let dropped = self.drop_unread();
        let Some(state) = &mut self.quantized else {
            return Ok(());
        };
        self.report.layers[layer].recheck_dropped += dropped;
        let stage = enter_vector_stage(VectorStage::LayerScan(layer as u8));
        let hinted_reads = std::mem::take(&mut self.hinted_reads);
        debug_assert!(
            hinted_reads.is_empty() || hinted_reads.len() == self.by_cluster.len(),
            "the hinted reads are those of these clusters, in this order"
        );
        let mut hinted = 0;
        for (position, &b) in self.by_cluster.iter().enumerate() {
            let blocks = self.by_cluster.len();
            self.ahead
                .advance(&mut hinted, position, blocks, usize::MAX, |next| {
                    let rows = state.candidates.rows(self.by_cluster[next]);
                    state.prefetch_layer(
                        &rows,
                        layer,
                        |rows, scratch| self.exact.prefetch(rows, scratch),
                        &mut self.scratch,
                    )
                });
            self.report.layers[layer].recheck_dropped += state.recheck(b, &mut self.bound);
            let group = state.candidates.rows(b);
            if group.len() == 0 {
                continue;
            }
            let hinted_read = hinted_reads.get(position).copied().flatten();
            let (read, cluster) =
                state.read_plan_as(hinted_read, &group, layer, &mut self.scratch)?;
            self.report.layers[layer].count(read, group.len());
            match read {
                Read::Exact => {
                    self.report.exact_rows += self.exact.score(
                        &group,
                        state.candidates.held(b),
                        &mut self.scratch,
                        &mut self.bound,
                        &mut self.keys,
                        None,
                    )?;
                    state.candidates.retire(b);
                }
                Read::Layer(read) => state.refine(layer, b, read, &cluster, &mut self.scratch)?,
            }
        }
        drop(stage);
        state.prune(layer, &mut self.bound, &mut self.keys, &mut self.report)
    }

    /// Scores the last boundary's survivors exactly, one block at a time in cluster order, after
    /// dropping each block's candidates the pruning threshold has risen past.
    pub(crate) fn score_shortlist(&mut self) -> crate::Result<()> {
        self.report.exact_recheck_dropped += self.drop_unread();
        let Some(state) = &mut self.quantized else {
            return Ok(());
        };
        let mut hinted = 0;
        for (position, &b) in self.by_cluster.iter().enumerate() {
            let blocks = self.by_cluster.len();
            self.ahead
                .advance(&mut hinted, position, blocks, usize::MAX, |next| {
                    // The exact scores so far may have raised the threshold past some rows.
                    let b = self.by_cluster[next];
                    self.report.exact_recheck_dropped += state.recheck(b, &mut self.bound);
                    let rows = state.candidates.rows(b);
                    rows.len() > 0 && self.exact.prefetch(&rows, &mut self.scratch)
                });
            self.report.exact_recheck_dropped += state.recheck(b, &mut self.bound);
            let group = state.candidates.rows(b);
            if group.len() > 0 {
                self.report.exact_rows += self.exact.score_survivors(
                    &group,
                    state.candidates.held(b),
                    &mut self.scratch,
                    &mut self.bound,
                    &mut self.keys,
                )?;
            }
        }
        Ok(())
    }

    /// Returns the hits, each hit's key under a keyed search, and the scan's report.
    pub(crate) fn finish(
        self,
        segment_ord: SegmentOrdinal,
    ) -> crate::Result<(TieBreakHits<K>, Vec<GroupKey>, ScanReport)> {
        let _assembly = enter_vector_stage(VectorStage::ResultAssembly);
        let mut report = self.report;
        report.cross_bound_publishes = self.bound.publishes;
        report.replication_dropped = self.replication_dropped;
        for (layer, ended) in report.layers.iter_mut().zip(self.ended) {
            layer.scored += ended.scored;
            layer.survivors += ended.survivors;
        }
        if let Some(state) = &self.quantized {
            report.centroid_reads = state.centroid_reads;
            #[cfg(test)]
            {
                report.trace.whole_band_admissions = state.whole_band_admissions;
                report.trace.admission_uppers = state.admission_uppers.clone();
            }
        }
        #[cfg(test)]
        {
            report.trace.exact_phase_rows = self.exact.exact_phase_rows.clone();
            report.trace.exact_scores = self.exact.exact_scores.clone();
        }
        let (hits, hit_keys) = self.exact.into_hits(segment_ord);
        report.distinct = self.keys.report().map(|reads| DistinctReport {
            groups: hit_keys.len(),
            ..reads
        });
        Ok((hits, hit_keys, report))
    }
}

#[cfg(test)]
mod tests {
    use common::BitSet;

    use super::unseen_rows;
    use crate::vector::search::cluster_source::ClusterRows;
    use crate::vector::test_support::Lcg;
    use crate::DocId;

    /// The replica drop keeps the rows whose document no earlier cluster held, in row order, marks
    /// every document seen and counts the rest, as a branching reference does: for whole clusters
    /// and gated selections over clusters sharing documents.
    #[test]
    fn unseen_rows_match_the_branching_reference() {
        let max_doc = 300;
        let mut rng = Lcg(11);
        let mut seen = BitSet::with_max_value(max_doc);
        let mut reference = BitSet::with_max_value(max_doc);
        let (mut offsets, mut docs) = (Vec::new(), Vec::new());
        let (mut hinted_offsets, mut hinted_docs) = (Vec::new(), Vec::new());
        let (mut dropped, mut reference_dropped) = (0, 0);
        for cluster in 0..40 {
            let cluster_docs: Vec<DocId> = (0..max_doc).filter(|_| rng.next_f32() > 0.8).collect();
            let rows = 0..cluster_docs.len();
            let selected: Vec<u32> = (0..cluster_docs.len() as u32)
                .filter(|_| rng.next_f32() > -0.5)
                .collect();
            let selected_docs: Vec<DocId> = selected
                .iter()
                .map(|&row| cluster_docs[row as usize])
                .collect();
            // Whole clusters and gated selections alternate.
            let (offsets_in, docs_in) = match cluster % 2 {
                0 => (None, &cluster_docs),
                _ => (Some(selected.as_slice()), &selected_docs),
            };
            let handed = ClusterRows {
                cluster,
                rows: rows.clone(),
                offsets: offsets_in,
                docs: Some(docs_in),
                centroid: None,
            };
            let mut want = (Vec::new(), Vec::new());
            for (position, &doc) in docs_in.iter().enumerate() {
                if reference.contains(doc) {
                    reference_dropped += 1;
                    continue;
                }
                reference.insert(doc);
                want.0
                    .push(offsets_in.map_or(position as u32, |o| o[position]));
                want.1.push(doc);
            }
            // A hint asks which rows are unseen and marks none.
            let hinted = unseen_rows(
                |doc| !seen.contains(doc),
                &handed,
                &mut hinted_offsets,
                &mut hinted_docs,
            );
            let got = unseen_rows(|doc| seen.insert(doc), &handed, &mut offsets, &mut docs);
            assert_eq!((hinted.offsets, hinted.docs), (got.offsets, got.docs));
            dropped += docs_in.len() - got.len();
            assert_eq!(got.offsets, Some(want.0.as_slice()), "cluster {cluster}");
            assert_eq!(got.docs, Some(want.1.as_slice()), "cluster {cluster}");
            assert_eq!(got.rows, rows);
            assert_eq!(dropped, reference_dropped, "cluster {cluster}");
            assert_eq!(seen.len(), reference.len(), "cluster {cluster}");
        }
        assert!(dropped > 0 && seen.len() > max_doc as usize / 2);
    }
}
