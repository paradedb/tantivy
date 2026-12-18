//! The encode step: the stored centroids, and a quantized field's rows encoded while the assign
//! pass still holds them decoded ([`RowEncoder`]), into the records its Data entry's blocks are
//! written from.

use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quant::cascade::{
    encode_residuals_with_workspace, BatchEncodeWorkspace, EncodedBatch, LayerSpec,
    PreparedCentroidWorkspace, QueryRotationPlan,
};
use quant::model::Grid;
use rayon::prelude::*;

use super::records::{MergedRecords, RecordHeader, RecordLayout, RecordRuns, RECORD_SORT_BYTES};
use super::stages::{self, Stage, Tally};
use super::FieldMerge;
use crate::indexer::segment_updater::CancelSentinel;
use crate::schema::VectorOptions;
use crate::vector::clustering::{decode_row_append, encode_vector, AssignedBatch, IvfCentroids};
use crate::vector::distance::{maybe_normalize_bytes, normalize_f32_inplace, NormalizeOutcome};
use crate::vector::limits::{DECODE_BUDGET_BYTES, ENCODE_TILE_BYTES};
use crate::vector::storage::metadata::{Slot, SlotType, VectorColMetadata};
use crate::vector::write::RowAddress;
use crate::vector::{VectorElement, VectorQuantizationConfig};
use crate::{DocId, TantivyError};

/// The stored centroid rows, normalized as the field's vectors are.
pub(super) fn encode_centroids(
    merge: &FieldMerge,
    centroids: &IvfCentroids,
    num_centroids: usize,
) -> crate::Result<Vec<u8>> {
    let opts = merge.opts;
    let IvfCentroids::F32(centroid_matrix) = centroids;
    let centroid_rows: Vec<Vec<f32>> = centroid_matrix
        .values
        .chunks_exact(opts.dim())
        .map(|centroid| centroid.to_vec())
        .collect();
    let mut centroid_bytes = Vec::with_capacity(num_centroids * opts.bytes_per_vector());
    for (centroid_ord, centroid) in centroid_rows.iter().enumerate() {
        let mut bytes = encode_vector(centroid, opts.dim())?;
        let outcome = maybe_normalize_bytes(opts, &mut bytes);
        if outcome == NormalizeOutcome::NonFinite {
            log::warn!(
                "non-finite centroid {centroid_ord} in field '{}' written un-normalized during \
                 merge",
                merge.name,
            );
        }
        centroid_bytes.extend_from_slice(&bytes);
    }
    Ok(centroid_bytes)
}

/// Test override of [`DECODE_BUDGET_BYTES`]; 0 keeps the constant. The split into chunks and runs
/// never changes a written byte, so a test may set it while other tests merge.
#[cfg(test)]
pub(super) static GROUP_DECODED_BYTES_FOR_TESTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn group_decoded_bytes() -> usize {
    #[cfg(test)]
    {
        let bytes = GROUP_DECODED_BYTES_FOR_TESTS.load(std::sync::atomic::Ordering::Relaxed);
        if bytes > 0 {
            return bytes;
        }
    }
    DECODE_BUDGET_BYTES
}

/// Rows one encode tile holds: [`ENCODE_TILE_BYTES`] of decoded rows and encode scratch.
pub(super) fn encode_tile_rows(
    opts: &VectorOptions,
    quantization: Option<&VectorQuantizationConfig>,
) -> usize {
    let row_bytes = opts.bytes_per_vector();
    let fixed_scratch = row_bytes + opts.dim() + opts.dim().div_ceil(64) * 8;
    let per_row_scratch = 2 * row_bytes + quantization.map_or(0, |c| c.bytes_per_row()) + 16;
    ENCODE_TILE_BYTES
        .saturating_sub(fixed_scratch)
        .checked_div(per_row_scratch)
        .unwrap_or(0)
        .max(1)
}

// --- Row encoder ---

/// Encodes a quantized field's rows as the assign pass hands them over: each row against each of
/// its clusters, into records the Data entry's blocks are written from, so no source row is read
/// again.
///
/// Each batch is walked in chunks on the calling thread; a chunk's row copies are sorted by cluster
/// and encoded on the pool a tile at a time, each row less its own cluster's centroid. Encoding
/// rewrites a row in place, so each thread copies the rows of the tile it encodes. The records not
/// yet spilled stay within their half of [`DECODE_BUDGET_BYTES`].
pub(super) struct RowEncoder<'a> {
    spec: EncodeSpec<'a>,
    /// Most row copies one chunk encodes: cancellation is polled between chunks.
    chunk_copies: usize,
    runs: RecordRuns<'a>,
    cancel: &'a dyn CancelSentinel,
    copies: Vec<RowCopy>,
    /// Documents with a primary row.
    pub(super) primaries: usize,
    /// Rows, replicas included.
    pub(super) total: usize,
    /// Copying, normalizing and encoding rows.
    pub(super) encode: Duration,
    /// Spilling runs of records.
    pub(super) spill: Duration,
}

/// What every row encode of a field shares.
struct EncodeSpec<'a> {
    centroid_bytes: &'a [u8],
    dim: usize,
    plan: Arc<QueryRotationPlan>,
    specs: Vec<LayerSpec>,
    grids: Vec<Grid>,
    slots: Vec<Slot>,
    layout: RecordLayout,
    tile_rows: usize,
    scores_by_distance: bool,
    normalize: bool,
}

/// One row copy of an assigned batch: the batch row, encoded against one of its clusters.
#[derive(Clone, Copy)]
struct RowCopy {
    cluster: u32,
    /// The row's position within its batch.
    row: u32,
    primary: bool,
}

impl<'a> RowEncoder<'a> {
    pub(super) fn new(merge: &FieldMerge<'a>, centroid_bytes: &'a [u8]) -> crate::Result<Self> {
        let (opts, quantization) = (merge.opts, merge.quantization);
        debug_assert!(quantization.is_some(), "plain rows are read, not encoded");
        let meta = VectorColMetadata::build_ivf(opts, quantization)?;
        let slots = meta.slots();
        let (specs, grids) = meta.runtime();
        let layout = RecordLayout::new(&slots);
        let budget = group_decoded_bytes();
        let copy_budget = budget / 2;
        let record_capacity = (budget - copy_budget) / (layout.len + RECORD_SORT_BYTES);
        let chunk_copies = (copy_budget / opts.bytes_per_vector())
            .min(record_capacity)
            .max(1);
        let runs = RecordRuns::new(
            merge.ctx.target_segment.index().directory(),
            layout.len,
            record_capacity,
        );
        Ok(RowEncoder {
            spec: EncodeSpec {
                centroid_bytes,
                dim: opts.dim(),
                plan: Arc::new(QueryRotationPlan::new(opts.dim(), &specs)),
                specs,
                grids,
                slots,
                layout,
                tile_rows: encode_tile_rows(opts, quantization),
                scores_by_distance: opts.metric().scores_by_distance(),
                normalize: opts.needs_normalization(),
            },
            chunk_copies,
            runs,
            cancel: merge.ctx.cancel,
            copies: Vec::new(),
            primaries: 0,
            total: 0,
            encode: Duration::ZERO,
            spill: Duration::ZERO,
        })
    }

    /// Encodes one assigned batch whose rows have the given source addresses and target
    /// documents, in chunks of at most `chunk_copies` row copies; a row is never split.
    pub(super) fn accept(
        &mut self,
        batch: &AssignedBatch,
        docs: &[(RowAddress, DocId)],
    ) -> crate::Result<()> {
        let rows = batch.rows.len();
        let mut start = 0;
        while start < rows {
            let mut end = start;
            let mut copies = 0;
            while end < rows {
                let row_copies = 1 + usize::from(batch.pairs[end].1.is_some());
                if copies > 0 && copies + row_copies > self.chunk_copies {
                    break;
                }
                copies += row_copies;
                end += 1;
            }
            self.encode_chunk(batch, docs, start..end)?;
            start = end;
        }
        Ok(())
    }

    /// Every encoded record in (cluster, target doc) order.
    pub(super) fn finish(self) -> std::io::Result<MergedRecords> {
        let runs = self.runs;
        #[cfg(feature = "unstable")]
        let runs = super::stage_bench::capture_records(runs)?;
        let _stage = stages::enter(Stage::RecordSort);
        runs.into_merged()
    }

    /// Encodes the batch rows `range`: one copy per (row, cluster), grouped by cluster.
    fn encode_chunk(
        &mut self,
        batch: &AssignedBatch,
        docs: &[(RowAddress, DocId)],
        range: Range<usize>,
    ) -> crate::Result<()> {
        if self.cancel.wants_cancel() {
            return Err(TantivyError::Cancelled);
        }
        self.copies.clear();
        for row in range.clone() {
            let (primary, secondary) = batch.pairs[row];
            let row = row as u32;
            self.copies.push(RowCopy {
                cluster: primary,
                row,
                primary: true,
            });
            if let Some(secondary) = secondary {
                self.copies.push(RowCopy {
                    cluster: secondary,
                    row,
                    primary: false,
                });
            }
        }
        self.copies
            .sort_unstable_by_key(|copy| (copy.cluster, copy.row));
        self.primaries += range.len();
        self.total += self.copies.len();

        stages::tally(Tally::RowsEncoded, self.copies.len() as u64);
        let spec = &self.spec;
        let vectors = &batch.vectors.values[..];
        let mut rest = &self.copies[..];
        while !rest.is_empty() {
            let spill_start = Instant::now();
            let in_spill = stages::enter(Stage::RecordSpill);
            let records = self.runs.append(rest.len())?;
            drop(in_spill);
            self.spill += spill_start.elapsed();

            let encode_start = Instant::now();
            let (copies, after) = rest.split_at(records.len() / spec.layout.len);
            let tiles = copies.par_chunks(spec.tile_rows);
            let records = records.par_chunks_mut(spec.tile_rows * spec.layout.len);
            tiles.zip(records).try_for_each_init(
                || EncodeWorkspace::new(spec),
                |workspace, (copies, records)| {
                    workspace.encode(spec, vectors, docs, copies, records)
                },
            )?;
            self.encode += encode_start.elapsed();
            rest = after;
        }
        Ok(())
    }
}

/// One pool thread's encode state.
struct EncodeWorkspace {
    /// The centroid of the cluster in hand.
    centroid: Vec<f32>,
    /// What the centroids leave of the tile's rows.
    tile: Vec<f32>,
    /// The tile's centroids as its layers see them, for a field that stores layer constants, and
    /// past them room for more.
    prepared: Vec<PreparedCentroidWorkspace>,
    /// Per row of the tile, its centroid among `prepared`.
    centroid_of: Vec<u32>,
    batch: BatchEncodeWorkspace,
}

impl EncodeWorkspace {
    fn new(spec: &EncodeSpec) -> Self {
        EncodeWorkspace {
            centroid: Vec::with_capacity(spec.dim),
            tile: Vec::with_capacity(spec.tile_rows * spec.dim),
            prepared: Vec::new(),
            centroid_of: Vec::with_capacity(spec.tile_rows),
            batch: BatchEncodeWorkspace::with_capacity(spec.dim, spec.tile_rows, &spec.specs),
        }
    }

    /// Encodes a tile of `copies`, sorted by cluster, and fills their `records`: takes each row,
    /// normalized as the field's vectors are, less its cluster's centroid. A row's codes do not
    /// depend on the rows that share its tile, whatever cluster they are of.
    fn encode(
        &mut self,
        spec: &EncodeSpec,
        vectors: &[f32],
        docs: &[(RowAddress, DocId)],
        copies: &[RowCopy],
        records: &mut [u8],
    ) -> crate::Result<()> {
        let dim = spec.dim;
        self.tile.clear();
        self.centroid_of.clear();
        let mut headers = records.chunks_exact_mut(spec.layout.len);
        let clusters = copies.chunk_by(|a, b| a.cluster == b.cluster);
        for (at, copies) in clusters.enumerate() {
            let cluster = copies[0].cluster;
            self.take_centroid(spec, cluster, at)?;
            for (copy, record) in copies.iter().zip(&mut headers) {
                let row = copy.row as usize;
                let first = self.tile.len();
                self.tile
                    .extend_from_slice(&vectors[row * dim..(row + 1) * dim]);
                let values = &mut self.tile[first..];
                if spec.normalize {
                    normalize_f32_inplace(values);
                }
                for (value, center) in values.iter_mut().zip(&self.centroid) {
                    *value -= center;
                }
                self.centroid_of.push(at as u32);
                RecordHeader {
                    cluster,
                    doc: docs[row].1,
                    primary: copy.primary,
                }
                .write(record);
            }
        }
        let (prepared, centroid_of) = (&self.prepared, &self.centroid_of);
        let centroids = |row: usize, layer: usize| {
            let at = centroid_of[row] as usize;
            prepared[at].prepared().layer(layer)
        };
        let batch = encode_residuals_with_workspace(
            &mut self.tile,
            copies.len(),
            &spec.plan,
            &spec.specs,
            &spec.grids,
            spec.scores_by_distance.then_some(&centroids),
            &mut self.batch,
        );
        debug_assert!(
            batch.residual_norms_squared.iter().all(|n| n.is_finite())
                && batch
                    .layers
                    .iter()
                    .all(|layer| layer.scales.iter().all(|s| s.is_finite())),
            "a row outside the admitted range reached encode: non-finite residual norm or scale"
        );
        write_encoded_fields(records, spec, batch);
        Ok(())
    }

    /// Decodes `cluster`'s centroid, the `at`-th of the tile, and prepares it as the layers see it
    /// for a field that stores layer constants.
    fn take_centroid(&mut self, spec: &EncodeSpec, cluster: u32, at: usize) -> crate::Result<()> {
        let stride = spec.dim * f32::SIZE_BYTES;
        self.centroid.clear();
        let centroid = &spec.centroid_bytes[cluster as usize * stride..][..stride];
        decode_row_append::<f32>(centroid, spec.dim, &mut self.centroid)?;
        if spec.scores_by_distance {
            if self.prepared.len() == at {
                let room = PreparedCentroidWorkspace::new(Arc::clone(&spec.plan));
                self.prepared.push(room);
            }
            self.prepared[at].prepare(&self.centroid);
        }
        Ok(())
    }
}

/// Fills each record's slot bytes from its row of an encoded tile: the bytes the row contributes
/// to each column of its block.
fn write_encoded_fields(records: &mut [u8], spec: &EncodeSpec, batch: &EncodedBatch) {
    for (row, record) in records.chunks_exact_mut(spec.layout.len).enumerate() {
        for &(slot, offset, stride) in &spec.layout.fields {
            let field = &mut record[offset..offset + stride];
            match &spec.slots[slot].slot_type {
                SlotType::ResidualNorms => {
                    field.copy_from_slice(&batch.residual_norms_squared[row].to_le_bytes())
                }
                SlotType::QuantLayerCodes { layer, .. } => field.copy_from_slice(
                    &batch.layers[*layer as usize].codes[row * stride..(row + 1) * stride],
                ),
                SlotType::QuantLayerScales { layer } => {
                    field.copy_from_slice(&batch.layers[*layer as usize].scales[row].to_le_bytes())
                }
                SlotType::QuantLayerGammas { layer } => {
                    field.copy_from_slice(&batch.layers[*layer as usize].gammas[row].to_le_bytes())
                }
                SlotType::QuantLayerErrors { layer } => field.copy_from_slice(
                    &batch.layers[*layer as usize].corrected_error_ratios[row].to_le_bytes(),
                ),
                SlotType::QuantLayerConstants { layer } => field
                    .copy_from_slice(&batch.layers[*layer as usize].constants[row].to_le_bytes()),
                SlotType::DocIds | SlotType::Rows { .. } => {
                    unreachable!("records carry neither document ids nor rows as slots")
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Metric;

    /// A tile's decoded rows stay within its bytes at 4,096 dimensions, and a tile holds a row.
    #[test]
    fn an_encode_tile_stays_within_its_bytes() {
        let opts = VectorOptions::new(4_096, Metric::L2);
        let rows = encode_tile_rows(&opts, None);
        assert!(rows >= 1);
        assert!(rows * 2 * opts.bytes_per_vector() <= ENCODE_TILE_BYTES);
    }
}
