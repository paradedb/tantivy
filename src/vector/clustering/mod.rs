//! Custom clustering: the [`IvfClusterer`] a merge trains and assigns with, its inputs and
//! outputs, and the built-in [`SuperKMeansClusterer`].

use std::ops::Range;

use crate::schema::VectorOptions;
use crate::vector::VectorElement;
use crate::{DocId, Result, TantivyError};

pub(crate) mod soar;
mod superkmeans;

pub use superkmeans::{
    AssignmentMode, SuperKMeansClusterer, DEFAULT_APPROXIMATE_MESO_PROBE_FRACTION,
    DEFAULT_TARGET_LEAF_SIZE, DESIRED_TRAINING_VECTORS_PER_LIST, MINIMUM_TRAINING_VECTORS_PER_LIST,
};

/// A router candidate with its exact squared Euclidean distance to the vector.
#[derive(Clone, Copy, Debug)]
pub struct IvfAssignmentCandidate {
    pub centroid: u32,
    pub distance: f32,
}

/// A router's shortlist of assignment candidates for one vector, as
/// [`IvfClusterer::assign_routed`] takes it.
pub type AssignmentShortlist<'a> =
    &'a (dyn Fn(&[f32]) -> Result<Vec<IvfAssignmentCandidate>> + Sync);

/// One assigned batch, handed over while its rows are still decoded.
#[derive(Clone, Debug)]
pub struct AssignedBatch<'a> {
    /// Scan positions of the batch's rows.
    pub rows: Range<usize>,
    /// The batch's rows as the source returned them, one per position in `rows`.
    pub vectors: &'a IvfMatrix<f32>,
    /// Primary and optional second cluster per row.
    pub pairs: &'a [(u32, Option<u32>)],
}

/// Rows per batch the default [`IvfClusterer::assign_batches`] reads back.
const ASSIGNED_BATCH_ROWS: usize = 4_096;

pub trait IvfClusterer: Send + Sync + 'static {
    /// Fraction of `num_rows` vectors sampled for training, in `(0, 1]`.
    fn training_sample_ratio(&self, options: &VectorOptions, num_rows: usize) -> f32;

    /// Trains centroids using the resolved `training_sample_ratio` for this segment.
    fn train(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        training_sample_ratio: f32,
    ) -> crate::Result<IvfCentroids>;

    /// Assigns vectors to centroids.
    fn assign(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        centroids: &IvfCentroids,
    ) -> crate::Result<Vec<u32>>;

    /// Assigns each vector to its nearest centroid and to a second cell that misses different
    /// queries; `None` when there is no second centroid. `lambda` weighs how much the second cell
    /// should lie off the vector's residual to the first. The default gives every vector its
    /// nearest centroid alone.
    fn assign_pairs(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        centroids: &IvfCentroids,
        lambda: f32,
    ) -> crate::Result<Vec<(u32, Option<u32>)>> {
        let _ = lambda;
        Ok(self
            .assign(options, source, centroids)?
            .into_iter()
            .map(|cluster| (cluster, None))
            .collect())
    }

    /// Assigns through a bounded shortlist from the index's existing centroid router.
    /// Candidates must have distinct valid centroid IDs and exact L2 distances.
    /// Custom clusterers retain their assignment policy unless they override this method.
    fn assign_routed(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        centroids: &IvfCentroids,
        lambda: Option<f32>,
        _candidates: &(dyn Fn(&[f32]) -> Result<Vec<IvfAssignmentCandidate>> + Sync),
    ) -> Result<Vec<(u32, Option<u32>)>> {
        assign_exhaustive(self, options, source, centroids, lambda)
    }

    /// Whether an IVF merge should route large `QuantizedStacked` centroid sets through the
    /// router's per-vector shortlist instead of letting the clusterer assign directly.
    fn uses_router_shortlist(&self) -> bool {
        true
    }

    /// Assigns every vector and calls `sink` once per batch, in scan order: through
    /// [`Self::assign_routed`] when `candidates` is given, else [`Self::assign_pairs`] when
    /// `lambda` is, else [`Self::assign`].
    ///
    /// The default assigns the whole source through the methods above, then reads it again batch
    /// by batch.
    fn assign_batches(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        centroids: &IvfCentroids,
        lambda: Option<f32>,
        candidates: Option<AssignmentShortlist<'_>>,
        sink: &mut dyn FnMut(AssignedBatch<'_>) -> Result<()>,
    ) -> Result<()> {
        let pairs = match candidates {
            Some(candidates) => {
                self.assign_routed(options, source, centroids, lambda, candidates)?
            }
            None => assign_exhaustive(self, options, source, centroids, lambda)?,
        };
        let num_rows = source.num_rows();
        if pairs.len() != num_rows {
            return Err(TantivyError::InvalidArgument(format!(
                "IvfClusterer assigned {} clusters for {num_rows} vectors",
                pairs.len()
            )));
        }
        for start in (0..num_rows).step_by(ASSIGNED_BATCH_ROWS) {
            let end = (start + ASSIGNED_BATCH_ROWS).min(num_rows);
            let IvfTrainingVectors::F32(batch) = source.read_range(start..end)?;
            sink(AssignedBatch {
                rows: start..end,
                vectors: &batch.matrix,
                pairs: &pairs[start..end],
            })?;
        }
        Ok(())
    }
}

pub(crate) fn assign_exhaustive<C: IvfClusterer + ?Sized>(
    clusterer: &C,
    options: &VectorOptions,
    source: &mut dyn VectorSource,
    centroids: &IvfCentroids,
    lambda: Option<f32>,
) -> Result<Vec<(u32, Option<u32>)>> {
    match lambda {
        Some(lambda) => clusterer.assign_pairs(options, source, centroids, lambda),
        None => Ok(clusterer
            .assign(options, source, centroids)?
            .into_iter()
            .map(|cluster| (cluster, None))
            .collect()),
    }
}

/// Replayable, read-only view of vectors for IVF [`IvfClusterer::train`] or
/// [`IvfClusterer::assign`].
///
/// Rows are identified by their 0-based position in a fixed scan order, and
/// every read returns the same vectors for the same positions. Reads hand the
/// decoded rows to the caller and keep none, so what the caller holds is all
/// the vector memory a train or assign uses.
///
/// Merge builds a sample for training and the full set for assignment. Reads
/// fail with [`TantivyError::Cancelled`] if the merge is cancelled.
pub trait VectorSource {
    /// Number of rows in scan order.
    fn num_rows(&self) -> usize;

    /// Loads the rows in `range` of scan order.
    fn read_range(&mut self, range: Range<usize>) -> crate::Result<IvfTrainingVectors>;

    /// Loads the rows at the given scan positions, returned in the given order.
    ///
    /// Positions may be scattered and unsorted; implementations should fetch
    /// them in scan order, so one large request is cheaper than many small
    /// ones.
    fn read_rows(&mut self, rows: &[u32]) -> crate::Result<IvfTrainingVectors>;

    /// Polled between compute steps. Once the training sample fits in memory the clusterer
    /// stops reading, so the reads' own cancel checks never run again.
    fn wants_cancel(&self) -> bool {
        false
    }
}

/// Reads every row of `source` in scan order, at most `batch_rows` at a time, and calls `f`
/// with each batch. A batch is dropped once `f` returns unless `f` keeps it.
pub fn for_each_batch(
    source: &mut dyn VectorSource,
    batch_rows: usize,
    mut f: impl FnMut(IvfTrainingVectors),
) -> crate::Result<()> {
    let num_rows = source.num_rows();
    for start in (0..num_rows).step_by(batch_rows.max(1)) {
        let end = start.saturating_add(batch_rows.max(1)).min(num_rows);
        f(source.read_range(start..end)?);
    }
    Ok(())
}

#[derive(Clone, Debug)]
/// Trained centroid matrix, optionally carrying a two-level meso-to-fine routing hierarchy.
pub enum IvfCentroids {
    /// Binary32 centroids without a meso routing hierarchy.
    F32(IvfMatrix<f32>),
    /// Binary32 fine centroids paired with their meso centroids and contiguous meso offsets.
    F32Hierarchical {
        centroids: IvfMatrix<f32>,
        meso_centroids: IvfMatrix<f32>,
        meso_offsets: Vec<usize>,
    },
}

impl IvfCentroids {
    /// Creates binary32 centroids paired with a two-level meso-to-fine routing hierarchy.
    pub fn f32_hierarchical(
        centroids: IvfMatrix<f32>,
        meso_centroids: IvfMatrix<f32>,
        meso_offsets: Vec<usize>,
    ) -> Self {
        Self::F32Hierarchical {
            centroids,
            meso_centroids,
            meso_offsets,
        }
    }

    /// Borrows the fine centroid matrix.
    pub fn as_f32(&self) -> &IvfMatrix<f32> {
        match self {
            Self::F32(matrix)
            | Self::F32Hierarchical {
                centroids: matrix, ..
            } => matrix,
        }
    }

    /// Mutably borrows the fine centroid matrix.
    pub fn as_f32_mut(&mut self) -> &mut IvfMatrix<f32> {
        match self {
            Self::F32(matrix)
            | Self::F32Hierarchical {
                centroids: matrix, ..
            } => matrix,
        }
    }

    /// Consumes the centroids and returns the fine centroid matrix.
    pub fn into_f32(self) -> IvfMatrix<f32> {
        match self {
            Self::F32(matrix)
            | Self::F32Hierarchical {
                centroids: matrix, ..
            } => matrix,
        }
    }

    /// Returns the meso centroids and `n_meso + 1` offsets into the fine centroids, if present.
    pub fn hierarchy(&self) -> Option<(&IvfMatrix<f32>, &[usize])> {
        match self {
            Self::F32(_) => None,
            Self::F32Hierarchical {
                meso_centroids,
                meso_offsets,
                ..
            } => Some((meso_centroids, meso_offsets.as_slice())),
        }
    }

    /// Replaces the routing hierarchy while keeping the fine centroids in place.
    pub fn set_hierarchy(&mut self, meso_centroids: IvfMatrix<f32>, meso_offsets: Vec<usize>) {
        let centroids = std::mem::replace(
            self.as_f32_mut(),
            IvfMatrix {
                values: Vec::new(),
                rows: 0,
                dims: 0,
            },
        );
        *self = Self::F32Hierarchical {
            centroids,
            meso_centroids,
            meso_offsets,
        };
    }

    /// Drops any routing hierarchy while keeping the fine centroids in place.
    pub fn clear_hierarchy(&mut self) {
        if matches!(self, Self::F32Hierarchical { .. }) {
            let centroids = std::mem::replace(
                self.as_f32_mut(),
                IvfMatrix {
                    values: Vec::new(),
                    rows: 0,
                    dims: 0,
                },
            );
            *self = Self::F32(centroids);
        }
    }
}

#[derive(Clone, Copy, Debug)]
/// Borrowed vector batch.
pub enum IvfVectors<'a> {
    /// Binary32 vector batch.
    F32(IvfVectorBatch<'a, f32>),
}

/// Owned vector training input.
#[derive(Clone, Debug)]
pub enum IvfTrainingVectors {
    /// Binary32 training batch.
    F32(IvfTrainingBatch<f32>),
}

#[derive(Clone, Debug)]
/// Owned training rows and document identifiers.
pub struct IvfTrainingBatch<T> {
    /// Document identifiers.
    pub doc_ids: Vec<DocId>,
    /// Training matrix.
    pub matrix: IvfMatrix<T>,
}

#[derive(Clone, Debug)]
/// Owned row-major matrix.
pub struct IvfMatrix<T> {
    /// Row-major values.
    pub values: Vec<T>,
    /// Row count.
    pub rows: usize,
    /// Column count.
    pub dims: usize,
}

#[derive(Clone, Copy, Debug)]
/// Borrowed row-major matrix.
pub struct IvfMatrixView<'a, T> {
    /// Row-major values.
    pub values: &'a [T],
    /// Row count.
    pub rows: usize,
    /// Column count.
    pub dims: usize,
}

#[derive(Clone, Copy, Debug)]
/// Borrowed vectors and document identifiers.
pub struct IvfVectorBatch<'a, T> {
    /// Document identifiers.
    pub doc_ids: &'a [DocId],
    /// Vector matrix.
    pub matrix: IvfMatrixView<'a, T>,
}

pub(crate) fn decode_row<T: VectorElement>(bytes: &[u8], dim: usize) -> crate::Result<Vec<T>> {
    let mut decoded = Vec::with_capacity(dim);
    decode_row_append(bytes, dim, &mut decoded)?;
    Ok(decoded)
}

/// Decodes a row into caller-owned storage.
pub(crate) fn decode_row_append<T: VectorElement>(
    bytes: &[u8],
    dim: usize,
    decoded: &mut Vec<T>,
) -> crate::Result<()> {
    let expected = dim * T::SIZE_BYTES;
    if bytes.len() != expected {
        return Err(TantivyError::InvalidArgument(format!(
            "vector byte length mismatch: expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    decoded.extend(bytes.chunks_exact(T::SIZE_BYTES).map(T::decode_le));
    Ok(())
}

/// Decodes a row into a caller-owned slot of exactly one row.
pub(crate) fn decode_row_into<T: VectorElement>(
    bytes: &[u8],
    decoded: &mut [T],
) -> crate::Result<()> {
    let expected = decoded.len() * T::SIZE_BYTES;
    if bytes.len() != expected {
        return Err(TantivyError::InvalidArgument(format!(
            "vector byte length mismatch: expected {expected} bytes, got {}",
            bytes.len()
        )));
    }
    for (value, chunk) in decoded.iter_mut().zip(bytes.chunks_exact(T::SIZE_BYTES)) {
        *value = T::decode_le(chunk);
    }
    Ok(())
}

pub(crate) fn encode_vector<T: VectorElement>(vector: &[T], dim: usize) -> crate::Result<Vec<u8>> {
    if vector.len() != dim {
        return Err(TantivyError::InvalidArgument(format!(
            "centroid length mismatch: expected {dim} elements, got {}",
            vector.len()
        )));
    }
    let mut bytes = Vec::with_capacity(dim * T::SIZE_BYTES);
    for element in vector {
        element.encode_le(&mut bytes)?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_row_append_reuses_the_batch_allocation() {
        let values = [1.25_f32, -2.5, 3.75];
        let mut bytes = Vec::new();
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut decoded = Vec::with_capacity(8);
        decoded.push(99.0_f32);
        let allocation = decoded.as_ptr();
        decode_row_append::<f32>(&bytes, values.len(), &mut decoded).unwrap();
        assert_eq!(decoded.as_ptr(), allocation);
        assert_eq!(decoded, [99.0, 1.25, -2.5, 3.75]);
    }

    #[test]
    fn decode_row_append_rejects_shape_before_mutating_batch() {
        let mut decoded = vec![7.0_f32];
        assert!(decode_row_append::<f32>(&[0; 3], 1, &mut decoded).is_err());
        assert_eq!(decoded, [7.0]);
    }
}
