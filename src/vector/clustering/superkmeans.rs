//! The built-in [`IvfClusterer`]: hierarchical SuperKMeans.

use std::fmt;
use std::iter::StepBy;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use superkmeans::{
    Dataset, FineClusters, HierarchicalSuperKMeans, HierarchicalSuperKMeansConfig, Matrix,
    MatrixMut, MesoPartition, Parallelism, SoarAssigner, SuperKMeansIterationStats,
};

use crate::schema::VectorOptions;
use crate::vector::clustering::soar::SOAR_CANDIDATES;
use crate::vector::clustering::{
    check_read, for_each_batch, AssignedBatch, AssignmentShortlist, IvfAssignmentCandidate,
    IvfCentroids, IvfClusterer, IvfMatrix, IvfTrainingVectors, VectorSource,
};
use crate::vector::distance::{dot, dot_each};
use crate::vector::limits::{rows_within, TRAINING_BUDGET_BYTES};
use crate::vector::pool::{training_pool, BatchIo, Pool};
use crate::vector::stages::{self, Stage, Tally};
use crate::{Result, TantivyError};

/// Default [`SuperKMeansClusterer::with_target_leaf_size`].
pub const DEFAULT_TARGET_LEAF_SIZE: usize = 200;
/// Desired training vectors per list when [`SuperKMeansClusterer::with_training_sample_ratio`] is
/// `None`.
pub const DESIRED_TRAINING_VECTORS_PER_LIST: usize = 128;
/// Minimum training vectors per list when the memory budget limits an automatic sample.
pub const MINIMUM_TRAINING_VECTORS_PER_LIST: usize = 16;

/// Replays a [`VectorSource`] as a SuperKMeans [`Dataset`]. The first pass keeps rows
/// `0..kept_rows` decoded so later passes skip reading them; the rest are read a batch of
/// `batch_rows` at a time, each while the training pool works on the batch before it.
struct SourceDataset<'a> {
    source: &'a mut dyn VectorSource,
    kept_rows: usize,
    batch_rows: usize,
    kept: IvfMatrix<f32>,
}

impl Dataset for SourceDataset<'_> {
    type Error = TantivyError;

    fn for_each_batch(&mut self, f: &mut (dyn FnMut(Matrix<'_>) + Send)) -> crate::Result<()> {
        self.keep()?;
        let num_rows = self.source.num_rows();
        let mut reads = PassReads {
            source: &mut *self.source,
            kept_out: false,
            starts: (self.kept_rows..num_rows).step_by(self.batch_rows),
            batch_rows: self.batch_rows,
            num_rows,
            dim: self.kept.dims,
        };
        let kept = &self.kept;
        let work = |batch: &mut TrainingBatch| {
            let rows = match batch {
                TrainingBatch::Kept => kept,
                TrainingBatch::Read(rows) => &*rows,
            };
            if rows.rows > 0 {
                f(Matrix::new(&rows.values, rows.rows, rows.dims));
            }
            Ok(())
        };
        Pool::Of(training_pool()).pipeline(&mut reads, work)
    }

    fn n_rows(&mut self) -> Option<usize> {
        Some(self.source.num_rows())
    }

    /// Copies the rows from the kept ones when they are every row, else reads them by themselves.
    fn read_rows(&mut self, rows: &[u32], out: &mut [f32]) -> crate::Result<bool> {
        let dim = self.kept.dims;
        if self.kept_rows == self.source.num_rows() {
            self.keep()?;
            for (&row, out) in rows.iter().zip(out.chunks_exact_mut(dim)) {
                out.copy_from_slice(&self.kept.values[row as usize * dim..][..dim]);
            }
        } else {
            let mut values = Vec::new();
            self.source.read_rows_into(rows, &mut values)?;
            check_read(&values, rows.len(), dim)?;
            out.copy_from_slice(&values);
        }
        Ok(true)
    }
}

impl SourceDataset<'_> {
    /// Reads the rows to keep, unless they are.
    fn keep(&mut self) -> crate::Result<()> {
        if self.kept.rows < self.kept_rows {
            self.kept.read(&mut *self.source, 0..self.kept_rows)?;
        }
        Ok(())
    }
}

/// A batch of a meso pass.
#[derive(Default)]
enum TrainingBatch {
    /// The rows the training keeps decoded across passes.
    #[default]
    Kept,
    /// Rows past the kept ones, read for this pass.
    Read(IvfMatrix<f32>),
}

/// The calling thread's side of a meso pass: the kept rows, then the rest a batch at a time.
struct PassReads<'a> {
    source: &'a mut dyn VectorSource,
    /// Whether the kept rows were handed over.
    kept_out: bool,
    /// The first row of each batch past the kept ones.
    starts: StepBy<Range<usize>>,
    batch_rows: usize,
    num_rows: usize,
    dim: usize,
}

impl BatchIo<TrainingBatch> for PassReads<'_> {
    fn read(&mut self, batch: &mut TrainingBatch) -> crate::Result<bool> {
        if !self.kept_out {
            self.kept_out = true;
            if self.source.wants_cancel() {
                return Err(TantivyError::Cancelled);
            }
            *batch = TrainingBatch::Kept;
            return Ok(true);
        }
        let Some(start) = self.starts.next() else {
            return Ok(false);
        };
        let end = (start + self.batch_rows).min(self.num_rows);
        let mut rows = match std::mem::take(batch) {
            TrainingBatch::Read(rows) => rows,
            TrainingBatch::Kept => IvfMatrix::empty(self.dim),
        };
        rows.read(&mut *self.source, start..end)?;
        *batch = TrainingBatch::Read(rows);
        Ok(true)
    }

    fn write(&mut self, _: &mut TrainingBatch) -> crate::Result<()> {
        Ok(())
    }
}

/// `matrix`, if it holds `rows` vectors of dimension `dim`.
fn checked_matrix(
    matrix: IvfMatrix<f32>,
    rows: usize,
    dim: usize,
) -> crate::Result<IvfMatrix<f32>> {
    if matrix.dims != dim || matrix.rows != rows || matrix.values.len() != rows * dim {
        return Err(TantivyError::InvalidArgument(format!(
            "vector source returned {} rows of dimension {}, expected {rows} of dimension {dim}",
            matrix.rows, matrix.dims
        )));
    }
    Ok(matrix)
}

/// Reorders the `dim`-wide rows of `values` in place so that row `i` becomes the old row
/// `order[i]`, following each cycle of the permutation with one held row.
fn permute_rows(values: &mut [f32], dim: usize, order: &[u32]) {
    let mut placed = vec![false; order.len()];
    let mut held = vec![0.0; dim];
    for start in 0..order.len() {
        if placed[start] {
            continue;
        }
        held.copy_from_slice(&values[start * dim..(start + 1) * dim]);
        let mut slot = start;
        loop {
            placed[slot] = true;
            let from = order[slot] as usize;
            if from == start {
                values[slot * dim..(slot + 1) * dim].copy_from_slice(&held);
                break;
            }
            values.copy_within(from * dim..(from + 1) * dim, slot * dim);
            slot = from;
        }
    }
}

/// Trains hierarchical SuperKMeans centroids, with exhaustive or tree-shortlisted assignment.
/// Cosine and Dot cluster angularly.
#[derive(Clone)]
pub struct SuperKMeansClusterer {
    config: HierarchicalSuperKMeansConfig,
    training_sample_ratio: Option<f32>,
    memory_limit: Option<usize>,
    /// The assigner for the last `(dim, angular)`, reused across a merge's batches.
    assigner: Arc<Mutex<Option<Assigner>>>,
}

struct Assigner {
    dim: usize,
    angular: bool,
    kmeans: Arc<HierarchicalSuperKMeans>,
}

impl Default for SuperKMeansClusterer {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for SuperKMeansClusterer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SuperKMeansClusterer")
            .field("config", &self.config)
            .field("training_sample_ratio", &self.training_sample_ratio)
            .finish_non_exhaustive()
    }
}

impl SuperKMeansClusterer {
    /// Defaults: [`DEFAULT_TARGET_LEAF_SIZE`], automatic training sample (`None`), no memory limit.
    ///
    /// Every index holds one, so it starts no thread: its models compute on [`training_pool`],
    /// which starts when one first trains or assigns.
    pub fn new() -> Self {
        let mut config = HierarchicalSuperKMeansConfig::default();
        config.base.suppress_warnings = true;
        config.target_leaf_size = DEFAULT_TARGET_LEAF_SIZE;
        Self {
            config,
            training_sample_ratio: None,
            memory_limit: None,
            assigner: Arc::new(Mutex::new(None)),
        }
    }

    /// Target vectors per clustering leaf on the full dataset. Training scales this by the
    /// resolved sample ratio so sampled leaves stay proportional and final clusters approximate
    /// this size. Splits aim for the scaled size; actual leaves may be somewhat larger (about
    /// √2× the target).
    pub fn with_target_leaf_size(mut self, target_leaf_size: usize) -> Self {
        self.config.target_leaf_size = target_leaf_size;
        self
    }

    /// Caps the vectors held at once (the meso step's kept and streamed rows, fine-step groups,
    /// assign batches) at about `memory_limit` bytes. Also bounds the automatic training sample.
    pub fn with_memory_limit(mut self, memory_limit: usize) -> Self {
        self.memory_limit = Some(memory_limit);
        self
    }

    /// Trains on `ratio` of the vectors (`Some(r)` in `(0, 1]`), or derives the sample ratio from
    /// `target_leaf_size` and the memory budget when `None`.
    pub fn with_training_sample_ratio(mut self, ratio: Option<f32>) -> Self {
        self.training_sample_ratio = ratio;
        self
    }

    /// Resolves the concrete `f32` training sample ratio for `num_rows` vectors.
    ///
    /// When `None`, `nlist = max(1, num_rows / target_leaf_size)` and the sample size is
    /// `budget_rows` clamped to `[16 * nlist, 128 * nlist]` (or `128 * nlist` when no memory limit
    /// is configured), capped at `num_rows`.
    fn resolve_training_sample_ratio(&self, options: &VectorOptions, num_rows: usize) -> f32 {
        if let Some(ratio) = self.training_sample_ratio {
            return ratio.clamp(f32::MIN_POSITIVE, 1.0);
        }
        let target_leaf_size = self.config.target_leaf_size.max(1);
        if num_rows == 0 {
            return ((DESIRED_TRAINING_VECTORS_PER_LIST as f64 / target_leaf_size as f64).min(1.0))
                as f32;
        }
        let nlist = (num_rows / target_leaf_size).max(1);
        let desired_rows = nlist
            .saturating_mul(DESIRED_TRAINING_VECTORS_PER_LIST)
            .clamp(1, num_rows);
        let min_rows = nlist
            .saturating_mul(MINIMUM_TRAINING_VECTORS_PER_LIST)
            .clamp(1, desired_rows);
        let sample_rows = match self.memory_limit {
            Some(byte_limit) => {
                let budget_rows = byte_limit / options.bytes_per_vector().max(1);
                let chosen = budget_rows.clamp(min_rows, desired_rows);
                if chosen > budget_rows {
                    log::warn!(
                        target: "paradedb::ivf_build",
                        "ivf minimum training sample of {chosen} vectors exceeds memory budget of \
                         {budget_rows} vectors (desired {desired_rows} for {nlist} lists over \
                         {num_rows} vectors)"
                    );
                } else if chosen < desired_rows {
                    log::info!(
                        target: "paradedb::ivf_build",
                        "ivf training sample limited to {chosen} vectors by memory budget of \
                         {budget_rows} vectors (desired {desired_rows} for {nlist} lists over \
                         {num_rows} vectors)"
                    );
                }
                chosen
            }
            None => desired_rows,
        };
        ((sample_rows as f64 / num_rows as f64).clamp(f64::MIN_POSITIVE, 1.0)) as f32
    }

    /// Leaf size passed to SuperKMeans for the resolved `training_sample_ratio`.
    fn training_target_leaf_size(&self, training_sample_ratio: f32) -> usize {
        ((self.config.target_leaf_size as f64) * f64::from(training_sample_ratio))
            .round()
            .max(1.0) as usize
    }

    /// The config of a model that clusters angularly or not, computing on [`training_pool`].
    fn model_config(&self, angular: bool) -> HierarchicalSuperKMeansConfig {
        let mut config = self.config.clone();
        config.base.angular = angular;
        config.base.parallelism = Parallelism::Pool(Arc::clone(training_pool()));
        config
    }

    /// Config for HierarchicalSuperKMeans, with leaf size scaled by `training_sample_ratio`.
    fn training_config(
        &self,
        angular: bool,
        training_sample_ratio: f32,
    ) -> HierarchicalSuperKMeansConfig {
        let mut config = self.model_config(angular);
        config.target_leaf_size = self.training_target_leaf_size(training_sample_ratio);
        config
    }

    /// Vectors the memory limit holds at once; [`TRAINING_BUDGET_BYTES`] without one.
    fn budget_rows(&self, vector_options: &VectorOptions) -> usize {
        let limit = self.memory_limit.unwrap_or(TRAINING_BUDGET_BYTES);
        rows_within(limit, vector_options.bytes_per_vector())
    }

    /// Rows a training on `num_rows` keeps decoded, and rows per batch it streams past them: every
    /// row when the budget holds them, else as many as leave room for two batches, one read while
    /// the pool works on the other.
    fn training_rows(&self, vector_options: &VectorOptions, num_rows: usize) -> (usize, usize) {
        let budget_rows = self.budget_rows(vector_options);
        if num_rows <= budget_rows {
            return (num_rows, budget_rows);
        }
        let most_rows = rows_within(TRAINING_BUDGET_BYTES, vector_options.bytes_per_vector());
        let batch_rows = (budget_rows / 4).clamp(1, most_rows);
        (budget_rows.saturating_sub(2 * batch_rows), batch_rows)
    }

    /// The assigner for `(dim, angular)`, built on first use and kept for the next batch.
    fn assigner(&self, dim: usize, angular: bool) -> Arc<HierarchicalSuperKMeans> {
        let mut cached = self
            .assigner
            .lock()
            .expect("SuperKMeans assigner mutex poisoned");
        match cached.as_ref() {
            Some(assigner) if assigner.dim == dim && assigner.angular == angular => {
                Arc::clone(&assigner.kmeans)
            }
            _ => {
                let config = self.model_config(angular);
                let kmeans = Arc::new(HierarchicalSuperKMeans::with_config(dim, config));
                *cached = Some(Assigner {
                    dim,
                    angular,
                    kmeans: Arc::clone(&kmeans),
                });
                kmeans
            }
        }
    }
}

/// The end of the fine-step group of meso clusters starting at `start`, given the partition's
/// `offsets`. Clusters join while the group stays within `capacity` rows; a group holds at least
/// one cluster unless none is left.
fn fine_group_end(offsets: &[usize], start: usize, capacity: usize) -> usize {
    let n_meso = offsets.len() - 1;
    let mut end = (start + 1).min(n_meso);
    while end < n_meso && offsets[end + 1] - offsets[start] <= capacity {
        end += 1;
    }
    end
}

/// The fine clusters of consecutive meso clusters, a task each on the training pool. `values`
/// holds their rows, one cluster after the other, and is trained in; `offsets` is where each
/// starts in the partition, and where the last ends.
fn train_side_by_side(
    kmeans: &HierarchicalSuperKMeans,
    mut values: &mut [f32],
    dim: usize,
    offsets: &[usize],
) -> Vec<FineClusters> {
    let mut clusters = Vec::with_capacity(offsets.len() - 1);
    for bounds in offsets.windows(2) {
        let rows = bounds[1] - bounds[0];
        let (cluster, rest) = values.split_at_mut(rows * dim);
        clusters.push((cluster, rows));
        values = rest;
    }
    let clusters = clusters.into_par_iter().with_max_len(1);
    let train =
        |(cluster, rows)| kmeans.train_meso_cluster(&mut MatrixMut::new(cluster, rows, dim));
    training_pool().install(|| clusters.map(train).collect())
}

/// The fine step on a sample still decoded in `values`, in scan order: the rows are regrouped by
/// meso cluster in place and trained there, a group of up to `capacity` rows at a time.
fn train_kept(
    kmeans: &HierarchicalSuperKMeans,
    source: &dyn VectorSource,
    meso: &MesoPartition,
    values: &mut [f32],
    dim: usize,
    capacity: usize,
) -> crate::Result<Vec<f32>> {
    permute_rows(values, dim, &meso.rows);
    let mut centroids = Vec::new();
    let (mut values, mut start) = (values, 0);
    while start < meso.n_meso() {
        if source.wants_cancel() {
            return Err(TantivyError::Cancelled);
        }
        let end = fine_group_end(&meso.offsets, start, capacity);
        let offsets = &meso.offsets[start..=end];
        let rows = meso.offsets[end] - meso.offsets[start];
        let (group, rest) = values.split_at_mut(rows * dim);
        take_fine(
            &mut centroids,
            &train_side_by_side(kmeans, group, dim, offsets),
        );
        (values, start) = (rest, end);
    }
    Ok(centroids)
}

/// The fine step on a sample read back from `source` a group of up to `capacity` rows at a time,
/// each group while the training pool trains the one before it.
fn train_read_back(
    kmeans: &HierarchicalSuperKMeans,
    source: &mut dyn VectorSource,
    meso: &MesoPartition,
    dim: usize,
    capacity: usize,
) -> crate::Result<Vec<f32>> {
    let mut reads = GroupReads {
        source,
        meso,
        next: 0,
        capacity,
        dim,
        centroids: Vec::new(),
    };
    let work = |group: &mut FineGroup| {
        let offsets = &meso.offsets[group.clusters.start..=group.clusters.end];
        group.fine = train_side_by_side(kmeans, &mut group.values, dim, offsets);
        Ok(())
    };
    Pool::Of(training_pool()).pipeline(&mut reads, work)?;
    Ok(reads.centroids)
}

/// Consecutive meso clusters on their way through the fine step.
#[derive(Default)]
struct FineGroup {
    clusters: Range<usize>,
    /// Their rows, one cluster after the other, read in one ordered pass and trained in.
    values: Vec<f32>,
    /// Their fine clusters, once trained.
    fine: Vec<FineClusters>,
}

/// The calling thread's side of [`train_read_back`]: reads each group, and takes the centroids of
/// each trained one in order.
struct GroupReads<'a> {
    source: &'a mut dyn VectorSource,
    meso: &'a MesoPartition,
    /// The first meso cluster of the next group.
    next: usize,
    capacity: usize,
    dim: usize,
    centroids: Vec<f32>,
}

impl BatchIo<FineGroup> for GroupReads<'_> {
    fn read(&mut self, group: &mut FineGroup) -> crate::Result<bool> {
        let offsets = &self.meso.offsets;
        group.clusters = self.next..fine_group_end(offsets, self.next, self.capacity);
        if group.clusters.is_empty() {
            return Ok(false);
        }
        if self.source.wants_cancel() {
            return Err(TantivyError::Cancelled);
        }
        self.next = group.clusters.end;
        let rows = &self.meso.rows[offsets[group.clusters.start]..offsets[group.clusters.end]];
        self.source.read_rows_into(rows, &mut group.values)?;
        check_read(&group.values, rows.len(), self.dim)?;
        Ok(true)
    }

    fn write(&mut self, group: &mut FineGroup) -> crate::Result<()> {
        take_fine(&mut self.centroids, &group.fine);
        Ok(())
    }
}

/// Appends the centroids of `fine`, the fine clusters of consecutive meso clusters, in order.
fn take_fine(centroids: &mut Vec<f32>, fine: &[FineClusters]) {
    for fine in fine {
        tally_fine(fine);
        centroids.extend_from_slice(&fine.centroids);
    }
}

/// Counts the work of k-means runs from their `passes`: each compares every row with every
/// centroid.
fn tally_passes(passes: &[SuperKMeansIterationStats]) {
    let runs = passes.iter().filter(|pass| pass.iteration == 1).count();
    let products: usize = passes.iter().map(|p| p.n_samples * p.n_clusters).sum();
    stages::tally(Tally::KMeansRuns, runs as u64);
    stages::tally(Tally::LloydSteps, passes.len() as u64);
    stages::tally(Tally::Products, products as u64);
}

/// Counts the work of one fine step: its k-means passes and the clusters it made.
fn tally_fine(fine: &FineClusters) {
    tally_passes(&fine.stats);
    stages::tally(Tally::Units, fine.n_fine() as u64);
}

impl IvfClusterer for SuperKMeansClusterer {
    fn training_sample_ratio(&self, options: &VectorOptions, num_rows: usize) -> f32 {
        self.resolve_training_sample_ratio(options, num_rows)
    }

    fn train(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        training_sample_ratio: f32,
    ) -> crate::Result<IvfCentroids> {
        let dim = options.dim();
        let num_rows = source.num_rows();
        if num_rows == 0 {
            return Err(TantivyError::InvalidArgument(
                "cannot train IVF centroids on zero vectors".to_string(),
            ));
        }
        let kmeans = HierarchicalSuperKMeans::with_config(
            dim,
            self.training_config(options.metric().clusters_by_angle(), training_sample_ratio),
        );

        let budget_rows = self.budget_rows(options);
        let (kept_rows, batch_rows) = self.training_rows(options, num_rows);
        let (meso, mut kept) = {
            let _in_meso = stages::enter(Stage::TrainMeso);
            let mut dataset = SourceDataset {
                source: &mut *source,
                kept_rows,
                batch_rows,
                kept: IvfMatrix::empty(dim),
            };
            let meso = kmeans.train_meso(&mut dataset, num_rows)?;
            tally_passes(&meso.stats);
            (meso, dataset.kept)
        };
        let _in_fine = stages::enter(Stage::TrainFine);
        // The fine step copies out the rows of a group's clusters that it splits further: the
        // kept rows leave the rest of the budget for that copy, and read back, the budget holds two
        // groups and the copy of one.
        let largest_meso = meso
            .offsets
            .windows(2)
            .map(|b| b[1] - b[0])
            .max()
            .unwrap_or(0);
        let centroids = if kept.rows == num_rows && num_rows + largest_meso <= budget_rows {
            let capacity = budget_rows - num_rows;
            train_kept(&kmeans, source, &meso, &mut kept.values, dim, capacity)?
        } else {
            drop(kept);
            train_read_back(&kmeans, source, &meso, dim, (budget_rows / 3).max(1))?
        };
        // A cancel that arrives while the last group trains is seen before the centroids return.
        if source.wants_cancel() {
            return Err(TantivyError::Cancelled);
        }
        if centroids.is_empty() || centroids.len() % dim != 0 {
            return Err(TantivyError::InternalError(format!(
                "SuperKMeans returned an invalid centroid matrix with {} floats for dimension \
                 {dim}",
                centroids.len()
            )));
        }
        Ok(IvfCentroids::F32(IvfMatrix {
            rows: centroids.len() / dim,
            values: centroids,
            dims: dim,
        }))
    }

    fn assign(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        centroids: &IvfCentroids,
    ) -> crate::Result<Vec<u32>> {
        let mut assignments = Vec::with_capacity(source.num_rows());
        let kmeans = self.assigner(options.dim(), options.metric().clusters_by_angle());
        let IvfCentroids::F32(centroids) = centroids;
        for_each_batch(
            source,
            self.budget_rows(options),
            |IvfTrainingVectors::F32(batch)| {
                assignments.extend(kmeans.assign(
                    Matrix::new(&batch.matrix.values, batch.matrix.rows, batch.matrix.dims),
                    Matrix::new(&centroids.values, centroids.rows, centroids.dims),
                ));
            },
        )?;
        Ok(assignments)
    }

    /// The nearest centroid and the SOAR secondary among the [`SOAR_CANDIDATES`] centroids
    /// nearest to each vector after it, from one assigner prepared for the whole source; `None`
    /// with a single centroid. Batches are as large as the memory budget allows.
    fn assign_pairs(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        centroids: &IvfCentroids,
        lambda: f32,
    ) -> crate::Result<Vec<(u32, Option<u32>)>> {
        let mut pairs = Vec::with_capacity(source.num_rows());
        let IvfCentroids::F32(centroids) = centroids;
        let soar = SoarAssigner::with_candidates(
            Matrix::new(&centroids.values, centroids.rows, centroids.dims),
            lambda,
            2,
            SOAR_CANDIDATES,
        );
        let batch_rows = self.budget_rows(options);
        for_each_batch(source, batch_rows, |IvfTrainingVectors::F32(batch)| {
            let rows = Matrix::new(&batch.matrix.values, batch.matrix.rows, batch.matrix.dims);
            let (primary, secondary) = training_pool().install(|| soar.assign(rows));
            pairs.extend(
                primary
                    .into_iter()
                    .zip(secondary)
                    .map(|(first, second)| (first, (second != u32::MAX).then_some(second))),
            );
        })?;
        Ok(pairs)
    }

    fn assign_routed(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        centroids: &IvfCentroids,
        lambda: Option<f32>,
        candidates: &(dyn Fn(&[f32]) -> Result<Vec<IvfAssignmentCandidate>> + Sync),
    ) -> Result<Vec<(u32, Option<u32>)>> {
        let IvfCentroids::F32(matrix) = centroids;
        let mut pairs = Vec::with_capacity(source.num_rows());
        let batch_rows = self.budget_rows(options);
        for start in (0..source.num_rows()).step_by(batch_rows) {
            if source.wants_cancel() {
                return Err(TantivyError::Cancelled);
            }
            let end = start.saturating_add(batch_rows).min(source.num_rows());
            let IvfTrainingVectors::F32(batch) = source.read_range(start..end)?;
            let batch = checked_matrix(batch.matrix, end - start, options.dim())?;
            let assigned: Result<Vec<_>> = batch
                .values
                .par_chunks_exact(options.dim())
                .map_init(
                    || vec![0.0; options.dim()],
                    |residual, vector| {
                        let mut candidates = candidates(vector)?;
                        assign_candidates(vector, matrix, &mut candidates, lambda, residual)
                    },
                )
                .collect();
            pairs.extend(assigned?);
        }
        Ok(pairs)
    }

    /// Reads each row once: every batch of the memory budget is assigned as [`Self::assign`],
    /// [`Self::assign_pairs`] or [`Self::assign_routed`] assigns it, then handed to `sink` before
    /// the next read.
    fn assign_batches(
        &self,
        options: &VectorOptions,
        source: &mut dyn VectorSource,
        centroids: &IvfCentroids,
        lambda: Option<f32>,
        candidates: Option<AssignmentShortlist<'_>>,
        sink: &mut dyn FnMut(AssignedBatch<'_>) -> Result<()>,
    ) -> Result<()> {
        let dim = options.dim();
        let IvfCentroids::F32(matrix) = centroids;
        let assigner = match (candidates, lambda) {
            (Some(candidates), lambda) => BatchAssigner::Routed { candidates, lambda },
            (None, Some(lambda)) => BatchAssigner::Soar(SoarAssigner::with_candidates(
                Matrix::new(&matrix.values, matrix.rows, matrix.dims),
                lambda,
                2,
                SOAR_CANDIDATES,
            )),
            (None, None) => {
                BatchAssigner::Nearest(self.assigner(dim, options.metric().clusters_by_angle()))
            }
        };
        let num_rows = source.num_rows();
        let batch_rows = self.budget_rows(options);
        let mut batch = IvfMatrix::empty(dim);
        for start in (0..num_rows).step_by(batch_rows) {
            if source.wants_cancel() {
                return Err(TantivyError::Cancelled);
            }
            let end = start.saturating_add(batch_rows).min(num_rows);
            batch.read(source, start..end)?;
            let pairs = assigner.assign(&batch, matrix)?;
            sink(AssignedBatch {
                rows: start..end,
                vectors: &batch,
                pairs: &pairs,
            })?;
        }
        Ok(())
    }
}

/// How [`SuperKMeansClusterer::assign_batches`] assigns one batch.
enum BatchAssigner<'a> {
    /// The nearest centroid, as [`SuperKMeansClusterer::assign`].
    Nearest(Arc<HierarchicalSuperKMeans>),
    /// The nearest centroid and its SOAR secondary, as [`SuperKMeansClusterer::assign_pairs`].
    Soar(SoarAssigner<'a>),
    /// Through the router's shortlist, as [`SuperKMeansClusterer::assign_routed`].
    Routed {
        candidates: AssignmentShortlist<'a>,
        lambda: Option<f32>,
    },
}

impl BatchAssigner<'_> {
    fn assign(
        &self,
        batch: &IvfMatrix<f32>,
        centroids: &IvfMatrix<f32>,
    ) -> Result<Vec<(u32, Option<u32>)>> {
        match self {
            BatchAssigner::Nearest(kmeans) => Ok(kmeans
                .assign(
                    Matrix::new(&batch.values, batch.rows, batch.dims),
                    Matrix::new(&centroids.values, centroids.rows, centroids.dims),
                )
                .into_iter()
                .map(|cluster| (cluster, None))
                .collect()),
            BatchAssigner::Soar(soar) => {
                let rows = Matrix::new(&batch.values, batch.rows, batch.dims);
                let (primary, secondary) = training_pool().install(|| soar.assign(rows));
                Ok(primary
                    .into_iter()
                    .zip(secondary)
                    .map(|(first, second)| (first, (second != u32::MAX).then_some(second)))
                    .collect())
            }
            BatchAssigner::Routed { candidates, lambda } => batch
                .values
                .par_chunks_exact(batch.dims)
                .map_init(
                    || vec![0.0; batch.dims],
                    |residual, vector| {
                        let mut candidates = candidates(vector)?;
                        assign_candidates(vector, centroids, &mut candidates, *lambda, residual)
                    },
                )
                .collect(),
        }
    }
}

fn assign_candidates(
    vector: &[f32],
    centroids: &IvfMatrix<f32>,
    candidates: &mut [IvfAssignmentCandidate],
    lambda: Option<f32>,
    residual: &mut [f32],
) -> Result<(u32, Option<u32>)> {
    if candidates.is_empty() {
        return Err(TantivyError::InternalError(
            "empty centroid assignment shortlist".into(),
        ));
    }
    if let Some(candidate) = candidates.iter().find(|candidate| {
        candidate.centroid as usize >= centroids.rows
            || !candidate.distance.is_finite()
            || candidate.distance < 0.0
    }) {
        return Err(TantivyError::InternalError(format!(
            "invalid centroid assignment candidate: centroid {}, distance {}, with {} centroids",
            candidate.centroid, candidate.distance, centroids.rows
        )));
    }
    candidates.sort_unstable_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then(a.centroid.cmp(&b.centroid))
    });
    let primary = candidates[0];
    let Some(lambda) = lambda else {
        return Ok((primary.centroid, None));
    };
    let centroid = |id: u32| &centroids.values[id as usize * centroids.dims..][..centroids.dims];
    let norm = primary.distance.sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv_norm = norm.recip();
        for ((value, x), c) in residual
            .iter_mut()
            .zip(vector)
            .zip(centroid(primary.centroid))
        {
            *value = (x - c) * inv_norm;
        }
    } else {
        residual.fill(0.0);
    }
    let along = dot(vector, residual);
    let others = candidates
        .iter()
        .filter(|candidate| candidate.centroid != primary.centroid)
        .take(SOAR_CANDIDATES)
        .map(|candidate| (candidate, centroid(candidate.centroid)));
    // The least score, ties to the least centroid id.
    let mut secondary: Option<(f32, u32)> = None;
    dot_each(residual, others, |candidate, product| {
        let gap = along - product;
        let scored = (candidate.distance + lambda * gap * gap, candidate.centroid);
        let less = |best: (f32, u32)| scored.0.total_cmp(&best.0).then(scored.1.cmp(&best.1));
        if secondary.is_none_or(|best| less(best).is_lt()) {
            secondary = Some(scored);
        }
    });
    Ok((primary.centroid, secondary.map(|(_, id)| id)))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::env;
    use std::fs::File;
    use std::io::Read;
    use std::ops::Range;
    use std::path::PathBuf;
    use std::time::Instant;

    use rayon::current_num_threads;
    use serde_json::json;

    use super::*;
    use crate::schema::Metric;
    use crate::vector::clustering::IvfTrainingBatch;
    use crate::vector::distance::l2_squared;
    use crate::vector::router::{
        RouterKind, ASSIGNMENT_BEAM_FRACTION, ASSIGNMENT_CANDIDATES, ASSIGNMENT_RERANK_FACTOR,
    };
    use crate::vector::test_support::NearestClusterer;

    /// In-memory [`VectorSource`] that records every range read and counts `read_rows` calls.
    struct VecSource {
        values: Vec<f32>,
        dim: usize,
        ranges: Vec<Range<usize>>,
        row_reads: usize,
    }

    impl VecSource {
        fn new(values: Vec<f32>, dim: usize) -> Self {
            VecSource {
                values,
                dim,
                ranges: Vec::new(),
                row_reads: 0,
            }
        }

        fn batch(&self, rows: impl Iterator<Item = usize>) -> IvfTrainingVectors {
            let rows: Vec<usize> = rows.collect();
            let values = rows
                .iter()
                .flat_map(|&row| self.values[row * self.dim..][..self.dim].iter().copied())
                .collect();
            IvfTrainingVectors::F32(IvfTrainingBatch {
                doc_ids: rows.iter().map(|&row| row as u32).collect(),
                matrix: IvfMatrix {
                    values,
                    rows: rows.len(),
                    dims: self.dim,
                },
            })
        }
    }

    impl VectorSource for VecSource {
        fn num_rows(&self) -> usize {
            self.values.len() / self.dim
        }

        fn read_range(&mut self, range: Range<usize>) -> crate::Result<IvfTrainingVectors> {
            self.ranges.push(range.clone());
            Ok(self.batch(range))
        }

        fn read_rows(&mut self, rows: &[u32]) -> crate::Result<IvfTrainingVectors> {
            self.row_reads += 1;
            Ok(self.batch(rows.iter().map(|&row| row as usize)))
        }
    }

    #[test]
    #[ignore = "requires IVF_ASSIGNMENT_FIXTURES containing cached Cohere f32 rows and centroids"]
    fn profile_routed_assignment() {
        const DIM: usize = 1024;
        const ROWS: usize = 8192;
        const ITERATIONS: usize = 3;
        const MEMORY_BYTES: usize = 256 * 1024 * 1024;
        const WARMUP_ROWS: usize = 256;
        const MAX_FIXTURE_CENTROIDS: usize = 5000;
        let fixtures = PathBuf::from(env::var("IVF_ASSIGNMENT_FIXTURES").unwrap());
        let read = |name: &str, elements: usize| {
            let mut bytes = Vec::new();
            File::open(fixtures.join(name))
                .unwrap()
                .take((elements * size_of::<f32>()) as u64)
                .read_to_end(&mut bytes)
                .unwrap();
            bytes
                .chunks_exact(size_of::<f32>())
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let vectors = read("segment.f32", ROWS * DIM);
        let mut values = Vec::new();
        for segment in [7, 6, 5] {
            values.extend(read(
                &format!("centroids-{segment}.f32"),
                MAX_FIXTURE_CENTROIDS * DIM,
            ));
        }
        let candidates: usize = env::var("IVF_ASSIGNMENT_CANDIDATES")
            .map(|s| s.parse().unwrap())
            .unwrap_or(ASSIGNMENT_CANDIDATES);
        let beam: f32 = env::var("IVF_ASSIGNMENT_BEAM")
            .map(|s| s.parse().unwrap())
            .unwrap_or(ASSIGNMENT_BEAM_FRACTION);
        let rerank: f32 = env::var("IVF_ASSIGNMENT_RERANK")
            .map(|s| s.parse().unwrap())
            .unwrap_or(ASSIGNMENT_RERANK_FACTOR);
        let options = VectorOptions::new(DIM, Metric::Cosine);
        let clusterer = SuperKMeansClusterer::new().with_memory_limit(MEMORY_BYTES);
        for count in [4096, 9000, 14000] {
            let mut centroids = IvfCentroids::F32(IvfMatrix {
                values: values[..count * DIM].to_vec(),
                rows: count,
                dims: DIM,
            });
            let router = RouterKind::QuantizedStacked
                .build(&options, &mut centroids)
                .unwrap();
            let IvfCentroids::F32(matrix) = &centroids;
            let mut source = VecSource::new(vectors.clone(), DIM);
            let mut warmup = VecSource::new(vectors[..WARMUP_ROWS * DIM].to_vec(), DIM);
            clusterer
                .assign_pairs(&options, &mut warmup, &centroids, 2.0)
                .unwrap();
            clusterer
                .assign_routed(&options, &mut warmup, &centroids, Some(2.0), &|x| {
                    router.assignment_candidates_with(x, matrix, candidates, beam, rerank)
                })
                .unwrap();
            for iteration in 0..ITERATIONS {
                let exact = |source: &mut VecSource| {
                    let start = Instant::now();
                    let pairs = clusterer
                        .assign_pairs(&options, source, &centroids, 2.0)
                        .unwrap();
                    (start.elapsed().as_secs_f64(), pairs)
                };
                let routed = |source: &mut VecSource| {
                    let start = Instant::now();
                    let pairs = clusterer
                        .assign_routed(&options, source, &centroids, Some(2.0), &|x| {
                            router.assignment_candidates_with(x, matrix, candidates, beam, rerank)
                        })
                        .unwrap();
                    (start.elapsed().as_secs_f64(), pairs)
                };
                let (exact, routed) = if iteration % 2 == 0 {
                    (exact(&mut source), routed(&mut source))
                } else {
                    let routed = routed(&mut source);
                    (exact(&mut source), routed)
                };
                let (mut primary_agree, mut secondary_agree) = (0, 0);
                let (mut exact_loss, mut routed_loss) = (0.0_f64, 0.0_f64);
                let (mut exact_soar, mut routed_soar) = (0.0_f64, 0.0_f64);
                for ((vector, expected), actual) in
                    vectors.chunks_exact(DIM).zip(&exact.1).zip(&routed.1)
                {
                    primary_agree += usize::from(expected.0 == actual.0);
                    secondary_agree += usize::from(expected.1 == actual.1);
                    let score = |&(primary, secondary): &(u32, Option<u32>)| {
                        let centroid = |id: u32| &matrix.values[id as usize * DIM..][..DIM];
                        let residual: Vec<_> = vector
                            .iter()
                            .zip(centroid(primary))
                            .map(|(x, c)| x - c)
                            .collect();
                        let squared = dot(&residual, &residual);
                        let other = centroid(secondary.unwrap());
                        let gap = dot(vector, &residual) - dot(other, &residual);
                        (
                            f64::from(squared),
                            f64::from(
                                l2_squared(vector, other)
                                    + if squared > 0.0 {
                                        2.0 * gap * gap / squared
                                    } else {
                                        0.0
                                    },
                            ),
                        )
                    };
                    let (loss, cost) = score(expected);
                    exact_loss += loss;
                    exact_soar += cost;
                    let (loss, cost) = score(actual);
                    routed_loss += loss;
                    routed_soar += cost;
                }
                println!(
                    "{}",
                    json!({"centroids":count,"rows":ROWS,"dimension":DIM,"iteration":iteration,
                    "candidates":candidates,"beam":beam,"rerank":rerank,"threads":current_num_threads(),"exact_seconds":exact.0,"routed_seconds":routed.0,
                    "speedup":exact.0/routed.0,"primary_agreement":primary_agree as f64/ROWS as f64,
                    "secondary_agreement":secondary_agree as f64/ROWS as f64,
                    "primary_loss_ratio":routed_loss/exact_loss,"soar_cost_ratio":routed_soar/exact_soar})
                );
            }
        }
    }

    #[test]
    fn routed_assignment_matches_exhaustive_with_all_candidates_and_bounds_batches() {
        let (n, dim, batch_rows) = (3_000, 16, 17);
        let options = VectorOptions::new(dim, Metric::L2);
        let mut source = VecSource::new(blobs(n, dim), dim);
        let clusterer = SuperKMeansClusterer::new()
            .with_target_leaf_size(20)
            .with_memory_limit(batch_rows * options.bytes_per_vector());
        let ratio = clusterer.training_sample_ratio(&options, source.num_rows());
        let centroids = clusterer.train(&options, &mut source, ratio).unwrap();
        let IvfCentroids::F32(matrix) = &centroids;
        assert!(matrix.rows > ASSIGNMENT_CANDIDATES);
        for (i, value) in source.values.iter_mut().enumerate() {
            *value += ((i * 7 % 31) as f32 - 15.0) * 0.03;
        }
        let exact = clusterer
            .assign_pairs(&options, &mut source, &centroids, 2.0)
            .unwrap();
        source.ranges.clear();
        let routed = clusterer
            .assign_routed(&options, &mut source, &centroids, Some(2.0), &|vector| {
                Ok((0..matrix.rows as u32)
                    .rev()
                    .map(|id| IvfAssignmentCandidate {
                        centroid: id,
                        distance: l2_squared(vector, &matrix.values[id as usize * dim..][..dim]),
                    })
                    .collect())
            })
            .unwrap();
        for (row, (expected, actual)) in exact.iter().zip(&routed).enumerate() {
            assert_eq!(expected, actual, "row {row}");
        }
        assert_eq!(source.ranges[0], 0..batch_rows);
        assert!(source.ranges.iter().all(|r| r.len() <= batch_rows));
    }

    /// `assign_batches` reads each row once and hands every scan position over once, in order,
    /// with its rows as stored and the clusters the per-mode method assigns: nearest, SOAR pairs,
    /// and routed through a shortlist.
    #[test]
    fn assign_batches_hands_over_what_the_assign_methods_return() {
        let (n, dim, batch_rows) = (1_000, 16, 64);
        let options = VectorOptions::new(dim, Metric::L2);
        let values = blobs(n, dim);
        // Fixed centroids: every 40th row.
        let centroids = IvfCentroids::F32(IvfMatrix {
            values: values
                .chunks_exact(dim)
                .step_by(40)
                .flatten()
                .copied()
                .collect(),
            rows: n.div_ceil(40),
            dims: dim,
        });
        let IvfCentroids::F32(matrix) = &centroids;
        let shortlist = |vector: &[f32]| -> crate::Result<Vec<IvfAssignmentCandidate>> {
            Ok((0..matrix.rows as u32)
                .map(|id| IvfAssignmentCandidate {
                    centroid: id,
                    distance: l2_squared(vector, &matrix.values[id as usize * dim..][..dim]),
                })
                .collect())
        };
        let shortlist: AssignmentShortlist = &shortlist;
        let clusterer =
            SuperKMeansClusterer::new().with_memory_limit(batch_rows * options.bytes_per_vector());
        let mut source = VecSource::new(values.clone(), dim);
        let nearest: Vec<(u32, Option<u32>)> = clusterer
            .assign(&options, &mut source, &centroids)
            .unwrap()
            .into_iter()
            .map(|cluster| (cluster, None))
            .collect();
        let pairs = clusterer
            .assign_pairs(&options, &mut source, &centroids, 2.0)
            .unwrap();
        let routed = clusterer
            .assign_routed(&options, &mut source, &centroids, Some(2.0), shortlist)
            .unwrap();
        assert!(pairs.iter().all(|(_, secondary)| secondary.is_some()));
        for (mode, lambda, candidates, expected) in [
            ("nearest", None, None, &nearest),
            ("pairs", Some(2.0), None, &pairs),
            ("routed", Some(2.0), Some(shortlist), &routed),
        ] {
            let mut source = VecSource::new(values.clone(), dim);
            let mut handed_over = Vec::new();
            clusterer
                .assign_batches(
                    &options,
                    &mut source,
                    &centroids,
                    lambda,
                    candidates,
                    &mut |batch| {
                        assert_eq!(batch.rows.start, handed_over.len(), "{mode}");
                        assert_eq!(
                            batch.vectors.values,
                            values[batch.rows.start * dim..batch.rows.end * dim],
                            "{mode}"
                        );
                        handed_over.extend_from_slice(batch.pairs);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(&handed_over, expected, "{mode}");
            let read: Vec<usize> = source
                .ranges
                .iter()
                .flat_map(|range| range.clone())
                .collect();
            assert_eq!(
                read,
                (0..n).collect::<Vec<_>>(),
                "{mode}: each row read once"
            );
            assert!(source.ranges.len() > 1, "{mode}: several batches");
        }
    }

    #[test]
    fn tree_assignment_handles_permutations_metrics_and_replication() {
        let (n, dim) = (3_000, 16);
        for metric in Metric::ALL {
            let options = VectorOptions::new(dim, metric);
            for kind in [RouterKind::Stacked, RouterKind::QuantizedStacked] {
                let clusterer = SuperKMeansClusterer::new().with_target_leaf_size(20);
                let mut source = VecSource::new(blobs(n, dim), dim);
                let ratio = clusterer.training_sample_ratio(&options, source.num_rows());
                let mut centroids = clusterer.train(&options, &mut source, ratio).unwrap();
                let router = kind.build(&options, &mut centroids).unwrap();
                let IvfCentroids::F32(matrix) = &centroids;
                for (i, value) in source.values.iter_mut().enumerate() {
                    *value += ((i * 7 % 31) as f32 - 15.0) * 0.03;
                }
                let exact = clusterer
                    .assign_pairs(&options, &mut source, &centroids, 2.0)
                    .unwrap();
                let routed = clusterer
                    .assign_routed(&options, &mut source, &centroids, Some(2.0), &|v| {
                        router.assignment_candidates_with(v, matrix, matrix.rows, 1.0, 1.0)
                    })
                    .unwrap();
                const RELATIVE_COST_TOLERANCE: f64 = 1e-6;
                for (row, (expected, actual)) in exact.iter().zip(&routed).enumerate() {
                    let vector = &source.values[row * dim..][..dim];
                    let centroid = |id: u32| &matrix.values[id as usize * dim..][..dim];
                    let costs = |&(primary, secondary): &(u32, Option<u32>)| {
                        let residual: Vec<_> = vector
                            .iter()
                            .zip(centroid(primary))
                            .map(|(&x, &c)| f64::from(x) - f64::from(c))
                            .collect();
                        let distance: f64 = residual.iter().map(|r| r * r).sum();
                        let secondary = centroid(secondary.unwrap());
                        let secondary_distance: f64 = vector
                            .iter()
                            .zip(secondary)
                            .map(|(&x, &c)| (f64::from(x) - f64::from(c)).powi(2))
                            .sum();
                        let gap: f64 = vector
                            .iter()
                            .zip(secondary)
                            .zip(&residual)
                            .map(|((&x, &c), r)| (f64::from(x) - f64::from(c)) * r)
                            .sum();
                        [
                            distance,
                            secondary_distance
                                + if distance > 0.0 {
                                    2.0 * gap * gap / distance
                                } else {
                                    0.0
                                },
                        ]
                    };
                    // GEMM and direct distances can choose different centroids at near ties.
                    for (expected_cost, actual_cost) in
                        costs(expected).into_iter().zip(costs(actual))
                    {
                        assert!(
                            (expected_cost - actual_cost).abs()
                                <= RELATIVE_COST_TOLERANCE * expected_cost.abs().max(1.0),
                            "{metric:?} {kind:?} row {row}: {expected:?} ({expected_cost}) vs \
                             {actual:?} ({actual_cost})"
                        );
                    }
                }
                let primary = clusterer
                    .assign_routed(&options, &mut source, &centroids, None, &|v| {
                        router.assignment_candidates(v, matrix)
                    })
                    .unwrap();
                assert!(primary
                    .iter()
                    .all(|&(id, second)| (id as usize) < matrix.rows && second.is_none()));
            }
        }
    }

    #[test]
    fn shortlisted_soar_handles_zero_residual_ties_and_invalid_ids() {
        let centroids = IvfMatrix {
            values: vec![0.0, 1.0, -1.0],
            rows: 3,
            dims: 1,
        };
        let assign = |ids: &[u32]| {
            let mut candidates: Vec<_> = ids
                .iter()
                .map(|&id| IvfAssignmentCandidate {
                    centroid: id,
                    distance: if id == 0 { 0.0 } else { 1.0 },
                })
                .collect();
            assign_candidates(&[0.0], &centroids, &mut candidates, Some(2.0), &mut [0.0])
        };
        assert_eq!(assign(&[2, 0, 1]).unwrap(), (0, Some(1)));
        assert_eq!(assign(&[0]).unwrap(), (0, None));
        assert!(matches!(assign(&[]), Err(TantivyError::InternalError(_))));
        for (id, distance) in [(3, 1.0), (0, -1.0), (1, f32::NAN), (2, f32::INFINITY)] {
            let error = assign_candidates(
                &[0.0],
                &centroids,
                &mut [IvfAssignmentCandidate {
                    centroid: id,
                    distance,
                }],
                Some(2.0),
                &mut [0.0],
            )
            .unwrap_err();
            let TantivyError::InternalError(message) = error else {
                panic!("expected an internal error, got {error:?}");
            };
            assert!(message.contains(&format!("centroid {id}")));
            assert!(message.contains(&format!("distance {distance}")));
        }
    }

    #[test]
    fn default_routed_assignment_preserves_custom_clusterer_policy() {
        let options = VectorOptions::new(1, Metric::L2);
        let mut source = VecSource::new(vec![0.0, 2.0], 1);
        for pairs in [false, true] {
            let clusterer = NearestClusterer {
                centroids: vec![vec![0.0], vec![2.0]],
                pairs,
            };
            let ratio = clusterer.training_sample_ratio(&options, source.num_rows());
            let centroids = clusterer.train(&options, &mut source, ratio).unwrap();
            for lambda in [None, Some(2.0)] {
                let assigned = clusterer
                    .assign_routed(&options, &mut source, &centroids, lambda, &|_| {
                        panic!("default assignment must retain the custom clusterer policy")
                    })
                    .unwrap();
                let replicated = pairs && lambda.is_some();
                assert_eq!(
                    assigned,
                    vec![(0, replicated.then_some(1)), (1, replicated.then_some(0))]
                );
            }
        }
    }

    #[test]
    fn routed_assignment_checks_cancellation_between_batches() {
        let options = VectorOptions::new(1, Metric::L2);
        let clusterer =
            SuperKMeansClusterer::new().with_memory_limit(3 * options.bytes_per_vector());
        let source = VecSource::new(vec![0.0; 10], 1);

        let count = ASSIGNMENT_CANDIDATES + 1;
        let centroids = IvfCentroids::F32(IvfMatrix {
            values: (0..count).map(|i| i as f32).collect(),
            rows: count,
            dims: 1,
        });
        let mut cancelling = CancellingSource {
            inner: source,
            polls_before_cancel: 1,
            polls: Cell::new(0),
        };
        cancelling.inner.ranges.clear();
        let error = clusterer
            .assign_routed(&options, &mut cancelling, &centroids, Some(2.0), &|_| {
                Ok(vec![
                    IvfAssignmentCandidate {
                        centroid: 0,
                        distance: 0.0,
                    },
                    IvfAssignmentCandidate {
                        centroid: 1,
                        distance: 1.0,
                    },
                ])
            })
            .unwrap_err();
        assert!(matches!(error, TantivyError::Cancelled));
        assert_eq!(cancelling.inner.ranges.len(), 1);
        assert_eq!(cancelling.inner.ranges[0], 0..3);
    }

    /// Reports a cancel once it has been polled `polls_before_cancel` times, like a backend
    /// that receives the request part way through training.
    struct CancellingSource {
        inner: VecSource,
        polls_before_cancel: usize,
        polls: Cell<usize>,
    }

    impl VectorSource for CancellingSource {
        fn num_rows(&self) -> usize {
            self.inner.num_rows()
        }

        fn read_range(&mut self, range: Range<usize>) -> crate::Result<IvfTrainingVectors> {
            self.inner.read_range(range)
        }

        fn read_rows(&mut self, rows: &[u32]) -> crate::Result<IvfTrainingVectors> {
            self.inner.read_rows(rows)
        }

        fn wants_cancel(&self) -> bool {
            self.polls.set(self.polls.get() + 1);
            self.polls.get() > self.polls_before_cancel
        }
    }

    fn blobs(n: usize, dim: usize) -> Vec<f32> {
        superkmeans::make_blobs(n, dim, 25, false, 1.0, 10.0, 42)
    }

    fn train(clusterer: &SuperKMeansClusterer, source: &mut VecSource) -> IvfMatrix<f32> {
        let options = VectorOptions::new(source.dim, Metric::L2);
        let ratio = clusterer.training_sample_ratio(&options, source.num_rows());
        let IvfCentroids::F32(centroids) = clusterer.train(&options, source, ratio).unwrap();
        centroids
    }

    /// An index holds a clusterer from the moment it opens, with or without a vector field, and
    /// starts no thread for it: the training pool starts with the first training. Run in a process
    /// of its own, since any test before it in this one may have trained.
    #[test]
    fn the_training_pool_starts_with_the_first_training() {
        const ALONE: &str = "TANTIVY_TEST_TRAINING_POOL_ALONE";
        if env::var_os(ALONE).is_none() {
            let test = concat!(
                module_path!(),
                "::the_training_pool_starts_with_the_first_training"
            );
            let name = test.split_once("::").expect("a crate path").1;
            let status = std::process::Command::new(env::current_exe().unwrap())
                .args([name, "--exact", "--test-threads=1"])
                .env(ALONE, "1")
                .status()
                .unwrap();
            assert!(status.success(), "the test failed in a process of its own");
            return;
        }
        let mut schema = crate::schema::Schema::builder();
        schema.add_text_field("title", crate::schema::TEXT);
        let index = crate::Index::create_in_ram(schema.build());
        let _reopened = crate::Index::open(index.directory().clone()).unwrap();
        assert!(!crate::vector::pool::training_pool_started());

        let (n, dim) = (2_000, 16);
        let mut source = VecSource::new(blobs(n, dim), dim);
        train(&SuperKMeansClusterer::new(), &mut source);
        assert!(crate::vector::pool::training_pool_started());
    }

    #[test]
    fn trains_and_assigns_from_the_source() {
        let (n, dim) = (5_000, 16);
        let mut source = VecSource::new(blobs(n, dim), dim);
        let clusterer = SuperKMeansClusterer::new().with_target_leaf_size(100);
        let options = VectorOptions::new(dim, Metric::L2);

        let centroids = train(&clusterer, &mut source);
        assert_eq!(centroids.dims, dim);
        assert_eq!(centroids.values.len(), centroids.rows * dim);
        // Leaves can sit up to about √2× `target_leaf_size`, so k is near `n / 100`.
        assert!(centroids.rows >= n / 200, "{} centroids", centroids.rows);

        let assignments = clusterer
            .assign(&options, &mut source, &IvfCentroids::F32(centroids.clone()))
            .unwrap();
        assert_eq!(assignments.len(), n);
        assert!(assignments.iter().all(|&c| (c as usize) < centroids.rows));
    }

    /// The sample fits in memory, so without the polls nothing after the single read could
    /// notice a cancel. One poll per meso pass and one per fine cluster both stop training.
    #[test]
    fn a_cancel_stops_training_in_the_meso_and_fine_steps() {
        let (n, dim) = (5_000, 16);
        let clusterer = SuperKMeansClusterer::new().with_target_leaf_size(100);
        let options = VectorOptions::new(dim, Metric::L2);

        let mut source = CancellingSource {
            inner: VecSource::new(blobs(n, dim), dim),
            polls_before_cancel: usize::MAX,
            polls: Cell::new(0),
        };
        let ratio = clusterer.training_sample_ratio(&options, n);
        clusterer.train(&options, &mut source, ratio).unwrap();
        let polls_in_full_run = source.polls.get();
        assert!(polls_in_full_run > 2, "{polls_in_full_run} polls");

        for polls_before_cancel in [1, polls_in_full_run - 1] {
            let mut source = CancellingSource {
                inner: VecSource::new(blobs(n, dim), dim),
                polls_before_cancel,
                polls: Cell::new(0),
            };
            let err = clusterer.train(&options, &mut source, ratio).unwrap_err();
            assert!(matches!(err, TantivyError::Cancelled), "{err:?}");
            assert_eq!(source.polls.get(), polls_before_cancel + 1);
            assert_eq!(source.inner.ranges, vec![0..n]);
        }
    }

    /// Every vector gets a secondary distinct from its primary; with a large `lambda` the
    /// secondary's residual lies further off the primary residual than the second-nearest
    /// centroid's does for most vectors; one centroid gives no secondary.
    #[test]
    fn assigns_pairs_off_the_primary_residual() {
        let (n, dim) = (3_000, 16);
        let mut source = VecSource::new(blobs(n, dim), dim);
        let clusterer = SuperKMeansClusterer::new().with_target_leaf_size(100);
        let options = VectorOptions::new(dim, Metric::L2);
        let centroids = train(&clusterer, &mut source);
        let trained = IvfCentroids::F32(centroids.clone());
        let nearest = clusterer.assign(&options, &mut source, &trained).unwrap();
        let pairs = clusterer
            .assign_pairs(&options, &mut source, &trained, 50.0)
            .unwrap();
        assert_eq!(pairs.len(), n);
        let projection = |x: &[f32], primary: u32, cluster: u32| -> f32 {
            let c1 = &centroids.values[primary as usize * dim..][..dim];
            let c = &centroids.values[cluster as usize * dim..][..dim];
            let residual: Vec<f32> = x.iter().zip(c1).map(|(a, b)| a - b).collect();
            let norm = residual.iter().map(|v| v * v).sum::<f32>().sqrt();
            x.iter()
                .zip(c)
                .zip(&residual)
                .map(|((a, b), r)| (a - b) * r / norm)
                .sum::<f32>()
                .abs()
        };
        let mut off_residual = 0;
        for (row, &(primary, second)) in pairs.iter().enumerate() {
            assert_eq!(primary, nearest[row]);
            let second = second.expect("more than one centroid");
            assert_ne!(second, primary, "row {row}");
            let x = &source.values[row * dim..(row + 1) * dim];
            let mut by_distance: Vec<(f32, u32)> = (0..centroids.rows as u32)
                .map(|c| {
                    let centroid = &centroids.values[c as usize * dim..][..dim];
                    (
                        x.iter().zip(centroid).map(|(a, b)| (a - b) * (a - b)).sum(),
                        c,
                    )
                })
                .collect();
            by_distance.sort_by(|a, b| a.0.total_cmp(&b.0));
            let second_nearest = by_distance[1].1;
            if projection(x, primary, second) <= projection(x, primary, second_nearest) {
                off_residual += 1;
            }
        }
        assert!(
            off_residual * 10 >= n * 9,
            "{off_residual} of {n} secondaries lie at least as far off the residual as nearest-2"
        );

        let one = IvfCentroids::F32(IvfMatrix {
            values: centroids.values[..dim].to_vec(),
            rows: 1,
            dims: dim,
        });
        let pairs = clusterer
            .assign_pairs(&options, &mut source, &one, 1.0)
            .unwrap();
        assert!(pairs
            .iter()
            .all(|&(primary, second)| primary == 0 && second.is_none()));
    }

    #[test]
    fn rejects_an_empty_source() {
        let mut source = VecSource::new(Vec::new(), 4);
        let options = VectorOptions::new(4, Metric::L2);
        assert!(SuperKMeansClusterer::new()
            .train(&options, &mut source, 1.0)
            .is_err());
        assert!(source.ranges.is_empty());
    }

    /// A sample that fits is read once: the meso passes replay the kept rows and the fine step
    /// regroups them in place.
    #[test]
    fn a_sample_that_fits_is_read_once() {
        let (n, dim) = (5_000, 16);
        let mut source = VecSource::new(blobs(n, dim), dim);
        train(
            &SuperKMeansClusterer::new().with_target_leaf_size(100),
            &mut source,
        );
        assert_eq!(source.ranges.len(), 1);
        assert_eq!(source.ranges[0], 0..n);
        assert_eq!(source.row_reads, 0);
    }

    /// A sample larger than the budget reads its kept prefix once and streams only the rest on
    /// every pass, then reads the fine step's meso clusters in groups.
    #[test]
    fn a_larger_sample_streams_only_the_rows_past_the_kept_prefix() {
        let (n, dim) = (5_000, 16);
        let mut source = VecSource::new(blobs(n, dim), dim);
        let options = VectorOptions::new(dim, Metric::L2);
        let clusterer = SuperKMeansClusterer::new()
            .with_target_leaf_size(100)
            .with_training_sample_ratio(Some(1.0))
            .with_memory_limit(1_000 * options.bytes_per_vector());
        train(&clusterer, &mut source);

        let (kept, batch) = (500, 250);
        assert_eq!(source.ranges[0], 0..kept);
        assert!(source.ranges[1..]
            .iter()
            .all(|range| range.start >= kept && range.len() <= batch));
        let passes = source
            .ranges
            .iter()
            .filter(|range| range.start == kept)
            .count();
        let iters_meso = HierarchicalSuperKMeansConfig::default().iters_meso as usize;
        assert_eq!(passes, iters_meso, "one pass per meso iteration");
        assert!(source.row_reads > 1, "{} row reads", source.row_reads);
    }

    /// The memory limit changes how the sample is read, never the centroids: keeping every row
    /// and regrouping in place, keeping every row but reading the fine step back in groups, and
    /// streaming most rows all train the same model.
    #[test]
    fn the_memory_limit_does_not_change_the_centroids() {
        let (n, dim) = (5_000, 16);
        let options = VectorOptions::new(dim, Metric::L2);
        let clusterer = SuperKMeansClusterer::new()
            .with_target_leaf_size(100)
            .with_training_sample_ratio(Some(1.0));
        let reference = train(&clusterer, &mut VecSource::new(blobs(n, dim), dim));
        for limit_rows in [n, 1_000] {
            let mut source = VecSource::new(blobs(n, dim), dim);
            let limited = clusterer
                .clone()
                .with_memory_limit(limit_rows * options.bytes_per_vector());
            let centroids = train(&limited, &mut source);
            assert!(
                source.row_reads > 0,
                "{limit_rows} rows should read groups back"
            );
            assert_eq!(centroids.rows, reference.rows, "{limit_rows} rows");
            assert_eq!(centroids.values, reference.values, "{limit_rows} rows");
        }
    }

    /// Without a memory limit the rows held together take the default budget, whatever their
    /// dimension, and a streamed batch never takes more under any limit.
    #[test]
    fn held_rows_stay_within_the_training_budget() {
        let unlimited = SuperKMeansClusterer::new();
        let at_768 = VectorOptions::new(768, Metric::L2);
        assert_eq!(unlimited.budget_rows(&at_768), 40_960);
        assert_eq!(unlimited.training_rows(&at_768, 100_000), (20_480, 10_240));
        let at_4096 = VectorOptions::new(4_096, Metric::L2);
        let (kept, batch) = unlimited.training_rows(&at_4096, 100_000);
        assert!((kept + 2 * batch) * at_4096.bytes_per_vector() <= TRAINING_BUDGET_BYTES);
        let limited = unlimited.with_memory_limit(16 << 30);
        let (_, batch) = limited.training_rows(&at_4096, 10_000_000);
        assert!(batch * at_4096.bytes_per_vector() <= TRAINING_BUDGET_BYTES);
    }

    #[test]
    fn permute_rows_moves_each_row_to_its_slot() {
        let mut values = vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];
        permute_rows(&mut values, 2, &[3, 0, 4, 1, 2]);
        assert_eq!(values, [3.0, 3.5, 0.0, 0.5, 4.0, 4.5, 1.0, 1.5, 2.0, 2.5]);
    }

    /// Meso clusters of 4, 3, 5 and 2 rows: a group fits the capacity, an oversized cluster still
    /// forms a group of one, and past the last cluster there is none.
    #[test]
    fn fine_groups_fit_the_capacity() {
        let offsets = [0, 4, 7, 12, 14];
        assert_eq!(fine_group_end(&offsets, 0, 100), 4);
        assert_eq!(fine_group_end(&offsets, 0, 7), 2);
        assert_eq!(fine_group_end(&offsets, 0, 6), 1);
        assert_eq!(fine_group_end(&offsets, 2, 6), 3);
        assert_eq!(fine_group_end(&offsets, 3, 2), 4);
        assert_eq!(fine_group_end(&offsets, 0, 1), 1);
        assert_eq!(fine_group_end(&offsets, 4, 100), 4);
    }

    /// Stored settings are independent; when `training_sample_ratio` is `None`, the resolved
    /// ratio clamps `budget_rows` to `[16 * nlist, 128 * nlist]` and scales the training leaf.
    #[test]
    fn settings_default_and_scale_training_leaf_size() {
        let options = VectorOptions::new(1024, Metric::L2);
        let clusterer = SuperKMeansClusterer::new();
        assert_eq!(clusterer.training_sample_ratio, None);
        assert_eq!(clusterer.config.target_leaf_size, DEFAULT_TARGET_LEAF_SIZE);
        // 200 -> 128 / 200 = 0.64 when uncapped, so training leaf size is 128.
        let ratio = clusterer.training_sample_ratio(&options, 1_000_000);
        assert!((ratio - 0.64).abs() < 1e-6);
        assert_eq!(clusterer.training_target_leaf_size(ratio), 128);

        // Memory budget between 16 * nlist and 128 * nlist determines the ratio.
        let (num_rows, leaf) = (10_000_000, 400);
        let budget_rows = (8usize << 30) / options.bytes_per_vector();
        let limited = SuperKMeansClusterer::new()
            .with_target_leaf_size(leaf)
            .with_memory_limit(budget_rows * options.bytes_per_vector());
        let ratio = limited.training_sample_ratio(&options, num_rows);
        let expected = (budget_rows as f64 / num_rows as f64) as f32;
        assert!((ratio - expected).abs() < 1e-6);
        let training_leaf = limited.training_target_leaf_size(ratio);
        assert!(training_leaf > 16 && training_leaf < 128);

        // Tight budget clamps to the 16-vectors-per-list floor.
        let tight = SuperKMeansClusterer::new()
            .with_target_leaf_size(leaf)
            .with_memory_limit(1_000 * options.bytes_per_vector());
        let ratio = tight.training_sample_ratio(&options, num_rows);
        assert!((ratio - 0.04).abs() < 1e-6);
        assert_eq!(tight.training_target_leaf_size(ratio), 16);

        // Explicit `Some(ratio)` overrides the automatic policy.
        let clusterer = SuperKMeansClusterer::new()
            .with_target_leaf_size(20)
            .with_training_sample_ratio(Some(0.25));
        let ratio = clusterer.training_sample_ratio(&options, num_rows);
        assert_eq!(ratio, 0.25);
        assert_eq!(clusterer.config.target_leaf_size, 20);
        assert_eq!(clusterer.training_target_leaf_size(ratio), 5);
        let clusterer = clusterer.with_training_sample_ratio(Some(1.0));
        let ratio = clusterer.training_sample_ratio(&options, num_rows);
        assert_eq!(ratio, 1.0);
        assert_eq!(clusterer.config.target_leaf_size, 20);
        assert_eq!(clusterer.training_target_leaf_size(ratio), 20);
    }
}
