//! Quantized candidates: one block per admitted cluster, their value columns and interval
//! endpoints, and their selection in place at a threshold.

use std::ops::Range;
#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
use crate::collector::AtomicSharedThreshold;
use crate::vector::distance::Similarity;
use crate::vector::quantization::{ArithmeticError, QUANTIZED_BOUNDARY_KAPPA};
use crate::vector::search::cluster_source::ClusterRows;
#[cfg(test)]
use crate::vector::search::interval::LowerEndpoint;
use crate::vector::search::interval::{Estimate, Threshold, UpperEndpoint};
use crate::vector::search::scan::bound::{Bound, Candidate, PruningBound};
use crate::vector::search::scan::keys::{NoKeys, RowKeys};
use crate::vector::write::RowAddress;
use crate::vector::BlockAddress;
use crate::{DocId, SegmentOrdinal};

// --- Columns ---

/// The per-candidate values every layer reads and refines.
#[derive(Default)]
pub struct Columns {
    pub(crate) bases: Vec<f32>,
    pub(crate) raw_prefixes: Vec<f32>,
    pub(crate) estimates: Vec<f32>,
    pub(crate) sigmas: Vec<f32>,
    pub(crate) residual_norm_squared: Vec<f32>,
    pub(crate) gammas: Vec<f32>,
    pub(crate) sign_query_error_terms: Vec<f32>,
    pub(crate) arithmetic_variances: Vec<ArithmeticError>,
}

impl Columns {
    /// Columns with room for `capacity` entries each.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            bases: Vec::with_capacity(capacity),
            raw_prefixes: Vec::with_capacity(capacity),
            estimates: Vec::with_capacity(capacity),
            sigmas: Vec::with_capacity(capacity),
            residual_norm_squared: Vec::with_capacity(capacity),
            gammas: Vec::with_capacity(capacity),
            sign_query_error_terms: Vec::with_capacity(capacity),
            arithmetic_variances: Vec::with_capacity(capacity),
        }
    }

    /// Copies every value of entry `from` over entry `to`.
    fn move_entry(&mut self, from: usize, to: usize) {
        self.bases[to] = self.bases[from];
        self.raw_prefixes[to] = self.raw_prefixes[from];
        self.estimates[to] = self.estimates[from];
        self.sigmas[to] = self.sigmas[from];
        self.residual_norm_squared[to] = self.residual_norm_squared[from];
        self.gammas[to] = self.gammas[from];
        self.sign_query_error_terms[to] = self.sign_query_error_terms[from];
        self.arithmetic_variances[to] = self.arithmetic_variances[from];
    }

    /// Keeps the first `len` entries.
    pub(super) fn truncate(&mut self, len: usize) {
        self.bases.truncate(len);
        self.raw_prefixes.truncate(len);
        self.estimates.truncate(len);
        self.sigmas.truncate(len);
        self.residual_norm_squared.truncate(len);
        self.gammas.truncate(len);
        self.sign_query_error_terms.truncate(len);
        self.arithmetic_variances.truncate(len);
    }

    /// Appends the entries of `from` that `keep` selects, column by column.
    pub(super) fn extend_selected(&mut self, from: &Columns, keep: &[u32]) {
        self.bases
            .extend(keep.iter().map(|&i| from.bases[i as usize]));
        self.raw_prefixes
            .extend(keep.iter().map(|&i| from.raw_prefixes[i as usize]));
        self.estimates
            .extend(keep.iter().map(|&i| from.estimates[i as usize]));
        self.sigmas
            .extend(keep.iter().map(|&i| from.sigmas[i as usize]));
        self.residual_norm_squared
            .extend(keep.iter().map(|&i| from.residual_norm_squared[i as usize]));
        self.gammas
            .extend(keep.iter().map(|&i| from.gammas[i as usize]));
        self.sign_query_error_terms.extend(
            keep.iter()
                .map(|&i| from.sign_query_error_terms[i as usize]),
        );
        self.arithmetic_variances
            .extend(keep.iter().map(|&i| from.arithmetic_variances[i as usize]));
    }
}

// --- Candidates ---

/// One admitted cluster's candidates: a contiguous block, in row order.
#[derive(Clone, Debug)]
pub(crate) struct AdmittedCluster {
    pub(crate) cluster: usize,
    /// The cluster's local row range.
    pub(crate) rows: Range<usize>,
    pub(crate) centroid: Similarity,
    /// The block's candidates; empty once retired or pruned away.
    pub(crate) at: Range<usize>,
    /// Where the block's doc ids start in `docs`, when the source supplied them.
    pub(crate) docs: Option<usize>,
}

/// The quantized candidates: one block per admitted cluster, compacted in place at each
/// boundary.
pub(crate) struct QuantizedCandidates<G: RowKeys = NoKeys> {
    /// Cluster-local offsets, ascending within each block.
    offsets: Vec<u32>,
    /// Doc ids of the blocks admitted with them.
    docs: Vec<DocId>,
    /// The slot identities of each block's candidates, by block and then by position in the
    /// block. A block without an entry, or with an empty one, holds only unread identities:
    /// [`QuantizedCandidates::read_keys`] fills a block's entry when it first reads one.
    held: Vec<Vec<G::Held>>,
    /// Scratch for the `(doc, index)` of one block's rows whose keys are read.
    key_rows: Vec<(DocId, u32)>,
    /// Estimator state, aligned with `offsets`.
    pub(crate) columns: Columns,
    /// In admission order, which is storage order; compaction walks this.
    blocks: Vec<AdmittedCluster>,
    /// Confidence multiplier of every interval endpoint.
    kappa: f32,
}

impl<G: RowKeys> QuantizedCandidates<G> {
    /// Room for `capacity` candidates in the offsets and every column; doc ids are reserved when
    /// a block first brings them.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            offsets: Vec::with_capacity(capacity),
            docs: Vec::new(),
            held: Vec::new(),
            key_rows: Vec::new(),
            columns: Columns::with_capacity(capacity),
            blocks: Vec::new(),
            kappa: QUANTIZED_BOUNDARY_KAPPA,
        }
    }

    /// The confidence multiplier of every interval endpoint.
    pub(crate) fn kappa(&self) -> f32 {
        self.kappa
    }

    /// The live candidates: every block's range, summed.
    pub(crate) fn len(&self) -> usize {
        self.blocks.iter().map(|block| block.at.len()).sum()
    }

    /// Appends `rows` as a block around `centroid`, with its doc ids when the source supplied
    /// them; returns the block's range, whose columns the caller writes.
    pub(crate) fn push_block(
        &mut self,
        rows: &ClusterRows<'_>,
        centroid: Similarity,
    ) -> Range<usize> {
        let start = self.offsets.len();
        match rows.offsets {
            Some(offsets) => self.offsets.extend_from_slice(offsets),
            None => self.offsets.extend((0..).take(rows.rows.len())),
        }
        let at = start..self.offsets.len();
        let docs = rows.docs.map(|docs| {
            debug_assert_eq!(docs.len(), at.len());
            if self.docs.capacity() == 0 {
                self.docs.reserve(self.offsets.capacity());
            }
            let start = self.docs.len();
            self.docs.extend_from_slice(docs);
            start
        });
        self.blocks.push(AdmittedCluster {
            cluster: rows.cluster,
            rows: rows.rows.clone(),
            centroid,
            at: at.clone(),
            docs,
        });
        at
    }

    /// Appends the rows of `rows` that `keep` selects as a block around `centroid`, taking their
    /// combined columns from `scratch`. Returns the block's range.
    pub(crate) fn push_selected(
        &mut self,
        rows: &ClusterRows<'_>,
        centroid: Similarity,
        scratch: &Columns,
        keep: &[u32],
    ) -> Range<usize> {
        debug_assert_eq!(scratch.estimates.len(), rows.len());
        let start = self.offsets.len();
        match rows.offsets {
            Some(offsets) => self
                .offsets
                .extend(keep.iter().map(|&i| offsets[i as usize])),
            // A whole-cluster selection's offsets are the row indices themselves.
            None => self.offsets.extend_from_slice(keep),
        }
        let at = start..self.offsets.len();
        let docs = rows.docs.map(|docs| {
            debug_assert_eq!(docs.len(), rows.len());
            if self.docs.capacity() == 0 {
                self.docs.reserve(self.offsets.capacity());
            }
            let start = self.docs.len();
            self.docs.extend(keep.iter().map(|&i| docs[i as usize]));
            start
        });
        self.columns.extend_selected(scratch, keep);
        self.blocks.push(AdmittedCluster {
            cluster: rows.cluster,
            rows: rows.rows.clone(),
            centroid,
            at: at.clone(),
            docs,
        });
        at
    }

    /// Block `b`.
    pub(crate) fn block(&self, b: usize) -> &AdmittedCluster {
        &self.blocks[b]
    }

    /// A view of block `b`: its offsets and doc ids borrowed, with its centroid score.
    pub(crate) fn rows(&self, b: usize) -> ClusterRows<'_> {
        let block = &self.blocks[b];
        ClusterRows {
            cluster: block.cluster,
            rows: block.rows.clone(),
            offsets: Some(&self.offsets[block.at.clone()]),
            docs: block
                .docs
                .map(|start| &self.docs[start..start + block.at.len()]),
            centroid: Some(block.centroid),
        }
    }

    /// The slot identities of block `b`'s candidates, aligned with the rows of
    /// [`QuantizedCandidates::rows`].
    /// `None` when every one of them is unread.
    pub(crate) fn held(&self, b: usize) -> Option<&[G::Held]> {
        self.held
            .get(b)
            .filter(|held| !held.is_empty())
            .map(|held| &held[..self.blocks[b].at.len()])
    }

    /// The slot identity of the candidate at `index` of block `b`.
    #[inline]
    fn held_at(&self, b: usize, index: usize) -> G::Held {
        match self.held.get(b) {
            Some(held) if !held.is_empty() => held[index - self.blocks[b].at.start],
            _ => G::UNREAD,
        }
    }

    /// Drops, in place, block `b`'s candidates whose upper endpoint is below `threshold`, keeping
    /// row order and the doc ids aligned; the block's range shrinks and the entries past it stay
    /// dead until the next boundary compacts them. A row for which `counted` is true stays,
    /// because the threshold counts it; a row whose identity is unread is never counted. Returns
    /// the rows dropped.
    pub(crate) fn recheck(
        &mut self,
        b: usize,
        threshold: Threshold,
        counted: impl Fn(BlockAddress, G::By) -> bool,
    ) -> usize {
        self.retain(b, |candidates, row| {
            candidates.stays(b, row, threshold, &counted)
        })
    }

    /// Whether the candidate at `index` of block `b` stays at `threshold`. It stays when its
    /// upper endpoint reaches the threshold, or when `counted` is true for the row.
    #[inline]
    fn stays(
        &self,
        b: usize,
        index: usize,
        threshold: Threshold,
        counted: &impl Fn(BlockAddress, G::By) -> bool,
    ) -> bool {
        threshold.admits(self.upper(index))
            || G::known(self.held_at(b, index)).is_some_and(|by| {
                let cluster = self.blocks[b].cluster as u32;
                counted(BlockAddress::new(cluster, self.offsets[index]), by)
            })
    }

    pub(crate) fn remove_rows(&mut self, b: usize, offsets: &[u32]) {
        self.retain(b, |candidates, row| {
            offsets.binary_search(&candidates.offsets[row]).is_err()
        });
    }

    /// Keeps, in place, block `b`'s candidates at `offsets`, which are ascending.
    pub(crate) fn keep_rows(&mut self, b: usize, offsets: &[u32]) {
        self.retain(b, |candidates, row| {
            offsets.binary_search(&candidates.offsets[row]).is_ok()
        });
    }

    /// Drops every block.
    pub(crate) fn clear(&mut self) {
        self.offsets.clear();
        self.docs.clear();
        self.held.clear();
        self.columns.truncate(0);
        self.blocks.clear();
    }

    fn retain(&mut self, b: usize, mut keep: impl FnMut(&Self, usize) -> bool) -> usize {
        let (at, docs) = (self.blocks[b].at.clone(), self.blocks[b].docs);
        let mut write = at.start;
        for read in at.clone() {
            if !keep(self, read) {
                continue;
            }
            if write != read {
                self.offsets[write] = self.offsets[read];
                if let Some(held) = self.held.get_mut(b).filter(|held| !held.is_empty()) {
                    held[write - at.start] = held[read - at.start];
                }
                self.columns.move_entry(read, write);
                if let Some(docs) = docs {
                    self.docs[docs + (write - at.start)] = self.docs[docs + (read - at.start)];
                }
            }
            write += 1;
        }
        self.blocks[b].at.end = write;
        at.end - write
    }

    /// Empties block `b`'s range; its candidates go at the next boundary.
    pub(crate) fn retire(&mut self, b: usize) {
        let at = &mut self.blocks[b].at;
        at.end = at.start;
    }

    /// Writes the block indices, sorted by cluster id, to `out`. Blocks are never removed, only
    /// emptied, so the indices stay valid.
    pub(crate) fn order_by_cluster(&self, out: &mut Vec<usize>) {
        out.clear();
        out.extend(0..self.blocks.len());
        out.sort_unstable_by_key(|&b| self.blocks[b].cluster);
    }

    #[inline(always)]
    fn estimate(&self, index: usize) -> Estimate {
        Estimate(self.columns.estimates[index])
    }

    #[inline]
    fn lower(&self, index: usize) -> f32 {
        self.estimate(index)
            .lower(self.columns.sigmas[index], self.kappa)
            .0
    }

    #[inline]
    pub(super) fn upper(&self, index: usize) -> UpperEndpoint {
        self.estimate(index)
            .upper(self.columns.sigmas[index], self.kappa)
    }

    /// The interval of the candidate at `index` of block `b` under its identity; `None` while
    /// the identity is unread.
    #[inline]
    fn candidate(
        &self,
        b: usize,
        index: usize,
        segment_ord: SegmentOrdinal,
    ) -> Option<Candidate<G::By>> {
        let by = G::known(self.held_at(b, index))?;
        Some(Candidate {
            address: RowAddress {
                segment_ord,
                block_address: BlockAddress::new(
                    self.blocks[b].cluster as u32,
                    self.offsets[index],
                ),
            },
            bound: Bound::Interval {
                lo: self.lower(index),
                est: self.columns.estimates[index],
            },
            by,
        })
    }

    /// One candidate per live row of the block just pushed, at `at`, whose identity is known.
    pub(crate) fn entries(
        &self,
        at: Range<usize>,
        segment_ord: SegmentOrdinal,
    ) -> impl Iterator<Item = Candidate<G::By>> + '_ {
        let b = self.blocks.len() - 1;
        debug_assert_eq!(self.blocks[b].at, at, "the block just pushed");
        at.filter_map(move |index| self.candidate(b, index, segment_ord))
    }

    /// Reads the key of each live row of block `b` whose identity is unread and whose lower
    /// endpoint `bound` would not turn away, from the block's doc ids in ascending doc order.
    pub(crate) fn read_keys(
        &mut self,
        b: usize,
        bound: &PruningBound<G::By>,
        keys: &mut G,
    ) -> crate::Result<()> {
        if !G::KEYED {
            return Ok(());
        }
        let block = &self.blocks[b];
        let docs = block
            .docs
            .expect("a keyed scan's blocks carry their doc ids");
        let mut rows = std::mem::take(&mut self.key_rows);
        rows.clear();
        rows.extend(
            block
                .at
                .clone()
                .filter(|&index| {
                    G::known(self.held_at(b, index)).is_none() && !bound.rejects(self.lower(index))
                })
                .map(|index| (self.docs[docs + (index - block.at.start)], index as u32)),
        );
        if rows.is_empty() {
            self.key_rows = rows;
            return Ok(());
        }
        let at = block.at.clone();
        if self.held.len() <= b {
            self.held.resize_with(b + 1, Vec::new);
        }
        let held = &mut self.held[b];
        held.resize(at.len(), G::UNREAD);
        let read = keys.read_sorted(&mut rows, |index, by| {
            held[index as usize - at.start] = G::hold(by)
        });
        self.key_rows = rows;
        read
    }

    /// The number of blocks admitted.
    pub(crate) fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Keeps, in place, each block's candidates whose upper endpoint reaches `threshold`, a
    /// boundary's; selecting by lower endpoint, not estimate, keeps every true top-k row whose
    /// interval encloses its score. A row for which `counted` is true stays too, because the
    /// threshold counts it. Blocks keep their row order and a retired block keeps nothing.
    /// Known keys rejected by `accepts` are dropped. Blocks are walked in storage order.
    pub(crate) fn band_by(
        &mut self,
        threshold: Option<Threshold>,
        counted: impl Fn(BlockAddress, G::By) -> bool,
        accepts: impl Fn(G::By) -> bool,
    ) {
        let (mut write, mut docs_write) = (0, 0);
        for b in 0..self.blocks.len() {
            let (at, docs) = (self.blocks[b].at.clone(), self.blocks[b].docs);
            let (start, docs_start) = (write, docs_write);
            for read in at.clone() {
                if G::known(self.held_at(b, read)).is_none_or(&accepts)
                    && threshold.is_none_or(|kth| self.stays(b, read, kth, &counted))
                {
                    // A row with nothing dropped before it is already in place.
                    if write != read {
                        self.offsets[write] = self.offsets[read];
                        self.columns.move_entry(read, write);
                    }
                    if let Some(held) = self.held.get_mut(b).filter(|held| !held.is_empty()) {
                        held[write - start] = held[read - at.start];
                    }
                    if let Some(docs) = docs {
                        let docs_read = docs + (read - at.start);
                        if docs_write != docs_read {
                            self.docs[docs_write] = self.docs[docs_read];
                        }
                        docs_write += 1;
                    }
                    write += 1;
                }
            }
            self.blocks[b].at = start..write;
            self.blocks[b].docs = docs.map(|_| docs_start);
        }
        self.offsets.truncate(write);
        self.columns.truncate(write);
        self.docs.truncate(docs_write);
    }

    /// [`Self::band_by`] with rows counted by their address alone.
    #[cfg(test)]
    pub(crate) fn band(
        &mut self,
        threshold: Option<Threshold>,
        counted: impl Fn(BlockAddress) -> bool,
    ) {
        self.band_by(threshold, |row, _| counted(row), |_| true);
    }

    /// One interval per live candidate whose identity is known, in admission order.
    pub(crate) fn live_offers(&self, segment_ord: SegmentOrdinal) -> Vec<Candidate<G::By>> {
        let mut out = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            for index in block.at.clone() {
                debug_assert!(
                    self.columns.estimates[index].is_finite() && self.columns.sigmas[index] >= 0.0,
                    "quantized boundary inputs: a finite estimate and a non-negative sigma (+inf \
                     is an unbounded width)"
                );
                out.extend(self.candidate(b, index, segment_ord));
            }
        }
        out
    }

    /// One interval per live candidate, in admission order, by row whatever its identity.
    pub(crate) fn live_candidates(&self, segment_ord: SegmentOrdinal) -> Vec<Candidate> {
        let mut out = Vec::new();
        for block in &self.blocks {
            for index in block.at.clone() {
                out.push(Candidate::interval(
                    RowAddress {
                        segment_ord,
                        block_address: BlockAddress::new(block.cluster as u32, self.offsets[index]),
                    },
                    self.lower(index),
                    self.columns.estimates[index],
                ));
            }
        }
        out
    }
}

// --- Traces ---

#[cfg(test)]
impl<G: RowKeys> QuantizedCandidates<G> {
    /// `(block address, position)` of every live candidate, block by block: in admission order, or
    /// by cluster id, which is row order.
    fn live(&self, row_order: bool) -> Vec<(BlockAddress, usize)> {
        let mut order: Vec<usize> = (0..self.blocks.len()).collect();
        if row_order {
            self.order_by_cluster(&mut order);
        }
        order
            .iter()
            .flat_map(|&b| {
                let block = &self.blocks[b];
                block.at.clone().map(move |index| {
                    (
                        BlockAddress::new(block.cluster as u32, self.offsets[index]),
                        index,
                    )
                })
            })
            .collect()
    }

    /// The live candidates' block addresses, in row order.
    pub(crate) fn row_addresses(&self) -> Vec<BlockAddress> {
        self.live(true).into_iter().map(|(row, _)| row).collect()
    }

    /// Synthetic arithmetic tests use the local offset as an opaque row label.
    pub(crate) fn row_labels(&self) -> Vec<usize> {
        self.row_addresses()
            .into_iter()
            .map(|address| address.row as usize)
            .collect()
    }
    pub(crate) fn column_labels(&self, order: bool) -> Vec<(usize, [u32; 4])> {
        self.column_trace(order)
            .into_iter()
            .map(|(address, value)| (address.row as usize, value))
            .collect()
    }
    /// The live candidates' doc ids, in row order, for the blocks admitted with them.
    pub(crate) fn doc_ids(&self) -> Vec<DocId> {
        let mut order = Vec::new();
        self.order_by_cluster(&mut order);
        order
            .iter()
            .filter_map(|&b| {
                let block = &self.blocks[b];
                block
                    .docs
                    .map(|start| &self.docs[start..start + block.at.len()])
            })
            .flatten()
            .copied()
            .collect()
    }

    /// `(row, estimate bits)` of every live candidate, in admission or row order.
    pub(crate) fn estimate_trace(&self, row_order: bool) -> Vec<(BlockAddress, u32)> {
        self.live(row_order)
            .into_iter()
            .map(|(row, index)| (row, self.columns.estimates[index].to_bits()))
            .collect()
    }

    /// `(row, [raw prefix, base, estimate, sigma] bits)` of every live candidate, in admission or
    /// row order.
    pub(crate) fn column_trace(&self, row_order: bool) -> Vec<(BlockAddress, [u32; 4])> {
        let columns = &self.columns;
        self.live(row_order)
            .into_iter()
            .map(|(row, index)| {
                let bits = [
                    columns.raw_prefixes[index],
                    columns.bases[index],
                    columns.estimates[index],
                    columns.sigmas[index],
                ];
                (row, bits.map(f32::to_bits))
            })
            .collect()
    }

    /// Opens an empty test block whose offsets are global rows. Its cluster id is its index, so
    /// cluster order is admission order.
    fn open_test_block(&mut self) {
        let start = self.offsets.len();
        self.blocks.push(AdmittedCluster {
            cluster: self.blocks.len(),
            rows: 0..0,
            centroid: Similarity::new(0.0),
            at: start..start,
            docs: Some(self.docs.len()),
        });
    }

    /// Appends `row` with `doc`, `estimate` and `sigma` to the last test block.
    fn push_test_row(&mut self, row: usize, doc: DocId, estimate: f32, sigma: f32) {
        self.offsets.push(row as u32);
        self.docs.push(doc);
        let columns = &mut self.columns;
        columns.bases.push(0.0);
        columns.raw_prefixes.push(estimate);
        columns.estimates.push(estimate);
        columns.sigmas.push(sigma);
        columns.residual_norm_squared.push(1.0);
        columns.gammas.push(1.0);
        columns.sign_query_error_terms.push(0.0);
        columns
            .arithmetic_variances
            .push(ArithmeticError::default());
        if let Some(block) = self.blocks.last_mut() {
            block.at.end += 1;
        }
    }
}

// --- Test harness ---

/// The address of `row` in the harness's segment.
#[cfg(test)]
fn test_row(row: BlockAddress) -> RowAddress {
    RowAddress {
        segment_ord: 0,
        block_address: row,
    }
}

/// Drives candidate admission, the bound and boundaries without a segment.
#[cfg(test)]
pub(crate) struct BoundaryHarness {
    pub(crate) candidates: QuantizedCandidates,
    bound: Option<PruningBound>,
    /// Whether the last block is a cluster `begin_cluster` opened and `finish_cluster` has not
    /// closed yet.
    cluster_open: bool,
    /// Whether the last block takes more rows: an open cluster, or rows pushed outside one.
    block_open: bool,
}

#[cfg(test)]
impl BoundaryHarness {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            candidates: QuantizedCandidates::with_capacity(capacity),
            bound: None,
            cluster_open: false,
            block_open: false,
        }
    }

    fn bound(&mut self, k: usize) -> &mut PruningBound {
        let bound = self.bound.get_or_insert_with(|| {
            PruningBound::new(k, Arc::new(AtomicSharedThreshold::default()))
        });
        assert_eq!(bound.k(), k, "one k per harness");
        bound
    }

    pub(crate) fn begin_cluster(&mut self, k: usize) {
        assert!(!self.cluster_open);
        self.bound(k);
        self.candidates.open_test_block();
        self.cluster_open = true;
        self.block_open = true;
    }

    /// Appends a row with `estimate` and `sigma` to the current cluster.
    pub(crate) fn push(&mut self, row: usize, doc: DocId, estimate: f32, sigma: f32) {
        if !self.block_open {
            self.candidates.open_test_block();
            self.block_open = true;
        }
        self.candidates.push_test_row(row, doc, estimate, sigma);
    }

    /// Records an exactly scored row in the bound.
    pub(crate) fn push_exact(&mut self, address: RowAddress, score: f32, k: usize) {
        self.bound(k).offer([Candidate::exact(address, score)]);
    }

    pub(crate) fn finish_cluster(&mut self, kappa: f32) {
        assert!(self.cluster_open, "begin_cluster first");
        self.cluster_open = false;
        self.block_open = false;
        self.candidates.kappa = kappa;
        let at = self
            .candidates
            .blocks
            .last()
            .map_or(0..0, |block| block.at.clone());
        let bound = self
            .bound
            .as_mut()
            .expect("begin_cluster creates the bound");
        bound.offer(self.candidates.entries(at, 0));
    }

    pub(crate) fn own_lower(&mut self, k: usize) -> Option<Threshold> {
        self.bound(k)
            .kth_lower()
            .map(|kth| Threshold(LowerEndpoint(kth)))
    }

    /// `None` for a `k` above the harness's: the running top-k holds fewer than `k` entries.
    pub(crate) fn own_estimate(&mut self, k: usize) -> Option<f32> {
        let bound = self.bound.as_ref()?;
        if k > bound.k() {
            return None;
        }
        self.bound(k).kth_estimate()
    }

    /// The threshold the next boundary would apply, leaving the running top-k intact.
    pub(crate) fn boundary_lower(&mut self, k: usize, kappa: f32) -> Option<Threshold> {
        let mut bound = self.bound(k).clone();
        self.candidates.kappa = kappa;
        bound.offer(self.candidates.live_candidates(0));
        bound
            .shared_threshold()
            .map(|score| Threshold(LowerEndpoint(score)))
    }

    pub(crate) fn band(&mut self, k: usize, kappa: f32) {
        self.candidates.kappa = kappa;
        self.block_open = false;
        let bound = self.bound.get_or_insert_with(|| {
            PruningBound::new(k, Arc::new(AtomicSharedThreshold::default()))
        });
        bound.offer(self.candidates.live_candidates(0));
        let kth = bound.shared_threshold();
        self.candidates.band_by(
            kth.map(|score| Threshold(LowerEndpoint(score))),
            |row, by| kth.is_some_and(|kth| bound.counts(test_row(row), by, kth)),
            |_| true,
        );
    }

    /// The bound's shared-slot pruning threshold.
    pub(crate) fn slot_threshold(&mut self, k: usize) -> Option<f32> {
        self.bound(k).shared_threshold()
    }

    /// Opens an empty block that takes the next rows pushed, outside any cluster.
    pub(crate) fn open_block(&mut self) {
        assert!(!self.cluster_open);
        self.candidates.open_test_block();
        self.block_open = true;
    }

    /// Each block's live candidate count, in admission order.
    pub(crate) fn block_lens(&self) -> Vec<usize> {
        self.candidates
            .blocks
            .iter()
            .map(|block| block.at.len())
            .collect()
    }

    /// Rechecks block `b` against `threshold`; returns the rows dropped.
    pub(crate) fn recheck(&mut self, b: usize, threshold: f32) -> usize {
        self.block_open = false;
        let bound = self.bound.as_ref();
        self.candidates
            .recheck(b, Threshold(LowerEndpoint(threshold)), |row, by| {
                bound.is_some_and(|bound| bound.counts(test_row(row), by, threshold))
            })
    }
}
