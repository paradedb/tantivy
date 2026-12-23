//! Exact scoring: full-precision reads of a cluster's selected rows, scored into the pruning bound
//! and the result heap.

use common::OwnedBytes;

use crate::collector::sort_key::Comparator;
use crate::collector::SegmentSortKeyComputer;
use crate::vector::search::cluster_source::ClusterRows;
use crate::vector::search::prepared::VectorQuery;
use crate::vector::search::scan::bound::{Candidate, GroupKey, PruningBound};
use crate::vector::search::scan::heap::{ResultHeap, TieBreakHits};
use crate::vector::search::scan::histogram::Fold;
use crate::vector::search::scan::keys::RowKeys;
use crate::vector::storage::look_ahead::LookAhead;
use crate::vector::storage::quantized::ReadScratch;
use crate::vector::storage::reader::{VectorIndexReader, VectorRowBatch};
use crate::vector::telemetry::enter_vector_stage;
use crate::vector::write::RowAddress;
use crate::vector::{BlockAddress, VectorElement, VectorStage};
use crate::{DocId, SegmentOrdinal};

/// Full-precision rows of one cluster's selection.
enum ExactRows<'s> {
    /// A plain cluster's whole full-precision span, in one request.
    Span(OwnedBytes),
    /// A plain cluster's selected rows, through a storage-aware read plan into the scan's scratch.
    Planned(VectorRowBatch<'s>),
    /// The selected documents' rows from the document-ordered rows of a quantized field, in
    /// selection order.
    Docs(VectorRowBatch<'s>),
}

/// A row a keyed scan scored, waiting for its selection's keys to be read.
struct Scored<U> {
    score: f32,
    address: RowAddress,
    doc: DocId,
    /// The row's identity when an earlier stage read it.
    by: Option<U>,
}

/// Scores rows exactly into the pruning bound and the result heap; the only way rows reach the
/// heap.
pub(super) struct ExactScorer<'a, T, K, C, G>
where
    T: VectorElement,
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
    G: RowKeys,
{
    reader: &'a VectorIndexReader,
    query: &'a VectorQuery<T>,
    hits: G::Hits<K, C>,
    /// The rows of the selection a keyed scan is scoring, in scoring order.
    scored: Vec<Scored<G::By>>,
    /// Scratch for the `(doc, position in scored)` of the rows whose keys are read.
    key_rows: Vec<(DocId, u32)>,
    tie_break: &'a mut K,
    segment_ord: SegmentOrdinal,
    /// A cluster's DocIds column, read when its selected rows carry no doc ids.
    cluster_docs: Vec<DocId>,
    /// DocIds columns kept from a pass that hints or scores part of a cluster, for the later
    /// passes over its rows; taken by the last, so each cluster's column is read from storage
    /// once.
    kept_docs: Vec<(usize, Vec<DocId>)>,
    /// Whether a column read now is kept for a later pass over the same cluster.
    keep_docs: bool,
    /// The selected rows' doc ids picked from `cluster_docs`, for a quantized field whose rows are
    /// read by document.
    selected_docs: Vec<DocId>,
    /// Global rows scored in the exact phase, in order; the scan copies them into its trace.
    #[cfg(test)]
    pub(super) exact_phase_rows: Vec<BlockAddress>,
    /// Every score computed, in order; the scan copies them into its trace.
    #[cfg(test)]
    pub(super) exact_scores: Vec<f32>,
}

impl<'a, T, K, C, G> ExactScorer<'a, T, K, C, G>
where
    T: VectorElement,
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
    G: RowKeys,
{
    pub(super) fn new(
        reader: &'a VectorIndexReader,
        query: &'a VectorQuery<T>,
        top_n: usize,
        segment_ord: SegmentOrdinal,
        tie_break: &'a mut K,
        tie_comparator: C,
    ) -> Self {
        Self {
            reader,
            query,
            hits: G::Hits::<K, C>::new(top_n, tie_comparator),
            scored: Vec::new(),
            key_rows: Vec::new(),
            tie_break,
            segment_ord,
            cluster_docs: Vec::new(),
            kept_docs: Vec::new(),
            keep_docs: false,
            selected_docs: Vec::new(),
            #[cfg(test)]
            exact_phase_rows: Vec::new(),
            #[cfg(test)]
            exact_scores: Vec::new(),
        }
    }

    /// Keeps the DocIds columns read from now on for a later pass over the same clusters, or stops.
    pub(super) fn keep_doc_ids(&mut self, keep: bool) {
        self.keep_docs = keep;
    }

    /// Loads `cluster`'s DocIds column into `cluster_docs`: the copy an earlier pass kept, or a
    /// storage read. Either is kept while [`ExactScorer::keep_doc_ids`] is on.
    fn load_cluster_docs(&mut self, cluster: usize) -> crate::Result<()> {
        if let Some(at) = self.kept_docs.iter().position(|(kept, _)| *kept == cluster) {
            match self.keep_docs {
                true => self.cluster_docs.clone_from(&self.kept_docs[at].1),
                false => self.cluster_docs = self.kept_docs.swap_remove(at).1,
            }
            return Ok(());
        }
        self.reader.read_doc_ids(cluster, &mut self.cluster_docs)?;
        if self.keep_docs {
            self.kept_docs.push((cluster, self.cluster_docs.clone()));
        }
        Ok(())
    }

    // --- Scoring ---

    /// Scores every row `selected` selects into `bound` and the heap, reading through `scratch`;
    /// returns the rows scored. On plain storage a row without a doc id reads the cluster's DocIds
    /// column when it first needs one; on quantized storage the rows are read by document, so the
    /// column is read once, before the rows, when the selection carries no doc ids. Each exact is
    /// `offer`ed to the bound (which CASes the shared slot). `held` is each selected row's
    /// identity where an earlier stage held one.
    pub(super) fn score(
        &mut self,
        selected: &ClusterRows<'_>,
        held: Option<&[G::Held]>,
        scratch: &mut ReadScratch,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
        mut fold: Option<Fold<'_>>,
    ) -> crate::Result<usize> {
        self.score_rows(selected, held, scratch, bound, keys, &mut fold)
    }

    /// Scores `candidates`, rows of any clusters with their documents, whose identities are
    /// unread; hints the rows `ahead` of the one it reads.
    pub(super) fn score_candidates(
        &mut self,
        candidates: &[(DocId, BlockAddress)],
        scratch: &mut ReadScratch,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
        ahead: &mut LookAhead,
    ) -> crate::Result<usize> {
        if candidates.is_empty() {
            return Ok(0);
        }
        self.selected_docs.clear();
        self.selected_docs
            .extend(candidates.iter().map(|&(doc, _)| doc));
        let rows = {
            let _fetch = enter_vector_stage(VectorStage::ExactFetch);
            self.reader
                .read_exact_docs_ahead(&self.selected_docs, scratch, ahead)?
        };
        let _score = enter_vector_stage(VectorStage::ExactScore);
        for (&(doc, address), (_, bytes)) in candidates.iter().zip(rows.iter()) {
            let row = address.row as usize;
            let selected = ClusterRows {
                cluster: address.block as usize,
                rows: row..row + 1,
                offsets: None,
                docs: None,
                centroid: None,
            };
            self.offer(
                &selected,
                None,
                bound,
                &mut None,
                &mut false,
                0,
                0,
                row,
                bytes,
                Some(doc),
            )?;
        }
        self.settle(bound, keys)?;
        Ok(candidates.len())
    }

    /// Scores the exact phase's survivors in `selected`, as [`ExactScorer::score`] does.
    pub(super) fn score_survivors(
        &mut self,
        selected: &ClusterRows<'_>,
        held: Option<&[G::Held]>,
        scratch: &mut ReadScratch,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
    ) -> crate::Result<usize> {
        #[cfg(test)]
        self.exact_phase_rows.extend(
            selected
                .local_rows()
                .map(|row| BlockAddress::new(selected.cluster as u32, row as u32)),
        );
        self.score(selected, held, scratch, bound, keys, None)
    }

    /// Reads `selected`'s rows in `ExactFetch` and scores them in `ExactScore`.
    fn score_rows(
        &mut self,
        selected: &ClusterRows<'_>,
        held: Option<&[G::Held]>,
        scratch: &mut ReadScratch,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
        fold: &mut Option<Fold<'_>>,
    ) -> crate::Result<usize> {
        debug_assert!(held.is_none_or(|held| held.len() == selected.len()));
        let mut column_read = false;
        let rows = {
            let _fetch = enter_vector_stage(VectorStage::ExactFetch);
            self.read(selected, scratch)?
        };
        let _score = enter_vector_stage(VectorStage::ExactScore);

        let scored = match &rows {
            ExactRows::Span(bytes) => {
                let stride = self.reader.options().bytes_per_vector();
                for (local, row_bytes) in bytes.chunks_exact(stride).enumerate() {
                    self.offer(
                        selected,
                        held,
                        bound,
                        fold,
                        &mut column_read,
                        local,
                        local,
                        selected.rows.start + local,
                        row_bytes,
                        None,
                    )?;
                }
                bytes.len() / stride
            }
            ExactRows::Planned(planned) => {
                let mut scored = 0;
                for (position, (row, row_bytes)) in planned.iter().enumerate() {
                    self.offer(
                        selected,
                        held,
                        bound,
                        fold,
                        &mut column_read,
                        position,
                        row - selected.rows.start,
                        row,
                        row_bytes,
                        None,
                    )?;
                    scored += 1;
                }
                scored
            }
            ExactRows::Docs(batch) => {
                // Selection order: the i-th row read is the i-th selected row, whose doc id is in
                // hand.
                let mut scored = 0;
                for (position, (_, row_bytes)) in batch.iter().enumerate() {
                    let offset = match selected.offsets {
                        Some(offsets) => offsets[position] as usize,
                        None => position,
                    };
                    let doc = match selected.docs {
                        Some(docs) => docs[position],
                        None => self.selected_docs[position],
                    };
                    self.offer(
                        selected,
                        held,
                        bound,
                        fold,
                        &mut column_read,
                        position,
                        offset,
                        selected.rows.start + offset,
                        row_bytes,
                        Some(doc),
                    )?;
                    scored += 1;
                }
                scored
            }
        };
        debug_assert_eq!(scored, selected.len());
        self.settle(bound, keys)?;
        Ok(scored)
    }

    /// Scores one row into `bound`, `fold` and, when it can enter the top k, the heap. A keyed
    /// scan's row is scored into `fold` and waits for [`ExactScorer::settle`].
    ///
    /// `doc` is the row's document when the read resolved it; otherwise `position` indexes the
    /// selection's doc ids and `offset` the cluster's DocIds column, read once per selection on
    /// first use. The bound is keyed without the document so doc lookup stays deferred until the
    /// score can enter the result heap.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn offer(
        &mut self,
        selected: &ClusterRows<'_>,
        held: Option<&[G::Held]>,
        bound: &mut PruningBound<G::By>,
        fold: &mut Option<Fold<'_>>,
        column_read: &mut bool,
        position: usize,
        offset: usize,
        local_row: usize,
        bytes: &[u8],
        doc: Option<DocId>,
    ) -> crate::Result<()> {
        let score = self.query.score_row(bytes).score();
        #[cfg(test)]
        self.exact_scores.push(score);
        let address = RowAddress {
            segment_ord: self.segment_ord,
            block_address: BlockAddress::new(selected.cluster as u32, local_row as u32),
        };
        let by = G::known(held.map_or(G::UNREAD, |held| held[position]));
        let by = match by {
            Some(by) if !G::KEYED => by,
            _ => {
                if let Some(fold) = fold {
                    fold.score(score);
                }
                let doc = self.doc_of(selected, column_read, position, offset, doc)?;
                self.scored.push(Scored {
                    score,
                    address,
                    doc,
                    by,
                });
                return Ok(());
            }
        };
        bound.offer([Candidate::exact_by(address, score, by)]);
        if let Some(fold) = fold {
            fold.score(score);
        }
        // Rows that cannot enter the top k skip the tie-break and the doc id lookup. A row the
        // shared threshold counts is kept, even when it scores below that threshold.
        if bound.excludes_exact(address, by, score) || self.hits.excludes(score) {
            return Ok(());
        }
        let doc = self.doc_of(selected, column_read, position, offset, doc)?;
        let sort_key = (score, self.tie_break.segment_sort_key(doc, score));
        self.hits.add(by, sort_key, doc);
        Ok(())
    }

    /// The document of a selected row: `doc` when the read resolved it, else the selection's doc
    /// id at `position`, else the cluster's DocIds column at `offset`, read on first use.
    #[inline]
    fn doc_of(
        &mut self,
        selected: &ClusterRows<'_>,
        column_read: &mut bool,
        position: usize,
        offset: usize,
        doc: Option<DocId>,
    ) -> crate::Result<DocId> {
        Ok(match (doc, selected.docs) {
            (Some(doc), _) => doc,
            (None, Some(docs)) => docs[position],
            (None, None) => {
                if !*column_read {
                    let _fetch = enter_vector_stage(VectorStage::ExactFetch);
                    self.load_cluster_docs(selected.cluster)?;
                    *column_read = true;
                }
                self.cluster_docs[offset]
            }
        })
    }

    /// Offers the rows a keyed scan scored since the last call. The key of each row whose
    /// identity is unread and whose score `bound` would not turn away is read, in ascending doc
    /// order; every row with an identity then goes to `bound` and, when it can enter the top k,
    /// the heap, in scoring order. A row turned away unread is never offered.
    fn settle(&mut self, bound: &mut PruningBound<G::By>, keys: &mut G) -> crate::Result<()> {
        if self.scored.is_empty() {
            return Ok(());
        }
        self.key_rows.clear();
        self.key_rows.extend(
            self.scored
                .iter()
                .enumerate()
                .filter(|(_, row)| row.by.is_none() && !bound.rejects(row.score))
                .map(|(position, row)| (row.doc, position as u32)),
        );
        let scored = &mut self.scored;
        keys.read_sorted(&mut self.key_rows, |position, by| {
            scored[position as usize].by = Some(by)
        })?;
        for row in self.scored.drain(..) {
            let Some(by) = row.by.filter(|&by| keys.accepts(by)) else {
                continue;
            };
            bound.offer([Candidate::exact_by(row.address, row.score, by)]);
            if bound.excludes_exact(row.address, by, row.score) || self.hits.excludes(row.score) {
                continue;
            }
            let sort_key = (
                row.score,
                self.tie_break.segment_sort_key(row.doc, row.score),
            );
            self.hits.add(by, sort_key, row.doc);
        }
        Ok(())
    }

    // --- Reads ---

    /// Reads the selected full-precision rows: on plain storage the cluster's span, or the rows
    /// planned into `scratch`; on quantized storage the selected documents' rows from the
    /// document-ordered entry, reading the cluster's DocIds column first when the selection
    /// carries no doc ids.
    fn read<'s>(
        &mut self,
        selected: &ClusterRows<'_>,
        scratch: &'s mut ReadScratch,
    ) -> crate::Result<ExactRows<'s>> {
        if self.reader.has_exact_rows() {
            let docs = match selected.docs {
                Some(docs) => docs,
                None => {
                    self.load_cluster_docs(selected.cluster)?;
                    self.selected_docs.clear();
                    match selected.offsets {
                        Some(offsets) => self.selected_docs.extend(
                            offsets
                                .iter()
                                .map(|&offset| self.cluster_docs[offset as usize]),
                        ),
                        None => self.selected_docs.extend_from_slice(&self.cluster_docs),
                    }
                    &self.selected_docs
                }
            };
            return Ok(ExactRows::Docs(self.reader.read_exact_docs(docs, scratch)?));
        }
        Ok(match selected.offsets {
            None => ExactRows::Span(self.reader.read_cluster_rows(selected.cluster)?),
            Some(_) => {
                scratch.rows.clear();
                scratch.rows.extend(selected.local_rows());
                ExactRows::Planned(
                    self.reader
                        .read_vector_rows_in_cluster(selected.cluster, scratch)?,
                )
            }
        })
    }

    /// Reads `cluster`'s DocIds column, unless a pass kept it already, and keeps it for the pass
    /// that scores the cluster, so the rows of its documents can be hinted before that pass.
    /// Returns whether it read the column: [`Self::prefetch`] hints the rows of one kept before.
    pub(super) fn keep_cluster_docs(&mut self, cluster: usize) -> crate::Result<bool> {
        if self.kept_docs.iter().any(|(kept, _)| *kept == cluster) {
            return Ok(false);
        }
        let mut column = Vec::new();
        self.reader.read_doc_ids(cluster, &mut column)?;
        self.kept_docs.push((cluster, column));
        Ok(true)
    }

    /// Drops the DocIds columns kept for later passes.
    pub(super) fn drop_kept_docs(&mut self) {
        self.kept_docs.clear();
    }

    /// Hints what [`ExactScorer::score`] reads for `selected` on quantized storage: its documents'
    /// rows, or the cluster's DocIds while the documents are not in hand. Returns whether storage
    /// started any I/O.
    pub(super) fn prefetch(&self, selected: &ClusterRows<'_>, scratch: &mut ReadScratch) -> bool {
        if let Some(docs) = selected.docs {
            return self.reader.prefetch_exact_docs(docs, scratch);
        }
        let kept = self
            .kept_docs
            .iter()
            .find(|(cluster, _)| *cluster == selected.cluster);
        let Some((_, column)) = kept else {
            return self.reader.prefetch_cluster(selected.cluster, true, false);
        };
        let docs: Vec<_> = selected.local_rows().map(|row| column[row]).collect();
        self.reader.prefetch_exact_docs(&docs, scratch)
    }

    /// The heap's hits, best first, tagged with `segment_ord`, with each hit's key under a keyed
    /// scan.
    pub(super) fn into_hits(self, segment_ord: SegmentOrdinal) -> (TieBreakHits<K>, Vec<GroupKey>) {
        self.hits.into_hits(segment_ord)
    }
}
