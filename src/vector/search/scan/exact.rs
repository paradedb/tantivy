//! Exact scoring: full-precision reads of a cluster's selected rows, scored into the pruning bound
//! and the result heap.

use columnar::Column;
use common::OwnedBytes;

use crate::collector::sort_key::{Comparator, NaturalComparator};
use crate::collector::{SegmentSortKeyComputer, TopNComputer};
use crate::vector::maxsim::GroupWinners;
use crate::vector::search::cluster_source::ClusterRows;
use crate::vector::search::prepared::VectorQuery;
use crate::vector::search::scan::bound::{Candidate, PruningBound};
use crate::vector::search::scan::heap::{tie_break_key, TieBreakHeap, TieBreakHits};
use crate::vector::search::scan::histogram::Fold;
use crate::vector::storage::quantized::ReadScratch;
use crate::vector::storage::reader::{VectorIndexReader, VectorRowBatch};
use crate::vector::telemetry::enter_vector_stage;
use crate::vector::write::RowAddress;
use crate::vector::{BlockAddress, VectorElement, VectorStage};
use crate::{DocAddress, DocId, SegmentOrdinal};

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

/// Scores rows exactly into the pruning bound and the result heap; the only way rows reach the
/// heap.
pub(super) struct ExactScorer<'a, T, K, C>
where
    T: VectorElement,
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
{
    reader: &'a VectorIndexReader,
    query: &'a VectorQuery<T>,
    topn: TieBreakHeap<K, C>,
    maxsim: Option<GroupWinners>,
    tie_break: &'a mut K,
    segment_ord: SegmentOrdinal,
    /// A cluster's DocIds column, read when its selected rows carry no doc ids.
    cluster_docs: Vec<DocId>,
    /// DocIds columns kept from a pass that scores part of a cluster, for the later pass over its
    /// other rows; taken by that pass, so each cluster's column is read from storage once.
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

impl<'a, T, K, C> ExactScorer<'a, T, K, C>
where
    T: VectorElement,
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
{
    pub(super) fn new(
        reader: &'a VectorIndexReader,
        query: &'a VectorQuery<T>,
        top_n: usize,
        segment_ord: SegmentOrdinal,
        tie_break: &'a mut K,
        tie_comparator: C,
        groups: Option<Column<u64>>,
    ) -> Self {
        Self {
            reader,
            query,
            topn: TopNComputer::new_with_comparator(
                if groups.is_some() { 0 } else { top_n },
                (NaturalComparator, tie_comparator),
            ),
            maxsim: groups.map(|keys| GroupWinners::new(keys, top_n)),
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

    pub(super) fn group_count(&self) -> Option<usize> {
        self.maxsim.as_ref().map(GroupWinners::len)
    }

    /// Loads `cluster`'s DocIds column into `cluster_docs`: the copy an earlier pass kept, or a
    /// storage read, kept in turn while [`ExactScorer::keep_doc_ids`] is on.
    fn load_cluster_docs(&mut self, cluster: usize) -> crate::Result<()> {
        if let Some(at) = self.kept_docs.iter().position(|(kept, _)| *kept == cluster) {
            self.cluster_docs = self.kept_docs.swap_remove(at).1;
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
    /// `offer`ed to the bound (which CASes the shared slot).
    pub(super) fn score(
        &mut self,
        selected: &ClusterRows<'_>,
        scratch: &mut ReadScratch,
        bound: &mut PruningBound,
        mut fold: Option<Fold<'_>>,
    ) -> crate::Result<usize> {
        self.score_rows(selected, scratch, bound, &mut fold)
    }

    pub(super) fn score_candidates(
        &mut self,
        candidates: &[(DocId, BlockAddress)],
        scratch: &mut ReadScratch,
        bound: &mut PruningBound,
    ) -> crate::Result<usize> {
        if candidates.is_empty() {
            return Ok(0);
        }
        self.selected_docs.clear();
        self.selected_docs
            .extend(candidates.iter().map(|&(doc, _)| doc));
        let rows = {
            let _fetch = enter_vector_stage(VectorStage::ExactFetch);
            self.reader.read_exact_docs(&self.selected_docs, scratch)?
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
        Ok(candidates.len())
    }

    /// Scores the exact phase's survivors in `selected`, as [`ExactScorer::score`] does.
    pub(super) fn score_survivors(
        &mut self,
        selected: &ClusterRows<'_>,
        scratch: &mut ReadScratch,
        bound: &mut PruningBound,
    ) -> crate::Result<usize> {
        #[cfg(test)]
        self.exact_phase_rows.extend(
            selected
                .local_rows()
                .map(|row| BlockAddress::new(selected.cluster as u32, row as u32)),
        );
        self.score(selected, scratch, bound, None)
    }

    /// Reads `selected`'s rows in `ExactFetch` and scores them in `ExactScore`.
    fn score_rows(
        &mut self,
        selected: &ClusterRows<'_>,
        scratch: &mut ReadScratch,
        bound: &mut PruningBound,
        fold: &mut Option<Fold<'_>>,
    ) -> crate::Result<usize> {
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
        Ok(scored)
    }

    /// Scores one row into `bound`, `fold` and, when it can enter the top k, the heap.
    ///
    /// `doc` is the row's document when the read resolved it; otherwise `position` indexes the
    /// selection's doc ids and `offset` the cluster's DocIds column, read once per selection on
    /// first use. The bound is keyed by [`RowAddress`] so doc lookup stays deferred until the score
    /// can enter the result heap.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn offer(
        &mut self,
        selected: &ClusterRows<'_>,
        bound: &mut PruningBound,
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
        bound.offer([Candidate::exact(address, score)]);
        if let Some(fold) = fold {
            fold.score(score);
        }
        // Rows that cannot enter the top k skip the tie-break and the doc id lookup. A row the
        // shared threshold counts is kept, even when it scores below that threshold.
        if bound.excludes_exact(address, score)
            || self
                .topn
                .threshold
                .as_ref()
                .is_some_and(|((threshold, _), _)| score < *threshold)
        {
            return Ok(());
        }
        let doc = match (doc, selected.docs) {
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
        };
        if let Some(maxsim) = &mut self.maxsim {
            bound.publish_threshold(maxsim.offer(doc, score));
        } else if let Some(key) = tie_break_key(&self.topn, &mut *self.tie_break, score, doc) {
            self.topn.push_unordered(key, doc);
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

    /// The heap's hits, best first, tagged with `segment_ord`.
    pub(super) fn into_hits(self, segment_ord: SegmentOrdinal) -> TieBreakHits<K> {
        if let Some(maxsim) = self.maxsim {
            return maxsim
                .hits()
                .map(|(score, doc)| {
                    let key = self.tie_break.segment_sort_key(doc, score);
                    ((score, key), DocAddress::new(segment_ord, doc))
                })
                .collect();
        }
        self.topn
            .into_sorted_vec()
            .into_iter()
            .map(|candidate| {
                (
                    candidate.sort_key,
                    DocAddress::new(segment_ord, candidate.doc),
                )
            })
            .collect()
    }
}
