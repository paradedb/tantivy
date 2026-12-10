//! Exact scoring: full-precision reads of a cluster's selected rows, scored into the pruning bound
//! and the result heap.

use common::OwnedBytes;

use crate::collector::sort_key::{Comparator, NaturalComparator};
use crate::collector::{SegmentSortKeyComputer, TopNComputer};
use crate::vector::search::cluster_source::ClusterRows;
use crate::vector::search::prepared::VectorQuery;
use crate::vector::search::scan::bound::{Bound, Candidate, GroupKey, PruningBound};
use crate::vector::search::scan::heap::{tie_break_key, GroupHits, TieBreakHeap, TieBreakHits};
use crate::vector::search::scan::histogram::Fold;
use crate::vector::search::scan::keys::RowKeys;
use crate::vector::storage::quantized::ReadScratch;
use crate::vector::storage::reader::{VectorIndexReader, VectorRowBatch};
use crate::vector::telemetry::enter_vector_stage;
use crate::vector::write::RowAddress;
use crate::vector::{BlockAddress, VectorElement, VectorStage};
use crate::{DocAddress, DocId, SegmentOrdinal};

/// What scoring one selection offers into: the selection, its rows' identities when in hand, the
/// bound, the key reader and the fold, and whether the cluster's DocIds column is loaded.
pub(super) struct OfferScope<'s, 'r, 'f, G: RowKeys> {
    selected: &'s ClusterRows<'r>,
    known: Option<&'s [G::By]>,
    bound: &'s mut PruningBound<G::By>,
    keys: &'s mut G,
    fold: &'s mut Option<Fold<'f>>,
    column_read: bool,
}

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

/// The hits an exact scorer keeps: the best rows, or the best row of each of the best groups.
enum Hits<K: SegmentSortKeyComputer, C: Comparator<K::SegmentSortKey>> {
    Rows(TieBreakHeap<K, C>),
    Groups(GroupHits<K, C>),
}

impl<K, C> Hits<K, C>
where
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
{
    /// Whether a row scoring `score` cannot place.
    #[inline]
    fn excludes(&self, score: f32) -> bool {
        match self {
            Hits::Rows(topn) => topn
                .threshold
                .as_ref()
                .is_some_and(|((threshold, _), _)| score < *threshold),
            Hits::Groups(groups) => groups.excludes(score),
        }
    }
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
    hits: Hits<K, C>,
    tie_break: &'a mut K,
    segment_ord: SegmentOrdinal,
    /// A cluster's DocIds column, read when its selected rows carry no doc ids.
    cluster_docs: Vec<DocId>,
    /// DocIds columns kept from a pass that scores part of a cluster, for the later pass over its
    /// other rows; taken by that pass, so each cluster's column is read from storage once.
    kept_docs: Vec<(usize, Vec<DocId>)>,
    /// Whether a column read now is kept for a later pass over the same cluster.
    keep_docs: bool,
    /// Whether shortlisted rows were offered to the bound at admission, so their exact offer is a
    /// re-offer rather than their first.
    pub(super) shortlist_admitted: bool,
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
    /// A scorer keeping the `top_n` best rows, or with `grouped` the best row of each of the
    /// `top_n` best groups.
    pub(super) fn new(
        reader: &'a VectorIndexReader,
        query: &'a VectorQuery<T>,
        top_n: usize,
        grouped: bool,
        segment_ord: SegmentOrdinal,
        tie_break: &'a mut K,
        tie_comparator: C,
    ) -> Self {
        Self {
            reader,
            query,
            hits: if grouped {
                Hits::Groups(GroupHits::new(top_n, tie_comparator))
            } else {
                Hits::Rows(TopNComputer::new_with_comparator(
                    top_n,
                    (NaturalComparator, tie_comparator),
                ))
            },
            tie_break,
            segment_ord,
            cluster_docs: Vec::new(),
            kept_docs: Vec::new(),
            keep_docs: false,
            shortlist_admitted: true,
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
    ///
    /// `known` holds the selected rows' slot identities when they are in hand, aligned with the
    /// selection; a row without one has its key read only when its score can change the bound or
    /// place in the heap.
    pub(super) fn score<G: RowKeys>(
        &mut self,
        selected: &ClusterRows<'_>,
        known: Option<&[G::By]>,
        scratch: &mut ReadScratch,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
        mut fold: Option<Fold<'_>>,
    ) -> crate::Result<usize> {
        let mut scope = OfferScope {
            selected,
            known,
            bound,
            keys,
            fold: &mut fold,
            column_read: false,
        };
        self.score_rows(&mut scope, scratch)
    }

    /// Scores `candidates`, each a row with its document, into `bound` and the heap.
    pub(super) fn score_candidates<G: RowKeys>(
        &mut self,
        candidates: &[(DocId, BlockAddress)],
        scratch: &mut ReadScratch,
        bound: &mut PruningBound<G::By>,
        keys: &mut G,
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
            let mut scope = OfferScope {
                selected: &selected,
                known: None,
                bound: &mut *bound,
                keys: &mut *keys,
                fold: &mut None,
                column_read: false,
            };
            self.offer(&mut scope, 0, 0, row, bytes, Some(doc))?;
        }
        Ok(candidates.len())
    }

    /// Scores the exact phase's survivors in `selected`, as [`ExactScorer::score`] does.
    pub(super) fn score_survivors<G: RowKeys>(
        &mut self,
        selected: &ClusterRows<'_>,
        known: Option<&[G::By]>,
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
        self.score(selected, known, scratch, bound, keys, None)
    }

    /// Reads the scope's rows in `ExactFetch` and scores them in `ExactScore`.
    fn score_rows<G: RowKeys>(
        &mut self,
        scope: &mut OfferScope<'_, '_, '_, G>,
        scratch: &mut ReadScratch,
    ) -> crate::Result<usize> {
        let selected = scope.selected;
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
                        scope,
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
                        scope,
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
                        scope,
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

    /// Scores one row into the scope's bound and fold and, when it can place, the heap.
    ///
    /// `doc` is the row's document when the read resolved it; otherwise `position` indexes the
    /// selection's doc ids and `offset` the cluster's DocIds column, read once per selection on
    /// first use. The bound is keyed by slot identity, so the doc lookup stays deferred until the
    /// identity or the heap needs it: a row whose identity is not in hand is offered only when it
    /// passes the bound's reject, and is then never stored, so the threshold alone excludes it.
    #[inline]
    fn offer<G: RowKeys>(
        &mut self,
        scope: &mut OfferScope<'_, '_, '_, G>,
        position: usize,
        offset: usize,
        local_row: usize,
        bytes: &[u8],
        mut doc: Option<DocId>,
    ) -> crate::Result<()> {
        let score = self.query.score_row(bytes).score();
        #[cfg(test)]
        self.exact_scores.push(score);
        let address = RowAddress {
            segment_ord: self.segment_ord,
            block_address: BlockAddress::new(scope.selected.cluster as u32, local_row as u32),
        };
        let mut by = G::without_doc().or_else(|| scope.known.map(|known| known[position]));
        if by.is_none() && !scope.bound.rejects(score) {
            let row_doc = self.resolve_doc(scope, position, offset, &mut doc)?;
            by = Some(scope.keys.of_doc(row_doc)?);
        }
        if let Some(by) = by {
            let candidate = Candidate {
                address,
                bound: Bound::Exact(score),
                by,
            };
            // Rows with an identity in hand come from the shortlist.
            if scope.known.is_some() && self.shortlist_admitted {
                scope.bound.offer([candidate]);
            } else {
                scope.bound.admit([candidate]);
            }
        }
        if let Some(fold) = scope.fold.as_mut() {
            fold.score(score);
        }
        // Rows that cannot place skip the tie-break and the doc id lookup. A row the shared
        // threshold counts is kept, even when it scores below that threshold.
        let excluded = match by {
            Some(by) => scope.bound.excludes_exact(address, by, score),
            None => scope
                .bound
                .shared_threshold()
                .is_some_and(|kth| score < kth),
        };
        if excluded || self.hits.excludes(score) {
            return Ok(());
        }
        let doc = self.resolve_doc(scope, position, offset, &mut doc)?;
        match &mut self.hits {
            Hits::Rows(topn) => {
                if let Some(key) = tie_break_key(topn, &mut *self.tie_break, score, doc) {
                    topn.push_unordered(key, doc);
                }
            }
            Hits::Groups(groups) => {
                let by = match by {
                    Some(by) => by,
                    None => scope.keys.of_doc(doc)?,
                };
                groups.push(G::group(by), &mut *self.tie_break, score, doc);
            }
        }
        Ok(())
    }

    /// The document of the row at `position` of the selection, `offset` in its cluster: `doc` when
    /// resolved, else from the selection's doc ids or the cluster's DocIds column, which is read
    /// once per selection. Stores the answer in `doc`.
    #[inline]
    fn resolve_doc<G: RowKeys>(
        &mut self,
        scope: &mut OfferScope<'_, '_, '_, G>,
        position: usize,
        offset: usize,
        doc: &mut Option<DocId>,
    ) -> crate::Result<DocId> {
        if let Some(doc) = *doc {
            return Ok(doc);
        }
        let resolved = match scope.selected.docs {
            Some(docs) => docs[position],
            None => {
                if !scope.column_read {
                    let _fetch = enter_vector_stage(VectorStage::ExactFetch);
                    self.load_cluster_docs(scope.selected.cluster)?;
                    scope.column_read = true;
                }
                self.cluster_docs[offset]
            }
        };
        *doc = Some(resolved);
        Ok(resolved)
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

    /// The heap's hits, best first, tagged with `segment_ord`, and each hit's group when the
    /// scorer keeps one hit per group.
    pub(super) fn into_hits(self, segment_ord: SegmentOrdinal) -> (TieBreakHits<K>, Vec<GroupKey>) {
        match self.hits {
            Hits::Rows(topn) => (
                topn.into_sorted_vec()
                    .into_iter()
                    .map(|candidate| {
                        (
                            candidate.sort_key,
                            DocAddress::new(segment_ord, candidate.doc),
                        )
                    })
                    .collect(),
                Vec::new(),
            ),
            Hits::Groups(groups) => groups
                .into_sorted_vec()
                .into_iter()
                .map(|(group, hit)| ((hit.sort_key, DocAddress::new(segment_ord, hit.doc)), group))
                .unzip(),
        }
    }

    /// Groups held in the heap; zero when it keeps rows.
    pub(super) fn groups(&self) -> usize {
        match &self.hits {
            Hits::Rows(_) => 0,
            Hits::Groups(groups) => groups.len(),
        }
    }
}
