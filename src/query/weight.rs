use std::cmp::Ordering;

use super::scorer::{BasicPruningScorer, PruningScorer, UnpositionedScorer};
use super::Scorer;
use crate::docset::{SeekDangerResult, COLLECT_BLOCK_BUFFER_LEN};
use crate::index::SegmentReader;
use crate::query::Explanation;
use crate::schema::Schema;
use crate::{DocId, DocSet, Score, TERMINATED};

/// Iterates through all of the documents and scores matched by the DocSet
/// `DocSet`.
pub(crate) fn for_each_scorer<TScorer: Scorer + ?Sized>(
    scorer: &mut TScorer,
    callback: &mut dyn FnMut(DocId, Score),
) {
    let mut doc = scorer.doc();
    while doc != TERMINATED {
        callback(doc, scorer.score());
        doc = scorer.advance();
    }
}

/// Iterates through all of the documents matched by the DocSet
/// `DocSet`.
#[inline]
pub(crate) fn for_each_docset_buffered<T: DocSet + ?Sized>(
    docset: &mut T,
    buffer: &mut [DocId; COLLECT_BLOCK_BUFFER_LEN],
    mut callback: impl FnMut(&[DocId]),
) {
    loop {
        let num_items = docset.fill_buffer(buffer);
        callback(&buffer[..num_items]);
        if num_items != buffer.len() {
            break;
        }
    }
}

pub(crate) fn for_each_docset_batch<T: DocSet + ?Sized>(
    docset: &mut T,
    callback: &mut dyn FnMut(crate::DocSetBatch<'_>),
) {
    if docset.has_fast_bitset() {
        while docset.doc() < TERMINATED {
            let base = docset.doc() / crate::BLOCK_WINDOW * crate::BLOCK_WINDOW;
            let mut mask = [common::TinySet::EMPTY; crate::BLOCK_NUM_TINYBITSETS];
            docset.fill_bitset_block(base, &mut mask);
            callback(crate::DocSetBatch::Bitmap(base, &mask));
        }
    } else {
        let mut buffer = [0; COLLECT_BLOCK_BUFFER_LEN];
        for_each_docset_buffered(docset, &mut buffer, |docs| {
            callback(crate::DocSetBatch::Docs(docs))
        });
    }
}

/// Iterates through all of the `(doc, score)` produced by a pruning scorer.
///
/// `callback` returns the new threshold after each call, which is fed back into
/// the scorer via [`PruningScorer::set_threshold`] so it can keep pruning.
pub(crate) fn for_each_pruning_scorer<TScorer: PruningScorer + ?Sized>(
    scorer: &mut TScorer,
    callback: &mut dyn FnMut(DocId, Score) -> Score,
) {
    let mut doc = scorer.doc();
    while doc != TERMINATED {
        let new_threshold = callback(doc, scorer.score());
        scorer.set_threshold(new_threshold);
        doc = scorer.advance();
    }
}

/// Context passed to [`Weight::scorer_for_candidates_unpositioned`] describing how the caller
/// expects to probe the returned scorer.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum CandidateHint {
    /// Caller expects to probe roughly `count` candidates (for example a vector shortlist or an
    /// exhaustive conjunction with a selective driver).
    Estimated(u32),
    /// Caller will dynamically prune candidates by score (Block-WAND / Block-MaxScore) before
    /// probing; actual probe count is unknown upfront and often much smaller than `upper_bound`.
    Pruned { upper_bound: u32 },
}

impl CandidateHint {
    /// Returns the estimated or upper-bound candidate count, clamped to at least `1`.
    #[inline]
    pub const fn upper_bound(self) -> u32 {
        match self {
            CandidateHint::Estimated(n) | CandidateHint::Pruned { upper_bound: n } => {
                if n == 0 {
                    1
                } else {
                    n
                }
            }
        }
    }
}

/// A Weight is the specialization of a `Query`
/// for a given set of segments.
///
/// See [`Query`](crate::query::Query).
pub trait Weight: Send + Sync + 'static {
    /// Whether evaluating this filter reads fast-field values rather than only postings.
    fn uses_fast_fields(&self) -> bool {
        false
    }

    /// Passes the name of each fast field its scorers open to `visit`, for a caller that opens
    /// them ahead for many segments at once. Naming too few or too many costs time, never results:
    /// a JSON path is named without the type its scorers read, and an exists filter names a JSON
    /// field without its paths. Default: names none.
    fn fast_field_names(&self, _schema: &Schema, _visit: &mut dyn FnMut(&str)) {}

    /// Returns the scorer for the given segment.
    ///
    /// `boost` is a multiplier to apply to the score.
    ///
    /// See [`Query`](crate::query::Query).
    fn scorer(&self, reader: &SegmentReader, boost: Score) -> crate::Result<Box<dyn Scorer>>;

    /// !!!Dragons ahead!!!
    /// Returns a scorer initialized around `target` for use in an intersection.
    ///
    /// # Warning
    ///
    /// The result and the state of the returned scorer follow the semantics of
    /// [`DocSet::seek_danger`]. When this method returns
    /// [`SeekDangerResult::SeekLowerBound`], the scorer may be in an invalid state and must only
    /// receive further calls to [`DocSet::seek_danger`] until one returns
    /// [`SeekDangerResult::Found`].
    ///
    /// Some scorer types require substantial CPU work to locate their first matching document.
    /// During intersection initialization, this hook lets them start near the current candidate
    /// instead.
    fn scorer_danger(
        &self,
        reader: &SegmentReader,
        target: DocId,
        boost: Score,
    ) -> crate::Result<(SeekDangerResult, Box<dyn Scorer>)> {
        let mut scorer = self.scorer(reader, boost)?;
        let scorer_doc = scorer.doc();
        let seek_danger_result = match scorer_doc.cmp(&target) {
            Ordering::Less => scorer.seek_danger(target),
            Ordering::Equal => SeekDangerResult::Found,
            Ordering::Greater => SeekDangerResult::SeekLowerBound(scorer_doc),
        };
        Ok((seek_danger_result, scorer))
    }

    /// Returns an [`UnpositionedScorer`] for the given segment when the caller will probe it
    /// against an upstream candidate set described by `candidate_hint`.
    ///
    /// Weights whose strategy selection depends on the upstream candidate count or dynamic score
    /// pruning (such as `TermSetWeight`) override this to pick candidate-probing strategies (e.g.
    /// fast-field point lookups via `seek_danger` or lazy SSTable block caching) instead of
    /// full-segment bitset construction or an eager scan to the first matching document.
    ///
    /// TODO: explore unifying `scorer_for_candidates_unpositioned` / `UnpositionedScorer` with
    /// upstream `Weight::scorer_danger` (`quickwit-oss/tantivy#3070`) when upstreaming.
    fn scorer_for_candidates_unpositioned(
        &self,
        reader: &SegmentReader,
        boost: Score,
        candidate_hint: CandidateHint,
    ) -> crate::Result<UnpositionedScorer> {
        let _ = candidate_hint;
        Ok(UnpositionedScorer::from_positioned(
            self.scorer(reader, boost)?,
        ))
    }

    /// Returns a pruning scorer for the given segment.
    ///
    /// `boost` is a multiplier to apply to the score. `init_threshold` is the
    /// initial score threshold below which documents may be pruned.
    ///
    /// The default implementation wraps [`Weight::scorer`] in a
    /// [`BasicPruningScorer`], which simply filters out `(doc, score)` pairs
    /// below the current threshold. Scorers that can prune more aggressively
    /// (e.g. BlockWAND over a union or intersection) override this.
    fn pruning_scorer(
        &self,
        reader: &SegmentReader,
        boost: Score,
        init_threshold: Score,
    ) -> crate::Result<Box<dyn PruningScorer>> {
        Ok(Box::new(BasicPruningScorer::new(
            self.scorer(reader, boost)?,
            init_threshold,
        )))
    }

    /// Returns an [`Explanation`] for the given document.
    fn explain(&self, reader: &SegmentReader, doc: DocId) -> crate::Result<Explanation>;

    /// Returns the number documents within the given [`SegmentReader`].
    fn count(&self, reader: &SegmentReader) -> crate::Result<u32> {
        let mut scorer = self.scorer(reader, 1.0)?;
        if let Some(alive_bitset) = reader.alive_bitset() {
            Ok(scorer.count(alive_bitset))
        } else {
            Ok(scorer.count_including_deleted())
        }
    }

    /// Iterates through all of the document matched by the DocSet
    /// `DocSet` and push the scored documents to the collector.
    fn for_each(
        &self,
        reader: &SegmentReader,
        callback: &mut dyn FnMut(DocId, Score),
    ) -> crate::Result<()> {
        let mut scorer = self.scorer(reader, 1.0)?;
        for_each_scorer(scorer.as_mut(), callback);
        Ok(())
    }

    /// Iterates through all of the document matched by the DocSet
    /// `DocSet` and push the scored documents to the collector.
    fn for_each_no_score(
        &self,
        reader: &SegmentReader,
        callback: &mut dyn FnMut(&[DocId]),
    ) -> crate::Result<()> {
        let mut docset = self.scorer(reader, 1.0)?;

        let mut buffer = [0u32; COLLECT_BLOCK_BUFFER_LEN];
        for_each_docset_buffered(&mut docset, &mut buffer, callback);
        Ok(())
    }

    /// Visits unscored matches, preserving membership bitmaps for capable collectors.
    fn for_each_no_score_batch(
        &self,
        reader: &SegmentReader,
        callback: &mut dyn FnMut(crate::DocSetBatch<'_>),
    ) -> crate::Result<()> {
        let mut scorer = self.scorer(reader, 1.0)?;
        for_each_docset_batch(scorer.as_mut(), callback);
        Ok(())
    }

    /// Calls `callback` with all of the `(doc, score)` for which score
    /// is exceeding a given threshold.
    ///
    /// This method is useful for the [`TopDocs`](crate::collector::TopDocs) collector.
    /// For all docsets, the blanket implementation has the benefit
    /// of prefiltering (doc, score) pairs, avoiding the
    /// virtual dispatch cost.
    ///
    /// More importantly, it makes it possible for scorers to implement
    /// important optimization (e.g. BlockWAND for union).
    fn for_each_pruning(
        &self,
        threshold: Score,
        reader: &SegmentReader,
        callback: &mut dyn FnMut(DocId, Score) -> Score,
    ) -> crate::Result<()> {
        let mut scorer = self.pruning_scorer(reader, 1.0, threshold)?;
        for_each_pruning_scorer(scorer.as_mut(), callback);
        Ok(())
    }
}
