//! Vector filter selection and match collection at each search stage.

use std::sync::Arc;

use common::{BitSet, TinySet};
use itertools::Either;

use crate::collector::RejectedDocCursor;
use crate::docset::{fill_all_candidates_mask, COLLECT_BLOCK_BUFFER_LEN};
use crate::fastfield::AliveBitSet;
use crate::query::{
    for_each_docset_buffered, AllScorer, CandidateHint, ExcludedDocSet, ExclusionSet,
    UnpositionedScorer, Weight,
};
use crate::schema::Field;
use crate::vector::params::Prefetch;
use crate::vector::storage::look_ahead::LookAhead;
use crate::vector::storage::reader::VectorIndexReader;
use crate::vector::telemetry::enter_vector_stage;
use crate::vector::{BlockAddress, Candidate, VectorSegment, VectorStage};
use crate::{DocId, Result, SegmentReader, TantivyError, TERMINATED};

/// Minimum estimated matches for deferring a fast-field filter. Keep the strategy independent
/// of the probe ceiling so increasing recall does not switch access paths mid-sweep.
pub const MIN_POST_FILTER_MATCHES: usize = 50_000;

/// Minimum estimated matches for shortlist filtering.
pub const MIN_SHORTLIST_FILTER_MATCHES: usize = 250_000;

const SHORTLIST_FILTER_BATCH_HEADROOM: usize = 2;
pub(crate) const MAX_SHORTLIST_FILTER_BATCH_SIZE: usize = 64;

/// Query-wide filter evaluation, selected before worker assignment.
///
/// Pre and Post before quantized scoring preserve the existing router bypass: a segment with few
/// enough matches can look up their vectors directly. Its per-segment `router_bypass_max_matches`
/// comes from `LocatedPath`, independently of the query-wide [`MIN_POST_FILTER_MATCHES`] threshold.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum VectorFilterStrategy {
    /// Materialize the matches before vector search.
    Pre { uses_fast_fields: bool },
    /// Filter candidates after routing, before quantized scoring or on the approximate shortlist.
    Post {
        estimated_selectivity: f64,
        stage: PostFilterStage,
    },
}

/// When post-filtering checks candidates relative to quantized vector scoring.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum PostFilterStage {
    /// Check routed cluster members before scoring; small or flat segments collect matches
    /// upfront.
    BeforeQuantizedScoring,
    /// Check the approximate shortlist before full-precision scoring; flat segments check each
    /// doc.
    AfterQuantizedScoring,
}

impl VectorFilterStrategy {
    /// Chooses when to evaluate the filter, using its estimated match count and segment storage.
    /// Uses Pre for small match sets or filters without fast fields, and Post for larger match
    /// sets when clustered storage is available.
    /// Defers Post until after quantized scoring for large match sets when refinement is supported.
    pub fn plan(
        field: Field,
        weight: &dyn Weight,
        estimated_matches: usize,
        max_scan_levels: usize,
        segments: &[VectorSegment],
    ) -> Result<Self> {
        let uses_fast_fields = weight.uses_fast_fields();
        let pre = Self::Pre { uses_fast_fields };
        if !uses_fast_fields || estimated_matches < MIN_POST_FILTER_MATCHES || segments.is_empty() {
            return Ok(pre);
        }
        let mut supports_shortlist = max_scan_levels > 0;
        let mut has_clusters = false;
        for segment in segments {
            let vectors = segment.reader.vector_index(field)?;
            has_clusters |= vectors.index().is_some();
            supports_shortlist &= vectors.index().is_none() || vectors.has_exact_rows();
        }
        let docs: u64 = segments
            .iter()
            .map(|s| u64::from(s.reader.num_docs()))
            .sum();
        let estimated_selectivity =
            (estimated_matches as f64 / docs.max(1) as f64).clamp(f64::EPSILON, 1.0);
        Ok(
            if estimated_matches >= MIN_SHORTLIST_FILTER_MATCHES && supports_shortlist {
                Self::Post {
                    stage: PostFilterStage::AfterQuantizedScoring,
                    estimated_selectivity,
                }
            } else if has_clusters {
                Self::Post {
                    stage: PostFilterStage::BeforeQuantizedScoring,
                    estimated_selectivity,
                }
            } else {
                pre
            },
        )
    }
}

/// Matches collected for the current search stage.
#[derive(Clone)]
pub(crate) enum FilterMatches {
    /// The router's ranking, gated by the filter.
    Routed(DocFilter),
    /// Bypass the router with these matching doc IDs: ascending, deleted ones included.
    Located(Vec<DocId>),
}

impl VectorFilterStrategy {
    /// Whether Post checks routed cluster members before quantized scoring.
    pub(crate) fn filters_routed_clusters(self) -> bool {
        matches!(
            self,
            Self::Post {
                stage: PostFilterStage::BeforeQuantizedScoring,
                ..
            }
        )
    }

    /// Returns the estimated matching fraction when Post checks routed cluster members.
    /// Otherwise, the router uses the prepared filter's matching fraction.
    pub(crate) fn routing_selectivity(self) -> Option<f64> {
        match self {
            Self::Pre { .. }
            | Self::Post {
                stage: PostFilterStage::AfterQuantizedScoring,
                ..
            } => None,
            Self::Post {
                stage: PostFilterStage::BeforeQuantizedScoring,
                estimated_selectivity,
            } => Some(estimated_selectivity),
        }
    }

    /// Prepares a segment's filter. Post before quantized scoring is deferred unless the segment is
    /// flat or its estimated matches fit `router_bypass_max_matches`. Zero disables the router
    /// bypass.
    pub(crate) fn prepare_segment(
        self,
        weight: &dyn Weight,
        segment: &SegmentReader,
        vectors: &VectorIndexReader,
        router_bypass_max_matches: usize,
    ) -> Result<FilterMatches> {
        let router_bypass_max_matches = if vectors.index().is_some() {
            router_bypass_max_matches
        } else {
            0
        };
        match self {
            Self::Post {
                stage: PostFilterStage::AfterQuantizedScoring,
                ..
            } => {
                if vectors.index().is_some() && vectors.quantization()?.is_none() {
                    return Err(TantivyError::InvalidArgument(
                        "post-filtering after quantized scoring requires quantized IVF segments"
                            .into(),
                    ));
                }
                Ok(FilterMatches::Routed(DocFilter::Shortlist))
            }
            Self::Post {
                stage: PostFilterStage::BeforeQuantizedScoring,
                estimated_selectivity,
            } if vectors.index().is_some()
                && estimated_selectivity * f64::from(segment.max_doc())
                    > router_bypass_max_matches as f64 =>
            {
                Ok(FilterMatches::Routed(DocFilter::Pending))
            }
            Self::Pre { .. }
            | Self::Post {
                stage: PostFilterStage::BeforeQuantizedScoring,
                ..
            } => {
                let _filter = enter_vector_stage(VectorStage::NonVectorSearch);
                Self::collect_pre_matches(weight, segment, router_bypass_max_matches)
            }
        }
    }

    /// Resolves Post before quantized scoring from routed candidates; other stages keep their
    /// filter.
    pub(crate) fn filter_routed_clusters(
        self,
        weight: &dyn Weight,
        segment: &SegmentReader,
        vectors: &VectorIndexReader,
        candidates: impl Iterator<Item = Candidate>,
        prefetch: Prefetch,
    ) -> Result<Option<DocFilter>> {
        if !self.filters_routed_clusters() {
            return Ok(None);
        }
        let _filter = enter_vector_stage(VectorStage::NonVectorSearch);
        let candidates: Vec<_> = candidates.collect();
        let mut docs = RoutedDocs::read(
            vectors,
            segment.max_doc(),
            &candidates,
            prefetch.look_ahead(),
        )?;
        docs.open_filter(weight, segment)?;
        docs.prefetch_filter(&mut prefetch.look_ahead());
        Ok(Some(docs.matches()))
    }

    /// Sizes a shortlist batch to leave enough expected matches for `top_k`, with headroom.
    pub(crate) fn shortlist_batch_size(self, top_k: usize) -> usize {
        let Self::Post {
            stage: PostFilterStage::AfterQuantizedScoring,
            estimated_selectivity,
        } = self
        else {
            unreachable!("only Post after quantized scoring batches shortlist filters")
        };
        (top_k.saturating_mul(SHORTLIST_FILTER_BATCH_HEADROOM) as f64
            / estimated_selectivity.clamp(f64::EPSILON, 1.0))
        .ceil() as usize
    }

    /// Retains approximate shortlist candidates that match the filter.
    pub(crate) fn filter_shortlist(
        self,
        weight: &dyn Weight,
        segment: &SegmentReader,
        candidates: &mut Vec<(DocId, BlockAddress)>,
        ahead: &mut LookAhead,
    ) -> Result<()> {
        if !matches!(
            self,
            Self::Post {
                stage: PostFilterStage::AfterQuantizedScoring,
                ..
            }
        ) {
            return Ok(());
        }
        let filter = ShortlistFilter::open(weight, segment, candidates)?;
        filter.prefetch(ahead);
        filter.retain_matches(candidates);
        Ok(())
    }

    /// Iterates over matching doc ids in a flat segment, skipping deletions.
    /// Deferred shortlist filters are checked as each doc is visited; other stages use prepared
    /// matches.
    pub(crate) fn flat_matches<'a>(
        self,
        weight: &dyn Weight,
        segment: &'a SegmentReader,
        filter: &'a DocFilter,
    ) -> Result<impl Iterator<Item = DocId> + 'a> {
        let docs = match filter {
            DocFilter::All | DocFilter::Shortlist => Either::Left(0..segment.max_doc()),
            DocFilter::Docs(docs) => {
                Either::Right((0..docs.max_value().div_ceil(64)).flat_map(move |bucket| {
                    docs.tinyset(bucket)
                        .into_iter()
                        .map(move |bit| bucket * 64 + bit)
                }))
            }
            DocFilter::Pending => {
                unreachable!("flat filters are prepared before routing")
            }
        };
        let mut scorer = if matches!(
            self,
            Self::Post {
                stage: PostFilterStage::AfterQuantizedScoring,
                ..
            }
        ) && matches!(filter, DocFilter::Shortlist)
        {
            Some(ExcludedDocSet::from_unpositioned(
                weight.scorer_for_candidates_unpositioned(
                    segment,
                    1.0,
                    CandidateHint::Estimated(segment.max_doc()),
                )?,
            ))
        } else {
            None
        };
        let alive = segment.alive_bitset();
        Ok(docs.filter(move |&doc| {
            if alive.is_some_and(|alive| !alive.is_alive(doc)) {
                return false;
            }
            if let Some(scorer) = &mut scorer {
                scorer.contains(doc)
            } else {
                true
            }
        }))
    }

    /// Drains the filter `DocSet` once, in ascending doc order, keeping up to `cap` matches as a
    /// list.
    ///
    /// The first match past `cap` moves the list into a bitset and the drain continues there. A
    /// match-all scorer, or a drain that matches every doc, routes unfiltered. The bitset allocates
    /// `max_doc / 8` bytes whatever the selectivity.
    #[inline(never)]
    fn collect_pre_matches(
        weight: &dyn Weight,
        segment_reader: &SegmentReader,
        cap: usize,
    ) -> crate::Result<FilterMatches> {
        let max_doc = segment_reader.max_doc();
        let mut scorer = weight.scorer(segment_reader, 1.0)?;
        if scorer.is::<AllScorer>() {
            return Ok(FilterMatches::Routed(DocFilter::All));
        }
        let mut sparse = Vec::new();
        let mut dense = (cap == 0).then(|| BitSet::with_max_value(max_doc));
        let mut buffer = [0u32; COLLECT_BLOCK_BUFFER_LEN];
        for_each_docset_buffered(scorer.as_mut(), &mut buffer, |docs| {
            for &doc in docs {
                match &mut dense {
                    Some(filter) => {
                        filter.insert(doc);
                    }
                    None if sparse.len() < cap => sparse.push(doc),
                    None => {
                        let mut filter = BitSet::with_max_value(max_doc);
                        for &doc in &sparse {
                            filter.insert(doc);
                        }
                        filter.insert(doc);
                        sparse = Vec::new();
                        dense = Some(filter);
                    }
                }
            }
        });
        let matched = dense.as_ref().map_or(sparse.len(), BitSet::len);
        if matched == max_doc as usize {
            return Ok(FilterMatches::Routed(DocFilter::All));
        }
        Ok(match dense {
            Some(filter) => FilterMatches::Routed(DocFilter::Docs(filter.into())),
            None => FilterMatches::Located(sparse),
        })
    }
}

/// Documents whose reads are hinted together. Policy constant: hinting a scattered document looks
/// up a column block or two, so a check of cached data costs tens of microseconds, and what a
/// look-ahead leaves out stays a few thousand documents.
const DOCS_PER_HINT: usize = 64;

/// Hints the reads of checking `scorer` over `docs`, which are ascending.
fn prefetch_check(scorer: &UnpositionedScorer, docs: &[DocId], ahead: &mut LookAhead) {
    ahead.hint_all(docs.len().div_ceil(DOCS_PER_HINT), |group| {
        let first = group * DOCS_PER_HINT;
        scorer.prefetch(&docs[first..docs.len().min(first + DOCS_PER_HINT)])
    });
}

/// The filter opened over a shortlist's documents, before it is checked.
pub(crate) struct ShortlistFilter {
    /// The shortlist's distinct documents the filter may match, ascending.
    docs: Vec<DocId>,
    /// `None` over an empty shortlist.
    scorer: Option<UnpositionedScorer>,
}

impl ShortlistFilter {
    /// Opens the filter for the documents of `candidates`, which it sorts by document.
    pub(crate) fn open(
        weight: &dyn Weight,
        segment: &SegmentReader,
        candidates: &mut [(DocId, BlockAddress)],
    ) -> Result<Self> {
        candidates.sort_unstable_by_key(|&(doc, _)| doc);
        if candidates.is_empty() {
            return Ok(Self {
                docs: Vec::new(),
                scorer: None,
            });
        }
        let scorer = weight.scorer_for_candidates_unpositioned(
            segment,
            1.0,
            CandidateHint::Estimated(candidates.len() as u32),
        )?;
        let lower_bound = scorer.lower_bound();
        let mut docs: Vec<DocId> = Vec::new();
        if lower_bound != TERMINATED {
            docs.reserve(candidates.len());
            for &(doc, _) in candidates.iter() {
                if doc >= lower_bound && docs.last().copied() != Some(doc) {
                    docs.push(doc);
                }
            }
        }
        Ok(Self {
            docs,
            scorer: Some(scorer),
        })
    }

    /// Hints the reads of the check.
    pub(crate) fn prefetch(&self, ahead: &mut LookAhead) {
        if let Some(scorer) = &self.scorer {
            prefetch_check(scorer, &self.docs, ahead);
        }
    }

    /// Checks the documents and retains the candidates that match. `candidates` are those the
    /// filter was opened with.
    pub(crate) fn retain_matches(mut self, candidates: &mut Vec<(DocId, BlockAddress)>) {
        let (Some(&first), Some(scorer)) = (self.docs.first(), &mut self.scorer) else {
            candidates.clear();
            return;
        };
        let mut mask = vec![TinySet::EMPTY; self.docs.len().div_ceil(64)];
        fill_all_candidates_mask(self.docs.len(), &mut mask);
        scorer.seek_danger_batch(&self.docs, &mut mask);
        let mut at = 0usize;
        candidates.retain(|&(doc, _)| {
            if doc < first {
                return false;
            }
            while self.docs[at] < doc {
                at += 1;
            }
            debug_assert_eq!(self.docs[at], doc);
            mask[at / 64].contains((at % 64) as u32)
        });
    }
}

/// The documents of some of a segment's routed clusters, which the filter is checked against before
/// their rows are scored.
pub(crate) struct RoutedDocs {
    docs: BitSet,
    /// The opened filter; `None` before [`Self::open_filter`] and when it matches nothing.
    scorer: Option<UnpositionedScorer>,
}

impl RoutedDocs {
    /// Reads the DocIds of `candidates`, hinting them `ahead` of the one being read. A segment
    /// without candidates has no documents.
    pub(crate) fn read(
        vectors: &VectorIndexReader,
        max_doc: DocId,
        candidates: &[Candidate],
        mut ahead: LookAhead,
    ) -> Result<Self> {
        let mut docs = BitSet::with_max_value(if candidates.is_empty() { 0 } else { max_doc });
        let mut scratch = Vec::new();
        let mut hinted = 0;
        for (position, candidate) in candidates.iter().enumerate() {
            ahead.advance(
                &mut hinted,
                position,
                candidates.len(),
                usize::MAX,
                |next| vectors.prefetch_cluster(candidates[next].node as usize, true, false),
            );
            vectors.read_doc_ids(candidate.node as usize, &mut scratch)?;
            for &doc in &scratch {
                docs.insert(doc);
            }
        }
        Ok(Self { docs, scorer: None })
    }

    /// Opens the filter over the documents.
    pub(crate) fn open_filter(
        &mut self,
        weight: &dyn Weight,
        segment: &SegmentReader,
    ) -> Result<()> {
        if self.docs.max_value() == 0 {
            return Ok(());
        }
        let scorer = weight.scorer_for_candidates_unpositioned(
            segment,
            1.0,
            CandidateHint::Estimated(self.docs.len() as u32),
        )?;
        if scorer.lower_bound() == TERMINATED {
            self.docs = BitSet::with_max_value(segment.max_doc());
        } else {
            self.scorer = Some(scorer);
        }
        Ok(())
    }

    /// Hints the reads of the check.
    pub(crate) fn prefetch_filter(&self, ahead: &mut LookAhead) {
        let Some(scorer) = self.scorer.as_ref().filter(|_| ahead.enabled()) else {
            return;
        };
        // Ranges of 64-document words that hold at least a group's documents each: few documents of
        // a segment may be left, and listing them all costs more than checking where they are.
        let words = self.docs.max_value().div_ceil(64);
        let mut groups = Vec::new();
        let (mut first, mut held) = (0, 0);
        for word in 0..words {
            held += self.docs.tinyset(word).len() as usize;
            if held >= DOCS_PER_HINT {
                groups.push(first..word + 1);
                (first, held) = (word + 1, 0);
            }
        }
        if held > 0 {
            groups.push(first..words);
        }
        let mut docs: Vec<DocId> = Vec::with_capacity(2 * DOCS_PER_HINT);
        ahead.hint_all(groups.len(), |group| {
            docs.clear();
            for word in groups[group].clone() {
                let bits = self.docs.tinyset(word).into_iter();
                docs.extend(bits.map(|bit| word * 64 + bit));
            }
            scorer.prefetch(&docs)
        });
    }

    /// Checks the documents and returns those that match.
    pub(crate) fn matches(self) -> DocFilter {
        const POST_CLUSTER_BATCH_SIZE: usize = 512;
        let Self { mut docs, scorer } = self;
        let Some(mut scorer) = scorer else {
            return DocFilter::Docs(Arc::new(docs));
        };
        let mut lower_bound = scorer.lower_bound();
        let mut batch: Vec<DocId> = Vec::with_capacity(POST_CLUSTER_BATCH_SIZE);
        let mut mask = [TinySet::EMPTY; POST_CLUSTER_BATCH_SIZE / 64];
        let flush_batch = |batch: &mut Vec<DocId>,
                           mask: &mut [TinySet],
                           scorer: &mut UnpositionedScorer,
                           docs: &mut BitSet,
                           lower_bound: &mut DocId| {
            let words = batch.len().div_ceil(64);
            fill_all_candidates_mask(batch.len(), &mut mask[..words]);
            let next_bound = scorer.seek_danger_batch(batch, &mut mask[..words]);
            for (i, &d) in batch.iter().enumerate() {
                if !mask[i / 64].contains((i % 64) as u32) {
                    docs.remove(d);
                }
            }
            batch.clear();
            *lower_bound = (*lower_bound).max(next_bound);
        };
        let mut bucket = docs.first_non_empty_bucket(0);
        while let Some(current_bucket) = bucket {
            let bucket_start = current_bucket * u64::BITS;
            let bucket_end = bucket_start + u64::BITS;
            if bucket_end <= lower_bound {
                for bit in docs.tinyset(current_bucket) {
                    docs.remove(bucket_start + bit);
                }
                bucket = docs.first_non_empty_bucket(current_bucket + 1);
                continue;
            }
            for bit in docs.tinyset(current_bucket) {
                let doc = bucket_start + bit;
                if doc < lower_bound {
                    docs.remove(doc);
                    continue;
                }
                batch.push(doc);
                if batch.len() == POST_CLUSTER_BATCH_SIZE {
                    flush_batch(
                        &mut batch,
                        &mut mask,
                        &mut scorer,
                        &mut docs,
                        &mut lower_bound,
                    );
                }
            }
            bucket = docs.first_non_empty_bucket(current_bucket + 1);
        }
        if !batch.is_empty() {
            flush_batch(
                &mut batch,
                &mut mask,
                &mut scorer,
                &mut docs,
                &mut lower_bound,
            );
        }
        DocFilter::Docs(Arc::new(docs))
    }
}

/// The filter's matches as the router source gates rows with them.
#[derive(Clone)]
pub(crate) enum DocFilter {
    /// Every doc id in the segment matches; deleted docs are excluded separately.
    All,
    /// Matching document ids, stored as a bitset.
    Docs(Arc<BitSet>),
    /// Post has not checked the routed clusters yet; resolve this before scoring their vectors.
    Pending,
    /// Defer filter checks to the approximate shortlist, or to each doc during a flat scan.
    Shortlist,
}

impl DocFilter {
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::Docs(docs) => docs.len() == 0,
            Self::All | Self::Pending | Self::Shortlist => false,
        }
    }

    /// The share of doc ids below `max_doc` that match.
    pub(crate) fn match_fraction(&self, max_doc: DocId) -> f64 {
        match self {
            Self::All | Self::Shortlist => 1.0,
            Self::Docs(docs) => docs.len() as f64 / f64::from(max_doc.max(1)),
            Self::Pending => unreachable!("pending filter has no observed selectivity"),
        }
    }
}

/// How a cluster row is tested before scoring: against the filter's matches and the alive docs.
pub(crate) enum RowGate<'a> {
    Open,
    Pending,
    AliveOnly(&'a AliveBitSet),
    FilterOnly(Arc<BitSet>),
    FilterAndAlive {
        filter: Arc<BitSet>,
        alive: &'a AliveBitSet,
    },
}

/// What a gate kept of one cluster.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GatedRows {
    /// Every row is kept; the offsets are left empty.
    pub(crate) all: bool,
    pub(crate) pruned_filter: usize,
    pub(crate) pruned_dead: usize,
}

impl<'a> RowGate<'a> {
    pub(crate) fn new(filter: DocFilter, alive: Option<&'a AliveBitSet>) -> Self {
        match (filter, alive) {
            (DocFilter::Pending, _) => RowGate::Pending,
            (DocFilter::All | DocFilter::Shortlist, None) => RowGate::Open,
            (DocFilter::All | DocFilter::Shortlist, Some(alive)) => RowGate::AliveOnly(alive),
            (DocFilter::Docs(filter), None) => RowGate::FilterOnly(filter),
            (DocFilter::Docs(filter), Some(alive)) => RowGate::FilterAndAlive { filter, alive },
        }
    }

    /// Whether every row passes without reading its doc id.
    pub(crate) fn is_open(&self) -> bool {
        matches!(self, RowGate::Open)
    }

    /// Gates a cluster whose DocIds column is `doc_ids`, writing the kept cluster-local offsets.
    pub(crate) fn select(
        &self,
        doc_ids: &[DocId],
        offsets: &mut Vec<u32>,
        rejected: &[DocId],
    ) -> GatedRows {
        offsets.clear();
        if self.is_open() && rejected.is_empty() {
            return GatedRows {
                all: true,
                pruned_filter: 0,
                pruned_dead: 0,
            };
        }
        let verdicts = if rejected.is_empty() {
            self.select_rows(doc_ids, offsets, |_| true)
        } else {
            let mut rejected = RejectedDocCursor::new(rejected);
            self.select_rows(doc_ids, offsets, |doc| !rejected.contains(doc))
        };
        let all = self.is_open() && verdicts.kept == doc_ids.len();
        if all {
            offsets.clear();
        }
        GatedRows {
            all,
            pruned_filter: doc_ids.len() - verdicts.matched,
            pruned_dead: verdicts.matched - verdicts.kept,
        }
    }

    #[inline]
    fn select_rows(
        &self,
        doc_ids: &[DocId],
        offsets: &mut Vec<u32>,
        mut accepted: impl FnMut(DocId) -> bool,
    ) -> GateCounts {
        match self {
            RowGate::Pending => unreachable!("routed filter must be collected before scoring"),
            RowGate::Open => gate(doc_ids, offsets, |doc| RowVerdict {
                matches: true,
                keep: accepted(doc),
            }),
            RowGate::AliveOnly(alive) => gate(doc_ids, offsets, |doc| {
                let alive = alive.is_alive(doc);
                RowVerdict {
                    matches: true,
                    keep: alive & accepted(doc),
                }
            }),
            RowGate::FilterOnly(filter) => gate(doc_ids, offsets, |doc| {
                let matches = filter.contains(doc);
                RowVerdict {
                    matches,
                    keep: matches & accepted(doc),
                }
            }),
            RowGate::FilterAndAlive { filter, alive } => gate(doc_ids, offsets, |doc| {
                let matches = filter.contains(doc);
                RowVerdict {
                    matches,
                    keep: matches & alive.is_alive(doc) & accepted(doc),
                }
            }),
        }
    }
}

/// One row's verdict: whether it matches the filter, and whether it is kept, which also needs it
/// alive.
struct RowVerdict {
    matches: bool,
    keep: bool,
}

/// Rows a gate counted: those matching the filter, and those kept.
struct GateCounts {
    matched: usize,
    kept: usize,
}

/// Keeps the offsets `verdict` accepts. Each row's offset is written at the next free slot and the
/// slot advances by the verdict, so the loop has no branch on it.
#[inline(always)]
fn gate(
    doc_ids: &[DocId],
    offsets: &mut Vec<u32>,
    mut verdict: impl FnMut(DocId) -> RowVerdict,
) -> GateCounts {
    offsets.resize(doc_ids.len(), 0);
    let mut kept = 0usize;
    let mut matched = 0usize;
    for (offset, &doc) in (0u32..).zip(doc_ids) {
        let RowVerdict { matches, keep } = verdict(doc);
        offsets[kept] = offset;
        kept += usize::from(keep);
        matched += usize::from(matches);
    }
    offsets.truncate(kept);
    GateCounts { matched, kept }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use proptest::collection::{btree_set, vec};
    use proptest::prelude::*;

    use super::*;
    use crate::collector::{Collector, TopDocs};
    use crate::docset::SeekDangerResult;
    use crate::query::score_combiner::DoNothingCombiner;
    use crate::query::{
        AllQuery, BooleanWeight, ConstScorer, EnableScoring, Explanation, Occur, Query, Scorer,
    };
    use crate::schema::Metric;
    use crate::vector::test_support::{DocsWeight, FixtureSpec};
    use crate::vector::tests::exhaustive_params;
    use crate::vector::{
        AtomicVectorWork, LocatedPath, ProbeParams, SharedVectorWork, VectorSearchBudget,
    };
    use crate::{DocSet, Score};

    struct ProbeWeight {
        matches: Arc<Vec<DocId>>,
        probes: Arc<Mutex<Vec<DocId>>>,
        sizes: Arc<Mutex<Vec<u32>>>,
    }

    impl Weight for ProbeWeight {
        fn uses_fast_fields(&self) -> bool {
            true
        }

        fn scorer(&self, _: &SegmentReader, _: Score) -> Result<Box<dyn Scorer>> {
            panic!("Post must not enumerate the segment's matches")
        }

        fn scorer_for_candidates_unpositioned(
            &self,
            _: &SegmentReader,
            boost: Score,
            candidate_hint: CandidateHint,
        ) -> Result<UnpositionedScorer> {
            let CandidateHint::Estimated(candidate_size) = candidate_hint else {
                panic!("vector filter must pass CandidateHint::Estimated");
            };
            self.sizes.lock().unwrap().push(candidate_size);
            Ok(UnpositionedScorer::from_unpositioned(Box::new(
                ConstScorer::new(
                    ProbeDocs {
                        matches: Arc::clone(&self.matches),
                        probes: Arc::clone(&self.probes),
                        doc: 0,
                    },
                    boost,
                ),
            )))
        }

        fn explain(&self, _: &SegmentReader, _: DocId) -> Result<Explanation> {
            unreachable!()
        }
    }

    struct ProbeDocs {
        matches: Arc<Vec<DocId>>,
        probes: Arc<Mutex<Vec<DocId>>>,
        doc: DocId,
    }

    impl DocSet for ProbeDocs {
        fn advance(&mut self) -> DocId {
            panic!("Post must only probe candidate document IDs")
        }

        fn doc(&self) -> DocId {
            self.doc
        }

        fn size_hint(&self) -> u32 {
            self.matches.len() as u32
        }

        fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
            self.probes.lock().unwrap().push(target);
            self.doc = target;
            if self.matches.binary_search(&target).is_ok() {
                SeekDangerResult::Found
            } else {
                SeekDangerResult::SeekLowerBound(target + 1)
            }
        }
    }

    const DIMENSIONS: usize = 8;
    const CLUSTERS: usize = DIMENSIONS;
    const MAX_DOCUMENTS: usize = 2 * u64::BITS as usize + 1;
    const PROPERTY_CASES: u32 = 32;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(PROPERTY_CASES))]

        #[test]
        fn post_only_checks_routed_documents_in_every_executor(
            documents in vec((any::<bool>(), any::<bool>()), CLUSTERS..=MAX_DOCUMENTS),
            chosen in btree_set(0..CLUSTERS, 0..=CLUSTERS),
            replicated in any::<bool>(),
            top_k in 1..=MAX_DOCUMENTS,
        ) {
            let deletes: Vec<_> = documents.iter().enumerate()
                .filter(|(doc, (_, deleted))| *deleted && *doc + 1 < documents.len())
                .map(|(doc, _)| doc)
                .collect();
            let mut spec = FixtureSpec::clustered(Metric::L2, DIMENSIONS, CLUSTERS, documents.len())
                .deletes(&deletes);
            if replicated {
                spec = spec.replicated();
            }
            let fixture = spec.build()?;
            let searcher = fixture.index.reader()?.searcher();
            let segment = searcher.segment_reader(0);
            let segments = [VectorSegment::from((0, segment))];
            let vectors = segment.vector_index(fixture.field)?;
            let matches: Vec<_> = documents.iter().enumerate()
                .filter(|(_, (matches, _))| *matches)
                .map(|(doc, _)| doc as DocId)
                .collect();
            let pre_weight = DocsWeight {
                max_doc: segment.max_doc(),
                docs: matches.clone(),
            };
            let params = ProbeParams {
                located: LocatedPath::Off,
                ..exhaustive_params(CLUSTERS)
            };
            let budget = VectorSearchBudget::for_segments(fixture.field, &params, &segments)?;
            let builder = TopDocs::with_limit(top_k)
                .order_by_similarity(fixture.field, vec![0.0f32; DIMENSIONS])
                .with_probe_params(params.clone());
            let all_clusters: Vec<_> = (0..CLUSTERS).collect();
            let chosen: Vec<_> = chosen.into_iter().collect();
            for chosen in [&[][..], chosen.as_slice(), all_clusters.as_slice()] {
                let candidates = fixture.candidates(chosen, &[0.0; DIMENSIONS])?;
                let mut expected_probes = Vec::new();
                let mut scratch = Vec::new();
                for candidate in &candidates {
                    vectors.read_doc_ids(candidate.node as usize, &mut scratch)?;
                    expected_probes.extend_from_slice(&scratch);
                }
                expected_probes.sort_unstable();
                expected_probes.dedup();
                if chosen.len() == CLUSTERS {
                    prop_assert_eq!(expected_probes.len(), segment.max_doc() as usize);
                }
                let routed: Vec<_> = candidates
                    .iter()
                    .map(|c| Candidate {
                        sim: c.sim,
                        node: (0, c.node),
                    })
                    .collect();
                let prepared = builder.prepare(&pre_weight, &segments, budget, |_| {})?;
                let pre = builder
                    .clone()
                    .build(prepared.with_candidates(routed.clone(), None)?);
                let expected =
                    pre.merge_fruits(pre.collect_segments(&pre_weight, &segments, |_| {})?)?;
                for (shared, independent, wrapped) in [
                    (false, false, false),
                    (true, false, false),
                    (false, true, false),
                    (false, false, true),
                    (true, false, true),
                    (false, true, true),
                ] {
                    let probes = Arc::default();
                    let sizes = Arc::default();
                    let weight = Box::new(ProbeWeight {
                        matches: Arc::new(matches.clone()),
                        probes: Arc::clone(&probes),
                        sizes: Arc::clone(&sizes),
                    });
                    let weight: Box<dyn Weight> = if wrapped {
                        Box::new(BooleanWeight::with_minimum_number_should_match(
                            vec![
                                (
                                    Occur::Must,
                                    AllQuery
                                        .weight(EnableScoring::disabled_from_searcher(&searcher))?,
                                ),
                                (Occur::Must, weight),
                            ],
                            0,
                            false,
                            Box::new(DoNothingCombiner::default),
                        ))
                    } else {
                        weight
                    };
                    let post_builder = builder.clone().with_probe_params(ProbeParams {
                        filter_strategy: Some(VectorFilterStrategy::Post {
                            stage: PostFilterStage::BeforeQuantizedScoring,
                            estimated_selectivity: 1.0,
                        }),
                        ..params.clone()
                    });
                    let prepared =
                        post_builder.prepare(weight.as_ref(), &segments, budget, |_| {})?;
                    let work = shared.then(|| {
                        Arc::new(AtomicVectorWork::default()) as Arc<dyn SharedVectorWork>
                    });
                    let post = post_builder.build(prepared.with_candidates(routed.clone(), work)?);
                    let fruits = if independent {
                        vec![post.collect_segment(weight.as_ref(), 0, segment)?]
                    } else {
                        post.collect_segments(weight.as_ref(), &segments, |_| {})?
                    };
                    let actual = post.merge_fruits(fruits)?;
                    prop_assert_eq!(
                        &actual.results, &expected.results,
                        "shared={}, independent={}, wrapped={}", shared, independent, wrapped
                    );
                    prop_assert_eq!(&*probes.lock().unwrap(), &expected_probes);
                    let sizes = sizes.lock().unwrap();
                    if expected_probes.is_empty() {
                        prop_assert!(sizes.is_empty());
                    } else {
                        prop_assert_eq!(sizes.as_slice(), &[expected_probes.len() as u32]);
                    }
                }
            }
        }
    }
}
