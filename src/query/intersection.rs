use common::TinySet;

use super::exclude::{BatchSizeRamp, CandidateBuffer};
use super::size_hint::estimate_intersection;
use crate::docset::{
    fill_all_candidates_mask, DocSet, DocSetCost, DriveCost, ProbeCost, SeekDangerResult,
    BLOCK_NUM_TINYBITSETS, BLOCK_WINDOW, COLLECT_BLOCK_BUFFER_LEN, TERMINATED,
};
use crate::query::term_query::TermScorer;
use crate::query::{EmptyScorer, Scorer, UnpositionedScorer};
use crate::{DocId, Score};

const BATCH_FILTER_ORDER_EXPECTED_LEN: u64 = 256;

/// Orders intersection participants so index `0` is the cheapest driver (`cost().drive`,
/// tie-breaking by `size_hint()`), and followers `[1..]` are ordered by expected probe cost per
/// eliminated candidate (`probe.scalar() / (1 - selectivity)`), tie-breaking by `drive`.
fn order_by_drive_and_probe<T>(
    items: &mut [T],
    segment_num_docs: u32,
    cost_and_hint: impl Fn(&T) -> (DocSetCost, u32),
) {
    if items.len() <= 1 {
        return;
    }
    let driver_idx = items
        .iter()
        .enumerate()
        .min_by_key(|(_, item)| {
            let (cost, hint) = cost_and_hint(item);
            (cost.drive, hint)
        })
        .map(|(i, _)| i)
        .unwrap();
    items.swap(0, driver_idx);
    let num_docs = f64::from(segment_num_docs.max(1));
    items[1..].sort_by(|a, b| {
        let rank = |item: &T| -> (f64, DriveCost) {
            let (cost, hint) = cost_and_hint(item);
            let selectivity = (f64::from(hint) / num_docs).clamp(0.0, 1.0);
            let elim = (1.0 - selectivity).max(1e-6);
            (cost.probe.scalar() as f64 / elim, cost.drive)
        };
        let (ra, da) = rank(a);
        let (rb, db) = rank(b);
        ra.total_cmp(&rb).then_with(|| da.cmp(&db))
    });
}

fn order_intersection_docsets<TDocSet: DocSet>(docsets: &mut [TDocSet], segment_num_docs: u32) {
    order_by_drive_and_probe(docsets, segment_num_docs, |d| (d.cost(), d.size_hint()));
}

fn order_unpositioned_scorers(scorers: &mut [UnpositionedScorer], segment_num_docs: u32) {
    order_by_drive_and_probe(scorers, segment_num_docs, |s| (s.cost(), s.size_hint()));
}

fn order_batch_filters(filters: &mut [UnpositionedScorer], segment_num_docs: u32) {
    if filters.len() <= 1 {
        return;
    }
    let num_docs = f64::from(segment_num_docs.max(1));
    filters.sort_by(|a, b| {
        let rank = |d: &UnpositionedScorer| -> (f64, DriveCost) {
            let cost = d.cost();
            let selectivity = (f64::from(d.size_hint()) / num_docs).clamp(0.0, 1.0);
            let elim = (1.0 - selectivity).max(1e-6);
            let per_doc = cost.probe.for_batch(BATCH_FILTER_ORDER_EXPECTED_LEN) as f64
                / BATCH_FILTER_ORDER_EXPECTED_LEN as f64;
            (per_doc / elim, cost.drive)
        };
        let (ra, da) = rank(a);
        let (rb, db) = rank(b);
        ra.total_cmp(&rb).then_with(|| da.cmp(&db))
    });
}

fn go_to_first_unpositioned(scorers: &mut [UnpositionedScorer]) -> DocId {
    let mut candidate = scorers
        .iter()
        .map(UnpositionedScorer::lower_bound)
        .max()
        .expect("go_to_first_unpositioned requires at least one scorer");
    let (first, rest) = scorers.split_first_mut().unwrap();
    'outer: while candidate < TERMINATED {
        candidate = first.position_at(candidate);
        if candidate == TERMINATED {
            break;
        }
        for scorer in rest.iter_mut() {
            if let SeekDangerResult::SeekLowerBound(seek_lower_bound) =
                scorer.seek_danger(candidate)
            {
                debug_assert!(
                    seek_lower_bound == TERMINATED || seek_lower_bound > candidate,
                    "seek_lower_bound {seek_lower_bound} must be greater than candidate \
                     {candidate}"
                );
                candidate = seek_lower_bound;
                continue 'outer;
            }
        }
        return candidate;
    }
    for scorer in rest.iter_mut() {
        scorer.position_at(TERMINATED);
    }
    first.position_at(TERMINATED)
}

fn box_intersection_pair(
    mut scorers: Vec<Box<dyn Scorer>>,
    segment_num_docs: u32,
    state: IntersectionState,
) -> Box<dyn Scorer> {
    let left = scorers.remove(0);
    let right = scorers.remove(0);
    let all_term_scorers = [&left, &right]
        .iter()
        .all(|&scorer| scorer.is::<TermScorer>());
    if all_term_scorers {
        return Box::new(Intersection {
            left: *(left.downcast::<TermScorer>().map_err(|_| ()).unwrap()),
            right: *(right.downcast::<TermScorer>().map_err(|_| ()).unwrap()),
            others: scorers,
            segment_num_docs,
            state,
        });
    }
    Box::new(Intersection {
        left,
        right,
        others: scorers,
        segment_num_docs,
        state,
    })
}

fn intersect_scalar_positioned(
    mut scorers: Vec<UnpositionedScorer>,
    segment_num_docs: u32,
) -> Box<dyn Scorer> {
    if scorers.is_empty() {
        return Box::new(EmptyScorer);
    }
    if scorers.len() == 1 {
        return scorers.pop().unwrap().into_positioned();
    }
    order_unpositioned_scorers(&mut scorers, segment_num_docs);
    if scorers.iter().any(UnpositionedScorer::is_empty) {
        return Box::new(EmptyScorer);
    }
    if go_to_first_unpositioned(&mut scorers[..]) == TERMINATED {
        return Box::new(EmptyScorer);
    }
    let positioned = scorers
        .into_iter()
        .map(UnpositionedScorer::into_positioned)
        .collect();
    box_intersection_pair(positioned, segment_num_docs, IntersectionState::Positioned)
}

fn intersect_scalar_unpositioned(
    mut scorers: Vec<UnpositionedScorer>,
    segment_num_docs: u32,
) -> UnpositionedScorer {
    if scorers.is_empty() {
        return UnpositionedScorer::from_positioned(Box::new(EmptyScorer));
    }
    if scorers.len() == 1 {
        return scorers.pop().unwrap();
    }
    order_unpositioned_scorers(&mut scorers, segment_num_docs);
    if scorers.iter().any(UnpositionedScorer::is_empty) {
        return UnpositionedScorer::from_positioned(Box::new(EmptyScorer));
    }
    let raw = scorers
        .into_iter()
        .map(UnpositionedScorer::into_raw_unpositioned)
        .collect();
    UnpositionedScorer::from_unpositioned(box_intersection_pair(
        raw,
        segment_num_docs,
        IntersectionState::Unpositioned,
    ))
}

fn split_batch_filters(
    mut scorers: Vec<UnpositionedScorer>,
) -> (Vec<UnpositionedScorer>, Vec<UnpositionedScorer>) {
    let has_batch_follower = scorers
        .iter()
        .any(|s| s.cost().probe.prefers_batching() && s.constant_score().is_some());
    if !has_batch_follower {
        return (scorers, Vec::new());
    }

    // Select the cheapest-to-drive scorer first so a narrow batchable scorer (e.g. bounded
    // `PredicateColumnDocSet` or nested `BatchFilteredScorer`) can still drive when cheaper.
    let driver_idx = scorers
        .iter()
        .enumerate()
        .min_by_key(|(_, s)| (s.cost().drive, s.size_hint()))
        .map(|(i, _)| i)
        .unwrap();
    let driver = scorers.swap_remove(driver_idx);

    let mut scalar_scorers = Vec::with_capacity(scorers.len() + 1);
    scalar_scorers.push(driver);
    let mut batch_filters = Vec::new();
    for scorer in scorers {
        if scorer.cost().probe.prefers_batching() && scorer.constant_score().is_some() {
            batch_filters.push(scorer);
        } else {
            scalar_scorers.push(scorer);
        }
    }
    (scalar_scorers, batch_filters)
}

pub(crate) fn intersect_candidate_scorers(
    mut scorers: Vec<UnpositionedScorer>,
    segment_num_docs: u32,
) -> Box<dyn Scorer> {
    if scorers.is_empty() {
        return Box::new(EmptyScorer);
    }
    if scorers.len() == 1 {
        return scorers.pop().unwrap().into_positioned();
    }
    let (scalar_scorers, mut batch_filters) = split_batch_filters(scorers);
    if batch_filters.is_empty() {
        return intersect_scalar_positioned(scalar_scorers, segment_num_docs);
    }

    let inner = intersect_scalar_positioned(scalar_scorers, segment_num_docs);
    if inner.doc() == TERMINATED || batch_filters.iter().any(UnpositionedScorer::is_empty) {
        return Box::new(EmptyScorer);
    }
    order_batch_filters(&mut batch_filters, segment_num_docs);
    let filtered = BatchFilteredScorer::new(inner, batch_filters, segment_num_docs);
    if filtered.doc() == TERMINATED {
        Box::new(EmptyScorer)
    } else {
        Box::new(filtered)
    }
}

/// Returns the intersection scorer.
///
/// The score associated with the documents is the sum of the
/// score of the `Scorer`s given in argument.
///
/// For better performance, the function uses a
/// specialized implementation if the two
/// shortest scorers are `TermScorer`s, and splits out constant-score
/// high-setup followers (`ProbeCost::prefers_batching`) into `BatchFilteredScorer`.
///
/// num_docs_segment is the number of documents in the segment. It is used for estimating the
/// `size_hint` of the intersection.
pub fn intersect_scorers(scorers: Vec<Box<dyn Scorer>>, segment_num_docs: u32) -> Box<dyn Scorer> {
    intersect_candidate_scorers(
        scorers
            .into_iter()
            .map(UnpositionedScorer::from_positioned)
            .collect(),
        segment_num_docs,
    )
}

/// Unpositioned counterpart to [`intersect_scorers`] for filters that will be probed via
/// `seek_danger` / `seek_danger_batch` / `is_empty_in_range` rather than immediately driven.
pub(crate) fn intersect_scorers_unpositioned(
    mut scorers: Vec<UnpositionedScorer>,
    segment_num_docs: u32,
) -> UnpositionedScorer {
    if scorers.is_empty() {
        return UnpositionedScorer::from_positioned(Box::new(EmptyScorer));
    }
    if scorers.len() == 1 {
        return scorers.pop().unwrap();
    }
    let (scalar_scorers, mut batch_filters) = split_batch_filters(scorers);
    if batch_filters.is_empty() {
        return intersect_scalar_unpositioned(scalar_scorers, segment_num_docs);
    }

    let inner = intersect_scalar_unpositioned(scalar_scorers, segment_num_docs);
    if inner.is_empty() || batch_filters.iter().any(UnpositionedScorer::is_empty) {
        return UnpositionedScorer::from_positioned(Box::new(EmptyScorer));
    }
    order_batch_filters(&mut batch_filters, segment_num_docs);
    let filtered = BatchFilteredScorer::new_unpositioned(inner, batch_filters, segment_num_docs);
    if filtered.doc() == TERMINATED {
        UnpositionedScorer::from_positioned(Box::new(EmptyScorer))
    } else {
        UnpositionedScorer::from_unpositioned(Box::new(filtered))
    }
}

/// TODO: revisit `IntersectionState` if `UnpositionedScorer` is unified with upstream
/// `Weight::scorer_danger` (`quickwit-oss/tantivy#3070`); upstream's `Intersection::seek`
/// (`quickwit-oss/tantivy#3164`) assumes children are already aligned on `left.doc()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntersectionState {
    /// Children have not been aligned or probed yet; each child's `doc()` is a valid lower bound.
    Unpositioned,
    /// At least one danger-state probe has occurred; children may be unaligned or in danger state.
    Danger,
    /// All children are aligned on `left.doc()`.
    Positioned,
}

/// Creates a `DocSet` that iterate through the intersection of two or more `DocSet`s.
pub struct Intersection<TDocSet: DocSet, TOtherDocSet: DocSet = Box<dyn Scorer>> {
    left: TDocSet,
    right: TDocSet,
    others: Vec<TOtherDocSet>,
    segment_num_docs: u32,
    state: IntersectionState,
}

fn go_to_first_doc<TDocSet: DocSet>(docsets: &mut [TDocSet]) -> DocId {
    let mut candidate = docsets
        .iter()
        .map(DocSet::doc)
        .max()
        .expect("go_to_first_doc requires at least one docset");
    let (first, rest) = docsets.split_first_mut().unwrap();
    'outer: while candidate < TERMINATED {
        candidate = first.seek(candidate);
        if candidate == TERMINATED {
            break;
        }
        for docset in rest.iter_mut() {
            if let SeekDangerResult::SeekLowerBound(seek_lower_bound) =
                docset.seek_danger(candidate)
            {
                debug_assert!(
                    seek_lower_bound == TERMINATED || seek_lower_bound > candidate,
                    "seek_lower_bound {seek_lower_bound} must be greater than candidate \
                     {candidate}"
                );
                candidate = seek_lower_bound;
                continue 'outer;
            }
        }
        return candidate;
    }
    for docset in rest.iter_mut() {
        docset.seek(TERMINATED);
    }
    first.seek(TERMINATED)
}

impl<TDocSet: DocSet> Intersection<TDocSet, TDocSet> {
    /// num_docs is the number of documents in the segment.
    /// It is required to have at least  two docsets.
    pub(crate) fn new(
        docsets: Vec<TDocSet>,
        segment_num_docs: u32,
    ) -> Intersection<TDocSet, TDocSet> {
        let mut intersection = Self::new_unpositioned(docsets, segment_num_docs);
        intersection.seek(intersection.doc());
        intersection
    }

    /// Call `seek` or `seek_danger` to align the document sets before using the intersection.
    pub(crate) fn new_unpositioned(
        mut docsets: Vec<TDocSet>,
        segment_num_docs: u32,
    ) -> Intersection<TDocSet, TDocSet> {
        let num_docsets = docsets.len();
        assert!(num_docsets >= 2);
        order_intersection_docsets(&mut docsets, segment_num_docs);
        let left = docsets.remove(0);
        let right = docsets.remove(0);
        Intersection {
            left,
            right,
            others: docsets,
            segment_num_docs,
            state: IntersectionState::Unpositioned,
        }
    }

    pub fn with_two_sets(
        left: TDocSet,
        right: TDocSet,
        num_docs: u32,
    ) -> Intersection<TDocSet, TDocSet> {
        let mut docsets = vec![left, right];
        go_to_first_doc(&mut docsets);
        let left = docsets.remove(0);
        let right = docsets.remove(0);
        Intersection {
            left,
            right,
            others: docsets,
            segment_num_docs: num_docs,
            state: IntersectionState::Positioned,
        }
    }
}

impl<TDocSet: DocSet> Intersection<TDocSet, TDocSet> {
    /// Returns a participating document set, positioned on the intersection's current document.
    pub fn docset_specialized(&self, ord: usize) -> &TDocSet {
        match ord {
            0 => &self.left,
            1 => &self.right,
            n => &self.others[n - 2],
        }
    }

    pub fn docset_mut_specialized(&mut self, ord: usize) -> &mut TDocSet {
        match ord {
            0 => &mut self.left,
            1 => &mut self.right,
            n => &mut self.others[n - 2],
        }
    }
}

impl<TDocSet: DocSet, TOtherDocSet: DocSet> Intersection<TDocSet, TOtherDocSet> {
    /// Positions all docsets on the first document of the intersection that is `>= candidate`,
    /// and returns it (or `TERMINATED`).
    ///
    /// Preconditions:
    /// - `left` is in a valid state and `left.doc() <= candidate`.
    /// - `right` and `others` are either in a valid state with `doc() < candidate`, or in the
    ///   invalid state left by a `seek_danger` call with a target `< candidate`. In both cases,
    ///   calling `seek_danger(candidate)` on them is legal.
    #[inline(always)]
    fn seek_from_candidate(&mut self, mut candidate: DocId) -> DocId {
        let (left, right) = (&mut self.left, &mut self.right);

        // Invariant:
        // - candidate is always <= to the next document in the intersection.
        // - candidate strictly increases at every occurence of the loop.
        //
        // Termination: candidate strictly increases.
        'outer: while candidate < TERMINATED {
            candidate = left.seek(candidate);

            // Left is positionned on `candidate`.
            debug_assert_eq!(left.doc(), candidate);

            if let SeekDangerResult::SeekLowerBound(seek_lower_bound) = right.seek_danger(candidate)
            {
                debug_assert!(
                    seek_lower_bound == TERMINATED || seek_lower_bound > candidate,
                    "seek_lower_bound {seek_lower_bound} must be greater than candidate \
                     {candidate}"
                );
                candidate = seek_lower_bound;
                continue;
            }

            // Left and right are positionned on `candidate`.
            debug_assert_eq!(right.doc(), candidate);

            for other in &mut self.others {
                if let SeekDangerResult::SeekLowerBound(seek_lower_bound) =
                    other.seek_danger(candidate)
                {
                    // One of the scorer does not match, let's restart at the top of the loop.
                    debug_assert!(
                        seek_lower_bound == TERMINATED || seek_lower_bound > candidate,
                        "seek_lower_bound {seek_lower_bound} must be greater than candidate \
                         {candidate}"
                    );
                    candidate = seek_lower_bound;
                    continue 'outer;
                }
            }

            // At this point all scorers are in a valid state, aligned on the next document in the
            // intersection.
            debug_assert!(self.others.iter().all(|docset| docset.doc() == candidate));
            return candidate;
        }

        // We make sure our docset is in a valid state.
        // In particular, we want .doc() to return TERMINATED.
        left.seek(TERMINATED);

        TERMINATED
    }
}

impl<TDocSet: DocSet, TOtherDocSet: DocSet> DocSet for Intersection<TDocSet, TOtherDocSet> {
    #[inline]
    fn advance(&mut self) -> DocId {
        // All docsets are aligned on `self.doc()`, so `self.doc() + 1` satisfies the
        // preconditions of `seek_from_candidate`.
        // No overflow: `self.doc() <= TERMINATED < u32::MAX`.
        let candidate = self.left.doc() + 1;
        self.seek_from_candidate(candidate)
    }

    fn seek(&mut self, target: DocId) -> DocId {
        let doc = self.left.doc();
        debug_assert!(target >= doc);
        let candidate = match self.state {
            IntersectionState::Positioned => {
                // `right` and `others` are aligned on `doc`. We need `target > doc` before
                // calling `seek_danger(target)` on them.
                // This also covers the terminated case, as `target <= TERMINATED`.
                if target <= doc {
                    return doc;
                }
                target
            }
            IntersectionState::Unpositioned => {
                self.state = IntersectionState::Positioned;
                let mut candidate = target.max(doc).max(self.right.doc());
                for other in &self.others {
                    candidate = candidate.max(other.doc());
                }
                candidate
            }
            IntersectionState::Danger => {
                self.state = IntersectionState::Positioned;
                target
            }
        };
        let doc = self.seek_from_candidate(candidate);
        debug_assert!(doc >= target);
        doc
    }

    /// Seeks to the target if necessary and checks if the target is an exact match.
    ///
    /// Some implementations may choose to advance past the target if beneficial for performance.
    /// The return value is `true` if the target is in the docset, and `false` otherwise.
    fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
        if self.state == IntersectionState::Unpositioned {
            let mut lower_bound = self.left.doc().max(self.right.doc());
            for other in &self.others {
                lower_bound = lower_bound.max(other.doc());
            }
            if lower_bound > target {
                return SeekDangerResult::SeekLowerBound(lower_bound);
            }
        }
        if let SeekDangerResult::SeekLowerBound(new_target) = self.left.seek_danger(target) {
            self.state = IntersectionState::Danger;
            return SeekDangerResult::SeekLowerBound(new_target);
        }
        if let SeekDangerResult::SeekLowerBound(new_target) = self.right.seek_danger(target) {
            self.state = IntersectionState::Danger;
            return SeekDangerResult::SeekLowerBound(new_target);
        }
        for docset in &mut self.others {
            if let SeekDangerResult::SeekLowerBound(new_target) = docset.seek_danger(target) {
                self.state = IntersectionState::Danger;
                return SeekDangerResult::SeekLowerBound(new_target);
            }
        }
        self.state = IntersectionState::Positioned;
        SeekDangerResult::Found
    }

    fn prefetch(&self, docs: &[DocId]) -> bool {
        let mut started = self.left.prefetch(docs) | self.right.prefetch(docs);
        for docset in &self.others {
            started |= docset.prefetch(docs);
        }
        started
    }

    fn seek_danger_batch(&mut self, docs: &[DocId], mask: &mut [TinySet]) -> DocId {
        if docs.is_empty() {
            return 0;
        }
        self.state = IntersectionState::Danger;
        let words = docs.len().div_ceil(64);
        let mut next_bound = self.left.seek_danger_batch(docs, mask);
        if mask[..words].iter().all(|w| w.is_empty()) {
            return next_bound;
        }
        next_bound = next_bound.max(self.right.seek_danger_batch(docs, mask));
        if mask[..words].iter().all(|w| w.is_empty()) {
            return next_bound;
        }
        for docset in &mut self.others {
            next_bound = next_bound.max(docset.seek_danger_batch(docs, mask));
            if mask[..words].iter().all(|w| w.is_empty()) {
                break;
            }
        }
        next_bound
    }

    fn is_empty_in_range(&mut self, start: DocId, end: DocId) -> bool {
        if start > end {
            return true;
        }
        self.state = IntersectionState::Danger;
        self.left.is_empty_in_range(start, end)
            || self.right.is_empty_in_range(start, end)
            || self
                .others
                .iter_mut()
                .any(|docset| docset.is_empty_in_range(start, end))
    }

    #[inline]
    fn doc(&self) -> DocId {
        self.left.doc()
    }

    fn size_hint(&self) -> u32 {
        estimate_intersection(
            [self.left.size_hint(), self.right.size_hint()]
                .into_iter()
                .chain(self.others.iter().map(DocSet::size_hint)),
            self.segment_num_docs,
        )
    }

    fn cost(&self) -> DocSetCost {
        let num_docs = f64::from(self.segment_num_docs.max(1));
        let left_cost = self.left.cost();
        let left_hint = self.left.size_hint();
        let mut remaining_candidates = f64::from(left_hint);
        let mut drive = left_cost.drive.0;

        // `seek_danger` probes `left`, then `right`, then `others`, short-circuiting on the first
        // miss. Weight each subsequent clause's per-doc probe by the probability that a candidate
        // survives earlier clauses, while keeping fixed per-call setup intact.
        let mut probe = left_cost.probe;
        let selectivity_of = |hint: u32| -> f64 {
            if hint == 0 {
                // Unknown size_hint (e.g. `ExistsDocSet`): don't zero out downstream probe costs.
                1.0
            } else {
                (f64::from(hint) / num_docs).clamp(0.0, 1.0)
            }
        };
        let mut pass_prob = selectivity_of(left_hint);

        let mut add_follower = |follower_cost: DocSetCost, follower_hint: u32| {
            let probe_work = (remaining_candidates * follower_cost.probe.scalar() as f64) as u64;
            drive = drive.saturating_add(probe_work);
            probe = probe.saturating_add(follower_cost.probe.scale_per_doc(pass_prob));
            let s = selectivity_of(follower_hint);
            remaining_candidates *= s;
            pass_prob *= s;
        };

        add_follower(self.right.cost(), self.right.size_hint());
        for other in &self.others {
            add_follower(other.cost(), other.size_hint());
        }

        DocSetCost::new(DriveCost(drive), probe)
    }

    fn count_including_deleted(&mut self) -> u32 {
        const DENSITY_THRESHOLD_INVERSE: u32 = 32;
        if self
            .left
            .size_hint()
            .saturating_mul(DENSITY_THRESHOLD_INVERSE)
            < self.segment_num_docs
        {
            // Sparse path: if the lead iterator covers less than ~3% of docs,
            // the block approach wastes time on mostly-empty blocks.
            self.count_including_deleted_sparse()
        } else {
            // Dense approach. We push documents into a block bitset to then
            // perform count using popcount.
            self.count_including_deleted_dense()
        }
    }
}

const EMPTY_BLOCK: [TinySet; BLOCK_NUM_TINYBITSETS] = [TinySet::EMPTY; BLOCK_NUM_TINYBITSETS];

/// ANDs `other` into `mask` in-place. Returns `true` if the result is all zeros.
#[inline]
pub(crate) fn and_blocks_and_return_is_empty(
    mask: &mut [TinySet; BLOCK_NUM_TINYBITSETS],
    update: &[TinySet; BLOCK_NUM_TINYBITSETS],
) -> bool {
    let mut all_empty = true;
    for (mask_tinyset, update_tinyset) in mask.iter_mut().zip(update.iter()) {
        *mask_tinyset = mask_tinyset.intersect(*update_tinyset);
        all_empty &= mask_tinyset.is_empty();
    }
    all_empty
}

impl<TDocSet: DocSet, TOtherDocSet: DocSet> Intersection<TDocSet, TOtherDocSet> {
    fn count_including_deleted_sparse(&mut self) -> u32 {
        let mut count = 0u32;
        let mut doc = self.doc();
        while doc != TERMINATED {
            count += 1;
            doc = self.advance();
        }
        count
    }

    /// Dense block-wise bitmask intersection count.
    ///
    /// Fills a 1024-doc window from each iterator, ANDs the bitmasks together,
    /// and popcounts the result. `fill_bitset_block` handles seeking tails forward
    /// when they lag behind the current block.
    fn count_including_deleted_dense(&mut self) -> u32 {
        let mut count = 0u32;
        let mut next_base = self.left.doc();

        while next_base < TERMINATED {
            let base = next_base;

            // Fill lead bitmask.
            let mut mask = EMPTY_BLOCK;
            next_base = next_base.max(self.left.fill_bitset_block(base, &mut mask));

            let mut tail_mask = EMPTY_BLOCK;
            next_base = next_base.max(self.right.fill_bitset_block(base, &mut tail_mask));

            if and_blocks_and_return_is_empty(&mut mask, &tail_mask) {
                continue;
            }
            // AND with each additional tail.
            for other in &mut self.others {
                let mut other_mask = EMPTY_BLOCK;
                next_base = next_base.max(other.fill_bitset_block(base, &mut other_mask));
                if and_blocks_and_return_is_empty(&mut mask, &other_mask) {
                    continue;
                }
            }

            for tinyset in &mask {
                count += tinyset.len();
            }
        }

        count
    }
}

impl<TScorer, TOtherScorer> Scorer for Intersection<TScorer, TOtherScorer>
where
    TScorer: Scorer,
    TOtherScorer: Scorer,
{
    #[inline]
    fn score(&mut self) -> Score {
        self.left.score()
            + self.right.score()
            + self.others.iter_mut().map(Scorer::score).sum::<Score>()
    }

    #[inline]
    fn constant_score(&self) -> Option<Score> {
        let mut sum = self.left.constant_score()? + self.right.constant_score()?;
        for other in &self.others {
            sum += other.constant_score()?;
        }
        Some(sum)
    }
}

/// Wraps a cheap inner scorer with one or more constant-score followers whose
/// `ProbeCost::prefers_batching()` is true.
///
/// Pulls candidate batches from `inner` (progressively ramping `64 -> 256 -> 1024`),
/// filters them in place via [`DocSet::seek_danger_batch`], and propagates inter-batch
/// skip horizons back to `inner.seek()`. Buffering disables per-doc `SeekLowerBound`
/// leapfrog skipping back into `inner`, so in-memory docsets with zero setup cost stay
/// on scalar [`Intersection`].
pub(crate) struct BatchFilteredScorer {
    inner: UnpositionedScorer,
    batch_filters: Vec<UnpositionedScorer>,
    inner_const_score: Option<Score>,
    filter_score: Score,
    segment_num_docs: u32,
    ramp: BatchSizeRamp,
    buf: CandidateBuffer,
    next_inner_seek: DocId,
    current: (DocId, Score),
    positioned: bool,
}

impl BatchFilteredScorer {
    pub(crate) fn new(
        inner: Box<dyn Scorer>,
        batch_filters: Vec<UnpositionedScorer>,
        segment_num_docs: u32,
    ) -> Self {
        let mut s = Self::new_unpositioned(
            UnpositionedScorer::from_positioned(inner),
            batch_filters,
            segment_num_docs,
        );
        if s.current.0 != TERMINATED {
            s.refill();
        }
        s
    }

    pub(crate) fn new_unpositioned(
        inner: UnpositionedScorer,
        batch_filters: Vec<UnpositionedScorer>,
        segment_num_docs: u32,
    ) -> Self {
        let inner_const_score = inner.constant_score();
        let filter_score: Score = batch_filters
            .iter()
            .map(|f| {
                f.constant_score()
                    .expect("BatchFilteredScorer filters must have constant_score")
            })
            .sum();
        let empty = inner.is_empty() || batch_filters.iter().any(UnpositionedScorer::is_empty);
        let start_bound = if empty {
            TERMINATED
        } else {
            batch_filters
                .iter()
                .map(UnpositionedScorer::lower_bound)
                .fold(inner.lower_bound(), DocId::max)
        };
        let initial_score = inner_const_score.map_or(0.0, |s| s + filter_score);
        Self {
            inner,
            batch_filters,
            inner_const_score,
            filter_score,
            segment_num_docs,
            ramp: BatchSizeRamp::Small,
            buf: CandidateBuffer::default(),
            next_inner_seek: if empty { TERMINATED } else { start_bound },
            current: (start_bound, initial_score),
            positioned: empty,
        }
    }

    #[inline]
    fn score_for_buf_idx(&self, idx: usize) -> Score {
        match self.inner_const_score {
            Some(score) => score + self.filter_score,
            None => self.buf.scores[idx] + self.filter_score,
        }
    }

    fn refill(&mut self) {
        self.positioned = true;
        self.buf.clear();
        let has_var_score = self.inner_const_score.is_none();
        let mut mask = [TinySet::EMPTY; BLOCK_NUM_TINYBITSETS];
        let mut fill_chunk = [0u32; COLLECT_BLOCK_BUFFER_LEN];

        loop {
            if self.next_inner_seek >= TERMINATED {
                self.inner.position_at(TERMINATED);
                self.buf.end = TERMINATED;
                self.current.0 = TERMINATED;
                return;
            }
            let mut doc = self.inner.position_at(self.next_inner_seek);
            if doc == TERMINATED {
                self.buf.end = TERMINATED;
                self.current.0 = TERMINATED;
                return;
            }
            let target_len = self.ramp.limit();
            self.ramp.promote();
            self.buf.docs.clear();
            let inner = self.inner.positioned_mut();
            if has_var_score {
                self.buf.scores.clear();
                while doc != TERMINATED && self.buf.docs.len() < target_len {
                    self.buf.docs.push(doc);
                    self.buf.scores.push(inner.score());
                    doc = inner.advance();
                }
            } else {
                while self.buf.docs.len() + COLLECT_BLOCK_BUFFER_LEN <= target_len {
                    let count = inner.fill_buffer(&mut fill_chunk);
                    if count == 0 {
                        break;
                    }
                    self.buf.docs.extend_from_slice(&fill_chunk[..count]);
                    if count < fill_chunk.len() {
                        break;
                    }
                }
            }

            let n = self.buf.docs.len();
            if n == 0 {
                self.buf.end = TERMINATED;
                self.current.0 = TERMINATED;
                return;
            }
            let words = n.div_ceil(64);
            fill_all_candidates_mask(n, &mut mask);
            let mut next_bound = self.buf.docs[n - 1].saturating_add(1).min(TERMINATED);
            for filter in &mut self.batch_filters {
                let bound = filter.seek_danger_batch(&self.buf.docs, &mut mask[..words]);
                next_bound = next_bound.max(bound);
                if mask[..words].iter().all(|w| w.is_empty()) {
                    break;
                }
            }
            self.next_inner_seek = self.next_inner_seek.max(next_bound);

            let mut write = 0usize;
            for (word_idx, &word) in mask[..words].iter().enumerate() {
                let base = word_idx * 64;
                for bit in word {
                    let i = base + bit as usize;
                    self.buf.docs[write] = self.buf.docs[i];
                    if has_var_score {
                        self.buf.scores[write] = self.buf.scores[i];
                    }
                    write += 1;
                }
            }
            self.buf.docs.truncate(write);
            if has_var_score {
                self.buf.scores.truncate(write);
            }
            if write > 0 {
                self.buf.end = self.next_inner_seek.max(self.inner.lower_bound());
                self.current = (self.buf.docs[0], self.score_for_buf_idx(0));
                return;
            }
        }
    }
}

impl DocSet for BatchFilteredScorer {
    #[inline]
    fn advance(&mut self) -> DocId {
        if self.current.0 == TERMINATED {
            return TERMINATED;
        }
        if !self.positioned {
            self.refill();
            return self.current.0;
        }
        self.buf.idx += 1;
        if self.buf.idx < self.buf.docs.len() {
            self.current = (
                self.buf.docs[self.buf.idx],
                self.score_for_buf_idx(self.buf.idx),
            );
            return self.current.0;
        }
        self.refill();
        self.current.0
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.positioned && target <= self.current.0 {
            return self.current.0;
        }
        if target >= TERMINATED {
            self.buf.clear();
            self.buf.end = TERMINATED;
            self.next_inner_seek = TERMINATED;
            self.inner.position_at(TERMINATED);
            self.current.0 = TERMINATED;
            self.positioned = true;
            return TERMINATED;
        }
        if self.positioned && target < self.buf.end {
            if let Some(&last_buf) = self.buf.docs.last() {
                if target <= last_buf {
                    let rel = self.buf.remaining().partition_point(|&d| d < target);
                    self.buf.idx += rel;
                    self.current = (
                        self.buf.docs[self.buf.idx],
                        self.score_for_buf_idx(self.buf.idx),
                    );
                    return self.current.0;
                }
            }
        }
        self.next_inner_seek = self.next_inner_seek.max(target);
        if self.next_inner_seek >= TERMINATED {
            self.buf.clear();
            self.buf.end = TERMINATED;
            self.inner.position_at(TERMINATED);
            self.current.0 = TERMINATED;
            self.positioned = true;
            return TERMINATED;
        }
        self.refill();
        self.current.0
    }

    fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
        if target >= TERMINATED || self.current.0 == TERMINATED {
            return SeekDangerResult::SeekLowerBound(TERMINATED);
        }
        if let Some((result, score)) = self.buf.seek_danger_within(target) {
            if result == SeekDangerResult::Found {
                self.current = (
                    target,
                    match self.inner_const_score {
                        Some(s) => s + self.filter_score,
                        None => score.unwrap_or(0.0) + self.filter_score,
                    },
                );
            }
            return result;
        }
        self.buf.clear();
        if let SeekDangerResult::SeekLowerBound(new_target) = self.inner.seek_danger(target) {
            if new_target == TERMINATED {
                self.current.0 = TERMINATED;
            }
            self.next_inner_seek = self.next_inner_seek.max(new_target);
            return SeekDangerResult::SeekLowerBound(new_target);
        }
        for filter in &mut self.batch_filters {
            if let SeekDangerResult::SeekLowerBound(new_target) = filter.seek_danger(target) {
                if new_target == TERMINATED {
                    self.current.0 = TERMINATED;
                }
                self.next_inner_seek = self.next_inner_seek.max(new_target);
                return SeekDangerResult::SeekLowerBound(new_target);
            }
        }
        let score = match self.inner_const_score {
            Some(s) => s + self.filter_score,
            None => self.inner.positioned_mut().score() + self.filter_score,
        };
        self.current = (target, score);
        self.positioned = true;
        self.next_inner_seek = self.next_inner_seek.max(target.saturating_add(1));
        SeekDangerResult::Found
    }

    fn prefetch(&self, docs: &[DocId]) -> bool {
        let mut started = self.inner.prefetch(docs);
        for filter in &self.batch_filters {
            started |= filter.prefetch(docs);
        }
        started
    }

    fn seek_danger_batch(&mut self, docs: &[DocId], mask: &mut [TinySet]) -> DocId {
        if docs.is_empty() {
            return 0;
        }
        if self.current.0 == TERMINATED {
            mask[..docs.len().div_ceil(64)].fill(TinySet::EMPTY);
            return TERMINATED;
        }
        let inner = &mut self.inner;
        let batch_filters = &mut self.batch_filters;
        let next_inner_seek = &mut self.next_inner_seek;
        self.buf
            .seek_danger_batch_with_fallback(docs, mask, |suffix, sub_mask| {
                let words = suffix.len().div_ceil(64);
                let mut next_bound = inner.seek_danger_batch(suffix, sub_mask);
                for filter in batch_filters.iter_mut() {
                    if sub_mask[..words].iter().all(|w| w.is_empty()) {
                        break;
                    }
                    next_bound = next_bound.max(filter.seek_danger_batch(suffix, sub_mask));
                }
                *next_inner_seek = (*next_inner_seek).max(next_bound);
                next_bound
            })
    }

    fn is_empty_in_range(&mut self, start: DocId, end: DocId) -> bool {
        if self.current.0 == TERMINATED {
            return true;
        }
        if let Some(empty) = self.buf.is_empty_in_range_within(start, end) {
            return empty;
        }
        let effective_start = start.max(self.buf.end);
        self.inner.is_empty_in_range(effective_start, end)
            || self
                .batch_filters
                .iter_mut()
                .any(|filter| filter.is_empty_in_range(effective_start, end))
    }

    #[inline]
    fn doc(&self) -> DocId {
        self.current.0
    }

    fn size_hint(&self) -> u32 {
        estimate_intersection(
            std::iter::once(self.inner.size_hint())
                .chain(self.batch_filters.iter().map(UnpositionedScorer::size_hint)),
            self.segment_num_docs,
        )
    }

    fn cost(&self) -> DocSetCost {
        let num_docs = f64::from(self.segment_num_docs.max(1));
        let inner_cost = self.inner.cost();
        let inner_hint = self.inner.size_hint();
        let mut remaining_candidates = f64::from(inner_hint);
        let mut drive = inner_cost.drive.0;
        let mut probe: ProbeCost = inner_cost.probe;
        let selectivity_of = |hint: u32| -> f64 {
            if hint == 0 {
                1.0
            } else {
                (f64::from(hint) / num_docs).clamp(0.0, 1.0)
            }
        };
        let mut pass_prob = selectivity_of(inner_hint);

        for filter in &self.batch_filters {
            let f_cost = filter.cost();
            let cands = remaining_candidates.ceil() as u64;
            let batches = cands.div_ceil(u64::from(BLOCK_WINDOW));
            let batch_work = batches
                .saturating_mul(f_cost.probe.setup.0)
                .saturating_add(cands.saturating_mul(f_cost.probe.per_doc.0));
            drive = drive.saturating_add(batch_work);
            probe = probe.saturating_add(f_cost.probe.scale_per_doc(pass_prob));
            let s = selectivity_of(filter.size_hint());
            remaining_candidates *= s;
            pass_prob *= s;
        }
        DocSetCost::new(DriveCost(drive), probe)
    }
}

impl Scorer for BatchFilteredScorer {
    #[inline]
    fn score(&mut self) -> Score {
        self.current.1
    }

    #[inline]
    fn constant_score(&self) -> Option<Score> {
        self.inner_const_score.map(|s| s + self.filter_score)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::Intersection;
    use crate::collector::Count;
    use crate::docset::{DocSet, SeekDangerResult, TERMINATED};
    use crate::postings::tests::test_skip_against_unoptimized;
    use crate::query::{QueryParser, Scorer, VecDocSet};
    use crate::schema::{Schema, TEXT};
    use crate::{DocId, Index, Score};

    #[test]
    fn test_intersection() {
        {
            let left = VecDocSet::from(vec![1, 3, 9]);
            let right = VecDocSet::from(vec![3, 4, 9, 18]);
            let mut intersection = Intersection::new(vec![left, right], 10);
            assert_eq!(intersection.doc(), 3);
            assert_eq!(intersection.advance(), 9);
            assert_eq!(intersection.doc(), 9);
            assert_eq!(intersection.advance(), TERMINATED);
        }
        {
            let a = VecDocSet::from(vec![1, 3, 9]);
            let b = VecDocSet::from(vec![3, 4, 9, 18]);
            let c = VecDocSet::from(vec![1, 5, 9, 111]);
            let mut intersection = Intersection::new(vec![a, b, c], 10);
            assert_eq!(intersection.doc(), 9);
            assert_eq!(intersection.advance(), TERMINATED);
        }
    }

    #[test]
    fn test_intersection_zero() {
        let left = VecDocSet::from(vec![0]);
        let right = VecDocSet::from(vec![0]);
        let mut intersection = Intersection::new(vec![left, right], 10);
        assert_eq!(intersection.doc(), 0);
        assert_eq!(intersection.advance(), TERMINATED);
    }

    #[test]
    fn test_intersection_skip() {
        let left = VecDocSet::from(vec![0, 1, 2, 4]);
        let right = VecDocSet::from(vec![2, 5]);
        let mut intersection = Intersection::new(vec![left, right], 10);
        assert_eq!(intersection.seek(2), 2);
        assert_eq!(intersection.doc(), 2);
    }

    #[test]
    fn test_intersection_skip_against_unoptimized() {
        test_skip_against_unoptimized(
            || {
                let left = VecDocSet::from(vec![4]);
                let right = VecDocSet::from(vec![2, 5]);
                Box::new(Intersection::new(vec![left, right], 10))
            },
            vec![0, 2, 4, 5, 6],
        );
        test_skip_against_unoptimized(
            || {
                let mut left = VecDocSet::from(vec![1, 4, 5, 6]);
                let mut right = VecDocSet::from(vec![2, 5, 10]);
                left.advance();
                right.advance();
                Box::new(Intersection::new(vec![left, right], 10))
            },
            vec![0, 1, 2, 3, 4, 5, 6, 7, 10, 11],
        );
        test_skip_against_unoptimized(
            || {
                Box::new(Intersection::new(
                    vec![
                        VecDocSet::from(vec![1, 4, 5, 6]),
                        VecDocSet::from(vec![1, 2, 5, 6]),
                        VecDocSet::from(vec![1, 4, 5, 6]),
                        VecDocSet::from(vec![1, 5, 6]),
                        VecDocSet::from(vec![2, 4, 5, 7, 8]),
                    ],
                    10,
                ))
            },
            vec![0, 1, 2, 3, 4, 5, 6, 7, 10, 11],
        );
    }

    #[test]
    fn test_intersection_empty() {
        let a = VecDocSet::from(vec![1, 3]);
        let b = VecDocSet::from(vec![1, 4]);
        let c = VecDocSet::from(vec![3, 9]);
        let intersection = Intersection::new(vec![a, b, c], 10);
        assert_eq!(intersection.doc(), TERMINATED);
    }

    #[test]
    fn test_intersection_abc() {
        let a = VecDocSet::from(vec![2, 3, 6]);
        let b = VecDocSet::from(vec![1, 3, 5]);
        let c = VecDocSet::from(vec![1, 3, 5]);
        let mut intersection = Intersection::new(vec![c, b, a], 10);
        let mut docs = Vec::new();
        use crate::DocSet;
        while intersection.doc() != TERMINATED {
            docs.push(intersection.doc());
            intersection.advance();
        }
        assert_eq!(&docs, &[3]);
    }

    #[test]
    fn test_intersection_termination() {
        use crate::query::score_combiner::DoNothingCombiner;
        use crate::query::{BufferedUnionScorer, ConstScorer, VecDocSet};

        let a1 = ConstScorer::new(VecDocSet::from(vec![0u32, 10000]), 1.0);
        let a2 = ConstScorer::new(VecDocSet::from(vec![0u32, 10000]), 1.0);

        let mut b_scorers = vec![];
        for _ in 0..2 {
            // Union matches 0 and 10000.
            b_scorers.push(ConstScorer::new(VecDocSet::from(vec![0, 10000]), 1.0));
        }
        // That's the union of two scores matching 0, and 10_000.
        let union = BufferedUnionScorer::build(b_scorers, DoNothingCombiner::default, 30000);

        // Mismatching scorer: matches 0 and 20000. We then append more docs at the end to ensure it
        // is last.
        let mut m_docs = vec![0, 20000];
        for i in 30000..30100 {
            m_docs.push(i);
        }
        let m = ConstScorer::new(VecDocSet::from(m_docs), 1.0);

        // Costs: A1=2, A2=2, Union=4, M=102.
        // Sorted: A1, A2, Union, M.
        // Left=A1, Right=A2, Others=[Union, M].
        let mut intersection = crate::query::intersect_scorers(
            vec![Box::new(a1), Box::new(a2), Box::new(union), Box::new(m)],
            40000,
        );

        while intersection.doc() != TERMINATED {
            intersection.advance();
        }
    }

    // Strategy to generate sorted and deduplicated vectors of u32 document IDs
    fn sorted_deduped_vec(max_val: u32, max_size: usize) -> impl Strategy<Value = Vec<u32>> {
        prop::collection::vec(0..max_val, 0..max_size).prop_map(|mut vec| {
            vec.sort();
            vec.dedup();
            vec
        })
    }

    proptest! {
        #[test]
        fn prop_test_intersection_consistency(
            a in sorted_deduped_vec(100, 10),
            b in sorted_deduped_vec(100, 10),
            num_docs in 100u32..500u32
        ) {
            let left = VecDocSet::from(a.clone());
            let right = VecDocSet::from(b.clone());
            let mut intersection = Intersection::new(vec![left, right], num_docs);

            let expected: Vec<u32> = a.iter()
                .cloned()
                .filter(|doc| b.contains(doc))
                .collect();

            for expected_doc in expected {
                assert_eq!(intersection.doc(), expected_doc);
                intersection.advance();
            }
            assert_eq!(intersection.doc(), TERMINATED);
        }
    }

    proptest! {
        #[test]
        fn prop_test_intersection_seek(
            a in sorted_deduped_vec(200, 60),
            b in sorted_deduped_vec(200, 60),
            c in sorted_deduped_vec(200, 60),
            // Each step is either a seek (to `doc + delta`) or an advance (`None`).
            steps in prop::collection::vec(prop::option::of(0u32..30u32), 0..20),
        ) {
            let expected: Vec<u32> = a.iter()
                .cloned()
                .filter(|doc| b.contains(doc) && c.contains(doc))
                .collect();
            let mut intersection = Intersection::new(
                vec![
                    VecDocSet::from(a.clone()),
                    VecDocSet::from(b.clone()),
                    VecDocSet::from(c.clone()),
                ],
                200,
            );
            for step in steps {
                let doc = intersection.doc();
                if doc == TERMINATED {
                    break;
                }
                let (returned_doc, expected_doc) = match step {
                    Some(delta) => {
                        let target = doc + delta;
                        let expected_doc = expected.iter().cloned().find(|&expected_doc| expected_doc >= target)
                            .unwrap_or(TERMINATED);
                        (intersection.seek(target), expected_doc)
                    }
                    None => {
                        let expected_doc = expected.iter().cloned().find(|&expected_doc| expected_doc > doc)
                            .unwrap_or(TERMINATED);
                        (intersection.advance(), expected_doc)
                    }
                };
                prop_assert_eq!(returned_doc, expected_doc);
                prop_assert_eq!(intersection.doc(), expected_doc);
            }
        }
    }

    proptest! {
        #[test]
        fn prop_test_count_including_deleted_matches_default(
            a in sorted_deduped_vec(1200, 400),
            b in sorted_deduped_vec(1200, 400),
            c in sorted_deduped_vec(1200, 400),
            num_docs in 1200u32..2000u32,
        ) {
            // Compute expected count via set intersection.
            let expected: u32 = a.iter()
                .filter(|doc| b.contains(doc) && c.contains(doc))
                .count() as u32;

            // Test count_including_deleted (dense path).
            let make_intersection = || {
                Intersection::new(
                    vec![
                        VecDocSet::from(a.clone()),
                        VecDocSet::from(b.clone()),
                        VecDocSet::from(c.clone()),
                    ],
                    num_docs,
                )
            };

            let mut intersection = make_intersection();
            let count = intersection.count_including_deleted();
            prop_assert_eq!(count, expected,
                "count_including_deleted mismatch: a={:?}, b={:?}, c={:?}", a, b, c);
        }
    }

    #[test]
    fn test_count_including_deleted_two_way() {
        let left = VecDocSet::from(vec![1, 3, 9]);
        let right = VecDocSet::from(vec![3, 4, 9, 18]);
        let mut intersection = Intersection::new(vec![left, right], 100);
        assert_eq!(intersection.count_including_deleted(), 2);
    }

    #[test]
    fn test_count_including_deleted_empty() {
        let a = VecDocSet::from(vec![1, 3]);
        let b = VecDocSet::from(vec![1, 4]);
        let c = VecDocSet::from(vec![3, 9]);
        let mut intersection = Intersection::new(vec![a, b, c], 100);
        assert_eq!(intersection.count_including_deleted(), 0);
    }

    /// Test with enough documents to exercise the dense path (>= num_docs/32).
    #[test]
    fn test_count_including_deleted_dense_path() {
        // Create dense docsets: many docs relative to segment size.
        let docs_a: Vec<u32> = (0..2000).step_by(2).collect(); // even numbers 0..2000
        let docs_b: Vec<u32> = (0..2000).step_by(3).collect(); // multiples of 3
        let expected = docs_a.iter().filter(|d| *d % 3 == 0).count() as u32;

        let a = VecDocSet::from(docs_a);
        let b = VecDocSet::from(docs_b);
        let mut intersection = Intersection::new(vec![a, b], 2000);
        assert_eq!(intersection.count_including_deleted(), expected);
    }

    /// Test that spans multiple blocks (>1024 docs).
    #[test]
    fn test_count_including_deleted_multi_block() {
        let docs_a: Vec<u32> = (0..5000).collect();
        let docs_b: Vec<u32> = (0..5000).step_by(7).collect();
        let expected = docs_b.len() as u32; // all of b is in a

        let a = VecDocSet::from(docs_a);
        let b = VecDocSet::from(docs_b);
        let mut intersection = Intersection::new(vec![a, b], 5000);
        assert_eq!(intersection.count_including_deleted(), expected);
    }

    #[test]
    fn test_bug_2811_intersection_candidate_should_increase() {
        let mut schema_builder = Schema::builder();
        let text_field = schema_builder.add_text_field("text", TEXT);
        let schema = schema_builder.build();

        let index = Index::create_in_ram(schema);
        let mut writer = index.writer_for_tests().unwrap();
        writer
            .add_document(doc!(text_field=>"hello happy tax"))
            .unwrap();
        writer.add_document(doc!(text_field=>"hello")).unwrap();
        writer.add_document(doc!(text_field=>"hello")).unwrap();
        writer.add_document(doc!(text_field=>"happy tax")).unwrap();

        writer.commit().unwrap();
        let query_parser = QueryParser::for_index(&index, Vec::new());
        let query = query_parser
            .parse_query(r#"+text:hello +text:"happy tax""#)
            .unwrap();
        let searcher = index.reader().unwrap().searcher();
        let c = searcher.search(&*query, &Count).unwrap();
        assert_eq!(c, 1);
    }

    #[test]
    fn intersection_orders_followers_by_probe_cost_and_propagates_cost() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        use crate::docset::{DocSetCost, DriveCost, ProbeCost, ProbePerDocCost, ProbeSetupCost};

        struct ProbeCountingScorer {
            inner: VecDocSet,
            cost: DocSetCost,
            probes: Arc<AtomicUsize>,
        }

        impl DocSet for ProbeCountingScorer {
            fn advance(&mut self) -> DocId {
                self.inner.advance()
            }
            fn seek(&mut self, target: DocId) -> DocId {
                self.inner.seek(target)
            }
            fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
                self.probes.fetch_add(1, Ordering::Relaxed);
                self.inner.seek_danger(target)
            }
            fn doc(&self) -> DocId {
                self.inner.doc()
            }
            fn size_hint(&self) -> u32 {
                self.inner.size_hint()
            }
            fn cost(&self) -> DocSetCost {
                self.cost
            }
        }

        impl Scorer for ProbeCountingScorer {
            fn score(&mut self) -> Score {
                1.0
            }
        }

        // Driver yields 100 docs (0..100). Cheap follower matches only multiples of 10 (10% hit
        // rate) with higher drive cost than expensive follower's low probe-setup test, while the
        // expensive follower matches 50% of docs with high-setup probe cost.
        // Regardless of input order, the cheap selective follower must be probed first so the
        // expensive follower only sees the ~10 surviving candidates instead of all 100.
        for reverse in [false, true] {
            let cheap_probes = Arc::new(AtomicUsize::new(0));
            let expensive_probes = Arc::new(AtomicUsize::new(0));

            let driver = Box::new(ProbeCountingScorer {
                inner: VecDocSet::from((0..100).collect::<Vec<_>>()),
                cost: DocSetCost::new(DriveCost(100), ProbeCost::TERM),
                probes: Arc::new(AtomicUsize::new(0)),
            }) as Box<dyn Scorer>;
            let cheap = Box::new(ProbeCountingScorer {
                inner: VecDocSet::from((0..100).step_by(10).collect::<Vec<_>>()),
                cost: DocSetCost::new(DriveCost(5_000), ProbeCost::BITSET),
                probes: Arc::clone(&cheap_probes),
            }) as Box<dyn Scorer>;
            let expensive = Box::new(ProbeCountingScorer {
                inner: VecDocSet::from((0..100).step_by(2).collect::<Vec<_>>()),
                cost: DocSetCost::new(
                    DriveCost(1_500),
                    ProbeCost::new(ProbeSetupCost(300), ProbePerDocCost(15)),
                ),
                probes: Arc::clone(&expensive_probes),
            }) as Box<dyn Scorer>;

            let scorers = if reverse {
                vec![expensive, cheap, driver]
            } else {
                vec![driver, expensive, cheap]
            };
            let mut inter = crate::query::intersect_scorers(scorers, 1_000);

            // Composite `Intersection::cost()` must retain the expensive follower's setup cost
            // so outer WAND scorers still know probing this composite filter is expensive.
            let composite_cost = inter.cost();
            assert!(
                composite_cost.probe.prefers_batching(),
                "reverse={reverse}: expected setup cost to propagate, got {:?}",
                composite_cost.probe
            );
            assert!(
                composite_cost.probe.scalar() >= 300,
                "reverse={reverse}: expected high scalar probe cost, got {:?}",
                composite_cost.probe
            );

            let mut matched = Vec::new();
            while inter.doc() != TERMINATED {
                matched.push(inter.doc());
                inter.advance();
            }
            assert_eq!(matched, (0..100).step_by(10).collect::<Vec<_>>());
            assert!(
                expensive_probes.load(Ordering::Relaxed) <= 15,
                "reverse={reverse}: expensive follower should only probe cheap survivors, got {} \
                 (cheap={})",
                expensive_probes.load(Ordering::Relaxed),
                cheap_probes.load(Ordering::Relaxed),
            );
        }
    }

    #[test]
    fn unpositioned_composite_intersection_and_batch_filtered_positioning() {
        use proptest::prelude::*;

        use super::{intersect_candidate_scorers, intersect_scorers_unpositioned};
        use crate::docset::{DocSetCost, DriveCost, ProbeCost, ProbePerDocCost, ProbeSetupCost};
        use crate::query::UnpositionedScorer;

        /// Test scorer that mimics leaf fast-field unpositioned docsets: reports `doc() == 0`
        /// until explicitly positioned via `seek`, even when doc `0` is not a match, and
        /// `debug_assert!`s that `advance()` is never called before positioning.
        struct DeferredLeafScorer {
            inner: VecDocSet,
            cost: DocSetCost,
            positioned: bool,
        }

        impl DeferredLeafScorer {
            fn new_unpositioned(docs: Vec<DocId>, cost: DocSetCost) -> UnpositionedScorer {
                let empty = docs.is_empty();
                UnpositionedScorer::from_unpositioned(Box::new(Self {
                    inner: VecDocSet::from(docs),
                    cost,
                    positioned: empty,
                }))
            }

            fn new_positioned(docs: Vec<DocId>, cost: DocSetCost) -> UnpositionedScorer {
                UnpositionedScorer::from_positioned(Box::new(Self {
                    inner: VecDocSet::from(docs),
                    cost,
                    positioned: true,
                }))
            }
        }

        impl DocSet for DeferredLeafScorer {
            fn advance(&mut self) -> DocId {
                debug_assert!(self.positioned, "advance() called on unpositioned leaf");
                self.inner.advance()
            }

            fn seek(&mut self, target: DocId) -> DocId {
                self.positioned = true;
                let doc = self.inner.doc();
                if doc < target {
                    self.inner.seek(target)
                } else {
                    doc
                }
            }

            fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
                let res = self.inner.seek_danger(target);
                if res == SeekDangerResult::Found {
                    self.positioned = true;
                }
                res
            }

            fn doc(&self) -> DocId {
                if self.positioned {
                    self.inner.doc()
                } else {
                    0
                }
            }

            fn size_hint(&self) -> u32 {
                self.inner.size_hint()
            }

            fn cost(&self) -> DocSetCost {
                self.cost
            }
        }

        impl Scorer for DeferredLeafScorer {
            fn score(&mut self) -> Score {
                1.0
            }

            fn constant_score(&self) -> Option<Score> {
                Some(1.0)
            }
        }

        fn drain_scorer(mut scorer: Box<dyn Scorer>) -> Vec<DocId> {
            let mut out = Vec::new();
            while scorer.doc() != TERMINATED {
                out.push(scorer.doc());
                scorer.advance();
            }
            out
        }

        let cost_of = |drive: u64, batch_probe: bool| {
            let probe = if batch_probe {
                ProbeCost::new(ProbeSetupCost(300), ProbePerDocCost(10))
            } else {
                ProbeCost::FAST_FIELD
            };
            DocSetCost::new(DriveCost(drive), probe)
        };

        let arb_docs = prop::collection::btree_set(0u32..32, 0..16)
            .prop_map(|s| s.into_iter().collect::<Vec<_>>());
        let arb_spec = (arb_docs, any::<bool>(), any::<bool>(), 10u64..500);

        proptest!(ProptestConfig::with_cases(128), |(
            inner_specs in prop::collection::vec(arb_spec.clone(), 2..=4),
            outer_spec in arb_spec,
        )| {
            let make = |(docs, unpos, batch, drive): &(Vec<DocId>, bool, bool, u64)| {
                let cost = cost_of(*drive, *batch);
                if *unpos {
                    DeferredLeafScorer::new_unpositioned(docs.clone(), cost)
                } else {
                    DeferredLeafScorer::new_positioned(docs.clone(), cost)
                }
            };

            let inner_expected: Vec<DocId> = (0..32u32)
                .filter(|d| inner_specs.iter().all(|(docs, ..)| docs.binary_search(d).is_ok()))
                .collect();
            let outer_expected: Vec<DocId> = inner_expected
                .iter()
                .copied()
                .filter(|d| outer_spec.0.binary_search(d).is_ok())
                .collect();

            // 1. Direct `intersect_scorers_unpositioned` -> `.into_positioned()`.
            let unpos = intersect_scorers_unpositioned(
                inner_specs.iter().map(make).collect(),
                32,
            );
            prop_assert_eq!(drain_scorer(unpos.into_positioned()), inner_expected.clone());

            // 2. Calling `seek(lower_bound)` directly on the unpositioned composite (including
            //    `seek(0)` on `BatchFilteredScorer::new_unpositioned` with unpositioned `inner`).
            let mut raw = intersect_scorers_unpositioned(
                inner_specs.iter().map(make).collect(),
                32,
            )
            .into_raw_unpositioned();
            let start = raw.doc();
            if start != TERMINATED {
                raw.seek(start);
            }
            prop_assert_eq!(drain_scorer(raw), inner_expected.clone());

            // 3. Direct `intersect_candidate_scorers`.
            let direct = intersect_candidate_scorers(
                inner_specs.iter().map(make).collect(),
                32,
            );
            prop_assert_eq!(drain_scorer(direct), inner_expected);

            // 4. Nesting the unpositioned composite (which may have `lower_bound() > 0` while
            //    unpositioned) inside an outer `intersect_candidate_scorers`.
            let composite = intersect_scorers_unpositioned(
                inner_specs.iter().map(make).collect(),
                32,
            );
            let nested = intersect_candidate_scorers(vec![composite, make(&outer_spec)], 32);
            prop_assert_eq!(drain_scorer(nested), outer_expected);
        });
    }
}
