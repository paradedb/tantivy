use common::TinySet;

use super::size_hint::estimate_intersection;
use crate::docset::{
    DocSet, DocSetCost, DriveCost, SeekDangerResult, BLOCK_NUM_TINYBITSETS, TERMINATED,
};
use crate::query::term_query::TermScorer;
use crate::query::{EmptyScorer, Scorer, UnpositionedScorer};
use crate::{DocId, Score};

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
        });
    }
    Box::new(Intersection {
        left,
        right,
        others: scorers,
        segment_num_docs,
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
    box_intersection_pair(positioned, segment_num_docs)
}

pub(crate) fn intersect_candidate_scorers(
    scorers: Vec<UnpositionedScorer>,
    segment_num_docs: u32,
) -> Box<dyn Scorer> {
    intersect_scalar_positioned(scorers, segment_num_docs)
}

/// Returns the intersection scorer.
///
/// The score associated with the documents is the sum of the
/// score of the `Scorer`s given in argument.
///
/// For better performance, the function uses a
/// specialized implementation if the two
/// shortest scorers are `TermScorer`s.
///
/// num_docs_segment is the number of documents in the segment. It is used for estimating the
/// `size_hint` of the intersection.
pub fn intersect_scorers(
    scorers: Vec<Box<dyn Scorer>>,
    segment_num_docs: u32,
) -> Box<dyn Scorer> {
    intersect_candidate_scorers(
        scorers
            .into_iter()
            .map(UnpositionedScorer::from_positioned)
            .collect(),
        segment_num_docs,
    )
}

/// Creates a `DocSet` that iterate through the intersection of two or more `DocSet`s.
pub struct Intersection<TDocSet: DocSet, TOtherDocSet: DocSet = Box<dyn Scorer>> {
    left: TDocSet,
    right: TDocSet,
    others: Vec<TOtherDocSet>,
    segment_num_docs: u32,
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
        // `right` and `others` are aligned on `doc`. We need `target > doc` before calling
        // `seek_danger(target)` on them.
        // This also covers the terminated case, as `target <= TERMINATED`.
        if target <= doc {
            return doc;
        }
        let doc = self.seek_from_candidate(target);
        debug_assert!(doc >= target);
        doc
    }

    /// Seeks to the target if necessary and checks if the target is an exact match.
    ///
    /// Some implementations may choose to advance past the target if beneficial for performance.
    /// The return value is `true` if the target is in the docset, and `false` otherwise.
    fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
        if let SeekDangerResult::SeekLowerBound(new_target) = self.left.seek_danger(target) {
            return SeekDangerResult::SeekLowerBound(new_target);
        }
        if let SeekDangerResult::SeekLowerBound(new_target) = self.right.seek_danger(target) {
            return SeekDangerResult::SeekLowerBound(new_target);
        }
        for docset in &mut self.others {
            if let SeekDangerResult::SeekLowerBound(new_target) = docset.seek_danger(target) {
                return SeekDangerResult::SeekLowerBound(new_target);
            }
        }
        SeekDangerResult::Found
    }

    fn is_empty_in_range(&mut self, start: DocId, end: DocId) -> bool {
        if start > end {
            return true;
        }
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
}
