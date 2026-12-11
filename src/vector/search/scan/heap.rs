//! Tie-broken top-k hits, their ordering key, and the heaps that keep one hit per slot identity.

use rustc_hash::FxHashMap;

use crate::collector::sort_key::{Comparator, NaturalComparator};
use crate::collector::{compare_for_top_k, ComparableDoc, SegmentSortKeyComputer, TopNComputer};
use crate::vector::search::scan::bound::{ByGroup, ByRow, GroupKey};
use crate::{DocAddress, DocId, Score, SegmentOrdinal};

/// The settled result.
pub(in crate::vector) type TieBreakHits<K> = Vec<(
    (Score, <K as SegmentSortKeyComputer>::SegmentSortKey),
    DocAddress,
)>;

/// The in-flight accumulator.
pub(in crate::vector) type TieBreakHeap<K, CTail> = TopNComputer<
    (Score, <K as SegmentSortKeyComputer>::SegmentSortKey),
    DocId,
    (NaturalComparator, CTail),
>;

// --- Result heaps ---

/// The hits of one segment, one per identity `U`.
pub(crate) trait ResultHeap<K: SegmentSortKeyComputer, C, U> {
    fn new(top_n: usize, tie_comparator: C) -> Self;

    /// Whether a hit scoring `score` cannot place among the `top_n`.
    fn excludes(&self, score: Score) -> bool;

    /// Offers a hit; hits arrive in any doc order.
    fn add(&mut self, by: U, sort_key: (Score, K::SegmentSortKey), doc: DocId);

    /// Offers a hit of a scan that visits docs in ascending order.
    fn add_ascending(&mut self, by: U, sort_key: (Score, K::SegmentSortKey), doc: DocId);

    /// The hits, best first, tagged with `segment_ord`, and each hit's key when hits are one per
    /// key.
    fn into_hits(self, segment_ord: SegmentOrdinal) -> (TieBreakHits<K>, Vec<GroupKey>);
}

impl<K, C> ResultHeap<K, C, ByRow> for TieBreakHeap<K, C>
where
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
{
    fn new(top_n: usize, tie_comparator: C) -> Self {
        TopNComputer::new_with_comparator(top_n, (NaturalComparator, tie_comparator))
    }

    #[inline(always)]
    fn excludes(&self, score: Score) -> bool {
        self.threshold
            .as_ref()
            .is_some_and(|((threshold, _), _)| score < *threshold)
    }

    #[inline(always)]
    fn add(&mut self, _by: ByRow, sort_key: (Score, K::SegmentSortKey), doc: DocId) {
        self.push_unordered(sort_key, doc);
    }

    #[inline(always)]
    fn add_ascending(&mut self, _by: ByRow, sort_key: (Score, K::SegmentSortKey), doc: DocId) {
        self.push(sort_key, doc);
    }

    fn into_hits(self, segment_ord: SegmentOrdinal) -> (TieBreakHits<K>, Vec<GroupKey>) {
        let hits = self
            .into_sorted_vec()
            .into_iter()
            .map(|hit| (hit.sort_key, DocAddress::new(segment_ord, hit.doc)))
            .collect();
        (hits, Vec::new())
    }
}

/// One segment-local hit with its composite sort key.
type SegmentHit<K> = ComparableDoc<(Score, <K as SegmentSortKeyComputer>::SegmentSortKey), DocId>;

/// The best hit of each key, cut to the `top_n` best keys.
pub(crate) struct BestPerKey<K: SegmentSortKeyComputer, C> {
    top_n: usize,
    comparator: (NaturalComparator, C),
    best: FxHashMap<GroupKey, SegmentHit<K>>,
    /// The score of the best key the last cut dropped: a lower score cannot place.
    floor: Option<Score>,
}

impl<K, C> BestPerKey<K, C>
where
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
{
    /// The keys' hits, best first.
    fn sorted(self) -> Vec<(GroupKey, SegmentHit<K>)> {
        let mut hits: Vec<_> = self.best.into_iter().collect();
        hits.sort_unstable_by(|(_, a), (_, b)| compare_for_top_k(&self.comparator, a, b));
        hits.truncate(self.top_n);
        hits
    }

    /// Keeps the `top_n` best keys and raises the floor to the best key dropped.
    fn cut(&mut self) {
        let mut hits: Vec<_> = self.best.drain().collect();
        let (_, (_, dropped), _) = hits.select_nth_unstable_by(self.top_n, |(_, a), (_, b)| {
            compare_for_top_k(&self.comparator, a, b)
        });
        self.floor = Some(dropped.sort_key.0);
        hits.truncate(self.top_n);
        self.best.extend(hits);
    }
}

impl<K, C> ResultHeap<K, C, ByGroup> for BestPerKey<K, C>
where
    K: SegmentSortKeyComputer,
    C: Comparator<K::SegmentSortKey>,
{
    fn new(top_n: usize, tie_comparator: C) -> Self {
        Self {
            top_n,
            comparator: (NaturalComparator, tie_comparator),
            best: FxHashMap::default(),
            floor: None,
        }
    }

    #[inline]
    fn excludes(&self, score: Score) -> bool {
        self.top_n == 0 || self.floor.is_some_and(|floor| score < floor)
    }

    fn add(&mut self, by: ByGroup, sort_key: (Score, K::SegmentSortKey), doc: DocId) {
        if self.excludes(sort_key.0) {
            return;
        }
        let hit = ComparableDoc { sort_key, doc };
        match self.best.get_mut(&by.0) {
            Some(held) => {
                if compare_for_top_k(&self.comparator, &hit, held).is_lt() {
                    *held = hit;
                }
            }
            None => {
                self.best.insert(by.0, hit);
                if self.best.len() >= 2 * self.top_n {
                    self.cut();
                }
            }
        }
    }

    #[inline]
    fn add_ascending(&mut self, by: ByGroup, sort_key: (Score, K::SegmentSortKey), doc: DocId) {
        self.add(by, sort_key, doc);
    }

    fn into_hits(self, segment_ord: SegmentOrdinal) -> (TieBreakHits<K>, Vec<GroupKey>) {
        self.sorted()
            .into_iter()
            .map(|(key, hit)| ((hit.sort_key, DocAddress::new(segment_ord, hit.doc)), key))
            .unzip()
    }
}

#[cfg(test)]
mod tests {
    use super::{BestPerKey, ResultHeap};
    use crate::collector::sort_key::NaturalComparator;
    use crate::vector::search::scan::bound::{ByGroup, GroupKey};
    use crate::vector::test_support::Lcg;
    use crate::vector::tie_break::NoTieBreak;
    use crate::{DocAddress, DocId};

    /// The heap returns the best hit of each of the `top_n` best keys, ties to the lower doc,
    /// through any number of cuts, as a scan of every hit does.
    #[test]
    fn best_per_key_matches_a_full_scan() {
        let mut rng = Lcg(3);
        let mut pick = |n: usize| ((rng.next_f32() * 0.5 + 0.5) * n as f32) as usize % n;
        for top_n in [0, 1, 3, 10] {
            let mut heap =
                BestPerKey::<NoTieBreak, NaturalComparator>::new(top_n, NaturalComparator);
            let mut all: Vec<(u64, f32, DocId)> = Vec::new();
            for doc in 0..600 {
                let (key, score) = (pick(40) as u64, pick(50) as f32);
                all.push((key, score, doc));
                if !heap.excludes(score) {
                    heap.add(ByGroup(GroupKey(Some(key))), (score, ()), doc);
                }
            }
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.2.cmp(&b.2)));
            let mut seen = std::collections::HashSet::new();
            all.retain(|&(key, ..)| seen.insert(key));
            all.truncate(top_n);
            let (hits, keys) = heap.into_hits(2);
            let want: Vec<_> = all
                .iter()
                .map(|&(_, score, doc)| ((score, ()), DocAddress::new(2, doc)))
                .collect();
            assert_eq!(hits, want, "top_n {top_n}");
            let want_keys: Vec<_> = all.iter().map(|&(key, ..)| GroupKey(Some(key))).collect();
            assert_eq!(keys, want_keys, "top_n {top_n}");
        }
    }
}
