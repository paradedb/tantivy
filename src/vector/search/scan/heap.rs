//! Tie-broken top-k hits and their ordering key.

use std::cmp::Ordering;

use rustc_hash::FxHashMap;

use crate::collector::sort_key::{Comparator, NaturalComparator};
use crate::collector::{compare_for_top_k, ComparableDoc, SegmentSortKeyComputer, TopNComputer};
use crate::vector::search::scan::bound::GroupKey;
use crate::{DocAddress, DocId, Score};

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

/// A candidate's composite heap key, or `None` when its similarity alone loses to the threshold.
///
/// The skip is exact: `(s, t) < (ts, tt)` needs `s < ts` or `s == ts`, so a rejected candidate
/// could never survive the full comparison. The caller pushes the key.
#[inline(always)]
pub(in crate::vector) fn tie_break_key<K, CTail>(
    topn: &TieBreakHeap<K, CTail>,
    tie_break: &mut K,
    score: Score,
    doc: DocId,
) -> Option<(Score, K::SegmentSortKey)>
where
    K: SegmentSortKeyComputer,
    CTail: Comparator<K::SegmentSortKey>,
{
    if let Some(((threshold_score, _), _)) = &topn.threshold {
        if score < *threshold_score {
            return None;
        }
    }
    Some((score, tie_break.segment_sort_key(doc, score)))
}

// --- One hit per group ---

/// The best hit of each group, keeping the `top_n` best groups.
///
/// A group's hit is its best row under the heap order. Once twice `top_n` groups are held, the
/// `top_n` best are kept and the worst of them becomes the bar: a hit that does not beat it can
/// neither enter nor improve a kept group.
pub(in crate::vector) struct GroupHits<K: SegmentSortKeyComputer, CTail> {
    top_n: usize,
    comparator: (NaturalComparator, CTail),
    best: FxHashMap<GroupKey, GroupHit<K>>,
    bar: Option<GroupHit<K>>,
}

/// One group's best hit.
type GroupHit<K> = ComparableDoc<(Score, <K as SegmentSortKeyComputer>::SegmentSortKey), DocId>;

impl<K, CTail> GroupHits<K, CTail>
where
    K: SegmentSortKeyComputer,
    CTail: Comparator<K::SegmentSortKey>,
{
    pub(in crate::vector) fn new(top_n: usize, tie_comparator: CTail) -> Self {
        Self {
            top_n,
            comparator: (NaturalComparator, tie_comparator),
            best: FxHashMap::default(),
            bar: None,
        }
    }

    /// Whether a hit scoring `score` cannot place: no group is kept, or it scores below the bar.
    #[inline]
    pub(in crate::vector) fn excludes(&self, score: Score) -> bool {
        self.top_n == 0 || self.bar.as_ref().is_some_and(|bar| score < bar.sort_key.0)
    }

    /// Offers the hit `doc` scoring `score` for `group`.
    pub(in crate::vector) fn push(
        &mut self,
        group: GroupKey,
        tie_break: &mut K,
        score: Score,
        doc: DocId,
    ) {
        if self.excludes(score) {
            return;
        }
        let hit = ComparableDoc {
            sort_key: (score, tie_break.segment_sort_key(doc, score)),
            doc,
        };
        if self
            .bar
            .as_ref()
            .is_some_and(|bar| !self.ranks_before(&hit, bar))
        {
            return;
        }
        match self.best.get(&group) {
            Some(held) if !self.ranks_before(&hit, held) => return,
            _ => {}
        }
        self.best.insert(group, hit);
        if self.best.len() >= 2 * self.top_n {
            self.keep_top_n();
        }
    }

    /// Groups held.
    pub(in crate::vector) fn len(&self) -> usize {
        self.best.len().min(self.top_n)
    }

    fn ranks_before(&self, hit: &GroupHit<K>, other: &GroupHit<K>) -> bool {
        compare_for_top_k(&self.comparator, hit, other) == Ordering::Less
    }

    /// Keeps the `top_n` best groups and sets the bar to the worst of them.
    fn keep_top_n(&mut self) {
        let mut held: Vec<_> = self.best.drain().collect();
        held.sort_unstable_by(|a, b| compare_for_top_k(&self.comparator, &a.1, &b.1));
        held.truncate(self.top_n);
        self.bar = held.last().map(|(_, hit)| hit.clone());
        self.best.extend(held);
    }

    /// The `top_n` best groups' hits, best first, with their groups.
    pub(in crate::vector) fn into_sorted_vec(mut self) -> Vec<(GroupKey, GroupHit<K>)> {
        let mut held: Vec<_> = self.best.drain().collect();
        held.sort_unstable_by(|a, b| compare_for_top_k(&self.comparator, &a.1, &b.1));
        held.truncate(self.top_n);
        held
    }
}
