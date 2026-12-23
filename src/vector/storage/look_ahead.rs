//! How far ahead of a scan storage is hinted, in clusters.

use std::ops::Range;

use crate::vector::params::StepRunner;

/// Items found at hand in a row before a look-ahead that never started I/O leaves items out.
///
/// Policy constant: a check of cached data costs on the order of a microsecond, and a cold read
/// without its hint on the order of a hundred, so checking pays while about one item in a hundred
/// may be cold. Sixteen in a row settle that for a scan that is cached throughout.
const AT_HAND_TO_REST: usize = 16;

/// The same for a look-ahead that has started I/O. Policy constant: some of the scan's data is
/// cold, and a pass over a mix of cached and cold items often finds sixteen at hand in a row, but
/// rarely this many while one in a hundred is cold.
const AT_HAND_TO_REST_AFTER_IO: usize = 128;

/// The most items left out between two checks. Policy constant: bounds what a scan that runs into
/// cold data misses to about one full look-ahead.
const MAX_REST: usize = 32;

/// Hints the next items of an order the scan walks one by one, so that storage reads them while
/// the scan works on the ones before.
///
/// The distance starts at one item. It doubles, up to the maximum, after a step whose hints started
/// I/O, and shrinks by one, down to one item, after a step whose hints found everything at hand.
/// Once [`AT_HAND_TO_REST`] items in a row were at hand, or [`AT_HAND_TO_REST_AFTER_IO`] in a scan
/// that has started I/O, the look-ahead leaves items out between two checks, twice as many each
/// time up to [`MAX_REST`], until a check starts I/O again. The passes of a scan share this state.
pub(crate) struct LookAhead {
    /// The furthest item hinted ahead of the current one; zero hints nothing.
    max: usize,
    distance: usize,
    /// Items found at hand since the last one that started I/O.
    at_hand: usize,
    /// Items at hand in a row that start the rest.
    at_hand_to_rest: usize,
    /// Items to leave out after the next check that finds everything at hand.
    rest: usize,
    /// Items still to leave out before the next check.
    resting: usize,
    /// Takes the hints of one step together.
    batch: StepRunner,
    /// Whether a step hints as far as its limit allows, whatever the distance.
    whole_steps: bool,
}

impl LookAhead {
    pub(crate) fn new(max: usize) -> Self {
        Self {
            max,
            distance: max.min(1),
            at_hand: 0,
            at_hand_to_rest: AT_HAND_TO_REST,
            rest: 0,
            resting: 0,
            batch: StepRunner::default(),
            whole_steps: false,
        }
    }

    /// Has a step hint every item up to its limit, whatever the distance, and only once the walk
    /// has reached an item that is not hinted. The caller's limit bounds the reads. With no limit
    /// the walk waits for storage once.
    pub(crate) fn with_whole_steps(mut self) -> Self {
        self.whole_steps = true;
        self
    }

    /// Whether a step hints as far as its limit allows.
    pub(crate) fn whole_steps(&self) -> bool {
        self.enabled() && self.whole_steps
    }

    /// Gives the hints of each step to `batch`.
    pub(crate) fn with_batch(mut self, batch: StepRunner) -> Self {
        self.batch = batch;
        self
    }

    /// Whether any item is ever hinted.
    pub(crate) fn enabled(&self) -> bool {
        self.max > 0
    }

    /// Hints the items from `current` on that are not hinted yet, up to the distance, the `len`
    /// items of the order and `limit` items ahead. `current` itself is hinted where no earlier
    /// step reached it, so storage reads its later blocks while the scan waits for the first.
    ///
    /// `hinted` is the walk's own cursor, one past the last item hinted; a walk starts it at zero.
    /// `hint` takes an item's position and returns whether its hint started I/O.
    pub(crate) fn advance(
        &mut self,
        hinted: &mut usize,
        current: usize,
        len: usize,
        limit: usize,
        mut hint: impl FnMut(usize) -> bool,
    ) {
        if !self.enabled() {
            return;
        }
        if self.whole_steps {
            let end = len.min((current + 1).saturating_add(limit));
            if *hinted <= current {
                *hinted = end;
                self.hint_items(current..end, hint);
            }
            return;
        }
        let first = (*hinted).max(current);
        let end = len.min((current + 1).saturating_add(self.distance.min(limit)));
        if first >= end {
            return;
        }
        *hinted = end;
        let left_out = self.resting.min(end - first);
        self.resting -= left_out;
        let first = first + left_out;
        if first == end {
            return;
        }
        let mut started = false;
        self.batch.run(|| {
            for item in first..end {
                started |= hint(item);
            }
        });
        if started {
            self.distance = (2 * self.distance).min(self.max);
            self.found_cold();
        } else {
            self.distance = (self.distance - 1).max(1);
            self.found_at_hand(end - first);
        }
    }

    /// Hints `len` items the scan reads next, whatever the distance, as one batch. Leaves items out
    /// while everything is at hand.
    pub(crate) fn hint_all(&mut self, len: usize, hint: impl FnMut(usize) -> bool) {
        if self.enabled() {
            self.hint_items(0..len, hint);
        }
    }

    /// Hints `items` as one batch. Rests between items as [`Self::advance`] does between steps,
    /// but checks the last one, and hints what it left out before a check that starts I/O. Up to
    /// [`MAX_REST`] cold items before a check that finds its item at hand are read without a hint.
    fn hint_items(&mut self, items: Range<usize>, mut hint: impl FnMut(usize) -> bool) {
        let mut next = items.start;
        self.batch.run(|| {
            while next < items.end {
                let checked = (next + std::mem::take(&mut self.resting)).min(items.end - 1);
                if hint(checked) {
                    for left_out in next..checked {
                        hint(left_out);
                    }
                    self.found_cold();
                } else {
                    self.found_at_hand(1);
                }
                next = checked + 1;
            }
        });
    }

    /// Notes hints that started I/O.
    fn found_cold(&mut self) {
        self.at_hand = 0;
        self.at_hand_to_rest = AT_HAND_TO_REST_AFTER_IO;
        self.rest = 0;
    }

    /// Notes `items` more in a row at hand, and rests after enough of them.
    fn found_at_hand(&mut self, items: usize) {
        self.at_hand += items;
        if self.at_hand >= self.at_hand_to_rest {
            self.rest = (2 * self.rest + 1).min(MAX_REST);
            self.resting = self.rest;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LookAhead, AT_HAND_TO_REST, AT_HAND_TO_REST_AFTER_IO, MAX_REST};

    /// The items hinted at each step of a walk over `len` items, where `cold` says which start I/O.
    fn walk(
        max: usize,
        len: usize,
        limit: impl Fn(usize) -> usize,
        cold: impl Fn(usize) -> bool,
    ) -> Vec<Vec<usize>> {
        let mut ahead = LookAhead::new(max);
        let mut cursor = 0;
        (0..len)
            .map(|current| {
                let mut hinted = Vec::new();
                ahead.advance(&mut cursor, current, len, limit(current), |item| {
                    hinted.push(item);
                    cold(item)
                });
                hinted
            })
            .collect()
    }

    #[test]
    fn distance_doubles_on_io_up_to_the_maximum() {
        let steps = walk(4, 12, |_| usize::MAX, |_| true);
        assert_eq!(steps[0], [0, 1]);
        assert_eq!(steps[1], [2, 3]);
        assert_eq!(steps[2], [4, 5, 6]);
        assert_eq!(steps[3], [7]);
        // Every item is hinted once, in order.
        assert_eq!(steps.concat(), (0..12).collect::<Vec<_>>());
    }

    #[test]
    fn items_at_hand_shrink_the_distance_to_one() {
        let steps = walk(8, 60, |_| usize::MAX, |item| item < 40);
        let last_hinted = |current: usize| steps[..=current].concat().last().copied().unwrap();
        assert_eq!(last_hinted(4), 12);
        // Items 40 to 47 were hinted at the full distance; each step then hints none or one.
        assert!(steps[40..].iter().all(|step| step.len() <= 1), "{steps:?}");
        assert_eq!(steps.concat()[..56], (0..56).collect::<Vec<_>>());
    }

    #[test]
    fn a_cached_walk_rests_between_checks() {
        let hinted = walk(32, 1000, |_| usize::MAX, |_| false).concat();
        assert_eq!(
            hinted[..AT_HAND_TO_REST],
            (0..AT_HAND_TO_REST).collect::<Vec<_>>()
        );
        let gaps: Vec<_> = hinted[AT_HAND_TO_REST - 1..]
            .windows(2)
            .map(|pair| pair[1] - pair[0] - 1)
            .collect();
        assert_eq!(gaps[..6], [1, 3, 7, 15, 31, MAX_REST]);
        assert!(gaps[5..].iter().all(|&gap| gap == MAX_REST), "{gaps:?}");
    }

    #[test]
    fn a_cold_check_ends_the_rest() {
        let cold = |item| item >= 500;
        let hinted = walk(32, 1000, |_| usize::MAX, cold).concat();
        let first_cold = hinted.iter().position(|&item| cold(item)).unwrap();
        assert!(hinted[first_cold] <= 500 + MAX_REST);
        assert_eq!(
            hinted[first_cold..],
            (hinted[first_cold]..1000).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_walk_that_met_cold_items_rests_later() {
        // One item in fifty is cold: every item is hinted.
        let hinted = walk(32, 1000, |_| usize::MAX, |item| item % 50 == 0).concat();
        assert_eq!(hinted, (0..1000).collect::<Vec<_>>());
        // Cached after the first item: the rest starts after the longer run.
        let hinted = walk(32, 1000, |_| usize::MAX, |item| item == 0).concat();
        let gap = hinted.windows(2).position(|pair| pair[1] > pair[0] + 1);
        // The first step hints two items, and I/O for one of them.
        assert_eq!(gap, Some(AT_HAND_TO_REST_AFTER_IO + 1), "{hinted:?}");
    }

    /// The items hinted at each step of a walk that hints whole steps.
    fn walk_whole(
        len: usize,
        limit: impl Fn(usize) -> usize,
        cold: impl Fn(usize) -> bool,
    ) -> Vec<Vec<usize>> {
        let mut ahead = LookAhead::new(8).with_whole_steps();
        let mut cursor = 0;
        (0..len)
            .map(|current| {
                let mut hinted = Vec::new();
                ahead.advance(&mut cursor, current, len, limit(current), |item| {
                    hinted.push(item);
                    cold(item)
                });
                hinted
            })
            .collect()
    }

    #[test]
    fn a_whole_step_hints_up_to_its_limit_at_once() {
        let steps = walk_whole(1000, |_| usize::MAX, |_| true);
        assert_eq!(steps[0], (0..1000).collect::<Vec<_>>());
        assert!(steps[1..].iter().all(Vec::is_empty));
        // The next step starts at the first item that is not hinted, not before.
        let steps = walk_whole(100, |_| 9, |_| true);
        for (current, step) in steps.iter().enumerate() {
            let expected = if current % 10 == 0 { 10 } else { 0 };
            assert_eq!(step.len(), expected, "{current}");
        }
    }

    #[test]
    fn a_whole_step_rests_over_cached_items_and_misses_few_cold_ones() {
        let cached = walk_whole(10_000, |_| usize::MAX, |_| false).concat();
        assert!(cached.len() < 10_000 / MAX_REST + 2 * AT_HAND_TO_REST);
        assert_eq!(cached.last(), Some(&9_999));
        // Cached at first, then cold: also what the rest left out before the first cold check.
        for cold_from in [1, 17, 500, 999] {
            let hinted = walk_whole(1000, |_| usize::MAX, |item| item >= cold_from).concat();
            for cold in cold_from..1000 {
                assert!(hinted.contains(&cold), "{cold} of {cold_from}..");
            }
        }
        // A cold run among cached items: one shorter than a rest can be missed, a longer one not.
        for length in 1..100 {
            let run = 500..500 + length;
            let hinted = walk_whole(1000, |_| usize::MAX, |item| run.contains(&item)).concat();
            let missed = run.clone().filter(|cold| !hinted.contains(cold)).count();
            assert!(missed <= MAX_REST, "{missed} of {length}");
            assert!(missed == 0 || length <= MAX_REST, "{missed} of {length}");
        }
    }

    #[test]
    fn nothing_is_hinted_past_the_limit_or_when_off() {
        let steps = walk(8, 20, |current| 9usize.saturating_sub(current), |_| true);
        assert_eq!(steps[..=9].concat(), (0..=9).collect::<Vec<_>>());
        assert!(walk(0, 20, |_| usize::MAX, |_| true).concat().is_empty());
        assert_eq!(walk(8, 1, |_| usize::MAX, |_| true).concat(), [0]);
    }
}
