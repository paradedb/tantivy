//! Batched exact-key dictionary lookups.
//!
//! `Dictionary::get(key)` decompresses one SSTable block per call. For a
//! large `WHERE col IN (v1, v2, ..., vK)` filter pushed down as
//! `BitsetFromPostings`, the K individual `get()` calls repeatedly
//! decompress the same blocks when multiple query terms fall within the
//! same block.
//!
//! This module provides:
//!
//!   - [`SortedTermSlice`], the input contract that enforces "sorted ascending byte-order, no
//!     duplicates" at the type level.
//!   - [`sort_and_dedupe_terms`], an in-place helper for callers whose input is not yet sorted.
//!   - [`BatchedTermInfoIter`], an iterator that walks a `SortedTermSlice` through the dictionary
//!     in a single forward pass, decoding each touched block exactly once. Structurally a mirror of
//!     [`Dictionary::sorted_ords_to_term_cb`] going `sorted keys → (input_index, value)` instead of
//!     `sorted ords → key`.
//!
//! [`Dictionary::sorted_ords_to_term_cb`]: crate::Dictionary::sorted_ords_to_term_cb

use std::cmp::Ordering;
use std::io;
use std::marker::PhantomData;

use crate::dictionary::Dictionary;
use crate::{BlockAddr, DeltaReader, SSTable, TermOrdinal};

/// A slice of byte-encoded terms guaranteed to be sorted strictly
/// ascending in byte order with no duplicates.
///
/// Used as the input contract for [`Dictionary::batch_term_info_exact`] and
/// [`Dictionary::batch_term_ord_exact`].
/// Construct via [`SortedTermSlice::new`] (validating, O(n)) or
/// [`SortedTermSlice::new_assume_sorted`] (debug-assert only, O(1)).
///
/// [`Dictionary::batch_term_info_exact`]: crate::Dictionary::batch_term_info_exact
/// [`Dictionary::batch_term_ord_exact`]: crate::Dictionary::batch_term_ord_exact
pub struct SortedTermSlice<'a, K: AsRef<[u8]> = &'a [u8]> {
    inner: &'a [K],
    _phantom: PhantomData<&'a K>,
}

impl<'a, K: AsRef<[u8]>> SortedTermSlice<'a, K> {
    /// Construct after validating the input is strictly ascending in byte
    /// order with no duplicates.
    ///
    /// Cost: O(n) validation pass. Returns `None` if any adjacent pair is
    /// out of order or equal.
    pub fn new(terms: &'a [K]) -> Option<Self> {
        if terms.windows(2).all(|w| w[0].as_ref() < w[1].as_ref()) {
            Some(Self {
                inner: terms,
                _phantom: PhantomData,
            })
        } else {
            None
        }
    }

    /// Construct without validation. In debug builds, the strict-ascending
    /// precondition is checked via `debug_assert!`. In release builds the
    /// caller is trusted; violating the precondition produces silently
    /// incorrect lookup results (not undefined behaviour).
    ///
    /// Cost: O(0) in release, O(n) debug-assert pass in debug.
    pub fn new_assume_sorted(terms: &'a [K]) -> Self {
        debug_assert!(
            terms.windows(2).all(|w| w[0].as_ref() < w[1].as_ref()),
            "SortedTermSlice::new_assume_sorted: terms must be strictly ascending in byte order \
             with no duplicates"
        );
        Self {
            inner: terms,
            _phantom: PhantomData,
        }
    }

    pub fn as_slice(&self) -> &[K] {
        self.inner
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

/// Sort a `Vec` of byte-encoded terms in place by byte order and remove
/// duplicates. The output satisfies [`SortedTermSlice`]'s precondition,
/// so callers can pass `&v` to [`SortedTermSlice::new_assume_sorted`]
/// without re-validating.
pub fn sort_and_dedupe_terms<K: AsRef<[u8]> + Ord>(terms: &mut Vec<K>) {
    terms.sort_unstable();
    terms.dedup();
}

/// Returns the smallest index `i >= start` such that `keys[i].as_ref() >= target`, or
/// `keys.len()` if every key from `start` onward sorts strictly before `target`.
///
/// Uses exponential (galloping) search starting at `start` followed by binary search, paying
/// `O(1)` when the next key is already `>= target` and `O(log d)` when skipping `d` absent keys.
fn gallop_lower_bound<K: AsRef<[u8]>>(keys: &[K], start: usize, target: &[u8]) -> usize {
    let len = keys.len();
    if start >= len || keys[start].as_ref() >= target {
        return start.min(len);
    }
    // Invariant: `keys[lo] < target`.
    let mut lo = start;
    let mut step = 1usize;
    let hi = loop {
        let probe = lo.saturating_add(step);
        if probe >= len {
            break len;
        }
        if keys[probe].as_ref() < target {
            lo = probe;
            step = step.saturating_mul(2);
        } else {
            break probe;
        }
    };
    let slice = &keys[lo + 1..hi];
    lo + 1 + slice.partition_point(|k| k.as_ref() < target)
}

/// Result of locating a key in the SSTable block index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocatedBlock {
    /// Key sorts at or before this block's upper bound.
    Block(u64),
    /// Key sorts strictly after the dictionary's last indexed key.
    PastEnd,
}

impl LocatedBlock {
    fn from_located(block_id: Option<u64>) -> Self {
        match block_id {
            Some(id) => Self::Block(id),
            None => Self::PastEnd,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingBlock {
    Unresolved,
    Resolved(LocatedBlock),
}

enum ScanMode {
    /// Lazily initialized on the first `next_with_ord` call.
    Uninit,
    /// Sequential block streaming from `next_block_id` through `end_block` (or until the final
    /// block when `end_block` is `LocatedBlock::PastEnd`), using a two-pointer galloping merge per
    /// block with zero per-key FST lookups. Used when all keys land in a single block or when
    /// `sorted_keys` is dense relative to `dict.num_terms()`.
    Sequential {
        next_block_id: u64,
        end_block: LocatedBlock,
    },
    /// Sparse FST-routed block scan with single-key early exit and whole-block draining.
    Indexed {
        pending_block: PendingBlock,
        /// Cached `locate_with_key` for `sorted_keys.last()` so the last key is never looked up
        /// twice.
        last_key_block: LocatedBlock,
        last_exhausted_block: Option<u64>,
    },
    /// Exhausted or errored (fused).
    Done,
}

struct ActiveBlock<TSSTable: SSTable> {
    block_id: u64,
    reader: DeltaReader<TSSTable::ValueReader>,
    next_entry_ord: TermOrdinal,
    entry_loaded: bool,
}

/// Iterator over batched dictionary lookups for sorted exact keys.
///
/// Constructed via [`Dictionary::batch_term_info_exact`] (or driven with ordinals via
/// [`BatchedTermInfoIter::next_with_ord`] / [`Dictionary::batch_term_ord_exact`]). Yields
/// `Ok((input_index, value))` for each input key present in the
/// dictionary in input order; absent keys are silently skipped. I/O
/// errors during block decode propagate via `Err(_)`; the iterator is
/// fused on error (returns `None` on all subsequent calls).
///
/// Algorithm:
///
/// - When `sorted_keys` has at most one key, locate and decode up to that key directly.
/// - Otherwise, locate the first and last keys' blocks (`<= 2` FST lookups). If all keys fall in
///   the same block or `sorted_keys.len() * 2 >= dict.num_terms()`, stream blocks sequentially
///   through that range without further FST lookups, running a two-pointer galloping merge inside
///   each block.
/// - For sparser multi-block batches, route blocks via the FST: single-key blocks stop early via
///   `decode_up_to_key`, while multi-key blocks are drained completely in a single forward pass
///   with galloping skips over absent key gaps and zero per-key FST lookups within the block.
///
/// [`Dictionary::batch_term_info_exact`]: crate::Dictionary::batch_term_info_exact
pub struct BatchedTermInfoIter<'a, K: AsRef<[u8]>, TSSTable: SSTable> {
    dict: &'a Dictionary<TSSTable>,
    sorted_keys: SortedTermSlice<'a, K>,
    input_cursor: usize,
    mode: ScanMode,
    active_block: Option<ActiveBlock<TSSTable>>,
    entry_key: Vec<u8>,
}

impl<'a, K: AsRef<[u8]>, TSSTable: SSTable> BatchedTermInfoIter<'a, K, TSSTable> {
    pub(crate) fn new(dict: &'a Dictionary<TSSTable>, sorted_keys: SortedTermSlice<'a, K>) -> Self {
        Self {
            dict,
            sorted_keys,
            input_cursor: 0,
            mode: ScanMode::Uninit,
            active_block: None,
            entry_key: Vec::new(),
        }
    }

    fn locate_key_at(&self, idx: usize, last_key_block: LocatedBlock) -> io::Result<LocatedBlock> {
        if idx + 1 == self.sorted_keys.len() {
            return Ok(last_key_block);
        }
        self.dict
            .sstable_index
            .locate_with_key(self.sorted_keys.as_slice()[idx].as_ref())
            .map(LocatedBlock::from_located)
    }

    /// Advances `self.input_cursor` past every remaining key that still maps to the
    /// already-exhausted block `exhausted_id` (possible when the block index padded
    /// `last_key_or_greater` into a gap after the block's actual last term).
    ///
    /// Returns the located block ID of the new `self.input_cursor`, or `Ok(None)` when every
    /// remaining key is absent (either still in `exhausted_id` or past the dictionary end).
    fn skip_exhausted_block_gap(
        &mut self,
        exhausted_id: u64,
        last_key_block: LocatedBlock,
    ) -> io::Result<Option<u64>> {
        let exhausted = LocatedBlock::Block(exhausted_id);
        if last_key_block == exhausted {
            return Ok(None);
        }
        let len = self.sorted_keys.len();
        // Invariant: `lo` maps to `LocatedBlock::Block(exhausted_id)`.
        let mut lo = self.input_cursor;
        let mut step = 1usize;
        let (mut hi, mut hi_block) = loop {
            let probe = lo.saturating_add(step).min(len - 1);
            let block = self.locate_key_at(probe, last_key_block)?;
            if block == exhausted {
                lo = probe;
                if probe == len - 1 {
                    return Ok(None);
                }
                step = step.saturating_mul(2);
            } else {
                break (probe, block);
            }
        };
        // Binary search invariant: `lo` maps to `LocatedBlock::Block(exhausted_id)`,
        // `hi` maps to `hi_block != LocatedBlock::Block(exhausted_id)`.
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let block = self.locate_key_at(mid, last_key_block)?;
            if block == exhausted {
                lo = mid;
            } else {
                hi = mid;
                hi_block = block;
            }
        }
        self.input_cursor = hi;
        match hi_block {
            LocatedBlock::Block(id) => Ok(Some(id)),
            LocatedBlock::PastEnd => Ok(None),
        }
    }

    fn open_active_block(&mut self, block_id: u64, block_addr: BlockAddr) -> io::Result<()> {
        let first_ordinal = block_addr.first_ordinal;
        let reader = self.dict.sstable_delta_reader_block(block_addr)?;
        self.entry_key.clear();
        self.active_block = Some(ActiveBlock {
            block_id,
            reader,
            next_entry_ord: first_ordinal,
            entry_loaded: false,
        });
        Ok(())
    }

    /// Advances to the next matched input key, returning `(input_index, term_ord, value)`.
    pub fn next_with_ord(&mut self) -> Option<io::Result<(usize, TermOrdinal, TSSTable::Value)>> {
        loop {
            // Drain the active block first without consulting the FST index.
            if let Some(active) = &mut self.active_block {
                let keys = self.sorted_keys.as_slice();
                loop {
                    if self.input_cursor >= keys.len() {
                        self.active_block = None;
                        self.mode = ScanMode::Done;
                        return None;
                    }
                    if !active.entry_loaded {
                        match active.reader.advance() {
                            Ok(true) => {
                                self.entry_key.truncate(active.reader.common_prefix_len());
                                self.entry_key.extend_from_slice(active.reader.suffix());
                                active.next_entry_ord += 1;
                                active.entry_loaded = true;
                            }
                            Ok(false) => {
                                let exhausted_id = active.block_id;
                                self.active_block = None;
                                if let ScanMode::Indexed {
                                    last_exhausted_block,
                                    ..
                                } = &mut self.mode
                                {
                                    *last_exhausted_block = Some(exhausted_id);
                                }
                                break;
                            }
                            Err(e) => {
                                self.active_block = None;
                                self.mode = ScanMode::Done;
                                return Some(Err(e));
                            }
                        }
                    }

                    let target = keys[self.input_cursor].as_ref();
                    match self.entry_key.as_slice().cmp(target) {
                        Ordering::Equal => {
                            let value = active.reader.value().clone();
                            let ord = active.next_entry_ord - 1;
                            let idx = self.input_cursor;
                            self.input_cursor += 1;
                            active.entry_loaded = false;
                            return Some(Ok((idx, ord, value)));
                        }
                        Ordering::Less => {
                            active.entry_loaded = false;
                        }
                        Ordering::Greater => {
                            // `entry_key > target`: skip every absent key `< entry_key` in one
                            // gallop while keeping `entry_loaded == true` so the next iteration
                            // immediately tests `entry_key` against the new `input_cursor`.
                            self.input_cursor =
                                gallop_lower_bound(keys, self.input_cursor + 1, &self.entry_key);
                        }
                    }
                }
            }

            if matches!(self.mode, ScanMode::Done) {
                return None;
            }
            if self.input_cursor >= self.sorted_keys.len() {
                self.mode = ScanMode::Done;
                return None;
            }

            match &mut self.mode {
                ScanMode::Uninit => {
                    let keys = self.sorted_keys.as_slice();
                    if self.dict.num_terms() == 0 {
                        self.mode = ScanMode::Done;
                        return None;
                    }
                    if keys.len() == 1 {
                        self.mode = ScanMode::Done;
                        let target = keys[0].as_ref();
                        let block_addr = match self.dict.sstable_index.get_block_with_key(target) {
                            Ok(Some(addr)) => addr,
                            Ok(None) => return None,
                            Err(e) => return Some(Err(e)),
                        };
                        let first_ordinal = block_addr.first_ordinal;
                        let mut reader = match self.dict.sstable_delta_reader_block(block_addr) {
                            Ok(r) => r,
                            Err(e) => return Some(Err(e)),
                        };
                        return match self.dict.decode_up_to_key(target, &mut reader) {
                            Ok(Some(rel_ord)) => {
                                Some(Ok((0, first_ordinal + rel_ord, reader.value().clone())))
                            }
                            Ok(None) => None,
                            Err(e) => Some(Err(e)),
                        };
                    }

                    let first_block_id =
                        match self.dict.sstable_index.locate_with_key(keys[0].as_ref()) {
                            Ok(Some(id)) => id,
                            Ok(None) => {
                                self.mode = ScanMode::Done;
                                return None;
                            }
                            Err(e) => {
                                self.mode = ScanMode::Done;
                                return Some(Err(e));
                            }
                        };
                    let last_key_block = match self
                        .dict
                        .sstable_index
                        .locate_with_key(keys[keys.len() - 1].as_ref())
                    {
                        Ok(block) => LocatedBlock::from_located(block),
                        Err(e) => {
                            self.mode = ScanMode::Done;
                            return Some(Err(e));
                        }
                    };
                    let single_block = last_key_block == LocatedBlock::Block(first_block_id);
                    let dense =
                        (keys.len() as u64).saturating_mul(2) >= self.dict.num_terms() as u64;
                    if single_block || dense {
                        self.mode = ScanMode::Sequential {
                            next_block_id: first_block_id,
                            end_block: last_key_block,
                        };
                    } else {
                        self.mode = ScanMode::Indexed {
                            pending_block: PendingBlock::Resolved(LocatedBlock::Block(
                                first_block_id,
                            )),
                            last_key_block,
                            last_exhausted_block: None,
                        };
                    }
                }
                ScanMode::Sequential {
                    next_block_id,
                    end_block,
                } => {
                    let block_id = *next_block_id;
                    if let LocatedBlock::Block(end) = *end_block {
                        if block_id > end {
                            self.mode = ScanMode::Done;
                            return None;
                        }
                    }
                    *next_block_id += 1;
                    let block_addr = match self.dict.sstable_index.get_block(block_id) {
                        Ok(Some(addr)) => addr,
                        Ok(None) => {
                            self.mode = ScanMode::Done;
                            return None;
                        }
                        Err(e) => {
                            self.mode = ScanMode::Done;
                            return Some(Err(e));
                        }
                    };
                    if let Err(e) = self.open_active_block(block_id, block_addr) {
                        self.mode = ScanMode::Done;
                        return Some(Err(e));
                    }
                }
                ScanMode::Indexed {
                    pending_block,
                    last_key_block,
                    last_exhausted_block,
                } => {
                    let pending = std::mem::replace(pending_block, PendingBlock::Unresolved);
                    let last_key_block = *last_key_block;
                    let last_exhausted = *last_exhausted_block;

                    let mut target_block_id = match pending {
                        PendingBlock::Resolved(LocatedBlock::Block(id)) => id,
                        PendingBlock::Resolved(LocatedBlock::PastEnd) => {
                            self.mode = ScanMode::Done;
                            return None;
                        }
                        PendingBlock::Unresolved => {
                            match self.locate_key_at(self.input_cursor, last_key_block) {
                                Ok(LocatedBlock::Block(id)) => id,
                                Ok(LocatedBlock::PastEnd) => {
                                    self.mode = ScanMode::Done;
                                    return None;
                                }
                                Err(e) => {
                                    self.mode = ScanMode::Done;
                                    return Some(Err(e));
                                }
                            }
                        }
                    };

                    if last_exhausted == Some(target_block_id) {
                        match self.skip_exhausted_block_gap(target_block_id, last_key_block) {
                            Ok(Some(next_id)) => {
                                target_block_id = next_id;
                            }
                            Ok(None) => {
                                self.mode = ScanMode::Done;
                                return None;
                            }
                            Err(e) => {
                                self.mode = ScanMode::Done;
                                return Some(Err(e));
                            }
                        }
                    }

                    let block_addr = match self.dict.sstable_index.get_block(target_block_id) {
                        Ok(Some(addr)) => addr,
                        Ok(None) => {
                            self.mode = ScanMode::Done;
                            return None;
                        }
                        Err(e) => {
                            self.mode = ScanMode::Done;
                            return Some(Err(e));
                        }
                    };

                    // Decide whether only `sorted_keys[input_cursor]` maps to `target_block_id`
                    // (early-exit `decode_up_to_key`) or multiple keys do (open `ActiveBlock` and
                    // drain the block in one pass without further FST lookups).
                    let next_idx = self.input_cursor + 1;
                    let single_key = if next_idx >= self.sorted_keys.len() {
                        true
                    } else if last_key_block == LocatedBlock::Block(target_block_id) {
                        // Every remaining key is bounded in `[target_block_id, target_block_id]`.
                        false
                    } else {
                        let next_block = match self.locate_key_at(next_idx, last_key_block) {
                            Ok(block) => block,
                            Err(e) => {
                                self.mode = ScanMode::Done;
                                return Some(Err(e));
                            }
                        };
                        if next_block != LocatedBlock::Block(target_block_id) {
                            if let ScanMode::Indexed { pending_block, .. } = &mut self.mode {
                                *pending_block = PendingBlock::Resolved(next_block);
                            }
                            true
                        } else {
                            false
                        }
                    };

                    if single_key {
                        let index = self.input_cursor;
                        self.input_cursor += 1;
                        let target = self.sorted_keys.as_slice()[index].as_ref();
                        let first_ordinal = block_addr.first_ordinal;
                        let mut reader = match self.dict.sstable_delta_reader_block(block_addr) {
                            Ok(r) => r,
                            Err(e) => {
                                self.mode = ScanMode::Done;
                                return Some(Err(e));
                            }
                        };
                        match self.dict.decode_up_to_key(target, &mut reader) {
                            Ok(Some(rel_ord)) => {
                                return Some(Ok((
                                    index,
                                    first_ordinal + rel_ord,
                                    reader.value().clone(),
                                )));
                            }
                            Ok(None) => continue,
                            Err(e) => {
                                self.mode = ScanMode::Done;
                                return Some(Err(e));
                            }
                        }
                    }

                    if let Err(e) = self.open_active_block(target_block_id, block_addr) {
                        self.mode = ScanMode::Done;
                        return Some(Err(e));
                    }
                }
                ScanMode::Done => return None,
            }
        }
    }
}

impl<K, TSSTable> Iterator for BatchedTermInfoIter<'_, K, TSSTable>
where
    K: AsRef<[u8]>,
    TSSTable: SSTable,
{
    type Item = io::Result<(usize, TSSTable::Value)>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with_ord()
            .map(|res| res.map(|(idx, _ord, val)| (idx, val)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_term_slice_new_accepts_strictly_ascending() {
        let terms: &[&[u8]] = &[b"a", b"b", b"c"];
        let s = SortedTermSlice::new(terms).expect("strictly ascending");
        assert_eq!(s.len(), 3);
        assert!(!s.is_empty());
        assert_eq!(s.as_slice(), terms);
    }

    #[test]
    fn sorted_term_slice_new_accepts_empty() {
        let terms: &[&[u8]] = &[];
        let s = SortedTermSlice::new(terms).expect("empty is trivially sorted");
        assert!(s.is_empty());
        assert_eq!(s.len(), 0);
    }

    #[test]
    fn sorted_term_slice_new_accepts_single_element() {
        let terms: &[&[u8]] = &[b"hello"];
        let s = SortedTermSlice::new(terms).expect("single element is trivially sorted");
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn sorted_term_slice_new_rejects_unsorted() {
        let terms: &[&[u8]] = &[b"b", b"a"];
        assert!(SortedTermSlice::new(terms).is_none());
    }

    #[test]
    fn sorted_term_slice_new_rejects_duplicates() {
        let terms: &[&[u8]] = &[b"a", b"a", b"b"];
        assert!(SortedTermSlice::new(terms).is_none());
    }

    #[test]
    fn sorted_term_slice_new_rejects_adjacent_equal() {
        let terms: &[&[u8]] = &[b"abc", b"abc"];
        assert!(SortedTermSlice::new(terms).is_none());
    }

    #[test]
    fn sorted_term_slice_new_assume_sorted_works_on_valid_input() {
        let terms: &[&[u8]] = &[b"a", b"b", b"c"];
        let s = SortedTermSlice::new_assume_sorted(terms);
        assert_eq!(s.len(), 3);
    }

    #[test]
    #[should_panic(expected = "must be strictly ascending")]
    fn sorted_term_slice_new_assume_sorted_panics_on_unsorted_in_debug() {
        let terms: &[&[u8]] = &[b"b", b"a"];
        let _ = SortedTermSlice::new_assume_sorted(terms);
    }

    #[test]
    #[should_panic(expected = "must be strictly ascending")]
    fn sorted_term_slice_new_assume_sorted_panics_on_duplicates_in_debug() {
        let terms: &[&[u8]] = &[b"a", b"a"];
        let _ = SortedTermSlice::new_assume_sorted(terms);
    }

    #[test]
    fn sort_and_dedupe_terms_empty() {
        let mut v: Vec<&[u8]> = vec![];
        sort_and_dedupe_terms(&mut v);
        assert!(v.is_empty());
    }

    #[test]
    fn sort_and_dedupe_terms_single() {
        let mut v: Vec<&[u8]> = vec![b"alpha"];
        sort_and_dedupe_terms(&mut v);
        assert_eq!(v, vec![b"alpha".as_slice()]);
    }

    #[test]
    fn sort_and_dedupe_terms_already_sorted_unique() {
        let mut v: Vec<&[u8]> = vec![b"a", b"b", b"c"];
        sort_and_dedupe_terms(&mut v);
        assert_eq!(v, vec![b"a".as_slice(), b"b", b"c"]);
    }

    #[test]
    fn sort_and_dedupe_terms_reverse_sorted() {
        let mut v: Vec<&[u8]> = vec![b"c", b"b", b"a"];
        sort_and_dedupe_terms(&mut v);
        assert_eq!(v, vec![b"a".as_slice(), b"b", b"c"]);
    }

    #[test]
    fn sort_and_dedupe_terms_with_duplicates() {
        let mut v: Vec<&[u8]> = vec![b"b", b"a", b"b", b"c", b"a", b"c"];
        sort_and_dedupe_terms(&mut v);
        assert_eq!(v, vec![b"a".as_slice(), b"b", b"c"]);
    }

    #[test]
    fn sort_and_dedupe_terms_all_duplicates() {
        let mut v: Vec<&[u8]> = vec![b"x", b"x", b"x", b"x"];
        sort_and_dedupe_terms(&mut v);
        assert_eq!(v, vec![b"x".as_slice()]);
    }
}
