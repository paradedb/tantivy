//! A plain column has no term ordinals, so a [`TermPredicate`] tests the values themselves.

use std::ops::{Bound, Range};
use std::sync::Arc;

use columnar::{
    plain_candidate_read_cost_in_values, Cardinality, ColumnType, PlainBytesColumn,
    PlainValueReader, PlainValues, RowId,
};
use common::bounds::BoundsRange;
use common::TinySet;
use rustc_hash::FxHashSet;

use super::term_predicate::{
    find_in_window_mask, prepare_tinyset_buf, scale_size_hint, try_for_each_set_bit, TermPredicate,
    COLUMN_WINDOW_DOCS, COLUMN_WINDOW_WORDS,
};
use crate::docset::{ProbeCost, SeekDangerResult};
use crate::query::{ConstScorer, UnpositionedScorer};
use crate::termdict::TermDictionary;
use crate::{DocId, DocSet, DocSetCost, DriveCost, Score, TERMINATED};

/// Loading fixed-width values took about a fifth of the time needed to scan them.
const FIXED_VALUE_SCAN_TO_LOAD_COST_RATIO: u64 = 5;

/// The dictionary `RangeDocSet` assumes that a range matches a tenth of the docs. A range scan
/// assumes the same, so the size hint of a field does not depend on the codec of a segment.
const RANGE_SIZE_HINT_DIVISOR: u32 = 10;

/// `term_cost` is the cost of the postings of one term within the bounds, in scanned values.
pub(crate) fn scan_costs_less_than_postings(
    terms: &TermDictionary,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    scan_cost: u64,
    term_cost: u64,
) -> crate::Result<bool> {
    let first_term_ord = |key: &[u8], strict: bool| -> crate::Result<u64> {
        let range = terms.range();
        // Without a limit, this stream loads every block from `key` to the end of the dictionary.
        #[cfg(feature = "quickwit")]
        let range = range.limit(1);
        let range = if strict { range.gt(key) } else { range.ge(key) };
        let mut stream = range.into_stream()?;
        Ok(if stream.advance() {
            stream.term_ord()
        } else {
            terms.num_terms() as u64
        })
    };
    let start = match lower {
        Bound::Included(key) => first_term_ord(key, false)?,
        Bound::Excluded(key) => first_term_ord(key, true)?,
        Bound::Unbounded => 0,
    };
    let end = match upper {
        Bound::Included(key) => first_term_ord(key, true)?,
        Bound::Excluded(key) => first_term_ord(key, false)?,
        Bound::Unbounded => terms.num_terms() as u64,
    };
    let terms_to_read = end.saturating_sub(start);
    Ok(scan_cost < terms_to_read.saturating_mul(term_cost))
}

/// Only the header of the first block is read, so every block counts as that kind.
fn candidate_read_costs(
    full_scan_cost: u64,
    num_candidates: u32,
    first_block_value_num_bytes: Option<usize>,
) -> (u64, u64) {
    let num_candidates = u64::from(num_candidates);
    let sparse_reads_cost = num_candidates.saturating_mul(plain_candidate_read_cost_in_values(
        first_block_value_num_bytes,
    ));
    let block_loads_cost = match first_block_value_num_bytes {
        // A load of a fixed block copies its values, and only the candidates are compared.
        Some(_) => full_scan_cost / FIXED_VALUE_SCAN_TO_LOAD_COST_RATIO + num_candidates,
        // A load of another block reads the whole block, so it counts as a scan of it.
        None => full_scan_cost,
    };
    (sparse_reads_cost, block_loads_cost)
}

/// The unit is one scanned value.
pub(crate) fn plain_scan_cost(
    full_scan_cost: u64,
    num_candidates: Option<u32>,
    first_block_value_num_bytes: Option<usize>,
) -> u64 {
    num_candidates.map_or(full_scan_cost, |num_candidates| {
        let (sparse_reads_cost, block_loads_cost) =
            candidate_read_costs(full_scan_cost, num_candidates, first_block_value_num_bytes);
        sparse_reads_cost.min(block_loads_cost).min(full_scan_cost)
    })
}

/// Membership in the explicit keys of a term set.
#[derive(Debug)]
pub(super) struct ExplicitKeysPredicate {
    keys: FxHashSet<Vec<u8>>,
}

impl ExplicitKeysPredicate {
    pub(super) fn new(keys: &[Vec<u8>]) -> Self {
        // Most values of the column are not keys, and a miss costs less in a half-empty table.
        let mut key_set = FxHashSet::with_capacity_and_hasher(2 * keys.len(), Default::default());
        key_set.extend(keys.iter().cloned());
        Self { keys: key_set }
    }
}

impl TermPredicate for ExplicitKeysPredicate {
    fn filter_bytes(&self, data: &[u8], offsets: &[u32], out: &mut [TinySet]) {
        for (idx, value_bounds) in offsets.windows(2).enumerate() {
            let value = &data[value_bounds[0] as usize..value_bounds[1] as usize];
            if self.keys.contains(value) {
                out[idx / 64].insert_mut((idx % 64) as u32);
            }
        }
    }

    // The keys are byte strings, so no numeric value is one of them.
    fn filter_monotonic_u64s(&self, _col_type: ColumnType, _values: &[u64], _out: &mut [TinySet]) {}

    fn estimated_distinct_keys(&self) -> Option<u64> {
        Some(self.keys.len() as u64)
    }

    fn probe_cost(&self) -> ProbeCost {
        ProbeCost::per_doc(5)
    }
}

fn in_bounds(bounds: &BoundsRange<Vec<u8>>, value: &[u8]) -> bool {
    let above_lower = match &bounds.lower_bound {
        Bound::Included(lower) => value >= lower.as_slice(),
        Bound::Excluded(lower) => value > lower.as_slice(),
        Bound::Unbounded => true,
    };
    let below_upper = match &bounds.upper_bound {
        Bound::Included(upper) => value <= upper.as_slice(),
        Bound::Excluded(upper) => value < upper.as_slice(),
        Bound::Unbounded => true,
    };
    above_lower && below_upper
}

const U128_NUM_BYTES: usize = std::mem::size_of::<u128>();

/// The byte order of 16-byte values is the order of their big-endian `u128`.
fn u128_bounds(bounds: &BoundsRange<Vec<u8>>) -> Option<(u128, u128)> {
    let to_u128 = |bound: &[u8]| bound.try_into().ok().map(u128::from_be_bytes);
    let lower = match &bounds.lower_bound {
        Bound::Included(lower) => to_u128(lower)?,
        Bound::Excluded(lower) => to_u128(lower)?.checked_add(1)?,
        Bound::Unbounded => u128::MIN,
    };
    let upper = match &bounds.upper_bound {
        Bound::Included(upper) => to_u128(upper)?,
        Bound::Excluded(upper) => to_u128(upper)?.checked_sub(1)?,
        Bound::Unbounded => u128::MAX,
    };
    Some((lower, upper))
}

fn as_u128_values<'a>(values: &PlainValues<'a>) -> Option<&'a [[u8; U128_NUM_BYTES]]> {
    match *values {
        PlainValues::Fixed {
            bytes,
            value_num_bytes: U128_NUM_BYTES,
        } => Some(bytes.as_chunks::<U128_NUM_BYTES>().0),
        _ => None,
    }
}

/// `u128_bounds` must be `u128_bounds(bounds)`.
#[inline]
fn for_each_value_in_bounds(
    values: PlainValues<'_>,
    bounds: &BoundsRange<Vec<u8>>,
    u128_bounds: Option<(u128, u128)>,
    mut on_match: impl FnMut(usize),
) {
    if let (Some((lower, upper)), Some(u128_values)) = (u128_bounds, as_u128_values(&values)) {
        for (idx, value) in u128_values.iter().enumerate() {
            let value = u128::from_be_bytes(*value);
            if lower <= value && value <= upper {
                on_match(idx);
            }
        }
        return;
    }
    match values {
        PlainValues::Fixed {
            bytes,
            value_num_bytes,
        } => {
            for (idx, value) in bytes.chunks_exact(value_num_bytes).enumerate() {
                if in_bounds(bounds, value) {
                    on_match(idx);
                }
            }
        }
        PlainValues::Offsets { data, offsets } => {
            for (idx, value_bounds) in offsets.windows(2).enumerate() {
                let value = &data[value_bounds[0] as usize..value_bounds[1] as usize];
                if in_bounds(bounds, value) {
                    on_match(idx);
                }
            }
        }
    }
}

/// Inserts `first_item + i` in `out` for each value `i` of `values` within `bounds`.
/// `u128_bounds` must be `u128_bounds(bounds)`.
fn insert_values_in_bounds(
    values: PlainValues<'_>,
    bounds: &BoundsRange<Vec<u8>>,
    u128_bounds: Option<(u128, u128)>,
    out: &mut [TinySet],
    first_item: usize,
) {
    let (Some((lower, upper)), Some(mut u128_values)) = (u128_bounds, as_u128_values(&values))
    else {
        for_each_value_in_bounds(values, bounds, u128_bounds, |idx| {
            let item = first_item + idx;
            out[item / 64].insert_mut((item % 64) as u32);
        });
        return;
    };
    // Builds each word of `out` in a register, without a branch per value.
    let mut item = first_item;
    while !u128_values.is_empty() {
        let num_word_values = (64 - item % 64).min(u128_values.len());
        let (word_values, rest) = u128_values.split_at(num_word_values);
        let mut word = 0u64;
        for (bit, value) in word_values.iter().enumerate() {
            let value = u128::from_be_bytes(*value);
            word |= u64::from(lower <= value && value <= upper) << bit;
        }
        let word = TinySet::deserialize((word << (item % 64)).to_le_bytes());
        out[item / 64] = out[item / 64].union(word);
        item += num_word_values;
        u128_values = rest;
    }
}

/// Replaces `data` and `offsets` with the values of `rows`. Value `i` is
/// `data[offsets[i]..offsets[i + 1]]`.
fn read_values(
    reader: &mut PlainValueReader,
    rows: Range<RowId>,
    data: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
) {
    data.clear();
    offsets.clear();
    offsets.push(0);
    append_values(reader, rows, data, offsets);
}

fn append_values(
    reader: &mut PlainValueReader,
    rows: Range<RowId>,
    data: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
) {
    reader
        .append_value_range(rows, data, offsets)
        .expect("could not read plain column");
}

/// Keeps only the values of `data` within `bounds`. `kept[i]` is the earlier index of value `i`.
fn retain_in_bounds(
    bounds: &BoundsRange<Vec<u8>>,
    data: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    kept: &mut Vec<u32>,
) {
    debug_assert_eq!(offsets[0], 0);
    kept.clear();
    let mut kept_bytes = 0;
    for idx in 0..offsets.len() - 1 {
        let value = offsets[idx] as usize..offsets[idx + 1] as usize;
        if in_bounds(bounds, &data[value.clone()]) {
            let num_bytes = value.len();
            data.copy_within(value, kept_bytes);
            kept_bytes += num_bytes;
            kept.push(idx as u32);
            offsets[kept.len()] = kept_bytes as u32;
        }
    }
    offsets.truncate(kept.len() + 1);
    data.truncate(kept_bytes);
}

/// Calls `on_match` with the index of each value of `data` that `predicate` accepts within
/// `bounds`. Leaves only the values within `bounds` in `data`.
fn for_each_match(
    predicate: &dyn TermPredicate,
    bounds: &BoundsRange<Vec<u8>>,
    data: &mut Vec<u8>,
    offsets: &mut Vec<u32>,
    kept: &mut Vec<u32>,
    matches: &mut Vec<TinySet>,
    mut on_match: impl FnMut(usize),
) {
    // The bounds cost less to test than the predicate.
    let bounded = !bounds.is_unbounded();
    if bounded {
        retain_in_bounds(bounds, data, offsets, kept);
    }
    let num_values = offsets.len() - 1;
    if num_values == 0 {
        return;
    }
    prepare_tinyset_buf(matches, num_values);
    predicate.filter_bytes(data, offsets, matches);
    let _ = try_for_each_set_bit(matches, num_values, |idx| {
        on_match(if bounded { kept[idx] as usize } else { idx });
        Ok(())
    });
}

/// The docs of a plain column with a value that `predicate` accepts within `bounds`. Without a
/// predicate, it is a range scan.
pub(crate) struct PlainColumnDocSet {
    column: PlainBytesColumn,
    reader: PlainValueReader,
    predicate: Option<Arc<dyn TermPredicate>>,
    bounds: BoundsRange<Vec<u8>>,
    u128_bounds: Option<(u128, u128)>,
    distinct_values: u64,
    max_doc: DocId,
    window: Range<DocId>,
    window_mask: [TinySet; COLUMN_WINDOW_WORDS],
    /// The values under evaluation. Value `i` is `data[offsets[i]..offsets[i + 1]]`.
    data: Vec<u8>,
    offsets: Vec<u32>,
    kept: Vec<u32>,
    matches: Vec<TinySet>,
    /// The candidate position of each value under evaluation.
    positions: Vec<u32>,
    matching_rows: Vec<RowId>,
    doc_id: DocId,
    positioned: bool,
}

impl PlainColumnDocSet {
    fn new(
        column: PlainBytesColumn,
        predicate: Option<Arc<dyn TermPredicate>>,
        bounds: BoundsRange<Vec<u8>>,
        distinct_values: u64,
    ) -> Self {
        let reader = column.reader();
        let mut docset = Self::with_reader(column, reader, predicate, bounds, distinct_values);
        if docset.doc_id != TERMINATED {
            docset.seek(0);
        }
        docset
    }

    /// The first seek positions the docset.
    fn new_unpositioned(
        column: PlainBytesColumn,
        predicate: Option<Arc<dyn TermPredicate>>,
        bounds: BoundsRange<Vec<u8>>,
        distinct_values: u64,
        num_candidates: u32,
        first_block_value_num_bytes: Option<usize>,
    ) -> Self {
        let num_values = u64::from(column.num_values());
        let (sparse_reads_cost, block_loads_cost) =
            candidate_read_costs(num_values, num_candidates, first_block_value_num_bytes);
        let reader = if sparse_reads_cost < block_loads_cost.min(num_values) {
            column.sparse_reader()
        } else {
            column.reader()
        };
        Self::with_reader(column, reader, predicate, bounds, distinct_values)
    }

    pub(crate) fn scorer(
        column: PlainBytesColumn,
        predicate: Option<Arc<dyn TermPredicate>>,
        bounds: BoundsRange<Vec<u8>>,
        distinct_values: u64,
        num_candidates: Option<u32>,
        first_block_value_num_bytes: Option<usize>,
        boost: Score,
    ) -> UnpositionedScorer {
        let Some(num_candidates) = num_candidates else {
            let docset = Self::new(column, predicate, bounds, distinct_values);
            return UnpositionedScorer::from_positioned(Box::new(ConstScorer::new(docset, boost)));
        };
        let docset = Self::new_unpositioned(
            column,
            predicate,
            bounds,
            distinct_values,
            num_candidates,
            first_block_value_num_bytes,
        );
        UnpositionedScorer::from_unpositioned(Box::new(ConstScorer::new(docset, boost)))
    }

    fn with_reader(
        column: PlainBytesColumn,
        reader: PlainValueReader,
        predicate: Option<Arc<dyn TermPredicate>>,
        bounds: BoundsRange<Vec<u8>>,
        distinct_values: u64,
    ) -> Self {
        let max_doc = column.num_docs();
        let empty = max_doc == 0 || column.num_values() == 0;
        Self {
            reader,
            column,
            predicate,
            u128_bounds: u128_bounds(&bounds),
            bounds,
            distinct_values,
            max_doc,
            window: 0..0,
            window_mask: [TinySet::EMPTY; COLUMN_WINDOW_WORDS],
            data: Vec::new(),
            offsets: Vec::new(),
            kept: Vec::new(),
            matches: Vec::new(),
            positions: Vec::new(),
            matching_rows: Vec::new(),
            doc_id: if empty { TERMINATED } else { 0 },
            positioned: empty,
        }
    }

    fn fill_window(&mut self, base: DocId) {
        let end = base.saturating_add(COLUMN_WINDOW_DOCS).min(self.max_doc);
        self.window = base..end;
        if base >= end {
            return;
        }
        let num_words = ((end - base) as usize).div_ceil(64);
        self.window_mask[..num_words].fill(TinySet::EMPTY);

        let rows = self.column.column_index().docid_range_to_rowids(base..end);
        if rows.is_empty() {
            return;
        }
        let is_full = self.column.get_cardinality() == Cardinality::Full;
        let matching_rows = &mut self.matching_rows;
        matching_rows.clear();
        match &self.predicate {
            None => {
                let bounds = &self.bounds;
                let u128_bounds = self.u128_bounds;
                let window_mask = &mut self.window_mask[..num_words];
                let result = if is_full {
                    // The row of a value of a full column is its doc.
                    self.reader.for_each_value_run(rows, |first_doc, values| {
                        let first_offset = (first_doc - base) as usize;
                        insert_values_in_bounds(
                            values,
                            bounds,
                            u128_bounds,
                            window_mask,
                            first_offset,
                        );
                    })
                } else {
                    self.reader.for_each_value_run(rows, |first_row, values| {
                        for_each_value_in_bounds(values, bounds, u128_bounds, |idx| {
                            matching_rows.push(first_row + idx as RowId)
                        });
                    })
                };
                result.expect("could not read plain column");
                if is_full {
                    return;
                }
            }
            Some(predicate) => {
                read_values(
                    &mut self.reader,
                    rows.clone(),
                    &mut self.data,
                    &mut self.offsets,
                );
                if is_full && self.bounds.is_unbounded() {
                    predicate.filter_bytes(
                        &self.data,
                        &self.offsets,
                        &mut self.window_mask[..num_words],
                    );
                    return;
                }
                for_each_match(
                    predicate.as_ref(),
                    &self.bounds,
                    &mut self.data,
                    &mut self.offsets,
                    &mut self.kept,
                    &mut self.matches,
                    |idx| matching_rows.push(rows.start + idx as RowId),
                );
            }
        }
        self.column
            .column_index()
            .select_batch_in_place(base, matching_rows);
        for &doc in matching_rows.iter() {
            let offset = doc - base;
            self.window_mask[(offset / 64) as usize].insert_mut(offset % 64);
        }
    }

    /// Keeps in `mask` the docs with a value within the bounds. `is_full_run` is true if `docs` are
    /// consecutive docs of a full column, all in `mask`.
    fn retain_docs_in_bounds(&mut self, docs: &[DocId], mask: &mut [TinySet], is_full_run: bool) {
        if is_full_run {
            mask.fill(TinySet::EMPTY);
            let first_doc = docs[0];
            let bounds = &self.bounds;
            let u128_bounds = self.u128_bounds;
            self.reader
                .for_each_value_run(
                    first_doc..first_doc + docs.len() as RowId,
                    |first_row, values| {
                        let first_position = (first_row - first_doc) as usize;
                        insert_values_in_bounds(values, bounds, u128_bounds, mask, first_position);
                    },
                )
                .expect("could not read plain column");
            return;
        }
        for (word_idx, word) in mask.iter_mut().enumerate() {
            let mut kept = TinySet::EMPTY;
            for bit in *word {
                let doc = docs[word_idx * 64 + bit as usize];
                if doc >= self.max_doc {
                    break;
                }
                let rows = self.column.column_index().value_row_ids(doc);
                if !rows.is_empty() && self.any_value_in_bounds(rows) {
                    kept.insert_mut(bit);
                }
            }
            *word = kept;
        }
    }

    #[inline]
    fn find_in_window(&self, from_doc: DocId) -> Option<DocId> {
        find_in_window_mask(&self.window, &self.window_mask, from_doc)
    }

    fn any_value_in_bounds(&mut self, rows: Range<RowId>) -> bool {
        let mut is_match = false;
        self.reader
            .for_each_value_run(rows, |_, values| {
                for_each_value_in_bounds(values, &self.bounds, self.u128_bounds, |_| {
                    is_match = true
                });
            })
            .expect("could not read plain column");
        is_match
    }

    /// Returns true if a value of `doc` matches.
    fn probe_doc(&mut self, doc: DocId) -> bool {
        let rows = self.column.column_index().value_row_ids(doc);
        if rows.is_empty() {
            return false;
        }
        let Some(predicate) = &self.predicate else {
            return self.any_value_in_bounds(rows);
        };
        read_values(&mut self.reader, rows, &mut self.data, &mut self.offsets);
        let mut is_match = false;
        for_each_match(
            predicate.as_ref(),
            &self.bounds,
            &mut self.data,
            &mut self.offsets,
            &mut self.kept,
            &mut self.matches,
            |_| is_match = true,
        );
        is_match
    }
}

impl DocSet for PlainColumnDocSet {
    #[inline]
    fn advance(&mut self) -> DocId {
        debug_assert!(self.positioned);
        if self.doc_id == TERMINATED {
            return TERMINATED;
        }
        let next = self.doc_id + 1;
        if self.window.contains(&next) {
            if let Some(hit) = self.find_in_window(next) {
                self.doc_id = hit;
                return hit;
            }
            return self.seek(self.window.end);
        }
        self.seek(next)
    }

    fn seek(&mut self, target: DocId) -> DocId {
        debug_assert!(target >= self.doc_id || self.doc_id == TERMINATED);
        self.positioned = true;
        let mut cursor = target;
        while cursor < self.max_doc {
            if !self.window.contains(&cursor) {
                self.fill_window(cursor);
            }
            if let Some(hit) = self.find_in_window(cursor) {
                self.doc_id = hit;
                return hit;
            }
            cursor = self.window.end;
        }
        self.doc_id = TERMINATED;
        TERMINATED
    }

    fn seek_danger(&mut self, target: DocId) -> SeekDangerResult {
        if target >= self.max_doc {
            self.doc_id = TERMINATED;
            self.positioned = true;
            return SeekDangerResult::SeekLowerBound(TERMINATED);
        }
        let (is_match, next_bound) = if self.window.contains(&target) {
            let offset = target - self.window.start;
            let is_match = self.window_mask[(offset / 64) as usize].contains(offset % 64);
            let next_bound = self.find_in_window(target + 1).unwrap_or(self.window.end);
            (is_match, next_bound)
        } else {
            (self.probe_doc(target), target + 1)
        };
        self.positioned = is_match;
        if is_match {
            self.doc_id = target;
            SeekDangerResult::Found
        } else if next_bound >= self.max_doc {
            self.doc_id = TERMINATED;
            self.positioned = true;
            SeekDangerResult::SeekLowerBound(TERMINATED)
        } else {
            SeekDangerResult::SeekLowerBound(next_bound)
        }
    }

    fn seek_danger_batch(&mut self, docs: &[DocId], mask: &mut [TinySet]) -> DocId {
        let (Some(&first), Some(&last)) = (docs.first(), docs.last()) else {
            return 0;
        };
        let words = docs.len().div_ceil(64);
        debug_assert!(mask.len() >= words);
        let next_bound = if last.saturating_add(1) >= self.max_doc {
            TERMINATED
        } else {
            last + 1
        };
        self.positioned = false;

        let active_count: usize = mask[..words].iter().map(|word| word.len() as usize).sum();
        if active_count == 0 {
            return next_bound;
        }

        let is_full_run = self.column.get_cardinality() == Cardinality::Full
            && active_count == docs.len()
            && last < self.max_doc
            && (last - first) as usize + 1 == docs.len();
        let Some(predicate) = &self.predicate else {
            self.retain_docs_in_bounds(docs, &mut mask[..words], is_full_run);
            return next_bound;
        };
        self.positions.clear();
        if is_full_run {
            read_values(
                &mut self.reader,
                first..last + 1,
                &mut self.data,
                &mut self.offsets,
            );
            if self.bounds.is_unbounded() {
                mask[..words].fill(TinySet::EMPTY);
                predicate.filter_bytes(&self.data, &self.offsets, &mut mask[..words]);
                return next_bound;
            }
            self.positions.extend(0..docs.len() as u32);
        } else {
            self.data.clear();
            self.offsets.clear();
            self.offsets.push(0);
            for (word_idx, &word) in mask[..words].iter().enumerate() {
                for bit in word {
                    let position = word_idx * 64 + bit as usize;
                    let doc = docs[position];
                    if doc >= self.max_doc {
                        break;
                    }
                    let rows = self.column.column_index().value_row_ids(doc);
                    self.positions
                        .extend(std::iter::repeat_n(position as u32, rows.len()));
                    append_values(&mut self.reader, rows, &mut self.data, &mut self.offsets);
                }
            }
        }

        mask[..words].fill(TinySet::EMPTY);
        if self.positions.is_empty() {
            return next_bound;
        }
        let positions = &self.positions;
        for_each_match(
            predicate.as_ref(),
            &self.bounds,
            &mut self.data,
            &mut self.offsets,
            &mut self.kept,
            &mut self.matches,
            |idx| {
                let position = positions[idx];
                mask[(position / 64) as usize].insert_mut(position % 64);
            },
        );
        next_bound
    }

    fn is_empty_in_range(&mut self, start: DocId, end: DocId) -> bool {
        if start > end || start >= self.max_doc {
            return true;
        }
        if start >= self.window.start && end < self.window.end {
            return self.find_in_window(start).is_none_or(|hit| hit > end);
        }
        false
    }

    fn doc(&self) -> DocId {
        self.doc_id
    }

    fn size_hint(&self) -> u32 {
        if self.doc_id == TERMINATED {
            return 0;
        }
        let remaining = if self.positioned {
            self.max_doc.saturating_sub(self.doc_id)
        } else {
            self.max_doc
        };
        let Some(predicate) = &self.predicate else {
            return self.max_doc / RANGE_SIZE_HINT_DIVISOR;
        };
        let Some(estimated_keys) = predicate.estimated_distinct_keys() else {
            return remaining;
        };
        scale_size_hint(remaining, estimated_keys, self.distinct_values)
    }

    fn cost(&self) -> DocSetCost {
        let predicate_probe = self
            .predicate
            .as_ref()
            .map_or(ProbeCost::ZERO, |predicate| predicate.probe_cost());
        let probe = ProbeCost::PLAIN_BLOCK.saturating_add(predicate_probe);
        let scan_len = self.max_doc.max(self.column.num_values());
        DocSetCost::new(
            DriveCost(u64::from(scan_len).saturating_mul(probe.per_doc.0)),
            probe,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use columnar::StrColumnCodec;
    use common::HasLen;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;
    use crate::directory::{FileHandle, FileSlice, OwnedBytes};
    use crate::fastfield::FastFieldReaders;
    use crate::postings::TermInfo;
    use crate::schema::{BytesOptions, Field, SchemaBuilder};
    use crate::termdict::TermDictionaryBuilder;
    use crate::{Index, IndexWriter, TantivyDocument};

    #[derive(Debug)]
    struct CountingFile {
        bytes: OwnedBytes,
        num_bytes_read: Arc<AtomicUsize>,
    }

    impl HasLen for CountingFile {
        fn len(&self) -> usize {
            self.bytes.len()
        }
    }

    impl FileHandle for CountingFile {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            self.num_bytes_read
                .fetch_add(range.len(), Ordering::Relaxed);
            Ok(self.bytes.slice(range))
        }
    }

    /// The term ordinal comes first, so the dictionary stores the padding of each key in full.
    fn key(term_ord: u64, padding_num_bytes: usize) -> Vec<u8> {
        format!("{term_ord:08}{}", "x".repeat(padding_num_bytes)).into_bytes()
    }

    fn dictionary(num_terms: u64, padding_num_bytes: usize) -> crate::Result<OwnedBytes> {
        let mut builder = TermDictionaryBuilder::create(Vec::new())?;
        for term_ord in 0..num_terms {
            builder.insert(key(term_ord, padding_num_bytes), &TermInfo::default())?;
        }
        Ok(OwnedBytes::new(builder.finish()?))
    }

    /// With a term cost of 1, the check is `true` only for a scan cost under the number of terms.
    #[track_caller]
    fn assert_num_terms_within_bounds(
        terms: &TermDictionary,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        num_terms: u64,
    ) {
        assert!(!scan_costs_less_than_postings(terms, lower, upper, num_terms, 1).unwrap());
        if num_terms > 0 {
            assert!(scan_costs_less_than_postings(terms, lower, upper, num_terms - 1, 1).unwrap());
        }
    }

    // The fst dictionary is read in full when it opens. Only the sstable dictionary reads blocks
    // during the check.
    #[test]
    fn cost_check_reads_a_small_part_of_the_dictionary() -> crate::Result<()> {
        let bytes = dictionary(200_000, 0)?;
        let num_bytes = bytes.len();
        let num_bytes_read = Arc::new(AtomicUsize::new(0));
        let terms = TermDictionary::open(FileSlice::new(Arc::new(CountingFile {
            bytes,
            num_bytes_read: num_bytes_read.clone(),
        })))?;
        num_bytes_read.store(0, Ordering::Relaxed);

        assert_num_terms_within_bounds(
            &terms,
            Bound::Included(&key(10, 0)),
            Bound::Included(&key(199_990, 0)),
            199_981,
        );
        assert!(num_bytes_read.load(Ordering::Relaxed) < num_bytes / 4);
        Ok(())
    }

    #[test]
    fn cost_check_counts_the_terms_on_each_side_of_a_key() -> crate::Result<()> {
        const NUM_TERMS: u64 = 400;
        // A block of the sstable dictionary has about 20 keys of this length, so many keys are
        // the last term of a block.
        const PADDING_NUM_BYTES: usize = 200;
        let bytes = dictionary(NUM_TERMS, PADDING_NUM_BYTES)?;
        let terms = TermDictionary::open(FileSlice::new(Arc::new(bytes)))?;
        for term_ord in 0..NUM_TERMS {
            let key = key(term_ord, PADDING_NUM_BYTES);
            let (included, excluded) = (Bound::Included(&key[..]), Bound::Excluded(&key[..]));
            let unbounded = Bound::Unbounded;
            assert_num_terms_within_bounds(&terms, included, unbounded, NUM_TERMS - term_ord);
            assert_num_terms_within_bounds(&terms, excluded, unbounded, NUM_TERMS - term_ord - 1);
            assert_num_terms_within_bounds(&terms, unbounded, included, term_ord + 1);
            assert_num_terms_within_bounds(&terms, unbounded, excluded, term_ord);
        }
        Ok(())
    }

    /// The second item is the value length of the first block if it is fixed.
    fn plain_column(
        index: &Index,
        field_name: &str,
    ) -> crate::Result<(PlainBytesColumn, Option<usize>)> {
        let searcher = index.reader()?.searcher();
        assert_eq!(searcher.segment_readers().len(), 1);
        let fast_fields = searcher.segment_reader(0).fast_fields();
        let handle = &fast_fields.dynamic_column_handles(field_name)?[0];
        let column = FastFieldReaders::open_plain_column(handle)?;
        Ok((column, handle.first_block_fixed_value_num_bytes()?))
    }

    /// Checks `advance` without candidates, and every read path with candidates on both readers.
    fn check_docset(
        new_docset: impl Fn(Option<u32>) -> PlainColumnDocSet,
        max_doc: DocId,
        expected: &BTreeSet<DocId>,
        rng: &mut StdRng,
        context: &str,
    ) {
        let mut docset = new_docset(None);
        let mut driven = BTreeSet::new();
        while docset.doc() != TERMINATED {
            driven.insert(docset.doc());
            docset.advance();
        }
        assert_eq!(&driven, expected, "{context}");
        // With 1 candidate, the docset reads the values of a fixed block one by one.
        for num_candidates in [1, u32::MAX] {
            check_probes(&new_docset, num_candidates, max_doc, expected, rng, context);
        }
    }

    fn check_probes(
        new_docset: &impl Fn(Option<u32>) -> PlainColumnDocSet,
        num_candidates: u32,
        max_doc: DocId,
        expected: &BTreeSet<DocId>,
        rng: &mut StdRng,
        context: &str,
    ) {
        let context = format!("{context}, {num_candidates} candidates");
        let mut docset = new_docset(Some(num_candidates));
        let mut driven = BTreeSet::new();
        docset.seek(0);
        while docset.doc() != TERMINATED {
            driven.insert(docset.doc());
            docset.advance();
        }
        assert_eq!(&driven, expected, "{context}");

        let mut docset = new_docset(Some(num_candidates));
        let mut target = 0;
        while target < max_doc {
            match docset.seek_danger(target) {
                SeekDangerResult::Found => {
                    assert!(expected.contains(&target), "doc {target}, {context}");
                    target += rng.random_range(1..40);
                }
                SeekDangerResult::SeekLowerBound(bound) => {
                    assert!(bound > target, "doc {target}, {context}");
                    assert!(
                        expected.range(target..bound).next().is_none(),
                        "doc {target}, {context}"
                    );
                    target = bound.max(target + rng.random_range(1..40));
                }
            }
        }

        // Batches of consecutive docs and of scattered docs, some of them past the last doc.
        let mut docset = new_docset(Some(num_candidates));
        assert!(docset.cost().probe.prefers_batching());
        let mut first_doc = 0;
        while first_doc < max_doc + 100 {
            let max_gap = if rng.random_bool(0.5) { 2 } else { 40 };
            let docs: Vec<DocId> = (0..rng.random_range(1..300))
                .scan(first_doc, |doc, _| {
                    let current = *doc;
                    *doc += rng.random_range(1..max_gap);
                    Some(current)
                })
                .collect();
            let mut mask = vec![TinySet::EMPTY; docs.len().div_ceil(64)];
            let all_active = rng.random_bool(0.5);
            let active: Vec<bool> = docs
                .iter()
                .map(|_| all_active || rng.random_bool(0.8))
                .collect();
            for (position, _) in active.iter().enumerate().filter(|(_, active)| **active) {
                mask[position / 64].insert_mut((position % 64) as u32);
            }
            docset.seek_danger_batch(&docs, &mut mask);
            for (position, doc) in docs.iter().enumerate() {
                assert_eq!(
                    mask[position / 64].contains((position % 64) as u32),
                    active[position] && expected.contains(doc),
                    "doc {doc}, {context}"
                );
            }
            first_doc = docs[docs.len() - 1] + 1;
        }
    }

    #[test]
    fn docset_agrees_with_a_read_of_each_value() -> crate::Result<()> {
        let mut schema_builder = SchemaBuilder::new();
        let field = schema_builder.add_bytes_field(
            "keys",
            BytesOptions::default().set_fast_codec(StrColumnCodec::Plain),
        );
        let index = Index::create_in_ram(schema_builder.build());
        let mut rng = StdRng::seed_from_u64(7);
        // The values are long, so the column needs more than one block.
        let vocabulary: Vec<Vec<u8>> = (0..300)
            .map(|i| format!("{i:04}{}", "x".repeat(3000)).into_bytes())
            .collect();
        let random_value = |rng: &mut StdRng| vocabulary[rng.random_range(0..300)].clone();
        {
            let mut writer: IndexWriter = index.writer_with_num_threads(1, 100_000_000)?;
            for _ in 0..5000 {
                let mut document = TantivyDocument::default();
                for _ in 0..rng.random_range(0..3) {
                    document.add_bytes(field, &random_value(&mut rng));
                }
                writer.add_document(document)?;
            }
            writer.commit()?;
        }
        let (column, first_block_value_num_bytes) = plain_column(&index, "keys")?;
        assert_eq!(column.get_cardinality(), Cardinality::Multivalued);
        assert!(column.num_blocks() > 1);
        let max_doc = column.num_docs();

        for bounded in [false, true] {
            let keys: Vec<Vec<u8>> = (0..60).map(|_| random_value(&mut rng)).collect();
            let bounds = if bounded {
                BoundsRange::new(
                    Bound::Included(vocabulary[60].clone()),
                    Bound::Excluded(vocabulary[240].clone()),
                )
            } else {
                BoundsRange::new(Bound::Unbounded, Bound::Unbounded)
            };
            let mut expected = BTreeSet::new();
            let mut reader = column.reader();
            for doc in 0..max_doc {
                reader.for_each_value(doc, |value| {
                    if keys.iter().any(|key| key == value) && in_bounds(&bounds, value) {
                        expected.insert(doc);
                    }
                })?;
            }
            let new_docset = |num_candidates: Option<u32>| {
                let predicate = Some(Arc::new(ExplicitKeysPredicate::new(&keys)) as _);
                match num_candidates {
                    None => PlainColumnDocSet::new(column.clone(), predicate, bounds.clone(), 300),
                    Some(num_candidates) => PlainColumnDocSet::new_unpositioned(
                        column.clone(),
                        predicate,
                        bounds.clone(),
                        300,
                        num_candidates,
                        first_block_value_num_bytes,
                    ),
                }
            };
            check_docset(
                new_docset,
                max_doc,
                &expected,
                &mut rng,
                &format!("bounds {bounded}"),
            );
        }
        Ok(())
    }

    #[test]
    fn range_scan_agrees_with_a_read_of_each_value() -> crate::Result<()> {
        // More than one block of values, so a window holds the end of a block and the start of
        // the next one.
        const NUM_DOCS: u64 = 101_000;
        let mut schema_builder = SchemaBuilder::new();
        let plain = BytesOptions::default().set_fast_codec(StrColumnCodec::Plain);
        let field_names = [
            "full",
            "optional",
            "multivalued",
            "short",
            "mixed",
            "fixed_then_mixed",
            "strings",
        ];
        let fields: Vec<Field> = field_names
            .iter()
            .map(|field_name| schema_builder.add_bytes_field(field_name, plain.clone()))
            .collect();
        let index = Index::create_in_ram(schema_builder.build());
        let value = |doc: u64, value_idx: u64| -> [u8; 16] {
            u128::from(doc * 4 + value_idx)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835)
                .to_be_bytes()
        };
        let values_of = |field_idx: usize, doc: u64| -> Vec<Vec<u8>> {
            match field_idx {
                0 => vec![value(doc, 0).to_vec()],
                1 if !doc.is_multiple_of(3) => vec![value(doc, 0).to_vec()],
                2 => (0..doc % 4).map(|idx| value(doc, idx).to_vec()).collect(),
                3 => vec![value(doc, 0)[..8].to_vec()],
                4 => vec![value(doc, 0)[..(doc % 17) as usize].to_vec()],
                // A block of 16-byte values, then a block of values of other lengths.
                5 if doc < 100_000 => vec![value(doc, 0).to_vec()],
                5 => vec![value(doc, 0)[..(doc % 17) as usize].to_vec()],
                // Values that OnPair16 compresses.
                6 => vec![format!("category {} item {doc}", doc % 10).into_bytes()],
                _ => Vec::new(),
            }
        };
        {
            let mut writer: IndexWriter = index.writer_with_num_threads(1, 500_000_000)?;
            for doc in 0..NUM_DOCS {
                let mut document = TantivyDocument::default();
                for (field_idx, &field) in fields.iter().enumerate() {
                    for value in values_of(field_idx, doc) {
                        document.add_bytes(field, &value);
                    }
                }
                writer.add_document(document)?;
            }
            writer.commit()?;
        }
        let mut rng = StdRng::seed_from_u64(11);
        let bound_pairs = [
            // A value of the column, and another 16-byte value.
            (
                value(rng.random_range(0..NUM_DOCS), 0).to_vec(),
                rng.random::<u128>().to_be_bytes().to_vec(),
            ),
            // Bounds of another length are compared as bytes.
            (vec![rng.random::<u8>()], rng.random::<[u8; 17]>().to_vec()),
        ];
        let string_bound = |string: &str| string.as_bytes().to_vec();
        let mut bounds_list = vec![
            BoundsRange::new(
                Bound::Included(string_bound("category 3")),
                Bound::Excluded(string_bound("category 7 item 5")),
            ),
            BoundsRange::new(
                Bound::Excluded(string_bound("category 2 item 5000")),
                Bound::Included(string_bound("category 2 item 9")),
            ),
            BoundsRange::new(Bound::Unbounded, Bound::Unbounded),
            BoundsRange::new(Bound::Excluded(vec![0xff; 16]), Bound::Unbounded),
            BoundsRange::new(Bound::Unbounded, Bound::Excluded(vec![0; 16])),
            BoundsRange::new(
                Bound::Included(vec![0; 16]),
                Bound::Included(vec![0xff; 16]),
            ),
        ];
        for (mut lower, mut upper) in bound_pairs {
            if lower > upper {
                std::mem::swap(&mut lower, &mut upper);
            }
            bounds_list.push(BoundsRange::new(
                Bound::Included(lower.clone()),
                Bound::Excluded(upper.clone()),
            ));
            bounds_list.push(BoundsRange::new(
                Bound::Excluded(lower),
                Bound::Included(upper),
            ));
        }
        let (fixed_then_mixed, _) = plain_column(&index, "fixed_then_mixed")?;
        let mut is_fixed_run = Vec::new();
        fixed_then_mixed.reader().for_each_value_run(
            0..fixed_then_mixed.num_values(),
            |_, values| {
                is_fixed_run.push(matches!(values, PlainValues::Fixed { .. }));
            },
        )?;
        assert_eq!(is_fixed_run, [true, false]);
        let searcher = index.reader()?.searcher();
        let strings_num_bytes: u64 = (0..NUM_DOCS)
            .map(|doc| values_of(6, doc)[0].len() as u64)
            .sum();
        let strings_handles = searcher
            .segment_reader(0)
            .fast_fields()
            .dynamic_column_handles("strings")?;
        assert!(strings_handles[0].num_bytes().get_bytes() < strings_num_bytes / 2);

        for (field_idx, field_name) in field_names.iter().enumerate() {
            let (column, first_block_value_num_bytes) = plain_column(&index, field_name)?;
            let max_doc = column.num_docs();
            for bounds in &bounds_list {
                let expected: BTreeSet<DocId> = (0..NUM_DOCS)
                    .filter(|&doc| {
                        values_of(field_idx, doc)
                            .iter()
                            .any(|value| in_bounds(bounds, value))
                    })
                    .map(|doc| doc as DocId)
                    .collect();
                let context = format!("{field_name}, {bounds:?}");
                let new_docset = |num_candidates: Option<u32>| match num_candidates {
                    None => PlainColumnDocSet::new(column.clone(), None, bounds.clone(), 0),
                    Some(num_candidates) => PlainColumnDocSet::new_unpositioned(
                        column.clone(),
                        None,
                        bounds.clone(),
                        0,
                        num_candidates,
                        first_block_value_num_bytes,
                    ),
                };
                check_docset(new_docset, max_doc, &expected, &mut rng, &context);
            }
        }
        Ok(())
    }
}
