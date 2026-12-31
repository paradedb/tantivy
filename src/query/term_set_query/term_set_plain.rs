//! A plain column has no term ordinals, so a [`TermPredicate`] tests the values themselves.

use std::ops::{Bound, Range};
use std::sync::Arc;

use columnar::{Cardinality, ColumnType, PlainBytesColumn, PlainValueReader, RowId};
use common::bounds::BoundsRange;
use common::TinySet;
use rustc_hash::FxHashSet;

use super::term_predicate::{
    find_in_window_mask, prepare_tinyset_buf, scale_size_hint, try_for_each_set_bit, TermPredicate,
    COLUMN_WINDOW_DOCS, COLUMN_WINDOW_WORDS,
};
use crate::docset::{ProbeCost, SeekDangerResult};
use crate::termdict::TermDictionary;
use crate::{DocId, DocSet, DocSetCost, DriveCost, TERMINATED};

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

/// The docs of a plain column with a value that `predicate` accepts within `bounds`.
pub(super) struct PlainColumnDocSet {
    column: PlainBytesColumn,
    reader: PlainValueReader,
    predicate: Arc<dyn TermPredicate>,
    bounds: BoundsRange<Vec<u8>>,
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
    pub(super) fn new(
        column: PlainBytesColumn,
        predicate: Arc<dyn TermPredicate>,
        bounds: BoundsRange<Vec<u8>>,
        distinct_values: u64,
    ) -> Self {
        let mut docset = Self::new_unpositioned(column, predicate, bounds, distinct_values);
        if docset.doc_id != TERMINATED {
            docset.seek(0);
        }
        docset
    }

    pub(super) fn new_unpositioned(
        column: PlainBytesColumn,
        predicate: Arc<dyn TermPredicate>,
        bounds: BoundsRange<Vec<u8>>,
        distinct_values: u64,
    ) -> Self {
        let max_doc = column.num_docs();
        let empty = max_doc == 0 || column.num_values() == 0;
        Self {
            reader: column.reader(),
            column,
            predicate,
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
        read_values(
            &mut self.reader,
            rows.clone(),
            &mut self.data,
            &mut self.offsets,
        );
        if self.column.get_cardinality() == Cardinality::Full && self.bounds.is_unbounded() {
            self.predicate.filter_bytes(
                &self.data,
                &self.offsets,
                &mut self.window_mask[..num_words],
            );
            return;
        }

        let matching_rows = &mut self.matching_rows;
        matching_rows.clear();
        for_each_match(
            self.predicate.as_ref(),
            &self.bounds,
            &mut self.data,
            &mut self.offsets,
            &mut self.kept,
            &mut self.matches,
            |idx| matching_rows.push(rows.start + idx as RowId),
        );
        self.column
            .column_index()
            .select_batch_in_place(base, matching_rows);
        for &doc in matching_rows.iter() {
            let offset = doc - base;
            self.window_mask[(offset / 64) as usize].insert_mut(offset % 64);
        }
    }

    fn find_in_window(&self, from_doc: DocId) -> Option<DocId> {
        find_in_window_mask(&self.window, &self.window_mask, from_doc)
    }

    /// Returns true if a value of `doc` matches.
    fn probe_doc(&mut self, doc: DocId) -> bool {
        let rows = self.column.column_index().value_row_ids(doc);
        if rows.is_empty() {
            return false;
        }
        read_values(&mut self.reader, rows, &mut self.data, &mut self.offsets);
        let mut is_match = false;
        for_each_match(
            self.predicate.as_ref(),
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
    fn advance(&mut self) -> DocId {
        debug_assert!(self.positioned);
        if self.doc_id == TERMINATED {
            return TERMINATED;
        }
        self.seek(self.doc_id + 1)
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
                self.predicate
                    .filter_bytes(&self.data, &self.offsets, &mut mask[..words]);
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
            self.predicate.as_ref(),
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
        let Some(estimated_keys) = self.predicate.estimated_distinct_keys() else {
            return remaining;
        };
        scale_size_hint(remaining, estimated_keys, self.distinct_values)
    }

    fn cost(&self) -> DocSetCost {
        let probe = ProbeCost::PLAIN_BLOCK.saturating_add(self.predicate.probe_cost());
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
    use crate::postings::TermInfo;
    use crate::schema::{BytesOptions, SchemaBuilder};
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
        let searcher = index.reader()?.searcher();
        let column = searcher
            .segment_reader(0)
            .fast_fields()
            .plain_bytes("keys")?
            .unwrap();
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
            let new_docset = || {
                let predicate = Arc::new(ExplicitKeysPredicate::new(&keys));
                PlainColumnDocSet::new(column.clone(), predicate, bounds.clone(), 300)
            };

            let mut docset = new_docset();
            let mut driven = BTreeSet::new();
            while docset.doc() != TERMINATED {
                driven.insert(docset.doc());
                docset.advance();
            }
            assert_eq!(driven, expected, "bounds {bounded}");

            // Batches of consecutive docs and of scattered docs, some of them past the last doc.
            let mut docset = new_docset();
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
                let active: Vec<bool> = docs.iter().map(|_| rng.random_bool(0.8)).collect();
                for (position, _) in active.iter().enumerate().filter(|(_, active)| **active) {
                    mask[position / 64].insert_mut((position % 64) as u32);
                }
                docset.seek_danger_batch(&docs, &mut mask);
                for (position, doc) in docs.iter().enumerate() {
                    assert_eq!(
                        mask[position / 64].contains((position % 64) as u32),
                        active[position] && expected.contains(doc),
                        "doc {doc}, bounds {bounded}"
                    );
                }
                first_doc = docs[docs.len() - 1] + 1;
            }
        }
        Ok(())
    }
}
