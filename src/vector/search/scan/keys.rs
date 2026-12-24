//! Slot identities of a segment's rows: the row itself, or the value its document holds in the
//! key column of a distinct search.

use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};

#[cfg(feature = "plain_codec")]
use columnar::PlainValueReader;
use columnar::{BytesColumn, Cardinality, Column, ColumnType, DynamicColumn};
use rustc_hash::FxHashMap;

use crate::collector::sort_key::Comparator;
use crate::collector::SegmentSortKeyComputer;
use crate::error::DataCorruption;
use crate::schema::{Field, FieldType, Schema, StrColumnCodec};
use crate::vector::search::scan::bound::{ByGroup, ByRow, GroupKey, Unique};
use crate::vector::search::scan::heap::{BestPerKey, ResultHeap, TieBreakHeap};
use crate::vector::telemetry::enter_vector_stage;
use crate::vector::{Nulls, VectorStage};
use crate::{DocId, SegmentReader, TantivyError};

/// What a distinct search held and what its key reads cost; zero without a key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DistinctReport {
    /// Keys among the segment's hits.
    pub(crate) groups: usize,
    /// Rows whose entry in the key column was read.
    pub(crate) key_reads: usize,
    /// Terms decoded from the dictionary and hashed into a key.
    pub(crate) term_decodes: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct DistinctKey {
    pub field: Field,
    pub nulls: Nulls,
}

impl DistinctKey {
    /// Dictionary-encoded text keys use segment-local ordinals until the global merge.
    pub(crate) fn uses_local_keys(self, schema: &Schema) -> bool {
        matches!(
            schema.get_field_entry(self.field).field_type(),
            FieldType::Str(options)
                if options.get_fast_field_codec() == Some(StrColumnCodec::Dictionary)
        )
    }
}

/// How a scan finds the slot identity of its rows.
pub(crate) trait RowKeys {
    type By: Unique;
    /// A shortlisted row's identity, before or after it is read.
    type Held: Copy;
    /// The result heap: one hit per identity.
    type Hits<K: SegmentSortKeyComputer, C: Comparator<K::SegmentSortKey>>: ResultHeap<
        K,
        C,
        Self::By,
    >;

    /// Whether an identity is read from a document's key. Sources then hand every opened
    /// cluster's doc ids.
    const KEYED: bool;
    /// A row whose identity has not been read.
    const UNREAD: Self::Held;

    /// The identity `held` carries, once read.
    fn known(held: Self::Held) -> Option<Self::By>;

    fn hold(by: Self::By) -> Self::Held;

    /// The identity of the row of `doc`, read outside the key stage.
    fn read(&mut self, doc: DocId) -> crate::Result<Self::By>;

    /// Reads the identity of each `(doc, row)` in ascending doc order, as one visit of the key
    /// stage, and hands it to `set` with the row.
    fn read_sorted(
        &mut self,
        rows: &mut [(DocId, u32)],
        set: impl FnMut(u32, Self::By),
    ) -> crate::Result<()>;

    /// The identity of a segment's hit from the key it returned with.
    fn of_hit(key: Option<GroupKey>) -> Self::By;

    /// Whether this key may enter the result heap or contribute to pruning.
    fn accepts(&self, _key: Self::By) -> bool {
        true
    }

    /// What the reads cost so far; `None` when nothing is read.
    fn report(&self) -> Option<DistinctReport>;
}

/// One slot per row: nothing is read.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NoKeys;

impl RowKeys for NoKeys {
    type By = ByRow;
    type Held = ByRow;
    type Hits<K: SegmentSortKeyComputer, C: Comparator<K::SegmentSortKey>> = TieBreakHeap<K, C>;

    const KEYED: bool = false;
    const UNREAD: ByRow = ByRow;

    #[inline(always)]
    fn known(held: ByRow) -> Option<ByRow> {
        Some(held)
    }

    #[inline(always)]
    fn hold(by: ByRow) -> ByRow {
        by
    }

    #[inline(always)]
    fn read(&mut self, _doc: DocId) -> crate::Result<ByRow> {
        Ok(ByRow)
    }

    #[inline(always)]
    fn read_sorted(
        &mut self,
        _rows: &mut [(DocId, u32)],
        _set: impl FnMut(u32, ByRow),
    ) -> crate::Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn of_hit(_key: Option<GroupKey>) -> ByRow {
        ByRow
    }

    fn report(&self) -> Option<DistinctReport> {
        None
    }
}

// --- Key column ---

/// One segment's key column.
enum KeyColumn {
    /// No document of the segment holds a value.
    Absent,
    /// A numeric column, read as its stored `u64` bits.
    Values(Column<u64>),
    /// A dictionary column: term ordinals, decoded through the dictionary.
    Terms(BytesColumn),
    /// Text whose dictionary ordinals can be used directly within the segment.
    Ordinals(BytesColumn),
    /// A term column stored without ordinals: each value is read in full.
    #[cfg(feature = "plain_codec")]
    Plain(PlainValueReader),
}

/// Fails with a schema error naming `field` unless it is a text, bytes, integer, float, bool or
/// date fast field.
pub(crate) fn check_key_field(schema: &Schema, field: Field) -> crate::Result<()> {
    let entry = schema.get_field_entry(field);
    let supported = matches!(
        entry.field_type(),
        FieldType::Str(_)
            | FieldType::Bytes(_)
            | FieldType::U64(_)
            | FieldType::I64(_)
            | FieldType::F64(_)
            | FieldType::Bool(_)
            | FieldType::Date(_)
    );
    if supported && entry.field_type().is_fast() {
        return Ok(());
    }
    Err(TantivyError::SchemaError(format!(
        "distinct vector search needs `{}` to be a text, bytes, integer, float, bool or date fast \
         field",
        entry.name()
    )))
}

/// A row's key from the value its document holds in the segment's key column.
///
/// A numeric value uses its stored bits. Text uses segment-local IDs. A bytes term is hashed
/// once per dictionary ordinal so it can be compared across segments.
pub(crate) struct GroupKeys {
    column: KeyColumn,
    nulls: Nulls,
    /// The key of each term ordinal decoded so far.
    by_ordinal: FxHashMap<u64, GroupKey>,
    term: Vec<u8>,
    /// Scratch: the term ordinal of each row of the batch being read.
    row_ordinals: Vec<Option<u64>>,
    /// Scratch: the batch's ordinals without a key, ascending.
    unread: Vec<u64>,
    report: DistinctReport,
}

/// The key of a term.
fn term_key(term: &[u8]) -> GroupKey {
    GroupKey(Some(
        BuildHasherDefault::<DefaultHasher>::default().hash_one(term),
    ))
}

/// Fails with a schema error naming the field unless its column holds at most one value per
/// document.
fn check_single_valued(name: &str, cardinality: Cardinality) -> crate::Result<()> {
    if cardinality != Cardinality::Multivalued {
        return Ok(());
    }
    Err(TantivyError::SchemaError(format!(
        "distinct vector search needs `{name}` to hold at most one value per document"
    )))
}

impl GroupKeys {
    /// Opens `field`'s column in `segment`. Fails with a schema error naming the field when the
    /// column holds several values per document.
    pub(crate) fn open(segment: &SegmentReader, key: DistinctKey) -> crate::Result<Self> {
        let schema = segment.schema();
        check_key_field(schema, key.field)?;
        let name = schema.get_field_name(key.field);
        let handles = segment.fast_fields().dynamic_column_handles(name)?;
        let column = match handles.first() {
            None => KeyColumn::Absent,
            Some(handle) => match handle.column_type() {
                ColumnType::Str | ColumnType::Bytes => {
                    let column = handle.open()?;
                    check_single_valued(name, column.get_cardinality())?;
                    match column {
                        DynamicColumn::Str(column) if key.uses_local_keys(schema) => {
                            KeyColumn::Ordinals(column.into())
                        }
                        DynamicColumn::Str(column) => KeyColumn::Terms(column.into()),
                        DynamicColumn::Bytes(column) => KeyColumn::Terms(column),
                        #[cfg(feature = "plain_codec")]
                        DynamicColumn::PlainStr(column) => KeyColumn::Plain(column.sparse_reader()),
                        #[cfg(feature = "plain_codec")]
                        DynamicColumn::PlainBytes(column) => {
                            KeyColumn::Plain(column.sparse_reader())
                        }
                        _ => unreachable!("a term column opens as bytes or str"),
                    }
                }
                _ => match handle.open_u64_lenient()? {
                    Some(column) => {
                        check_single_valued(name, column.get_cardinality())?;
                        KeyColumn::Values(column)
                    }
                    None => KeyColumn::Absent,
                },
            },
        };
        Ok(Self {
            column,
            nulls: key.nulls,
            by_ordinal: FxHashMap::default(),
            term: Vec::new(),
            row_ordinals: Vec::new(),
            unread: Vec::new(),
            report: DistinctReport::default(),
        })
    }

    /// The key of the row of `doc`: the value its document holds.
    fn key(&mut self, doc: DocId) -> crate::Result<GroupKey> {
        self.report.key_reads += 1;
        Ok(match &mut self.column {
            KeyColumn::Absent => GroupKey(None),
            KeyColumn::Values(column) => GroupKey(column.first(doc)),
            KeyColumn::Ordinals(column) => GroupKey(column.ords().first(doc)),
            KeyColumn::Terms(column) => match column.ords().first(doc) {
                None => GroupKey(None),
                Some(ordinal) => {
                    if let Some(&key) = self.by_ordinal.get(&ordinal) {
                        return Ok(key);
                    }
                    self.term.clear();
                    column.ord_to_bytes(ordinal, &mut self.term)?;
                    self.report.term_decodes += 1;
                    let key = term_key(&self.term);
                    self.by_ordinal.insert(ordinal, key);
                    key
                }
            },
            #[cfg(feature = "plain_codec")]
            KeyColumn::Plain(reader) => {
                self.term.clear();
                if reader.append_first_value(doc, &mut self.term)? {
                    self.report.term_decodes += 1;
                    term_key(&self.term)
                } else {
                    GroupKey(None)
                }
            }
        })
    }

    /// The keys of `rows`' documents from a dictionary column, handed to `set` with each row.
    /// The batch's ordinals without a key are decoded in one ascending pass over the
    /// dictionary, so a dictionary block is decoded once per batch however many of its terms
    /// the batch holds.
    fn term_keys(
        &mut self,
        rows: &[(DocId, u32)],
        mut set: impl FnMut(u32, ByGroup),
    ) -> crate::Result<()> {
        let KeyColumn::Terms(column) = &self.column else {
            unreachable!("term keys are read from a dictionary column");
        };
        self.report.key_reads += rows.len();
        self.row_ordinals.clear();
        self.unread.clear();
        for &(doc, _) in rows {
            let ordinal = column.ords().first(doc);
            self.row_ordinals.push(ordinal);
            if let Some(ordinal) = ordinal {
                if !self.by_ordinal.contains_key(&ordinal) {
                    self.unread.push(ordinal);
                }
            }
        }
        self.unread.sort_unstable();
        self.unread.dedup();
        let (unread, by_ordinal) = (&self.unread, &mut self.by_ordinal);
        let mut decoded = 0;
        let found = column.dictionary().sorted_ords_to_term_cb(unread, |term| {
            by_ordinal.insert(unread[decoded], term_key(term));
            decoded += 1;
        })?;
        if !found || decoded != unread.len() {
            return Err(DataCorruption::comment_only(
                "a key column's term ordinal is missing from its dictionary",
            )
            .into());
        }
        self.report.term_decodes += decoded;
        for (&(_, row), ordinal) in rows.iter().zip(&self.row_ordinals) {
            let key = ordinal.map_or(GroupKey(None), |ordinal| self.by_ordinal[&ordinal]);
            set(row, ByGroup(key));
        }
        Ok(())
    }
}

impl RowKeys for GroupKeys {
    type By = ByGroup;
    type Held = Option<ByGroup>;
    type Hits<K: SegmentSortKeyComputer, C: Comparator<K::SegmentSortKey>> = BestPerKey<K, C>;

    const KEYED: bool = true;
    const UNREAD: Option<ByGroup> = None;

    #[inline]
    fn known(held: Option<ByGroup>) -> Option<ByGroup> {
        held
    }

    #[inline]
    fn hold(by: ByGroup) -> Option<ByGroup> {
        Some(by)
    }

    fn read(&mut self, doc: DocId) -> crate::Result<ByGroup> {
        Ok(ByGroup(self.key(doc)?))
    }

    fn read_sorted(
        &mut self,
        rows: &mut [(DocId, u32)],
        mut set: impl FnMut(u32, ByGroup),
    ) -> crate::Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let _stage = enter_vector_stage(VectorStage::KeyRead);
        rows.sort_unstable();
        if matches!(self.column, KeyColumn::Terms(_)) {
            return self.term_keys(rows, set);
        }
        for &(doc, row) in rows.iter() {
            set(row, ByGroup(self.key(doc)?));
        }
        Ok(())
    }

    #[inline]
    fn of_hit(key: Option<GroupKey>) -> ByGroup {
        ByGroup(key.expect("a distinct search's hits carry their keys"))
    }

    fn accepts(&self, ByGroup(GroupKey(key)): ByGroup) -> bool {
        self.nulls == Nulls::Group || key.is_some()
    }

    fn report(&self) -> Option<DistinctReport> {
        Some(self.report)
    }
}

#[cfg(all(test, feature = "plain_codec"))]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;
    use crate::index::IndexSettings;
    use crate::schema::{BytesOptions, SchemaBuilder};
    use crate::vector::storage::io::test_support::PagedDirectory;
    use crate::{Index, IndexWriter, TantivyDocument};

    #[test]
    fn plain_key_read_does_not_load_its_block() -> crate::Result<()> {
        const NUM_DOCS: usize = 4_096;
        const KEY_NUM_BYTES: usize = 16;
        let mut schema_builder = SchemaBuilder::new();
        let field = schema_builder.add_bytes_field(
            "key",
            BytesOptions::default().set_fast_codec(StrColumnCodec::Plain),
        );
        let directory = PagedDirectory::default();
        let index = Index::create(
            directory.clone(),
            schema_builder.build(),
            IndexSettings::default(),
        )?;
        let mut writer: IndexWriter = index.writer_for_tests()?;
        // Random keys do not compress, so the codec writes them in a fixed block.
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..NUM_DOCS {
            let mut doc = TantivyDocument::default();
            doc.add_bytes(field, &rng.random::<[u8; KEY_NUM_BYTES]>());
            writer.add_document(doc)?;
        }
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let key = DistinctKey {
            field,
            nulls: Nulls::Group,
        };
        let mut keys = GroupKeys::open(searcher.segment_reader(0), key)?;

        directory.fast_reads.lock().unwrap().clear();
        let first_key = keys.read(0)?;
        let last_key = keys.read(NUM_DOCS as DocId - 1)?;
        assert_ne!(first_key.0, last_key.0);
        let num_bytes_read: usize = directory
            .fast_reads
            .lock()
            .unwrap()
            .iter()
            .map(|(_, range)| range.len())
            .sum();
        assert!(num_bytes_read < NUM_DOCS * KEY_NUM_BYTES / 10);
        Ok(())
    }
}
