//! Slot identities of a segment scan's rows: the row itself, or the value its document holds in
//! the distinct-by column.

use std::hash::BuildHasher;

#[cfg(feature = "plain_codec")]
use columnar::PlainValueReader;
use columnar::{BytesColumn, Column, ColumnType, DynamicColumn};
use rustc_hash::{FxBuildHasher, FxHashMap};

use crate::schema::{Field, FieldType, Schema};
use crate::vector::search::scan::bound::{ByGroup, ByRow, GroupKey, Unique};
use crate::{DocId, SegmentReader, TantivyError};

/// What a distinct search held, what its key reads cost and how far its probe was extended; zero
/// without a distinct key.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DistinctReport {
    /// Groups among the segment's hits.
    pub(crate) groups: usize,
    /// Rows whose entry in the key column was read.
    pub(crate) key_reads: usize,
    /// Dictionary terms decoded and hashed into a key.
    pub(crate) term_decodes: usize,
    /// First offers past the reject whose key took a slot.
    pub(crate) new: usize,
    /// First offers past the reject whose key was already held.
    pub(crate) dup: usize,
    /// Extension rounds run after the probe's own pass.
    pub(crate) rounds: usize,
    /// Work units the extension rounds were granted.
    pub(crate) extra_work: f64,
}

/// How a scan finds the slot identity of its rows.
pub(crate) trait RowKeys {
    type By: Unique;

    /// Whether slots are keyed by a column value. Sources then hand doc ids for every cluster.
    const DISTINCT: bool;

    /// The identity of every row when it needs no document; `None` when it does.
    fn without_doc() -> Option<Self::By>;

    /// Writes the identity of `count` rows to `out`, the `i`-th from `docs[keep[i]]`, or from
    /// `docs[i]` without `keep`. `docs` is `None` only when no identity needs a document.
    fn kept(
        &mut self,
        count: usize,
        docs: Option<&[DocId]>,
        keep: Option<&[u32]>,
        out: &mut Vec<Self::By>,
    ) -> crate::Result<()>;

    /// The identity of the row of `doc`.
    fn of_doc(&mut self, doc: DocId) -> crate::Result<Self::By>;

    /// The group a row of identity `by` counts under in the results.
    fn group(by: Self::By) -> GroupKey;

    /// The identity of the `i`-th hit of a segment whose hits have `groups`, empty when slots are
    /// rows.
    fn hit(groups: &[GroupKey], i: usize) -> Self::By;

    /// What the reads cost so far.
    fn report(&self) -> DistinctReport;
}

/// One slot per row: no column is read.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NoKeys;

impl RowKeys for NoKeys {
    type By = ByRow;

    const DISTINCT: bool = false;

    #[inline]
    fn without_doc() -> Option<ByRow> {
        Some(ByRow)
    }

    #[inline]
    fn kept(
        &mut self,
        count: usize,
        _docs: Option<&[DocId]>,
        _keep: Option<&[u32]>,
        out: &mut Vec<ByRow>,
    ) -> crate::Result<()> {
        out.clear();
        out.resize(count, ByRow);
        Ok(())
    }

    #[inline]
    fn of_doc(&mut self, _doc: DocId) -> crate::Result<ByRow> {
        Ok(ByRow)
    }

    fn group(_by: ByRow) -> GroupKey {
        GroupKey::default()
    }

    #[inline]
    fn hit(_groups: &[GroupKey], _i: usize) -> ByRow {
        ByRow
    }

    fn report(&self) -> DistinctReport {
        DistinctReport::default()
    }
}

// --- Key column ---

/// One segment's distinct-by column.
enum KeyColumn {
    /// No document of the segment holds a value.
    Absent,
    /// An integer-family column, read as its stored `u64` bits.
    Values(Column<u64>),
    /// A dictionary column: term ordinals, decoded through the dictionary.
    Terms(BytesColumn),
    /// A dictionary column stored without ordinals: each value is read in full.
    #[cfg(feature = "plain_codec")]
    Plain(PlainValueReader),
}

/// Whether a field of `field_type` can key distinct results.
pub(crate) fn supports_distinct(field_type: &FieldType) -> bool {
    matches!(
        field_type,
        FieldType::Str(_)
            | FieldType::U64(_)
            | FieldType::I64(_)
            | FieldType::F64(_)
            | FieldType::Bool(_)
            | FieldType::Date(_)
            | FieldType::Bytes(_)
    ) && field_type.is_fast()
}

/// Fails unless `field` of `schema` is a fast field that can key distinct results.
pub(crate) fn check_distinct_field(schema: &Schema, field: Field) -> crate::Result<()> {
    let entry = schema.get_field_entry(field);
    if supports_distinct(entry.field_type()) {
        return Ok(());
    }
    Err(TantivyError::SchemaError(format!(
        "distinct vector search needs `{}` to be a text, bytes, integer, float, bool or date fast \
         field",
        entry.name()
    )))
}

/// A row's group from the value of its document in the segment's distinct-by column.
///
/// Integer-family values are their stored bits. A term is hashed once per ordinal and remembered
/// for the segment, so only rows whose key is read decode a term.
pub(crate) struct GroupKeys {
    column: KeyColumn,
    /// Group of each term ordinal decoded so far.
    by_ordinal: FxHashMap<u64, GroupKey>,
    /// `(doc, position)` of the rows being read, sorted by doc.
    order: Vec<(DocId, u32)>,
    term: Vec<u8>,
    report: DistinctReport,
}

impl GroupKeys {
    /// Opens `field`'s column in `segment`.
    pub(crate) fn open(segment: &SegmentReader, field: Field) -> crate::Result<Self> {
        let schema = segment.schema();
        check_distinct_field(schema, field)?;
        let name = schema.get_field_name(field);
        let handles = segment.fast_fields().dynamic_column_handles(name)?;
        let column = match handles.first() {
            None => KeyColumn::Absent,
            Some(handle) => match handle.column_type() {
                ColumnType::Str | ColumnType::Bytes => match handle.open()? {
                    DynamicColumn::Str(column) => KeyColumn::Terms(BytesColumn::clone(&column)),
                    DynamicColumn::Bytes(column) => KeyColumn::Terms(column),
                    #[cfg(feature = "plain_codec")]
                    DynamicColumn::PlainStr(column) => KeyColumn::Plain(column.reader()),
                    #[cfg(feature = "plain_codec")]
                    DynamicColumn::PlainBytes(column) => KeyColumn::Plain(column.reader()),
                    _ => unreachable!("a dictionary column opens as bytes or str"),
                },
                ColumnType::IpAddr => {
                    return Err(TantivyError::SchemaError(format!(
                        "distinct vector search cannot key by the ip field `{name}`"
                    )));
                }
                _ => match handle.open_u64_lenient()? {
                    Some(column) => KeyColumn::Values(column),
                    None => KeyColumn::Absent,
                },
            },
        };
        Ok(Self {
            column,
            by_ordinal: FxHashMap::default(),
            order: Vec::new(),
            term: Vec::new(),
            report: DistinctReport::default(),
        })
    }

    /// The group of the row of `doc`.
    fn read(&mut self, doc: DocId) -> crate::Result<GroupKey> {
        self.report.key_reads += 1;
        let value = match &mut self.column {
            KeyColumn::Absent => None,
            KeyColumn::Values(column) => column.first(doc),
            KeyColumn::Terms(column) => match column.ords().first(doc) {
                None => None,
                Some(ordinal) => {
                    if let Some(&group) = self.by_ordinal.get(&ordinal) {
                        return Ok(group);
                    }
                    self.term.clear();
                    column.ord_to_bytes(ordinal, &mut self.term)?;
                    self.report.term_decodes += 1;
                    let group = GroupKey(Some(FxBuildHasher.hash_one(&self.term[..])));
                    self.by_ordinal.insert(ordinal, group);
                    return Ok(group);
                }
            },
            #[cfg(feature = "plain_codec")]
            KeyColumn::Plain(reader) => {
                self.term.clear();
                if reader.append_first_value(doc, &mut self.term)? {
                    self.report.term_decodes += 1;
                    Some(FxBuildHasher.hash_one(&self.term[..]))
                } else {
                    None
                }
            }
        };
        Ok(GroupKey(value))
    }
}

impl RowKeys for GroupKeys {
    type By = ByGroup;

    const DISTINCT: bool = true;

    #[inline]
    fn without_doc() -> Option<ByGroup> {
        None
    }

    fn kept(
        &mut self,
        count: usize,
        docs: Option<&[DocId]>,
        keep: Option<&[u32]>,
        out: &mut Vec<ByGroup>,
    ) -> crate::Result<()> {
        let docs = docs.expect("a distinct scan's rows carry their doc ids");
        self.order.clear();
        match keep {
            Some(keep) => self.order.extend(
                keep.iter()
                    .enumerate()
                    .map(|(position, &row)| (docs[row as usize], position as u32)),
            ),
            None => self
                .order
                .extend((0u32..).zip(docs).map(|(i, &doc)| (doc, i))),
        }
        debug_assert_eq!(self.order.len(), count);
        // Column reads in ascending doc order.
        self.order.sort_unstable();
        out.clear();
        out.resize(count, ByGroup(GroupKey::default()));
        let mut order = std::mem::take(&mut self.order);
        for &(doc, position) in &order {
            out[position as usize] = ByGroup(self.read(doc)?);
        }
        order.clear();
        self.order = order;
        Ok(())
    }

    fn of_doc(&mut self, doc: DocId) -> crate::Result<ByGroup> {
        Ok(ByGroup(self.read(doc)?))
    }

    #[inline]
    fn group(by: ByGroup) -> GroupKey {
        by.0
    }

    #[inline]
    fn hit(groups: &[GroupKey], i: usize) -> ByGroup {
        ByGroup(groups[i])
    }

    fn report(&self) -> DistinctReport {
        self.report
    }
}
