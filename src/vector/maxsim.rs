use std::cmp::Ordering;
use std::hash::Hash;

use columnar::{
    Cardinality, Column, ColumnType, DynamicColumn, MonotonicallyMappableToU64, StrColumn,
    StrColumnCodec,
};

use crate::error::DataCorruption;
use crate::schema::{Field, FieldEntry, FieldType, OwnedValue, Schema};
use crate::vector::search::scan::bound::{Candidate, HeapEntry, TopK};
use crate::vector::write::RowAddress;
use crate::vector::BlockAddress;
use crate::{DateTime, DocAddress, DocId, Result, Score, SegmentReader, TantivyError};

/// A group ranked by its best chunk's similarity.
#[derive(Debug, Clone, PartialEq)]
pub struct MaxSimHit {
    /// Value of the grouping field.
    pub group_key: OwnedValue,
    /// Full-precision similarity of the winning chunk.
    pub similarity: Score,
    /// Address of the winning chunk.
    pub best_chunk: DocAddress,
}

pub(super) fn group_field(schema: &Schema, field: Field) -> Result<(&FieldEntry, ColumnType)> {
    if (field.field_id() as usize) < schema.num_fields() {
        let entry = schema.get_field_entry(field);
        if entry.is_fast() {
            let column_type = match entry.field_type() {
                FieldType::I64(_) => Some(ColumnType::I64),
                FieldType::U64(_) => Some(ColumnType::U64),
                FieldType::Bool(_) => Some(ColumnType::Bool),
                FieldType::Date(_) => Some(ColumnType::DateTime),
                FieldType::Str(_) => Some(ColumnType::Str),
                _ => None,
            };
            if let Some(column_type) = column_type {
                return Ok((entry, column_type));
            }
        }
    }
    Err(TantivyError::InvalidArgument(
        "MaxSim requires an i64, u64, boolean, date, or string fast field".into(),
    ))
}

/// A group key resolved from the fast field before merging segment results.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum MaxSimGroupKey {
    /// Signed integer.
    I64(i64),
    /// Unsigned integer.
    U64(u64),
    /// Boolean.
    Bool(bool),
    /// Date or timestamp at the fast field's configured precision.
    Date(DateTime),
    /// String.
    Str(String),
}

impl From<&MaxSimGroupKey> for OwnedValue {
    fn from(key: &MaxSimGroupKey) -> Self {
        match key {
            MaxSimGroupKey::I64(value) => Self::I64(*value),
            MaxSimGroupKey::U64(value) => Self::U64(*value),
            MaxSimGroupKey::Bool(value) => Self::Bool(*value),
            MaxSimGroupKey::Date(value) => Self::Date(*value),
            MaxSimGroupKey::Str(value) => Self::Str(value.clone()),
        }
    }
}

pub(super) struct GroupColumn {
    pub(super) ordinals: Column<u64>,
    column_type: ColumnType,
    strings: Option<StrColumn>,
}

impl GroupColumn {
    pub(super) fn open(reader: &SegmentReader, field: Field) -> Result<Self> {
        let (entry, column_type) = group_field(reader.schema(), field)?;
        let handle = reader
            .fast_fields()
            .dynamic_column_handle(entry.name(), column_type)?;
        let mut strings = None;
        let ordinals = match handle {
            Some(handle) if column_type == ColumnType::Str => {
                if handle.str_codec() == Some(StrColumnCodec::Plain) {
                    return Err(TantivyError::InvalidArgument(
                        "MaxSim requires dictionary-encoded string fast fields".into(),
                    ));
                }
                let DynamicColumn::Str(column) = handle.open()? else {
                    return Err(DataCorruption::comment_only("invalid string fast field").into());
                };
                let ordinals = column.ords().clone();
                strings = Some(column);
                ordinals
            }
            Some(handle) => handle
                .open_u64_lenient()?
                .expect("MaxSim scalar fast fields are backed by u64"),
            None => Column::build_empty_column(reader.max_doc()),
        };
        if ordinals.get_cardinality() == Cardinality::Multivalued {
            return Err(TantivyError::InvalidArgument(
                "MaxSim requires a single-valued grouping field".into(),
            ));
        }
        Ok(Self {
            ordinals,
            column_type,
            strings,
        })
    }

    pub(super) fn key(&self, doc: DocId) -> Result<MaxSimGroupKey> {
        let key = self.ordinals.first(doc).expect("MaxSim winner has a key");
        Ok(match self.column_type {
            ColumnType::I64 => MaxSimGroupKey::I64(i64::from_u64(key)),
            ColumnType::U64 => MaxSimGroupKey::U64(key),
            ColumnType::Bool => MaxSimGroupKey::Bool(bool::from_u64(key)),
            ColumnType::DateTime => MaxSimGroupKey::Date(DateTime::from_u64(key)),
            ColumnType::Str => {
                let mut value = String::new();
                let strings = self
                    .strings
                    .as_ref()
                    .expect("MaxSim winner has a string column");
                if !strings.ord_to_str(key, &mut value)? {
                    return Err(
                        DataCorruption::comment_only("invalid MaxSim string ordinal").into(),
                    );
                }
                MaxSimGroupKey::Str(value)
            }
            _ => unreachable!("group_field checks the supported column types"),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GroupCandidate<K = u64> {
    pub(super) key: K,
    pub(super) candidate: Candidate,
}

impl<K> GroupCandidate<K> {
    pub(super) fn exact(key: K, doc: DocAddress, score: Score) -> Self {
        Self {
            key,
            candidate: Candidate::exact(
                RowAddress {
                    segment_ord: doc.segment_ord,
                    block_address: BlockAddress::new(0, doc.doc_id),
                },
                score,
            ),
        }
    }

    pub(super) fn address(self) -> DocAddress {
        let address = self.candidate.address;
        DocAddress::new(address.segment_ord, address.block_address.row)
    }
}

impl<K: Copy + Eq + Hash + Ord> HeapEntry for GroupCandidate<K> {
    type Key = K;

    fn key(self) -> K {
        self.key
    }

    fn candidate(self) -> Candidate {
        self.candidate
    }

    fn worst_key_cmp(self, other: Self) -> Ordering {
        other.key.cmp(&self.key)
    }
}

pub(super) struct GroupWinners {
    keys: Column<u64>,
    winners: TopK<GroupCandidate>,
}

impl GroupWinners {
    pub(super) fn new(keys: Column<u64>, limit: usize) -> Self {
        Self {
            keys,
            winners: TopK::new(limit),
        }
    }

    pub(super) fn offer(&mut self, doc: DocId, score: Score) -> Option<Score> {
        let cutoff = self.winners.kth_lower();
        if !score.is_finite() || cutoff.is_some_and(|cutoff| score < cutoff) {
            return cutoff;
        }
        if let Some(key) = self.keys.first(doc) {
            self.winners
                .upsert(GroupCandidate::exact(key, DocAddress::new(0, doc), score));
        }
        self.winners.kth_lower()
    }

    pub(super) fn cutoff(&self) -> Option<Score> {
        self.winners.kth_lower()
    }

    pub(super) fn len(&self) -> usize {
        self.winners.len()
    }

    pub(super) fn hits(&self) -> impl Iterator<Item = (Score, DocId)> + '_ {
        self.winners
            .candidates()
            .map(|hit| (hit.candidate.bound.lower(), hit.address().doc_id))
    }
}
