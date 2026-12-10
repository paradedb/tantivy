use std::cmp::Ordering;

use columnar::{Cardinality, Column, MonotonicallyMappableToU64};

use crate::schema::{Field, FieldEntry, FieldType, OwnedValue, Schema};
use crate::vector::search::scan::bound::{Candidate, HeapEntry, TopK};
use crate::vector::write::RowAddress;
use crate::vector::BlockAddress;
use crate::{DocAddress, DocId, Result, Score, SegmentReader, TantivyError};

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

pub(super) fn group_field(schema: &Schema, field: Field) -> Result<&FieldEntry> {
    if (field.field_id() as usize) < schema.num_fields() {
        let entry = schema.get_field_entry(field);
        if entry.is_fast() && matches!(entry.field_type(), FieldType::I64(_) | FieldType::U64(_)) {
            return Ok(entry);
        }
    }
    Err(TantivyError::InvalidArgument(
        "MaxSim requires an i64 or u64 fast field".into(),
    ))
}

pub(super) fn decode_group_key(encoded: u64, signed: bool) -> OwnedValue {
    if signed {
        OwnedValue::I64(i64::from_u64(encoded))
    } else {
        OwnedValue::U64(encoded)
    }
}

pub(super) fn group_column(reader: &SegmentReader, field: Field) -> Result<Column<u64>> {
    let entry = group_field(reader.schema(), field)?;
    let fast_fields = reader.fast_fields();
    let column = if matches!(entry.field_type(), FieldType::I64(_)) {
        fast_fields
            .column_opt::<i64>(entry.name())?
            .map(Column::to_u64_monotonic)
    } else {
        fast_fields.column_opt::<u64>(entry.name())?
    }
    .unwrap_or_else(|| Column::build_empty_column(reader.max_doc()));
    if column.get_cardinality() == Cardinality::Multivalued {
        return Err(TantivyError::InvalidArgument(
            "MaxSim requires a single-valued grouping field".into(),
        ));
    }
    Ok(column)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct GroupCandidate {
    pub(super) key: u64,
    pub(super) candidate: Candidate,
}

impl GroupCandidate {
    pub(super) fn exact(key: u64, doc: DocAddress, score: Score) -> Self {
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

impl HeapEntry for GroupCandidate {
    type Key = u64;

    fn key(self) -> u64 {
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
