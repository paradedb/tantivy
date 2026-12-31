//! Codec of a merged `Str` or `Bytes` column required with `StrColumnCodec::Auto`.

use std::hash::BuildHasher;
use std::io;
use std::sync::{Arc, Mutex};

use common::file_slice::FileSlice;
use common::{BitSet, ReadOnlyBitSet};
use hashbrown::HashTable;
use rustc_hash::FxBuildHasher;
use sstable::{Dictionary, VoidSSTable};

use super::GroupedColumns;
use super::merge_dict_column::{compute_term_bitsets, count_merged_terms};
use crate::columnar::resolve_auto_codec;
use crate::{
    BytesColumn, Column, ColumnIndex, ColumnValues, DynamicColumn, MergeRowOrder, PlainBytesColumn,
    PlainValueReader, RowId, StrColumn, StrColumnCodec,
};

/// Returns the rows of the input `columnar_ord` kept by the merge, or `None` if it keeps all of
/// them.
fn alive_bitset(merge_row_order: &MergeRowOrder, columnar_ord: usize) -> Option<&ReadOnlyBitSet> {
    match merge_row_order {
        MergeRowOrder::Stack(_) => None,
        MergeRowOrder::Shuffled(shuffle_merge_order) => {
            shuffle_merge_order.alive_bitsets[columnar_ord].as_ref()
        }
    }
}

/// Returns the value indexes of the rows kept by the merge, in increasing order.
fn alive_value_ids<'a>(
    column_index: &'a ColumnIndex,
    num_values: u32,
    alive_bitset: Option<&'a ReadOnlyBitSet>,
) -> Box<dyn Iterator<Item = RowId> + 'a> {
    match alive_bitset {
        None => Box::new(0..num_values),
        Some(alive_bitset) => Box::new(
            alive_bitset
                .iter()
                .flat_map(|row_id| column_index.value_row_ids(row_id)),
        ),
    }
}

fn num_values_after_merge(
    column_index: &ColumnIndex,
    num_values: u32,
    alive_bitset: Option<&ReadOnlyBitSet>,
) -> u64 {
    match alive_bitset {
        None => num_values as u64,
        Some(alive_bitset) => alive_bitset
            .iter()
            .map(|row_id| column_index.value_row_ids(row_id).len() as u64)
            .sum(),
    }
}

/// Returns the terms of each dictionary encoded input used by the rows of a shuffled merge, or
/// `None` for a stacked merge.
fn alive_term_bitsets(
    dictionary_columns: &[Option<BytesColumn>],
    merge_row_order: &MergeRowOrder,
) -> Option<Vec<Option<BitSet>>> {
    match merge_row_order {
        MergeRowOrder::Stack(_) => None,
        MergeRowOrder::Shuffled(shuffle_merge_order) => Some(compute_term_bitsets(
            dictionary_columns,
            shuffle_merge_order,
        )),
    }
}

/// `grouped_columns.columns` has one entry per merged columnar. With `Dictionary`, its plain
/// inputs are replaced by dictionary encoded inputs.
pub(super) fn resolve_merged_auto_codec(
    mut grouped_columns: GroupedColumns,
    merge_row_order: &MergeRowOrder,
    min_values_per_term: u32,
    max_codec_conversion_bytes: u64,
) -> io::Result<(StrColumnCodec, GroupedColumns)> {
    let num_columnars = grouped_columns.columns.len();
    let mut num_values: u64 = 0;
    let mut max_num_terms: u64 = 0;
    let mut dictionary_columns: Vec<Option<BytesColumn>> = Vec::with_capacity(num_columnars);
    let mut plain_columns: Vec<Option<PlainBytesColumn>> = Vec::with_capacity(num_columnars);
    for (columnar_ord, column_opt) in grouped_columns.columns.iter().enumerate() {
        let alive_rows = alive_bitset(merge_row_order, columnar_ord);
        let (dictionary_column, plain_column): (Option<BytesColumn>, Option<PlainBytesColumn>) =
            match column_opt {
                Some(DynamicColumn::Str(str_column)) => (Some(str_column.clone().into()), None),
                Some(DynamicColumn::Bytes(bytes_column)) => (Some(bytes_column.clone()), None),
                Some(DynamicColumn::PlainStr(plain_str_column)) => {
                    (None, Some(plain_str_column.clone().into()))
                }
                Some(DynamicColumn::PlainBytes(plain_bytes_column)) => {
                    (None, Some(plain_bytes_column.clone()))
                }
                _ => (None, None),
            };
        if let Some(bytes_column) = &dictionary_column {
            let ords = bytes_column.ords();
            let column_num_values =
                num_values_after_merge(&ords.index, ords.values.num_vals(), alive_rows);
            num_values += column_num_values;
            max_num_terms += (bytes_column.num_terms() as u64).min(column_num_values);
        }
        if let Some(plain_column) = &plain_column {
            num_values += num_values_after_merge(
                plain_column.column_index(),
                plain_column.num_values(),
                alive_rows,
            );
        }
        dictionary_columns.push(dictionary_column);
        plain_columns.push(plain_column);
    }
    let mut converted_values_and_dictionary = None;
    if plain_columns.iter().any(Option::is_some) {
        converted_values_and_dictionary = ConvertedValues::read(
            &plain_columns,
            merge_row_order,
            min_values_per_term,
            num_values,
            max_codec_conversion_bytes,
        )?;
        if converted_values_and_dictionary.is_none() {
            return Ok((StrColumnCodec::Plain, grouped_columns));
        }
    }
    // A converted input has no unused term, so its entry is `None`.
    let term_bitsets = alive_term_bitsets(&dictionary_columns, merge_row_order);
    if let Some((converted_values, dictionary)) = converted_values_and_dictionary {
        max_num_terms += dictionary.num_terms() as u64;
        let converted_values = Arc::new(converted_values);
        let dictionary = Arc::new(dictionary);
        for (dictionary_column, plain_column_opt) in
            dictionary_columns.iter_mut().zip(&plain_columns)
        {
            if let Some(plain_column) = plain_column_opt {
                *dictionary_column = Some(dictionary_encoded_column(
                    plain_column,
                    &dictionary,
                    &converted_values,
                ));
            }
        }
    }
    if resolve_auto_codec(min_values_per_term, num_values, max_num_terms) == StrColumnCodec::Plain {
        let num_terms = count_merged_terms(&dictionary_columns, term_bitsets.as_deref())?;
        if resolve_auto_codec(min_values_per_term, num_values, num_terms) == StrColumnCodec::Plain {
            return Ok((StrColumnCodec::Plain, grouped_columns));
        }
    }
    for (column_opt, dictionary_column) in
        grouped_columns.columns.iter_mut().zip(dictionary_columns)
    {
        let Some(bytes_column) = dictionary_column else {
            continue;
        };
        match column_opt {
            Some(DynamicColumn::PlainStr(_)) => {
                *column_opt = Some(DynamicColumn::Str(StrColumn::wrap(bytes_column)));
            }
            Some(DynamicColumn::PlainBytes(_)) => {
                *column_opt = Some(DynamicColumn::Bytes(bytes_column));
            }
            _ => {}
        }
    }
    grouped_columns.term_bitsets = term_bitsets;
    Ok((StrColumnCodec::Dictionary, grouped_columns))
}

fn value_at<'a>(value_bytes: &'a [u8], value_ends: &[u32], value_id: u32) -> &'a [u8] {
    let start = match value_id {
        0 => 0,
        _ => value_ends[value_id as usize - 1] as usize,
    };
    &value_bytes[start..value_ends[value_id as usize] as usize]
}

/// The distinct values of the rows that the merge keeps from the plain inputs of a column, with
/// their term ordinals in the one dictionary that the converted inputs share.
#[derive(Default)]
struct ConvertedValues {
    /// The values, in the order they are first read.
    value_bytes: Vec<u8>,
    /// `value_bytes[value_ends[id - 1]..value_ends[id]]` is the value of id `id`, starting at
    /// 0 for the first one.
    value_ends: Vec<u32>,
    /// The value ids, hashed by value.
    value_ids: HashTable<u32>,
    /// The term ordinal of each value id.
    term_ords: Vec<u32>,
}

impl ConvertedValues {
    /// Returns `None` if the values take more than `max_num_bytes`, or if they make a merged column
    /// of `num_values` values plain.
    fn read(
        plain_columns: &[Option<PlainBytesColumn>],
        merge_row_order: &MergeRowOrder,
        min_values_per_term: u32,
        num_values: u64,
        max_num_bytes: u64,
    ) -> io::Result<Option<(ConvertedValues, Dictionary<VoidSSTable>)>> {
        // `value_ends` addresses the value bytes with `u32` offsets.
        let max_num_bytes = max_num_bytes.min(u32::MAX as u64);
        let mut converted_values = ConvertedValues::default();
        let mut value: Vec<u8> = Vec::new();
        for (columnar_ord, plain_column_opt) in plain_columns.iter().enumerate() {
            let Some(plain_column) = plain_column_opt else {
                continue;
            };
            let mut value_reader = plain_column.reader();
            for value_idx in alive_value_ids(
                plain_column.column_index(),
                plain_column.num_values(),
                alive_bitset(merge_row_order, columnar_ord),
            ) {
                value.clear();
                value_reader.append_value(value_idx, &mut value)?;
                if !converted_values.insert(&value, min_values_per_term, num_values, max_num_bytes)
                {
                    return Ok(None);
                }
            }
        }
        converted_values.build_dictionary(max_num_bytes)
    }

    fn value(&self, value_id: u32) -> &[u8] {
        value_at(&self.value_bytes, &self.value_ends, value_id)
    }

    fn num_bytes(&self) -> u64 {
        (self.value_bytes.capacity()
            + self.value_ends.capacity() * size_of::<u32>()
            + self.value_ids.allocation_size()
            + self.term_ords.capacity() * size_of::<u32>()) as u64
    }

    /// Returns `false` if the values take more than `max_num_bytes`, or if they make a column of
    /// `num_values` values plain.
    fn insert(
        &mut self,
        value: &[u8],
        min_values_per_term: u32,
        num_values: u64,
        max_num_bytes: u64,
    ) -> bool {
        let hash = FxBuildHasher.hash_one(value);
        if self
            .value_ids
            .find(hash, |&value_id| self.value(value_id) == value)
            .is_some()
        {
            return true;
        }
        // Checked before the value is added, so that the `u32` offsets in `value_ends` hold.
        if self.num_bytes() + value.len() as u64 > max_num_bytes {
            return false;
        }
        self.value_bytes.extend_from_slice(value);
        self.value_ends.push(self.value_bytes.len() as u32);
        let value_id = (self.value_ends.len() - 1) as u32;
        let (value_bytes, value_ends) = (&self.value_bytes, &self.value_ends);
        self.value_ids.insert_unique(hash, value_id, |&value_id| {
            FxBuildHasher.hash_one(value_at(value_bytes, value_ends, value_id))
        });
        // The insert can double a capacity that `num_bytes` counts.
        self.num_bytes() <= max_num_bytes
            && resolve_auto_codec(
                min_values_per_term,
                num_values,
                self.value_ends.len() as u64,
            ) == StrColumnCodec::Dictionary
    }

    /// Returns `None` if the values and the dictionary take more than `max_num_bytes`.
    fn build_dictionary(
        mut self,
        max_num_bytes: u64,
    ) -> io::Result<Option<(ConvertedValues, Dictionary<VoidSSTable>)>> {
        let num_terms = self.value_ends.len();
        // The dictionary takes up to about as many bytes as the values. Without this check, a
        // conversion that does not fit is rejected only after the dictionary is built.
        let ids_num_bytes = 2 * num_terms * size_of::<u32>();
        if self.num_bytes() + (ids_num_bytes + self.value_bytes.len()) as u64 > max_num_bytes {
            return Ok(None);
        }
        let mut sorted_value_ids: Vec<u32> = (0..num_terms as u32).collect();
        sorted_value_ids.sort_unstable_by(|&left, &right| self.value(left).cmp(self.value(right)));
        let mut term_ords: Vec<u32> = vec![0; num_terms];
        let mut dictionary_builder = Dictionary::<VoidSSTable>::builder(Vec::new())?;
        for (term_ord, &value_id) in sorted_value_ids.iter().enumerate() {
            dictionary_builder.insert(self.value(value_id), &())?;
            term_ords[value_id as usize] = term_ord as u32;
        }
        let dictionary_bytes = dictionary_builder.finish()?;
        self.term_ords = term_ords;
        if self.num_bytes() + dictionary_bytes.len() as u64 > max_num_bytes {
            return Ok(None);
        }
        let dictionary = Dictionary::open(FileSlice::from(dictionary_bytes))?;
        Ok(Some((self, dictionary)))
    }

    /// Returns the term ordinal of `value`, or `None` if it is not one of the values.
    fn term_ord(&self, value: &[u8]) -> Option<u64> {
        let hash = FxBuildHasher.hash_one(value);
        let &value_id = self
            .value_ids
            .find(hash, |&value_id| self.value(value_id) == value)?;
        Some(self.term_ords[value_id as usize] as u64)
    }
}

/// Each read looks up its term ordinal, so no ordinal per value is held in memory.
fn dictionary_encoded_column(
    plain_column: &PlainBytesColumn,
    dictionary: &Arc<Dictionary<VoidSSTable>>,
    converted_values: &Arc<ConvertedValues>,
) -> BytesColumn {
    let term_ord_values = PlainColumnTermOrdinals {
        value_reader: Mutex::new((plain_column.reader(), Vec::new())),
        converted_values: converted_values.clone(),
        num_values: plain_column.num_values(),
        num_terms: dictionary.num_terms() as u64,
    };
    BytesColumn {
        dictionary: dictionary.clone(),
        term_ord_column: Column {
            index: plain_column.column_index().clone(),
            values: Arc::new(term_ord_values),
        },
    }
}

/// The term ordinals of the values of a plain column, looked up from the values when they are
/// read.
struct PlainColumnTermOrdinals {
    /// `get_val` takes `&self`. The reader keeps its current block, so reads in increasing order
    /// load each block once.
    value_reader: Mutex<(PlainValueReader, Vec<u8>)>,
    converted_values: Arc<ConvertedValues>,
    num_values: u32,
    num_terms: u64,
}

impl ColumnValues<u64> for PlainColumnTermOrdinals {
    /// Panics on a read error, because `get_val` has no error to return.
    fn get_val(&self, idx: u32) -> u64 {
        let mut value_reader = self.value_reader.lock().unwrap();
        let (value_reader, value) = &mut *value_reader;
        value.clear();
        value_reader
            .append_value(idx, value)
            .expect("the value was read once already, to build the dictionary");
        self.converted_values
            .term_ord(value)
            .expect("the merge only reads the values of the rows it keeps")
    }

    fn min_value(&self) -> u64 {
        0
    }

    fn max_value(&self) -> u64 {
        self.num_terms.saturating_sub(1)
    }

    fn num_vals(&self) -> u32 {
        self.num_values
    }
}
