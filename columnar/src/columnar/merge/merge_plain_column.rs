//! Merge of `Str` and `Bytes` columns into a plain-encoded column.

use std::io;
use std::ops::Range;
use std::sync::Arc;

use sstable::{Dictionary, VoidSSTable};

use crate::column::PlainColumnSerializer;
use crate::column_index::SerializableColumnIndex;
use crate::{
    BytesColumn, ColumnIndex, ColumnValues, MergeRowOrder, PlainBytesColumn, PlainValueReader,
    RowId, TermCache,
};

/// A `Str` or `Bytes` column merged into a plain column.
///
/// Invariant: `column_index` is the column index of the column read by `value_reader`.
pub(crate) struct MergePlainInputColumn {
    pub column_index: ColumnIndex,
    pub value_reader: InputValueReader,
}

impl MergePlainInputColumn {
    /// A dictionary encoded input. Its values are converted.
    ///
    /// Over `remaining_num_bytes`, the terms are read from the dictionary during the merge.
    pub(crate) fn from_dictionary(
        bytes_column: BytesColumn,
        remaining_num_bytes: &mut u64,
    ) -> io::Result<MergePlainInputColumn> {
        let term_ords = bytes_column.term_ord_column.values.clone();
        let term_cache_opt = TermCache::from_dictionary_with_max_num_bytes(
            bytes_column.dictionary(),
            *remaining_num_bytes,
        )?;
        let value_reader = match term_cache_opt {
            Some(term_cache) => {
                *remaining_num_bytes =
                    remaining_num_bytes.saturating_sub(term_cache.num_allocated_bytes() as u64);
                InputValueReader::Dictionary {
                    term_ords,
                    term_cache,
                }
            }
            None => InputValueReader::DictionaryBlock {
                term_ords,
                dictionary: bytes_column.dictionary.clone(),
                block_terms: TermCache::default(),
                block_term_ords: 0..0,
            },
        };
        Ok(MergePlainInputColumn {
            column_index: bytes_column.term_ord_column.index.clone(),
            value_reader,
        })
    }

    pub(crate) fn from_plain(plain_bytes_column: PlainBytesColumn) -> MergePlainInputColumn {
        MergePlainInputColumn {
            column_index: plain_bytes_column.column_index().clone(),
            value_reader: InputValueReader::Plain(plain_bytes_column.reader()),
        }
    }
}

/// Reads the values of a `MergePlainInputColumn` from their value index.
pub(crate) enum InputValueReader {
    /// A value is the term of its term ordinal, read from the decoded terms.
    Dictionary {
        term_ords: Arc<dyn ColumnValues<u64>>,
        /// All of the terms of the dictionary, indexed by term ordinal.
        term_cache: TermCache,
    },
    /// A value is the term of its term ordinal, read from the decoded terms of its dictionary
    /// block.
    DictionaryBlock {
        term_ords: Arc<dyn ColumnValues<u64>>,
        dictionary: Arc<Dictionary<VoidSSTable>>,
        /// The terms of the last block decoded, of term ordinals `block_term_ords`.
        block_terms: TermCache,
        block_term_ords: Range<u64>,
    },
    /// Keeps its current block: reading values in increasing order loads each block once.
    Plain(PlainValueReader),
}

impl InputValueReader {
    fn num_values(&self) -> u32 {
        match self {
            InputValueReader::Dictionary { term_ords, .. }
            | InputValueReader::DictionaryBlock { term_ords, .. } => term_ords.num_vals(),
            InputValueReader::Plain(plain_value_reader) => plain_value_reader.column().num_values(),
        }
    }

    /// Returns the value at `value_idx`. `value_buffer` is a scratch buffer.
    ///
    /// Precondition: `value_idx < self.num_values()`.
    fn read_value<'a>(
        &'a mut self,
        value_idx: RowId,
        value_buffer: &'a mut Vec<u8>,
    ) -> io::Result<&'a [u8]> {
        match self {
            InputValueReader::Dictionary {
                term_ords,
                term_cache,
            } => {
                let term_ord = term_ords.get_val(value_idx);
                if term_ord >= term_cache.num_terms() as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("term ordinal {term_ord} missing from the dictionary"),
                    ));
                }
                Ok(term_cache.get(term_ord as usize))
            }
            InputValueReader::DictionaryBlock {
                term_ords,
                dictionary,
                block_terms,
                block_term_ords,
            } => {
                let term_ord = term_ords.get_val(value_idx);
                if !block_term_ords.contains(&term_ord) {
                    *block_term_ords =
                        decode_block_terms(dictionary, term_ord, block_terms, value_buffer)?;
                }
                Ok(block_terms.get((term_ord - block_term_ords.start) as usize))
            }
            InputValueReader::Plain(plain_value_reader) => {
                value_buffer.clear();
                plain_value_reader.append_value(value_idx, value_buffer)?;
                Ok(value_buffer)
            }
        }
    }
}

/// Decodes the terms of the dictionary block of `term_ord` into `block_terms`, and returns their
/// term ordinals. `term_buffer` is a scratch buffer.
fn decode_block_terms(
    dictionary: &Dictionary<VoidSSTable>,
    term_ord: u64,
    block_terms: &mut TermCache,
    term_buffer: &mut Vec<u8>,
) -> io::Result<Range<u64>> {
    let Some((block_addr, end_term_ord)) = dictionary.block_addr_and_end_ord(term_ord)? else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("term ordinal {term_ord} missing from the dictionary"),
        ));
    };
    let start_term_ord = block_addr.first_ordinal;
    let mut delta_reader = dictionary.sstable_delta_reader_block(block_addr)?;
    block_terms.clear();
    term_buffer.clear();
    for _ in start_term_ord..end_term_ord {
        if !delta_reader.advance()? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "a dictionary block has fewer terms than the dictionary index",
            ));
        }
        term_buffer.truncate(delta_reader.common_prefix_len());
        term_buffer.extend_from_slice(delta_reader.suffix());
        block_terms.push(term_buffer);
    }
    Ok(start_term_ord..end_term_ord)
}

/// Serializes the merge of `inputs` as a plain column.
///
/// Contract: `inputs` has one entry per merged columnar, in the order of `merge_row_order`, and
/// `column_index` is the merge of their column indexes (with an empty index for missing
/// inputs). The values are then written in the order expected by `column_index`.
pub(crate) fn merge_plain_column(
    column_index: SerializableColumnIndex<'_>,
    mut inputs: Vec<Option<MergePlainInputColumn>>,
    merge_row_order: &MergeRowOrder,
    output: impl io::Write,
) -> io::Result<()> {
    let mut plain_serializer = PlainColumnSerializer::new(output);
    let mut value_buffer: Vec<u8> = Vec::new();
    match merge_row_order {
        MergeRowOrder::Stack(_) => {
            // TODO optimization opportunity: we could stack blocks like this is done in the
            // docstore to avoid compression/recompression.
            //
            // No row is deleted or moved: the values are the values of each input, in order.
            for mut input in inputs.into_iter().flatten() {
                for value_idx in 0..input.value_reader.num_values() {
                    let value = input
                        .value_reader
                        .read_value(value_idx, &mut value_buffer)?;
                    plain_serializer.add_value(value)?;
                }
            }
        }
        MergeRowOrder::Shuffled(shuffle_merge_order) => {
            for row_addr in shuffle_merge_order.iter_new_to_old_row_addrs() {
                let Some(input) = inputs[row_addr.segment_ord as usize].as_mut() else {
                    continue;
                };
                for value_idx in input.column_index.value_row_ids(row_addr.row_id) {
                    let value = input
                        .value_reader
                        .read_value(value_idx, &mut value_buffer)?;
                    plain_serializer.add_value(value)?;
                }
            }
        }
    }
    plain_serializer.finish(column_index)
}
