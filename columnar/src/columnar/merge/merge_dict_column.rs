use std::io::{self, Write};
use std::sync::Arc;

use common::{BitSet, CountingWriter, ReadOnlyBitSet};
use sstable::{SSTable, Streamer, TermOrdinal, VoidSSTable};

use super::term_merger::{TermMerger, TermsWithSegmentOrd};
use crate::column::serialize_column_mappable_to_u64;
use crate::column_index::SerializableColumnIndex;
use crate::column_values::CodecType;
use crate::iterable::Iterable;
use crate::{BytesColumn, CURRENT_VERSION, MergeRowOrder, ShuffleMergeOrder};

// Serialize [Dictionary, Column, dictionary num bytes LE]
// Column: [Column Index, Column Values, column index num bytes LE]
// Both lengths have the width of `CURRENT_VERSION`, see `Version::len_footer_num_bytes`.
//
// `term_bitsets` are the terms used by the rows of a shuffled merge, if they are known already.
pub fn merge_dict_column(
    column_index: SerializableColumnIndex<'_>,
    bytes_columns: &[Option<BytesColumn>],
    term_bitsets: Option<Vec<Option<BitSet>>>,
    merge_row_order: &MergeRowOrder,
    codec_types: &[CodecType],
    output: &mut impl Write,
) -> io::Result<()> {
    // Serialize dict and generate mapping for values
    let mut output = CountingWriter::wrap(output);
    // TODO !!! Remove useless terms.
    let term_ord_mapping =
        serialize_merged_dict(bytes_columns, term_bitsets, merge_row_order, &mut output)?;
    let dictionary_num_bytes = output.written_bytes();
    let output = output.finish();
    let remapped_term_ordinals_values = RemappedTermOrdinalsValues {
        bytes_columns,
        term_ord_mapping: &term_ord_mapping,
        merge_row_order,
    };
    serialize_column_mappable_to_u64(
        column_index,
        &remapped_term_ordinals_values,
        codec_types,
        output,
        CURRENT_VERSION,
    )?;
    CURRENT_VERSION.write_len_footer(dictionary_num_bytes, output)
}

/// Computes a per-segment mapping from old term ordinal to merged term ordinal.
///
/// Performs a streaming k-way merge of per-segment term dictionaries (SSTable-backed) to build
/// a unified ordering. For each segment, the output is a `Vec<TermOrdinal>` where index `i`
/// holds the merged global ordinal corresponding to segment-local ordinal `i`.
///
/// This is used by index sorting to compare terms from different segments without materializing
/// term bytes in memory — only ordinals are compared.
#[doc(hidden)]
pub fn compute_merged_term_ord_mapping(
    bytes_columns: &[BytesColumn],
) -> io::Result<Vec<Vec<TermOrdinal>>> {
    let bytes_columns_opt: Vec<Option<BytesColumn>> =
        bytes_columns.iter().cloned().map(Some).collect();
    let term_ord_mapping =
        merge_dict_and_compute_term_ord_mapping(&bytes_columns_opt, |_| true, |_| Ok(()))?;
    Ok(term_ord_mapping.into_per_segment_new_term_ordinals())
}

struct RemappedTermOrdinalsValues<'a> {
    bytes_columns: &'a [Option<BytesColumn>],
    term_ord_mapping: &'a TermOrdinalMapping,
    merge_row_order: &'a MergeRowOrder,
}

impl Iterable for RemappedTermOrdinalsValues<'_> {
    fn boxed_iter(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        match self.merge_row_order {
            MergeRowOrder::Stack(_) => self.boxed_iter_stacked(),
            MergeRowOrder::Shuffled(shuffle_merge_order) => {
                self.boxed_iter_shuffled(shuffle_merge_order)
            }
        }
    }
}

impl RemappedTermOrdinalsValues<'_> {
    fn boxed_iter_stacked(&self) -> Box<dyn Iterator<Item = u64> + '_> {
        let iter = self
            .bytes_columns
            .iter()
            .enumerate()
            .flat_map(|(seg_ord, bytes_column_opt)| {
                let bytes_column = bytes_column_opt.as_ref()?;
                Some((seg_ord, bytes_column))
            })
            .flat_map(move |(seg_ord, bytes_column)| {
                let term_ord_after_merge_mapping =
                    self.term_ord_mapping.get_segment(seg_ord as u32);
                bytes_column
                    .ords()
                    .values
                    .iter()
                    .map(move |term_ord| term_ord_after_merge_mapping[term_ord as usize])
            });
        Box::new(iter)
    }

    fn boxed_iter_shuffled<'b>(
        &'b self,
        shuffle_merge_order: &'b ShuffleMergeOrder,
    ) -> Box<dyn Iterator<Item = u64> + 'b> {
        Box::new(
            shuffle_merge_order
                .iter_new_to_old_row_addrs()
                .flat_map(move |old_addr| {
                    let segment_ord = self.term_ord_mapping.get_segment(old_addr.segment_ord);
                    self.bytes_columns[old_addr.segment_ord as usize]
                        .as_ref()
                        .into_iter()
                        .flat_map(move |bytes_column| {
                            bytes_column
                                .term_ords(old_addr.row_id)
                                .map(|old_term_ord: u64| segment_ord[old_term_ord as usize])
                        })
                }),
        )
    }
}

fn compute_term_bitset(column: &BytesColumn, row_bitset: &ReadOnlyBitSet) -> BitSet {
    let num_terms = column.dictionary().num_terms();
    let mut term_bitset = BitSet::with_max_value(num_terms as u32);
    for row_id in row_bitset.iter() {
        for term_ord in column.term_ord_column.values_for_doc(row_id) {
            term_bitset.insert(term_ord as u32);
        }
    }
    term_bitset
}

fn is_term_present(bitsets: &[Option<BitSet>], term_merger: &TermMerger) -> bool {
    for (segment_ord, from_term_ord) in term_merger.matching_segments() {
        if let Some(bitset) = bitsets[segment_ord].as_ref() {
            if bitset.contains(from_term_ord as u32) {
                return true;
            }
        } else {
            return true;
        }
    }
    false
}

fn merge_dict_and_compute_term_ord_mapping(
    bytes_columns: &[Option<BytesColumn>],
    mut should_keep_term: impl FnMut(&TermMerger) -> bool,
    mut emit_term: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<TermOrdinalMapping> {
    let mut term_ord_mapping = TermOrdinalMapping::default();

    let mut field_term_streams = Vec::with_capacity(bytes_columns.len());
    for (segment_ord, column_opt) in bytes_columns.iter().enumerate() {
        // Plain inputs converted by a merge share one dictionary. It is merged once.
        let shared_dictionary_segment_ord = column_opt.as_ref().and_then(|column| {
            bytes_columns[..segment_ord]
                .iter()
                .position(|other_column_opt| {
                    other_column_opt.as_ref().is_some_and(|other_column| {
                        Arc::ptr_eq(&other_column.dictionary, &column.dictionary)
                    })
                })
        });
        if let Some(shared_dictionary_segment_ord) = shared_dictionary_segment_ord {
            term_ord_mapping.add_segment_with_mapping_of(shared_dictionary_segment_ord);
            field_term_streams.push(TermsWithSegmentOrd {
                terms: Streamer::empty(),
                segment_ord,
            });
        } else if let Some(column) = column_opt {
            term_ord_mapping.add_segment(column.dictionary.num_terms());
            let terms: Streamer<VoidSSTable> = column.dictionary.stream()?;
            field_term_streams.push(TermsWithSegmentOrd { terms, segment_ord });
        } else {
            term_ord_mapping.add_segment(0);
            field_term_streams.push(TermsWithSegmentOrd {
                terms: Streamer::empty(),
                segment_ord,
            });
        }
    }

    let mut merged_terms = TermMerger::new(field_term_streams);
    let mut current_term_ord = 0;
    while merged_terms.advance() {
        if !should_keep_term(&merged_terms) {
            continue;
        }
        emit_term(merged_terms.key())?;
        for (segment_ord, from_term_ord) in merged_terms.matching_segments() {
            term_ord_mapping.register_from_to(segment_ord, from_term_ord, current_term_ord);
        }
        current_term_ord += 1;
    }

    Ok(term_ord_mapping)
}

fn serialize_merged_dict(
    bytes_columns: &[Option<BytesColumn>],
    term_bitsets: Option<Vec<Option<BitSet>>>,
    merge_row_order: &MergeRowOrder,
    output: &mut impl Write,
) -> io::Result<TermOrdinalMapping> {
    let term_bitsets: Option<Vec<Option<BitSet>>> = match merge_row_order {
        MergeRowOrder::Stack(_) => None,
        MergeRowOrder::Shuffled(shuffle_merge_order) => Some(
            term_bitsets
                .unwrap_or_else(|| compute_term_bitsets(bytes_columns, shuffle_merge_order)),
        ),
    };
    let mut sstable_builder = sstable::VoidSSTable::writer(output);
    let term_ord_mapping = merge_dict_and_compute_term_ord_mapping(
        bytes_columns,
        |merged_terms| {
            term_bitsets
                .as_deref()
                .is_none_or(|term_bitsets| is_term_present(term_bitsets, merged_terms))
        },
        |term_bytes| sstable_builder.insert(term_bytes, &()),
    )?;
    sstable_builder.finish()?;
    Ok(term_ord_mapping)
}

/// Returns the number of terms of the dictionary that `merge_dict_column` writes.
/// `term_bitsets` are the terms used by the rows of a shuffled merge, `None` for a stacked merge.
#[cfg(feature = "plain_codec")]
pub(super) fn count_merged_terms(
    bytes_columns: &[Option<BytesColumn>],
    term_bitsets: Option<&[Option<BitSet>]>,
) -> io::Result<u64> {
    let mut num_terms: u64 = 0;
    merge_dict_and_compute_term_ord_mapping(
        bytes_columns,
        |merged_terms| {
            term_bitsets.is_none_or(|term_bitsets| is_term_present(term_bitsets, merged_terms))
        },
        |_| {
            num_terms += 1;
            Ok(())
        },
    )?;
    Ok(num_terms)
}

/// Returns, for each input, the term ordinals used by the rows kept by the merge, or `None` if
/// no row of the input is deleted.
pub(super) fn compute_term_bitsets(
    bytes_columns: &[Option<BytesColumn>],
    shuffle_merge_order: &ShuffleMergeOrder,
) -> Vec<Option<BitSet>> {
    assert_eq!(shuffle_merge_order.alive_bitsets.len(), bytes_columns.len());
    let mut term_bitsets: Vec<Option<BitSet>> = Vec::with_capacity(bytes_columns.len());
    for (alive_bitset_opt, bytes_column_opt) in shuffle_merge_order
        .alive_bitsets
        .iter()
        .zip(bytes_columns.iter())
    {
        match (alive_bitset_opt, bytes_column_opt) {
            (Some(alive_bitset), Some(bytes_column)) => {
                let term_bitset = compute_term_bitset(bytes_column, alive_bitset);
                term_bitsets.push(Some(term_bitset));
            }
            _ => {
                term_bitsets.push(None);
            }
        }
    }
    term_bitsets
}

#[derive(Default, Debug)]
struct TermOrdinalMapping {
    /// Contains the new term ordinals for each segment.
    per_segment_new_term_ordinals: Vec<Vec<TermOrdinal>>,
    /// The segment whose new term ordinals each segment uses. Segments with the same dictionary
    /// use the new term ordinals of the first one.
    mapping_segment_ords: Vec<usize>,
}

impl TermOrdinalMapping {
    fn add_segment(&mut self, max_term_ord: usize) {
        self.mapping_segment_ords
            .push(self.per_segment_new_term_ordinals.len());
        self.per_segment_new_term_ordinals
            .push(vec![TermOrdinal::default(); max_term_ord]);
    }

    fn add_segment_with_mapping_of(&mut self, segment_ord: usize) {
        self.mapping_segment_ords.push(segment_ord);
        self.per_segment_new_term_ordinals.push(Vec::new());
    }

    fn register_from_to(&mut self, segment_ord: usize, from_ord: TermOrdinal, to_ord: TermOrdinal) {
        self.per_segment_new_term_ordinals[segment_ord][from_ord as usize] = to_ord;
    }

    fn get_segment(&self, segment_ord: u32) -> &[TermOrdinal] {
        let mapping_segment_ord = self.mapping_segment_ords[segment_ord as usize];
        &self.per_segment_new_term_ordinals[mapping_segment_ord]
    }

    fn into_per_segment_new_term_ordinals(self) -> Vec<Vec<TermOrdinal>> {
        let mut per_segment_new_term_ordinals = self.per_segment_new_term_ordinals;
        for (segment_ord, &mapping_segment_ord) in self.mapping_segment_ords.iter().enumerate() {
            if mapping_segment_ord != segment_ord {
                per_segment_new_term_ordinals[segment_ord] =
                    per_segment_new_term_ordinals[mapping_segment_ord].clone();
            }
        }
        per_segment_new_term_ordinals
    }
}
