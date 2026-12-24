use columnar::BytesColumn;
#[cfg(feature = "plain_codec")]
use columnar::{PlainBytesColumn, PlainValueReader};

use crate::collector::sort_key::shared_threshold::SharedThresholdArcOpt;
use crate::collector::sort_key::NaturalComparator;
use crate::collector::{SegmentSortKeyComputer, SortKeyComputer};
use crate::termdict::TermOrdinal;
#[cfg(feature = "plain_codec")]
use crate::TantivyError;
use crate::{DocId, Score};

/// A plain column has no term ordinals, so its value is the segment sort key, read as a
/// big-endian `u128`.
#[cfg(feature = "plain_codec")]
const PLAIN_SORT_KEY_NUM_BYTES: usize = std::mem::size_of::<u128>();

/// Sort by the first value of a bytes column.
///
/// If the field is multivalued, only the first value is considered.
///
/// Documents that do not have this value are still considered.
/// Their sort key will simply be `None`.
///
/// A plain column needs values of 16 bytes. A first value of another length is an error, a later
/// one panics.
#[derive(Clone)]
pub struct SortByBytes {
    column_name: String,
}

impl std::fmt::Debug for SortByBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SortByBytes")
            .field("column_name", &self.column_name)
            .finish()
    }
}

impl SortByBytes {
    /// Creates a new sort by bytes sort key computer.
    pub fn for_field(column_name: impl ToString) -> Self {
        SortByBytes {
            column_name: column_name.to_string(),
        }
    }
}

impl SortKeyComputer for SortByBytes {
    type SortKey = Option<Vec<u8>>;
    type Child = ByBytesColumnSegmentSortKeyComputer;
    type Comparator = NaturalComparator;

    fn shared_threshold(
        &self,
    ) -> SharedThresholdArcOpt<
        <<Self as SortKeyComputer>::Child as SegmentSortKeyComputer>::SegmentSortKey,
    > {
        // NB: Sharing a threshold for a String or Bytes column is harder than it looks!
        // `TermOrdinals` are not comparable across segments, and so must be resolved via their
        // `TermDictionary` into a string (an expensive process!) before publishing or consumption
        // in the SharedThreshold.
        None
    }

    fn segment_sort_key_computer(
        &self,
        segment_reader: &crate::SegmentReader,
    ) -> crate::Result<Self::Child> {
        let fast_fields = segment_reader.fast_fields();
        #[cfg(feature = "plain_codec")]
        if let Some(plain_column) = fast_fields.plain_bytes(&self.column_name)? {
            let plain_sort_column = PlainSortColumn::open(&plain_column, &self.column_name)?;
            return Ok(ByBytesColumnSegmentSortKeyComputer {
                column: SortBytesColumn::Plain(plain_sort_column),
            });
        }
        let bytes_column_opt = fast_fields.bytes(&self.column_name)?;
        Ok(ByBytesColumnSegmentSortKeyComputer {
            column: SortBytesColumn::Dictionary(bytes_column_opt),
        })
    }
}

enum SortBytesColumn {
    Dictionary(Option<BytesColumn>),
    #[cfg(feature = "plain_codec")]
    Plain(PlainSortColumn),
}

#[cfg(feature = "plain_codec")]
struct PlainSortColumn {
    reader: PlainValueReader,
}

#[cfg(feature = "plain_codec")]
impl PlainSortColumn {
    fn open(plain_column: &PlainBytesColumn, column_name: &str) -> crate::Result<Self> {
        // A selective Top K reads a few keys per block.
        let mut reader = plain_column.sparse_reader();
        if plain_column.num_values() > 0 {
            let value_num_bytes = reader.read_value(0)?.len();
            if value_num_bytes != PLAIN_SORT_KEY_NUM_BYTES {
                return Err(TantivyError::InvalidArgument(format!(
                    "sorting by the plain bytes fast field `{column_name}` requires values of \
                     {PLAIN_SORT_KEY_NUM_BYTES} bytes, found a value of {value_num_bytes} bytes"
                )));
            }
        }
        Ok(PlainSortColumn { reader })
    }

    // Keeps the plain read out of the inlined `segment_sort_key` of dictionary segments.
    #[inline(never)]
    fn sort_key(&mut self, doc: DocId) -> Option<u128> {
        let value = self
            .reader
            .read_first_value(doc)
            .unwrap_or_else(|err| panic!("failed to read a plain bytes sort key: {err}"))?;
        let value: &[u8; PLAIN_SORT_KEY_NUM_BYTES] = value.try_into().unwrap_or_else(|_| {
            panic!(
                "sorting by a plain bytes column requires values of {PLAIN_SORT_KEY_NUM_BYTES} \
                 bytes, found a value of {} bytes",
                value.len()
            )
        });
        Some(u128::from_be_bytes(*value))
    }
}

/// Segment-level sort key computer for bytes columns.
pub struct ByBytesColumnSegmentSortKeyComputer {
    column: SortBytesColumn,
}

impl SegmentSortKeyComputer for ByBytesColumnSegmentSortKeyComputer {
    type SortKey = Option<Vec<u8>>;
    type SegmentSortKey = Option<u128>;
    type SegmentComparator = NaturalComparator;

    #[inline(always)]
    fn segment_sort_key(&mut self, doc: DocId, _score: Score) -> Option<u128> {
        match &mut self.column {
            SortBytesColumn::Dictionary(bytes_column_opt) => {
                let term_ord = bytes_column_opt.as_ref()?.ords().first(doc)?;
                Some(u128::from(term_ord))
            }
            #[cfg(feature = "plain_codec")]
            SortBytesColumn::Plain(plain_sort_column) => plain_sort_column.sort_key(doc),
        }
    }

    fn convert_segment_sort_key(&self, sort_key_opt: Option<u128>) -> Option<Vec<u8>> {
        let sort_key = sort_key_opt?;
        match &self.column {
            SortBytesColumn::Dictionary(bytes_column_opt) => {
                // TODO: Individual lookups to the dictionary like this are very likely to
                // repeatedly decompress the same blocks. See https://github.com/quickwit-oss/tantivy/issues/2776
                let term_ord = TermOrdinal::try_from(sort_key)
                    .expect("a dictionary sort key is a term ordinal");
                let bytes_column = bytes_column_opt.as_ref()?;
                let mut bytes = Vec::new();
                bytes_column
                    .dictionary()
                    .ord_to_term(term_ord, &mut bytes)
                    .ok()?;
                Some(bytes)
            }
            #[cfg(feature = "plain_codec")]
            SortBytesColumn::Plain(_) => Some(sort_key.to_be_bytes().to_vec()),
        }
    }

    fn supports_bm25_pruning(&self) -> bool {
        false
    }
    fn bm25_pruning_threshold(
        &self,
        _threshold: &Self::SegmentSortKey,
        _segment_ord: crate::SegmentOrdinal,
        _threshold_ord: crate::SegmentOrdinal,
    ) -> Option<crate::Score> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::SortByBytes;
    use crate::collector::TopDocs;
    use crate::query::AllQuery;
    use crate::schema::{BytesOptions, Schema, FAST, INDEXED};
    use crate::{Index, IndexWriter, Order, TantivyDocument};

    #[test]
    fn test_sort_by_bytes_asc() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let bytes_field = schema_builder
            .add_bytes_field("data", BytesOptions::default().set_fast().set_indexed());
        let id_field = schema_builder.add_u64_field("id", FAST | INDEXED);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        let mut index_writer: IndexWriter = index.writer_for_tests()?;

        // Insert documents with byte values in non-sorted order
        let test_data: Vec<(u64, Vec<u8>)> = vec![
            (1, vec![0x02, 0x00]),
            (2, vec![0x00, 0x10]),
            (3, vec![0x01, 0x00]),
            (4, vec![0x00, 0x20]),
        ];

        for (id, bytes) in &test_data {
            let mut doc = TantivyDocument::new();
            doc.add_u64(id_field, *id);
            doc.add_bytes(bytes_field, bytes);
            index_writer.add_document(doc)?;
        }
        index_writer.commit()?;

        let reader = index.reader()?;
        let searcher = reader.searcher();

        // Sort ascending by bytes
        let top_docs =
            TopDocs::with_limit(10).order_by((SortByBytes::for_field("data"), Order::Asc));
        let results: Vec<(Option<Vec<u8>>, _)> = searcher.search(&AllQuery, &top_docs)?;

        // Expected order: [0x00,0x10], [0x00,0x20], [0x01,0x00], [0x02,0x00]
        let sorted_bytes: Vec<Option<Vec<u8>>> = results.into_iter().map(|(b, _)| b).collect();
        assert_eq!(
            sorted_bytes,
            vec![
                Some(vec![0x00, 0x10]),
                Some(vec![0x00, 0x20]),
                Some(vec![0x01, 0x00]),
                Some(vec![0x02, 0x00]),
            ]
        );

        Ok(())
    }

    #[test]
    fn test_sort_by_bytes_desc() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let bytes_field = schema_builder
            .add_bytes_field("data", BytesOptions::default().set_fast().set_indexed());
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        let mut index_writer: IndexWriter = index.writer_for_tests()?;

        let test_data: Vec<Vec<u8>> = vec![vec![0x00, 0x10], vec![0x02, 0x00], vec![0x01, 0x00]];

        for bytes in &test_data {
            let mut doc = TantivyDocument::new();
            doc.add_bytes(bytes_field, bytes);
            index_writer.add_document(doc)?;
        }
        index_writer.commit()?;

        let reader = index.reader()?;
        let searcher = reader.searcher();

        // Sort descending by bytes
        let top_docs =
            TopDocs::with_limit(10).order_by((SortByBytes::for_field("data"), Order::Desc));
        let results: Vec<(Option<Vec<u8>>, _)> = searcher.search(&AllQuery, &top_docs)?;

        // Expected order (descending): [0x02,0x00], [0x01,0x00], [0x00,0x10]
        let sorted_bytes: Vec<Option<Vec<u8>>> = results.into_iter().map(|(b, _)| b).collect();
        assert_eq!(
            sorted_bytes,
            vec![
                Some(vec![0x02, 0x00]),
                Some(vec![0x01, 0x00]),
                Some(vec![0x00, 0x10]),
            ]
        );

        Ok(())
    }
}

#[cfg(all(test, feature = "plain_codec"))]
mod plain_tests {
    use columnar::StrColumnCodec;

    use super::SortByBytes;
    use crate::collector::sort_key::{ComparatorEnum, SortByErasedType};
    use crate::collector::TopDocs;
    use crate::indexer::NoMergePolicy;
    use crate::query::AllQuery;
    use crate::schema::{BytesOptions, Schema, FAST};
    use crate::{Index, IndexWriter, Order, TantivyDocument, TantivyError};

    fn plain_bytes_options() -> BytesOptions {
        BytesOptions::default().set_fast_codec(StrColumnCodec::Plain)
    }

    #[test]
    fn test_sort_by_plain_bytes() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let plain_field = schema_builder.add_bytes_field("plain", plain_bytes_options());
        let dictionary_field = schema_builder.add_bytes_field("dictionary", FAST);
        let auto_codec = StrColumnCodec::Auto {
            min_values_per_term: 2,
        };
        let auto_field = schema_builder
            .add_bytes_field("auto", BytesOptions::default().set_fast_codec(auto_codec));
        let index = Index::create_in_ram(schema_builder.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        index_writer.set_merge_policy(Box::new(NoMergePolicy));

        let mut values: Vec<Option<[u8; 16]>> = Vec::new();
        for segment in 0..3u8 {
            for doc in 0..10u8 {
                let value = match doc {
                    0 => None,
                    // Equal in all but the last byte across segments.
                    1 => {
                        let mut value = [0xAB; 16];
                        value[15] = segment;
                        Some(value)
                    }
                    _ => {
                        // The last segment repeats its values, so its `auto` column has a
                        // dictionary.
                        let key = if segment == 2 { doc % 2 } else { doc };
                        Some(
                            u128::from(segment * 10 + key)
                                .wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835)
                                .to_be_bytes(),
                        )
                    }
                };
                let mut document = TantivyDocument::new();
                if let Some(value) = &value {
                    document.add_bytes(plain_field, value);
                    document.add_bytes(dictionary_field, value);
                    document.add_bytes(auto_field, value);
                }
                index_writer.add_document(document)?;
                values.push(value);
            }
            index_writer.commit()?;
        }
        let searcher = index.reader()?.searcher();
        assert_eq!(searcher.segment_readers().len(), 3);
        let mut num_plain_segments = 0;
        for segment_reader in searcher.segment_readers() {
            if segment_reader.fast_fields().plain_bytes("auto")?.is_some() {
                num_plain_segments += 1;
            }
        }
        assert_eq!(num_plain_segments, 2);

        let mut sorted_values: Vec<Vec<u8>> = values.iter().flatten().map(|v| v.to_vec()).collect();
        sorted_values.sort();
        let num_missing = values.iter().filter(|value| value.is_none()).count();
        for (comparator, descending, missing_first) in [
            (ComparatorEnum::ReverseNoneLower, false, false),
            (ComparatorEnum::Natural, true, false),
            (ComparatorEnum::Reverse, false, true),
            (ComparatorEnum::NaturalNoneHigher, true, true),
        ] {
            let mut present: Vec<Option<Vec<u8>>> =
                sorted_values.iter().cloned().map(Some).collect();
            if descending {
                present.reverse();
            }
            let missing = std::iter::repeat_n(None, num_missing);
            let expected: Vec<Option<Vec<u8>>> = if missing_first {
                missing.chain(present).collect()
            } else {
                present.into_iter().chain(missing).collect()
            };
            // A limit of 3 makes the top K computer truncate and prune within a segment.
            for limit in [3, values.len()] {
                for field_name in ["plain", "dictionary", "auto"] {
                    let top_docs = TopDocs::with_limit(limit)
                        .order_by((SortByBytes::for_field(field_name), comparator));
                    let sorted_bytes: Vec<Option<Vec<u8>>> = searcher
                        .search(&AllQuery, &top_docs)?
                        .into_iter()
                        .map(|(bytes, _)| bytes)
                        .collect();
                    assert_eq!(
                        sorted_bytes,
                        expected[..limit],
                        "{field_name} {comparator:?} {limit}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_sort_by_plain_bytes_wrong_width_returns_error() -> crate::Result<()> {
        let mut schema_builder = Schema::builder();
        let field = schema_builder.add_bytes_field("data", plain_bytes_options());
        let index = Index::create_in_ram(schema_builder.build());
        let mut index_writer: IndexWriter = index.writer_for_tests()?;
        let mut document = TantivyDocument::new();
        document.add_bytes(field, &[0u8; 15]);
        index_writer.add_document(document)?;
        index_writer.commit()?;
        let searcher = index.reader()?.searcher();

        let by_bytes =
            TopDocs::with_limit(10).order_by((SortByBytes::for_field("data"), Order::Asc));
        let bytes_error = searcher.search(&AllQuery, &by_bytes).unwrap_err();
        assert!(
            matches!(bytes_error, TantivyError::InvalidArgument(_)),
            "{bytes_error}"
        );

        let by_erased_type = TopDocs::with_limit(10)
            .order_by((SortByErasedType::for_field("data"), ComparatorEnum::Natural));
        let erased_error = searcher.search(&AllQuery, &by_erased_type).unwrap_err();
        assert!(
            matches!(erased_error, TantivyError::InvalidArgument(_)),
            "{erased_error}"
        );
        Ok(())
    }
}
