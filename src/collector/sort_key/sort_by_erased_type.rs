use columnar::{ColumnType, MonotonicallyMappableToU64};

use crate::collector::sort_key::shared_threshold::SharedThresholdArcOpt;
use crate::collector::sort_key::{
    NaturalComparator, SortByBytes, SortBySimilarityScore, SortByStaticFastValue, SortByString,
};
use crate::collector::{SegmentSortKeyComputer, SortKeyComputer};
use crate::fastfield::FastFieldNotAvailableError;
use crate::schema::OwnedValue;
use crate::{DateTime, DocId, Score};

/// Sort by the boxed / OwnedValue representation of either a fast field, or of the score.
///
/// Using the OwnedValue representation allows for type erasure, and can be useful when sort orders
/// are not known until runtime. But it comes with a performance cost: wherever possible, prefer to
/// use a SortKeyComputer implementation with a known-type at compile time.
///
/// A plain bytes column has the limits of [`SortByBytes`].
#[derive(Clone)]
pub struct SortByErasedType {
    inner: SortByErasedTypeInner,
    shared_threshold: SharedThresholdArcOpt<Option<u128>>,
}

impl std::fmt::Debug for SortByErasedType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SortByErasedType")
            .field("inner", &self.inner)
            .finish()
    }
}

#[derive(Debug, Clone)]
enum SortByErasedTypeInner {
    /// Sort by a fast field
    Field(String),
    /// Sort by score
    Score,
}

impl SortByErasedType {
    /// Creates a new sort key computer which will sort by the given fast field column, with type
    /// erasure.
    pub fn for_field(column_name: impl ToString) -> Self {
        Self {
            inner: SortByErasedTypeInner::Field(column_name.to_string()),
            shared_threshold: None,
        }
    }

    /// Creates a new sort key computer which will sort by score, with type erasure.
    pub fn for_score() -> Self {
        Self {
            inner: SortByErasedTypeInner::Score,
            shared_threshold: None,
        }
    }

    /// Configures a shared threshold to be used by this sort key computer.
    ///
    /// The threshold is valid only for the score and for numeric, `bool` and date columns. The
    /// segment sort keys of a `Str` or `Bytes` column are not comparable across segments.
    pub fn with_shared_threshold(
        mut self,
        shared_threshold: SharedThresholdArcOpt<Option<u128>>,
    ) -> Self {
        self.shared_threshold = shared_threshold;
        self
    }
}

/// The segment sort key is a `u128` to hold the 16-byte values of a plain bytes column.
trait ErasedSegmentSortKeyComputer: Send + Sync {
    fn segment_sort_key(&mut self, doc: DocId, score: Score) -> Option<u128>;
    fn convert_segment_sort_key(&self, sort_key: Option<u128>) -> OwnedValue;
}

struct ErasedSegmentSortKeyComputerWrapper<C, F> {
    inner: C,
    converter: F,
}

impl<C, K, F> ErasedSegmentSortKeyComputer for ErasedSegmentSortKeyComputerWrapper<C, F>
where
    C: SegmentSortKeyComputer<SegmentSortKey = Option<K>> + Send + Sync,
    K: Into<u128> + TryFrom<u128>,
    F: Fn(C::SortKey) -> OwnedValue + Send + Sync + 'static,
{
    fn segment_sort_key(&mut self, doc: DocId, score: Score) -> Option<u128> {
        self.inner.segment_sort_key(doc, score).map(Into::into)
    }

    fn convert_segment_sort_key(&self, sort_key: Option<u128>) -> OwnedValue {
        let sort_key = sort_key.map(|key| {
            K::try_from(key)
                .ok()
                .expect("the key was widened from the inner segment sort key")
        });
        let val = self.inner.convert_segment_sort_key(sort_key);
        (self.converter)(val)
    }
}

struct ScoreSegmentSortKeyComputer {
    segment_computer: SortBySimilarityScore,
}

impl ErasedSegmentSortKeyComputer for ScoreSegmentSortKeyComputer {
    fn segment_sort_key(&mut self, doc: DocId, score: Score) -> Option<u128> {
        let score_value: f64 = self.segment_computer.segment_sort_key(doc, score).into();
        Some(u128::from(score_value.to_u64()))
    }

    fn convert_segment_sort_key(&self, sort_key: Option<u128>) -> OwnedValue {
        let score_value: u128 = sort_key.expect("This implementation always produces a score.");
        let score_value =
            u64::try_from(score_value).expect("the key was widened from a `u64` score");
        OwnedValue::F64(f64::from_u64(score_value))
    }
}

impl SortKeyComputer for SortByErasedType {
    type SortKey = OwnedValue;
    type Child = ErasedColumnSegmentSortKeyComputer;
    type Comparator = NaturalComparator;

    fn requires_scoring(&self) -> bool {
        matches!(self.inner, SortByErasedTypeInner::Score)
    }

    fn shared_threshold(
        &self,
    ) -> SharedThresholdArcOpt<
        <<Self as SortKeyComputer>::Child as SegmentSortKeyComputer>::SegmentSortKey,
    > {
        self.shared_threshold.clone()
    }

    fn segment_sort_key_computer(
        &self,
        segment_reader: &crate::SegmentReader,
    ) -> crate::Result<Self::Child> {
        let inner: Box<dyn ErasedSegmentSortKeyComputer> = match &self.inner {
            SortByErasedTypeInner::Field(column_name) => {
                let fast_fields = segment_reader.fast_fields();
                // TODO: We currently double-open the column to avoid relying on the implementation
                // details of `SortByString` or `SortByStaticFastValue`. Once
                // https://github.com/quickwit-oss/tantivy/issues/2776 is resolved, we should
                // consider directly constructing the appropriate `SegmentSortKeyComputer` type for
                // the column that we open here.
                let column_handle = fast_fields
                    .dynamic_column_handles(column_name)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| FastFieldNotAvailableError {
                        field_name: column_name.to_owned(),
                    })?;

                match column_handle.column_type() {
                    ColumnType::Str => {
                        let computer = SortByString::for_field(column_name);
                        let inner = computer.segment_sort_key_computer(segment_reader)?;
                        Box::new(ErasedSegmentSortKeyComputerWrapper {
                            inner,
                            converter: |val: Option<String>| {
                                val.map(OwnedValue::Str).unwrap_or(OwnedValue::Null)
                            },
                        })
                    }
                    ColumnType::Bytes => {
                        let computer = SortByBytes::for_field(column_name);
                        let inner = computer.segment_sort_key_computer(segment_reader)?;
                        Box::new(ErasedSegmentSortKeyComputerWrapper {
                            inner,
                            converter: |val: Option<Vec<u8>>| {
                                val.map(OwnedValue::Bytes).unwrap_or(OwnedValue::Null)
                            },
                        })
                    }
                    ColumnType::U64 => {
                        let computer = SortByStaticFastValue::<u64>::for_field(column_name);
                        let inner = computer.segment_sort_key_computer(segment_reader)?;
                        Box::new(ErasedSegmentSortKeyComputerWrapper {
                            inner,
                            converter: |val: Option<u64>| {
                                val.map(OwnedValue::U64).unwrap_or(OwnedValue::Null)
                            },
                        })
                    }
                    ColumnType::I64 => {
                        let computer = SortByStaticFastValue::<i64>::for_field(column_name);
                        let inner = computer.segment_sort_key_computer(segment_reader)?;
                        Box::new(ErasedSegmentSortKeyComputerWrapper {
                            inner,
                            converter: |val: Option<i64>| {
                                val.map(OwnedValue::I64).unwrap_or(OwnedValue::Null)
                            },
                        })
                    }
                    ColumnType::F64 => {
                        let computer = SortByStaticFastValue::<f64>::for_field(column_name);
                        let inner = computer.segment_sort_key_computer(segment_reader)?;
                        Box::new(ErasedSegmentSortKeyComputerWrapper {
                            inner,
                            converter: |val: Option<f64>| {
                                val.map(OwnedValue::F64).unwrap_or(OwnedValue::Null)
                            },
                        })
                    }
                    ColumnType::Bool => {
                        let computer = SortByStaticFastValue::<bool>::for_field(column_name);
                        let inner = computer.segment_sort_key_computer(segment_reader)?;
                        Box::new(ErasedSegmentSortKeyComputerWrapper {
                            inner,
                            converter: |val: Option<bool>| {
                                val.map(OwnedValue::Bool).unwrap_or(OwnedValue::Null)
                            },
                        })
                    }
                    ColumnType::DateTime => {
                        let computer = SortByStaticFastValue::<DateTime>::for_field(column_name);
                        let inner = computer.segment_sort_key_computer(segment_reader)?;
                        Box::new(ErasedSegmentSortKeyComputerWrapper {
                            inner,
                            converter: |val: Option<DateTime>| {
                                val.map(OwnedValue::Date).unwrap_or(OwnedValue::Null)
                            },
                        })
                    }
                    column_type => {
                        return Err(crate::TantivyError::SchemaError(format!(
                            "Field `{}` is of type {column_type:?}, which is not supported for \
                             sorting by owned value yet.",
                            column_name
                        )))
                    }
                }
            }
            SortByErasedTypeInner::Score => Box::new(ScoreSegmentSortKeyComputer {
                segment_computer: SortBySimilarityScore::new(),
            }),
        };
        Ok(ErasedColumnSegmentSortKeyComputer { inner })
    }
}

pub struct ErasedColumnSegmentSortKeyComputer {
    inner: Box<dyn ErasedSegmentSortKeyComputer>,
}

impl SegmentSortKeyComputer for ErasedColumnSegmentSortKeyComputer {
    type SortKey = OwnedValue;
    type SegmentSortKey = Option<u128>;
    type SegmentComparator = NaturalComparator;

    #[inline(always)]
    fn segment_sort_key(&mut self, doc: DocId, score: Score) -> Option<u128> {
        self.inner.segment_sort_key(doc, score)
    }

    fn convert_segment_sort_key(&self, segment_sort_key: Self::SegmentSortKey) -> OwnedValue {
        self.inner.convert_segment_sort_key(segment_sort_key)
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
    use crate::collector::sort_key::{ComparatorEnum, SortByErasedType};
    use crate::collector::TopDocs;
    use crate::query::AllQuery;
    use crate::schema::{OwnedValue, Schema, FAST, TEXT};
    use crate::Index;

    #[test]
    fn test_sort_by_owned_u64() {
        let mut schema_builder = Schema::builder();
        let id_field = schema_builder.add_u64_field("id", FAST);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        let mut writer = index.writer_for_tests().unwrap();
        writer.add_document(doc!(id_field => 10u64)).unwrap();
        writer.add_document(doc!(id_field => 2u64)).unwrap();
        writer.add_document(doc!()).unwrap();
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let searcher = reader.searcher();

        let collector = TopDocs::with_limit(10)
            .order_by((SortByErasedType::for_field("id"), ComparatorEnum::Natural));
        let top_docs = searcher.search(&AllQuery, &collector).unwrap();

        let values: Vec<OwnedValue> = top_docs.into_iter().map(|(key, _)| key).collect();

        assert_eq!(
            values,
            vec![OwnedValue::U64(10), OwnedValue::U64(2), OwnedValue::Null]
        );

        let collector = TopDocs::with_limit(10).order_by((
            SortByErasedType::for_field("id"),
            ComparatorEnum::ReverseNoneLower,
        ));
        let top_docs = searcher.search(&AllQuery, &collector).unwrap();

        let values: Vec<OwnedValue> = top_docs.into_iter().map(|(key, _)| key).collect();

        assert_eq!(
            values,
            vec![OwnedValue::U64(2), OwnedValue::U64(10), OwnedValue::Null]
        );
    }

    #[test]
    fn test_sort_by_owned_string() {
        let mut schema_builder = Schema::builder();
        let city_field = schema_builder.add_text_field("city", FAST | TEXT);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        let mut writer = index.writer_for_tests().unwrap();
        writer.add_document(doc!(city_field => "tokyo")).unwrap();
        writer.add_document(doc!(city_field => "austin")).unwrap();
        writer.add_document(doc!()).unwrap();
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let searcher = reader.searcher();

        let collector = TopDocs::with_limit(10).order_by((
            SortByErasedType::for_field("city"),
            ComparatorEnum::ReverseNoneLower,
        ));
        let top_docs = searcher.search(&AllQuery, &collector).unwrap();

        let values: Vec<OwnedValue> = top_docs.into_iter().map(|(key, _)| key).collect();

        assert_eq!(
            values,
            vec![
                OwnedValue::Str("austin".to_string()),
                OwnedValue::Str("tokyo".to_string()),
                OwnedValue::Null
            ]
        );
    }

    #[test]
    fn test_sort_by_owned_bytes() {
        let mut schema_builder = Schema::builder();
        let data_field = schema_builder.add_bytes_field("data", FAST);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        let mut writer = index.writer_for_tests().unwrap();
        writer
            .add_document(doc!(data_field => vec![0x03u8, 0x00]))
            .unwrap();
        writer
            .add_document(doc!(data_field => vec![0x01u8, 0x00]))
            .unwrap();
        writer
            .add_document(doc!(data_field => vec![0x02u8, 0x00]))
            .unwrap();
        writer.add_document(doc!()).unwrap();
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let searcher = reader.searcher();

        // Sort descending (Natural - highest first)
        let collector = TopDocs::with_limit(10)
            .order_by((SortByErasedType::for_field("data"), ComparatorEnum::Natural));
        let top_docs = searcher.search(&AllQuery, &collector).unwrap();

        let values: Vec<OwnedValue> = top_docs.into_iter().map(|(key, _)| key).collect();

        assert_eq!(
            values,
            vec![
                OwnedValue::Bytes(vec![0x03, 0x00]),
                OwnedValue::Bytes(vec![0x02, 0x00]),
                OwnedValue::Bytes(vec![0x01, 0x00]),
                OwnedValue::Null
            ]
        );

        // Sort ascending (ReverseNoneLower - lowest first, nulls last)
        let collector = TopDocs::with_limit(10).order_by((
            SortByErasedType::for_field("data"),
            ComparatorEnum::ReverseNoneLower,
        ));
        let top_docs = searcher.search(&AllQuery, &collector).unwrap();

        let values: Vec<OwnedValue> = top_docs.into_iter().map(|(key, _)| key).collect();

        assert_eq!(
            values,
            vec![
                OwnedValue::Bytes(vec![0x01, 0x00]),
                OwnedValue::Bytes(vec![0x02, 0x00]),
                OwnedValue::Bytes(vec![0x03, 0x00]),
                OwnedValue::Null
            ]
        );
    }

    #[test]
    fn test_sort_by_owned_reverse() {
        let mut schema_builder = Schema::builder();
        let id_field = schema_builder.add_u64_field("id", FAST);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        let mut writer = index.writer_for_tests().unwrap();
        writer.add_document(doc!(id_field => 10u64)).unwrap();
        writer.add_document(doc!(id_field => 2u64)).unwrap();
        writer.add_document(doc!()).unwrap();
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let searcher = reader.searcher();

        let collector = TopDocs::with_limit(10)
            .order_by((SortByErasedType::for_field("id"), ComparatorEnum::Reverse));
        let top_docs = searcher.search(&AllQuery, &collector).unwrap();

        let values: Vec<OwnedValue> = top_docs.into_iter().map(|(key, _)| key).collect();

        assert_eq!(
            values,
            vec![OwnedValue::Null, OwnedValue::U64(2), OwnedValue::U64(10)]
        );
    }

    #[test]
    fn test_sort_by_owned_score() {
        let mut schema_builder = Schema::builder();
        let body_field = schema_builder.add_text_field("body", TEXT);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        let mut writer = index.writer_for_tests().unwrap();
        writer.add_document(doc!(body_field => "a a")).unwrap();
        writer.add_document(doc!(body_field => "a")).unwrap();
        writer.commit().unwrap();

        let reader = index.reader().unwrap();
        let searcher = reader.searcher();
        let query_parser = crate::query::QueryParser::for_index(&index, vec![body_field]);
        let query = query_parser.parse_query("a").unwrap();

        // Sort by score descending (Natural)
        let collector = TopDocs::with_limit(10)
            .order_by((SortByErasedType::for_score(), ComparatorEnum::Natural));
        let top_docs = searcher.search(&query, &collector).unwrap();

        let values: Vec<f64> = top_docs
            .into_iter()
            .map(|(key, _)| match key {
                OwnedValue::F64(val) => val,
                _ => panic!("Wrong type {key:?}"),
            })
            .collect();

        assert_eq!(values.len(), 2);
        assert!(values[0] > values[1]);

        // Sort by score ascending (ReverseNoneLower)
        let collector = TopDocs::with_limit(10).order_by((
            SortByErasedType::for_score(),
            ComparatorEnum::ReverseNoneLower,
        ));
        let top_docs = searcher.search(&query, &collector).unwrap();

        let values: Vec<f64> = top_docs
            .into_iter()
            .map(|(key, _)| match key {
                OwnedValue::F64(val) => val,
                _ => panic!("Wrong type {key:?}"),
            })
            .collect();

        assert_eq!(values.len(), 2);
        assert!(values[0] < values[1]);
    }

    #[cfg(feature = "plain_codec")]
    #[test]
    fn test_sort_by_owned_u64_then_plain_bytes() -> crate::Result<()> {
        use std::cmp::Reverse;

        use columnar::StrColumnCodec;

        use crate::indexer::NoMergePolicy;
        use crate::schema::BytesOptions;
        use crate::{Order, TantivyDocument};

        let mut schema_builder = Schema::builder();
        let group_field = schema_builder.add_u64_field("group", FAST);
        let uuid_field = schema_builder.add_bytes_field(
            "uuid",
            BytesOptions::default().set_fast_codec(StrColumnCodec::Plain),
        );
        let index = Index::create_in_ram(schema_builder.build());
        let mut writer = index.writer_for_tests()?;
        writer.set_merge_policy(Box::new(NoMergePolicy));
        let segments: [&[(u64, Option<u128>)]; 2] = [
            &[
                (1, Some(u128::MAX)),
                (2, Some(5)),
                (1, None),
                (1, Some(1 << 100)),
                (2, Some((1 << 100) + 7)),
                (1, Some(2)),
            ],
            &[
                (1, Some(3)),
                (2, Some(u128::MAX - 1)),
                (1, Some((1 << 100) + 1)),
                (2, None),
                (1, Some(1)),
            ],
        ];
        for docs in segments {
            for &(group, uuid) in docs {
                let mut document = TantivyDocument::new();
                document.add_u64(group_field, group);
                if let Some(uuid) = uuid {
                    document.add_bytes(uuid_field, &uuid.to_be_bytes());
                }
                writer.add_document(document)?;
            }
            writer.commit()?;
        }
        let searcher = index.reader()?.searcher();

        // `group` descending, then `uuid` ascending with the missing values last.
        let mut expected: Vec<(u64, Option<u128>)> = segments.concat();
        expected.sort_by_key(|&(group, uuid)| (Reverse(group), uuid.is_none(), uuid));
        let expected: Vec<(OwnedValue, OwnedValue)> = expected
            .into_iter()
            .map(|(group, uuid)| {
                let uuid = uuid.map(|uuid| OwnedValue::Bytes(uuid.to_be_bytes().to_vec()));
                (OwnedValue::U64(group), uuid.unwrap_or(OwnedValue::Null))
            })
            .collect();
        // A limit of 2 makes the top K computer truncate and compare `uuid` on `group` ties.
        for limit in [2, expected.len()] {
            let collector = TopDocs::with_limit(limit).order_by::<(OwnedValue, OwnedValue)>((
                (SortByErasedType::for_field("group"), Order::Desc),
                (SortByErasedType::for_field("uuid"), Order::Asc),
            ));
            let values: Vec<(OwnedValue, OwnedValue)> = searcher
                .search(&AllQuery, &collector)?
                .into_iter()
                .map(|(key, _)| key)
                .collect();
            assert_eq!(values, expected[..limit], "{limit}");
        }
        Ok(())
    }
}
