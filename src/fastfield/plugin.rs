//! FastFields as a [`SegmentPlugin`] implementation.
//!
//! This wraps the existing `FastFieldsWriter` and `FastFieldReaders` types behind
//! the plugin interface so that fast fields participate in the unified plugin lifecycle.

use std::any::Any;
use std::collections::BTreeMap;
use std::io;

use columnar::{
    ColumnTypeAndCodec, ColumnarReader, MergeRowOrder, RowAddr, ShuffleMergeOrder, StackMergeOrder,
    StrColumnCodec,
};
use common::json_path_writer::JSON_PATH_SEGMENT_SEP;
use common::TerminatingWrite;
use measure_time::debug_time;

use crate::directory::{Directory, WritePtr};
use crate::fastfield::{FastFieldReaders, FastFieldsWriter};
use crate::index::{SegmentComponent, SegmentReader};
use crate::indexer::doc_id_mapping::{DocIdMapping, MappingType, SegmentDocIdMapping};
use crate::indexer::segment_updater::CancelSentinel;
use crate::plugin::{
    MergePhase, PluginMergeContext, PluginWriter, PluginWriterContext, SegmentPlugin,
};
use crate::schema::document::Document;
use crate::schema::{value_type_to_column_type, FieldType, Schema};
use crate::space_usage::{ComponentSpaceUsage, FAST_FIELDS};
use crate::Segment;

/// Built-in segment plugin that stores and merges fast-field columns.
pub struct FastFieldsPlugin;

/// Roughly how much memory we want to allocate before checking for cancellation.
/// Chunks of roughly 16MB
const MEMORY_GROWTH_CHUNK_SIZE: usize = 16 * 1024 * 1024;

impl SegmentPlugin for FastFieldsPlugin {
    fn extensions(&self) -> &[&str] {
        &["fast"]
    }

    fn create_writer(&self, _ctx: &PluginWriterContext) -> crate::Result<Box<dyn PluginWriter>> {
        unimplemented!("FastFieldsPlugin is a built-in; use FastFieldsPluginWriter::new")
    }

    fn merge_phase(&self) -> MergePhase<'_> {
        MergePhase::FastFields
    }

    fn merge(&self, ctx: PluginMergeContext) -> crate::Result<()> {
        debug_time!("write-fast-fields");
        let path = ctx
            .target_segment
            .relative_path(SegmentComponent::FastFields);
        let mut fast_field_wrt: WritePtr =
            ctx.target_segment.index().directory().open_write(&path)?;

        let columnars: Vec<&ColumnarReader> = ctx
            .readers
            .iter()
            .map(|reader| reader.fast_fields().columnar())
            .collect();
        let required_columns = extract_fast_field_required_columns(ctx.schema, &columnars)?;

        let merge_row_order =
            convert_to_merge_order(&columnars[..], ctx.doc_id_mapping, ctx.cancel)?;
        if ctx.cancel.wants_cancel() {
            return Err(crate::TantivyError::Cancelled);
        }

        let cancel = ctx.cancel;
        columnar::merge_columnar_with_codecs(
            &columnars[..],
            &required_columns,
            merge_row_order,
            ctx.settings.columnar_codec_types(),
            &mut fast_field_wrt,
            || cancel.wants_cancel(),
        )?;

        fast_field_wrt.terminate()?;
        Ok(())
    }

    fn space_usage(
        &self,
        segment_reader: &SegmentReader,
    ) -> crate::Result<BTreeMap<String, ComponentSpaceUsage>> {
        let file = segment_reader.open_read(SegmentComponent::FastFields)?;
        let readers = FastFieldReaders::open(file, segment_reader.schema().clone())
            .map_err(|e| crate::TantivyError::InternalError(e.to_string()))?;
        let usage = readers.space_usage()?;
        Ok(BTreeMap::from([(
            FAST_FIELDS.to_string(),
            ComponentSpaceUsage::PerField(usage),
        )]))
    }
}

/// Accumulates and serializes fast-field values for a segment.
pub struct FastFieldsPluginWriter {
    /// Underlying fast-field writer.
    pub writer: FastFieldsWriter,
    fast_field_write: WritePtr,
    codec_types: Vec<columnar::CodecType>,
}

impl FastFieldsPluginWriter {
    pub(crate) fn new(ctx: &PluginWriterContext) -> crate::Result<Self> {
        let index = ctx.segment.index();
        let tokenizer_manager = index.fast_field_tokenizer().clone();
        let writer = FastFieldsWriter::from_schema_and_tokenizer_manager(
            &ctx.segment.schema(),
            tokenizer_manager,
        )?;

        let path = ctx.segment.relative_path(SegmentComponent::FastFields);
        let fast_field_write = index.directory().open_write(&path)?;

        Ok(FastFieldsPluginWriter {
            writer,
            fast_field_write,
            codec_types: index.settings().columnar_codec_types().to_vec(),
        })
    }

    /// Generic, zero-copy document ingestion. Called directly by the `SegmentWriter` for
    /// this built-in, so a custom `Document` is indexed in place without materializing a
    /// `TantivyDocument`.
    pub(crate) fn index_document<D: Document>(&mut self, doc: &D) -> crate::Result<()> {
        self.writer.add_document(doc)
    }

    /// Returns mutable access to the underlying fast-field writer.
    pub fn writer_mut(&mut self) -> &mut FastFieldsWriter {
        &mut self.writer
    }

    /// Returns the underlying fast-field writer.
    pub fn writer(&self) -> &FastFieldsWriter {
        &self.writer
    }
}

impl PluginWriter for FastFieldsPluginWriter {
    fn serialize(
        self: Box<Self>,
        _segment: &Segment,
        doc_id_map: Option<&DocIdMapping>,
    ) -> crate::Result<()> {
        let Self {
            writer,
            mut fast_field_write,
            codec_types,
        } = *self;
        writer
            .serialize(&codec_types, &mut fast_field_write, doc_id_map)
            .map_err(|e| crate::TantivyError::InternalError(e.to_string()))?;
        fast_field_write.terminate()?;
        Ok(())
    }

    fn mem_usage(&self) -> usize {
        self.writer.mem_usage()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// --- Helper functions moved from merger.rs ---

fn convert_to_merge_order(
    columnars: &[&ColumnarReader],
    doc_id_mapping: &SegmentDocIdMapping,
    cancel: &dyn CancelSentinel,
) -> crate::Result<MergeRowOrder> {
    match doc_id_mapping.mapping_type() {
        MappingType::Stacked => Ok(MergeRowOrder::Stack(StackMergeOrder::stack(columnars))),
        MappingType::StackedWithDeletes | MappingType::Shuffled => {
            let mut mapping_iter = doc_id_mapping
                .new_doc_id_to_old_doc_addr
                .iter()
                .map(|doc_addr| RowAddr {
                    segment_ord: doc_addr.segment_ord,
                    row_id: doc_addr.doc_id,
                })
                .peekable();
            let mut new_row_id_to_old_row_id = Vec::new();
            while mapping_iter.peek().is_some() {
                new_row_id_to_old_row_id.extend(
                    mapping_iter
                        .by_ref()
                        .take(MEMORY_GROWTH_CHUNK_SIZE / size_of::<RowAddr>()),
                );
                if cancel.wants_cancel() {
                    return Err(crate::TantivyError::Cancelled);
                }
            }
            Ok(MergeRowOrder::Shuffled(ShuffleMergeOrder {
                new_row_id_to_old_row_id,
                alive_bitsets: doc_id_mapping.alive_bitsets.clone(),
            }))
        }
    }
}

/// Returns the columns of the fast fields of `schema`, with the codec of their values.
///
/// The codec is `Dictionary` for all of the fields, except text and bytes fields configured
/// with another codec.
fn extract_fast_field_required_columns(
    schema: &Schema,
    columnars: &[&ColumnarReader],
) -> io::Result<Vec<(String, ColumnTypeAndCodec)>> {
    let mut required_columns: BTreeMap<String, ColumnTypeAndCodec> = schema
        .fields()
        .map(|(_, field_entry)| field_entry)
        .filter(|field_entry| field_entry.is_fast())
        .filter_map(|field_entry| {
            let column_name = field_entry.name().to_string();
            let column_type = value_type_to_column_type(field_entry.field_type().value_type())?;
            let codec_opt = match field_entry.field_type() {
                FieldType::Str(text_options) => text_options.get_fast_field_codec(),
                FieldType::Bytes(bytes_options) => bytes_options.get_fast_field_codec(),
                _ => None,
            };
            let codec = codec_opt.unwrap_or(StrColumnCodec::Dictionary);
            // Only text and bytes fields have a codec, and their column type is `Str` or `Bytes`.
            let column_type_and_codec = ColumnTypeAndCodec::new(column_type, codec)
                .expect("only str and bytes columns have a non-dictionary codec");
            Some((column_name, column_type_and_codec))
        })
        .collect();
    let dynamic_mappings: BTreeMap<_, _> = schema
        .fields()
        .filter_map(|(_, field)| {
            let FieldType::JsonObject(options) = field.field_type() else {
                return None;
            };
            if !options.is_fast() {
                return None;
            }
            Some((field.name(), options.get_dynamic_mapping()?))
        })
        .collect();
    if !dynamic_mappings.is_empty() {
        for columnar in columnars {
            for (column_name, handle) in columnar.iter_columns()? {
                if handle.column_type().numerical_type().is_none() {
                    continue;
                }
                let (field_name, path) = column_name
                    .split_once(JSON_PATH_SEGMENT_SEP as char)
                    .unwrap_or((&column_name, ""));
                let Some(mapping) = dynamic_mappings.get(field_name) else {
                    continue;
                };
                let Some(column_type) = mapping
                    .resolve_leaf_type(path)
                    .and_then(|leaf| value_type_to_column_type(leaf.value_type()))
                    .filter(|column_type| column_type.numerical_type().is_some())
                else {
                    continue;
                };
                let column_type_and_codec =
                    ColumnTypeAndCodec::new(column_type, StrColumnCodec::Dictionary)
                        .expect("the dictionary codec is valid for every column type");
                required_columns.insert(column_name, column_type_and_codec);
            }
        }
    }
    Ok(required_columns.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use std::io;

    use columnar::{
        merge_columnar_with_codecs, ColumnType, ColumnarReader, ColumnarWriter, NumericalValue,
        StackMergeOrder, DEFAULT_CODEC_TYPES,
    };

    use super::extract_fast_field_required_columns;
    use crate::json_utils::encode_column_name;
    use crate::schema::{JsonLeafType, JsonObjectOptions, JsonPathPattern, Schema, FAST};

    #[test]
    fn test_merge_preserves_mapped_numeric_types_with_legacy_columns() -> io::Result<()> {
        let mut schema = Schema::builder();
        schema.add_json_field(
            "attributes",
            JsonObjectOptions::from(FAST)
                .add_dynamic_rule(
                    JsonPathPattern::path_match("nested.amount"),
                    JsonLeafType::U64,
                )
                .add_dynamic_rule(JsonPathPattern::leaf_match("ratio"), JsonLeafType::F64),
        );
        schema.add_json_field(
            "root",
            JsonObjectOptions::from(FAST).set_dynamic_fallback(JsonLeafType::U64),
        );
        let schema = schema.build();
        let amount = encode_column_name("attributes", "nested.amount", false);
        let ratio = encode_column_name("attributes", "ratio", false);
        let inferred = encode_column_name("attributes", "inferred", false);
        let mapped_columns = [
            (amount.as_str(), ColumnType::U64),
            (ratio.as_str(), ColumnType::F64),
            ("root", ColumnType::U64),
        ];
        let mut columnars = Vec::new();
        for declared_types in [false, true] {
            let mut writer = ColumnarWriter::default();
            for (name, column_type) in mapped_columns {
                if declared_types {
                    writer.record_column_type(name, column_type, false);
                }
                let value: NumericalValue = if declared_types && column_type == ColumnType::F64 {
                    1.0f64.into()
                } else {
                    1u64.into()
                };
                writer.record_numerical(0, name, value);
            }
            writer.record_numerical(0, &inferred, 1u64);
            let mut bytes = Vec::new();
            writer.serialize(1, None, &DEFAULT_CODEC_TYPES, &mut bytes)?;
            columnars.push(ColumnarReader::open(bytes)?);
        }
        let readers: Vec<_> = columnars.iter().collect();
        let required_columns = extract_fast_field_required_columns(&schema, &readers)?;
        let mut bytes = Vec::new();
        merge_columnar_with_codecs(
            &readers,
            &required_columns,
            StackMergeOrder::stack(&readers).into(),
            &DEFAULT_CODEC_TYPES,
            &mut bytes,
            || false,
        )?;
        let merged = ColumnarReader::open(bytes)?;
        for (name, column_type) in mapped_columns {
            assert_eq!(merged.read_columns(name)?[0].column_type(), column_type);
        }
        assert_eq!(
            merged.read_columns(&inferred)?[0].column_type(),
            ColumnType::I64
        );
        Ok(())
    }
}
