use std::io;
use std::mem::size_of;

use columnar::{ColumnType, ColumnarWriter, NumericalValue, StrColumnCodec};
use common::json_path_writer::JSON_PATH_SEGMENT_SEP;
use common::{DateTimePrecision, JsonPathWriter};
use rustc_hash::FxHashMap;
use tokenizer_api::Token;

use crate::indexer::doc_id_mapping::DocIdMapping;
use crate::json_utils::{coerce_leaf, CoercedLeaf};
use crate::schema::document::{Document, ReferenceValue, ReferenceValueLeaf, Value};
use crate::schema::{
    value_type_to_column_type, Field, FieldType, JsonDynamicMapping, JsonLeafType,
    JsonObjectOptions, ResolvedLeaf, Schema, Type,
};
use crate::tokenizer::{TextAnalyzer, TokenizerManager};
use crate::{DocId, TantivyError};

/// Only index JSON down to a depth of 20.
/// This is mostly to guard us from a stack overflow triggered by malicious input.
const JSON_DEPTH_LIMIT: usize = 20;

/// Returns the analyzer applied to the values of a text fast field, or `None` when values are
/// recorded as is.
///
/// `tokenizer_name` is `None` when no tokenizer was configured (`FAST` flag). A configured
/// tokenizer is always looked up, including the raw tokenizer.
fn resolve_fast_field_tokenizer(
    tokenizer_manager: &TokenizerManager,
    tokenizer_name: Option<&str>,
) -> crate::Result<Option<TextAnalyzer>> {
    let Some(tokenizer_name) = tokenizer_name else {
        return Ok(None);
    };
    let text_analyzer = tokenizer_manager.get(tokenizer_name).ok_or_else(|| {
        TantivyError::InvalidArgument(format!("Tokenizer `{tokenizer_name}` not found"))
    })?;
    Ok(Some(text_analyzer))
}

/// Returns the column type and the codec of a `Str` or `Bytes` fast field, or `None` for other
/// field types.
///
/// Returns an error if the codec is not supported for this field.
fn fast_field_str_or_bytes_codec(
    // Only used in the error message when the `plain_codec` feature is disabled.
    #[cfg_attr(feature = "plain_codec", allow(unused_variables))] field_name: &str,
    field_type: &FieldType,
) -> crate::Result<Option<(ColumnType, StrColumnCodec)>> {
    let (column_type, codec) = match field_type {
        FieldType::Str(text_options) => (ColumnType::Str, text_options.get_fast_field_codec()),
        FieldType::Bytes(bytes_options) => {
            (ColumnType::Bytes, bytes_options.get_fast_field_codec())
        }
        _ => return Ok(None),
    };
    let Some(codec) = codec else {
        return Ok(None);
    };
    #[cfg(not(feature = "plain_codec"))]
    if codec == StrColumnCodec::Plain {
        return Err(TantivyError::InvalidArgument(format!(
            "the plain fast field codec of field `{field_name}` requires the `plain_codec` feature"
        )));
    }
    Ok(Some((column_type, codec)))
}

/// The `FastFieldsWriter` groups all of the fast field writers.
pub struct FastFieldsWriter {
    columnar_writer: ColumnarWriter,
    fast_field_names: Vec<Option<String>>, //< TODO see if we can hash the field name hash too.
    per_field_tokenizer: Vec<Option<TextAnalyzer>>,
    date_precisions: Vec<DateTimePrecision>,
    expand_dots: Vec<bool>,
    /// For json fields with a dynamic mapping.
    per_field_json_dynamic: Vec<Option<JsonDynamicFastFields>>,
    num_docs: DocId,
    // Buffer that we recycle to avoid allocation.
    json_path_buffer: JsonPathWriter,
}

impl FastFieldsWriter {
    /// Create all `FastFieldWriter` required by the schema.
    #[cfg(test)]
    pub fn from_schema(schema: &Schema) -> crate::Result<FastFieldsWriter> {
        FastFieldsWriter::from_schema_and_tokenizer_manager(schema, TokenizerManager::new())
    }

    /// Create all `FastFieldWriter` required by the schema.
    pub fn from_schema_and_tokenizer_manager(
        schema: &Schema,
        tokenizer_manager: TokenizerManager,
    ) -> crate::Result<FastFieldsWriter> {
        let mut columnar_writer = ColumnarWriter::default();

        let mut fast_field_names: Vec<Option<String>> = vec![None; schema.num_fields()];
        let mut date_precisions: Vec<DateTimePrecision> =
            std::iter::repeat_with(DateTimePrecision::default)
                .take(schema.num_fields())
                .collect();
        let mut expand_dots = vec![false; schema.num_fields()];
        let mut per_field_tokenizer: Vec<Option<TextAnalyzer>> = vec![None; schema.num_fields()];
        let mut per_field_json_dynamic: Vec<Option<JsonDynamicFastFields>> =
            std::iter::repeat_with(|| None)
                .take(schema.num_fields())
                .collect();
        // TODO see other types
        for (field_id, field_entry) in schema.fields() {
            if !field_entry.field_type().is_fast() {
                continue;
            }
            if matches!(field_entry.field_type(), FieldType::TieBreaker) {
                columnar_writer.record_tie_breaker_column(field_entry.name());
                continue;
            }
            fast_field_names[field_id.field_id() as usize] = Some(field_entry.name().to_string());
            let value_type = field_entry.field_type().value_type();
            if let FieldType::Date(date_options) = field_entry.field_type() {
                date_precisions[field_id.field_id() as usize] = date_options.get_precision();
            }
            if let FieldType::JsonObject(json_object_options) = field_entry.field_type() {
                per_field_tokenizer[field_id.field_id() as usize] = resolve_fast_field_tokenizer(
                    &tokenizer_manager,
                    json_object_options.inferred_fast_field_tokenizer_name(),
                )?;
                expand_dots[field_id.field_id() as usize] =
                    json_object_options.is_expand_dots_enabled();
                per_field_json_dynamic[field_id.field_id() as usize] =
                    JsonDynamicFastFields::new(json_object_options, &tokenizer_manager)?;
            }
            if let FieldType::Str(text_options) = field_entry.field_type() {
                per_field_tokenizer[field_id.field_id() as usize] = resolve_fast_field_tokenizer(
                    &tokenizer_manager,
                    text_options.get_fast_field_tokenizer_name(),
                )?;
            }

            // The codec is set first: a plain column then never allocates a dictionary.
            if let Some((column_type, codec)) =
                fast_field_str_or_bytes_codec(field_entry.name(), field_entry.field_type())?
            {
                columnar_writer.set_str_column_codec(field_entry.name(), column_type, codec);
            }
            let sort_values_within_row = value_type == Type::Facet;
            if let Some(column_type) = value_type_to_column_type(value_type) {
                columnar_writer.record_column_type(
                    field_entry.name(),
                    column_type,
                    sort_values_within_row,
                );
            }
        }
        Ok(FastFieldsWriter {
            columnar_writer,
            fast_field_names,
            per_field_tokenizer,
            num_docs: 0u32,
            date_precisions,
            expand_dots,
            per_field_json_dynamic,
            json_path_buffer: JsonPathWriter::default(),
        })
    }

    /// The memory used (inclusive childs)
    pub fn mem_usage(&self) -> usize {
        self.columnar_writer.mem_usage()
            + self
                .per_field_json_dynamic
                .iter()
                .flatten()
                .map(|dynamic| dynamic.trie.mem_usage())
                .sum::<usize>()
    }

    pub(crate) fn sort_order(
        &self,
        sort_field: &str,
        num_docs: DocId,
        reversed: bool,
    ) -> Vec<DocId> {
        self.columnar_writer
            .sort_order(sort_field, num_docs, reversed)
    }

    /// Indexes all of the fastfields of a new document.
    pub fn add_document<D: Document>(&mut self, doc: &D) -> crate::Result<()> {
        let doc_id = self.num_docs;
        for (field, value) in doc.iter_fields_and_values() {
            let value_access = value as D::Value<'_>;

            self.add_doc_value(doc_id, field, value_access)?;
        }
        self.num_docs += 1;
        Ok(())
    }

    fn add_doc_value<'a, V: Value<'a>>(
        &mut self,
        doc_id: DocId,
        field: Field,
        value: V,
    ) -> crate::Result<()> {
        let field_name = match &self.fast_field_names[field.field_id() as usize] {
            None => return Ok(()),
            Some(name) => name,
        };

        let value = match (
            value.as_value(),
            &mut self.per_field_json_dynamic[field.field_id() as usize],
        ) {
            (ReferenceValue::Leaf(leaf), Some(dynamic)) => {
                let Some(leaf) = record_dynamic_json_leaf(
                    doc_id,
                    leaf,
                    field_name,
                    JsonPathTrie::ROOT,
                    dynamic,
                    &mut self.columnar_writer,
                ) else {
                    return Ok(());
                };
                ReferenceValue::Leaf(leaf)
            }
            (value, _) => value,
        };
        match value {
            ReferenceValue::Leaf(leaf) => match leaf {
                ReferenceValueLeaf::Null => {}
                ReferenceValueLeaf::Str(val) => {
                    if let Some(tokenizer) =
                        &mut self.per_field_tokenizer[field.field_id() as usize]
                    {
                        let mut token_stream = tokenizer.token_stream(val);
                        token_stream.process(&mut |token: &Token| {
                            self.columnar_writer
                                .record_str(doc_id, field_name, &token.text);
                        })
                    } else {
                        self.columnar_writer.record_str(doc_id, field_name, val);
                    }
                }
                ReferenceValueLeaf::U64(val) => {
                    self.columnar_writer.record_numerical(
                        doc_id,
                        field_name,
                        NumericalValue::from(val),
                    );
                }
                ReferenceValueLeaf::I64(val) => {
                    self.columnar_writer.record_numerical(
                        doc_id,
                        field_name,
                        NumericalValue::from(val),
                    );
                }
                ReferenceValueLeaf::F64(val) => {
                    self.columnar_writer.record_numerical(
                        doc_id,
                        field_name,
                        NumericalValue::from(val),
                    );
                }
                ReferenceValueLeaf::Date(val) => {
                    let date_precision = self.date_precisions[field.field_id() as usize];
                    let truncated_datetime = val.truncate(date_precision);
                    self.columnar_writer
                        .record_datetime(doc_id, field_name, truncated_datetime);
                }
                ReferenceValueLeaf::Facet(val) => {
                    self.columnar_writer.record_str(doc_id, field_name, val);
                }
                ReferenceValueLeaf::Bytes(val) => {
                    self.columnar_writer.record_bytes(doc_id, field_name, val);
                }
                ReferenceValueLeaf::IpAddr(val) => {
                    self.columnar_writer.record_ip_addr(doc_id, field_name, val);
                }
                ReferenceValueLeaf::Bool(val) => {
                    self.columnar_writer.record_bool(doc_id, field_name, val);
                }
                ReferenceValueLeaf::PreTokStr(val) => {
                    for token in &val.tokens {
                        self.columnar_writer
                            .record_str(doc_id, field_name, &token.text);
                    }
                }
                // Custom fields are never fast (`is_fast() == false`), so they are not registered
                // in `fast_field_names` and `add_doc_value` returns early above.
                ReferenceValueLeaf::Custom(_) => {
                    unreachable!("the fast field writer does not support custom field types")
                }
            },
            ReferenceValue::Array(val) => {
                // TODO: Check this is the correct behaviour we want.
                for value in val {
                    self.add_doc_value(doc_id, field, value)?;
                }
            }
            ReferenceValue::Object(val) => {
                let expand_dots = self.expand_dots[field.field_id() as usize];
                self.json_path_buffer.clear();
                // First field should not be expanded.
                self.json_path_buffer.set_expand_dots(false);
                self.json_path_buffer.push(field_name);
                self.json_path_buffer.set_expand_dots(expand_dots);

                let text_analyzer = &mut self.per_field_tokenizer[field.field_id() as usize];
                let dynamic = self.per_field_json_dynamic[field.field_id() as usize].as_mut();

                record_json_obj_to_columnar_writer::<V>(
                    doc_id,
                    val,
                    JSON_DEPTH_LIMIT,
                    &mut self.json_path_buffer,
                    &mut self.columnar_writer,
                    text_analyzer,
                    dynamic,
                    JsonPathTrie::ROOT,
                );
            }
        }

        Ok(())
    }

    /// Serializes all of the `FastFieldWriter`s by pushing them in
    /// order to the fast field serializer.
    pub fn serialize(
        mut self,
        codec_types: &[columnar::CodecType],
        wrt: &mut dyn io::Write,
        doc_id_map_opt: Option<&DocIdMapping>,
    ) -> io::Result<()> {
        let num_docs = self.num_docs;
        let old_to_new_row_ids =
            doc_id_map_opt.map(|doc_id_mapping| doc_id_mapping.old_to_new_ids());
        self.columnar_writer
            .serialize(num_docs, old_to_new_row_ids, codec_types, wrt)?;
        Ok(())
    }
}

#[expect(clippy::too_many_arguments)]
fn record_json_obj_to_columnar_writer<'a, V: Value<'a>>(
    doc: DocId,
    json_visitor: V::ObjectIter,
    remaining_depth_limit: usize,
    json_path_buffer: &mut JsonPathWriter,
    columnar_writer: &mut columnar::ColumnarWriter,
    tokenizer: &mut Option<TextAnalyzer>,
    mut dynamic: Option<&mut JsonDynamicFastFields>,
    node: u32,
) {
    for (key, child) in json_visitor {
        json_path_buffer.push(key);
        let child_node = match dynamic.as_deref_mut() {
            Some(dynamic) => dynamic.trie.child(node, key),
            None => node,
        };
        record_json_value_to_columnar_writer(
            doc,
            child,
            remaining_depth_limit,
            json_path_buffer,
            columnar_writer,
            tokenizer,
            dynamic.as_deref_mut(),
            child_node,
        );
        json_path_buffer.pop();
    }
}

#[expect(clippy::too_many_arguments)]
fn record_json_value_to_columnar_writer<'a, V: Value<'a>>(
    doc: DocId,
    json_val: V,
    mut remaining_depth_limit: usize,
    json_path_writer: &mut JsonPathWriter,
    columnar_writer: &mut columnar::ColumnarWriter,
    tokenizer: &mut Option<TextAnalyzer>,
    mut dynamic: Option<&mut JsonDynamicFastFields>,
    node: u32,
) {
    if remaining_depth_limit == 0 {
        return;
    }
    remaining_depth_limit -= 1;

    let value = match (json_val.as_value(), dynamic.as_deref_mut()) {
        (ReferenceValue::Leaf(leaf), Some(dynamic)) => {
            let Some(leaf) = record_dynamic_json_leaf(
                doc,
                leaf,
                json_path_writer.as_str(),
                node,
                dynamic,
                columnar_writer,
            ) else {
                return;
            };
            ReferenceValue::Leaf(leaf)
        }
        (value, _) => value,
    };
    match value {
        ReferenceValue::Leaf(leaf) => match leaf {
            ReferenceValueLeaf::Null => {} // TODO: Handle null
            ReferenceValueLeaf::Str(val) => {
                if let Some(text_analyzer) = tokenizer.as_mut() {
                    let mut token_stream = text_analyzer.token_stream(val);
                    token_stream.process(&mut |token| {
                        columnar_writer.record_str(doc, json_path_writer.as_str(), &token.text);
                    })
                } else {
                    columnar_writer.record_str(doc, json_path_writer.as_str(), val);
                }
            }
            ReferenceValueLeaf::U64(val) => {
                columnar_writer.record_numerical(
                    doc,
                    json_path_writer.as_str(),
                    NumericalValue::from(val),
                );
            }
            ReferenceValueLeaf::I64(val) => {
                columnar_writer.record_numerical(
                    doc,
                    json_path_writer.as_str(),
                    NumericalValue::from(val),
                );
            }
            ReferenceValueLeaf::F64(val) => {
                columnar_writer.record_numerical(
                    doc,
                    json_path_writer.as_str(),
                    NumericalValue::from(val),
                );
            }
            ReferenceValueLeaf::Bool(val) => {
                columnar_writer.record_bool(doc, json_path_writer.as_str(), val);
            }
            ReferenceValueLeaf::Date(val) => {
                columnar_writer.record_datetime(doc, json_path_writer.as_str(), val);
            }
            ReferenceValueLeaf::Facet(_) => {
                unimplemented!("Facet support in dynamic fields is not yet implemented")
            }
            ReferenceValueLeaf::Bytes(_) => {
                // TODO: This can be re added once it is added to the JSON Utils section as well.
                // columnar_writer.record_bytes(doc, json_path_writer.as_str(), val);
                unimplemented!("Bytes support in dynamic fields is not yet implemented")
            }
            ReferenceValueLeaf::IpAddr(_) => {
                unimplemented!("IP address support in dynamic fields is not yet implemented")
            }
            ReferenceValueLeaf::PreTokStr(_) => {
                unimplemented!(
                    "Pre-tokenized string support in dynamic fields is not yet implemented"
                )
            }
            ReferenceValueLeaf::Custom(_) => {
                unimplemented!("the JSON field does not support custom field types")
            }
        },
        ReferenceValue::Array(elements) => {
            for el in elements {
                record_json_value_to_columnar_writer(
                    doc,
                    el,
                    remaining_depth_limit,
                    json_path_writer,
                    columnar_writer,
                    tokenizer,
                    dynamic.as_deref_mut(),
                    node,
                );
            }
        }
        ReferenceValue::Object(object) => {
            record_json_obj_to_columnar_writer::<V>(
                doc,
                object,
                remaining_depth_limit,
                json_path_writer,
                columnar_writer,
                tokenizer,
                dynamic,
                node,
            );
        }
    }
}

/// Fast field state for a json field with a [`JsonDynamicMapping`].
struct JsonDynamicFastFields {
    mapping: JsonDynamicMapping,
    all_leaves_fast: bool,
    inferred_strings_fast: bool,
    /// One fast field analyzer per leaf type (rules, then fallback).
    /// `None` for non-text types, or text recorded as is.
    analyzers: Vec<Option<TextAnalyzer>>,
    /// Resolution cache, as a trie over the object keys.
    trie: JsonPathTrie,
}

/// Trie over json object keys, caching the resolution of each path.
///
/// Json documents of a given dataset tend to share the same structure and key order, so each
/// node predicts that the next looked up child is the one following the last match. In that
/// common case, a lookup is a single short string comparison. Otherwise we fall back on a
/// linear scan, or on a hash map for nodes with many children.
#[derive(Default)]
struct JsonPathTrie {
    nodes: Vec<JsonPathTrieNode>,
    children_mem_usage: usize,
}

#[derive(Default)]
struct JsonPathTrieNode {
    children: Vec<(Box<str>, u32)>,
    /// Index over `children`, built once a node has many children.
    children_index: Option<FxHashMap<Box<str>, usize>>,
    /// Position in `children` of the predicted next child.
    cursor: usize,
    resolved: Option<ResolvedLeaf>,
    numeric_type_recorded: bool,
}

impl JsonPathTrieNode {
    fn container_mem_usage(&self) -> usize {
        self.children.capacity() * size_of::<(Box<str>, u32)>()
            + self.children_index.as_ref().map_or(0, |index| {
                index.capacity() * (size_of::<(Box<str>, usize)>() + size_of::<u8>())
            })
    }
}

impl JsonPathTrie {
    const ROOT: u32 = 0;
    /// Number of children above which a node gets a hash index.
    const MAX_LINEAR_CHILDREN: usize = 16;

    fn new() -> Self {
        JsonPathTrie {
            nodes: vec![JsonPathTrieNode::default()],
            children_mem_usage: 0,
        }
    }

    fn mem_usage(&self) -> usize {
        self.nodes.capacity() * size_of::<JsonPathTrieNode>() + self.children_mem_usage
    }

    #[inline]
    fn child(&mut self, node: u32, key: &str) -> u32 {
        let node_data = &mut self.nodes[node as usize];
        let num_children = node_data.children.len();
        if num_children > 0 {
            let predicted = node_data.cursor % num_children;
            let (predicted_key, predicted_child) = &node_data.children[predicted];
            if predicted_key.as_ref() == key {
                node_data.cursor = predicted + 1;
                return *predicted_child;
            }
        }
        let found = if let Some(index) = &node_data.children_index {
            index.get(key).map(|&pos| (pos, node_data.children[pos].1))
        } else {
            node_data
                .children
                .iter()
                .position(|(child_key, _)| child_key.as_ref() == key)
                .map(|pos| (pos, node_data.children[pos].1))
        };
        if let Some((pos, child)) = found {
            node_data.cursor = pos + 1;
            return child;
        }
        self.insert_child(node, key)
    }

    #[cold]
    fn insert_child(&mut self, node: u32, key: &str) -> u32 {
        let child = self.nodes.len() as u32;
        self.nodes.push(JsonPathTrieNode::default());
        let node_data = &mut self.nodes[node as usize];
        let previous_mem_usage = node_data.container_mem_usage();
        let mut key_bytes = key.len();
        node_data.children.push((key.into(), child));
        node_data.cursor = node_data.children.len();
        if let Some(index) = &mut node_data.children_index {
            index.insert(key.into(), node_data.children.len() - 1);
            key_bytes += key.len();
        } else if node_data.children.len() > Self::MAX_LINEAR_CHILDREN {
            node_data.children_index = Some(
                node_data
                    .children
                    .iter()
                    .enumerate()
                    .map(|(pos, (child_key, _))| (child_key.clone(), pos))
                    .collect(),
            );
            key_bytes += node_data
                .children
                .iter()
                .map(|(key, _)| key.len())
                .sum::<usize>();
        }
        self.children_mem_usage += node_data.container_mem_usage() - previous_mem_usage + key_bytes;
        child
    }
}

impl JsonDynamicFastFields {
    fn new(
        options: &JsonObjectOptions,
        tokenizer_manager: &TokenizerManager,
    ) -> crate::Result<Option<Self>> {
        let inferred_strings_fast = options.has_inferred_string_fast_field();
        let mapping = options.get_dynamic_mapping();
        if mapping.is_none() && !inferred_strings_fast {
            return Ok(None);
        }
        let mapping = mapping.cloned().unwrap_or_default();
        let field_fast_tokenizer = options.get_fast_field_tokenizer_name();
        let analyzers = mapping
            .leaf_types()
            .map(|leaf_type| match leaf_type {
                JsonLeafType::Str { fast_tokenizer, .. } => resolve_fast_field_tokenizer(
                    tokenizer_manager,
                    fast_tokenizer.as_deref().or(field_fast_tokenizer),
                ),
                _ => Ok(None),
            })
            .collect::<crate::Result<Vec<_>>>()?;
        Ok(Some(JsonDynamicFastFields {
            mapping,
            all_leaves_fast: options.is_fast_for_all_paths(),
            inferred_strings_fast,
            analyzers,
            trie: JsonPathTrie::new(),
        }))
    }

    /// Resolves the leaf at `node`, whose column name is `column_name`.
    #[inline]
    fn resolve(&mut self, node: u32, column_name: &str) -> ResolvedLeaf {
        let node = &mut self.trie.nodes[node as usize];
        *node.resolved.get_or_insert_with(|| {
            // The column name starts with the field name, followed by a segment separator.
            let relative_path = column_name
                .split_once(JSON_PATH_SEGMENT_SEP as char)
                .map(|(_, relative_path)| relative_path)
                .unwrap_or("");
            self.mapping.resolve(relative_path)
        })
    }
}

/// Records a mapped leaf or returns an inferred leaf for normal recording.
fn record_dynamic_json_leaf<'a>(
    doc: DocId,
    leaf: ReferenceValueLeaf<'a>,
    column_name: &str,
    node: u32,
    dynamic: &mut JsonDynamicFastFields,
    columnar_writer: &mut ColumnarWriter,
) -> Option<ReferenceValueLeaf<'a>> {
    let resolved = dynamic.resolve(node, column_name);
    let Some(leaf_type) = dynamic.mapping.leaf_type(resolved) else {
        return (dynamic.all_leaves_fast
            || (dynamic.inferred_strings_fast && matches!(leaf, ReferenceValueLeaf::Str(_))))
        .then_some(leaf);
    };
    if !dynamic.all_leaves_fast && !dynamic.mapping.is_fast(resolved) {
        return None;
    }
    let coerced = coerce_leaf(leaf, leaf_type)?;
    if matches!(
        leaf_type,
        JsonLeafType::U64 | JsonLeafType::I64 | JsonLeafType::F64
    ) {
        let node = &mut dynamic.trie.nodes[node as usize];
        if !node.numeric_type_recorded {
            columnar_writer.record_column_type(
                column_name,
                value_type_to_column_type(leaf_type.value_type()).unwrap(),
                false,
            );
            node.numeric_type_recorded = true;
        }
    }
    match coerced {
        CoercedLeaf::Str(text) => {
            let analyzer_idx = match resolved {
                ResolvedLeaf::Rule(idx) => idx,
                _ => dynamic.mapping.rules().len(),
            };
            if let Some(analyzer) = dynamic.analyzers[analyzer_idx].as_mut() {
                let mut token_stream = analyzer.token_stream(&text);
                token_stream.process(&mut |token: &Token| {
                    columnar_writer.record_str(doc, column_name, &token.text);
                });
            } else {
                columnar_writer.record_str(doc, column_name, &text);
            }
        }
        CoercedLeaf::I64(val) => {
            columnar_writer.record_numerical(doc, column_name, NumericalValue::from(val))
        }
        CoercedLeaf::U64(val) => {
            columnar_writer.record_numerical(doc, column_name, NumericalValue::from(val))
        }
        CoercedLeaf::F64(val) => {
            columnar_writer.record_numerical(doc, column_name, NumericalValue::from(val))
        }
        CoercedLeaf::Bool(val) => columnar_writer.record_bool(doc, column_name, val),
        CoercedLeaf::Date(val) => columnar_writer.record_datetime(doc, column_name, val),
    }
    None
}

#[cfg(test)]
mod tests {
    use columnar::{Column, ColumnarReader, ColumnarWriter, StrColumn, DEFAULT_CODEC_TYPES};
    use common::JsonPathWriter;

    use super::{record_json_value_to_columnar_writer, FastFieldsWriter, JsonPathTrie};
    use crate::fastfield::writer::JSON_DEPTH_LIMIT;
    use crate::schema::{
        JsonDynamicMapping, JsonDynamicRule, JsonLeafType, JsonObjectOptions, JsonPathPattern,
        OwnedValue, Schema, FAST,
    };
    use crate::DocId;

    #[test]
    fn test_json_path_trie() {
        let mut trie = JsonPathTrie::new();
        let root = JsonPathTrie::ROOT;
        let a = trie.child(root, "a");
        let b = trie.child(root, "b");
        let a_x = trie.child(a, "x");
        assert_eq!(trie.nodes.len(), 4);
        // Same order (predicted), then out of order, then repeated.
        for keys in [["a", "b"], ["b", "a"], ["a", "a"]] {
            let ids: Vec<u32> = keys.iter().map(|key| trie.child(root, key)).collect();
            let expected: Vec<u32> = keys
                .iter()
                .map(|key| if *key == "a" { a } else { b })
                .collect();
            assert_eq!(ids, expected);
        }
        assert_eq!(trie.child(a, "x"), a_x);
        assert_ne!(trie.child(b, "x"), a_x);

        // Many children: switches to a hash index.
        let ids: Vec<u32> = (0..100)
            .map(|i| trie.child(a_x, &format!("k{i}")))
            .collect();
        assert!(trie.nodes[a_x as usize].children_index.is_some());
        for i in (0..100).rev() {
            assert_eq!(trie.child(a_x, &format!("k{i}")), ids[i]);
            let node = &trie.nodes[a_x as usize];
            assert_eq!(node.children_index.as_ref().unwrap()[&*format!("k{i}")], i);
            assert_eq!(node.cursor, i + 1);
        }
        let num_nodes = trie.nodes.len();
        assert_eq!(trie.child(a_x, "k42"), ids[42]);
        assert_eq!(trie.nodes.len(), num_nodes);
    }

    #[test]
    fn test_json_dynamic_cache_mem_usage() -> crate::Result<()> {
        const NUM_PATHS: usize = JsonPathTrie::MAX_LINEAR_CHILDREN * 2;
        const KEY_LENGTH: usize = 1024;

        let options = JsonObjectOptions::from(FAST).set_dynamic_fallback(JsonLeafType::I64);
        let mut schema = Schema::builder();
        let fields = [
            schema.add_json_field("first", options.clone()),
            schema.add_json_field("second", options),
        ];
        let mut writer = FastFieldsWriter::from_schema(&schema.build())?;
        let columnar_mem_usage = writer.columnar_writer.mem_usage();
        for field in fields {
            let value = OwnedValue::Object(
                (0..NUM_PATHS)
                    .map(|i| {
                        (
                            format!("{i:0KEY_LENGTH$}"),
                            OwnedValue::Str("invalid integer".to_string()),
                        )
                    })
                    .collect(),
            );
            let doc = crate::doc!(field => value);
            let before = writer.mem_usage();
            writer.add_document(&doc)?;
            assert_eq!(writer.columnar_writer.mem_usage(), columnar_mem_usage);
            // Each key is owned by both the child vector and its hash index.
            assert!(writer.mem_usage() >= before + NUM_PATHS * KEY_LENGTH * 2);
            let after = writer.mem_usage();
            writer.add_document(&doc)?;
            assert_eq!(writer.mem_usage(), after);
        }
        Ok(())
    }

    #[test]
    fn test_json_rule_and_inferred_string_fast_fields() -> crate::Result<()> {
        let mut mapping = JsonDynamicMapping::default();
        mapping.push_rule(
            JsonDynamicRule::new(JsonPathPattern::leaf_match("count"), JsonLeafType::I64)
                .unwrap()
                .set_fast(),
        );
        mapping
            .add_rule(
                JsonPathPattern::leaf_match("body"),
                JsonLeafType::text("default"),
            )
            .unwrap();
        let options = JsonObjectOptions::default()
            .set_dynamic_mapping(mapping)
            .set_fast_inferred_strings(None);
        let options: JsonObjectOptions = serde_json::from_value(serde_json::to_value(options)?)?;
        let mut schema = Schema::builder();
        let field = schema.add_json_field("json", options);
        let mut writer = FastFieldsWriter::from_schema(&schema.build())?;
        let document = crate::doc!(field => OwnedValue::Object(vec![
            ("count".to_string(), OwnedValue::Str("42".to_string())),
            ("body".to_string(), OwnedValue::Str("tokenized text".to_string())),
            ("code".to_string(), OwnedValue::Str("inferred text".to_string())),
            ("other".to_string(), OwnedValue::I64(7)),
        ]));
        writer.add_document(&document)?;
        let mut bytes = Vec::new();
        writer.serialize(&DEFAULT_CODEC_TYPES, &mut bytes, None)?;
        let reader = ColumnarReader::open(bytes)?;
        let columns: Vec<_> = reader
            .list_columns()?
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(columns, ["json\u{1}code", "json\u{1}count"]);
        Ok(())
    }

    #[test]
    fn test_raw_fast_fields_bypass_tokenizer() {
        let mut schema_builder = Schema::builder();
        let text_field = schema_builder.add_text_field("text", FAST);
        let json_field = schema_builder.add_json_field("json", FAST);
        let schema = schema_builder.build();

        // `from_schema` uses an empty tokenizer manager, so this also verifies that no
        // tokenizer is looked up for the `FAST` flag.
        let fast_fields_writer = FastFieldsWriter::from_schema(&schema).unwrap();
        assert!(fast_fields_writer.per_field_tokenizer[text_field.field_id() as usize].is_none());
        assert!(fast_fields_writer.per_field_tokenizer[json_field.field_id() as usize].is_none());
    }

    #[cfg(feature = "plain_codec")]
    #[test]
    fn test_plain_codec_text_and_bytes_fast_fields() {
        use columnar::{ColumnType, DynamicColumn, PlainBytesColumn, StrColumnCodec};

        use crate::schema::{BytesOptions, TextOptions};
        use crate::{Index, IndexWriter};

        let mut schema_builder = Schema::builder();
        let text_field = schema_builder.add_text_field(
            "text",
            TextOptions::default().set_fast_codec(StrColumnCodec::Plain),
        );
        let bytes_field = schema_builder.add_bytes_field(
            "bytes",
            BytesOptions::default().set_fast_codec(StrColumnCodec::Plain),
        );
        let dictionary_text_field = schema_builder.add_text_field("dictionary_text", FAST);
        let index = Index::create_in_ram(schema_builder.build());
        let mut index_writer: IndexWriter = index.writer_for_tests().unwrap();
        index_writer
            .add_document(doc!(
                text_field => "hello",
                text_field => "world",
                bytes_field => b"abc".as_ref(),
                dictionary_text_field => "dict",
            ))
            .unwrap();
        index_writer.add_document(doc!()).unwrap();
        index_writer
            .add_document(doc!(text_field => "hello"))
            .unwrap();
        index_writer.commit().unwrap();
        let searcher = index.reader().unwrap().searcher();
        let fast_fields = searcher.segment_reader(0).fast_fields();

        let read_values = |column: &PlainBytesColumn| -> Vec<Vec<Vec<u8>>> {
            let mut reader = column.reader();
            (0..3)
                .map(|doc| {
                    let mut doc_values: Vec<Vec<u8>> = Vec::new();
                    reader
                        .for_each_value(doc, |value| doc_values.push(value.to_vec()))
                        .unwrap();
                    doc_values
                })
                .collect()
        };

        let text_column = fast_fields
            .dynamic_column_handle("text", ColumnType::Str)
            .unwrap()
            .unwrap()
            .open()
            .unwrap();
        let DynamicColumn::PlainStr(plain_str_column) = text_column else {
            panic!("expected a plain str column");
        };
        assert_eq!(
            read_values(&PlainBytesColumn::from(plain_str_column)),
            vec![
                vec![b"hello".to_vec(), b"world".to_vec()],
                vec![],
                vec![b"hello".to_vec()]
            ]
        );

        let bytes_column = fast_fields
            .dynamic_column_handle("bytes", ColumnType::Bytes)
            .unwrap()
            .unwrap()
            .open()
            .unwrap();
        let DynamicColumn::PlainBytes(plain_bytes_column) = bytes_column else {
            panic!("expected a plain bytes column");
        };
        assert_eq!(
            read_values(&plain_bytes_column),
            vec![vec![b"abc".to_vec()], vec![], vec![]]
        );

        let dictionary_text_handle = fast_fields
            .dynamic_column_handle("dictionary_text", ColumnType::Str)
            .unwrap()
            .unwrap();
        assert_eq!(
            dictionary_text_handle.str_codec(),
            Some(StrColumnCodec::Dictionary)
        );
    }

    fn test_columnar_from_jsons_aux(
        json_docs: &[serde_json::Value],
        expand_dots: bool,
    ) -> ColumnarReader {
        let mut columnar_writer = ColumnarWriter::default();
        let mut json_path = JsonPathWriter::default();
        json_path.set_expand_dots(expand_dots);
        for (doc, json_doc) in json_docs.iter().enumerate() {
            record_json_value_to_columnar_writer(
                doc as u32,
                json_doc,
                JSON_DEPTH_LIMIT,
                &mut json_path,
                &mut columnar_writer,
                &mut None,
                None,
                0,
            );
        }
        let mut buffer = Vec::new();
        columnar_writer
            .serialize(
                json_docs.len() as DocId,
                None,
                &columnar::DEFAULT_CODEC_TYPES,
                &mut buffer,
            )
            .unwrap();
        ColumnarReader::open(buffer).unwrap()
    }

    #[test]
    fn test_json_fastfield_record_simple() {
        let json_doc = serde_json::json!({
            "float": 1.02,
            "text": "hello happy tax payer",
            "nested": {"child": 3, "child2": 5},
            "arr": ["hello", "happy", "tax", "payer"]
        });
        let columnar_reader = test_columnar_from_jsons_aux(&[json_doc], false);
        let columns = columnar_reader.list_columns().unwrap();
        {
            assert_eq!(columns[0].0, "arr");
            let column_arr_opt: Option<StrColumn> = columns[0].1.open().unwrap().into();
            assert!(column_arr_opt
                .unwrap()
                .term_ords(0)
                .eq([1, 0, 3, 2].into_iter()));
        }
        {
            assert_eq!(columns[1].0, "float");
            let column_float_opt: Option<Column<f64>> = columns[1].1.open().unwrap().into();
            assert!(column_float_opt
                .unwrap()
                .values_for_doc(0)
                .eq([1.02f64].into_iter()));
        }
        {
            assert_eq!(columns[2].0, "nested\u{1}child");
            let column_nest_child_opt: Option<Column<i64>> = columns[2].1.open().unwrap().into();
            assert!(column_nest_child_opt
                .unwrap()
                .values_for_doc(0)
                .eq([3].into_iter()));
        }
        {
            assert_eq!(columns[3].0, "nested\u{1}child2");
            let column_nest_child2_opt: Option<Column<i64>> = columns[3].1.open().unwrap().into();
            assert!(column_nest_child2_opt
                .unwrap()
                .values_for_doc(0)
                .eq([5].into_iter()));
        }
        {
            assert_eq!(columns[4].0, "text");
            let column_text_opt: Option<StrColumn> = columns[4].1.open().unwrap().into();
            assert!(column_text_opt.unwrap().term_ords(0).eq([0].into_iter()));
        }
    }

    #[test]
    fn test_json_fastfield_deep_obj() {
        let json_doc = serde_json::json!(
            {"a": {"a": {"a": {"a": {"a":
            {"a": {"a": {"a": {"a": {"a":
            {"a": {"a": {"a": {"a": {"a":
            {"a": {"a": {"a": {"depth_accepted": 19, "a": {  "depth_truncated": 20}
        }}}}}}}}}}}}}}}}}}});
        let columnar_reader = test_columnar_from_jsons_aux(&[json_doc], false);
        let columns = columnar_reader.list_columns().unwrap();
        assert_eq!(columns.len(), 1);
        assert!(columns[0].0.ends_with("a\u{1}a\u{1}a\u{1}depth_accepted"));
    }

    #[test]
    fn test_json_fastfield_deep_arr() {
        let json_doc = json!(
        {"obj":
        [[[[[,
        [[[[[,
        [[[[[,
        [[18, [19, //< within limits
        [20]]]]]]]]]]]]]]]]]]]});
        let columnar_reader = test_columnar_from_jsons_aux(&[json_doc], false);
        let columns = columnar_reader.list_columns().unwrap();
        assert_eq!(columns.len(), 1);
        assert_eq!(columns[0].0, "obj");
        let dynamic_column = columns[0].1.open().unwrap();
        let col: Option<Column<i64>> = dynamic_column.into();
        let vals: Vec<i64> = col.unwrap().values_for_doc(0).collect();
        assert_eq!(&vals, &[18, 19])
    }

    #[test]
    fn test_json_fast_field_do_not_expand_dots() {
        let json_doc = json!({"field.with.dots": {"child.with.dot": "hello"}});
        let columnar_reader = test_columnar_from_jsons_aux(&[json_doc], false);
        let columns = columnar_reader.list_columns().unwrap();
        assert_eq!(columns.len(), 1);
        assert_eq!(columns[0].0, "field.with.dots\u{1}child.with.dot");
    }

    #[test]
    fn test_json_fast_field_expand_dots() {
        let json_doc = json!({"field.with.dots": {"child.with.dot": "hello"}});
        let columnar_reader = test_columnar_from_jsons_aux(&[json_doc], true);
        let columns = columnar_reader.list_columns().unwrap();
        assert_eq!(columns.len(), 1);
        assert_eq!(
            columns[0].0,
            "field\u{1}with\u{1}dots\u{1}child\u{1}with\u{1}dot"
        );
    }
}
