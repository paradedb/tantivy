use std::ops::BitOr;

use columnar::StrColumnCodec;
use common::JsonPathWriter;
use serde::{Deserialize, Serialize};

use super::json_dynamic::{JsonDynamicMapping, JsonDynamicRule, JsonLeafType, JsonPathPattern};
use super::text_options::{merge_fast_field_options, FastFieldTextOptions};
use crate::json_utils::split_json_path;
use crate::schema::flags::{FastFlag, SchemaFlagList, StoredFlag};
use crate::schema::{IndexRecordOption, TextFieldIndexing, TextOptions, Type};
use crate::TantivyError;

/// Fast-field coverage at one JSON path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonFastField {
    /// The path has no fast field.
    None,
    /// All inferred values are stored.
    All,
    /// Values are mapped to this type before indexing and storage.
    Mapped(Type),
    /// Only inferred strings are stored.
    InferredStrings,
}

impl JsonFastField {
    /// Whether every indexed value at the path is represented in fast fields.
    pub fn covers_all_values(self) -> bool {
        matches!(self, Self::All | Self::Mapped(_))
    }

    pub(crate) fn supports_range_bound(self, bound: Type) -> bool {
        let numeric = |typ| matches!(typ, Type::I64 | Type::U64 | Type::F64);
        match self {
            Self::None => false,
            Self::All => true,
            Self::Mapped(typ) => typ == bound || (numeric(typ) && numeric(bound)),
            Self::InferredStrings => bound == Type::Str,
        }
    }
}

/// The `JsonObjectOptions` make it possible to
/// configure how a json object field should be indexed and stored.
///
/// Invariant: the fast field codec, if any, is always `StrColumnCodec::Dictionary`.
/// It is checked on deserialization (error) and in `From<TextOptions>` (panic).
/// The other constructors and setters only produce the dictionary codec.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "UnvalidatedJsonObjectOptions")]
pub struct JsonObjectOptions {
    stored: bool,
    // If set to some, int, date, f64 and text will be indexed.
    // Text will use the TextFieldIndexing setting for indexing.
    indexing: Option<TextFieldIndexing>,
    // Store all field as fast fields with an optional tokenizer for text.
    #[serde(default)]
    #[serde(with = "super::text_options::fast_field_text_options_serde")]
    fast: Option<FastFieldTextOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "super::text_options::fast_field_text_options_serde")]
    fast_inferred_strings: Option<FastFieldTextOptions>,
    /// tantivy will generate paths to the different nodes of the json object
    /// both in:
    /// - the inverted index (for the terms)
    /// - fast fields (for the column names).
    ///
    /// These json path are encoded by concatenating the list of object keys that
    /// are visited from the root to the leaf.
    ///
    /// By default, if an object key contains a `.`, we keep it as a `.` it as is.
    /// On the search side, users will then have to escape this `.` in the query parser
    /// or when referring to a column name.
    ///
    /// For instance:
    /// `{"root": {"child.with.dot": "hello"}}`
    ///
    /// Can be searched using the following query
    /// `root.child\.with\.dot:hello`
    ///
    /// If `expand_dots_enabled` is set to true, we will treat this `.` in object keys
    /// as json separators. In other words, if set to true, our object will be
    /// processed as if it was
    /// `{"root": {"child": {"with": {"dot": "hello"}}}}`
    /// and it can be search using the following query:
    /// `root.child.with.dot:hello`
    #[serde(default)]
    expand_dots_enabled: bool,
    /// Optional rules forcing the type of json leaves depending on their path.
    /// See [`JsonDynamicMapping`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dynamic: Option<JsonDynamicMapping>,
}

/// Wire format of `JsonObjectOptions`, before validation.
///
/// It must have the same fields and serde attributes as `JsonObjectOptions`.
#[derive(Deserialize)]
struct UnvalidatedJsonObjectOptions {
    stored: bool,
    indexing: Option<TextFieldIndexing>,
    #[serde(default)]
    #[serde(with = "super::text_options::fast_field_text_options_serde")]
    fast: Option<FastFieldTextOptions>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "super::text_options::fast_field_text_options_serde")]
    fast_inferred_strings: Option<FastFieldTextOptions>,
    #[serde(default)]
    expand_dots_enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dynamic: Option<JsonDynamicMapping>,
}

/// Returns an error if the fast field options are not supported for JSON fields.
fn validate_json_fast_field_options(
    fast_field_options: Option<&FastFieldTextOptions>,
) -> crate::Result<()> {
    let Some(fast_field_options) = fast_field_options else {
        return Ok(());
    };
    let codec = fast_field_options.codec;
    if codec != StrColumnCodec::Dictionary {
        return Err(TantivyError::InvalidArgument(format!(
            "the {codec} fast field codec is not supported for JSON fields"
        )));
    }
    Ok(())
}

impl TryFrom<UnvalidatedJsonObjectOptions> for JsonObjectOptions {
    type Error = TantivyError;

    fn try_from(unvalidated: UnvalidatedJsonObjectOptions) -> crate::Result<Self> {
        validate_json_fast_field_options(unvalidated.fast.as_ref())?;
        validate_json_fast_field_options(unvalidated.fast_inferred_strings.as_ref())?;
        Ok(JsonObjectOptions {
            stored: unvalidated.stored,
            indexing: unvalidated.indexing,
            fast: unvalidated.fast,
            fast_inferred_strings: unvalidated.fast_inferred_strings,
            expand_dots_enabled: unvalidated.expand_dots_enabled,
            dynamic: unvalidated.dynamic,
        })
    }
}

impl JsonObjectOptions {
    /// Returns `true` if the json object should be stored.
    #[inline]
    pub fn is_stored(&self) -> bool {
        self.stored
    }

    /// Returns `true` iff the json object should be indexed.
    #[inline]
    pub fn is_indexed(&self) -> bool {
        self.indexing.is_some()
    }

    /// Returns whether any JSON path can be stored as a fast field.
    #[inline]
    pub fn is_fast(&self) -> bool {
        self.fast.is_some()
            || self.fast_inferred_strings.is_some()
            || self
                .dynamic
                .as_ref()
                .is_some_and(|mapping| mapping.rules().iter().any(JsonDynamicRule::is_fast))
    }

    /// Returns whether fast fields are enabled for the entire JSON field.
    pub fn is_fast_for_all_paths(&self) -> bool {
        self.fast.is_some()
    }

    /// Returns whether a dotted JSON path can store any values as a fast field.
    pub fn is_fast_for_path(&self, path: &str) -> bool {
        self.fast_field_for_path(path) != JsonFastField::None
    }

    /// Returns the fast-field coverage for a dotted JSON path.
    pub fn fast_field_for_path(&self, path: &str) -> JsonFastField {
        let mut writer = JsonPathWriter::with_expand_dots(self.expand_dots_enabled);
        if !path.is_empty() {
            for segment in split_json_path(path) {
                writer.push(&segment);
            }
        }
        self.fast_field_for_internal_path(writer.as_str())
    }

    pub(crate) fn fast_field_for_internal_path(&self, path: &str) -> JsonFastField {
        let all_paths_fast = self.is_fast_for_all_paths();
        if let Some(mapping) = &self.dynamic {
            let resolved = mapping.resolve(path);
            if let Some(leaf_type) = mapping.leaf_type(resolved) {
                return if all_paths_fast || mapping.is_fast(resolved) {
                    JsonFastField::Mapped(leaf_type.value_type())
                } else {
                    JsonFastField::None
                };
            }
        }
        if all_paths_fast {
            JsonFastField::All
        } else if self.fast_inferred_strings.is_some() {
            JsonFastField::InferredStrings
        } else {
            JsonFastField::None
        }
    }

    /// Records inferred strings as fast fields, with an optional normalizer.
    #[must_use]
    pub fn set_fast_inferred_strings(mut self, tokenizer: Option<&str>) -> Self {
        self.fast_inferred_strings = Some(FastFieldTextOptions {
            tokenizer: tokenizer.map(str::to_string),
            codec: StrColumnCodec::Dictionary,
        });
        self
    }

    pub(crate) fn has_inferred_string_fast_field(&self) -> bool {
        self.fast_inferred_strings.is_some()
    }

    pub(crate) fn inferred_fast_field_tokenizer_name(&self) -> Option<&str> {
        self.fast_inferred_strings
            .as_ref()
            .or(self.fast.as_ref())
            .and_then(|options| options.tokenizer.as_deref())
    }

    /// Returns the tokenizer used for the fast field, if the json object
    /// is a fast field and a tokenizer was configured for it.
    ///
    /// Returns `None` for a fast field set with the `FAST` flag: its text values are recorded as
    /// is.
    #[inline]
    pub fn get_fast_field_tokenizer_name(&self) -> Option<&str> {
        self.fast
            .as_ref()
            .and_then(|fast_field_options| fast_field_options.tokenizer.as_deref())
    }

    /// Returns `true` iff dots in json keys should be expanded.
    ///
    /// When expand_dots is enabled, json object like
    /// `{"k8s.node.id": 5}` is processed as if it was
    /// `{"k8s": {"node": {"id": 5}}}`.
    /// This option has the merit of allowing users to
    /// write queries  like `k8s.node.id:5`.
    /// On the other, enabling that feature can lead to
    /// ambiguity.
    ///
    /// If disabled, the "." needs to be escaped:
    /// `k8s\.node\.id:5`.
    #[inline]
    pub fn is_expand_dots_enabled(&self) -> bool {
        self.expand_dots_enabled
    }

    /// Sets `expands_dots` to true.
    /// See `is_expand_dots_enabled` for more information.
    pub fn set_expand_dots_enabled(mut self) -> Self {
        self.expand_dots_enabled = true;
        self
    }

    /// Returns the text indexing options.
    ///
    /// If set to `Some` then both int and str values will be indexed.
    /// The inner `TextFieldIndexing` will however, only apply to the str values
    /// in the json object.
    #[inline]
    pub fn get_text_indexing_options(&self) -> Option<&TextFieldIndexing> {
        self.indexing.as_ref()
    }

    /// Returns the text indexing options for an internal JSON path.
    pub fn text_indexing_for_path(&self, path: &str) -> Option<&TextFieldIndexing> {
        self.dynamic
            .as_ref()
            .and_then(|mapping| mapping.resolve_leaf_type(path))
            .and_then(JsonLeafType::text_indexing)
            .or(self.indexing.as_ref())
    }

    pub(crate) fn has_bitmap_postings(&self) -> bool {
        self.indexing
            .as_ref()
            .is_some_and(TextFieldIndexing::bitmap_postings)
            || self.dynamic.as_ref().is_some_and(|mapping| {
                mapping
                    .leaf_types()
                    .filter_map(JsonLeafType::text_indexing)
                    .any(TextFieldIndexing::bitmap_postings)
            })
    }

    /// Sets the field as stored
    #[must_use]
    pub fn set_stored(mut self) -> Self {
        self.stored = true;
        self
    }

    /// Set the field as a fast field.
    ///
    /// Fast fields are designed for random access.
    /// Access time are similar to a random lookup in an array.
    /// Text fast fields will have the term ids stored in the fast field.
    ///
    /// The effective cardinality depends on the tokenizer. The tokenizer can be used to apply
    /// normalization like lower case.
    /// The passed tokenizer_name must be available on the fast field tokenizer manager.
    /// `Index::fast_field_tokenizer`.
    ///
    /// The tokenizer is always looked up, including the raw tokenizer: the analyzer registered
    /// under the raw name may have extra filters. To record text values as is, without any
    /// lookup, use [`JsonObjectOptions::set_fast_no_tokenizer`] or the `FAST` flag instead.
    ///
    /// The original text can be retrieved via
    /// [`TermDictionary::ord_to_term()`](crate::termdict::TermDictionary::ord_to_term)
    /// from the dictionary.
    #[must_use]
    pub fn set_fast(mut self, tokenizer_name: impl ToString) -> Self {
        let fast_options = self.fast.get_or_insert_with(FastFieldTextOptions::default);
        fast_options.tokenizer = Some(tokenizer_name.to_string());
        self
    }

    /// Set the field as a fast field, without any tokenizer.
    ///
    /// Text values are recorded as is. This is the same as the `FAST` flag.
    #[must_use]
    pub fn set_fast_no_tokenizer(mut self) -> Self {
        let fast_options = self.fast.get_or_insert_with(FastFieldTextOptions::default);
        fast_options.tokenizer = None;
        self
    }

    /// Sets the field as indexed, with the specific indexing options.
    #[must_use]
    pub fn set_indexing_options(mut self, indexing: TextFieldIndexing) -> Self {
        self.indexing = Some(indexing);
        self
    }

    /// Adds a rule forcing json leaves matching `pattern` to be indexed (and recorded in fast
    /// fields) as `leaf_type`.
    ///
    /// See [`JsonPathPattern`] for the pattern syntax: patterns match either the leaf name or
    /// the full dotted path, as simple `*` patterns or regular expressions. Rules are evaluated
    /// in order, the first matching rule wins. Values that cannot be coerced to `leaf_type` are
    /// not indexed (they are still stored if the field is stored).
    ///
    /// Rules apply to the inverted index and to fast fields: the json field itself still needs
    /// to be indexed (e.g. `TEXT`) and/or fast for them to have an effect. The query parser
    /// uses the rules to build queries with the right type and tokenizer.
    ///
    /// ```rust
    /// use tantivy::schema::{JsonLeafType, JsonObjectOptions, JsonPathPattern, STORED, TEXT};
    /// let opts = JsonObjectOptions::from(STORED | TEXT)
    ///     .add_dynamic_rule(JsonPathPattern::leaf_match("*_str"), JsonLeafType::text("raw"))
    ///     .add_dynamic_rule(JsonPathPattern::leaf_match("*_date"), JsonLeafType::Date)
    ///     .add_dynamic_rule(JsonPathPattern::path_regex(r"metrics\..*_int"), JsonLeafType::I64)
    ///     .set_dynamic_fallback(JsonLeafType::text("default"));
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `pattern` is an invalid regular expression. See
    /// [`JsonObjectOptions::try_add_dynamic_rule`] for a fallible version.
    #[must_use]
    pub fn add_dynamic_rule(self, pattern: JsonPathPattern, leaf_type: JsonLeafType) -> Self {
        self.try_add_dynamic_rule(pattern, leaf_type)
            .unwrap_or_else(|err| panic!("invalid json dynamic rule pattern: {err}"))
    }

    /// Same as [`JsonObjectOptions::add_dynamic_rule`], but returns an error if `pattern` is an
    /// invalid regular expression.
    pub fn try_add_dynamic_rule(
        mut self,
        pattern: JsonPathPattern,
        leaf_type: JsonLeafType,
    ) -> Result<Self, regex::Error> {
        self.dynamic
            .get_or_insert_with(JsonDynamicMapping::default)
            .add_rule(pattern, leaf_type)?;
        Ok(self)
    }

    /// Sets the type used for json leaves that do not match any dynamic rule.
    ///
    /// Without a fallback, the type of these leaves is inferred from their value.
    #[must_use]
    pub fn set_dynamic_fallback(mut self, leaf_type: JsonLeafType) -> Self {
        self.dynamic
            .get_or_insert_with(JsonDynamicMapping::default)
            .set_fallback(Some(leaf_type));
        self
    }

    /// Sets the whole dynamic mapping.
    #[must_use]
    pub fn set_dynamic_mapping(mut self, mapping: JsonDynamicMapping) -> Self {
        self.dynamic = Some(mapping);
        self
    }

    /// Returns the dynamic mapping, if any.
    #[inline]
    pub fn get_dynamic_mapping(&self) -> Option<&JsonDynamicMapping> {
        self.dynamic.as_ref()
    }

    /// Returns the index record option of the postings of this field: the max over the field
    /// indexing options and the text dynamic rules.
    ///
    /// Returns `None` if the field is not indexed.
    pub(crate) fn max_index_record_option(&self) -> Option<IndexRecordOption> {
        let field_option = self.indexing.as_ref()?.index_option();
        let rules_option = self
            .dynamic
            .as_ref()
            .and_then(|mapping| mapping.max_text_index_option());
        Some(rules_option.map_or(field_option, |rules_option| field_option.max(rules_option)))
    }
}

impl From<StoredFlag> for JsonObjectOptions {
    fn from(_stored_flag: StoredFlag) -> Self {
        JsonObjectOptions {
            stored: true,
            indexing: None,
            fast: None,
            fast_inferred_strings: None,
            expand_dots_enabled: false,
            dynamic: None,
        }
    }
}

impl From<FastFlag> for JsonObjectOptions {
    fn from(_fast_flag: FastFlag) -> Self {
        JsonObjectOptions {
            stored: false,
            indexing: None,
            fast: Some(FastFieldTextOptions::default()),
            fast_inferred_strings: None,
            expand_dots_enabled: false,
            dynamic: None,
        }
    }
}

impl From<()> for JsonObjectOptions {
    fn from(_: ()) -> Self {
        Self::default()
    }
}

impl<T: Into<JsonObjectOptions>> BitOr<T> for JsonObjectOptions {
    type Output = JsonObjectOptions;

    fn bitor(self, other: T) -> Self {
        let other: JsonObjectOptions = other.into();
        JsonObjectOptions {
            indexing: self.indexing.or(other.indexing),
            stored: self.stored | other.stored,
            fast: merge_fast_field_options(self.fast, other.fast),
            fast_inferred_strings: merge_fast_field_options(
                self.fast_inferred_strings,
                other.fast_inferred_strings,
            ),
            expand_dots_enabled: self.expand_dots_enabled | other.expand_dots_enabled,
            dynamic: self.dynamic.or(other.dynamic),
        }
    }
}

impl<Head, Tail> From<SchemaFlagList<Head, Tail>> for JsonObjectOptions
where
    Head: Clone,
    Tail: Clone,
    Self: BitOr<Output = Self> + From<Head> + From<Tail>,
{
    fn from(head_tail: SchemaFlagList<Head, Tail>) -> Self {
        Self::from(head_tail.head) | Self::from(head_tail.tail)
    }
}

/// # Panics
///
/// Panics if the text options use a fast field codec other than the dictionary codec, as it is
/// not supported for JSON fields.
impl From<TextOptions> for JsonObjectOptions {
    fn from(text_options: TextOptions) -> Self {
        if let Err(error) = validate_json_fast_field_options(text_options.fast.as_ref()) {
            panic!("{error}");
        }
        JsonObjectOptions {
            stored: text_options.is_stored(),
            indexing: text_options.get_indexing_options().cloned(),
            fast: text_options.fast,
            fast_inferred_strings: None,
            expand_dots_enabled: false,
            dynamic: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{FAST, STORED, TEXT};

    #[test]
    fn test_json_options() {
        {
            let json_options: JsonObjectOptions = (STORED | TEXT).into();
            assert!(json_options.is_stored());
            assert!(json_options.is_indexed());
            assert!(!json_options.is_fast());
        }
        {
            let json_options: JsonObjectOptions = TEXT.into();
            assert!(!json_options.is_stored());
            assert!(json_options.is_indexed());
            assert!(!json_options.is_fast());
        }
        {
            let json_options: JsonObjectOptions = STORED.into();
            assert!(json_options.is_stored());
            assert!(!json_options.is_indexed());
            assert!(!json_options.is_fast());
        }
        {
            let json_options: JsonObjectOptions = FAST.into();
            assert!(!json_options.is_stored());
            assert!(!json_options.is_indexed());
            assert!(json_options.is_fast());
        }
        {
            let json_options: JsonObjectOptions = (FAST | STORED).into();
            assert!(json_options.is_stored());
            assert!(!json_options.is_indexed());
            assert!(json_options.is_fast());
        }
    }

    #[test]
    fn test_fast_serde() {
        let disabled: JsonObjectOptions =
            serde_json::from_str(r#"{ "stored": false, "indexing": null, "fast": false }"#)
                .unwrap();
        assert!(!disabled.is_fast());

        let enabled: JsonObjectOptions =
            serde_json::from_str(r#"{ "stored": false, "indexing": null, "fast": true }"#).unwrap();
        assert!(enabled.is_fast());
        assert_eq!(enabled.fast.as_ref().unwrap().tokenizer, None);
        assert_eq!(
            serde_json::to_value(enabled).unwrap()["fast"],
            serde_json::json!(true)
        );
    }

    #[test]
    fn test_set_fast_no_tokenizer() {
        let options = JsonObjectOptions::default().set_fast_no_tokenizer();
        assert!(options.is_fast());
        assert_eq!(options.get_fast_field_tokenizer_name(), None);
        let fast_flag_options: JsonObjectOptions = FAST.into();
        assert_eq!(options.fast, fast_flag_options.fast);
        assert_eq!(
            serde_json::to_value(options).unwrap()["fast"],
            serde_json::json!(true)
        );
    }

    #[test]
    fn test_non_dictionary_codec_rejected_on_deserialization() {
        for codec in [
            StrColumnCodec::Plain,
            StrColumnCodec::Auto {
                min_values_per_term: 4,
            },
        ] {
            let result: Result<JsonObjectOptions, _> = serde_json::from_value(serde_json::json!({
                "stored": false,
                "indexing": null,
                "fast": { "codec": codec }
            }));
            let error = result.expect_err("the codec should be rejected for JSON fields");
            assert!(
                error
                    .to_string()
                    .contains(&format!("the {codec} fast field codec is not supported")),
                "unexpected error: {error}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "not supported for JSON fields")]
    fn test_plain_codec_text_options_panics() {
        let plain_text_options = TextOptions::default().set_fast_codec(StrColumnCodec::Plain);
        let _json_options: JsonObjectOptions = plain_text_options.into();
    }
}
