//! Typed JSON paths.
//!
//! A [`JsonDynamicMapping`] attached to a json field (see
//! [`JsonObjectOptions::add_dynamic_rule`](crate::schema::JsonObjectOptions::add_dynamic_rule))
//! makes it possible to force the type (and the tokenizer for text) of the leaves of a json
//! object, depending on their path.
//!
//! Rules are expressed as globs over the full dotted json path (e.g. `*_date`, `user.*.id`).
//! `*` matches any sequence of characters, including `.`. The first matching rule wins.
//! Leaves that do not match any rule use the fallback type, or, if no fallback is configured,
//! the default json behavior (the type is inferred from the value).
//!
//! Values that cannot be coerced into their target type are not indexed (they are still stored
//! if the field is stored).

use std::fmt;

use common::json_path_writer::JSON_PATH_SEGMENT_SEP;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::schema::{IndexRecordOption, TextFieldIndexing, Type};

/// Type a json leaf should be indexed as.
///
/// Variants (and their serialized names) mirror [`FieldType`](crate::schema::FieldType).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum JsonLeafType {
    /// String, indexed with the given indexing options (tokenizer, record option).
    #[serde(rename = "text")]
    Str {
        /// Indexing options for the inverted index.
        #[serde(default)]
        indexing: TextFieldIndexing,
        /// Tokenizer used for the fast field (if the json field is fast).
        /// If `None`, the json field fast field tokenizer is used.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fast_tokenizer: Option<String>,
    },
    /// Unsigned 64-bits integer.
    U64,
    /// Signed 64-bits integer.
    I64,
    /// 64-bits float.
    F64,
    /// Bool.
    Bool,
    /// Date (RFC3339 strings are parsed).
    Date,
}

impl JsonLeafType {
    /// Text leaf, indexed with the given tokenizer, with frequencies and positions.
    pub fn text(tokenizer: &str) -> JsonLeafType {
        JsonLeafType::Str {
            indexing: TextFieldIndexing::default()
                .set_tokenizer(tokenizer)
                .set_index_option(IndexRecordOption::WithFreqsAndPositions),
            fast_tokenizer: None,
        }
    }

    /// Text leaf with explicit indexing options.
    pub fn text_with_indexing(indexing: TextFieldIndexing) -> JsonLeafType {
        JsonLeafType::Str {
            indexing,
            fast_tokenizer: None,
        }
    }

    /// Returns the value type associated with this leaf type.
    pub fn value_type(&self) -> Type {
        match self {
            JsonLeafType::Str { .. } => Type::Str,
            JsonLeafType::U64 => Type::U64,
            JsonLeafType::I64 => Type::I64,
            JsonLeafType::F64 => Type::F64,
            JsonLeafType::Bool => Type::Bool,
            JsonLeafType::Date => Type::Date,
        }
    }

    /// Returns the text indexing options if this is a str leaf type.
    pub fn text_indexing(&self) -> Option<&TextFieldIndexing> {
        match self {
            JsonLeafType::Str { indexing, .. } => Some(indexing),
            _ => None,
        }
    }
}

/// A glob over a json path.
///
/// `*` matches any sequence of characters (including path separators),
/// `.` matches a path separator (or a literal dot in a key).
#[derive(Clone)]
pub struct JsonPathGlob {
    glob: String,
    regex: regex::Regex,
}

impl JsonPathGlob {
    /// Compiles a glob.
    pub fn new(glob: &str) -> JsonPathGlob {
        let sep = regex::escape(&(JSON_PATH_SEGMENT_SEP as char).to_string());
        let mut pattern = String::from("(?s)^");
        let mut literal = String::new();
        let flush = |literal: &mut String, pattern: &mut String| {
            pattern.push_str(&regex::escape(literal));
            literal.clear();
        };
        for ch in glob.chars() {
            match ch {
                '*' => {
                    flush(&mut literal, &mut pattern);
                    pattern.push_str(".*");
                }
                '.' => {
                    flush(&mut literal, &mut pattern);
                    pattern.push_str(&format!("(?:{sep}|\\.)"));
                }
                _ => literal.push(ch),
            }
        }
        flush(&mut literal, &mut pattern);
        pattern.push('$');
        let regex = regex::Regex::new(&pattern).expect("escaped glob should be a valid regex");
        JsonPathGlob {
            glob: glob.to_string(),
            regex,
        }
    }

    /// The glob source.
    pub fn as_str(&self) -> &str {
        &self.glob
    }

    /// Returns true if the internal json path (segments separated by
    /// `JSON_PATH_SEGMENT_SEP`) matches the glob.
    pub fn is_match(&self, internal_json_path: &str) -> bool {
        self.regex.is_match(internal_json_path)
    }
}

impl PartialEq for JsonPathGlob {
    fn eq(&self, other: &Self) -> bool {
        self.glob == other.glob
    }
}

impl fmt::Debug for JsonPathGlob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JsonPathGlob({:?})", self.glob)
    }
}

impl Serialize for JsonPathGlob {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.glob)
    }
}

impl<'de> Deserialize<'de> for JsonPathGlob {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let glob = String::deserialize(deserializer)?;
        Ok(JsonPathGlob::new(&glob))
    }
}

/// A rule mapping json paths matching a glob to a leaf type.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JsonDynamicRule {
    /// Glob over the dotted json path.
    pub path: JsonPathGlob,
    /// Type used for matching leaves.
    #[serde(flatten)]
    pub leaf_type: JsonLeafType,
}

/// Result of resolving a json path against a [`JsonDynamicMapping`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedLeaf {
    /// The path matched the rule with this index.
    Rule(usize),
    /// The path did not match any rule, and the fallback type applies.
    Fallback,
    /// The path did not match any rule and no fallback is configured: the type is inferred
    /// from the value, as for regular json fields.
    Inferred,
}

/// Set of rules defining the type of json leaves depending on their path.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JsonDynamicMapping {
    #[serde(default)]
    rules: Vec<JsonDynamicRule>,
    /// Type used for leaves not matching any rule. If `None`, the type is inferred.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fallback: Option<JsonLeafType>,
}

impl JsonDynamicMapping {
    /// Appends a rule. Rules are evaluated in order.
    pub fn add_rule(&mut self, glob: &str, leaf_type: JsonLeafType) {
        self.rules.push(JsonDynamicRule {
            path: JsonPathGlob::new(glob),
            leaf_type,
        });
    }

    /// Sets the fallback type.
    pub fn set_fallback(&mut self, leaf_type: Option<JsonLeafType>) {
        self.fallback = leaf_type;
    }

    /// The rules.
    pub fn rules(&self) -> &[JsonDynamicRule] {
        &self.rules
    }

    /// The fallback type.
    pub fn fallback(&self) -> Option<&JsonLeafType> {
        self.fallback.as_ref()
    }

    /// Resolves an internal json path (segments separated by `JSON_PATH_SEGMENT_SEP`).
    pub fn resolve(&self, internal_json_path: &str) -> ResolvedLeaf {
        if let Some(idx) = self
            .rules
            .iter()
            .position(|rule| rule.path.is_match(internal_json_path))
        {
            return ResolvedLeaf::Rule(idx);
        }
        if self.fallback.is_some() {
            ResolvedLeaf::Fallback
        } else {
            ResolvedLeaf::Inferred
        }
    }

    /// Returns the leaf type for a resolved leaf. `None` means inferred.
    pub fn leaf_type(&self, resolved: ResolvedLeaf) -> Option<&JsonLeafType> {
        match resolved {
            ResolvedLeaf::Rule(idx) => Some(&self.rules[idx].leaf_type),
            ResolvedLeaf::Fallback => self.fallback.as_ref(),
            ResolvedLeaf::Inferred => None,
        }
    }

    /// Resolves an internal json path directly to its leaf type. `None` means inferred.
    pub fn resolve_leaf_type(&self, internal_json_path: &str) -> Option<&JsonLeafType> {
        self.leaf_type(self.resolve(internal_json_path))
    }

    /// Iterates over all the leaf types (rules, then fallback).
    pub fn leaf_types(&self) -> impl Iterator<Item = &JsonLeafType> {
        self.rules
            .iter()
            .map(|rule| &rule.leaf_type)
            .chain(self.fallback.iter())
    }

    /// Maximum index record option over the text leaf types.
    pub(crate) fn max_text_index_option(&self) -> Option<IndexRecordOption> {
        self.leaf_types()
            .filter_map(|leaf_type| leaf_type.text_indexing())
            .map(|indexing| indexing.index_option())
            .max()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn internal(path: &str) -> String {
        path.replace('.', &(JSON_PATH_SEGMENT_SEP as char).to_string())
    }

    #[test]
    fn test_glob_matching() {
        let glob = JsonPathGlob::new("*_str");
        assert!(glob.is_match("my_value_str"));
        assert!(glob.is_match(&internal("a.b.my_value_str")));
        assert!(!glob.is_match("my_value_str2"));
        assert!(!glob.is_match("my_value_int"));

        let glob = JsonPathGlob::new("user.*.id");
        assert!(glob.is_match(&internal("user.a.id")));
        assert!(glob.is_match(&internal("user.a.b.id")));
        // literal dot in key (expand dots disabled)
        assert!(glob.is_match("user.a.id"));
        assert!(!glob.is_match(&internal("user.id")));

        // regex special chars are escaped
        let glob = JsonPathGlob::new("a+b(c)");
        assert!(glob.is_match("a+b(c)"));
        assert!(!glob.is_match("aab(c)"));
    }

    #[test]
    fn test_first_match_wins_and_fallback() {
        let mut mapping = JsonDynamicMapping::default();
        mapping.add_rule("*_int", JsonLeafType::I64);
        mapping.add_rule("special_*", JsonLeafType::Date);
        assert_eq!(mapping.resolve("special_int"), ResolvedLeaf::Rule(0));
        assert_eq!(mapping.resolve("special_x"), ResolvedLeaf::Rule(1));
        assert_eq!(mapping.resolve("other"), ResolvedLeaf::Inferred);
        mapping.set_fallback(Some(JsonLeafType::text("raw")));
        assert_eq!(mapping.resolve("other"), ResolvedLeaf::Fallback);
        assert_eq!(
            mapping.resolve_leaf_type("other"),
            Some(&JsonLeafType::text("raw"))
        );
    }

    #[test]
    fn test_serde_round_trip() {
        let mut mapping = JsonDynamicMapping::default();
        mapping.add_rule("*_str", JsonLeafType::text("raw"));
        mapping.add_rule("*_date", JsonLeafType::Date);
        mapping.set_fallback(Some(JsonLeafType::I64));
        let json = serde_json::to_value(&mapping).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "rules": [
                    {"path": "*_str", "type": "text", "indexing": {"record": "position", "fieldnorms": true, "tokenizer": "raw"}},
                    {"path": "*_date", "type": "date"},
                ],
                "fallback": {"type": "i64"}
            })
        );
        let deser: JsonDynamicMapping = serde_json::from_value(json).unwrap();
        assert_eq!(deser, mapping);
        assert_eq!(deser.resolve("x_date"), ResolvedLeaf::Rule(1));
    }
}
