//! Typed JSON paths.
//!
//! A [`JsonDynamicMapping`] attached to a json field (see
//! [`JsonObjectOptions::add_dynamic_rule`](crate::schema::JsonObjectOptions::add_dynamic_rule))
//! makes it possible to force the type (and the tokenizer for text) of the leaves of a json
//! object, depending on their path.
//!
//! Rules select leaves with a [`JsonPathPattern`]: a simple `*` pattern or a regular expression,
//! over either the leaf name (e.g. `*_date`) or the full dotted path (e.g. `user.*.id`), as in
//! Elasticsearch dynamic templates. The first matching rule wins.
//! Leaves that do not match any rule use the fallback type, or, if no fallback is configured,
//! the default json behavior (the type is inferred from the value).
//!
//! Values that cannot be coerced into their target type are not indexed (they are still stored
//! if the field is stored).

use common::json_path_writer::JSON_PATH_SEGMENT_SEP;
use serde::{Deserialize, Serialize};

use super::text_options::is_false;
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

/// Pattern selecting the json leaves a [`JsonDynamicRule`] applies to.
///
/// Mirrors Elasticsearch dynamic templates:
/// - `Leaf*` variants match the leaf name only (the last key of the path), like `match`.
/// - `Path*` variants match the full dotted path (e.g. `user.address.city`), like `path_match`.
/// - `*Match` variants are simple patterns: `*` matches any sequence of characters (including `.`
///   for path patterns), everything else is literal.
/// - `*Regex` variants are regular expressions, which must match the whole leaf name / path (they
///   are implicitly anchored), like `match_pattern: regex`.
///
/// Since object keys may contain literal dots (when `expand_dots` is disabled), path patterns
/// do not distinguish a `.` within a key from a path separator.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonPathPattern {
    /// Simple pattern over the full dotted path, e.g. `user.*.id`.
    PathMatch(String),
    /// Regular expression over the full dotted path, e.g. `user\.[a-z]+\.id`.
    PathRegex(String),
    /// Simple pattern over the leaf name, e.g. `*_id`.
    LeafMatch(String),
    /// Regular expression over the leaf name, e.g. `.*_(id|key)`.
    LeafRegex(String),
}

impl JsonPathPattern {
    /// Simple pattern over the full dotted path.
    pub fn path_match(pattern: &str) -> JsonPathPattern {
        JsonPathPattern::PathMatch(pattern.to_string())
    }

    /// Regular expression over the full dotted path.
    pub fn path_regex(regex: &str) -> JsonPathPattern {
        JsonPathPattern::PathRegex(regex.to_string())
    }

    /// Simple pattern over the leaf name.
    pub fn leaf_match(pattern: &str) -> JsonPathPattern {
        JsonPathPattern::LeafMatch(pattern.to_string())
    }

    /// Regular expression over the leaf name.
    pub fn leaf_regex(regex: &str) -> JsonPathPattern {
        JsonPathPattern::LeafRegex(regex.to_string())
    }

    /// The pattern source.
    pub fn as_str(&self) -> &str {
        match self {
            JsonPathPattern::PathMatch(pattern)
            | JsonPathPattern::PathRegex(pattern)
            | JsonPathPattern::LeafMatch(pattern)
            | JsonPathPattern::LeafRegex(pattern) => pattern,
        }
    }

    fn compile(&self) -> Result<CompiledPattern, regex::Error> {
        let sep = JSON_PATH_SEGMENT_SEP as char;
        let (regex, target) = match self {
            JsonPathPattern::PathMatch(pattern) => {
                // `.` matches a path separator or a literal dot in a key.
                let dot = format!("(?:{}|\\.)", regex::escape(&sep.to_string()));
                (
                    simple_pattern_to_regex(pattern, Some(&dot)),
                    MatchTarget::InternalPath,
                )
            }
            JsonPathPattern::LeafMatch(pattern) => {
                (simple_pattern_to_regex(pattern, None), MatchTarget::Leaf)
            }
            JsonPathPattern::PathRegex(regex) => (anchored(regex), MatchTarget::DottedPath),
            JsonPathPattern::LeafRegex(regex) => (anchored(regex), MatchTarget::Leaf),
        };
        Ok(CompiledPattern {
            regex: regex::Regex::new(&regex)?,
            target,
        })
    }
}

fn anchored(regex: &str) -> String {
    format!("^(?:{regex})$")
}

/// Converts a simple pattern (`*` wildcards) to an anchored regex. If `dot` is set, `.` is
/// replaced by it.
fn simple_pattern_to_regex(pattern: &str, dot: Option<&str>) -> String {
    let mut regex = String::from("(?s)^");
    let mut literal = String::new();
    for ch in pattern.chars() {
        let replacement = match (ch, dot) {
            ('*', _) => ".*",
            ('.', Some(dot)) => dot,
            _ => {
                literal.push(ch);
                continue;
            }
        };
        regex.push_str(&regex::escape(&literal));
        literal.clear();
        regex.push_str(replacement);
    }
    regex.push_str(&regex::escape(&literal));
    regex.push('$');
    regex
}

/// What a compiled pattern is matched against.
#[derive(Clone, Copy, Debug)]
enum MatchTarget {
    /// The internal path, segments separated by `JSON_PATH_SEGMENT_SEP`.
    InternalPath,
    /// The path with segments separated by `.`.
    DottedPath,
    /// The last segment of the path.
    Leaf,
}

#[derive(Clone, Debug)]
struct CompiledPattern {
    regex: regex::Regex,
    target: MatchTarget,
}

impl CompiledPattern {
    fn is_match(&self, internal_json_path: &str) -> bool {
        let sep = JSON_PATH_SEGMENT_SEP as char;
        match self.target {
            MatchTarget::InternalPath => self.regex.is_match(internal_json_path),
            MatchTarget::DottedPath => {
                if internal_json_path.contains(sep) {
                    self.regex.is_match(&internal_json_path.replace(sep, "."))
                } else {
                    self.regex.is_match(internal_json_path)
                }
            }
            MatchTarget::Leaf => {
                let leaf = internal_json_path.rsplit(sep).next().unwrap_or("");
                self.regex.is_match(leaf)
            }
        }
    }
}

/// A rule mapping json leaves matching a [`JsonPathPattern`] to a leaf type.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "JsonDynamicRuleRepr", into = "JsonDynamicRuleRepr")]
pub struct JsonDynamicRule {
    pattern: JsonPathPattern,
    leaf_type: JsonLeafType,
    compiled: CompiledPattern,
    fast: bool,
}

#[derive(Serialize, Deserialize)]
struct JsonDynamicRuleRepr {
    #[serde(flatten)]
    pattern: JsonPathPattern,
    #[serde(flatten)]
    leaf_type: JsonLeafType,
    #[serde(default, skip_serializing_if = "is_false")]
    fast: bool,
}

impl TryFrom<JsonDynamicRuleRepr> for JsonDynamicRule {
    type Error = regex::Error;

    fn try_from(repr: JsonDynamicRuleRepr) -> Result<Self, Self::Error> {
        let mut rule = JsonDynamicRule::new(repr.pattern, repr.leaf_type)?;
        rule.fast = repr.fast;
        Ok(rule)
    }
}

impl From<JsonDynamicRule> for JsonDynamicRuleRepr {
    fn from(rule: JsonDynamicRule) -> Self {
        JsonDynamicRuleRepr {
            pattern: rule.pattern,
            leaf_type: rule.leaf_type,
            fast: rule.fast,
        }
    }
}

impl PartialEq for JsonDynamicRule {
    fn eq(&self, other: &Self) -> bool {
        self.pattern == other.pattern
            && self.leaf_type == other.leaf_type
            && self.fast == other.fast
    }
}

impl JsonDynamicRule {
    /// Creates a rule. Fails if the pattern is an invalid regular expression.
    pub fn new(
        pattern: JsonPathPattern,
        leaf_type: JsonLeafType,
    ) -> Result<JsonDynamicRule, regex::Error> {
        let compiled = pattern.compile()?;
        Ok(JsonDynamicRule {
            pattern,
            leaf_type,
            compiled,
            fast: false,
        })
    }

    /// Enables fast fields for this rule, even when the whole JSON field is not fast.
    #[must_use]
    pub fn set_fast(mut self) -> Self {
        self.fast = true;
        self
    }

    /// Whether this rule independently enables fast fields.
    pub fn is_fast(&self) -> bool {
        self.fast
    }

    /// The pattern selecting the leaves this rule applies to.
    pub fn pattern(&self) -> &JsonPathPattern {
        &self.pattern
    }

    /// Type used for matching leaves.
    pub fn leaf_type(&self) -> &JsonLeafType {
        &self.leaf_type
    }

    /// Returns true if the internal json path (segments separated by
    /// `JSON_PATH_SEGMENT_SEP`) matches the rule pattern.
    pub fn is_match(&self, internal_json_path: &str) -> bool {
        self.compiled.is_match(internal_json_path)
    }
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
    ///
    /// Fails if the pattern is an invalid regular expression.
    pub fn add_rule(
        &mut self,
        pattern: JsonPathPattern,
        leaf_type: JsonLeafType,
    ) -> Result<(), regex::Error> {
        self.push_rule(JsonDynamicRule::new(pattern, leaf_type)?);
        Ok(())
    }

    /// Appends a compiled rule to the mapping.
    pub fn push_rule(&mut self, rule: JsonDynamicRule) {
        self.rules.push(rule);
    }

    pub(crate) fn is_fast(&self, resolved: ResolvedLeaf) -> bool {
        matches!(resolved, ResolvedLeaf::Rule(idx) if self.rules[idx].is_fast())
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
            .position(|rule| rule.is_match(internal_json_path))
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

    fn make_rule(pattern: JsonPathPattern) -> JsonDynamicRule {
        JsonDynamicRule::new(pattern, JsonLeafType::I64).unwrap()
    }

    #[test]
    fn test_path_match() {
        let rule = make_rule(JsonPathPattern::path_match("*_str"));
        assert!(rule.is_match("my_value_str"));
        assert!(rule.is_match(&internal("a.b.my_value_str")));
        assert!(!rule.is_match("my_value_str2"));
        assert!(!rule.is_match("my_value_int"));

        let rule = make_rule(JsonPathPattern::path_match("user.*.id"));
        assert!(rule.is_match(&internal("user.a.id")));
        assert!(rule.is_match(&internal("user.a.b.id")));
        // literal dot in key (expand dots disabled)
        assert!(rule.is_match("user.a.id"));
        assert!(!rule.is_match(&internal("user.id")));

        // the path is anchored at the root
        let rule = make_rule(JsonPathPattern::path_match("id"));
        assert!(rule.is_match("id"));
        assert!(!rule.is_match(&internal("user.id")));

        // regex special chars are escaped
        let rule = make_rule(JsonPathPattern::path_match("a+b(c)"));
        assert!(rule.is_match("a+b(c)"));
        assert!(!rule.is_match("aab(c)"));
    }

    #[test]
    fn test_leaf_match() {
        let rule = make_rule(JsonPathPattern::leaf_match("id"));
        assert!(rule.is_match("id"));
        assert!(rule.is_match(&internal("user.id")));
        assert!(rule.is_match(&internal("a.b.id")));
        assert!(!rule.is_match(&internal("id.x")));

        let rule = make_rule(JsonPathPattern::leaf_match("*_str"));
        assert!(rule.is_match(&internal("a.b.my_value_str")));
        assert!(!rule.is_match(&internal("a_str.b")));

        // `.` is literal: it only matches a dot within a key
        let rule = make_rule(JsonPathPattern::leaf_match("a.b"));
        assert!(rule.is_match("a.b"));
        assert!(rule.is_match(&format!("x{}a.b", JSON_PATH_SEGMENT_SEP as char)));
        assert!(!rule.is_match(&internal("a.b")));
        assert!(!rule.is_match("axb"));
    }

    #[test]
    fn test_path_regex() {
        let rule = make_rule(JsonPathPattern::path_regex(r"user\.[a-z]+\.id"));
        assert!(rule.is_match(&internal("user.a.id")));
        // anchored
        assert!(!rule.is_match(&internal("xuser.a.id")));
        assert!(!rule.is_match(&internal("user.a.id2")));
        assert!(!rule.is_match(&internal("user.a.b.id")));
        // alternation is anchored as a whole
        let rule = make_rule(JsonPathPattern::path_regex("a|b"));
        assert!(rule.is_match("a"));
        assert!(!rule.is_match("ab"));
    }

    #[test]
    fn test_leaf_regex() {
        let rule = make_rule(JsonPathPattern::leaf_regex(".*_(id|key)"));
        assert!(rule.is_match(&internal("a.user_id")));
        assert!(rule.is_match("api_key"));
        assert!(!rule.is_match(&internal("user_id.x")));
        assert!(!rule.is_match("user_ids"));
    }

    #[test]
    fn test_invalid_regex() {
        assert!(JsonDynamicRule::new(JsonPathPattern::leaf_regex("("), JsonLeafType::I64).is_err());
        let mut mapping = JsonDynamicMapping::default();
        assert!(mapping
            .add_rule(JsonPathPattern::path_regex("a["), JsonLeafType::I64)
            .is_err());
        let res: Result<JsonDynamicMapping, _> = serde_json::from_value(
            serde_json::json!({"rules": [{"leaf_regex": "(", "type": "i64"}]}),
        );
        assert!(res.is_err());
    }

    #[test]
    fn test_first_match_wins_and_fallback() {
        let mut mapping = JsonDynamicMapping::default();
        mapping
            .add_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
            .unwrap();
        mapping
            .add_rule(JsonPathPattern::leaf_match("special_*"), JsonLeafType::Date)
            .unwrap();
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
        mapping
            .add_rule(
                JsonPathPattern::leaf_match("*_str"),
                JsonLeafType::text("raw"),
            )
            .unwrap();
        mapping
            .add_rule(JsonPathPattern::path_match("*_date"), JsonLeafType::Date)
            .unwrap();
        mapping
            .add_rule(JsonPathPattern::leaf_regex(".*_id"), JsonLeafType::U64)
            .unwrap();
        mapping
            .add_rule(JsonPathPattern::path_regex(r"a\.b"), JsonLeafType::Bool)
            .unwrap();
        mapping.set_fallback(Some(JsonLeafType::I64));
        let json = serde_json::to_value(&mapping).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "rules": [
                    {"leaf_match": "*_str", "type": "text", "indexing": {"record": "position", "fieldnorms": true, "tokenizer": "raw"}},
                    {"path_match": "*_date", "type": "date"},
                    {"leaf_regex": ".*_id", "type": "u64"},
                    {"path_regex": "a\\.b", "type": "bool"},
                ],
                "fallback": {"type": "i64"}
            })
        );
        let deser: JsonDynamicMapping = serde_json::from_value(json).unwrap();
        assert_eq!(deser, mapping);
        assert_eq!(deser.resolve("x_date"), ResolvedLeaf::Rule(1));
        assert_eq!(deser.resolve(&internal("x.user_id")), ResolvedLeaf::Rule(2));
        assert_eq!(deser.resolve(&internal("a.b")), ResolvedLeaf::Rule(3));
    }
}
