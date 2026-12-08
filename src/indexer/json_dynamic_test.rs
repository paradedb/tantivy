#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::aggregation::agg_req::{validate_aggregation_fields_exist, Aggregations};
    use crate::aggregation::{AggContextParams, AggregationCollector};
    use crate::collector::Count;
    use crate::indexer::NoMergePolicy;
    use crate::query::{AllQuery, ExistsQuery, QueryParser, SynonymQuery};
    use crate::schema::{
        JsonDynamicMapping, JsonDynamicRule, JsonLeafType, JsonObjectOptions, JsonPathPattern,
        OwnedValue, Schema, Value, FAST, STORED, TEXT,
    };
    use crate::tokenizer::{LowerCaser, RawTokenizer, TextAnalyzer};
    use crate::{DateTime, Index, IndexWriter, Searcher, TantivyDocument, TantivyError, Term};

    #[test]
    fn test_selective_json_queries_validate_fast_fields() -> crate::Result<()> {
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
        let options = JsonObjectOptions::from(TEXT)
            .set_dynamic_mapping(mapping)
            .set_fast_inferred_strings(Some("fold_case"));
        let mut builder = Schema::builder();
        let field = builder.add_json_field("attrs", options);
        let schema = builder.build();
        let index = Index::create_in_ram(schema.clone());
        index.fast_field_tokenizer().register(
            "fold_case",
            TextAnalyzer::builder(RawTokenizer::default())
                .filter(LowerCaser)
                .build(),
        );
        let mut writer = index.writer_for_tests()?;
        writer.add_document(TantivyDocument::parse_json(
            &schema,
            r#"{"attrs":{"count":7,"price":42,"body":"hello","label":"Apple"}}"#,
        )?)?;
        writer.commit()?;
        let searcher = index.reader()?.searcher();
        let parser = QueryParser::for_index(&index, vec![field]);
        for query in [
            "attrs.count:*",
            "attrs.count:[1 TO 10]",
            "attrs.label:[Apple TO Apple]",
        ] {
            assert_eq!(searcher.search(&*parser.parse_query(query)?, &Count)?, 1);
        }
        for query in [
            "attrs.body:*",
            "attrs.label:*",
            "attrs:*",
            "attrs.price:[40 TO 50]",
        ] {
            assert!(parser.parse_query(query).is_err(), "{query}");
        }
        assert!(searcher
            .search(&ExistsQuery::new("attrs.count".to_string(), true), &Count)
            .is_err());
        for (path, actual) in [("attrs.price", "str"), ("attrs.body", "no columnar type")] {
            let aggs: Aggregations =
                serde_json::from_value(json!({ "avg": { "avg": { "field": path } } }))?;
            let expected_error = TantivyError::SchemaError(format!(
                "Aggregation on JSON path '{path}' expected one of [f64, u64, i64, datetime], got \
                 {actual}"
            ))
            .to_string();
            let error = validate_aggregation_fields_exist(&aggs, &searcher.segment_readers()[0])
                .unwrap_err();
            assert_eq!(error.to_string(), expected_error);
            let collector = AggregationCollector::from_aggs(aggs, AggContextParams::default());
            let error = searcher.search(&AllQuery, &collector).unwrap_err();
            assert_eq!(error.to_string(), expected_error);
        }
        Ok(())
    }

    #[test]
    #[should_panic(expected = "same field and JSON path")]
    fn test_json_synonyms_reject_mixed_paths() {
        let mut schema = Schema::builder();
        let field = schema.add_json_field("attrs", TEXT);
        let mut left = Term::from_field_json_path(field, "title", false);
        left.append_type_and_str("first");
        let mut right = Term::from_field_json_path(field, "body", false);
        right.append_type_and_str("second");
        SynonymQuery::new(vec![left, right]);
    }

    const DOCS: [&str; 3] = [
        r#"{"attributes": {
            "my_value_str": "Hello World",
            "my_value_date": "2024-01-02T00:00:00Z",
            "my_value_int": "123",
            "other": "Foo Bar",
            "nested": {"deep_int": 7}
        }}"#,
        r#"{"attributes": {"my_value_int": "abc", "my_value_str": "hello"}}"#,
        r#"{"attributes": {"my_value_int": 150.0, "other": "baz", "my_value_date": "not a date"}}"#,
    ];

    fn json_options() -> JsonObjectOptions {
        JsonObjectOptions::from(STORED | TEXT | FAST)
            .add_dynamic_rule(
                JsonPathPattern::leaf_match("*_str"),
                JsonLeafType::text("raw"),
            )
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_date"), JsonLeafType::Date)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
            .set_dynamic_fallback(JsonLeafType::text("default"))
    }

    fn build_index(num_segments: usize, merge: bool) -> crate::Result<Index> {
        let mut schema_builder = Schema::builder();
        schema_builder.add_json_field("attributes", json_options());
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema.clone());
        let mut writer: IndexWriter = index.writer_for_tests()?;
        writer.set_merge_policy(Box::new(NoMergePolicy));
        for (i, doc) in DOCS.iter().enumerate() {
            writer.add_document(TantivyDocument::parse_json(&schema, doc)?)?;
            if num_segments > 1 && i % num_segments == 0 {
                writer.commit()?;
            }
        }
        writer.commit()?;
        if merge {
            let segment_ids = index.searchable_segment_ids()?;
            writer.merge(&segment_ids).wait()?;
            writer.wait_merging_threads()?;
        }
        Ok(index)
    }

    fn count(index: &Index, searcher: &Searcher, query: &str) -> usize {
        let field = index.schema().get_field("attributes").unwrap();
        let query_parser = QueryParser::for_index(index, vec![field]);
        let query = query_parser
            .parse_query(query)
            .unwrap_or_else(|err| panic!("failed to parse {query:?}: {err:?}"));
        searcher.search(&*query, &Count).unwrap()
    }

    fn check_queries(index: &Index) {
        let searcher = index.reader().unwrap().searcher();
        let count = |query: &str| count(index, &searcher, query);
        // raw tokenizer: the whole string is a single token, case sensitive.
        assert_eq!(count(r#"attributes.my_value_str:"Hello World""#), 1);
        assert_eq!(count("attributes.my_value_str:hello"), 1);
        assert_eq!(count("attributes.my_value_str:world"), 0);
        // i64, coerced from a string and from an integral float.
        assert_eq!(count("attributes.my_value_int:123"), 1);
        assert_eq!(count("attributes.my_value_int:150"), 1);
        assert_eq!(count("attributes.my_value_int:[100 TO 200]"), 2);
        assert_eq!(count("attributes.my_value_int:[124 TO 200]"), 1);
        assert_eq!(count("attributes.my_value_int:IN [123 150]"), 2);
        // dates, parsed from RFC3339 strings.
        assert_eq!(
            count(r#"attributes.my_value_date:"2024-01-02T00:00:00Z""#),
            1
        );
        assert_eq!(
            count("attributes.my_value_date:[2024-01-01T00:00:00Z TO 2024-01-03T00:00:00Z]"),
            1
        );
        assert_eq!(
            count("attributes.my_value_date:[2024-01-03T00:00:00Z TO 2024-01-04T00:00:00Z]"),
            0
        );
        // fallback: text with the default tokenizer.
        assert_eq!(count("attributes.other:foo"), 1);
        assert_eq!(count(r#"attributes.other:"foo bar""#), 1);
        assert_eq!(count("attributes.other:baz"), 1);
        // rules apply to nested paths.
        assert_eq!(count("attributes.nested.deep_int:7"), 1);
        assert_eq!(count("attributes.nested.deep_int:[5 TO 10]"), 1);

        // Values that cannot be coerced are not indexed.
        let exists = |path: &str| {
            searcher
                .search(&ExistsQuery::new(path.to_string(), false), &Count)
                .unwrap()
        };
        assert_eq!(exists("attributes.my_value_int"), 2);
        assert_eq!(exists("attributes.my_value_date"), 1);

        // A query that does not parse as the mapped type is an error.
        let field = index.schema().get_field("attributes").unwrap();
        let query_parser = QueryParser::for_index(index, vec![field]);
        assert!(query_parser
            .parse_query("attributes.my_value_int:abc")
            .is_err());
        assert!(query_parser
            .parse_query("attributes.my_value_date:yesterday")
            .is_err());
    }

    #[test]
    fn test_json_dynamic_queries() -> crate::Result<()> {
        let index = build_index(1, false)?;
        check_queries(&index);
        Ok(())
    }

    #[test]
    fn test_json_dynamic_queries_after_merge() -> crate::Result<()> {
        let index = build_index(2, true)?;
        assert_eq!(index.searchable_segment_ids()?.len(), 1);
        check_queries(&index);
        Ok(())
    }

    #[test]
    fn test_json_dynamic_fast_fields() -> crate::Result<()> {
        let index = build_index(1, false)?;
        let searcher = index.reader()?.searcher();
        let segment_reader = searcher.segment_reader(0);
        let fast_fields = segment_reader.fast_fields();

        let date_column = fast_fields.date("attributes.my_value_date")?;
        let expected = DateTime::from_timestamp_secs(1_704_153_600); // 2024-01-02T00:00:00Z
        assert_eq!(date_column.first(0), Some(expected));
        assert_eq!(date_column.first(1), None);
        assert_eq!(date_column.first(2), None);

        let int_column = fast_fields.i64("attributes.my_value_int")?;
        assert_eq!(int_column.first(0), Some(123));
        assert_eq!(int_column.first(1), None);
        assert_eq!(int_column.first(2), Some(150));

        // The raw text column keeps the value untokenized.
        let str_column = fast_fields.str("attributes.my_value_str")?.unwrap();
        let mut term = String::new();
        let ord = str_column.term_ords(0).next().unwrap();
        str_column.ord_to_str(ord, &mut term)?;
        assert_eq!(term, "Hello World");
        Ok(())
    }

    #[test]
    fn test_json_dynamic_dropped_values_are_stored() -> crate::Result<()> {
        let index = build_index(1, false)?;
        let searcher = index.reader()?.searcher();
        let field = index.schema().get_field("attributes").unwrap();
        let doc: TantivyDocument = searcher.doc(crate::DocAddress::new(0, 1))?;
        let value = doc.get_first(field).unwrap();
        let OwnedValue::Object(entries) = OwnedValue::from(value.as_value()) else {
            panic!("expected an object");
        };
        let my_value_int = entries
            .iter()
            .find(|(key, _)| key == "my_value_int")
            .map(|(_, value)| value.clone());
        assert_eq!(my_value_int, Some(OwnedValue::Str("abc".to_string())));
        Ok(())
    }

    #[test]
    fn test_json_dynamic_schema_serde() {
        let mut schema_builder = Schema::builder();
        schema_builder.add_json_field("attributes", json_options());
        let schema = schema_builder.build();
        let serialized = serde_json::to_string(&schema).unwrap();
        let deserialized: Schema = serde_json::from_str(&serialized).unwrap();
        assert_eq!(schema, deserialized);

        // Fields without a dynamic mapping do not serialize a `dynamic` key.
        let mut schema_builder = Schema::builder();
        schema_builder.add_json_field("json", TEXT);
        let serialized = serde_json::to_string(&schema_builder.build()).unwrap();
        assert!(!serialized.contains("dynamic"));
    }
}

/// Generic helpers and coverage for less common shapes and types.
#[cfg(test)]
mod shape_tests {
    use std::collections::HashSet;

    use serde_json::json;

    use crate::aggregation::agg_req::Aggregations;
    use crate::aggregation::agg_result::AggregationResults;
    use crate::aggregation::AggregationCollector;
    use crate::collector::{Count, DocSetCollector, TopDocs};
    use crate::index::BitmapPostingsConfig;
    use crate::indexer::NoMergePolicy;
    use crate::query::{
        Bm25StatisticsProvider, Bm25Weight, ExistsQuery, QueryParser, QueryParserError, TermQuery,
    };
    use crate::schema::{
        Field, IndexRecordOption, JsonLeafType, JsonObjectOptions, JsonPathPattern, OwnedValue,
        Schema, TextFieldIndexing, FAST, STORED, STRING, TEXT,
    };
    use crate::tokenizer::{LowerCaser, RawTokenizer, TextAnalyzer, TokenizerManager};
    use crate::{
        Bm25Params, DocAddress, Index, IndexSettings, IndexSortByField, IndexWriter, Order,
        Searcher, Term,
    };

    /// Builds a single segment index with one json field named `attributes`.
    fn build(options: JsonObjectOptions, docs: Vec<OwnedValue>) -> (Index, Field) {
        let mut schema_builder = Schema::builder();
        let field = schema_builder.add_json_field("attributes", options);
        let index = Index::create_in_ram(schema_builder.build());
        let mut writer: IndexWriter = index.writer_with_num_threads(1, 20_000_000).unwrap();
        for value in docs {
            writer.add_document(crate::doc!(field => value)).unwrap();
        }
        writer.commit().unwrap();
        (index, field)
    }

    fn obj(value: serde_json::Value) -> OwnedValue {
        OwnedValue::from(value)
    }

    fn try_count(index: &Index, field: Field, query: &str) -> Result<usize, QueryParserError> {
        let query = QueryParser::for_index(index, vec![field]).parse_query(query)?;
        let searcher = index.reader().unwrap().searcher();
        Ok(searcher.search(&*query, &Count).unwrap())
    }

    fn count(index: &Index, field: Field, query: &str) -> usize {
        try_count(index, field, query)
            .unwrap_or_else(|err| panic!("failed to parse {query:?}: {err:?}"))
    }

    #[test]
    fn test_path_scoring_and_bitmap_options_survive_merge() -> crate::Result<()> {
        const CUSTOM_K1: f32 = 2.0;
        const CUSTOM_B: f32 = 1.0;
        const SEGMENT_COUNT: usize = 2;
        const TERM_FREQUENCY: u32 = 2;
        const SCORE_TOLERANCE: f32 = 0.00001;
        let custom_params = Bm25Params::new(CUSTOM_K1, CUSTOM_B);
        let dense_docs = BitmapPostingsConfig::default().min_docs;
        for fallback_bitmaps in [false, true] {
            let fallback = TextFieldIndexing::default()
                .set_tokenizer("default")
                .set_index_option(IndexRecordOption::WithFreqsAndPositions)
                .set_bitmap_postings(fallback_bitmaps);
            let custom = fallback
                .clone()
                .set_bm25_params(custom_params)
                .set_bitmap_postings(!fallback_bitmaps);
            let options = JsonObjectOptions::default()
                .set_indexing_options(fallback)
                .add_dynamic_rule(
                    JsonPathPattern::leaf_match("custom"),
                    JsonLeafType::text_with_indexing(custom),
                );
            let mut schema = Schema::builder();
            let field = schema.add_json_field("attributes", options);
            let index = Index::create_in_ram(schema.build());
            let mut writer: IndexWriter = index.writer_for_tests()?;
            writer.set_merge_policy(Box::new(NoMergePolicy));
            for _ in 0..SEGMENT_COUNT {
                for _ in 0..dense_docs {
                    writer.add_document(crate::doc!(field => obj(json!({
                        "custom": "rust rust", "nested": {"custom": "rust rust"}, "other": "rust rust"
                    }))))?;
                    writer.add_document(crate::doc!(field => obj(json!({}))))?;
                }
                writer.commit()?;
            }
            for merged in [false, true] {
                if merged {
                    writer.merge(&index.searchable_segment_ids()?).wait()?;
                }
                let searcher = index.reader()?.searcher();
                for (path, expected_params, expected_bitmap) in [
                    ("custom", custom_params, !fallback_bitmaps),
                    ("nested.custom", custom_params, !fallback_bitmaps),
                    ("other", Bm25Params::default(), fallback_bitmaps),
                ] {
                    let mut term = Term::from_field_json_path(field, path, true);
                    term.append_type_and_str("rust");
                    assert_eq!(searcher.bm25_params_for_term(&term), expected_params);
                    let expected_weight = Bm25Weight::for_one_term(
                        searcher.doc_freq(&term)?,
                        searcher.total_num_docs()?,
                        searcher.total_num_tokens(field)? as f32
                            / searcher.total_num_docs()? as f32,
                        expected_params,
                    );
                    let query = TermQuery::new(term.clone(), IndexRecordOption::WithFreqs);
                    let hits = searcher.search(&query, &TopDocs::with_limit(1).order_by_score())?;
                    assert_eq!(hits.len(), 1);
                    assert!(
                        (hits[0].0 - expected_weight.score(1, TERM_FREQUENCY)).abs()
                            < SCORE_TOLERANCE
                    );
                    for segment in searcher.segment_readers() {
                        let inverted = segment.inverted_index(field)?;
                        let info = inverted.get_term_info(&term)?.unwrap();
                        assert_eq!(info.bitmap_offset.is_some(), expected_bitmap);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_text_ranges_use_fast_field_tokenizers() {
        for (index_tokenizer, field_tokenizer, rule_tokenizer) in [
            ("default", None, None),
            ("raw", Some("default"), None),
            ("raw", None, Some("default")),
            ("default", Some("default"), Some("raw")),
        ] {
            let leaf_type = JsonLeafType::Str {
                indexing: TextFieldIndexing::default().set_tokenizer(index_tokenizer),
                fast_tokenizer: rule_tokenizer.map(str::to_string),
            };
            let mut options = JsonObjectOptions::from(TEXT | FAST)
                .add_dynamic_rule(JsonPathPattern::leaf_match("name"), leaf_type.clone())
                .set_dynamic_fallback(leaf_type);
            if let Some(tokenizer) = field_tokenizer {
                options = options.set_fast(tokenizer);
            }
            let (index, field) = build(
                options,
                vec![
                    obj(json!({"name": "Apple", "other": "Apple", "phrase": "Apple-Pie"})),
                    obj(json!({"name": "Banana", "other": "Banana"})),
                ],
            );
            let lowercase_range_hits =
                usize::from(rule_tokenizer.or(field_tokenizer) == Some("default"));
            let lowercase_set_hits = usize::from(index_tokenizer == "default");
            let phrase_range = try_count(
                &index,
                field,
                r#"attributes.phrase:[Apple-Pie TO Apple-Pie]"#,
            );
            if lowercase_range_hits == 0 {
                assert_eq!(phrase_range.unwrap(), 1);
            } else {
                assert!(matches!(
                    phrase_range,
                    Err(QueryParserError::UnsupportedQuery(_))
                ));
                assert!(matches!(
                    try_count(&index, field, "attributes.name:[!!! TO !!!]"),
                    Err(QueryParserError::UnsupportedQuery(_))
                ));
            }
            for path in ["name", "other"] {
                for (query, expected) in [
                    ("[Apple TO Apple]", 1),
                    ("[apple TO apple]", lowercase_range_hits),
                    ("[Apple TO Banana}", 1),
                    ("{Apple TO Banana]", 1),
                    ("[* TO Apple]", 1),
                    ("[Banana TO *]", 1),
                    ("IN [Apple]", 1),
                    ("IN [apple]", lowercase_set_hits),
                ] {
                    assert_eq!(
                        count(&index, field, &format!("attributes.{path}:{query}")),
                        expected,
                        "index={index_tokenizer}, field={field_tokenizer:?}, \
                         rule={rule_tokenizer:?}, path={path}, query={query}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_text_ranges_use_fast_field_tokenizer_manager() -> crate::Result<()> {
        let leaf_type = JsonLeafType::Str {
            indexing: TextFieldIndexing::default().set_tokenizer("raw"),
            fast_tokenizer: Some("raw".to_string()),
        };
        let mut schema = Schema::builder();
        let field = schema.add_json_field(
            "attributes",
            JsonObjectOptions::from(TEXT | FAST)
                .add_dynamic_rule(JsonPathPattern::leaf_match("name"), leaf_type),
        );
        let index = Index::create_in_ram(schema.build());
        index.fast_field_tokenizer().register(
            "raw",
            TextAnalyzer::builder(RawTokenizer::default())
                .filter(LowerCaser)
                .build(),
        );
        let mut writer: IndexWriter = index.writer_for_tests()?;
        writer.add_document(crate::doc!(field => obj(json!({"name": "Apple-Pie"}))))?;
        writer.commit()?;
        assert_eq!(
            count(&index, field, r#"attributes.name:[Apple-Pie TO Apple-Pie]"#),
            1
        );
        assert_eq!(
            count(&index, field, r#"attributes.name:IN ["Apple-Pie"]"#),
            1
        );
        assert_eq!(
            count(&index, field, r#"attributes.name:IN ["apple-pie"]"#),
            0
        );
        let mut parser = QueryParser::new(index.schema(), vec![field], index.tokenizers().clone());
        parser.set_fast_field_tokenizers(index.fast_field_tokenizer().clone());
        let query = parser.parse_query(r#"attributes.name:[Apple-Pie TO Apple-Pie]"#)?;
        assert_eq!(index.reader()?.searcher().search(&*query, &Count)?, 1);
        parser.set_fast_field_tokenizers(TokenizerManager::new());
        assert!(matches!(
            parser.parse_query("attributes.name:[Apple TO Apple]"),
            Err(QueryParserError::UnknownTokenizer { tokenizer, .. }) if tokenizer == "raw"
        ));
        assert!(parser
            .parse_query(r#"attributes.name:IN ["Apple-Pie"]"#)
            .is_ok());
        Ok(())
    }

    // ---- 1. arrays and expand_dots ----

    #[test]
    fn test_arrays() {
        let options = JsonObjectOptions::from(TEXT | FAST)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
            .add_dynamic_rule(
                JsonPathPattern::leaf_match("*_str"),
                JsonLeafType::text("raw"),
            );
        let (index, field) = build(
            options,
            vec![
                obj(json!({"tags_int": [1, "2", "x", 3.5], "tags_str": ["A b", "C d"]})),
                obj(json!({"items": [{"price_int": "10"}, {"price_int": 20}]})),
            ],
        );
        assert_eq!(count(&index, field, "attributes.tags_int:1"), 1);
        assert_eq!(count(&index, field, "attributes.tags_int:2"), 1);
        assert_eq!(count(&index, field, "attributes.tags_int:[0 TO 10]"), 1);
        assert_eq!(count(&index, field, r#"attributes.tags_str:"A b""#), 1);
        assert_eq!(count(&index, field, r#"attributes.tags_str:"C d""#), 1);
        // objects in arrays.
        assert_eq!(count(&index, field, "attributes.items.price_int:10"), 1);
        assert_eq!(
            count(&index, field, "attributes.items.price_int:[15 TO 25]"),
            1
        );

        // Only the coercible values end up in the fast field.
        let searcher = index.reader().unwrap().searcher();
        let column = searcher
            .segment_reader(0)
            .fast_fields()
            .i64("attributes.tags_int")
            .unwrap();
        assert_eq!(column.values_for_doc(0).collect::<Vec<_>>(), vec![1, 2]);
        let column = searcher
            .segment_reader(0)
            .fast_fields()
            .i64("attributes.items.price_int")
            .unwrap();
        assert_eq!(column.values_for_doc(1).collect::<Vec<_>>(), vec![10, 20]);
    }

    #[test]
    fn test_pattern_kinds() {
        let options = JsonObjectOptions::from(TEXT | FAST)
            .add_dynamic_rule(JsonPathPattern::leaf_match("id"), JsonLeafType::I64)
            .add_dynamic_rule(
                JsonPathPattern::path_regex(r"user\.[a-z]+\.name"),
                JsonLeafType::text("raw"),
            )
            .add_dynamic_rule(
                JsonPathPattern::leaf_regex(".*_(ts|at)"),
                JsonLeafType::Date,
            );
        let (index, field) = build(
            options,
            vec![
                obj(json!({
                    "id": "07",
                    "user": {"id": "08", "profile": {"name": "Jane Doe"}},
                    "created_at": "2024-01-01T00:00:00Z",
                    "nested": {"seen_ts": "2024-02-01T00:00:00Z"},
                })),
                obj(json!({"user": {"a": {"b": {"name": "Jane Doe"}}}, "created_att": "x"})),
            ],
        );
        // leaf match applies at any depth, values are coerced to i64.
        assert_eq!(count(&index, field, "attributes.id:7"), 1);
        assert_eq!(count(&index, field, "attributes.user.id:8"), 1);
        // path regex: `user.profile.name` is raw, `user.a.b.name` is not matched (default
        // tokenizer).
        assert_eq!(
            count(&index, field, r#"attributes.user.profile.name:"Jane Doe""#),
            1
        );
        assert_eq!(count(&index, field, "attributes.user.profile.name:jane"), 0);
        assert_eq!(count(&index, field, "attributes.user.a.b.name:jane"), 1);
        // leaf regex, anchored: `created_att` is not a date.
        assert_eq!(
            count(
                &index,
                field,
                "attributes.created_at:[2023-12-31T00:00:00Z TO 2024-01-02T00:00:00Z]"
            ),
            1
        );
        assert_eq!(
            count(
                &index,
                field,
                "attributes.nested.seen_ts:[2024-01-31T00:00:00Z TO 2024-02-02T00:00:00Z]"
            ),
            1
        );
        assert_eq!(count(&index, field, "attributes.created_att:x"), 1);
    }

    #[test]
    fn test_invalid_regex_pattern() {
        assert!(JsonObjectOptions::from(TEXT)
            .try_add_dynamic_rule(JsonPathPattern::leaf_regex("("), JsonLeafType::I64)
            .is_err());
    }

    #[test]
    fn test_expand_dots() {
        let rules = |options: JsonObjectOptions| {
            options
                .add_dynamic_rule(
                    JsonPathPattern::path_match("k8s.*_id"),
                    JsonLeafType::text("raw"),
                )
                .add_dynamic_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
        };
        let docs = || {
            vec![obj(json!({
                "a.b_int": "5",
                "k8s": {"node_id": "Node-1"},
                "k8s.pod_id": "Pod-1"
            }))]
        };

        // With expand_dots, dots in keys are path separators.
        let (index, field) = build(
            rules(JsonObjectOptions::from(TEXT).set_expand_dots_enabled()),
            docs(),
        );
        assert_eq!(count(&index, field, "attributes.a.b_int:5"), 1);
        assert_eq!(count(&index, field, r"attributes.a\.b_int:5"), 1);
        assert_eq!(count(&index, field, "attributes.k8s.node_id:Node-1"), 1);
        assert_eq!(count(&index, field, "attributes.k8s.pod_id:Pod-1"), 1);

        // Without expand_dots, the dots in keys must be escaped, but the rules still apply.
        let (index, field) = build(rules(JsonObjectOptions::from(TEXT)), docs());
        assert_eq!(count(&index, field, r"attributes.a\.b_int:5"), 1);
        assert_eq!(count(&index, field, "attributes.a.b_int:5"), 0);
        assert_eq!(count(&index, field, "attributes.k8s.node_id:Node-1"), 1);
        assert_eq!(count(&index, field, r"attributes.k8s\.pod_id:Pod-1"), 1);
    }

    // ---- 2. phrase positions ----

    #[test]
    fn test_positions_per_rule() {
        let basic = TextFieldIndexing::default()
            .set_tokenizer("default")
            .set_index_option(IndexRecordOption::Basic);
        // The field itself only records doc ids: the text rule upgrades the postings.
        let options = JsonObjectOptions::from(STRING)
            .add_dynamic_rule(
                JsonPathPattern::leaf_match("*_text"),
                JsonLeafType::text("default"),
            )
            .add_dynamic_rule(
                JsonPathPattern::leaf_match("*_kw"),
                JsonLeafType::text_with_indexing(basic),
            );
        let (index, field) = build(
            options,
            vec![
                obj(json!({"title_text": "the quick brown fox", "tags_kw": "quick brown fox"})),
                obj(json!({"title_text": ["alpha beta", "gamma delta"]})),
            ],
        );
        assert_eq!(
            count(&index, field, r#"attributes.title_text:"quick brown""#),
            1
        );
        assert_eq!(
            count(&index, field, r#"attributes.title_text:"brown quick""#),
            0
        );
        assert_eq!(
            count(&index, field, r#"attributes.title_text:"quick bro"*"#),
            1
        );
        // Values of an array do not form a phrase.
        assert_eq!(
            count(&index, field, r#"attributes.title_text:"beta gamma""#),
            0
        );
        assert_eq!(
            count(&index, field, r#"attributes.title_text:"gamma delta""#),
            1
        );
        assert_eq!(count(&index, field, "attributes.tags_kw:quick"), 1);
        assert!(matches!(
            try_count(&index, field, r#"attributes.tags_kw:"quick brown""#),
            Err(QueryParserError::FieldDoesNotHavePositionsIndexed(_))
        ));

        // Positions survive a merge.
        let mut writer: IndexWriter = index.writer_with_num_threads(1, 20_000_000).unwrap();
        writer
            .add_document(crate::doc!(field => obj(json!({"title_text": "slow brown dog"}))))
            .unwrap();
        writer.commit().unwrap();
        let segment_ids = index.searchable_segment_ids().unwrap();
        assert_eq!(segment_ids.len(), 2);
        writer.merge(&segment_ids).wait().unwrap();
        writer.wait_merging_threads().unwrap();
        assert_eq!(index.searchable_segment_ids().unwrap().len(), 1);
        assert_eq!(
            count(&index, field, r#"attributes.title_text:"quick brown""#),
            1
        );
        assert_eq!(
            count(&index, field, r#"attributes.title_text:"brown dog""#),
            1
        );
        assert_eq!(
            count(&index, field, r#"attributes.title_text:"beta gamma""#),
            0
        );
    }

    // ---- 3. u64, f64, bool ----

    #[test]
    fn test_u64_f64_bool() {
        let options = JsonObjectOptions::from(TEXT | FAST)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_u64"), JsonLeafType::U64)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_f64"), JsonLeafType::F64)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_bool"), JsonLeafType::Bool);
        let (index, field) = build(
            options,
            vec![
                obj(json!({"a_u64": 5, "b_f64": 1.5, "c_bool": true})),
                obj(json!({"a_u64": "7", "b_f64": "2", "c_bool": "false"})),
                obj(json!({"a_u64": -1, "b_f64": "nan", "c_bool": 1})),
            ],
        );
        assert_eq!(count(&index, field, "attributes.a_u64:5"), 1);
        assert_eq!(count(&index, field, "attributes.a_u64:7"), 1);
        assert_eq!(count(&index, field, "attributes.a_u64:[0 TO 10]"), 2);
        assert!(try_count(&index, field, "attributes.a_u64:-1").is_err());
        assert_eq!(count(&index, field, "attributes.b_f64:1.5"), 1);
        // An integral f64 stays a f64 (it is not normalized to an integer).
        assert_eq!(count(&index, field, "attributes.b_f64:2"), 1);
        assert_eq!(count(&index, field, "attributes.b_f64:[1.0 TO 3.0]"), 2);
        assert_eq!(count(&index, field, "attributes.b_f64:[1.6 TO 3.0]"), 1);
        assert_eq!(count(&index, field, "attributes.c_bool:true"), 1);
        assert_eq!(count(&index, field, "attributes.c_bool:false"), 1);
        assert!(try_count(&index, field, "attributes.c_bool:1").is_err());

        let searcher = index.reader().unwrap().searcher();
        let exists = |path: &str| {
            searcher
                .search(&ExistsQuery::new(path.to_string(), false), &Count)
                .unwrap()
        };
        // The third document has no coercible value.
        assert_eq!(exists("attributes.a_u64"), 2);
        assert_eq!(exists("attributes.b_f64"), 2);
        assert_eq!(exists("attributes.c_bool"), 2);
        let fast_fields = searcher.segment_reader(0).fast_fields();
        assert_eq!(
            fast_fields.u64("attributes.a_u64").unwrap().first(1),
            Some(7)
        );
        assert_eq!(
            fast_fields.f64("attributes.b_f64").unwrap().first(1),
            Some(2.0)
        );
        assert_eq!(
            fast_fields.bool("attributes.c_bool").unwrap().first(1),
            Some(false)
        );
    }

    #[test]
    fn test_numeric_fast_field_types_survive_merge() -> crate::Result<()> {
        const LARGE_UNSIGNED: u64 = i64::MAX as u64 + 1;

        for sorted in [false, true] {
            let options = JsonObjectOptions::from(TEXT | FAST)
                .add_dynamic_rule(
                    JsonPathPattern::path_match("nested.amount"),
                    JsonLeafType::U64,
                )
                .add_dynamic_rule(JsonPathPattern::leaf_match("signed"), JsonLeafType::I64)
                .add_dynamic_rule(JsonPathPattern::leaf_match("float"), JsonLeafType::F64);
            let mut schema = Schema::builder();
            let field = schema.add_json_field("attributes", options);
            let root = schema.add_json_field(
                "root",
                JsonObjectOptions::from(TEXT | FAST).set_dynamic_fallback(JsonLeafType::U64),
            );
            let order = schema.add_u64_field("order", FAST);
            let index = Index::builder()
                .schema(schema.build())
                .settings(IndexSettings {
                    sort_by_field: sorted.then(|| IndexSortByField {
                        field: "order".to_string(),
                        order: Order::Desc,
                    }),
                    ..Default::default()
                })
                .create_in_ram()?;
            let mut writer: IndexWriter = index.writer_for_tests()?;
            writer.set_merge_policy(Box::new(NoMergePolicy));
            for (position, (value, root_value)) in [
                (
                    json!({"nested": {"amount": ["invalid", 1, 2, 3]}, "signed": 1, "float": 1}),
                    OwnedValue::U64(1),
                ),
                (
                    json!({"nested": {"amount": LARGE_UNSIGNED}, "signed": -1, "float": 1.5}),
                    OwnedValue::U64(LARGE_UNSIGNED),
                ),
                (json!({"inferred": 1}), OwnedValue::Null),
            ]
            .into_iter()
            .enumerate()
            {
                writer.add_document(crate::doc!(
                    field => obj(value), root => root_value, order => position as u64
                ))?;
                writer.commit()?;
            }
            let check = |searcher: Searcher| -> crate::Result<()> {
                let mut unsigned = Vec::new();
                let mut signed = Vec::new();
                let mut floats = Vec::new();
                let mut roots = Vec::new();
                let mut inferred = Vec::new();
                for segment in searcher.segment_readers() {
                    let fields = segment.fast_fields();
                    if let Some(column) = fields.column_opt::<u64>("attributes.nested.amount")? {
                        unsigned.extend(column.values.iter());
                    }
                    if let Some(column) = fields.column_opt::<i64>("attributes.signed")? {
                        signed.extend(column.values.iter());
                    }
                    if let Some(column) = fields.column_opt::<f64>("attributes.float")? {
                        floats.extend(column.values.iter());
                    }
                    if let Some(column) = fields.column_opt::<u64>("root")? {
                        roots.extend(column.values.iter());
                    }
                    if let Some(column) = fields.column_opt::<i64>("attributes.inferred")? {
                        inferred.extend(column.values.iter());
                    }
                }
                unsigned.sort_unstable();
                signed.sort_unstable();
                floats.sort_by(f64::total_cmp);
                roots.sort_unstable();
                assert_eq!(unsigned, [1, 2, 3, LARGE_UNSIGNED]);
                assert_eq!(signed, [-1, 1]);
                assert_eq!(floats, [1.0, 1.5]);
                assert_eq!(roots, [1, LARGE_UNSIGNED]);
                assert_eq!(inferred, [1]);
                Ok(())
            };
            check(index.reader()?.searcher())?;
            let segments = index.searchable_segment_ids()?;
            writer.merge(&segments).wait()?;
            assert_eq!(index.searchable_segment_ids()?.len(), 1);
            check(index.reader()?.searcher())?;
        }
        Ok(())
    }

    // ---- 4. root level leaves ----

    #[test]
    fn test_root_leaves() {
        // Text fallback.
        let options = JsonObjectOptions::from(STRING)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
            .set_dynamic_fallback(JsonLeafType::text("default"));
        let (index, field) = build(
            options,
            vec![
                OwnedValue::Str("Hello There".to_string()),
                obj(json!({"x_int": 1})),
            ],
        );
        assert_eq!(count(&index, field, "hello"), 1);
        assert_eq!(count(&index, field, "attributes:there"), 1);
        assert_eq!(count(&index, field, "x_int:1"), 1);

        // Typed fallback: root values are coerced too.
        let options = JsonObjectOptions::from(TEXT | FAST).set_dynamic_fallback(JsonLeafType::I64);
        let (index, field) = build(
            options,
            vec![
                OwnedValue::Str("42".to_string()),
                OwnedValue::Str("not a number".to_string()),
                obj(json!({"nested": "43"})),
            ],
        );
        assert_eq!(count(&index, field, "42"), 1);
        assert_eq!(count(&index, field, "attributes:[40 TO 50]"), 1);
        assert_eq!(count(&index, field, "nested:43"), 1);
        assert!(try_count(&index, field, "hello").is_err());
        let searcher = index.reader().unwrap().searcher();
        let column = searcher
            .segment_reader(0)
            .fast_fields()
            .i64("attributes")
            .unwrap();
        assert_eq!(column.first(0), Some(42));
        assert_eq!(column.first(1), None);
    }

    // ---- 5. fast only json field ----

    #[test]
    fn test_fast_only() {
        let options = JsonObjectOptions::from(FAST)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_date"), JsonLeafType::Date)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
            .add_dynamic_rule(
                JsonPathPattern::leaf_match("*_str"),
                JsonLeafType::text("raw"),
            );
        let (index, field) = build(
            options,
            vec![
                obj(
                    json!({"x_int": "3", "x_date": "2024-01-02T00:00:00Z", "x_str": "Hello World"}),
                ),
                obj(json!({"x_int": 30, "x_date": "2024-03-01T00:00:00Z", "x_str": "other"})),
            ],
        );
        assert_eq!(count(&index, field, "attributes.x_int:[1 TO 5]"), 1);
        assert_eq!(count(&index, field, "attributes.x_int:[1 TO 50]"), 2);
        assert_eq!(
            count(
                &index,
                field,
                "attributes.x_date:[2024-01-01T00:00:00Z TO 2024-02-01T00:00:00Z]"
            ),
            1
        );
        // The field is not indexed: term queries are not supported.
        assert!(matches!(
            try_count(&index, field, "attributes.x_int:3"),
            Err(QueryParserError::FieldNotIndexed(_))
        ));
        let searcher = index.reader().unwrap().searcher();
        let fast_fields = searcher.segment_reader(0).fast_fields();
        assert!(fast_fields
            .date("attributes.x_date")
            .unwrap()
            .first(0)
            .is_some());
        let str_column = fast_fields.str("attributes.x_str").unwrap().unwrap();
        let mut term = String::new();
        str_column
            .ord_to_str(str_column.term_ords(0).next().unwrap(), &mut term)
            .unwrap();
        assert_eq!(term, "Hello World");
    }

    // ---- 6. aggregations ----

    #[test]
    fn test_aggregations() {
        let options = JsonObjectOptions::from(STORED | TEXT | FAST)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_date"), JsonLeafType::Date)
            .add_dynamic_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
            .add_dynamic_rule(
                JsonPathPattern::leaf_match("*_str"),
                JsonLeafType::text("raw"),
            );
        let (index, _field) = build(
            options,
            vec![
                obj(json!({"my_date": "2024-01-01T10:00:00Z", "my_str": "Alpha One", "my_int": 1})),
                obj(
                    json!({"my_date": "2024-01-01T12:00:00Z", "my_str": "Alpha One", "my_int": "2"}),
                ),
                obj(json!({"my_date": "2024-01-03T00:00:00Z", "my_str": "beta", "my_int": "x"})),
                obj(json!({"my_date": "garbage"})),
            ],
        );
        let agg_req: Aggregations = serde_json::from_value(json!({
            "by_day": {"date_histogram": {"field": "attributes.my_date", "fixed_interval": "1d"}},
            "by_str": {"terms": {"field": "attributes.my_str"}},
            "avg_int": {"avg": {"field": "attributes.my_int"}},
        }))
        .unwrap();
        let collector = AggregationCollector::from_aggs(agg_req, Default::default());
        let searcher = index.reader().unwrap().searcher();
        let agg_res: AggregationResults = searcher
            .search(&crate::query::AllQuery, &collector)
            .unwrap();
        let res = serde_json::to_value(agg_res).unwrap();

        let day_buckets: Vec<(String, u64)> = res["by_day"]["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|bucket| bucket["doc_count"].as_u64().unwrap() > 0)
            .map(|bucket| {
                (
                    bucket["key_as_string"].as_str().unwrap().to_string(),
                    bucket["doc_count"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            day_buckets,
            vec![
                ("2024-01-01T00:00:00Z".to_string(), 2),
                ("2024-01-03T00:00:00Z".to_string(), 1)
            ]
        );
        let str_buckets: Vec<(String, u64)> = res["by_str"]["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|bucket| {
                (
                    bucket["key"].as_str().unwrap().to_string(),
                    bucket["doc_count"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            str_buckets,
            vec![("Alpha One".to_string(), 2), ("beta".to_string(), 1)]
        );
        assert_eq!(res["avg_int"]["value"], json!(1.5));
    }

    // ---- 7. equivalence with regular typed fields ----

    mod equivalence {
        use proptest::prelude::*;

        use super::*;
        use crate::schema::{DateOptions, NumericOptions, TextOptions, INDEXED};
        use crate::DateTime;

        const STRS: [&str; 5] = ["Hello World", "hello", "HELLO", "a b c", "x"];
        const TEXTS: [&str; 4] = ["foo bar", "Foo", "bar baz", "qux"];
        const BASE_TS: i64 = 1_704_067_200; // 2024-01-01T00:00:00Z

        #[derive(Debug, Clone)]
        enum IntRepr {
            Num,
            Str,
            Float,
        }

        #[derive(Debug, Clone)]
        struct TestDoc {
            s: Option<&'static str>,
            n: Option<(i64, IntRepr)>,
            n_garbage: bool,
            d: Option<i64>,
            d_garbage: bool,
            f: Option<&'static str>,
        }

        fn doc_strategy() -> impl Strategy<Value = TestDoc> {
            let int_repr =
                prop_oneof![Just(IntRepr::Num), Just(IntRepr::Str), Just(IntRepr::Float)];
            (
                proptest::option::of(proptest::sample::select(&STRS[..])),
                proptest::option::of((-5i64..5, int_repr)),
                any::<bool>(),
                proptest::option::of(0i64..5 * 86_400),
                any::<bool>(),
                proptest::option::of(proptest::sample::select(&TEXTS[..])),
            )
                .prop_map(|(s, n, n_garbage, d, d_garbage, f)| TestDoc {
                    s,
                    n,
                    n_garbage,
                    d,
                    d_garbage,
                    f,
                })
        }

        fn rfc3339(secs: i64) -> String {
            DateTime::from_timestamp_secs(secs)
                .into_utc()
                .format(&time::format_description::well_known::Rfc3339)
                .unwrap()
        }

        fn json_doc(doc: &TestDoc) -> serde_json::Value {
            let mut map = serde_json::Map::new();
            if let Some(s) = doc.s {
                map.insert("s_str".into(), json!(s));
            }
            match &doc.n {
                Some((n, IntRepr::Num)) => {
                    map.insert("n_int".into(), json!(n));
                }
                Some((n, IntRepr::Str)) => {
                    map.insert("n_int".into(), json!(n.to_string()));
                }
                Some((n, IntRepr::Float)) => {
                    map.insert("n_int".into(), json!(*n as f64));
                }
                None if doc.n_garbage => {
                    map.insert("n_int".into(), json!("garbage"));
                }
                None => {}
            }
            match doc.d {
                Some(d) => {
                    map.insert("d_date".into(), json!(rfc3339(BASE_TS + d)));
                }
                None if doc.d_garbage => {
                    map.insert("d_date".into(), json!("yesterday"));
                }
                None => {}
            }
            if let Some(f) = doc.f {
                map.insert("f".into(), json!(f));
            }
            serde_json::Value::Object(map)
        }

        fn queries() -> Vec<String> {
            let mut queries = Vec::new();
            for s in STRS {
                queries.push(format!("s_str:\"{s}\""));
            }
            for n in -6..6 {
                queries.push(format!("n_int:{n}"));
            }
            queries.push("n_int:[-2 TO 2]".to_string());
            queries.push("n_int:{-2 TO 2}".to_string());
            queries.push("n_int:[* TO 0]".to_string());
            queries.push("n_int:IN [-5 0 4]".to_string());
            for day in 0..5 {
                queries.push(format!("d_date:\"{}\"", rfc3339(BASE_TS + day * 86_400)));
                queries.push(format!(
                    "d_date:[{} TO {}]",
                    rfc3339(BASE_TS + day * 86_400),
                    rfc3339(BASE_TS + (day + 1) * 86_400)
                ));
            }
            for term in ["foo", "bar", "baz", "qux", "\"foo bar\"", "\"bar foo\""] {
                queries.push(format!("f:{term}"));
            }
            queries
        }

        fn hits(index: &Index, fields: Vec<Field>, query: &str) -> HashSet<DocAddress> {
            let query = QueryParser::for_index(index, fields)
                .parse_query(query)
                .unwrap_or_else(|err| panic!("{query:?}: {err:?}"));
            let searcher = index.reader().unwrap().searcher();
            searcher.search(&*query, &DocSetCollector).unwrap()
        }

        fn check_equivalence(docs: Vec<TestDoc>) {
            // json field with rules.
            let options = JsonObjectOptions::from(TEXT | FAST)
                .add_dynamic_rule(
                    JsonPathPattern::leaf_match("*_str"),
                    JsonLeafType::text("raw"),
                )
                .add_dynamic_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
                .add_dynamic_rule(JsonPathPattern::leaf_match("*_date"), JsonLeafType::Date)
                .set_dynamic_fallback(JsonLeafType::text("default"));
            let (json_index, json_field) =
                build(options, docs.iter().map(|doc| obj(json_doc(doc))).collect());

            // regular typed fields.
            let mut schema_builder = Schema::builder();
            let raw = TextOptions::default().set_indexing_options(
                TextFieldIndexing::default()
                    .set_tokenizer("raw")
                    .set_index_option(IndexRecordOption::WithFreqsAndPositions),
            );
            let s_field = schema_builder.add_text_field("s_str", raw);
            let n_field =
                schema_builder.add_i64_field("n_int", NumericOptions::from(INDEXED | FAST));
            let d_field =
                schema_builder.add_date_field("d_date", DateOptions::from(INDEXED | FAST));
            let f_field = schema_builder.add_text_field("f", TEXT);
            let typed_index = Index::create_in_ram(schema_builder.build());
            let mut writer: IndexWriter =
                typed_index.writer_with_num_threads(1, 20_000_000).unwrap();
            for doc in &docs {
                let mut tantivy_doc = crate::TantivyDocument::new();
                if let Some(s) = doc.s {
                    tantivy_doc.add_text(s_field, s);
                }
                if let Some((n, _)) = doc.n {
                    tantivy_doc.add_i64(n_field, n);
                }
                if let Some(d) = doc.d {
                    tantivy_doc.add_date(d_field, DateTime::from_timestamp_secs(BASE_TS + d));
                }
                if let Some(f) = doc.f {
                    tantivy_doc.add_text(f_field, f);
                }
                writer.add_document(tantivy_doc).unwrap();
            }
            writer.commit().unwrap();

            let typed_fields = vec![s_field, n_field, d_field, f_field];
            for query in queries() {
                let json_hits = hits(
                    &json_index,
                    vec![json_field],
                    &format!("attributes.{query}"),
                );
                let typed_hits = hits(&typed_index, typed_fields.clone(), &query);
                assert_eq!(json_hits, typed_hits, "query {query:?} on docs {docs:?}");
            }
        }

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(32))]
            #[test]
            fn test_json_dynamic_equivalent_to_typed_fields(
                docs in proptest::collection::vec(doc_strategy(), 1..40)
            ) {
                check_equivalence(docs);
            }
        }
    }
}
