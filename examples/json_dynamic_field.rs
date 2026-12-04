// # Json field with typed paths
//
// This example shows how to attach rules to a json field so that leaves are indexed with a
// specific type (and tokenizer, for text) depending on their path.
//
// Here:
// - `*_str` leaves are indexed as untokenized text (`raw` tokenizer),
// - `*_date` leaves are parsed as RFC3339 dates,
// - `*_int` leaves are indexed as i64,
// - other leaves are indexed as text with the `default` tokenizer.

use tantivy::collector::Count;
use tantivy::query::QueryParser;
use tantivy::schema::{
    JsonLeafType, JsonObjectOptions, JsonPathPattern, Schema, FAST, STORED, TEXT,
};
use tantivy::{Index, IndexWriter, TantivyDocument};

fn main() -> tantivy::Result<()> {
    // # Defining the schema
    let mut schema_builder = Schema::builder();
    let attributes_options = JsonObjectOptions::from(STORED | TEXT | FAST)
        .add_dynamic_rule(
            JsonPathPattern::leaf_match("*_str"),
            JsonLeafType::text("raw"),
        )
        .add_dynamic_rule(JsonPathPattern::leaf_match("*_date"), JsonLeafType::Date)
        .add_dynamic_rule(JsonPathPattern::leaf_match("*_int"), JsonLeafType::I64)
        .set_dynamic_fallback(JsonLeafType::text("default"));
    let attributes = schema_builder.add_json_field("attributes", attributes_options);
    let schema = schema_builder.build();

    // # Indexing documents
    let index = Index::create_in_ram(schema.clone());
    let mut index_writer: IndexWriter = index.writer(50_000_000)?;
    for doc_json in [
        r#"{"attributes": {"my_value_str": "Hello World", "my_value_date": "2024-01-02T10:00:00Z", "my_value_int": 123, "comment": "First event"}}"#,
        r#"{"attributes": {"my_value_str": "hello", "my_value_date": "2024-02-01T10:00:00Z", "my_value_int": "456", "comment": "Second event"}}"#,
    ] {
        index_writer.add_document(TantivyDocument::parse_json(&schema, doc_json)?)?;
    }
    index_writer.commit()?;

    let reader = index.reader()?;
    let searcher = reader.searcher();
    let query_parser = QueryParser::for_index(&index, vec![attributes]);

    for query_str in [
        // raw text: exact, case sensitive match.
        r#"attributes.my_value_str:"Hello World""#,
        "attributes.my_value_str:world",
        // i64, including the value given as a string in the document.
        "attributes.my_value_int:456",
        "attributes.my_value_int:[100 TO 200]",
        // dates.
        "attributes.my_value_date:[2024-01-01T00:00:00Z TO 2024-01-31T00:00:00Z]",
        // fallback: tokenized text.
        "attributes.comment:event",
        // json fields can be default fields.
        "comment:second",
    ] {
        let query = query_parser.parse_query(query_str)?;
        let count = searcher.search(&query, &Count)?;
        println!("{query_str:<75} -> {count} doc(s)");
    }
    Ok(())
}
