//! Queries on `StrColumnCodec::Auto` fields of an index with a plain segment and a dictionary
//! segment.

use std::collections::BTreeSet;
use std::ops::{Bound, RangeBounds};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use columnar::{ColumnType, StrColumnCodec};
use common::bounds::BoundsRange;
use common::TinySet;

use super::term_set_query::PlainColumnDocSet;
use super::*;
use crate::collector::{Count, DocSetCollector};
use crate::docset::ProbeCost;
use crate::indexer::NoMergePolicy;
use crate::schema::{
    BytesOptions, Field, IndexRecordOption, Schema, TantivyDocument, TextOptions, FAST, INDEXED,
    STRING, TEXT,
};
use crate::tokenizer::MAX_TOKEN_LEN;
use crate::{Index, IndexWriter, Searcher, SegmentReader, Term};

const NUM_DOCS_PER_SEGMENT: u64 = 4000;

/// The fast column and the postings of this field have different tokenizers. Both give the same
/// terms for the values of these tests.
const TOKENIZED_FIELD: &str = "str_tokenized";

const KEY_FIELDS: [&str; 5] = [
    "bytes_indexed",
    "bytes_fast",
    "str_indexed",
    "str_fast",
    TOKENIZED_FIELD,
];

const NARROW_RANGE: (Bound<&str>, Bound<&str>) =
    (Bound::Included("k00100"), Bound::Included("k00110"));

const WIDE_RANGE: (Bound<&str>, Bound<&str>) =
    (Bound::Included("k00100"), Bound::Included("k03000"));

const ONE_TERM_RANGE: (Bound<&str>, Bound<&str>) =
    (Bound::Included("k00100"), Bound::Included("k00100"));

const EMPTY_RANGE: (Bound<&str>, Bound<&str>) =
    (Bound::Included("k00100a"), Bound::Included("k00100z"));

const RANGES: [(Bound<&str>, Bound<&str>); 8] = [
    NARROW_RANGE,
    WIDE_RANGE,
    ONE_TERM_RANGE,
    EMPTY_RANGE,
    (Bound::Excluded("k00100"), Bound::Excluded("k01000")),
    (Bound::Unbounded, Bound::Included("k00500")),
    (Bound::Excluded("k03000"), Bound::Unbounded),
    (Bound::Included("a"), Bound::Included("z")),
];

/// Doc `id` has no value, one or two. The first segment has distinct values, so its columns are
/// plain. The second segment repeats 40 values, so its columns have a dictionary.
fn values_of(id: u64) -> Vec<String> {
    (0..id % 3)
        .map(|value_idx| {
            let key = if id < NUM_DOCS_PER_SEGMENT {
                2 * id + value_idx
            } else {
                (7 * id + value_idx) % 40 * 50
            };
            format!("k{key:05}")
        })
        .collect()
}

fn tag_of(id: u64) -> &'static str {
    if id.is_multiple_of(2) {
        "even"
    } else {
        "odd"
    }
}

/// About one doc in 50 has the tag `rare`.
fn is_rare(id: u64) -> bool {
    id % 50 == 7
}

fn is_deleted(id: u64) -> bool {
    id % 7 == 3
}

fn build_index() -> crate::Result<Index> {
    let mut schema_builder = Schema::builder();
    let id_field = schema_builder.add_u64_field("id", FAST | INDEXED);
    let tag_field = schema_builder.add_text_field("tag", STRING);
    let bytes_indexed = schema_builder.add_bytes_field(
        "bytes_indexed",
        BytesOptions::default()
            .set_indexed()
            .set_fast_codec(StrColumnCodec::DEFAULT_AUTO),
    );
    let bytes_fast = schema_builder.add_bytes_field(
        "bytes_fast",
        BytesOptions::default().set_fast_codec(StrColumnCodec::DEFAULT_AUTO),
    );
    let str_indexed = schema_builder.add_text_field(
        "str_indexed",
        STRING.set_fast_codec(StrColumnCodec::DEFAULT_AUTO),
    );
    let str_fast = schema_builder.add_text_field(
        "str_fast",
        TextOptions::from(FAST).set_fast_codec(StrColumnCodec::DEFAULT_AUTO),
    );
    let str_tokenized = schema_builder.add_text_field(
        TOKENIZED_FIELD,
        (TEXT | FAST).set_fast_codec(StrColumnCodec::DEFAULT_AUTO),
    );
    let index = Index::create_in_ram(schema_builder.build());
    let mut writer: IndexWriter = index.writer_for_tests()?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    for id in 0..2 * NUM_DOCS_PER_SEGMENT {
        if id == NUM_DOCS_PER_SEGMENT {
            writer.commit()?;
        }
        let mut doc = TantivyDocument::default();
        doc.add_u64(id_field, id);
        doc.add_text(tag_field, tag_of(id));
        if is_rare(id) {
            doc.add_text(tag_field, "rare");
        }
        for value in values_of(id) {
            doc.add_bytes(bytes_indexed, value.as_bytes());
            doc.add_bytes(bytes_fast, value.as_bytes());
            doc.add_text(str_indexed, &value);
            doc.add_text(str_fast, &value);
            doc.add_text(str_tokenized, &value);
        }
        writer.add_document(doc)?;
    }
    writer.commit()?;
    for id in (0..2 * NUM_DOCS_PER_SEGMENT).filter(|&id| is_deleted(id)) {
        writer.delete_term(Term::from_field_u64(id_field, id));
    }
    writer.commit()?;
    Ok(index)
}

fn key_term(schema: &Schema, field: Field, key: &str) -> Term {
    if schema.get_field_entry(field).field_type().is_bytes() {
        Term::from_field_bytes(field, key.as_bytes())
    } else {
        Term::from_field_text(field, key)
    }
}

fn segment_codec(segment_reader: &SegmentReader, field_name: &str) -> StrColumnCodec {
    let field = segment_reader.schema().get_field(field_name).unwrap();
    let column_type = if segment_reader
        .schema()
        .get_field_entry(field)
        .field_type()
        .is_bytes()
    {
        ColumnType::Bytes
    } else {
        ColumnType::Str
    };
    segment_reader
        .fast_fields()
        .dynamic_column_handle(field_name, column_type)
        .unwrap()
        .unwrap()
        .str_codec()
        .unwrap()
}

fn matching_ids(searcher: &Searcher, query: &dyn Query) -> crate::Result<BTreeSet<u64>> {
    let mut ids = BTreeSet::new();
    for doc_address in searcher.search(query, &DocSetCollector)? {
        let id_column = searcher
            .segment_reader(doc_address.segment_ord)
            .fast_fields()
            .u64("id")?;
        ids.insert(id_column.first(doc_address.doc_id).unwrap());
    }
    Ok(ids)
}

/// Checks `query` alone, with a `Must` clause on a frequent tag, and with a rare tag, against a
/// brute force.
fn check_query(
    searcher: &Searcher,
    query: Box<dyn Query>,
    matches: impl Fn(&str) -> bool,
    context: &str,
) -> crate::Result<()> {
    let is_match = |id: u64| values_of(id).iter().any(|value| matches(value));
    let expected = |keep: &dyn Fn(u64) -> bool| -> BTreeSet<u64> {
        (0..2 * NUM_DOCS_PER_SEGMENT)
            .filter(|&id| !is_deleted(id) && keep(id))
            .collect()
    };
    assert_eq!(
        matching_ids(searcher, query.as_ref())?,
        expected(&is_match),
        "{context}"
    );
    let tag_field = searcher.schema().get_field("tag").unwrap();
    let tag_query = |tag: &str| -> Box<dyn Query> {
        Box::new(TermQuery::new(
            Term::from_field_text(tag_field, tag),
            IndexRecordOption::Basic,
        ))
    };
    let only_even_query = BooleanQuery::new(vec![
        (Occur::Must, tag_query("even")),
        (Occur::Must, query.box_clone()),
    ]);
    assert_eq!(
        matching_ids(searcher, &only_even_query)?,
        expected(&|id| id.is_multiple_of(2) && is_match(id)),
        "{context}, even ids"
    );
    // The rare tag gives `query` few candidates.
    for (occur, kept_if_match) in [(Occur::Must, true), (Occur::MustNot, false)] {
        let rare_query = BooleanQuery::new(vec![
            (Occur::Must, tag_query("rare")),
            (occur, query.box_clone()),
        ]);
        assert_eq!(
            matching_ids(searcher, &rare_query)?,
            expected(&|id| is_rare(id) && is_match(id) == kept_if_match),
            "{context}, rare ids, {occur:?}"
        );
    }
    Ok(())
}

/// Accepts the values that end with `0`.
#[derive(Debug)]
struct EndsWithZero;

impl TermPredicate for EndsWithZero {
    fn filter_bytes(&self, data: &[u8], offsets: &[u32], out: &mut [TinySet]) {
        for (idx, value_bounds) in offsets.windows(2).enumerate() {
            if data[value_bounds[0] as usize..value_bounds[1] as usize].ends_with(b"0") {
                out[idx / 64].insert_mut((idx % 64) as u32);
            }
        }
    }

    fn filter_monotonic_u64s(&self, _col_type: ColumnType, _values: &[u64], _out: &mut [TinySet]) {}

    fn probe_cost(&self) -> ProbeCost {
        ProbeCost::per_doc(1)
    }
}

/// Few enough keys for a plain segment of `NUM_DOCS_PER_SEGMENT` docs to read the postings.
/// `k00100` and `k00101` are the two values of one doc of the plain segment.
fn few_keys() -> Vec<String> {
    ["k00100", "k00101", "k99999"].map(String::from).to_vec()
}

fn many_keys() -> Vec<String> {
    (0..300).map(|key| format!("k{:05}", key * 13)).collect()
}

fn check_all_queries(searcher: &Searcher) -> crate::Result<()> {
    let schema = searcher.schema();
    for field_name in KEY_FIELDS {
        let field = schema.get_field(field_name).unwrap();
        for (lower, upper) in RANGES {
            let query = RangeQuery::new(
                lower.map(|key| key_term(schema, field, key)),
                upper.map(|key| key_term(schema, field, key)),
            );
            check_query(
                searcher,
                Box::new(query),
                |value| (lower, upper).contains(&value),
                &format!("range {lower:?} {upper:?} on {field_name}"),
            )?;
        }
        for keys in [few_keys(), many_keys()] {
            let query =
                FastFieldTermSetQuery::new(keys.iter().map(|key| key_term(schema, field, key)));
            check_query(
                searcher,
                Box::new(query),
                |value| keys.iter().any(|key| key == value),
                &format!("{} keys on {field_name}", keys.len()),
            )?;
        }
        let predicate_query = TermPredicateQuery::new(field, Arc::new(EndsWithZero));
        check_query(
            searcher,
            Box::new(predicate_query.clone()),
            |value| value.ends_with('0'),
            &format!("predicate on {field_name}"),
        )?;
        let (lower, upper) = ("k00100", "k02000");
        let bounded_query = predicate_query.with_bounds(BoundsRange::new(
            Bound::Included(key_term(schema, field, lower)),
            Bound::Excluded(key_term(schema, field, upper)),
        ));
        check_query(
            searcher,
            Box::new(bounded_query),
            |value| value.ends_with('0') && (lower..upper).contains(&value),
            &format!("bounded predicate on {field_name}"),
        )?;
    }
    Ok(())
}

#[test]
fn queries_on_plain_and_dictionary_segments() -> crate::Result<()> {
    let index = build_index()?;
    let reader = index.reader()?;
    let searcher = reader.searcher();
    assert_eq!(searcher.segment_readers().len(), 2);
    for field_name in KEY_FIELDS {
        let mut codecs: Vec<StrColumnCodec> = searcher
            .segment_readers()
            .iter()
            .map(|segment_reader| segment_codec(segment_reader, field_name))
            .collect();
        codecs.sort_by_key(|codec| codec.to_string());
        assert_eq!(
            codecs,
            [StrColumnCodec::Dictionary, StrColumnCodec::Plain],
            "{field_name}"
        );
    }
    check_all_queries(&searcher)?;

    let segment_ids = index.searchable_segment_ids()?;
    let mut writer: IndexWriter = index.writer_for_tests()?;
    writer.merge(&segment_ids).wait()?;
    writer.wait_merging_threads()?;
    reader.reload()?;
    let searcher = reader.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    check_all_queries(&searcher)
}

#[test]
fn range_scorer_is_chosen_by_segment_codec() -> crate::Result<()> {
    let index = build_index()?;
    let searcher = index.reader()?.searcher();
    let schema = searcher.schema();
    for field_name in KEY_FIELDS {
        let field = schema.get_field(field_name).unwrap();
        for segment_reader in searcher.segment_readers() {
            let is_plain = segment_codec(segment_reader, field_name) == StrColumnCodec::Plain;
            for (lower, upper) in [ONE_TERM_RANGE, WIDE_RANGE, EMPTY_RANGE] {
                let weight = RangeQuery::new(
                    lower.map(|key| key_term(schema, field, key)),
                    upper.map(|key| key_term(schema, field, key)),
                )
                .weight(EnableScoring::disabled_from_searcher(&searcher))?;
                let scorer = weight.scorer(segment_reader, 1.0)?;
                // A `Str` value can have no term, so only a `Bytes` field reads the postings.
                let reads_postings =
                    is_plain && field_name == "bytes_indexed" && (lower, upper) != WIDE_RANGE;
                let context = format!("{field_name}, {lower:?} {upper:?}, plain {is_plain}");
                assert_eq!(
                    scorer.is::<ConstScorer<BitSetDocSet>>(),
                    reads_postings,
                    "{context}"
                );
                assert_eq!(
                    scorer.is::<ConstScorer<PlainColumnDocSet>>(),
                    is_plain && !reads_postings,
                    "{context}"
                );
            }
        }
    }
    Ok(())
}

/// A `Str` value longer than `MAX_TOKEN_LEN` has no term, and a `Bytes` value has a cut term.
#[test]
fn range_finds_a_value_longer_than_max_token_len() -> crate::Result<()> {
    let mut schema_builder = Schema::builder();
    let plain = StrColumnCodec::Plain;
    let str_field = schema_builder.add_text_field("str", STRING.set_fast_codec(plain));
    let bytes_options = BytesOptions::default().set_indexed();
    let bytes_field = schema_builder.add_bytes_field("bytes", bytes_options.set_fast_codec(plain));
    let index = Index::create_in_ram(schema_builder.build());
    let mut writer: IndexWriter = index.writer_for_tests()?;
    let long_value = "z".repeat(MAX_TOKEN_LEN + 10);
    // With 40 docs, the postings of one term cost less than a scan.
    for id in 0..40 {
        let value = if id == 7 {
            long_value.clone()
        } else {
            format!("k{id:02}")
        };
        let mut doc = TantivyDocument::default();
        doc.add_text(str_field, &value);
        doc.add_bytes(bytes_field, value.as_bytes());
        writer.add_document(doc)?;
    }
    writer.commit()?;
    let searcher = index.reader()?.searcher();
    for field in [str_field, bytes_field] {
        for lower in ["y", long_value.as_str()] {
            let lower_term = key_term(searcher.schema(), field, lower);
            let query = RangeQuery::new(Bound::Included(lower_term), Bound::Unbounded);
            let context = format!("{field:?}, lower bound of {} bytes", lower.len());
            assert_eq!(searcher.search(&query, &Count)?, 1, "{context}");
        }
    }
    Ok(())
}

/// Returns the strategy tag that `weight` records for `num_candidates` candidates.
fn tag_for_candidates(
    weight: &dyn Weight,
    sink: &AtomicU8,
    segment_reader: &SegmentReader,
    num_candidates: u32,
) -> crate::Result<u8> {
    let candidate_hint = CandidateHint::Pruned {
        upper_bound: num_candidates,
    };
    sink.store(u8::MAX, Ordering::Relaxed);
    weight.scorer_for_candidates_unpositioned(segment_reader, 1.0, candidate_hint)?;
    Ok(sink.load(Ordering::Relaxed))
}

/// Returns the plain segment of `bytes_indexed`.
fn plain_segment(searcher: &Searcher) -> &SegmentReader {
    searcher
        .segment_readers()
        .iter()
        .find(|segment_reader| {
            segment_codec(segment_reader, "bytes_indexed") == StrColumnCodec::Plain
        })
        .unwrap()
}

#[test]
fn plain_predicate_with_candidates_costs_the_values_it_reads() -> crate::Result<()> {
    let index = build_index()?;
    let searcher = index.reader()?.searcher();
    let schema = searcher.schema();
    let field = schema.get_field("bytes_indexed")?;
    let segment_reader = plain_segment(&searcher);
    let sink = Arc::new(AtomicU8::new(u8::MAX));
    let strategy_config = TermSetStrategyConfig {
        strategy_sink: Some(Arc::clone(&sink)),
        ..Default::default()
    };
    let weight = |upper: &str| {
        TermPredicateQuery::new(field, Arc::new(EndsWithZero))
            .with_bounds(BoundsRange::new(
                Bound::Included(key_term(schema, field, "k00100")),
                Bound::Excluded(key_term(schema, field, upper)),
            ))
            .with_strategy_config(strategy_config.clone())
            .weight(EnableScoring::disabled_from_searcher(&searcher))
    };
    // About 100 terms are within the narrow bounds, and about 950 within the wide bounds.
    let (narrow, wide) = (weight("k00300")?, weight("k02000")?);
    // A load of the fixed blocks costs more than the postings of the narrow bounds, and less than
    // those of the wide bounds.
    let tag = tag_for_candidates(narrow.as_ref(), &sink, segment_reader, 60)?;
    assert!(
        [StrategyTag::Bitset as u8, StrategyTag::Automaton as u8].contains(&tag),
        "{tag}"
    );
    for num_candidates in [1, 60] {
        assert_eq!(
            tag_for_candidates(wide.as_ref(), &sink, segment_reader, num_candidates)?,
            StrategyTag::Linear as u8,
            "{num_candidates}"
        );
    }
    Ok(())
}
