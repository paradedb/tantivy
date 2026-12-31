use itertools::Itertools;
use proptest::collection::vec;
use proptest::prelude::*;

use super::*;
use crate::columnar::{ColumnarReader, MergeRowOrder, StackMergeOrder, merge_columnar};
use crate::{Cardinality, ColumnarWriter, DynamicColumn, HasAssociatedColumnType, RowId};

fn make_columnar<T: Into<NumericalValue> + HasAssociatedColumnType + Copy>(
    column_name: &str,
    vals: &[T],
) -> ColumnarReader {
    let mut dataframe_writer = ColumnarWriter::default();
    dataframe_writer.record_column_type(column_name, T::column_type(), false);
    for (row_id, val) in vals.iter().copied().enumerate() {
        dataframe_writer.record_numerical(row_id as RowId, column_name, val.into());
    }
    let mut buffer: Vec<u8> = Vec::new();
    dataframe_writer
        .serialize(
            vals.len() as RowId,
            None,
            &crate::DEFAULT_CODEC_TYPES,
            &mut buffer,
        )
        .unwrap();
    ColumnarReader::open(buffer).unwrap()
}

#[test]
fn test_column_coercion_to_u64() {
    // i64 type
    let columnar1 = make_columnar("numbers", &[1i64]);
    // u64 type
    let columnar2 = make_columnar("numbers", &[u64::MAX]);
    let columnars = &[&columnar1, &columnar2];
    let column_map: HashMap<(String, ColumnTypeCategory), GroupedColumnsHandle> =
        group_columns_for_merge(columnars, &[]).unwrap();
    assert_eq!(column_map.len(), 1);
    assert!(column_map.contains_key(&("numbers".to_string(), ColumnTypeCategory::Numerical)));
}

#[test]
fn test_column_coercion_to_i64() {
    let columnar1 = make_columnar("numbers", &[-1i64]);
    let columnar2 = make_columnar("numbers", &[2u64]);
    let columnars = &[&columnar1, &columnar2];
    let column_map: HashMap<(String, ColumnTypeCategory), GroupedColumnsHandle> =
        group_columns_for_merge(columnars, &[]).unwrap();
    assert_eq!(column_map.len(), 1);
    assert!(column_map.contains_key(&("numbers".to_string(), ColumnTypeCategory::Numerical)));
}

//#[test]
// fn test_impossible_coercion_returns_an_error() {
// let columnar1 = make_columnar("numbers", &[u64::MAX]);
// let merge_order = StackMergeOrder::stack(&[&columnar1]).into();
// let group_error = group_columns_for_merge_iter(
//&[&columnar1],
//&[("numbers".to_string(), ColumnType::I64)],
//&merge_order,
//)
//.unwrap_err();
// assert_eq!(group_error.kind(), io::ErrorKind::InvalidInput);
//}

#[test]
fn test_group_columns_with_required_column() {
    let columnar1 = make_columnar("numbers", &[1i64]);
    let columnar2 = make_columnar("numbers", &[2u64]);
    let columnars = &[&columnar1, &columnar2];
    let column_map: HashMap<(String, ColumnTypeCategory), GroupedColumnsHandle> =
        group_columns_for_merge(
            columnars,
            &[("numbers".to_string(), ColumnTypeAndCodec::U64)],
        )
        .unwrap();
    assert_eq!(column_map.len(), 1);
    assert!(column_map.contains_key(&("numbers".to_string(), ColumnTypeCategory::Numerical)));
}

#[test]
fn test_merge_generated_tie_breaker_columns_stays_small() {
    fn make_tie_breaker_columnar(num_docs: u32) -> ColumnarReader {
        let mut writer = ColumnarWriter::default();
        writer.record_tie_breaker_column("tie");
        let mut buffer = Vec::new();
        writer
            .serialize(num_docs, None, &crate::DEFAULT_CODEC_TYPES, &mut buffer)
            .unwrap();
        assert!(
            buffer.len() <= 128,
            "input columnar is {} bytes",
            buffer.len()
        );
        ColumnarReader::open(buffer).unwrap()
    }

    let columnars: Vec<ColumnarReader> =
        (0..4).map(|_| make_tie_breaker_columnar(250_000)).collect();
    let columnar_refs: Vec<&ColumnarReader> = columnars.iter().collect();
    let mut buffer = Vec::new();
    merge_columnar(
        &columnar_refs,
        &[("tie".to_string(), ColumnType::I64)],
        StackMergeOrder::stack(&columnar_refs).into(),
        &crate::DEFAULT_CODEC_TYPES,
        &mut buffer,
        || false,
    )
    .unwrap();

    assert!(
        buffer.len() <= 45_000,
        "merged columnar is {} bytes",
        buffer.len()
    );
    let merged = ColumnarReader::open(buffer).unwrap();
    let DynamicColumn::I64(column) = merged.read_columns("tie").unwrap()[0].open().unwrap() else {
        panic!("expected an i64 tie-breaker column");
    };
    assert_eq!(merged.num_docs(), 1_000_000);
    assert_eq!(column.get_cardinality(), Cardinality::Full);
    for split_start in (0..1_000_000).step_by(250_000) {
        for doc in split_start + 1..split_start + 250_000 {
            assert_eq!(column.first(doc), Some(column.first(doc - 1).unwrap() + 1));
        }
    }
}

#[test]
fn test_group_columns_required_column_with_no_existing_columns() {
    let columnar1 = make_columnar("numbers", &[2u64]);
    let columnar2 = make_columnar("numbers", &[2u64]);
    let columnars = &[&columnar1, &columnar2];
    let column_map: HashMap<_, _> = group_columns_for_merge(
        columnars,
        &[(
            "required_col".to_string(),
            ColumnTypeAndCodec::Str(StrColumnCodec::Dictionary),
        )],
    )
    .unwrap();
    assert_eq!(column_map.len(), 2);
    let columns = &column_map
        .get(&("required_col".to_string(), ColumnTypeCategory::Str))
        .unwrap()
        .columns;
    assert_eq!(columns.len(), 2);
    assert!(columns[0].is_none());
    assert!(columns[1].is_none());
}

#[test]
fn test_group_columns_required_column_is_above_all_columns_have_the_same_type_rule() {
    let columnar1 = make_columnar("numbers", &[2i64]);
    let columnar2 = make_columnar("numbers", &[2i64]);
    let columnars = &[&columnar1, &columnar2];
    let column_map: HashMap<(String, ColumnTypeCategory), GroupedColumnsHandle> =
        group_columns_for_merge(
            columnars,
            &[("numbers".to_string(), ColumnTypeAndCodec::U64)],
        )
        .unwrap();
    assert_eq!(column_map.len(), 1);
    assert!(column_map.contains_key(&("numbers".to_string(), ColumnTypeCategory::Numerical)));
}

#[test]
fn test_missing_column() {
    let columnar1 = make_columnar("numbers", &[-1i64]);
    let columnar2 = make_columnar("numbers2", &[2u64]);
    let columnars = &[&columnar1, &columnar2];
    let column_map: HashMap<(String, ColumnTypeCategory), GroupedColumnsHandle> =
        group_columns_for_merge(columnars, &[]).unwrap();
    assert_eq!(column_map.len(), 2);
    assert!(column_map.contains_key(&("numbers".to_string(), ColumnTypeCategory::Numerical)));
    {
        let columns = &column_map
            .get(&("numbers".to_string(), ColumnTypeCategory::Numerical))
            .unwrap()
            .columns;
        assert!(columns[0].is_some());
        assert!(columns[1].is_none());
    }
    {
        let columns = &column_map
            .get(&("numbers2".to_string(), ColumnTypeCategory::Numerical))
            .unwrap()
            .columns;
        assert!(columns[0].is_none());
        assert!(columns[1].is_some());
    }
}

fn make_numerical_columnar_multiple_columns(
    columns: &[(&str, &[&[NumericalValue]])],
) -> ColumnarReader {
    let mut dataframe_writer = ColumnarWriter::default();
    for (column_name, column_values) in columns {
        for (row_id, vals) in column_values.iter().enumerate() {
            for val in vals.iter() {
                dataframe_writer.record_numerical(row_id as u32, column_name, *val);
            }
        }
    }
    let num_rows = columns
        .iter()
        .map(|(_, val_rows)| val_rows.len() as RowId)
        .max()
        .unwrap_or(0u32);
    let mut buffer: Vec<u8> = Vec::new();
    dataframe_writer
        .serialize(num_rows, None, &crate::DEFAULT_CODEC_TYPES, &mut buffer)
        .unwrap();
    ColumnarReader::open(buffer).unwrap()
}

/// All byte columns are using dictionary encoding.
#[track_caller]
fn make_byte_columnar_multiple_columns(
    columns: &[(&str, &[&[&[u8]]])],
    num_rows: u32,
) -> ColumnarReader {
    let mut dataframe_writer = ColumnarWriter::default();
    for (column_name, column_values) in columns {
        assert_eq!(
            column_values.len(),
            num_rows as usize,
            "All columns must have `{num_rows}` rows"
        );
        for (row_id, vals) in column_values.iter().enumerate() {
            for val in vals.iter() {
                dataframe_writer.record_bytes(row_id as u32, column_name, val);
            }
        }
    }
    let mut buffer: Vec<u8> = Vec::new();
    dataframe_writer
        .serialize(num_rows, None, &crate::DEFAULT_CODEC_TYPES, &mut buffer)
        .unwrap();
    ColumnarReader::open(buffer).unwrap()
}

/// Builds a columnar with a single `Str` column, with `rows` the values of each row.
fn make_text_columnar_single_column(
    column_name: &str,
    codec: StrColumnCodec,
    rows: &[&[&str]],
) -> ColumnarReader {
    let mut columnar_writer = ColumnarWriter::default();
    // The codec must be set before the values are recorded.
    columnar_writer.set_str_column_codec(column_name, ColumnType::Str, codec);
    for (row_id, row_values) in rows.iter().enumerate() {
        for value in row_values.iter() {
            columnar_writer.record_str(row_id as RowId, column_name, value);
        }
    }
    let mut buffer: Vec<u8> = Vec::new();
    columnar_writer
        .serialize(
            rows.len() as RowId,
            None,
            &crate::DEFAULT_CODEC_TYPES,
            &mut buffer,
        )
        .unwrap();
    ColumnarReader::open(buffer).unwrap()
}

#[test]
fn test_merge_columnar_numbers() {
    let columnar1 =
        make_numerical_columnar_multiple_columns(&[("numbers", &[&[NumericalValue::from(-1f64)]])]);
    let columnar2 = make_numerical_columnar_multiple_columns(&[(
        "numbers",
        &[&[], &[NumericalValue::from(-3f64)]],
    )]);
    let mut buffer = Vec::new();
    let columnars = &[&columnar1, &columnar2];
    let stack_merge_order = StackMergeOrder::stack(columnars);
    crate::columnar::merge_columnar(
        columnars,
        &[],
        MergeRowOrder::Stack(stack_merge_order),
        &crate::DEFAULT_CODEC_TYPES,
        &mut buffer,
        || false,
    )
    .unwrap();
    let columnar_reader = ColumnarReader::open(buffer).unwrap();
    assert_eq!(columnar_reader.num_docs(), 3);
    assert_eq!(columnar_reader.num_columns(), 1);
    let cols = columnar_reader.read_columns("numbers").unwrap();
    let dynamic_column = cols[0].open().unwrap();
    let DynamicColumn::F64(vals) = dynamic_column else {
        panic!()
    };
    assert_eq!(vals.get_cardinality(), Cardinality::Optional);
    assert_eq!(vals.first(0u32), Some(-1f64));
    assert_eq!(vals.first(1u32), None);
    assert_eq!(vals.first(2u32), Some(-3f64));
}

#[test]
fn test_merge_columnar_texts() {
    let columnar1 =
        make_text_columnar_single_column("texts", StrColumnCodec::Dictionary, &[&["a"]]);
    let columnar2 =
        make_text_columnar_single_column("texts", StrColumnCodec::Dictionary, &[&[], &["b"]]);
    let mut buffer = Vec::new();
    let columnars = &[&columnar1, &columnar2];
    let stack_merge_order = StackMergeOrder::stack(columnars);
    crate::columnar::merge_columnar(
        columnars,
        &[],
        MergeRowOrder::Stack(stack_merge_order),
        &crate::DEFAULT_CODEC_TYPES,
        &mut buffer,
        || false,
    )
    .unwrap();
    let columnar_reader = ColumnarReader::open(buffer).unwrap();
    assert_eq!(columnar_reader.num_docs(), 3);
    assert_eq!(columnar_reader.num_columns(), 1);
    let cols = columnar_reader.read_columns("texts").unwrap();
    let dynamic_column = cols[0].open().unwrap();
    let DynamicColumn::Str(vals) = dynamic_column else {
        panic!()
    };
    assert_eq!(vals.ords().get_cardinality(), Cardinality::Optional);

    let get_str_for_ord = |ord| {
        let mut out = String::new();
        vals.ord_to_str(ord, &mut out).unwrap();
        out
    };

    assert_eq!(vals.dictionary.num_terms(), 2);
    assert_eq!(get_str_for_ord(0), "a");
    assert_eq!(get_str_for_ord(1), "b");

    let get_str_for_row = |row_id| {
        let term_ords: Vec<u64> = vals.term_ords(row_id).collect();
        assert!(term_ords.len() <= 1);
        let mut out = String::new();
        if term_ords.len() == 1 {
            vals.ord_to_str(term_ords[0], &mut out).unwrap();
        }
        out
    };

    assert_eq!(get_str_for_row(0), "a");
    assert_eq!(get_str_for_row(1), "");
    assert_eq!(get_str_for_row(2), "b");
}

#[test]
fn test_merge_columnar_byte() {
    let columnar1 = make_byte_columnar_multiple_columns(&[("bytes", &[&[b"bbbb"], &[b"baaa"]])], 2);
    let columnar2 = make_byte_columnar_multiple_columns(&[("bytes", &[&[], &[b"a"]])], 2);
    let mut buffer = Vec::new();
    let columnars = &[&columnar1, &columnar2];
    let stack_merge_order = StackMergeOrder::stack(columnars);
    crate::columnar::merge_columnar(
        columnars,
        &[],
        MergeRowOrder::Stack(stack_merge_order),
        &crate::DEFAULT_CODEC_TYPES,
        &mut buffer,
        || false,
    )
    .unwrap();
    let columnar_reader = ColumnarReader::open(buffer).unwrap();
    assert_eq!(columnar_reader.num_docs(), 4);
    assert_eq!(columnar_reader.num_columns(), 1);
    let cols = columnar_reader.read_columns("bytes").unwrap();
    let dynamic_column = cols[0].open().unwrap();
    let DynamicColumn::Bytes(vals) = dynamic_column else {
        panic!()
    };
    let get_bytes_for_ord = |ord| {
        let mut out = Vec::new();
        vals.ord_to_bytes(ord, &mut out).unwrap();
        out
    };

    assert_eq!(vals.dictionary.num_terms(), 3);
    assert_eq!(get_bytes_for_ord(0), b"a");
    assert_eq!(get_bytes_for_ord(1), b"baaa");
    assert_eq!(get_bytes_for_ord(2), b"bbbb");

    let get_bytes_for_row = |row_id| {
        let term_ords: Vec<u64> = vals.term_ords(row_id).collect();
        assert!(term_ords.len() <= 1);
        let mut out = Vec::new();
        if term_ords.len() == 1 {
            vals.ord_to_bytes(term_ords[0], &mut out).unwrap();
        }
        out
    };

    assert_eq!(get_bytes_for_row(0), b"bbbb");
    assert_eq!(get_bytes_for_row(1), b"baaa");
    assert_eq!(get_bytes_for_row(2), b"");
    assert_eq!(get_bytes_for_row(3), b"a");
}

#[test]
fn test_merge_columnar_byte_with_missing() {
    let columnar1 = make_byte_columnar_multiple_columns(&[], 3);
    let columnar2 = make_byte_columnar_multiple_columns(&[("col", &[&[b"b"], &[]])], 2);
    let columnar3 = make_byte_columnar_multiple_columns(
        &[
            ("col", &[&[], &[b"b"], &[b"a", b"b"]]),
            ("col2", &[&[b"hello"], &[], &[b"a", b"b"]]),
        ],
        3,
    );
    let mut buffer = Vec::new();
    let columnars = &[&columnar1, &columnar2, &columnar3];
    let stack_merge_order = StackMergeOrder::stack(columnars);
    crate::columnar::merge_columnar(
        columnars,
        &[],
        MergeRowOrder::Stack(stack_merge_order),
        &crate::DEFAULT_CODEC_TYPES,
        &mut buffer,
        || false,
    )
    .unwrap();
    let columnar_reader = ColumnarReader::open(buffer).unwrap();
    assert_eq!(columnar_reader.num_docs(), 3 + 2 + 3);
    assert_eq!(columnar_reader.num_columns(), 2);
    let cols = columnar_reader.read_columns("col").unwrap();
    let dynamic_column = cols[0].open().unwrap();
    let DynamicColumn::Bytes(vals) = dynamic_column else {
        panic!()
    };
    let get_bytes_for_ord = |ord| {
        let mut out = Vec::new();
        vals.ord_to_bytes(ord, &mut out).unwrap();
        out
    };
    assert_eq!(vals.dictionary.num_terms(), 2);
    assert_eq!(get_bytes_for_ord(0), b"a");
    assert_eq!(get_bytes_for_ord(1), b"b");
    let get_bytes_for_row = |row_id| {
        let terms: Vec<Vec<u8>> = vals
            .term_ords(row_id)
            .map(|term_ord| {
                let mut out = Vec::new();
                vals.ord_to_bytes(term_ord, &mut out).unwrap();
                out
            })
            .collect();
        terms
    };
    assert!(get_bytes_for_row(0).is_empty());
    assert!(get_bytes_for_row(1).is_empty());
    assert!(get_bytes_for_row(2).is_empty());
    assert_eq!(get_bytes_for_row(3), vec![b"b".to_vec()]);
    assert!(get_bytes_for_row(4).is_empty());
    assert!(get_bytes_for_row(5).is_empty());
    assert_eq!(get_bytes_for_row(6), vec![b"b".to_vec()]);
    assert_eq!(get_bytes_for_row(7), vec![b"a".to_vec(), b"b".to_vec()]);
}

#[test]
fn test_merge_columnar_different_types() {
    let columnar1 =
        make_text_columnar_single_column("mixed", StrColumnCodec::Dictionary, &[&["a"]]);
    let columnar2 =
        make_text_columnar_single_column("mixed", StrColumnCodec::Dictionary, &[&[], &["b"]]);
    let columnar3 = make_columnar("mixed", &[1i64]);
    let mut buffer = Vec::new();
    let columnars = &[&columnar1, &columnar2, &columnar3];
    let stack_merge_order = StackMergeOrder::stack(columnars);
    crate::columnar::merge_columnar(
        columnars,
        &[],
        MergeRowOrder::Stack(stack_merge_order),
        &crate::DEFAULT_CODEC_TYPES,
        &mut buffer,
        || false,
    )
    .unwrap();
    let columnar_reader = ColumnarReader::open(buffer).unwrap();
    assert_eq!(columnar_reader.num_docs(), 4);
    assert_eq!(columnar_reader.num_columns(), 2);
    let cols = columnar_reader.read_columns("mixed").unwrap();

    // numeric column
    let dynamic_column = cols[0].open().unwrap();
    let DynamicColumn::I64(vals) = dynamic_column else {
        panic!()
    };
    assert_eq!(vals.get_cardinality(), Cardinality::Optional);
    assert_eq!(vals.values_for_doc(0).collect_vec(), Vec::<i64>::new());
    assert_eq!(vals.values_for_doc(1).collect_vec(), Vec::<i64>::new());
    assert_eq!(vals.values_for_doc(2).collect_vec(), Vec::<i64>::new());
    assert_eq!(vals.values_for_doc(3).collect_vec(), vec![1]);
    assert_eq!(vals.values_for_doc(4).collect_vec(), Vec::<i64>::new());

    // text column
    let dynamic_column = cols[1].open().unwrap();
    let DynamicColumn::Str(vals) = dynamic_column else {
        panic!()
    };
    assert_eq!(vals.ords().get_cardinality(), Cardinality::Optional);
    let get_str_for_ord = |ord| {
        let mut out = String::new();
        vals.ord_to_str(ord, &mut out).unwrap();
        out
    };

    assert_eq!(vals.dictionary.num_terms(), 2);
    assert_eq!(get_str_for_ord(0), "a");
    assert_eq!(get_str_for_ord(1), "b");

    let get_str_for_row = |row_id| {
        let term_ords: Vec<String> = vals
            .term_ords(row_id)
            .map(|el| {
                let mut out = String::new();
                vals.ord_to_str(el, &mut out).unwrap();
                out
            })
            .collect();
        term_ords
    };

    assert_eq!(get_str_for_row(0), vec!["a".to_string()]);
    assert_eq!(get_str_for_row(1), Vec::<String>::new());
    assert_eq!(get_str_for_row(2), vec!["b".to_string()]);
    assert_eq!(get_str_for_row(3), Vec::<String>::new());
}

#[test]
fn test_merge_columnar_different_empty_cardinality() {
    let columnar1 =
        make_text_columnar_single_column("mixed", StrColumnCodec::Dictionary, &[&["a"]]);
    let columnar2 = make_columnar("mixed", &[1i64]);
    let mut buffer = Vec::new();
    let columnars = &[&columnar1, &columnar2];
    let stack_merge_order = StackMergeOrder::stack(columnars);
    crate::columnar::merge_columnar(
        columnars,
        &[],
        MergeRowOrder::Stack(stack_merge_order),
        &crate::DEFAULT_CODEC_TYPES,
        &mut buffer,
        || false,
    )
    .unwrap();
    let columnar_reader = ColumnarReader::open(buffer).unwrap();
    assert_eq!(columnar_reader.num_docs(), 2);
    assert_eq!(columnar_reader.num_columns(), 2);
    let cols = columnar_reader.read_columns("mixed").unwrap();

    // numeric column
    let dynamic_column = cols[0].open().unwrap();
    assert_eq!(dynamic_column.get_cardinality(), Cardinality::Optional);

    // text column
    let dynamic_column = cols[1].open().unwrap();
    assert_eq!(dynamic_column.get_cardinality(), Cardinality::Optional);
}

#[derive(Debug, Clone)]
struct ColumnSpec {
    column_name: String,
    /// (row_id, term)
    terms: Vec<(RowId, Vec<u8>)>,
}

#[derive(Clone, Debug)]
struct ColumnarSpec {
    columns: Vec<ColumnSpec>,
}

/// Generate a random (row_id, term) pair:
///  - row_id in [0..10]
///  - term is either from POSSIBLE_TERMS or random bytes
fn rowid_and_term_strategy() -> impl Strategy<Value = (RowId, Vec<u8>)> {
    const POSSIBLE_TERMS: &[&[u8]] = &[b"a", b"b", b"allo"];

    let term_strat = prop_oneof![
        // pick from the fixed list
        (0..POSSIBLE_TERMS.len()).prop_map(|i| POSSIBLE_TERMS[i].to_vec()),
        // or random bytes (length 0..10)
        prop::collection::vec(any::<u8>(), 0..10),
    ];

    (0u32..11, term_strat)
}

/// Generate one ColumnSpec, with a random name and a random list of (row_id, term).
/// We sort it by row_id so that data is in ascending order.
fn column_spec_strategy() -> impl Strategy<Value = ColumnSpec> {
    let column_name = prop_oneof![
        Just("col".to_string()),
        Just("col2".to_string()),
        "col.*".prop_map(|s| s),
    ];

    // We'll produce 0..8 (rowid,term) entries for this column
    let data_strat = vec(rowid_and_term_strategy(), 0..8).prop_map(|mut pairs| {
        // Sort by row_id
        pairs.sort_by_key(|(row_id, _)| *row_id);
        pairs
    });

    (column_name, data_strat).prop_map(|(name, data)| ColumnSpec {
        column_name: name,
        terms: data,
    })
}

/// Strategy to generate an ColumnarSpec
fn columnar_strategy() -> impl Strategy<Value = ColumnarSpec> {
    vec(column_spec_strategy(), 0..3).prop_map(|columns| ColumnarSpec { columns })
}

/// Strategy to generate multiple ColumnarSpecs, each of which we will treat
/// as one "columnar" to be merged together.
fn columnars_strategy() -> impl Strategy<Value = Vec<ColumnarSpec>> {
    vec(columnar_strategy(), 1..4)
}

/// Build a `ColumnarReader` from a `ColumnarSpec`
fn build_columnar(spec: &ColumnarSpec) -> ColumnarReader {
    let mut writer = ColumnarWriter::default();
    let mut max_row_id = 0;
    for col in &spec.columns {
        for &(row_id, ref term) in &col.terms {
            writer.record_bytes(row_id, &col.column_name, term);
            max_row_id = max_row_id.max(row_id);
        }
    }

    let mut buffer = Vec::new();
    writer
        .serialize(
            max_row_id + 1,
            None,
            &crate::DEFAULT_CODEC_TYPES,
            &mut buffer,
        )
        .unwrap();
    ColumnarReader::open(buffer).unwrap()
}

proptest! {
    // We just test that the merge_columnar function doesn't crash.
    #![proptest_config(ProptestConfig::with_cases(256))]
    #[test]
    fn test_merge_columnar_bytes_no_crash(columnars in columnars_strategy(), second_merge_columnars in columnars_strategy()) {
        let columnars: Vec<ColumnarReader> = columnars.iter()
            .map(build_columnar)
            .collect();

        let mut out = Vec::new();
        let columnar_refs: Vec<&ColumnarReader> = columnars.iter().collect();
        let stack_merge_order = StackMergeOrder::stack(&columnar_refs);
        merge_columnar(
            &columnar_refs,
            &[],
            MergeRowOrder::Stack(stack_merge_order),
            &crate::DEFAULT_CODEC_TYPES,
            &mut out,
            || false,
        ).unwrap();

        let merged_reader = ColumnarReader::open(out).unwrap();

        // Merge the second set of columnars with the result of the first merge
        let mut columnars: Vec<ColumnarReader> = second_merge_columnars.iter()
            .map(build_columnar)
            .collect();
        columnars.push(merged_reader);
        let mut out = Vec::new();
        let columnar_refs: Vec<&ColumnarReader> = columnars.iter().collect();
        let stack_merge_order = StackMergeOrder::stack(&columnar_refs);
        merge_columnar(
            &columnar_refs,
            &[],
            MergeRowOrder::Stack(stack_merge_order),
            &crate::DEFAULT_CODEC_TYPES,
            &mut out,
            || false,
        ).unwrap();

    }
}

#[cfg(feature = "plain_codec")]
mod plain {
    use super::*;
    use crate::{PlainBytesColumn, RowAddr, StrColumnCodec};

    fn merge(
        columnars: &[&ColumnarReader],
        required_columns: &[(String, ColumnTypeAndCodec)],
        merge_row_order: MergeRowOrder,
    ) -> ColumnarReader {
        let mut buffer: Vec<u8> = Vec::new();
        crate::columnar::merge_columnar_with_codecs(
            columnars,
            required_columns,
            merge_row_order,
            &crate::DEFAULT_CODEC_TYPES,
            crate::DEFAULT_MAX_CODEC_CONVERSION_BYTES,
            &mut buffer,
            || false,
        )
        .unwrap();
        ColumnarReader::open(buffer).unwrap()
    }

    fn stack(columnars: &[&ColumnarReader]) -> MergeRowOrder {
        MergeRowOrder::Stack(StackMergeOrder::stack(columnars))
    }

    /// Returns the values of each row of the plain `Str` column `column_name`.
    fn plain_str_values(columnar: &ColumnarReader, column_name: &str) -> Vec<Vec<String>> {
        let handles = columnar.read_columns(column_name).unwrap();
        assert_eq!(handles.len(), 1);
        let DynamicColumn::PlainStr(plain_str_column) = handles[0].open().unwrap() else {
            panic!("expected a plain str column");
        };
        let plain_bytes_column = PlainBytesColumn::from(plain_str_column);
        let mut reader = plain_bytes_column.reader();
        let mut values_per_row: Vec<Vec<String>> = Vec::with_capacity(columnar.num_docs() as usize);
        for row_id in 0..columnar.num_docs() {
            let mut row_values: Vec<String> = Vec::new();
            reader
                .for_each_value(row_id, |value| {
                    row_values.push(String::from_utf8(value.to_vec()).unwrap())
                })
                .unwrap();
            values_per_row.push(row_values);
        }
        values_per_row
    }

    fn to_strings(values_per_row: &[&[&str]]) -> Vec<Vec<String>> {
        values_per_row
            .iter()
            .map(|row_values| row_values.iter().map(|value| value.to_string()).collect())
            .collect()
    }

    #[test]
    fn test_merge_columnar_plain_with_dictionary_column() {
        let plain_columnar =
            make_text_columnar_single_column("texts", StrColumnCodec::Plain, &[&["a"]]);
        let dictionary_columnar =
            make_text_columnar_single_column("texts", StrColumnCodec::Dictionary, &[&["b"]]);
        let columnars = &[&plain_columnar, &dictionary_columnar];
        let merged = merge(columnars, &[], stack(columnars));
        assert_eq!(merged.num_docs(), 2);
        assert_eq!(
            plain_str_values(&merged, "texts"),
            to_strings(&[&["a"], &["b"]])
        );
    }

    #[test]
    fn test_merge_columnar_plain_stacked_multivalued_and_missing() {
        let columnar1 = make_text_columnar_single_column(
            "texts",
            StrColumnCodec::Plain,
            &[&["a", "b"], &[], &["c"]],
        );
        // No `texts` column at all.
        let columnar2 = make_text_columnar_single_column(
            "other",
            StrColumnCodec::Dictionary,
            &[&["x"], &["y"]],
        );
        let columnar3 = make_text_columnar_single_column(
            "texts",
            StrColumnCodec::Plain,
            &[&["d"], &["e", "e", "f"]],
        );
        let columnars = &[&columnar1, &columnar2, &columnar3];
        let merged = merge(columnars, &[], stack(columnars));
        assert_eq!(merged.num_docs(), 7);
        assert_eq!(
            plain_str_values(&merged, "texts"),
            to_strings(&[&["a", "b"], &[], &["c"], &[], &[], &["d"], &["e", "e", "f"]])
        );
    }

    #[test]
    fn test_merge_columnar_plain_shuffled_with_deletes() {
        let columnar1 = make_text_columnar_single_column(
            "texts",
            StrColumnCodec::Plain,
            &[&["a0"], &["a1", "a1bis"], &["a2"], &["a3", "a3bis"]],
        );
        let columnar2 = make_text_columnar_single_column(
            "texts",
            StrColumnCodec::Dictionary,
            &[&["b0"], &[], &["b2"], &["b3", "b3bis"]],
        );
        let columnars = &[&columnar1, &columnar2];
        // Rows 1 and 3 of columnar 1 and row 0 of columnar 2 are deleted. Rows are interleaved.
        let new_to_old_row_addrs: Vec<RowAddr> = [(1, 2), (1, 3), (0, 2), (1, 1), (0, 0)]
            .into_iter()
            .map(|(segment_ord, row_id)| RowAddr {
                segment_ord,
                row_id,
            })
            .collect();
        let shuffle_merge_order = ShuffleMergeOrder::for_test(&[4, 4], new_to_old_row_addrs);
        let merged = merge(columnars, &[], MergeRowOrder::Shuffled(shuffle_merge_order));
        assert_eq!(merged.num_docs(), 5);
        assert_eq!(
            plain_str_values(&merged, "texts"),
            to_strings(&[&["b2"], &["b3", "b3bis"], &["a2"], &[], &["a0"]])
        );
    }

    #[test]
    fn test_merge_columnar_plain_many_blocks() {
        // Each input has more values than a block can hold.
        let num_rows: usize = 120_000;
        let make_columnar = |prefix: &str| {
            let values: Vec<String> = (0..num_rows).map(|i| format!("{prefix}{i}")).collect();
            let mut columnar_writer = ColumnarWriter::default();
            columnar_writer.set_str_column_codec("texts", ColumnType::Str, StrColumnCodec::Plain);
            for (row_id, value) in values.iter().enumerate() {
                columnar_writer.record_str(row_id as RowId, "texts", value);
            }
            let mut buffer: Vec<u8> = Vec::new();
            columnar_writer
                .serialize(
                    num_rows as RowId,
                    None,
                    &crate::DEFAULT_CODEC_TYPES,
                    &mut buffer,
                )
                .unwrap();
            ColumnarReader::open(buffer).unwrap()
        };
        let columnar1 = make_columnar("left");
        let columnar2 = make_columnar("right");
        let columnars = &[&columnar1, &columnar2];
        let merged = merge(columnars, &[], stack(columnars));
        let values_per_row = plain_str_values(&merged, "texts");
        assert_eq!(values_per_row.len(), 2 * num_rows);
        for (row_id, row_values) in values_per_row.iter().enumerate() {
            let expected = if row_id < num_rows {
                format!("left{row_id}")
            } else {
                format!("right{}", row_id - num_rows)
            };
            assert_eq!(row_values, &vec![expected]);
        }
    }

    #[test]
    fn test_merge_columnar_required_plain_without_input() {
        let columnar1 =
            make_text_columnar_single_column("other", StrColumnCodec::Dictionary, &[&["x"]]);
        let columnar2 =
            make_text_columnar_single_column("other", StrColumnCodec::Dictionary, &[&["y"]]);
        let columnars = &[&columnar1, &columnar2];
        let required_columns = [(
            "texts".to_string(),
            ColumnTypeAndCodec::Str(StrColumnCodec::Plain),
        )];
        let merged = merge(columnars, &required_columns, stack(columnars));
        assert_eq!(plain_str_values(&merged, "texts"), to_strings(&[&[], &[]]));
    }

    #[test]
    fn test_merge_columnar_required_plain_converts_dictionary_inputs() {
        let columnar1 = make_text_columnar_single_column(
            "texts",
            StrColumnCodec::Dictionary,
            &[&["b", "a", "b"], &["c"]],
        );
        let columnar2 =
            make_text_columnar_single_column("texts", StrColumnCodec::Dictionary, &[&[], &["a"]]);
        let columnars = &[&columnar1, &columnar2];
        let required_columns = [(
            "texts".to_string(),
            ColumnTypeAndCodec::Str(StrColumnCodec::Plain),
        )];
        let merged = merge(columnars, &required_columns, stack(columnars));
        // The values of a row keep their record order, duplicates included.
        assert_eq!(
            plain_str_values(&merged, "texts"),
            to_strings(&[&["b", "a", "b"], &["c"], &[], &["a"]])
        );
    }

    #[test]
    fn test_merge_columnar_plain_key_order() {
        // The key code of a plain bytes column (0x13) is greater than the key codes of a
        // dictionary str column (0x04) and of a bool column (0x05).
        let mut columnar_writer = ColumnarWriter::default();
        columnar_writer.set_str_column_codec("field", ColumnType::Bytes, StrColumnCodec::Plain);
        columnar_writer.record_bytes(0, "field", b"bytes");
        columnar_writer.record_str(0, "field", "str");
        columnar_writer.record_bool(0, "field", true);
        let mut buffer: Vec<u8> = Vec::new();
        columnar_writer
            .serialize(1, None, &crate::DEFAULT_CODEC_TYPES, &mut buffer)
            .unwrap();
        let columnar = ColumnarReader::open(buffer).unwrap();
        let columnars = &[&columnar, &columnar];
        let merged = merge(columnars, &[], stack(columnars));
        let mut codecs: Vec<(ColumnType, Option<StrColumnCodec>)> = merged
            .read_columns("field")
            .unwrap()
            .iter()
            .map(|handle| (handle.column_type(), handle.str_codec()))
            .collect();
        codecs.sort_by_key(|(column_type, _)| *column_type);
        assert_eq!(
            codecs,
            vec![
                (ColumnType::Bytes, Some(StrColumnCodec::Plain)),
                (ColumnType::Str, Some(StrColumnCodec::Dictionary)),
                (ColumnType::Bool, None),
            ]
        );
    }
}

#[cfg(feature = "plain_codec")]
mod auto {
    use super::*;
    use crate::{PlainBytesColumn, RowAddr, StrColumnCodec};

    const AUTO_4: StrColumnCodec = StrColumnCodec::Auto {
        min_values_per_term: 4,
    };

    /// Builds a columnar with a single `Str` column `texts`, with `rows` the values of each row.
    fn make_columnar(codec: StrColumnCodec, rows: &[Vec<String>]) -> ColumnarReader {
        let rows: Vec<Vec<&str>> = rows
            .iter()
            .map(|row_values| row_values.iter().map(String::as_str).collect())
            .collect();
        let rows: Vec<&[&str]> = rows.iter().map(Vec::as_slice).collect();
        make_text_columnar_single_column("texts", codec, &rows)
    }

    /// One value per row. `num_rows` values cycle over the terms `{prefix}0..{prefix}{n}`.
    fn cycling_rows(prefix: &str, num_rows: usize, num_terms: usize) -> Vec<Vec<String>> {
        (0..num_rows)
            .map(|row_id| vec![format!("{prefix}{}", row_id % num_terms)])
            .collect()
    }

    /// Merges `columnars`, with the column `texts` required with `required_codec`.
    fn merge(
        columnars: &[&ColumnarReader],
        required_codec: StrColumnCodec,
        merge_row_order: MergeRowOrder,
    ) -> Vec<u8> {
        merge_with_max_conversion_bytes(
            columnars,
            required_codec,
            merge_row_order,
            crate::DEFAULT_MAX_CODEC_CONVERSION_BYTES,
        )
    }

    fn merge_with_max_conversion_bytes(
        columnars: &[&ColumnarReader],
        required_codec: StrColumnCodec,
        merge_row_order: MergeRowOrder,
        max_codec_conversion_bytes: u64,
    ) -> Vec<u8> {
        let required_columns = [("texts".to_string(), ColumnTypeAndCodec::Str(required_codec))];
        let mut buffer: Vec<u8> = Vec::new();
        crate::columnar::merge_columnar_with_codecs(
            columnars,
            &required_columns,
            merge_row_order,
            &crate::DEFAULT_CODEC_TYPES,
            max_codec_conversion_bytes,
            &mut buffer,
            || false,
        )
        .unwrap();
        buffer
    }

    fn stack(columnars: &[&ColumnarReader]) -> MergeRowOrder {
        MergeRowOrder::Stack(StackMergeOrder::stack(columnars))
    }

    /// Returns the codec of the column `texts` and the values of each of its rows.
    fn texts(buffer: Vec<u8>) -> (StrColumnCodec, Vec<Vec<String>>) {
        let columnar = ColumnarReader::open(buffer).unwrap();
        let handles = columnar.read_columns("texts").unwrap();
        assert_eq!(handles.len(), 1);
        let codec = handles[0].str_codec().unwrap();
        let mut values_per_row: Vec<Vec<String>> = Vec::new();
        match handles[0].open().unwrap() {
            DynamicColumn::Str(str_column) => {
                for row_id in 0..columnar.num_docs() {
                    let row_values = str_column
                        .term_ords(row_id)
                        .map(|term_ord| {
                            let mut value = String::new();
                            str_column.ord_to_str(term_ord, &mut value).unwrap();
                            value
                        })
                        .collect();
                    values_per_row.push(row_values);
                }
            }
            DynamicColumn::PlainStr(plain_str_column) => {
                let plain_bytes_column = PlainBytesColumn::from(plain_str_column);
                let mut reader = plain_bytes_column.reader();
                for row_id in 0..columnar.num_docs() {
                    let mut row_values: Vec<String> = Vec::new();
                    reader
                        .for_each_value(row_id, |value| {
                            row_values.push(String::from_utf8(value.to_vec()).unwrap())
                        })
                        .unwrap();
                    values_per_row.push(row_values);
                }
            }
            _ => panic!("expected a str column"),
        }
        (codec, values_per_row)
    }

    fn concat(rows_per_columnar: &[&[Vec<String>]]) -> Vec<Vec<String>> {
        rows_per_columnar.concat()
    }

    #[test]
    fn test_merge_auto_dictionary_inputs_count_terms() {
        // 40 values. The upper bound of 20 terms does not decide.
        for (prefix2, expected_codec) in [
            // The same 10 terms in both inputs.
            ("a", StrColumnCodec::Dictionary),
            // 20 terms.
            ("b", StrColumnCodec::Plain),
        ] {
            let rows1 = cycling_rows("a", 20, 10);
            let rows2 = cycling_rows(prefix2, 20, 10);
            let columnar1 = make_columnar(StrColumnCodec::Dictionary, &rows1);
            let columnar2 = make_columnar(StrColumnCodec::Dictionary, &rows2);
            let columnars = &[&columnar1, &columnar2];
            let merged = merge(columnars, AUTO_4, stack(columnars));
            assert_eq!(merged, merge(columnars, expected_codec, stack(columnars)));
            assert_eq!(texts(merged), (expected_codec, concat(&[&rows1, &rows2])));
        }
    }

    #[test]
    fn test_merge_auto_plain_inputs_to_dictionary() {
        // Each input has 10 distinct values, so `Auto` makes it plain. The merge has 5 values per
        // term.
        let rows = cycling_rows("key", 10, 10);
        let plain_columnars: Vec<ColumnarReader> =
            (0..5).map(|_| make_columnar(AUTO_4, &rows)).collect();
        for plain_columnar in &plain_columnars {
            assert_eq!(
                plain_columnar.read_columns("texts").unwrap()[0].str_codec(),
                Some(StrColumnCodec::Plain)
            );
        }
        let dictionary_columnars: Vec<ColumnarReader> = (0..5)
            .map(|_| make_columnar(StrColumnCodec::Dictionary, &rows))
            .collect();
        let plain_columnars: Vec<&ColumnarReader> = plain_columnars.iter().collect();
        let dictionary_columnars: Vec<&ColumnarReader> = dictionary_columnars.iter().collect();
        let merged = merge(&plain_columnars, AUTO_4, stack(&plain_columnars));
        // The plain inputs are converted to exactly the dictionary encoded inputs.
        assert_eq!(
            merged,
            merge(
                &dictionary_columnars,
                StrColumnCodec::Dictionary,
                stack(&dictionary_columnars)
            )
        );
        assert_eq!(
            texts(merged),
            (StrColumnCodec::Dictionary, [&rows[..]; 5].concat())
        );
    }

    #[test]
    fn test_merge_auto_mixed_inputs() {
        // (plain rows, dictionary rows, expected codec)
        let cases = [
            // At most 10 terms for 65 values, so the upper bound decides.
            (
                cycling_rows("p", 5, 5),
                cycling_rows("d", 60, 5),
                StrColumnCodec::Dictionary,
            ),
            // 30 distinct plain values for 40 values, so the plain values decide.
            (
                cycling_rows("p", 30, 30),
                cycling_rows("d", 10, 5),
                StrColumnCodec::Plain,
            ),
            // 5 terms for 30 values, so the count of the merged terms decides.
            (
                cycling_rows("d", 20, 5),
                cycling_rows("d", 10, 5),
                StrColumnCodec::Dictionary,
            ),
        ];
        for (plain_rows, dictionary_rows, expected_codec) in cases {
            let plain_columnar = make_columnar(StrColumnCodec::Plain, &plain_rows);
            let dictionary_columnar = make_columnar(StrColumnCodec::Dictionary, &dictionary_rows);
            let columnars = &[&plain_columnar, &dictionary_columnar];
            let merged = merge(columnars, AUTO_4, stack(columnars));
            assert_eq!(
                texts(merged.clone()),
                (expected_codec, concat(&[&plain_rows, &dictionary_rows]))
            );
            if expected_codec == StrColumnCodec::Dictionary {
                let converted_columnar = make_columnar(StrColumnCodec::Dictionary, &plain_rows);
                let columnars = &[&converted_columnar, &dictionary_columnar];
                assert_eq!(
                    merged,
                    merge(columnars, StrColumnCodec::Dictionary, stack(columnars))
                );
            }
        }
    }

    #[test]
    fn test_merge_auto_shuffled_with_deletes_keeps_only_alive_values() {
        // Each input has a value only in its deleted row. The alive values are 8 distinct values,
        // 15 times each.
        let make_rows = |first_value_id: usize, deleted_value: &str| -> Vec<Vec<String>> {
            let mut rows: Vec<Vec<String>> = (0..40)
                .map(|row_id| vec![format!("v{}", first_value_id + row_id % 5)])
                .collect();
            rows.insert(20, vec![deleted_value.to_string()]);
            rows
        };
        let rows_per_input = [
            make_rows(0, "deleted0"),
            make_rows(0, "deleted1"),
            make_rows(3, "deleted2"),
        ];
        let codecs = [
            StrColumnCodec::Plain,
            StrColumnCodec::Plain,
            StrColumnCodec::Dictionary,
        ];
        let columnars: Vec<ColumnarReader> = rows_per_input
            .iter()
            .zip(codecs)
            .map(|(rows, codec)| make_columnar(codec, rows))
            .collect();
        let dictionary_columnars: Vec<ColumnarReader> = rows_per_input
            .iter()
            .map(|rows| make_columnar(StrColumnCodec::Dictionary, rows))
            .collect();
        // The rows of the inputs are interleaved, without row 20 of each input.
        let new_to_old_row_addrs: Vec<RowAddr> = (0..41)
            .filter(|&row_id| row_id != 20)
            .flat_map(|row_id| {
                (0..3).map(move |segment_ord| RowAddr {
                    segment_ord,
                    row_id,
                })
            })
            .collect();
        let merge_shuffled = |columnars: &[ColumnarReader], required_codec: StrColumnCodec| {
            let columnars: Vec<&ColumnarReader> = columnars.iter().collect();
            let shuffle_merge_order =
                ShuffleMergeOrder::for_test(&[41, 41, 41], new_to_old_row_addrs.clone());
            merge(
                &columnars,
                required_codec,
                MergeRowOrder::Shuffled(shuffle_merge_order),
            )
        };
        let merged = merge_shuffled(&columnars, AUTO_4);
        let merged_columnar = ColumnarReader::open(merged.clone()).unwrap();
        let DynamicColumn::Str(str_column) = merged_columnar.read_columns("texts").unwrap()[0]
            .open()
            .unwrap()
        else {
            panic!("expected a dictionary encoded str column");
        };
        assert_eq!(str_column.num_terms(), 8);
        assert_eq!(
            merged,
            merge_shuffled(&dictionary_columnars, StrColumnCodec::Dictionary)
        );
        let expected_rows: Vec<Vec<String>> = new_to_old_row_addrs
            .iter()
            .map(|row_addr| {
                rows_per_input[row_addr.segment_ord as usize][row_addr.row_id as usize].clone()
            })
            .collect();
        assert_eq!(texts(merged), (StrColumnCodec::Dictionary, expected_rows));
    }

    #[test]
    fn test_merge_auto_distinct_values_over_the_memory_cap() {
        // Each input has 80 values over 20 distinct values. The merge of both has 4 values per
        // term, and its 40 distinct values take more than 800 bytes once converted.
        let rows_a = cycling_rows("a", 80, 20);
        let rows_b = cycling_rows("b", 80, 20);
        let columnar_a = make_columnar(StrColumnCodec::Plain, &rows_a);
        let columnar_b = make_columnar(StrColumnCodec::Plain, &rows_b);
        let columnars = &[&columnar_a, &columnar_b];
        assert_eq!(
            texts(merge(columnars, AUTO_4, stack(columnars))).0,
            StrColumnCodec::Dictionary
        );
        let merged_ab = merge_with_max_conversion_bytes(columnars, AUTO_4, stack(columnars), 800);
        assert_eq!(
            merged_ab,
            merge(columnars, StrColumnCodec::Plain, stack(columnars))
        );
        let rows_ab = concat(&[&rows_a, &rows_b]);
        assert_eq!(
            texts(merged_ab.clone()),
            (StrColumnCodec::Plain, rows_ab.clone())
        );

        // The rows of `rows_b` are deleted, so the distinct values of the plain input fit the cap.
        let columnar_ab = ColumnarReader::open(merged_ab).unwrap();
        let rows_c = cycling_rows("a", 20, 20);
        let columnar_c = make_columnar(StrColumnCodec::Dictionary, &rows_c);
        let columnars = &[&columnar_ab, &columnar_c];
        let new_to_old_row_addrs: Vec<RowAddr> = (0..80)
            .map(|row_id| RowAddr {
                segment_ord: 0,
                row_id,
            })
            .chain((0..20).map(|row_id| RowAddr {
                segment_ord: 1,
                row_id,
            }))
            .collect();
        let shuffle_merge_order = ShuffleMergeOrder::for_test(&[160, 20], new_to_old_row_addrs);
        let merged = merge_with_max_conversion_bytes(
            columnars,
            AUTO_4,
            MergeRowOrder::Shuffled(shuffle_merge_order),
            800,
        );
        assert_eq!(
            texts(merged),
            (StrColumnCodec::Dictionary, concat(&[&rows_a, &rows_c]))
        );

        // The values shared by the plain inputs are held once.
        let columnars = &[&columnar_a, &columnar_a, &columnar_a];
        let merged = merge_with_max_conversion_bytes(columnars, AUTO_4, stack(columnars), 800);
        assert_eq!(texts(merged).0, StrColumnCodec::Dictionary);
    }

    #[test]
    fn test_merge_dictionary_input_with_deletes_to_plain() {
        // 2000 terms that share no prefix, in several dictionary blocks.
        let term = |term_id: u64| format!("{:016x}", term_id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let dictionary_rows: Vec<Vec<String>> = (0..4_000)
            .map(|row_id| vec![term(row_id % 2_000)])
            .collect();
        let plain_rows = cycling_rows("p", 100, 100);
        let dictionary_columnar = make_columnar(StrColumnCodec::Dictionary, &dictionary_rows);
        let plain_columnar = make_columnar(StrColumnCodec::Plain, &plain_rows);
        let columnars = &[&dictionary_columnar, &plain_columnar];
        // The rows of the terms that are a multiple of 3 are deleted, so these terms are unused.
        // The other rows are shuffled.
        let alive_row_ids: Vec<RowId> = (0..4_000)
            .filter(|row_id| (row_id % 2_000) % 3 != 0)
            .collect();
        let new_to_old_row_addrs: Vec<RowAddr> = (0..alive_row_ids.len())
            .map(|idx| RowAddr {
                segment_ord: 0,
                row_id: alive_row_ids[idx * 7_919 % alive_row_ids.len()],
            })
            .chain((0..100).map(|row_id| RowAddr {
                segment_ord: 1,
                row_id,
            }))
            .collect();
        let expected_rows: Vec<Vec<String>> = new_to_old_row_addrs
            .iter()
            .map(|row_addr| match row_addr.segment_ord {
                0 => dictionary_rows[row_addr.row_id as usize].clone(),
                _ => plain_rows[row_addr.row_id as usize].clone(),
            })
            .collect();
        let merge_shuffled =
            |required_codec: StrColumnCodec, max_codec_conversion_bytes: u64| -> Vec<u8> {
                let shuffle_merge_order =
                    ShuffleMergeOrder::for_test(&[4_000, 100], new_to_old_row_addrs.clone());
                merge_with_max_conversion_bytes(
                    columnars,
                    required_codec,
                    MergeRowOrder::Shuffled(shuffle_merge_order),
                    max_codec_conversion_bytes,
                )
            };
        let merged = merge_shuffled(
            StrColumnCodec::Plain,
            crate::DEFAULT_MAX_CODEC_CONVERSION_BYTES,
        );
        assert_eq!(
            texts(merged.clone()),
            (StrColumnCodec::Plain, expected_rows)
        );
        // 2766 values over 1433 terms, so `Auto` picks `Plain`.
        assert_eq!(
            merge_shuffled(AUTO_4, crate::DEFAULT_MAX_CODEC_CONVERSION_BYTES),
            merged
        );
        // Without memory to decode all of its terms, the dictionary input is read one block at a
        // time.
        let merged_by_block = merge_shuffled(StrColumnCodec::Plain, 0);
        let merged_by_block_auto = merge_shuffled(AUTO_4, 0);
        assert_eq!(merged_by_block, merged);
        assert_eq!(merged_by_block_auto, merged);
    }

    #[test]
    fn test_merge_auto_required_without_input() {
        let columnar = make_text_columnar_single_column("other", StrColumnCodec::Plain, &[&["x"]]);
        let columnars = &[&columnar];
        let merged = merge(columnars, AUTO_4, stack(columnars));
        assert_eq!(
            texts(merged),
            (StrColumnCodec::Dictionary, vec![Vec::new()])
        );
    }
}

#[cfg(not(feature = "plain_codec"))]
#[test]
fn test_merge_columnar_required_plain_without_feature_returns_error() {
    let columnar = make_text_columnar_single_column("texts", StrColumnCodec::Dictionary, &[&["a"]]);
    let columnars = &[&columnar];
    let required_columns = [(
        "texts".to_string(),
        ColumnTypeAndCodec::Str(StrColumnCodec::Plain),
    )];
    let mut buffer: Vec<u8> = Vec::new();
    let merge_error = crate::columnar::merge_columnar_with_codecs(
        columnars,
        &required_columns,
        MergeRowOrder::Stack(StackMergeOrder::stack(columnars)),
        &crate::DEFAULT_CODEC_TYPES,
        crate::DEFAULT_MAX_CODEC_CONVERSION_BYTES,
        &mut buffer,
        || false,
    )
    .unwrap_err();
    assert_eq!(merge_error.kind(), io::ErrorKind::InvalidInput);
}

/// Warmup code reads all the columns of a JSON path with a single read of their covering
/// slice. This relies on these columns being contiguous, in a merged columnar too.
#[test]
fn test_merge_columnar_keeps_subpath_columns_contiguous() {
    use common::HasLen;
    use common::file_slice::FileSlice;
    use common::json_path_writer::JSON_PATH_SEGMENT_SEP;

    fn make_json_columnar(key_ids: &[usize]) -> ColumnarReader {
        let mut columnar_writer = ColumnarWriter::default();
        // Columns sorting right before and after the `attributes` columns.
        columnar_writer.record_str(0, "attribute", "before");
        columnar_writer.record_str(0, "attributez", "after");
        columnar_writer.record_numerical(0, "attributes", NumericalValue::U64(1));
        for &key_id in key_ids {
            let column_name = format!("attributes{}key{key_id}", JSON_PATH_SEGMENT_SEP as char);
            // Two types for some keys, so a key can have several columns.
            columnar_writer.record_str(0, &column_name, "value");
            if key_id % 3 == 0 {
                columnar_writer.record_numerical(0, &column_name, NumericalValue::I64(-1));
            }
        }
        let mut buffer: Vec<u8> = Vec::new();
        columnar_writer
            .serialize(1, None, &crate::DEFAULT_CODEC_TYPES, &mut buffer)
            .unwrap();
        ColumnarReader::open(buffer).unwrap()
    }

    let even_key_ids: Vec<usize> = (0..40).step_by(2).collect();
    let low_key_ids: Vec<usize> = (0..20).collect();
    let columnar1 = make_json_columnar(&even_key_ids);
    let columnar2 = make_json_columnar(&low_key_ids);
    let columnars = &[&columnar1, &columnar2];
    let mut buffer = Vec::new();
    merge_columnar(
        columnars,
        &[],
        MergeRowOrder::Stack(StackMergeOrder::stack(columnars)),
        &crate::DEFAULT_CODEC_TYPES,
        &mut buffer,
        || false,
    )
    .unwrap();
    let merged_columnar = ColumnarReader::open(buffer).unwrap();

    let mut column_slices: Vec<FileSlice> = merged_columnar
        .read_columns("attributes")
        .unwrap()
        .iter()
        .map(|column_handle| column_handle.file_slice().clone())
        .collect();
    assert_eq!(column_slices.len(), 1);
    let subpath_column_handles = merged_columnar.read_subpath_columns("attributes").unwrap();
    // 30 distinct keys, 10 of which also have a numerical column.
    assert_eq!(subpath_column_handles.len(), 40);
    for column_handle in &subpath_column_handles {
        column_slices.push(column_handle.file_slice().clone());
    }
    let total_num_bytes: usize = column_slices
        .iter()
        .map(|file_slice| file_slice.len())
        .sum();
    let covering_slice = FileSlice::covering_slice(&column_slices).unwrap();
    // No gap between the columns.
    assert_eq!(covering_slice.len(), total_num_bytes);
}
