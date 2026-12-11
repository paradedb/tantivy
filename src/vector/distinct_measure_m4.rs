//! M4: the cost of decoding a batch of text keys against the size of the dictionary. Run by hand,
//! in a release build:
//! `cargo test --release --lib distinct_measure_m4 -- --ignored --nocapture --test-threads 1`.

use std::collections::BTreeSet;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::hint::black_box;
use std::time::Instant;

use columnar::{ColumnarReader, ColumnarWriter, DynamicColumn, StrColumn};

const TERMS: [usize; 3] = [1 << 14, 1 << 18, 1 << 22];
const BATCH: usize = 240;
const RUNS: usize = 31;

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// A string column of `terms` rows, each holding its own 36-character term shaped like a UUID.
fn column(terms: usize) -> crate::Result<StrColumn> {
    let mut rng = SplitMix(0x5eed);
    let mut writer = ColumnarWriter::default();
    for row in 0..terms {
        let (high, low) = (rng.next(), rng.next());
        let term = format!(
            "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
            high >> 32,
            (high >> 16) & 0xffff,
            high & 0xffff,
            low >> 48,
            low & 0xffff_ffff_ffff
        );
        debug_assert_eq!(term.len(), 36);
        writer.record_str(row as u32, "group_name", &term);
    }
    let mut buffer = Vec::new();
    writer.serialize(
        terms as u32,
        None,
        &columnar::DEFAULT_CODEC_TYPES,
        &mut buffer,
    )?;
    let columns = ColumnarReader::open(buffer)?.read_columns("group_name")?;
    match columns[0].open()? {
        DynamicColumn::Str(column) => Ok(column),
        _ => unreachable!("a string column"),
    }
}

/// `BATCH` different ordinals below `terms`, drawn uniformly, ascending.
fn batch(rng: &mut SplitMix, terms: usize) -> Vec<u64> {
    let mut ordinals = BTreeSet::new();
    while ordinals.len() < BATCH {
        ordinals.insert(rng.next() % terms as u64);
    }
    ordinals.into_iter().collect()
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// M4: per dictionary size, the time of one batched decode of `BATCH` ordinals through
/// `Dictionary::sorted_ords_to_term_cb`, each term hashed as a key is. One column times `RUNS`
/// different batches once each; the other times one batch `RUNS` times.
#[test]
#[ignore = "measurement; run by hand in a release build"]
fn m4_text_key_decode_against_dictionary_size() -> crate::Result<()> {
    println!(
        "\nM4: one batch of {BATCH} ordinals, ascending; median of {RUNS}; a term is 36 \
         characters\n"
    );
    println!(
        "| terms | {RUNS} batches, once each: us per batch | us per decode | one batch, {RUNS} \
         times: us per batch | us per decode |"
    );
    println!("|---|---|---|---|---|");
    for terms in TERMS {
        let column = column(terms)?;
        let dictionary = column.dictionary();
        assert_eq!(dictionary.num_terms(), terms);
        let hasher = BuildHasherDefault::<DefaultHasher>::default();
        let decode = |ordinals: &[u64]| -> crate::Result<u64> {
            let start = Instant::now();
            let (mut keys, mut decoded) = (0u64, 0);
            let found = dictionary.sorted_ords_to_term_cb(ordinals, |term| {
                keys ^= hasher.hash_one(term);
                decoded += 1;
            })?;
            let nanos = start.elapsed().as_nanos() as u64;
            assert!(found && decoded == ordinals.len());
            black_box(keys);
            Ok(nanos)
        };
        let mut rng = SplitMix(0xbeef);
        let mut fresh = (0..RUNS)
            .map(|_| decode(&batch(&mut rng, terms)))
            .collect::<crate::Result<Vec<_>>>()?;
        let repeated = batch(&mut rng, terms);
        let mut again = (0..RUNS)
            .map(|_| decode(&repeated))
            .collect::<crate::Result<Vec<_>>>()?;
        let (fresh, again) = (median(&mut fresh) as f64, median(&mut again) as f64);
        println!(
            "| {terms} | {:.1} | {:.3} | {:.1} | {:.3} |",
            fresh / 1e3,
            fresh / 1e3 / BATCH as f64,
            again / 1e3,
            again / 1e3 / BATCH as f64,
        );
    }
    Ok(())
}
