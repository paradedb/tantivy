//! M3: distinct vector top-k against over-fetch forms when keys hold uneven numbers of rows. Run
//! by hand, in a release build:
//! `cargo test --release --lib distinct_measure_m3 -- --ignored --nocapture --test-threads 1`.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::collector::{Collector, TopDocs};
use crate::query::{AllQuery, Query};
use crate::schema::Metric;
use crate::vector::params::ProbeParams;
use crate::vector::test_support::{Fixture, FixtureSpec, Lcg};
use crate::vector::{PostFilterStage, ProbeStats, VectorFilterStrategy, VectorSegment};
use crate::{DocAddress, Score};

const DIM: usize = 64;
const CLUSTERS: usize = 128;
const SEGMENTS: usize = 2;
const K: usize = 100;
const RUNS: usize = 31;
const BUDGETS: [usize; 2] = [10, 100];
const OVER_FETCH: [usize; 4] = [400, 800, 1600, 3200];
/// `(rows per key, keys)`: 28,352 keys over 65,536 rows.
const KEY_SIZES: [(usize, usize); 7] = [
    (1, 16_384),
    (2, 8_192),
    (4, 2_048),
    (8, 1_024),
    (16, 512),
    (32, 128),
    (64, 64),
];
/// Queries per half: perturbed rows of keys with at least `MANY_ROWS` rows, then of keys with one.
const HALF: usize = 4;
const MANY_ROWS: usize = 32;

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// A value below `n` from the generator's next state.
fn below(rng: &mut Lcg, n: usize) -> usize {
    rng.next_f32();
    (rng.0 >> 33) as usize % n
}

fn shuffle<T>(rng: &mut Lcg, values: &mut [T]) {
    for last in (1..values.len()).rev() {
        values.swap(last, below(rng, last + 1));
    }
}

struct Uneven {
    fixture: Fixture,
    /// The key of the row written with each ordinal.
    row_keys: Vec<u32>,
    /// Rows per key.
    sizes: Vec<usize>,
    queries: Vec<Vec<f32>>,
    /// The key each query is a perturbed row of.
    query_keys: Vec<u32>,
}

/// Keys with `KEY_SIZES` rows each, sizes and row order shuffled with fixed seeds; the rows of a
/// key lie within a small noise of its base, a centroid plus spread. The label `half` marks the
/// rows written with an even ordinal.
fn uneven() -> crate::Result<Uneven> {
    let mut rng = Lcg(0x5eed);
    let centroids: Vec<Vec<f32>> = (0..CLUSTERS).map(|_| rng.vector(DIM, 1.0)).collect();
    let mut sizes: Vec<usize> = KEY_SIZES
        .iter()
        .flat_map(|&(rows, keys)| std::iter::repeat_n(rows, keys))
        .collect();
    shuffle(&mut Lcg(0x51de), &mut sizes);
    let bases: Vec<Vec<f32>> = (0..sizes.len())
        .map(|key| add(&centroids[key % CLUSTERS], &rng.vector(DIM, 0.7)))
        .collect();
    let mut row_keys: Vec<u32> = sizes
        .iter()
        .enumerate()
        .flat_map(|(key, &rows)| std::iter::repeat_n(key as u32, rows))
        .collect();
    shuffle(&mut Lcg(0x0dd5), &mut row_keys);
    let mut rng = Lcg(0xc0ffee);
    let vectors: Vec<Vec<f32>> = row_keys
        .iter()
        .map(|&key| add(&bases[key as usize], &rng.vector(DIM, 0.02)))
        .collect();

    let spaced =
        |keys: Vec<u32>| -> Vec<u32> { (0..HALF).map(|i| keys[i * keys.len() / HALF]).collect() };
    let keys_where = |keep: &dyn Fn(usize) -> bool| -> Vec<u32> {
        (0..sizes.len() as u32)
            .filter(|&key| keep(sizes[key as usize]))
            .collect()
    };
    let mut query_keys = spaced(keys_where(&|rows| rows >= MANY_ROWS));
    query_keys.extend(spaced(keys_where(&|rows| rows == 1)));
    let mut rng = Lcg(0xbeef);
    let queries = query_keys
        .iter()
        .map(|key| {
            let row = row_keys.iter().position(|k| k == key).expect("a row");
            add(&vectors[row], &rng.vector(DIM, 0.3))
        })
        .collect();

    let fixture = FixtureSpec::ivf(Metric::L2, centroids, vectors)
        .segments(SEGMENTS)
        .schedule(&[1, 1])
        .label("half", |ordinal| ordinal.is_multiple_of(2))
        .keys(|ordinal| Some(row_keys[ordinal] as u64))
        .build()?;
    Ok(Uneven {
        fixture,
        row_keys,
        sizes,
        queries,
        query_keys,
    })
}

/// A search form: a top-`limit` search, with the key or reduced to the best row per key in the
/// test.
#[derive(Clone)]
struct Arm {
    name: String,
    limit: usize,
    keyed: bool,
}

fn arms() -> Vec<Arm> {
    let arm = |name: String, limit, keyed| Arm { name, limit, keyed };
    let mut arms = vec![arm(format!("plain top-{K}"), K, false)];
    arms.extend(OVER_FETCH.map(|limit| arm(format!("over-fetch top-{limit}"), limit, false)));
    arms.push(arm(format!("distinct K={K} integer key"), K, true));
    arms
}

struct Run {
    results: Vec<(Score, DocAddress)>,
    stats: Vec<ProbeStats>,
    nanos: u64,
}

fn search(
    fixture: &Fixture,
    segments: &[VectorSegment],
    filter: &dyn Query,
    strategy: VectorFilterStrategy,
    budget: usize,
    arm: &Arm,
    query: &[f32],
) -> crate::Result<Run> {
    let weight = fixture.weight(filter)?;
    let start = Instant::now();
    let mut builder = TopDocs::with_limit(arm.limit)
        .order_by_similarity(fixture.field, query.to_vec())
        .with_probe_params(ProbeParams {
            max_probe: budget,
            filter_strategy: Some(strategy),
            ..ProbeParams::prefilter()
        });
    if arm.keyed {
        builder = builder.distinct_by(fixture.index.schema().get_field("group")?);
    }
    let collector = builder.build_for_segments(weight.as_ref(), segments, |_| {})?;
    let fruits = collector.collect_segments(weight.as_ref(), segments, |_| {})?;
    let fruit = collector.merge_fruits(fruits)?;
    let nanos = start.elapsed().as_nanos() as u64;
    Ok(Run {
        results: fruit.results,
        stats: fruit.stats,
        nanos,
    })
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// One arm's measurements in one cell, summed over the queries of one half.
#[derive(Clone, Default)]
struct Measured {
    /// Each query's median over the runs.
    nanos: u64,
    /// Keys among the hits, at most `K` per query.
    keys: usize,
    /// Of them, keys among the true best `K`.
    found: usize,
    clusters: usize,
    rows: [usize; 3],
    key_reads: usize,
}

/// M3: per filter placement, budget and half of the queries, plain top-`K`, the over-fetch
/// forms and distinct `K`; then the smallest over-fetch whose recall reaches distinct's.
#[test]
#[ignore = "measurement; run by hand in a release build"]
fn m3_distinct_with_uneven_rows_per_key() -> crate::Result<()> {
    let Uneven {
        fixture,
        row_keys,
        sizes,
        queries,
        query_keys,
    } = uneven()?;
    let ordinals = fixture.ordinals()?;
    let key_of = |address: &DocAddress| row_keys[ordinals[address]];
    let searcher = fixture.index.reader()?.searcher();
    let segments: Vec<_> = searcher
        .segment_readers()
        .iter()
        .enumerate()
        .map(|(ordinal, reader)| VectorSegment::from((ordinal as u32, reader)))
        .collect();
    assert_eq!(segments.len(), SEGMENTS);
    let half = fixture.filter("half");
    let pre = VectorFilterStrategy::Pre {
        uses_fast_fields: true,
    };
    let late = VectorFilterStrategy::Post {
        stage: PostFilterStage::AfterQuantizedScoring,
        estimated_selectivity: 0.5,
    };
    let filters: [(&str, &dyn Query, VectorFilterStrategy); 3] = [
        ("none", &AllQuery, pre),
        ("pre-filter", &half, pre),
        ("late filter", &half, late),
    ];
    let best_keys = |ranked: &[(Score, DocAddress)]| {
        let mut seen = HashSet::new();
        ranked
            .iter()
            .map(|(_, address)| key_of(address))
            .filter(|key| seen.insert(*key))
            .take(K)
            .collect::<Vec<u32>>()
    };
    let arms = arms();
    let halves = [
        format!("a key with at least {MANY_ROWS} rows"),
        "a key with 1 row".to_string(),
    ];

    // Brute force per filter and query: the best `K` keys among the matching rows.
    let mut truth: HashMap<(&str, usize), HashSet<u32>> = HashMap::new();
    for (name, filter, _) in filters {
        for (q, query) in queries.iter().enumerate() {
            let ranked = fixture.oracle(filter, query, usize::MAX)?;
            let keys: HashSet<u32> = best_keys(&ranked).into_iter().collect();
            assert_eq!(keys.len(), K);
            truth.insert((name, q), keys);
        }
    }

    // Indexed by cell, then half, then arm.
    let mut table: Vec<(&str, usize, Vec<Vec<Measured>>)> = Vec::new();
    for (name, filter, strategy) in filters {
        for budget in BUDGETS {
            let mut cell = vec![vec![Measured::default(); arms.len()]; halves.len()];
            for (q, query) in queries.iter().enumerate() {
                let mut runs: Vec<Vec<Run>> = arms.iter().map(|_| Vec::new()).collect();
                for _ in 0..RUNS {
                    for (a, arm) in arms.iter().enumerate() {
                        let run =
                            search(&fixture, &segments, filter, strategy, budget, arm, query)?;
                        if let Some(first) = runs[a].first() {
                            assert_eq!(run.results, first.results, "{name} {budget} {}", arm.name);
                        }
                        runs[a].push(run);
                    }
                }
                for (a, runs) in runs.iter().enumerate() {
                    let measured = &mut cell[q / HALF][a];
                    let mut nanos: Vec<u64> = runs.iter().map(|run| run.nanos).collect();
                    measured.nanos += median(&mut nanos);
                    let first = &runs[0];
                    let keys = best_keys(&first.results);
                    measured.keys += keys.len();
                    measured.found += keys
                        .iter()
                        .filter(|key| truth[&(name, q)].contains(key))
                        .count();
                    let sum = |count: &dyn Fn(&ProbeStats) -> usize| {
                        first.stats.iter().map(count).sum::<usize>()
                    };
                    measured.clusters += sum(&|stats| stats.clusters_probed());
                    for layer in 0..2 {
                        measured.rows[layer] +=
                            sum(&|stats| stats.layers.get(layer).map_or(0, |layer| layer.scored()));
                    }
                    measured.rows[2] += sum(&|stats| stats.exact_rows);
                    measured.key_reads +=
                        sum(&|stats| stats.distinct.map_or(0, |distinct| distinct.key_reads));
                }
            }
            table.push((name, budget, cell));
        }
    }

    let per_query = |total: usize| total as f64 / HALF as f64;
    let micros = |measured: &Measured| measured.nanos as f64 / HALF as f64 / 1e3;
    let recall = |measured: &Measured| measured.found as f64 / (HALF * K) as f64;
    println!(
        "\nM3 fixture: {} keys over {} rows; rows per key and keys: {KEY_SIZES:?}",
        sizes.len(),
        row_keys.len()
    );
    println!(
        "M3 queries: perturbed rows of keys holding {:?} rows",
        query_keys
            .iter()
            .map(|&key| sizes[key as usize])
            .collect::<Vec<_>>()
    );
    for (h, half) in halves.iter().enumerate() {
        println!(
            "\nM3 results, queries of {half}: mean over {HALF} queries; time is the median of \
             {RUNS} runs\n"
        );
        println!(
            "| filter | budget | arm | time us | keys returned | recall of the best {K} keys | \
             clusters | rows layer 0 | rows layer 1 | rows exact | key reads |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|");
        for (name, budget, cell) in &table {
            for (arm, measured) in arms.iter().zip(&cell[h]) {
                println!(
                    "| {name} | {budget} | {} | {:.1} | {:.1} | {:.4} | {:.1} | {:.0} | {:.0} | \
                     {:.0} | {:.0} |",
                    arm.name,
                    micros(measured),
                    per_query(measured.keys),
                    recall(measured),
                    per_query(measured.clusters),
                    per_query(measured.rows[0]),
                    per_query(measured.rows[1]),
                    per_query(measured.rows[2]),
                    per_query(measured.key_reads),
                );
            }
        }
    }
    println!("\nM3 per cell: the smallest over-fetch whose recall reaches distinct's\n");
    println!(
        "| filter | budget | queries of | distinct recall | distinct time us | smallest N | its \
         recall | its time us | its time / distinct time |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for (name, budget, cell) in &table {
        for (h, half) in halves.iter().enumerate() {
            let distinct = cell[h].last().expect("the distinct arm");
            let reaching = arms
                .iter()
                .zip(&cell[h])
                .find(|(arm, measured)| {
                    !arm.keyed && arm.limit > K && measured.found >= distinct.found
                })
                .map_or(
                    "none reaches it | - | - | -".to_string(),
                    |(arm, measured)| {
                        format!(
                            "{} | {:.4} | {:.1} | {:.2}x",
                            arm.limit,
                            recall(measured),
                            micros(measured),
                            micros(measured) / micros(distinct)
                        )
                    },
                );
            println!(
                "| {name} | {budget} | {half} | {:.4} | {:.1} | {reaching} |",
                recall(distinct),
                micros(distinct),
            );
        }
    }
    Ok(())
}
