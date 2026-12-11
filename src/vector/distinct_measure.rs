//! Measurements of distinct vector top-k. Each is run by hand, in a release build:
//! `cargo test --release --lib vector::distinct_measure -- --ignored --nocapture --test-threads 1`.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::sync::Arc;
use std::time::Instant;

use crate::collector::{Collector, TopDocs};
use crate::query::{AllQuery, Query};
use crate::schema::{Field, Metric};
use crate::vector::params::ProbeParams;
use crate::vector::test_support::{Fixture, FixtureSpec, Lcg};
use crate::vector::{
    AtomicVectorWork, PostFilterStage, ProbeStats, SharedVectorWork,
    TopClustersBySimilarityCollector, VectorFilterStrategy, VectorSearchBudget, VectorSegment,
};
use crate::{DocAddress, Score};

const DIM: usize = 64;
const CLUSTERS: usize = 128;
const KEYS: usize = 16_384;
const ROWS_PER_KEY: usize = 4;
const SEGMENTS: usize = 2;
const QUERIES: usize = 8;
const K: usize = 100;
const OVER_FETCH: usize = 400;
const RUNS: usize = 31;
const BUDGETS: [usize; 2] = [10, 100];

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// Each key's base vector: a centroid plus spread.
fn bases() -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut rng = Lcg(0x5eed);
    let centroids: Vec<Vec<f32>> = (0..CLUSTERS).map(|_| rng.vector(DIM, 1.0)).collect();
    let bases = (0..KEYS)
        .map(|key| add(&centroids[key % CLUSTERS], &rng.vector(DIM, 0.7)))
        .collect();
    (centroids, bases)
}

/// `KEYS` keys of `ROWS_PER_KEY` rows each, the rows of a key within a small noise of its base;
/// row `ordinal` holds key `ordinal % KEYS`, so every key has rows in every segment. The label
/// `half` marks every other row of each key.
fn m1_fixture() -> crate::Result<Fixture> {
    let (centroids, bases) = bases();
    let mut rng = Lcg(0xc0ffee);
    let vectors = (0..KEYS * ROWS_PER_KEY)
        .map(|ordinal| add(&bases[ordinal % KEYS], &rng.vector(DIM, 0.02)))
        .collect();
    FixtureSpec::ivf(Metric::L2, centroids, vectors)
        .segments(SEGMENTS)
        .schedule(&[1, 1])
        .label("half", |ordinal| (ordinal / KEYS).is_multiple_of(2))
        .keys(|ordinal| Some((ordinal % KEYS) as u64))
        .build()
}

fn m1_queries() -> Vec<Vec<f32>> {
    let (_, bases) = bases();
    let mut rng = Lcg(0xbeef);
    (0..QUERIES)
        .map(|query| add(&bases[query * 1999 + 17], &rng.vector(DIM, 0.3)))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    /// Plain top-`K`: the least work a distinct search can do.
    Plain,
    /// Plain top-`OVER_FETCH`, reduced to the best row per key in the test.
    OverFetch,
    DistinctInteger,
    DistinctText,
}

impl Arm {
    const ALL: [Arm; 4] = [
        Arm::Plain,
        Arm::OverFetch,
        Arm::DistinctInteger,
        Arm::DistinctText,
    ];

    fn name(self) -> &'static str {
        match self {
            Arm::Plain => "plain top-100",
            Arm::OverFetch => "over-fetch top-400",
            Arm::DistinctInteger => "distinct K=100 integer key",
            Arm::DistinctText => "distinct K=100 text key",
        }
    }

    fn limit(self) -> usize {
        match self {
            Arm::OverFetch => OVER_FETCH,
            _ => K,
        }
    }

    fn key_field(self) -> Option<&'static str> {
        match self {
            Arm::Plain | Arm::OverFetch => None,
            Arm::DistinctInteger => Some("group"),
            Arm::DistinctText => Some("group_name"),
        }
    }
}

/// Nanoseconds of one search call, by part: wall clock for the whole call and its three steps,
/// the tree's stage timers summed over segments for the rest.
const PARTS: [&str; 16] = [
    "total",
    "build",
    "collect",
    "merge",
    "filter",
    "routing",
    "scan_init",
    "query_prep",
    "layer0_scan",
    "boundary0",
    "layer1_scan",
    "boundary1",
    "key_read",
    "exact_fetch",
    "exact_score",
    "result_assembly",
];

struct Run {
    results: Vec<(Score, DocAddress)>,
    stats: Vec<ProbeStats>,
    parts: [u64; PARTS.len()],
}

fn search(
    fixture: &Fixture,
    segments: &[VectorSegment],
    filter: &dyn Query,
    strategy: VectorFilterStrategy,
    budget: usize,
    arm: Arm,
    query: &[f32],
) -> crate::Result<Run> {
    let weight = fixture.weight(filter)?;
    let start = Instant::now();
    let mut builder = TopDocs::with_limit(arm.limit())
        .order_by_similarity(fixture.field, query.to_vec())
        .with_probe_params(ProbeParams {
            max_probe: budget,
            filter_strategy: Some(strategy),
            ..ProbeParams::prefilter()
        });
    if let Some(name) = arm.key_field() {
        builder = builder.distinct_by(fixture.index.schema().get_field(name)?);
    }
    let collector = builder.build_for_segments(weight.as_ref(), segments, |_| {})?;
    let built = Instant::now();
    let fruits = collector.collect_segments(weight.as_ref(), segments, |_| {})?;
    let collected = Instant::now();
    let fruit = collector.merge_fruits(fruits)?;
    let merged = Instant::now();
    let sum = |part: &dyn Fn(&ProbeStats) -> u64| fruit.stats.iter().map(part).sum::<u64>();
    let layer = |layer: usize, boundary: bool| {
        sum(&|stats: &ProbeStats| {
            stats.layers.get(layer).map_or(0, |layer| match boundary {
                true => layer.boundary_ns(),
                false => layer.scan_ns(),
            })
        })
    };
    let parts = [
        (merged - start).as_nanos() as u64,
        (built - start).as_nanos() as u64,
        (collected - built).as_nanos() as u64,
        (merged - collected).as_nanos() as u64,
        sum(&|stats| stats.non_vector_search_ns),
        sum(&|stats| stats.routing_ns),
        sum(&|stats| stats.scan_init_ns),
        sum(&|stats| stats.query_prep_ns),
        layer(0, false),
        layer(0, true),
        layer(1, false),
        layer(1, true),
        sum(&|stats| stats.distinct.map_or(0, |distinct| distinct.key_read_ns)),
        sum(&|stats| stats.exact_fetch_ns),
        sum(&|stats| stats.exact_score_ns),
        sum(&|stats| stats.result_assembly_ns.unwrap_or(0)),
    ];
    Ok(Run {
        results: fruit.results,
        stats: fruit.stats,
        parts,
    })
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// One arm's measurements in one cell, over every query.
#[derive(Default)]
struct Measured {
    /// Mean over queries of each part's median over the runs.
    parts: [f64; PARTS.len()],
    recall: f64,
    clusters: f64,
    rows: [f64; 3],
    key_reads: f64,
    term_decodes: f64,
    digest: u64,
}

/// M1: distinct `K` against the over-fetch form and the plain top-`K` reference, per filter
/// placement and budget.
#[test]
#[ignore = "measurement; run by hand in a release build"]
fn m1_distinct_against_over_fetch() -> crate::Result<()> {
    let fixture = m1_fixture()?;
    let ordinals = fixture.ordinals()?;
    let key_of = |address: &DocAddress| (ordinals[address] % KEYS) as u64;
    let searcher = fixture.index.reader()?.searcher();
    let segments: Vec<_> = searcher
        .segment_readers()
        .iter()
        .enumerate()
        .map(|(ordinal, reader)| VectorSegment::from((ordinal as u32, reader)))
        .collect();
    assert_eq!(segments.len(), SEGMENTS);
    let queries = m1_queries();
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

    // Brute force per filter and query: every matching row, best first.
    let mut truth: HashMap<(&str, usize), Vec<(Score, DocAddress)>> = HashMap::new();
    for (name, filter, _) in filters {
        for (q, query) in queries.iter().enumerate() {
            truth.insert((name, q), fixture.oracle(filter, query, usize::MAX)?);
        }
    }
    let best_keys = |ranked: &[(Score, DocAddress)]| {
        let mut seen = HashSet::new();
        ranked
            .iter()
            .map(|(_, address)| key_of(address))
            .filter(|key| seen.insert(*key))
            .take(K)
            .collect::<Vec<u64>>()
    };

    let mut table: Vec<(&str, usize, Arm, Measured)> = Vec::new();
    for (name, filter, strategy) in filters {
        for budget in BUDGETS {
            let mut measured: HashMap<usize, Measured> = HashMap::new();
            for (q, query) in queries.iter().enumerate() {
                let ranked = &truth[&(name, q)];
                let true_keys: HashSet<u64> = best_keys(ranked).into_iter().collect();
                let true_rows: HashSet<DocAddress> =
                    ranked.iter().take(K).map(|(_, address)| *address).collect();
                let mut runs: Vec<Vec<Run>> = Arm::ALL.iter().map(|_| Vec::new()).collect();
                for _ in 0..RUNS {
                    for (a, arm) in Arm::ALL.into_iter().enumerate() {
                        let run =
                            search(&fixture, &segments, filter, strategy, budget, arm, query)?;
                        if let Some(first) = runs[a].first() {
                            assert_eq!(run.results, first.results, "{name} {budget} {arm:?}");
                        }
                        runs[a].push(run);
                    }
                }
                for (a, arm) in Arm::ALL.into_iter().enumerate() {
                    let cell = measured.entry(a).or_default();
                    for part in 0..PARTS.len() {
                        let mut values: Vec<u64> =
                            runs[a].iter().map(|run| run.parts[part]).collect();
                        cell.parts[part] += median(&mut values) as f64 / QUERIES as f64;
                    }
                    let first = &runs[a][0];
                    let recall = match arm {
                        Arm::Plain => first
                            .results
                            .iter()
                            .filter(|(_, address)| true_rows.contains(address))
                            .count(),
                        _ => best_keys(&first.results)
                            .iter()
                            .filter(|key| true_keys.contains(key))
                            .count(),
                    };
                    let denominator = match arm {
                        Arm::Plain => true_rows.len(),
                        _ => true_keys.len(),
                    };
                    cell.recall += recall as f64 / denominator as f64 / QUERIES as f64;
                    let sum = |count: &dyn Fn(&ProbeStats) -> usize| {
                        first.stats.iter().map(count).sum::<usize>() as f64 / QUERIES as f64
                    };
                    cell.clusters += sum(&|stats| stats.clusters_probed());
                    for layer in 0..2 {
                        cell.rows[layer] +=
                            sum(&|stats| stats.layers.get(layer).map_or(0, |layer| layer.scored()));
                    }
                    cell.rows[2] += sum(&|stats| stats.exact_rows);
                    cell.key_reads +=
                        sum(&|stats| stats.distinct.map_or(0, |distinct| distinct.key_reads));
                    cell.term_decodes +=
                        sum(&|stats| stats.distinct.map_or(0, |distinct| distinct.term_decodes));
                    let hits: Vec<(u32, u32, u32)> = first
                        .results
                        .iter()
                        .map(|(score, address)| {
                            (score.to_bits(), address.segment_ord, address.doc_id)
                        })
                        .collect();
                    cell.digest ^=
                        BuildHasherDefault::<DefaultHasher>::default().hash_one((q, hits));
                }
            }
            for (a, arm) in Arm::ALL.into_iter().enumerate() {
                table.push((name, budget, arm, measured.remove(&a).unwrap()));
            }
        }
    }

    println!("\nM1 results: mean over {QUERIES} queries; time is the median of {RUNS} runs\n");
    println!(
        "| filter | budget | arm | time us | recall | clusters | rows layer 0 | rows layer 1 | \
         rows exact | key reads | term decodes | hits digest |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (name, budget, arm, cell) in &table {
        println!(
            "| {name} | {budget} | {} | {:.1} | {:.4} | {:.1} | {:.0} | {:.0} | {:.0} | {:.0} | \
             {:.0} | {:016x} |",
            arm.name(),
            cell.parts[0] / 1e3,
            cell.recall,
            cell.clusters,
            cell.rows[0],
            cell.rows[1],
            cell.rows[2],
            cell.key_reads,
            cell.term_decodes,
            cell.digest,
        );
    }
    println!("\nM1 parts, microseconds\n");
    println!("| filter | budget | arm | {} |", PARTS.join(" | "));
    println!("|---|---|---|{}", "---|".repeat(PARTS.len()));
    for (name, budget, arm, cell) in &table {
        let parts: Vec<String> = cell
            .parts
            .iter()
            .map(|part| format!("{:.1}", part / 1e3))
            .collect();
        println!(
            "| {name} | {budget} | {} | {} |",
            arm.name(),
            parts.join(" | ")
        );
    }
    println!("\nM1 ratio: over-fetch time / distinct time\n");
    println!(
        "| filter | budget | integer key | text key | recall over-fetch | recall integer | recall \
         text |"
    );
    println!("|---|---|---|---|---|---|---|");
    for cell in table.chunks(Arm::ALL.len()) {
        let (name, budget, _, _) = &cell[0];
        let (over, integer, text) = (&cell[1].3, &cell[2].3, &cell[3].3);
        println!(
            "| {name} | {budget} | {:.2}x | {:.2}x | {:.4} | {:.4} | {:.4} |",
            over.parts[0] / integer.parts[0],
            over.parts[0] / text.parts[0],
            over.recall,
            integer.recall,
            text.recall,
        );
    }
    Ok(())
}

// --- M2 ---

const M2_SEGMENTS: usize = 8;
const M2_SEARCHERS: [usize; 3] = [1, 4, 8];
const M2_REPETITIONS: usize = 20;

type Hits = Vec<(Score, DocAddress)>;

/// The `(segment, cluster)` of each cluster a search opened.
type Opened = HashSet<(u32, u32)>;

/// The M1 rows and keys over `M2_SEGMENTS` segments.
fn m2_fixture() -> crate::Result<Fixture> {
    let (centroids, bases) = bases();
    let mut rng = Lcg(0xc0ffee);
    let vectors = (0..KEYS * ROWS_PER_KEY)
        .map(|ordinal| add(&bases[ordinal % KEYS], &rng.vector(DIM, 0.02)))
        .collect();
    FixtureSpec::ivf(Metric::L2, centroids, vectors)
        .segments(M2_SEGMENTS)
        .schedule(&[1, 1])
        .keys(|ordinal| Some((ordinal % KEYS) as u64))
        .build()
}

/// One search by `searchers` searchers under one budget: the clusters of every segment are
/// ranked once, segment `i` is scanned by searcher `i % searchers` from its own candidates, the
/// searchers run concurrently and charge one work counter, and their fruits are merged. Returns
/// the hits and the `(segment, cluster)` of every cluster opened.
fn shared_budget_search(
    fixture: &Fixture,
    segments: &[VectorSegment],
    searchers: usize,
    budget: usize,
    key: Option<Field>,
    query: &[f32],
) -> crate::Result<(Hits, Opened)> {
    let weight = fixture.weight(&AllQuery)?;
    let params = ProbeParams {
        max_probe: budget,
        filter_strategy: Some(VectorFilterStrategy::Pre {
            uses_fast_fields: true,
        }),
        ..ProbeParams::prefilter()
    };
    let builder = || {
        let builder = TopDocs::with_limit(K)
            .order_by_similarity(fixture.field, query.to_vec())
            .with_probe_params(params.clone());
        match key {
            Some(key) => builder.distinct_by(key),
            None => builder,
        }
    };
    let work = VectorSearchBudget::for_segments(fixture.field, &params, segments)?;
    let groups: Vec<Vec<VectorSegment>> = (0..searchers)
        .map(|searcher| {
            segments
                .iter()
                .filter(|segment| segment.ordinal as usize % searchers == searcher)
                .cloned()
                .collect()
        })
        .collect();
    let prepared = groups
        .iter()
        .map(|group| builder().prepare(weight.as_ref(), group, work, |_| {}))
        .collect::<crate::Result<Vec<_>>>()?;
    let routed: Vec<_> = prepared
        .iter()
        .flat_map(|prepared| prepared.routing_segments())
        .collect();
    let router =
        TopClustersBySimilarityCollector::new(fixture.field, query.to_vec(), params.clone(), 1.0)?
            .with_budget(work);
    let candidates = router.collect_segments(&routed, |_| {})?;
    let shared: Option<Arc<dyn SharedVectorWork>> = Some(Arc::new(AtomicVectorWork::default()));
    let fruits = std::thread::scope(|scope| {
        groups
            .iter()
            .zip(prepared)
            .map(|(group, prepared)| {
                let own = candidates
                    .iter()
                    .filter(|candidate| group.iter().any(|s| s.ordinal == candidate.node.0))
                    .copied()
                    .collect();
                let collector = builder().build(prepared.with_candidates(own, shared.clone())?);
                let weight = &weight;
                Ok(scope.spawn(move || collector.collect_segments(weight.as_ref(), group, |_| {})))
            })
            .collect::<crate::Result<Vec<_>>>()?
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect::<crate::Result<Vec<_>>>()
    })?;
    let fruit = builder()
        .build_for_segments(weight.as_ref(), &[], |_| {})?
        .merge_fruits(fruits.into_iter().flatten().collect())?;
    // A segment opens its candidates in rank order: the clusters it opened are that many of
    // its first candidates.
    let mut opened = HashSet::new();
    for (segment, stats) in groups.iter().flatten().zip(&fruit.stats) {
        let own = candidates
            .iter()
            .filter(|candidate| candidate.node.0 == segment.ordinal);
        opened.extend(own.take(stats.clusters_probed()).map(|c| c.node));
        for row in &stats.quantized_trace.scored_rows {
            assert!(opened.contains(&(segment.ordinal, row.block)));
        }
    }
    Ok((fruit.results, opened))
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn least(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::INFINITY, f64::min)
}

fn most(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// M2: one budget shared by `M2_SEARCHERS` searchers, for plain top-`K` and distinct `K`. The
/// reference opened set of a query is the one of the first single-searcher repetition.
#[test]
#[ignore = "measurement; run by hand in a release build"]
fn m2_one_budget_shared_by_searchers() -> crate::Result<()> {
    let fixture = m2_fixture()?;
    let ordinals = fixture.ordinals()?;
    let key_of = |address: &DocAddress| (ordinals[address] % KEYS) as u64;
    let searcher = fixture.index.reader()?.searcher();
    let segments: Vec<_> = searcher
        .segment_readers()
        .iter()
        .enumerate()
        .map(|(ordinal, reader)| VectorSegment::from((ordinal as u32, reader)))
        .collect();
    assert_eq!(segments.len(), M2_SEGMENTS);
    let queries = m1_queries();
    let truth = queries
        .iter()
        .map(|query| fixture.oracle(&AllQuery, query, usize::MAX))
        .collect::<crate::Result<Vec<_>>>()?;
    let best_keys = |ranked: &[(Score, DocAddress)]| {
        let mut seen = HashSet::new();
        ranked
            .iter()
            .map(|(_, address)| key_of(address))
            .filter(|key| seen.insert(*key))
            .take(K)
            .collect::<HashSet<u64>>()
    };
    let group = fixture.index.schema().get_field("group")?;

    println!(
        "\nM2: {M2_SEGMENTS} segments, {QUERIES} queries, {M2_REPETITIONS} repetitions; mean \
         (least to most) over queries and repetitions\n"
    );
    println!(
        "| arm | budget | searchers | recall | clusters opened | of them in the 1-searcher set |"
    );
    println!("|---|---|---|---|---|---|");
    for (arm, key) in [
        ("plain top-100", None),
        ("distinct K=100 integer key", Some(group)),
    ] {
        for budget in BUDGETS {
            let mut reference: Vec<Opened> = Vec::new();
            for searchers in M2_SEARCHERS {
                let (mut recalls, mut counts, mut shared) = (Vec::new(), Vec::new(), Vec::new());
                for repetition in 0..M2_REPETITIONS {
                    for (q, query) in queries.iter().enumerate() {
                        let (results, opened) = shared_budget_search(
                            &fixture, &segments, searchers, budget, key, query,
                        )?;
                        if searchers == 1 && repetition == 0 {
                            reference.push(opened.clone());
                        }
                        let recall = match key {
                            None => {
                                let rows: HashSet<DocAddress> = truth[q]
                                    .iter()
                                    .take(K)
                                    .map(|(_, address)| *address)
                                    .collect();
                                let found = results
                                    .iter()
                                    .filter(|(_, address)| rows.contains(address))
                                    .count();
                                found as f64 / rows.len() as f64
                            }
                            Some(_) => {
                                let keys = best_keys(&truth[q]);
                                let found = best_keys(&results).intersection(&keys).count();
                                found as f64 / keys.len() as f64
                            }
                        };
                        recalls.push(recall);
                        counts.push(opened.len() as f64);
                        shared.push(opened.intersection(&reference[q]).count() as f64);
                    }
                }
                println!(
                    "| {arm} | {budget} | {searchers} | {:.4} ({:.4} to {:.4}) | {:.1} ({:.0} to \
                     {:.0}) | {:.1} ({:.0} to {:.0}) |",
                    mean(&recalls),
                    least(&recalls),
                    most(&recalls),
                    mean(&counts),
                    least(&counts),
                    most(&counts),
                    mean(&shared),
                    least(&shared),
                    most(&shared),
                );
            }
        }
    }
    Ok(())
}
