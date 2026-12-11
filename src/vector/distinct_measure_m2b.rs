//! M2b: one budget shared by several searchers that each hold their own segments' share of the
//! whole cluster ranking. Run by hand, in a release build:
//! `cargo test --release --lib distinct_measure_m2b -- --ignored --nocapture --test-threads 1`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::collector::{Collector, TopDocs};
use crate::query::AllQuery;
use crate::schema::{Field, Metric};
use crate::vector::params::ProbeParams;
use crate::vector::test_support::{Fixture, FixtureSpec, Lcg};
use crate::vector::{
    AtomicVectorWork, Candidate, ClusterRef, SharedVectorWork, TopClustersBySimilarityCollector,
    VectorFilterStrategy, VectorSearchBudget, VectorSegment,
};
use crate::{DocAddress, Score};

const DIM: usize = 64;
const CLUSTERS: usize = 128;
const KEYS: usize = 16_384;
const ROWS_PER_KEY: usize = 4;
const SEGMENTS: usize = 8;
const QUERIES: usize = 8;
const K: usize = 100;
const BUDGETS: [usize; 2] = [10, 100];
const SEARCHERS: [usize; 3] = [1, 4, 8];
const REPETITIONS: usize = 20;

type Hits = Vec<(Score, DocAddress)>;

/// The `(segment, cluster)` of each cluster a search opened.
type Opened = HashSet<ClusterRef>;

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

/// `KEYS` keys of `ROWS_PER_KEY` rows each over `SEGMENTS` segments, the rows of a key within a
/// small noise of its base; row `ordinal` holds key `ordinal % KEYS`.
fn fixture() -> crate::Result<Fixture> {
    let (centroids, bases) = bases();
    let mut rng = Lcg(0xc0ffee);
    let vectors = (0..KEYS * ROWS_PER_KEY)
        .map(|ordinal| add(&bases[ordinal % KEYS], &rng.vector(DIM, 0.02)))
        .collect();
    FixtureSpec::ivf(Metric::L2, centroids, vectors)
        .segments(SEGMENTS)
        .schedule(&[1, 1])
        .keys(|ordinal| Some((ordinal % KEYS) as u64))
        .build()
}

fn queries() -> Vec<Vec<f32>> {
    let (_, bases) = bases();
    let mut rng = Lcg(0xbeef);
    (0..QUERIES)
        .map(|query| add(&bases[query * 1999 + 17], &rng.vector(DIM, 0.3)))
        .collect()
}

fn params(budget: usize) -> ProbeParams {
    ProbeParams {
        max_probe: budget,
        filter_strategy: Some(VectorFilterStrategy::Pre {
            uses_fast_fields: true,
        }),
        ..ProbeParams::prefilter()
    }
}

/// The clusters of every segment ranked once for `query` under `budget`: cut to the candidates
/// the budget asks routing for, or everything the ranking holds.
fn ranking(
    fixture: &Fixture,
    segments: &[VectorSegment],
    budget: usize,
    query: &[f32],
    whole: bool,
) -> crate::Result<Vec<Candidate<ClusterRef>>> {
    let weight = fixture.weight(&AllQuery)?;
    let params = params(budget);
    let work = VectorSearchBudget::for_segments(fixture.field, &params, segments)?;
    let prepared = TopDocs::with_limit(K)
        .order_by_similarity(fixture.field, query.to_vec())
        .with_probe_params(params.clone())
        .prepare(weight.as_ref(), segments, work, |_| {})?;
    let mut router =
        TopClustersBySimilarityCollector::new(fixture.field, query.to_vec(), params, 1.0)?
            .with_budget(work);
    if whole {
        router = router.without_candidate_limit();
    }
    router.collect_segments(&prepared.routing_segments(), |_| {})
}

/// The clusters one search opens when one meter walks the whole ranking in rank order: what the
/// budget buys.
fn bought(
    fixture: &Fixture,
    segments: &[VectorSegment],
    budget: usize,
    query: &[f32],
) -> crate::Result<usize> {
    let weight = fixture.weight(&AllQuery)?;
    let collector = TopDocs::with_limit(K)
        .order_by_similarity(fixture.field, query.to_vec())
        .with_probe_params(params(budget))
        .build_for_segments(weight.as_ref(), segments, |_| {})?;
    let fruits = collector.collect_segments(weight.as_ref(), segments, |_| {})?;
    let fruit = collector.merge_fruits(fruits)?;
    Ok(fruit
        .stats
        .iter()
        .map(|stats| stats.clusters_probed())
        .sum())
}

/// One search by `searchers` searchers under one budget: segment `i` is scanned by searcher
/// `i % searchers` from its own segments' share of `candidates`, the searchers run concurrently
/// and charge one work counter, and their fruits are merged. Returns the hits and the
/// `(segment, cluster)` of every cluster opened.
fn shared_budget_search(
    fixture: &Fixture,
    segments: &[VectorSegment],
    candidates: &[Candidate<ClusterRef>],
    searchers: usize,
    budget: usize,
    key: Option<Field>,
    query: &[f32],
) -> crate::Result<(Hits, Opened)> {
    let weight = fixture.weight(&AllQuery)?;
    let params = params(budget);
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
    let shared: Option<Arc<dyn SharedVectorWork>> = Some(Arc::new(AtomicVectorWork::default()));
    let fruits = std::thread::scope(|scope| {
        groups
            .iter()
            .map(|group| {
                let prepared = builder().prepare(weight.as_ref(), group, work, |_| {})?;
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

fn spread(values: &[f64], digits: usize) -> String {
    format!(
        "{:.1} ({:.digits$} to {:.digits$})",
        mean(values),
        least(values),
        most(values)
    )
}

/// M2b: first the length of the ranking against the clusters the budget buys; when the whole
/// ranking is longer for some query, one budget shared by `SEARCHERS` searchers over the whole
/// ranking, for plain top-`K` and distinct `K`. The reference opened set of a query is the one
/// of the first single-searcher repetition.
#[test]
#[ignore = "measurement; run by hand in a release build"]
fn m2b_one_budget_shared_over_the_whole_ranking() -> crate::Result<()> {
    let fixture = fixture()?;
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
    let queries = queries();

    println!(
        "\nM2b ranking: {SEGMENTS} segments x {CLUSTERS} clusters, {QUERIES} queries; mean (least \
         to most) over queries\n"
    );
    println!(
        "| budget | clusters in the ranking cut to the budget | clusters in the whole ranking | \
         clusters the budget buys |"
    );
    println!("|---|---|---|---|");
    let mut rankings: HashMap<(usize, usize), Vec<Candidate<ClusterRef>>> = HashMap::new();
    let mut binds = false;
    for budget in BUDGETS {
        let (mut cut, mut whole, mut buys) = (Vec::new(), Vec::new(), Vec::new());
        for (q, query) in queries.iter().enumerate() {
            cut.push(ranking(&fixture, &segments, budget, query, false)?.len() as f64);
            let candidates = ranking(&fixture, &segments, budget, query, true)?;
            whole.push(candidates.len() as f64);
            buys.push(bought(&fixture, &segments, budget, query)? as f64);
            binds |= whole[q] > buys[q];
            rankings.insert((budget, q), candidates);
        }
        println!(
            "| {budget} | {} | {} | {} |",
            spread(&cut, 0),
            spread(&whole, 0),
            spread(&buys, 0)
        );
    }
    if !binds {
        println!(
            "\nM2b: the whole ranking is never longer than what the budget buys; the shared \
             counter cannot bind through this path."
        );
        return Ok(());
    }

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
        "\nM2b: each searcher holds its segments' share of the whole ranking; {REPETITIONS} \
         repetitions; mean (least to most) over queries and repetitions\n"
    );
    println!(
        "| arm | budget | searchers | recall | clusters opened | of them in the 1-searcher set | \
         worst rank opened |"
    );
    println!("|---|---|---|---|---|---|---|");
    for (arm, key) in [
        ("plain top-100", None),
        ("distinct K=100 integer key", Some(group)),
    ] {
        for budget in BUDGETS {
            let mut reference: Vec<Opened> = Vec::new();
            for searchers in SEARCHERS {
                let (mut recalls, mut counts) = (Vec::new(), Vec::new());
                let (mut shared, mut worst) = (Vec::new(), Vec::new());
                for repetition in 0..REPETITIONS {
                    for (q, query) in queries.iter().enumerate() {
                        let candidates = &rankings[&(budget, q)];
                        let (results, opened) = shared_budget_search(
                            &fixture, &segments, candidates, searchers, budget, key, query,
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
                        let rank = candidates
                            .iter()
                            .rposition(|candidate| opened.contains(&candidate.node))
                            .map_or(0, |position| position + 1);
                        recalls.push(recall);
                        counts.push(opened.len() as f64);
                        shared.push(opened.intersection(&reference[q]).count() as f64);
                        worst.push(rank as f64);
                    }
                }
                println!(
                    "| {arm} | {budget} | {searchers} | {:.4} ({:.4} to {:.4}) | {} | {} | {} |",
                    mean(&recalls),
                    least(&recalls),
                    most(&recalls),
                    spread(&counts, 0),
                    spread(&shared, 0),
                    spread(&worst, 0),
                );
            }
        }
    }
    Ok(())
}
