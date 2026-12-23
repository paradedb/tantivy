//! Router source tests: cluster admission and work accounting, with no scan.

use std::ops::{Bound, Range};

use common::BitSet;

use crate::collector::{Collector, TopDocs};
use crate::query::{AllQuery, EnableScoring, Query, RangeQuery};
use crate::schema::{Metric, VectorDType};
use crate::vector::diagnostics::VectorStorageFormat;
use crate::vector::filter::{DocFilter, GatedRows, RowGate};
use crate::vector::params::{
    LocatedPath, Prefetch, ProbeParams, Selectivity, StepRunner, DEFAULT_FIXED_PROBE_COST_ROWS,
};
use crate::vector::search::cluster_source::ClusterSource;
use crate::vector::search::segment::plan::ScanInput;
use crate::vector::search::source::controller::ProbeTermination;
use crate::vector::search::source::router::{RouterClusters, RouterReport};
use crate::vector::storage::io::test_support::ColdDirectory;
use crate::vector::storage::reader::{prefetch_fast_fields, prefetch_vector_index};
use crate::vector::test_support::{
    first_segment, DocsWeight, Fixture, FixtureSpec, Lcg, SegmentRun,
};
use crate::vector::tests::{exhaustive_params, routed_exhaustive_params, TestVectorIndex};
use crate::vector::{PostFilterStage, RouterKind, VectorFilterStrategy, VectorSegment};
use crate::{DocAddress, DocId, Index, Score, Term};

// --- Driver ---

/// What a walk over a router source admitted.
struct Walk {
    clusters: Vec<usize>,
    rows: usize,
    report: RouterReport,
}

/// Walks the first segment's router source, admitting every row of every cluster.
fn walk(seg: &SegmentRun<'_>) -> crate::Result<Walk> {
    let Some(ScanInput::Routed { filter, budget, .. }) = seg.input()? else {
        panic!("the router source walks router plans");
    };
    let mut source = RouterClusters::from_ranked(
        seg.reader,
        seg.routing.unwrap().ranked_clusters(),
        budget,
        filter,
        seg.segment,
        None,
    );
    let mut clusters = Vec::new();
    let mut rows = 0;
    while let Some((cluster, len)) = source.next()?.map(|rows| (rows.cluster, rows.len())) {
        clusters.push(cluster);
        rows += len;
        source.admitted(len)?;
    }
    Ok(Walk {
        clusters,
        rows,
        report: source.finish(),
    })
}

/// A walk over `fixture`'s first segment.
fn walk_fixture(
    fixture: &Fixture,
    filter: &dyn Query,
    query: &[f32],
    k: usize,
    params: ProbeParams,
) -> crate::Result<Walk> {
    fixture.with_segment(filter, query, k, &params, walk)
}

/// A 2-d fixture with `sizes[c]` docs around centroid `[10 c, 0]`.
fn sized_fixture(sizes: &[usize], spacing: f32) -> crate::Result<Fixture> {
    let centroids: Vec<Vec<f32>> = (0..sizes.len())
        .map(|c| vec![c as f32 * 10.0, 0.0])
        .collect();
    let mut vectors = Vec::new();
    for (c, &size) in sizes.iter().enumerate() {
        for i in 0..size {
            vectors.push(vec![c as f32 * 10.0 + i as f32 * spacing, 0.0]);
        }
    }
    FixtureSpec::ivf(Metric::L2, centroids, vectors).build()
}

/// Up to six separated clusters of six docs.
fn separated_fixture(clusters: usize) -> crate::Result<Fixture> {
    let centroids: Vec<Vec<f32>> = [
        [1.0, 1.0],
        [11.0, 1.0],
        [21.0, 1.0],
        [1.0, 11.0],
        [11.0, 11.0],
        [21.0, 11.0],
    ]
    .iter()
    .take(clusters)
    .map(|c| c.to_vec())
    .collect();
    let per = 36 / 6;
    let vectors = (0..clusters * per)
        .map(|i| {
            let c = &centroids[i / per];
            let offset = (i % per) as f32 * 0.01;
            vec![c[0] + offset, c[1] + offset]
        })
        .collect();
    FixtureSpec::ivf(Metric::L2, centroids, vectors).build()
}

/// A budget of `max_probe` on the routed path.
fn budget_params(max_probe: usize) -> ProbeParams {
    ProbeParams {
        max_probe,
        min_probe_clusters: 1,
        exact_plan: false,
        located: LocatedPath::Off,
        ..Default::default()
    }
}

// --- Charges ---

/// Opens charge `x` and scored rows `(1 - x)/n_avg`: an exhaustive unfiltered walk charges
/// exactly the cluster count, skew moves the stop point, and filtered rows charge nothing.
#[test]
fn controller_charges_opens_and_scored_rows() -> crate::Result<()> {
    // Sizes [5, 2, 2, 1]: an exhaustive walk charges exactly C = 4 whatever the skew.
    let fixture = sized_fixture(&[5, 2, 2, 1], 0.01)?;
    let full = walk_fixture(
        &fixture,
        &AllQuery,
        &[0.0, 0.0],
        11,
        budget_params(usize::MAX),
    )?;
    assert_eq!(full.report.probe.termination, ProbeTermination::Exhausted);
    assert!(
        (full.report.probe.work_charged - 4.0).abs() <= 4e-6,
        "{:?}",
        full.report
    );

    // Sizes [30, 2, 2, 2, 2, 2]: n_avg = 20/3, x ~ 0.1975, a row ~ 0.1204. At a budget of 5
    // the big cluster charges ~3.809 and each small one ~0.438, so the fourth open crosses it.
    let fixture = sized_fixture(&[30, 2, 2, 2, 2, 2], 0.001)?;
    let skewed = walk_fixture(&fixture, &AllQuery, &[0.0, 0.0], 41, budget_params(5))?;
    let probe = skewed.report.probe;
    assert_eq!(probe.termination, ProbeTermination::Ceiling);
    assert_eq!(skewed.clusters.len(), 4, "{:?}", skewed.report);
    assert!((probe.work_charged - 5.123).abs() < 2e-3, "{probe:?}");
    let last_charge = 0.1975 + 2.0 * 0.1204;
    assert!(
        probe.work_charged > 5.0 && probe.work_charged - 5.0 <= last_charge + 1e-4,
        "the overrun is at most the last cluster's charge: {probe:?}"
    );

    // Sizes [20, 2]: three of cluster 0's docs pass the filter; the rest are walked, not charged.
    let fixture = sized_fixture(&[20, 2], 0.001)?;
    let n_avg = 11.0;
    let x = DEFAULT_FIXED_PROBE_COST_ROWS / (DEFAULT_FIXED_PROBE_COST_ROWS + n_avg);
    let row = (1.0 - x) / n_avg;
    let docs = fixture.cluster_docs(0)?[0][..3].to_vec();
    let max_doc = first_segment(&fixture.index.reader()?.searcher())
        .1
        .max_doc();
    let filtered = fixture.with_segment(
        &AllQuery,
        &[0.0, 0.0],
        23,
        &budget_params(usize::MAX),
        |seg| {
            let weight = DocsWeight { max_doc, docs };
            walk(&SegmentRun {
                weight: &weight,
                ..*seg
            })
        },
    )?;
    let counters = filtered.report.counters;
    assert_eq!(counters.postings_row + counters.postings_skipped, 2);
    assert_eq!(counters.vectors_visited, 22);
    assert_eq!(filtered.rows, 3);
    assert!(
        (filtered.report.probe.work_charged as f64 - (2.0 * x + 3.0 * row)).abs() < 1e-5,
        "two opens and three rows: {:?}",
        filtered.report
    );

    Ok(())
}

// --- Termination ---

fn grid(metric: Metric, router: RouterKind) -> crate::Result<Fixture> {
    Ok(TestVectorIndex::builder(VectorDType::F32)
        .metric(metric)
        .router(router)
        .vector_storage_format(VectorStorageFormat::Ivf)
        .build()?
        .into())
}

/// The loop stops on the ceiling or on exhaustion.
#[test]
fn probe_termination() -> crate::Result<()> {
    // Ceiling: a budget of one cluster stops after the first.
    let fixture = separated_fixture(6)?;
    let ceiling = walk_fixture(&fixture, &AllQuery, &[11.0, 11.0], 3, budget_params(1))?;
    assert_eq!(ceiling.report.probe.termination, ProbeTermination::Ceiling);
    assert_eq!(ceiling.clusters.len(), 1);

    // Exhausted: an exhaustive walk opens every cluster and admits every row.
    // Exact: Stacked's 25% top prune cannot hand the probe every list on a 3x3 grid.
    let fixture = grid(Metric::L2, RouterKind::Exact)?;
    let exhausted = walk_fixture(&fixture, &AllQuery, &[0.0, 0.0], 64, exhaustive_params(9))?;
    let counters = exhausted.report.counters;
    assert_eq!(
        exhausted.report.probe.termination,
        ProbeTermination::Exhausted
    );
    assert_eq!(counters.postings_row + counters.postings_skipped, 9);
    let docs = first_segment(&fixture.index.reader()?.searcher())
        .1
        .max_doc() as usize;
    assert_eq!(exhausted.rows, docs);

    // A binding budget is recorded, stops before exhaustion, and overshoots by at most one
    // cluster's charge.
    let fixture = grid(Metric::L2, RouterKind::Exact)?;
    let params = budget_params(2);
    let probe = fixture.with_segment(&AllQuery, &[0.0, 0.0], 3, &params, |seg| {
        let (budget, n_avg, x) =
            params.resolved_work_budget(seg.index.num_clusters(), seg.index.num_rows())?;
        let clusters = seg.index.num_clusters();
        let rows = seg.index.num_rows() as f64;
        let walk = walk(seg)?;
        assert!(budget < clusters as f64, "the budget binds");
        assert!(walk.clusters.len() < clusters);
        let probe = walk.report.probe;
        assert!((probe.work_budget as f64 - budget).abs() <= 1e-6 * budget);
        assert!(probe.work_charged as f64 > budget);
        assert!(probe.work_charged as f64 <= budget + x + rows * (1.0 - x) / n_avg + 1e-6);
        Ok(probe)
    })?;
    assert_eq!(probe.termination, ProbeTermination::Ceiling);
    Ok(())
}

// --- Exhaustive search ---

/// A random 2-d point away from the origin, so cosine's normalization stays well-conditioned.
fn point(rng: &mut Lcg) -> Vec<f32> {
    loop {
        let point = rng.vector(2, 8.0);
        if point[0] * point[0] + point[1] * point[1] > 0.25 {
            return point;
        }
    }
}

/// One search fixture: its geometry, query and k.
struct SearchCase {
    name: String,
    metric: Metric,
    centroids: Vec<Vec<f32>>,
    docs: Vec<Vec<f32>>,
    query: Vec<f32>,
    k: usize,
}

/// Exhaustive routing visits every cluster and matches the exact oracle, including ties.
#[test]
fn exhaustive_routing_matches_oracle() -> crate::Result<()> {
    let mut rows = Vec::new();
    for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
        for seed in [11u64, 29, 47] {
            let mut rng = Lcg(seed ^ ((metric as u64) << 32));
            rows.push(SearchCase {
                name: format!("{metric:?} seed {seed}"),
                metric,
                centroids: (0..5).map(|_| point(&mut rng)).collect(),
                docs: (0..40).map(|_| point(&mut rng)).collect(),
                query: point(&mut rng),
                k: 5,
            });
        }
    }
    // The two nearest documents tie under L2.
    rows.push(SearchCase {
        name: "L2 tie".into(),
        metric: Metric::L2,
        centroids: vec![vec![0.0, 4.0], vec![4.0, 0.0], vec![8.0, 0.0]],
        docs: vec![vec![0.0, 2.0], vec![2.0, 0.0], vec![7.0, 0.0]],
        query: vec![0.0, 0.0],
        k: 1,
    });
    // Equal dot products in different clusters.
    rows.push(SearchCase {
        name: "Dot tie".into(),
        metric: Metric::Dot,
        centroids: vec![vec![2.0, 0.0], vec![4.0, 4.0]],
        docs: vec![vec![3.0, 0.0], vec![3.0, 4.0]],
        query: vec![1.0, 0.0],
        k: 1,
    });
    for SearchCase {
        name,
        metric,
        centroids,
        docs,
        query,
        k,
    } in rows
    {
        let fixture = FixtureSpec::ivf(metric, centroids, docs).build()?;
        let oracle = fixture.oracle(&AllQuery, &query, k)?;
        let walk = walk_fixture(&fixture, &AllQuery, &query, k, exhaustive_params(5))?;
        assert_eq!(
            walk.report.counters.postings_row + walk.report.counters.postings_skipped,
            fixture.cluster_docs(0)?.len(),
            "{name}"
        );
        let cluster_docs = fixture.cluster_docs(0)?;
        for (_, address) in &oracle {
            let home = cluster_docs
                .iter()
                .position(|docs| docs.contains(&address.doc_id))
                .expect("member's cluster");
            assert!(
                walk.clusters.contains(&home),
                "{name}: member's cluster {home} skipped"
            );
        }
        let fruit = fixture.search(&AllQuery, &query, k, exhaustive_params(5))?;
        assert_eq!(
            fruit.results, oracle,
            "{name}: exhaustive top-k equals the oracle"
        );
    }
    Ok(())
}

/// Every gate keeps the offsets of the rows that match and are alive, in order, and counts the
/// rows the filter dropped and the matching rows that are dead, as a branching reference does.
#[test]
fn row_gates_match_the_branching_reference() {
    use crate::fastfield::AliveBitSet;

    let max_doc = 500;
    let mut rng = Lcg(3);
    let mut filter = BitSet::with_max_value(max_doc);
    let mut deleted = Vec::new();
    for doc in 0..max_doc {
        if rng.next_f32() > 0.0 {
            filter.insert(doc);
        }
        if rng.next_f32() > 0.6 {
            deleted.push(doc);
        }
    }
    let alive = AliveBitSet::for_test_from_deleted_docs(&deleted, max_doc);
    let filter = std::sync::Arc::new(filter);
    let doc_ids: Vec<DocId> = (0..max_doc).filter(|_| rng.next_f32() > 0.3).collect();
    let gates = [
        (true, false, RowGate::AliveOnly(&alive)),
        (
            false,
            true,
            RowGate::FilterOnly(std::sync::Arc::clone(&filter)),
        ),
        (
            true,
            true,
            RowGate::FilterAndAlive {
                filter: std::sync::Arc::clone(&filter),
                alive: &alive,
            },
        ),
    ];
    for (checks_alive, checks_filter, gate) in gates {
        for docs in [&doc_ids[..], &doc_ids[..1], &[]] {
            let (mut want, mut pruned_filter, mut pruned_dead) = (Vec::new(), 0, 0);
            for (offset, &doc) in (0u32..).zip(docs) {
                if checks_filter && !filter.contains(doc) {
                    pruned_filter += 1;
                } else if checks_alive && !alive.is_alive(doc) {
                    pruned_dead += 1;
                } else {
                    want.push(offset);
                }
            }
            let mut offsets = vec![7; 3];
            let gated = gate.select(docs, &mut offsets, &[]);
            assert_eq!(offsets, want);
            assert_eq!(
                gated,
                GatedRows {
                    all: false,
                    pruned_filter,
                    pruned_dead,
                }
            );
        }
    }
}

#[test]
fn row_gate_bookkeeping() -> crate::Result<()> {
    // The row gate keeps the filter's offsets; an open gate keeps every row unread.
    let mut filter = BitSet::with_max_value(32);
    filter.insert(4);
    filter.insert(12);
    let mut offsets = Vec::new();
    let gated = RowGate::new(DocFilter::Docs(filter.into()), None).select(
        &[4, 9, 12, 22],
        &mut offsets,
        &[],
    );
    assert_eq!(
        gated,
        GatedRows {
            all: false,
            pruned_filter: 2,
            pruned_dead: 0,
        }
    );
    assert_eq!(offsets, [0, 2]);
    let open = RowGate::new(DocFilter::All, None);
    assert!(open.is_open());
    assert!(open.select(&[], &mut offsets, &[]).all);
    assert!(offsets.is_empty());

    // A gated cluster carries its rows' doc ids, aligned with its offsets; an open one reads none.
    let fixture = separated_fixture(2)?;
    let docs = fixture.cluster_docs(0)?;
    let max_doc = first_segment(&fixture.index.reader()?.searcher())
        .1
        .max_doc();
    let keep: Vec<DocId> = docs
        .iter()
        .flat_map(|docs| docs.iter().step_by(2).copied())
        .collect();
    fixture.with_segment(
        &AllQuery,
        &[1.0, 1.0],
        100,
        &routed_exhaustive_params(2),
        |seg| {
            let weight = DocsWeight {
                max_doc,
                docs: keep.clone(),
            };
            let gated = SegmentRun {
                weight: &weight,
                ..*seg
            };
            for (run, open) in [(seg, true), (&gated, false)] {
                let Some(ScanInput::Routed { filter, budget, .. }) = run.input()? else {
                    panic!("the router source walks router plans");
                };
                let mut source = RouterClusters::from_ranked(
                    run.reader,
                    run.routing.unwrap().ranked_clusters(),
                    budget,
                    filter,
                    run.segment,
                    None,
                );
                while let Some(rows) = source.next()? {
                    match rows.docs {
                        None => assert!(open),
                        Some(given) => {
                            assert!(!open);
                            assert_eq!(given.len(), rows.len());
                            assert!(given.iter().all(|doc| keep.contains(doc)));
                        }
                    }
                    let len = rows.len();
                    source.admitted(len)?;
                }
            }
            Ok(())
        },
    )?;
    Ok(())
}

// --- Look-ahead ---

/// Hints up to `clusters` clusters ahead, over [`ColdDirectory`] in passes.
fn prefetching(clusters: usize) -> Prefetch {
    Prefetch {
        clusters,
        passes: StepRunner::new(ColdDirectory::passes),
        ..Default::default()
    }
}

/// A search's hits, its reads of the vector file, and its hints, each after a number of reads.
struct Traced {
    hits: Vec<(Score, DocAddress)>,
    reads: Vec<Range<usize>>,
    hints: Vec<(usize, Range<usize>)>,
}

impl Traced {
    /// The `hints` that no later read asks for.
    fn unread(&self, hints: &[(usize, Range<usize>)]) -> Vec<(usize, Range<usize>)> {
        let mut unread = hints.to_vec();
        unread.retain(|(before, range)| !self.reads[*before..].contains(range));
        unread
    }
}

/// Searches `fixture` segment by segment or, with `shared`, all segments under one ranking.
fn traced_search(
    fixture: &Fixture,
    filter: &dyn Query,
    query: &[f32],
    params: ProbeParams,
    shared: bool,
) -> crate::Result<Traced> {
    let builder = TopDocs::with_limit(10)
        .order_by_similarity(fixture.field, query.to_vec())
        .with_probe_params(params);
    let searcher = fixture.index.reader()?.searcher();
    let fruit = if shared {
        let segments: Vec<_> = (0..)
            .zip(searcher.segment_readers())
            .map(VectorSegment::from)
            .collect();
        let weight = fixture.weight(filter)?;
        let collector = builder.build_for_segments(weight.as_ref(), &segments, |_| {})?;
        fixture.clear_reads();
        collector.merge_fruits(collector.collect_segments(weight.as_ref(), &segments, |_| {})?)?
    } else {
        let collector = builder.build_for_searcher(&searcher, filter)?;
        fixture.clear_reads();
        searcher.search(filter, &collector)?
    };
    Ok(Traced {
        hits: fruit.results,
        reads: fixture
            .reads()
            .into_iter()
            .map(|(_, range)| range)
            .collect(),
        hints: fixture.hints(),
    })
}

/// What a scan may read of a cluster before it has looked at the cluster's doc ids.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Opens {
    Band,
    DocIdsAndBand,
    DocIds,
}

/// Hints precede the reads they announce, announce only reads the scan makes, never name payload a
/// doc-id check could skip, and leave hits and payload reads as they are without hints.
#[test]
fn hints_announce_reads_and_change_nothing() -> crate::Result<()> {
    let spec = || {
        FixtureSpec::clustered(Metric::L2, 64, 16, 2048)
            .schedule(&[1, 4])
            .label("even", |ordinal| ordinal % 2 == 0)
            .paged()
    };
    let post = |stage| VectorFilterStrategy::Post {
        stage,
        estimated_selectivity: 0.5,
    };
    let pre = VectorFilterStrategy::Pre {
        uses_fast_fields: false,
    };
    let before = post(PostFilterStage::BeforeQuantizedScoring);
    let after = post(PostFilterStage::AfterQuantizedScoring);
    let mut query = vec![0.01; 64];
    query[3] = 1.0;
    for (spec, filtered, strategy, opens) in [
        (spec(), false, pre, Opens::Band),
        (spec().replicated(), false, pre, Opens::DocIdsAndBand),
        (spec().deletes(&[3, 700]), false, pre, Opens::DocIds),
        (spec(), true, pre, Opens::DocIds),
        (spec(), true, before, Opens::DocIds),
        (spec().replicated(), true, pre, Opens::DocIds),
        (spec().replicated(), true, before, Opens::DocIds),
        (spec(), true, after, Opens::Band),
        (spec().replicated(), true, after, Opens::DocIdsAndBand),
    ] {
        let replicated = spec.replicated;
        let fixture = spec.build()?;
        let ranges = fixture.column_ranges()?;
        let even = fixture.filter("even");
        let filter: &dyn Query = if filtered { &even } else { &AllQuery };
        for shared in [false, true] {
            let case = format!("{filtered} {strategy:?} {opens:?} shared {shared}");
            let search = |clusters| {
                let params = ProbeParams {
                    max_probe: 9,
                    filter_strategy: Some(strategy),
                    prefetch: prefetching(clusters),
                    ..routed_exhaustive_params(16)
                };
                traced_search(&fixture, filter, &query, params, shared)
            };
            let off = search(0)?;
            let on = search(4)?;
            assert!(off.hints.is_empty(), "{case}");
            assert_eq!(on.hits, off.hits, "{case}");
            // Placing a hint reads the cluster's block offsets ahead of time.
            // Rows that are checked first have their DocIds read ahead of time too.
            let payload = |traced: &Traced| {
                let mut reads = traced.reads.clone();
                reads.retain(|read| !ranges.block_offsets.contains(read));
                if opens == Opens::DocIds {
                    reads.sort_unstable_by_key(|read| (read.start, read.end));
                }
                reads
            };
            assert_eq!(payload(&on), payload(&off), "{case}");
            // Every read of layer 0 is hinted before it is made, whatever was checked first.
            for (at, read) in on.reads.iter().enumerate() {
                let in_band =
                    |band: &&Range<usize>| band.start <= read.start && read.end <= band.end;
                if ranges.bands.iter().flatten().any(|band| in_band(&band)) {
                    let hinted = on.hints.iter().any(|(before, hint)| {
                        *before <= at && hint.start <= read.start && read.end <= hint.end
                    });
                    assert!(hinted, "{case}: {read:?}");
                }
            }

            // The hints of the probe name a cluster's opening reads; those of rows in hand follow.
            let mut opening_hints = Vec::new();
            let mut opened = 0;
            for (docs, band) in ranges.docs.iter().zip(&ranges.bands) {
                let (docs, band) = (docs.clone().unwrap(), band.clone().unwrap());
                let reads = match opens {
                    Opens::Band => vec![band],
                    Opens::DocIds => vec![docs],
                    Opens::DocIdsAndBand => vec![docs, band],
                };
                opened += usize::from(on.reads.contains(&reads[0]));
                let hint = reads[0].start..reads[reads.len() - 1].end;
                if let Some((before, _)) = on.hints.iter().find(|(_, range)| *range == hint) {
                    for range in &reads {
                        let read = on.reads.iter().position(|read| read == range);
                        assert!(read.is_some_and(|read| read >= *before), "{case}: {hint:?}");
                    }
                    opening_hints.push(hint);
                }
            }
            // Every opened cluster is hinted, once.
            assert_eq!(opening_hints.len(), opened, "{case}");
            let mut later = on.hints.clone();
            later.retain(|(_, range)| !ranges.block_offsets.contains(range));
            let found = later.len();
            later.retain(|(_, range)| !opening_hints.contains(range));
            assert_eq!(later.len() + opening_hints.len(), found, "{case}");
            let exact = ranges.exact.clone().unwrap();
            let (rows, layers): (Vec<_>, Vec<_>) =
                (later.into_iter()).partition(|(_, range)| exact.contains(&range.start));
            assert!(!layers.is_empty(), "{case}");
            let unread = on.unread(&layers);
            if replicated && opens == Opens::DocIds {
                // Between a checked cluster's hint and its turn, its rows may be scored through
                // their copies in other clusters.
                assert!(unread.len() * 4 < layers.len(), "{case}: {unread:?}");
            } else {
                assert_eq!(unread, [], "{case}");
            }
            // An exact score may drop a hinted row before its read; most are read.
            assert!(!rows.is_empty(), "{case}");
            assert!(on.unread(&rows).len() * 2 < rows.len(), "{case}: {rows:?}");
        }
    }
    Ok(())
}

/// On the located path the rows are known before any cluster is read, so the hints name the
/// planned reads.
#[test]
fn located_hints_name_the_planned_reads() -> crate::Result<()> {
    let fixture = FixtureSpec::clustered(Metric::L2, 64, 16, 2048)
        .schedule(&[1, 4])
        .replicated()
        .label("rare", |ordinal| ordinal % 37 == 0)
        .paged()
        .build()?;
    let ranges = fixture.column_ranges()?;
    let query = vec![0.1; 64];
    for (exact_plan, shared) in [(false, false), (false, true), (true, false), (true, true)] {
        let search = |clusters| {
            let params = ProbeParams {
                exact_plan,
                located: LocatedPath::MaxSelectivity(Selectivity::new(1.0).unwrap()),
                prefetch: prefetching(clusters),
                ..exhaustive_params(16)
            };
            traced_search(&fixture, &fixture.filter("rare"), &query, params, shared)
        };
        let (off, on) = (search(0)?, search(4)?);
        let case = format!("exact plan {exact_plan}, shared {shared}");
        assert_eq!(on.hits, off.hits, "{case}");
        let payload = |traced: &Traced| {
            let mut reads = traced.reads.clone();
            reads.retain(|read| !ranges.block_offsets.contains(read));
            reads
        };
        assert_eq!(payload(&on), payload(&off), "{case}");
        assert!(off.hints.is_empty(), "{case}");
        assert!(on.hints.len() >= 16, "{case}: {:?}", on.hints);
        assert_eq!(on.unread(&on.hints), [], "{case}");
    }
    Ok(())
}

// --- Storage waits ---

/// A key per document in no order, so its column is stored in blocks a filter reads one by one.
fn scattered_key(ordinal: usize) -> Option<u64> {
    Some(ordinal as u64 * 7919 % 10_007)
}

/// Matches the documents whose [`scattered_key`] is in the upper half, by its column.
fn upper_half(index: &Index) -> crate::Result<RangeQuery> {
    let half = Term::from_field_u64(index.schema().get_field("group")?, 5_003);
    Ok(RangeQuery::new(Bound::Included(half), Bound::Unbounded))
}

/// Searches every segment of `fixture` with nothing in memory. Returns the hits and how often the
/// search waited for storage.
fn cold_search(
    fixture: &Fixture,
    filter: &str,
    params: ProbeParams,
    shared: bool,
) -> crate::Result<(Vec<(Score, DocAddress)>, usize)> {
    let index = Index::open(ColdDirectory::new(fixture.directory.clone().unwrap()))?;
    let searcher = index.reader()?.searcher();
    let filter: Box<dyn Query> = match filter {
        "" => Box::new(AllQuery),
        "column" => Box::new(upper_half(&index)?),
        label => Box::new(fixture.filter(label)),
    };
    let mut query = vec![0.01; 64];
    query[3] = 1.0;
    let prefetch = params.prefetch;
    let builder = TopDocs::with_limit(10)
        .order_by_similarity(fixture.field, query)
        .with_probe_params(params);
    ColdDirectory::evict();
    if prefetch.enabled() {
        prefetch.passes.run(|| {
            let segments = searcher.segment_readers();
            prefetch_vector_index(segments.iter(), fixture.field, prefetch);
            prefetch_fast_fields(segments.iter(), &["group".to_string()]);
        });
    }
    let fruit = if shared {
        let segments: Vec<_> = (0..)
            .zip(searcher.segment_readers())
            .map(VectorSegment::from)
            .collect();
        let weight = filter.weight(EnableScoring::disabled_from_searcher(&searcher))?;
        let collector = builder.build_for_segments(weight.as_ref(), &segments, |_| {})?;
        collector.merge_fruits(collector.collect_segments(weight.as_ref(), &segments, |_| {})?)?
    } else {
        let collector = builder.build_for_searcher(&searcher, filter.as_ref())?;
        searcher.search(filter.as_ref(), &collector)?
    };
    Ok((fruit.results, ColdDirectory::waits()))
}

/// Hints cut the times a cold search waits for storage and leave its hits as they are, on every
/// filter stage, over one segment at a time and over all of them.
#[test]
fn a_cold_search_waits_less_with_hints() -> crate::Result<()> {
    let fixture = FixtureSpec::clustered(Metric::L2, 64, 32, 8192)
        .schedule(&[1, 2, 4])
        .label("even", |ordinal| ordinal % 2 == 0)
        .keys(scattered_key)
        .paged()
        .build()?;
    let post = |stage| VectorFilterStrategy::Post {
        stage,
        estimated_selectivity: 0.5,
    };
    let pre = VectorFilterStrategy::Pre {
        uses_fast_fields: false,
    };
    for (filter, strategy) in [
        ("", pre),
        ("even", pre),
        ("even", post(PostFilterStage::BeforeQuantizedScoring)),
        ("even", post(PostFilterStage::AfterQuantizedScoring)),
        ("column", post(PostFilterStage::BeforeQuantizedScoring)),
        ("column", post(PostFilterStage::AfterQuantizedScoring)),
    ] {
        for shared in [false, true] {
            let case = format!("{filter:?} {strategy:?} shared {shared}");
            let search = |prefetch| {
                let params = ProbeParams {
                    max_probe: 24,
                    filter_strategy: Some(strategy),
                    prefetch,
                    ..routed_exhaustive_params(32)
                };
                cold_search(&fixture, filter, params, shared)
            };
            let (hits, waits) = search(Prefetch::default())?;
            let (hinted_hits, hinted_waits) = search(prefetching(16))?;
            assert_eq!(hinted_hits, hits, "{case}");
            assert!(
                hinted_waits * 3 <= waits,
                "{case}: {hinted_waits} of {waits}"
            );
        }
    }
    Ok(())
}

/// Waves take the waits of a search over several segments down again, from some for each cluster to
/// some for each stage, and leave its hits as they are.
#[test]
fn a_cold_search_waits_less_in_waves() -> crate::Result<()> {
    let fixture = FixtureSpec::clustered(Metric::L2, 64, 32, 8192)
        .schedule(&[1, 2, 4])
        .segments(4)
        .label("even", |ordinal| ordinal % 2 == 0)
        .keys(scattered_key)
        .paged()
        .build()?;
    let post = |stage| VectorFilterStrategy::Post {
        stage,
        estimated_selectivity: 0.5,
    };
    for (filter, strategy) in [
        ("", post(PostFilterStage::BeforeQuantizedScoring)),
        ("even", post(PostFilterStage::BeforeQuantizedScoring)),
        ("column", post(PostFilterStage::BeforeQuantizedScoring)),
        ("column", post(PostFilterStage::AfterQuantizedScoring)),
    ] {
        let search = |prefetch, scan_waves| {
            let params = ProbeParams {
                max_probe: 24,
                filter_strategy: Some(strategy),
                prefetch,
                scan_waves,
                ..routed_exhaustive_params(32)
            };
            cold_search(&fixture, filter, params, true)
        };
        let (hits, waits) = search(Prefetch::default(), 0)?;
        let (hinted_hits, hinted_waits) = search(prefetching(4), 0)?;
        let (waved_hits, waved_waits) = search(prefetching(4), 2)?;
        let case = format!("{filter:?} {strategy:?}: {waits}, {hinted_waits}, {waved_waits}");
        assert_eq!(hinted_hits, hits, "{case}");
        assert_eq!(waved_hits, hits, "{case}");
        assert!(waved_waits * 3 <= hinted_waits * 2, "{case}");
    }
    Ok(())
}

/// A filter over many documents costs a few hints while its column is in memory; over a cold
/// column every document it checks is hinted.
#[test]
fn filter_hints_rest_over_a_column_in_memory() -> crate::Result<()> {
    let fixture = FixtureSpec::clustered(Metric::L2, 8, 8, 32_768)
        .keys(scattered_key)
        .paged()
        .build()?;
    let index = Index::open(ColdDirectory::new(fixture.directory.clone().unwrap()))?;
    let searcher = index.reader()?.searcher();
    let filter = upper_half(&index)?;
    // Each search has its own pruning threshold.
    let search = || {
        let strategy = VectorFilterStrategy::Post {
            stage: PostFilterStage::BeforeQuantizedScoring,
            estimated_selectivity: 0.5,
        };
        let collector = TopDocs::with_limit(100)
            .order_by_similarity(fixture.field, vec![0.1; 8])
            .with_probe_params(ProbeParams {
                filter_strategy: Some(strategy),
                prefetch: prefetching(4),
                ..routed_exhaustive_params(8)
            })
            .build_for_searcher(&searcher, &filter)?;
        crate::Result::Ok(searcher.search(&filter, &collector)?.results)
    };
    ColdDirectory::evict();
    let cold_hits = search()?;
    let cold = ColdDirectory::hints(".fast");
    let warm_hits = search()?;
    let warm = ColdDirectory::hints(".fast") - cold;
    assert_eq!(warm_hits, cold_hits);
    assert!(warm > 0 && warm * 8 < cold, "{warm} of {cold}");
    Ok(())
}

/// Until the pruning threshold is made of exact scores, a wave asks for its best rows alone, scores
/// them, and asks for the others in the order they are likely to be hits; nearly all of them are
/// read. The waves after it ask for
/// their rows at once. That holds with and without the documents in hand, and where rows of
/// segments scanned without routing hold the top k by their quantized bounds.
#[test]
fn a_wave_asks_for_its_best_rows_first_until_the_threshold_is_exact() -> crate::Result<()> {
    const ROW: usize = 64 * size_of::<f32>();
    // As far from every cluster, so that every wave holds hits.
    let query = vec![0.05; 64];
    let spec = || {
        FixtureSpec::clustered(Metric::L2, 64, 16, 2048)
            .schedule(&[1, 4])
            .label("some", |ordinal| ordinal % 3 == 0)
            .paged()
    };
    for (case, spec, located, label) in [
        ("documents not in hand", spec(), LocatedPath::Off, None),
        (
            "documents in hand",
            spec().replicated(),
            LocatedPath::Off,
            None,
        ),
        (
            "located",
            spec().replicated(),
            LocatedPath::MaxSelectivity(Selectivity::new(1.0).unwrap()),
            Some("some"),
        ),
    ] {
        let fixture = spec.build()?;
        let label = label.map(|label| fixture.filter(label));
        let filter: &dyn Query = label.as_ref().map_or(&AllQuery, |filter| filter);
        let search = |scan_waves| {
            let params = ProbeParams {
                filter_strategy: Some(VectorFilterStrategy::Pre {
                    uses_fast_fields: false,
                }),
                prefetch: prefetching(1),
                located,
                scan_waves,
                ..routed_exhaustive_params(16)
            };
            traced_search(&fixture, filter, &query, params, true)
        };
        let exact = fixture.column_ranges()?.exact.clone().unwrap();
        let plain = search(0)?;
        for waves in [1, 3] {
            let waved = search(waves)?;
            let case = format!("{case}, {waves} waves");
            assert_eq!(waved.hits, plain.hits, "{case}");
            let hints: Vec<_> = waved
                .hints
                .iter()
                .filter(|(_, hint)| exact.contains(&hint.start))
                .cloned()
                .collect();
            let rows = |hints: &[(usize, Range<usize>)]| {
                hints
                    .iter()
                    .map(|(_, hint)| hint.len() / ROW)
                    .sum::<usize>()
            };
            // Hints made between the same two reads are one request for rows.
            let requests: Vec<_> = hints.chunk_by(|a, b| a.0 == b.0).map(rows).collect();
            let unread = rows(&waved.unread(&hints));
            let case = format!("{case}: {unread} of {requests:?} unread");
            assert!((1..=10).contains(&requests[0]), "{case}");
            assert!(requests.len() > 1, "{case}");
            // At most three for the wave that ends with the exact threshold, one for each other.
            // Clusters whose documents are not in hand are asked for one by one.
            if case.starts_with("documents in hand") {
                assert!(requests.len() <= waves + 2, "{case}");
            }
            if !case.starts_with("documents not in hand") || waves == 1 {
                assert!(unread * 5 < rows(&hints), "{case}");
            }
        }
    }
    Ok(())
}

/// A search in waves returns what a search cluster by cluster returns, and hints every read of
/// DocIds and payload before it makes it.
#[test]
fn waves_change_no_hit_and_hint_every_read() -> crate::Result<()> {
    let spec = |segments| {
        FixtureSpec::clustered(Metric::L2, 64, 16, 2048)
            .schedule(&[1, 4])
            .label("even", |ordinal| ordinal % 2 == 0)
            .label("rare", |ordinal| ordinal % 37 == 0)
            .segments(segments)
            .paged()
    };
    let post = |stage| VectorFilterStrategy::Post {
        stage,
        estimated_selectivity: 0.5,
    };
    let pre = VectorFilterStrategy::Pre {
        uses_fast_fields: false,
    };
    let before = post(PostFilterStage::BeforeQuantizedScoring);
    let after = post(PostFilterStage::AfterQuantizedScoring);
    let query = |dimension| {
        let mut query = vec![0.01; dimension];
        query[3] = 1.0;
        query
    };
    // Few matching rows of a wide vector cost about what their cluster's codes cost, so a cluster's
    // plan depends on how many of them earlier clusters scored.
    let wide = |segments| {
        FixtureSpec::clustered(Metric::L2, 512, 16, 4096)
            .schedule(&[1, 4])
            .label("rare", |ordinal| ordinal % 37 == 0)
            .segments(segments)
            .replicated()
            .paged()
    };
    let mut hinted_later_layers = 0;
    for segments in [1, 3] {
        for (spec, label, strategy) in [
            (spec(segments), None, pre),
            (spec(segments).replicated(), None, pre),
            (spec(segments).deletes(&[3, 700]), None, pre),
            (spec(segments).replicated(), Some("even"), pre),
            (spec(segments), Some("even"), before),
            (spec(segments).replicated(), Some("even"), before),
            (wide(segments), Some("rare"), before),
            (spec(segments), Some("even"), after),
            (spec(segments).replicated(), Some("even"), after),
            (spec(segments).replicated(), Some("rare"), after),
        ] {
            let query = query(spec.dim);
            let fixture = spec.build()?;
            let label = label.map(|label| fixture.filter(label));
            let filter: &dyn Query = label.as_ref().map_or(&AllQuery, |filter| filter);
            for max_probe in [3, 9, 1000] {
                let search = |scan_waves, prefetch| {
                    let params = ProbeParams {
                        max_probe,
                        filter_strategy: Some(strategy),
                        prefetch,
                        scan_waves,
                        exact_plan: true,
                        ..routed_exhaustive_params(16)
                    };
                    traced_search(&fixture, filter, &query, params, true)
                };
                let plain = search(0, Prefetch::default())?;
                let once = Prefetch {
                    clusters: 1,
                    ..Default::default()
                };
                let twice = Prefetch {
                    passes: StepRunner::new(|step| {
                        step();
                        step()
                    }),
                    ..once
                };
                for (waves, prefetch) in [(1, once), (3, once), (3, twice), (0, twice), (40, once)]
                {
                    let case = format!(
                        "{segments} segments, {strategy:?}, probe {max_probe}, {waves} waves, \
                         {prefetch:?}"
                    );
                    let waved = search(waves, prefetch)?;
                    assert_eq!(waved.hits, plain.hits, "{case}");
                    if segments > 1 || waves == 0 {
                        continue;
                    }
                    let ranges = fixture.column_ranges()?;
                    let exact = ranges.exact.clone().unwrap();
                    let bands: Vec<_> = ranges.bands.iter().flatten().collect();
                    let doc_ids: Vec<_> = ranges.docs.iter().flatten().collect();
                    for (at, read) in waved.reads.iter().enumerate() {
                        let in_band = bands
                            .iter()
                            .any(|band| band.start <= read.start && read.end <= band.end);
                        let in_docs = doc_ids
                            .iter()
                            .any(|docs| docs.start <= read.start && read.end <= docs.end);
                        let after_opening = read.start >= bands[0].end && !in_band && !in_docs;
                        if !in_band && !in_docs && !exact.contains(&read.start) {
                            continue;
                        }
                        hinted_later_layers += usize::from(after_opening);
                        let hinted = waved.hints.iter().any(|(before, hint)| {
                            *before <= at && hint.start <= read.start && read.end <= hint.end
                        });
                        assert!(hinted, "{case}: {read:?}");
                    }
                }
            }
        }
    }
    assert!(hinted_later_layers > 0);
    Ok(())
}

/// Between the hint of a cluster's rows and their read, other clusters raise the threshold, and the
/// rows left can cost less to score exactly than to refine. The wave makes the read it hinted for
/// them.
#[test]
fn a_raised_threshold_keeps_the_hinted_read() -> crate::Result<()> {
    let fixture = FixtureSpec::clustered(Metric::L2, 256, 16, 4096)
        .schedule(&[1, 4])
        .label("rare", |ordinal| ordinal % 37 == 0)
        .paged()
        .build()?;
    let filter = fixture.filter("rare");
    let mut query = vec![0.01; 256];
    query[3] = 1.0;
    let search = |scan_waves| {
        let params = ProbeParams {
            max_probe: 1000,
            filter_strategy: Some(VectorFilterStrategy::Pre {
                uses_fast_fields: false,
            }),
            prefetch: prefetching(1),
            scan_waves,
            exact_plan: true,
            ..routed_exhaustive_params(16)
        };
        traced_search(&fixture, &filter, &query, params, true)
    };
    let exact = fixture.column_ranges()?.exact.clone().unwrap();
    let waved = search(1)?;
    let missed = waved.reads.iter().enumerate().filter(|(at, read)| {
        let hinted = waved
            .hints
            .iter()
            .any(|(before, hint)| before <= at && hint.start <= read.start && read.end <= hint.end);
        exact.contains(&read.start) && !hinted
    });
    assert_eq!(missed.count(), 0);
    assert_eq!(waved.hits, search(0)?.hits);
    Ok(())
}
