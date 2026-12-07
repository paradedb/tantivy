//! Process-wide observations (OS thread count and Rayon global pool initialization) live in one
//! test binary with one test so no sibling test can warm Rayon's global pool first.

use std::num::NonZeroUsize;
use std::sync::Arc;

use tantivy::index::IndexSettings;
use tantivy::indexer::{IndexWriterOptions, NoMergePolicy};
use tantivy::schema::{Metric, Schema, VectorDType, VectorOptions};
use tantivy::vector::clustering::{ClusteringParallelism, IvfClusterer, SuperKMeansClusterer};
use tantivy::vector::{RouterKind, VectorQuantizationConfig, VectorQuantizationLayer};
use tantivy::{Index, IndexWriter, TantivyDocument};

#[cfg(target_os = "linux")]
fn os_threads() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let threads = status
        .lines()
        .find_map(|line| line.strip_prefix("Threads:"))?;
    threads.trim().parse().ok()
}

#[cfg(target_os = "macos")]
fn os_threads() -> Option<usize> {
    extern "C" {
        static mach_task_self_: u32;
        fn task_threads(task: u32, threads: *mut *mut u32, count: *mut u32) -> i32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        fn vm_deallocate(task: u32, address: usize, size: usize) -> i32;
    }

    let mut threads: *mut u32 = std::ptr::null_mut();
    let mut count = 0_u32;
    unsafe {
        let task = mach_task_self_;
        if task_threads(task, &mut threads, &mut count) != 0 {
            return None;
        }
        for &port in std::slice::from_raw_parts(threads, count as usize) {
            mach_port_deallocate(task, port);
        }
        vm_deallocate(task, threads as usize, count as usize * size_of::<u32>());
    }
    Some(count as usize)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn os_threads() -> Option<usize> {
    None
}

fn synthetic_blobs(n: usize, dim: usize, centers: usize) -> Vec<f32> {
    let mut state = 0x5EED_CAFE_1234_5678_u64;
    let mut next_f32 = || -> f32 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1_u64 << 24) as f32) * 2.0 - 1.0
    };
    let centroids: Vec<Vec<f32>> = (0..centers)
        .map(|_| (0..dim).map(|_| next_f32() * 10.0).collect())
        .collect();
    let mut out = Vec::with_capacity(n * dim);
    for row in 0..n {
        let center = &centroids[row % centers];
        for &coord in center {
            out.push(coord + next_f32() * 0.5);
        }
    }
    out
}

struct MergeCase<'a> {
    name: &'a str,
    vectors: &'a [f32],
    dim: usize,
    metric: Metric,
    quantized: bool,
    replication: u8,
    router: RouterKind,
    clusterer: Arc<SuperKMeansClusterer>,
}

fn run_foreground_merge(case: &MergeCase<'_>) -> tantivy::Result<(usize, usize, Option<usize>)> {
    let options = VectorOptions::new(case.dim, case.metric).with_dtype(VectorDType::F32);
    let mut schema = Schema::builder();
    let field = schema.add_vector_field("embedding", options.clone());
    let quantization = if case.quantized {
        vec![VectorQuantizationConfig::materialize(
            "embedding".to_string(),
            &options,
            vec![VectorQuantizationLayer { bits: 1, seed: 7 }],
        )?]
    } else {
        Vec::new()
    };
    let index = Index::builder()
        .schema(schema.build())
        .settings(IndexSettings {
            vector_clustering_threshold: 1,
            vector_replication: case.replication,
            vector_quantization: quantization,
            ..IndexSettings::default()
        })
        .ivf_clusterer(Arc::clone(&case.clusterer) as Arc<dyn IvfClusterer>)
        .ivf_router(case.router)
        .create_in_ram()?;

    let threads_before_open = os_threads();
    let _reader = index.reader()?;
    assert_eq!(
        os_threads(),
        threads_before_open,
        "{}: opening an Index reader spawned OS threads",
        case.name
    );

    let mut writer: IndexWriter = index.writer_with_options(
        IndexWriterOptions::builder()
            .num_worker_threads(1)
            .num_merge_threads(1)
            .memory_budget_per_thread(50_000_000)
            .build(),
    )?;
    writer.set_merge_policy(Box::new(NoMergePolicy));

    let rows = case.vectors.len() / case.dim;
    for chunk in case.vectors.chunks_exact((rows / 2) * case.dim) {
        for vector in chunk.chunks_exact(case.dim) {
            let mut doc = TantivyDocument::new();
            doc.add_vector(field, vector);
            writer.add_document(doc)?;
        }
        writer.commit()?;
    }

    let segment_ids = index.searchable_segment_ids()?;
    assert_eq!(segment_ids.len(), 2, "{}: expected two segments", case.name);

    let threads_before = os_threads();
    let merged = writer.merge_foreground(&segment_ids, false)?;
    let threads_after = os_threads();
    assert!(merged.is_some(), "{}: merge produced a segment", case.name);

    let thread_delta = threads_before
        .zip(threads_after)
        .map(|(b, a)| a.saturating_sub(b));

    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    let vec_reader = searcher.segment_reader(0).vector_index(field)?;
    let info = vec_reader.info()?.expect("vector info");
    let num_clusters = info.num_centroids.expect("merged IVF centroids");
    let num_rows: usize = vec_reader
        .cluster_sizes()?
        .expect("merged IVF cluster sizes")
        .iter()
        .map(|&s| s as usize)
        .sum();
    Ok((num_clusters, num_rows, thread_delta))
}

#[test]
fn sequential_default_and_bounded_pools_never_wake_global_rayon_pool() -> tantivy::Result<()> {
    const DIM: usize = 64;
    const MIN_ROUTED_CENTROIDS: usize = 8192;

    let small = synthetic_blobs(600, DIM, 16);

    let plain_clusterer = Arc::new(
        SuperKMeansClusterer::new()
            .with_target_leaf_size(20)
            .with_training_sample_ratio(Some(1.0)),
    );
    assert_eq!(
        plain_clusterer.parallelism(),
        ClusteringParallelism::Sequential
    );
    let (clusters, rows, delta) = run_foreground_merge(&MergeCase {
        name: "sequential_plain_stacked",
        vectors: &small,
        dim: DIM,
        metric: Metric::L2,
        quantized: false,
        replication: 1,
        router: RouterKind::Stacked,
        clusterer: Arc::clone(&plain_clusterer),
    })?;
    assert!(clusters > 1);
    assert_eq!(rows, 600);
    assert_eq!(
        delta,
        delta.map(|_| 0),
        "sequential plain merge spawned OS threads"
    );

    let soar_clusterer = Arc::new(
        SuperKMeansClusterer::new()
            .with_target_leaf_size(20)
            .with_training_sample_ratio(Some(1.0)),
    );
    let (clusters, rows, delta) = run_foreground_merge(&MergeCase {
        name: "sequential_quantized_soar",
        vectors: &small,
        dim: DIM,
        metric: Metric::Cosine,
        quantized: true,
        replication: 2,
        router: RouterKind::QuantizedStacked,
        clusterer: Arc::clone(&soar_clusterer),
    })?;
    assert!(clusters > 1);
    assert_eq!(rows, 1_200);
    assert_eq!(
        delta,
        delta.map(|_| 0),
        "sequential SOAR quantized merge spawned OS threads"
    );

    let routed_vectors = synthetic_blobs(2 * MIN_ROUTED_CENTROIDS, DIM, 32);
    let routed_clusterer = Arc::new(
        SuperKMeansClusterer::new()
            .with_target_leaf_size(2)
            .with_training_sample_ratio(Some(1.0)),
    );
    let (clusters, rows, delta) = run_foreground_merge(&MergeCase {
        name: "sequential_quantized_routed",
        vectors: &routed_vectors,
        dim: DIM,
        metric: Metric::L2,
        quantized: true,
        replication: 2,
        router: RouterKind::QuantizedStacked,
        clusterer: Arc::clone(&routed_clusterer),
    })?;
    assert!(
        clusters >= MIN_ROUTED_CENTROIDS,
        "expected routed assignment (>= {MIN_ROUTED_CENTROIDS} centroids), got {clusters}"
    );
    assert_eq!(rows, 4 * MIN_ROUTED_CENTROIDS);
    assert_eq!(
        delta,
        delta.map(|_| 0),
        "sequential routed merge spawned OS threads"
    );

    let one_clusterer = Arc::new(
        SuperKMeansClusterer::new()
            .with_target_leaf_size(20)
            .with_training_sample_ratio(Some(1.0))
            .with_parallelism(ClusteringParallelism::Threads(
                NonZeroUsize::new(1).unwrap(),
            )),
    );
    let (_, _, delta) = run_foreground_merge(&MergeCase {
        name: "threads_1_quantized_soar",
        vectors: &small,
        dim: DIM,
        metric: Metric::L2,
        quantized: true,
        replication: 2,
        router: RouterKind::QuantizedStacked,
        clusterer: Arc::clone(&one_clusterer),
    })?;
    assert_eq!(delta, delta.map(|_| 0), "Threads(1) spawned OS threads");
    assert!(one_clusterer.thread_pool().is_none());

    let two_clusterer = Arc::new(
        SuperKMeansClusterer::new()
            .with_target_leaf_size(20)
            .with_training_sample_ratio(Some(1.0))
            .with_parallelism(ClusteringParallelism::Threads(
                NonZeroUsize::new(2).unwrap(),
            )),
    );
    let (_, rows, delta) = run_foreground_merge(&MergeCase {
        name: "threads_2_quantized_soar",
        vectors: &small,
        dim: DIM,
        metric: Metric::L2,
        quantized: true,
        replication: 2,
        router: RouterKind::QuantizedStacked,
        clusterer: Arc::clone(&two_clusterer),
    })?;
    assert_eq!(rows, 1_200);
    if let Some(delta) = delta {
        assert!(
            delta <= 2,
            "Threads(2) spawned {delta} threads during merge, expected at most 2"
        );
    }
    assert_eq!(
        two_clusterer
            .thread_pool()
            .expect("Threads(2) initialized its pool")
            .current_num_threads(),
        2
    );

    // Rayon builds its global pool once and refuses a second build. That `build_global` still
    // succeeds proves none of the sequential or dedicated-pool IVF merges touched the global pool.
    assert!(
        rayon::ThreadPoolBuilder::new().build_global().is_ok(),
        "IVF clustering or merge initialized Rayon's global thread pool"
    );

    Ok(())
}
