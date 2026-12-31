//! IVF build stage bench: every stage of a full build, timed inside a whole merge and alone, from
//! the input a captured merge kept at the stage's boundary, against what the machine can do.
//!
//! Usage:
//!   cargo bench --bench ivf_build_stages --features unstable -- <command> [key=value]...
//!
//! `IVF_BUILD_STAGES_ROOT` names the directory the fixtures are written under and
//! `IVF_BUILD_STAGES_ROWS` a file of little-endian f32 rows of [`DIM`] values to insert from; its
//! first [`SKIPPED_ROWS`] rows are never indexed. Every index is opened through a
//! [`ReaderThreadDirectory`], so a read or a write off the thread that opened its file panics.
//!
//! `reads=buffered`, on a command that merges or runs units, reads the index with a system call
//! into a buffer per read instead of from mapped memory.
//!
//! Commands:
//!
//! - `prepare fixture=<name> from=<index dir> inserts=<first>:<count>`: the index in `from`, hard
//!   linked, with the rows added as flat segments of [`COMMIT_ROWS`] documents and not merged.
//! - `merge fixture=<name> [capture=<dir>] [rereads=1] [cold=1] [label=<s>] [scratch=<name>]
//!   [out=<csv>]`: builds every segment of the fixture into one in a hard-linked copy, and prints
//!   each stage's time and work and the built files' SHA-256. `capture` keeps every stage's input.
//!   Merges that run at once need a `scratch` directory each.
//! - `stages fixture=<name> captured=<dir> [round=<n>] [mode=warm|cold] [units=<u>,<u>..]
//!   [label=<s>] [out=<csv>]`: runs each unit once from its captured input. `cold` evicts the
//!   fixture's files before every unit, on Linux.
//! - `calibrate fixture=<name> [out=<csv>]`: bandwidths through the same directory, the rate of
//!   reading scattered rows, and kernel rates.
//!
//! `RAYON_NUM_THREADS` sets the thread setting: the calling thread plus that many pool threads.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{HasLen, TerminatingWrite};
use rayon::prelude::*;
use tantivy::directory::{Directory, MmapDirectory};
use tantivy::index::SegmentId;
use tantivy::merge_policy::NoMergePolicy;
use tantivy::plugin::MergePhase;
use tantivy::schema::{Metric, VectorOptions};
use tantivy::vector::bench::stages::{self, Stage, StageTime, Tally};
use tantivy::vector::bench::{
    add_row_check, capture_into, dot, l2_squared, ReaderThreadDirectory, StageBench, Unit,
};
use tantivy::vector::clustering::SuperKMeansClusterer;
use tantivy::vector::RouterKind;
use tantivy::{Index, IndexWriter, TantivyDocument, TantivyError};

const DIM: usize = 768;
const ROW_BYTES: usize = DIM * 4;
const SKIPPED_ROWS: usize = 10_000;
const COMMIT_ROWS: usize = 50_000;
const TARGET_LEAF_SIZE: usize = 400;
const TRAINING_SAMPLE_RATIO: f32 = 0.32;
const ROUTER: RouterKind = RouterKind::QuantizedStacked;

// --- The system ---

/// Whether a file's pages can be dropped from the page cache.
const COLD: bool = cfg!(target_os = "linux");

/// The calls the bench needs that the standard library does not offer.
#[cfg(target_os = "linux")]
mod system {
    use std::fs::File;
    use std::os::fd::AsRawFd;
    use std::time::Duration;

    const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;
    const POSIX_FADV_DONTNEED: i32 = 4;

    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanoseconds: i64,
    }

    extern "C" {
        fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }

    /// The CPU time every thread of the process has used.
    pub fn process_cpu() -> Duration {
        let mut time = Timespec {
            seconds: 0,
            nanoseconds: 0,
        };
        // SAFETY: `time` is a live, writable `timespec` as 64-bit Linux lays it out, and the clock
        // id is one Linux defines.
        let failed = unsafe { clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &mut time) };
        assert_eq!(failed, 0, "the process CPU clock reads");
        Duration::new(time.seconds as u64, time.nanoseconds as u32)
    }

    /// The process's anonymous resident memory in bytes.
    pub fn anonymous_bytes() -> u64 {
        let statm = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
        let mut pages = statm.split_whitespace().skip(1).map(|n| n.parse::<u64>());
        match (pages.next(), pages.next()) {
            (Some(Ok(resident)), Some(Ok(shared))) => (resident - shared) * 4096,
            _ => 0,
        }
    }

    /// Drops the clean pages of `file` from the page cache; a page a live reader maps stays.
    pub fn evict(file: &File) {
        // SAFETY: `file` is open for the call, and the call only advises the page cache.
        let failed = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
        assert_eq!(failed, 0, "the file is evicted");
    }
}

#[cfg(target_os = "macos")]
mod system {
    use std::time::Duration;

    const CLOCK_PROCESS_CPUTIME_ID: i32 = 12;
    const RUSAGE_INFO_V0: i32 = 0;

    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanoseconds: i64,
    }

    /// The kernel's account of a process, as far as its first version goes.
    #[repr(C)]
    #[derive(Default)]
    struct Usage {
        uuid: [u8; 16],
        user_time: u64,
        system_time: u64,
        package_wakeups: u64,
        interrupt_wakeups: u64,
        pageins: u64,
        wired: u64,
        resident: u64,
        footprint: u64,
        started: u64,
        exited: u64,
    }

    extern "C" {
        fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, usage: *mut Usage) -> i32;
    }

    /// The CPU time every thread of the process has used.
    pub fn process_cpu() -> Duration {
        let mut time = Timespec {
            seconds: 0,
            nanoseconds: 0,
        };
        // SAFETY: `time` is a live, writable `timespec` as 64-bit macOS lays it out, and the clock
        // id is one macOS defines.
        let failed = unsafe { clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &mut time) };
        assert_eq!(failed, 0, "the process CPU clock reads");
        Duration::new(time.seconds as u64, time.nanoseconds as u32)
    }

    /// The memory macOS charges the process for: what it wrote, not the files it maps.
    pub fn anonymous_bytes() -> u64 {
        let mut usage = Usage::default();
        // SAFETY: `usage` is live, writable and laid out as `rusage_info_v0`, the structure the
        // flavor asks for, and the process asks about itself.
        let failed =
            unsafe { proc_pid_rusage(std::process::id() as i32, RUSAGE_INFO_V0, &mut usage) };
        assert_eq!(failed, 0, "the process's memory reads");
        usage.footprint
    }

    /// macOS offers no way to drop a file's pages short of purging every file's.
    pub fn evict(_: &std::fs::File) {
        panic!("cold runs need Linux")
    }
}

/// Splits CPU time and peak anonymous memory over the stages, by sampling the stage in hand.
struct Sampler {
    stop: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<Vec<Sampled>>,
}

#[derive(Clone, Copy, Default)]
struct Sampled {
    cpu: Duration,
    peak: u64,
}

impl Sampler {
    const PERIOD: Duration = Duration::from_micros(1_000);

    fn start() -> Sampler {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            let mut sampled = vec![Sampled::default(); Stage::ALL.len()];
            let mut last = system::process_cpu();
            while !stopped.load(Ordering::Relaxed) {
                std::thread::sleep(Self::PERIOD);
                let at = &mut sampled[stages::current() as usize];
                let cpu = system::process_cpu();
                at.cpu += cpu - last;
                at.peak = at.peak.max(system::anonymous_bytes());
                last = cpu;
            }
            sampled
        });
        Sampler { stop, thread }
    }

    fn stop(self) -> Vec<Sampled> {
        self.stop.store(true, Ordering::Relaxed);
        self.thread.join().unwrap()
    }
}

// --- Files ---

fn root() -> PathBuf {
    let root = std::env::var_os("IVF_BUILD_STAGES_ROOT");
    PathBuf::from(root.expect("IVF_BUILD_STAGES_ROOT names the fixtures' directory"))
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("{dir:?}: {error}"))
        .map(|entry| entry.unwrap().path())
        .filter(|path| !path.to_string_lossy().ends_with(".lock"))
        .collect();
    files.sort();
    files
}

/// A copy of the index in `from` whose segment files are hard links.
fn link_index(from: &Path, to: &Path) {
    let _ = fs::remove_dir_all(to);
    fs::create_dir_all(to).unwrap();
    for file in files(from) {
        let target = to.join(file.file_name().unwrap());
        // The index rewrites its metadata files, so only those are copied.
        match file.extension().is_some_and(|ext| ext == "json") {
            true => drop(fs::copy(&file, target).unwrap()),
            false => fs::hard_link(&file, target).unwrap(),
        }
    }
}

/// Reads every file of `dir` into the page cache.
fn warm(dir: &Path) {
    let mut buffer = vec![0u8; 4 << 20];
    for path in files(dir) {
        let mut file = File::open(path).unwrap();
        while file.read(&mut buffer).unwrap() > 0 {}
    }
}

fn cool(dir: &Path) {
    for path in files(dir) {
        let file = File::open(path).unwrap();
        // Only clean pages are dropped.
        file.sync_data().unwrap();
        system::evict(&file);
    }
}

// --- The index ---

/// How the index's bytes reach the merge.
#[derive(Clone, Copy, Eq, PartialEq)]
enum Reads {
    Mapped,
    Buffered,
}

impl Reads {
    fn of(args: &Args) -> Reads {
        match args.find("reads") {
            None | Some("mapped") => Reads::Mapped,
            Some("buffered") => Reads::Buffered,
            Some(reads) => panic!("unknown reads {reads}"),
        }
    }

    /// `mode` as the report names it.
    fn mode(self, mode: &str) -> String {
        match self {
            Reads::Mapped => mode.to_string(),
            Reads::Buffered => format!("{mode}-buffered"),
        }
    }
}

struct Fixture {
    index: Index,
    segments: Vec<SegmentId>,
}

impl Fixture {
    /// The index in `path`, its largest segment first among the segments to merge.
    fn open(path: &Path, reads: Reads) -> tantivy::Result<Fixture> {
        let directory = ReaderThreadDirectory::new(MmapDirectory::open(path)?);
        let mut index = Index::open(match reads {
            Reads::Mapped => directory,
            Reads::Buffered => directory.buffered(path),
        })?;
        index.set_ivf_clusterer(Arc::new(
            SuperKMeansClusterer::new()
                .with_target_leaf_size(TARGET_LEAF_SIZE)
                .with_training_sample_ratio(Some(TRAINING_SAMPLE_RATIO)),
        ));
        index.set_ivf_router(ROUTER);
        let metas = index.searchable_segment_metas()?;
        let largest = metas.iter().max_by_key(|meta| meta.max_doc());
        let largest = largest.expect("an index with a segment").id();
        let mut segments: Vec<SegmentId> = metas.iter().map(|meta| meta.id()).collect();
        segments.sort();
        let at = segments.iter().position(|id| *id == largest).unwrap();
        segments.swap(0, at);
        Ok(Fixture { index, segments })
    }

    fn stages(&self) -> tantivy::Result<StageBench<'_>> {
        StageBench::open(&self.index, &self.segments)
    }

    fn writer(&self) -> tantivy::Result<IndexWriter> {
        let writer: IndexWriter = self.index.writer_with_num_threads(1, 1_000_000_000)?;
        writer.set_merge_policy(Box::new(NoMergePolicy));
        Ok(writer)
    }
}

fn prepare(args: &Args) -> tantivy::Result<()> {
    let path = root().join(args.get("fixture")).join("index");
    link_index(Path::new(args.get("from")), &path);
    // The doc store's compressor thread reads the stored documents it is handed, so an index whose
    // reads stay on their thread compresses without it, as one inside Postgres does.
    let meta = path.join("meta.json");
    let mut settings: serde_json::Value = serde_json::from_slice(&fs::read(&meta)?)?;
    settings["index_settings"]["docstore_compress_dedicated_thread"] = false.into();
    fs::write(&meta, serde_json::to_vec_pretty(&settings)?)?;
    let fixture = Fixture::open(&path, Reads::Mapped)?;
    let mut writer = fixture.writer()?;
    let schema = fixture.index.schema();
    let (embedding, id) = (schema.get_field("embedding")?, schema.get_field("id")?);
    let rows = std::env::var_os("IVF_BUILD_STAGES_ROWS").expect("IVF_BUILD_STAGES_ROWS names rows");
    let rows = File::open(rows)?;
    let (first, count) = args
        .get("inserts")
        .split_once(':')
        .expect("<first>:<count>");
    let first = SKIPPED_ROWS + first.parse::<usize>().unwrap();
    let mut bytes = vec![0u8; ROW_BYTES];
    for row in 0..count.parse::<usize>().unwrap() {
        rows.read_exact_at(&mut bytes, ((first + row) * ROW_BYTES) as u64)?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_le_bytes(*value))
            .collect();
        let mut doc = TantivyDocument::new();
        doc.add_vector(embedding, values.as_slice());
        doc.add_u64(id, (first + row) as u64);
        writer.add_document(doc)?;
        if (row + 1) % COMMIT_ROWS == 0 {
            writer.commit()?;
        }
    }
    writer.commit()?;
    for meta in fixture.index.searchable_segment_metas()? {
        println!("{} {}", meta.id().uuid_string(), meta.max_doc());
    }
    Ok(())
}

// --- What a run reports ---

/// Where a run's rows go: the terminal, and a file named by `out`.
struct Report<'a> {
    args: &'a Args,
    mode: String,
    round: String,
    out: Option<File>,
}

impl<'a> Report<'a> {
    fn new(args: &'a Args, mode: &str) -> Report<'a> {
        let out = args.find("out").map(|path| {
            let fresh = fs::metadata(path).is_err();
            let mut out = File::options()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            if fresh {
                let tallies: Vec<String> = Tally::ALL.iter().map(|t| format!("{t:?}")).collect();
                writeln!(
                    out,
                    "fixture,label,threads,mode,round,unit,stage,wall_us,cpu_us,peak_bytes,\
                     entered,{}",
                    tallies.join(",")
                )
                .unwrap();
            }
            out
        });
        Report {
            args,
            mode: mode.to_string(),
            round: args.find("round").unwrap_or("0").to_string(),
            out,
        }
    }

    /// Writes a line per stage the run entered.
    fn stages(&mut self, unit: &str, times: &[StageTime], sampled: &[Sampled]) {
        for ((stage, time), sampled) in Stage::ALL.iter().zip(times).zip(sampled) {
            if time.entered == 0 && time.wall < Duration::from_micros(100) {
                continue;
            }
            let tallies: Vec<String> = Tally::ALL
                .iter()
                .map(|tally| time.tally(*tally).to_string())
                .collect();
            let line = format!(
                "{},{},{},{},{},{unit},{stage:?},{},{},{},{},{}",
                self.args.get("fixture"),
                self.args.find("label").unwrap_or("-"),
                rayon::current_num_threads(),
                self.mode,
                self.round,
                time.wall.as_micros(),
                sampled.cpu.as_micros(),
                sampled.peak,
                time.entered,
                tallies.join(",")
            );
            match &mut self.out {
                Some(out) => writeln!(out, "{line}").unwrap(),
                None => println!("{line}"),
            }
        }
    }
}

fn ms(time: Duration) -> f64 {
    time.as_secs_f64() * 1e3
}

// --- merge ---

fn merge(args: &Args) -> tantivy::Result<()> {
    let pristine = root().join(args.get("fixture")).join("index");
    let scratch = args.find("scratch").unwrap_or("merge");
    let path = root().join(args.get("fixture")).join(scratch);
    link_index(&pristine, &path);
    let cold = args.find("cold").is_some();
    match cold {
        true => cool(&path),
        false => warm(&path),
    }
    let reads = Reads::of(args);
    let fixture = Fixture::open(&path, reads)?;
    let mut writer = fixture.writer()?;
    if let Some(dir) = args.find("capture") {
        let _ = fs::remove_dir_all(dir);
        fs::create_dir_all(dir)?;
        capture_into(Some(Path::new(dir)));
    }
    stages::watch_rereads(args.find("rereads").is_some());
    let sampler = Sampler::start();
    let start = Instant::now();
    stages::start(Stage::MergeSetup);
    let merged =
        writer.merge_foreground_with_progress(&fixture.segments, false, &mut |phase| match phase {
            MergePhase::DocIdMapping => stages::outermost(Stage::DocIdMapping),
            MergePhase::InvertedIndex => stages::outermost(Stage::InvertedIndex),
            MergePhase::FastFields => stages::outermost(Stage::FastFields),
            MergePhase::Store => stages::outermost(Stage::Store),
            MergePhase::Vectors => stages::outermost(Stage::VectorRest),
            _ => {}
        });
    let times = stages::stop();
    let wall = start.elapsed();
    let sampled = sampler.stop();
    stages::watch_rereads(false);
    capture_into(None);
    let merged = merged?.expect("a merge of live rows writes a segment");

    let mut report = Report::new(args, &reads.mode(if cold { "cold" } else { "warm" }));
    report.stages("merge", &times, &sampled);
    let staged: Duration = times.iter().map(|time| time.wall).sum();
    let outside = [Stage::VectorRest, Stage::MergeSetup];
    let unnamed: Duration = outside.iter().map(|s| times[*s as usize].wall).sum();
    let peak = sampled
        .iter()
        .map(|sampled| sampled.peak)
        .max()
        .unwrap_or(0);
    println!(
        "merged wall_ms={} stages_ms={} share={:.4} unnamed_ms={} docs={} peak_anon_kb={}",
        wall.as_millis(),
        staged.as_millis(),
        staged.as_secs_f64() / wall.as_secs_f64(),
        unnamed.as_millis(),
        merged.max_doc(),
        peak / 1024,
    );
    for (stage, time) in Stage::ALL.iter().zip(&times) {
        if time.wall > Duration::from_millis(20) {
            println!("  {:<18} {:>9.1} ms", format!("{stage:?}"), ms(time.wall));
        }
    }
    let name = merged.id().uuid_string();
    let segment: Vec<PathBuf> = files(&path)
        .into_iter()
        .filter(|file| {
            file.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(&name)
        })
        .collect();
    let hashed = std::process::Command::new("sha256sum")
        .args(&segment)
        .output()?;
    for line in String::from_utf8_lossy(&hashed.stdout).lines() {
        let (hash, file) = line.split_once(' ').unwrap();
        println!("sha256 {} {hash}", file.rsplit('.').next().unwrap());
    }
    drop((writer, fixture));
    if args.find("keep").is_none() {
        fs::remove_dir_all(&path)?;
    }
    Ok(())
}

// --- stages ---

fn unit(name: &str) -> Unit {
    let named = Unit::ALL.iter().find(|unit| format!("{unit:?}") == name);
    *named.unwrap_or_else(|| panic!("unknown unit {name}; the units are {:?}", Unit::ALL))
}

fn units(args: &Args) -> Vec<Unit> {
    match args.find("units") {
        Some(names) => names.split(',').map(unit).collect(),
        None => Unit::ALL.to_vec(),
    }
}

/// A hard-linked copy of the fixture the units write beside, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn of(args: &Args) -> Scratch {
        let dir = root().join(args.get("fixture"));
        let path = dir.join(args.find("scratch").unwrap_or("units"));
        link_index(&dir.join("index"), &path);
        Scratch(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_stages(args: &Args) -> tantivy::Result<()> {
    let captured = Path::new(args.get("captured"));
    let scratch = Scratch::of(args);
    let mode = args.find("mode").unwrap_or("warm");
    let cold = match mode {
        "warm" => false,
        "cold" => true,
        mode => panic!("unknown mode {mode}"),
    };
    let reads = Reads::of(args);
    let mut report = Report::new(args, &reads.mode(mode));
    if !cold {
        warm(&scratch.0);
    }
    for unit in units(args) {
        if cold {
            cool(&scratch.0);
        }
        let fixture = Fixture::open(&scratch.0, reads)?;
        let bench = fixture.stages()?;
        let sampler = Sampler::start();
        // The outermost stage takes what readies the unit's input.
        stages::start(Stage::MergeSetup);
        let ran = bench.run(unit, captured);
        let times = stages::stop();
        let sampled = sampler.stop();
        ran.map_err(|error| TantivyError::InternalError(format!("{unit:?}: {error}")))?;
        report.stages(&format!("{unit:?}"), &times, &sampled);
        let timed: Duration = times[1..].iter().map(|time| time.wall).sum();
        println!("{unit:?} {:.1} ms", ms(timed));
    }
    Ok(())
}

// --- calibrate ---

/// Runs `each` on one thread, or a share of it on every pool thread at once, and returns how many
/// of its units finish a second: the best of `TRIALS`, since interference only slows a trial.
fn rate(all_threads: bool, units_per_call: f64, each: impl Fn(usize) + Sync) -> f64 {
    const TRIALS: usize = 5;
    const TRIAL: Duration = Duration::from_millis(300);
    let threads = match all_threads {
        true => rayon::current_num_threads(),
        false => 1,
    };
    let trial = || {
        let start = Instant::now();
        let calls = |thread: usize| {
            let mut calls = 0u64;
            while start.elapsed() < TRIAL {
                each(thread);
                calls += 1;
            }
            calls
        };
        let calls: u64 = match all_threads {
            true => (0..threads)
                .into_par_iter()
                .with_max_len(1)
                .map(calls)
                .sum(),
            false => calls(0),
        };
        calls as f64 * units_per_call / start.elapsed().as_secs_f64()
    };
    (0..TRIALS).map(|_| trial()).fold(0.0, f64::max)
}

/// Pseudo-random values in -1..1.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

struct Rates<'a> {
    args: &'a Args,
    out: Option<File>,
}

impl Rates<'_> {
    fn put(&mut self, name: &str, threads: usize, value: f64, unit: &str) {
        println!("{name:<28} {threads:>2} threads {value:>16.4e} {unit}");
        if let Some(out) = &mut self.out {
            let fixture = self.args.get("fixture");
            writeln!(out, "{fixture},{name},{threads},{value},{unit}").unwrap();
        }
    }

    /// Both thread settings of a kernel.
    fn kernel(&mut self, name: &str, per_call: f64, unit: &str, each: impl Fn(usize) + Sync) {
        self.put(name, 1, rate(false, per_call, &each), unit);
        let threads = rayon::current_num_threads();
        self.put(name, threads, rate(true, per_call, &each), unit);
    }
}

fn calibrate(args: &Args) -> tantivy::Result<()> {
    let out = args.find("out").map(|path| File::create(path).unwrap());
    let mut rates = Rates { args, out };
    calibrate_files(args, &mut rates)?;
    calibrate_kernels(&mut rates);
    Ok(())
}

fn calibrate_files(args: &Args, rates: &mut Rates) -> tantivy::Result<()> {
    const SPAN: usize = 8 << 30;
    const CHUNK: usize = 1 << 20;
    const PAGE: usize = 8192;
    let scratch = Scratch::of(args);
    let largest = files(&scratch.0)
        .into_iter()
        .max_by_key(|path| fs::metadata(path).unwrap().len())
        .unwrap();
    let name = Path::new(largest.file_name().unwrap());
    let directory = ReaderThreadDirectory::new(MmapDirectory::open(&scratch.0)?);
    let directory = match Reads::of(args) {
        Reads::Mapped => directory,
        Reads::Buffered => directory.buffered(&scratch.0),
    };
    let bandwidth = |bytes: usize, time: Duration| bytes as f64 / time.as_secs_f64();

    let mut buffer = vec![1u8; CHUNK];
    let read_all = |buffer: &mut [u8]| -> tantivy::Result<f64> {
        let file = directory.open_read(name)?;
        let span = SPAN.min(file.len()) / CHUNK * CHUNK;
        let start = Instant::now();
        for at in (0..span).step_by(CHUNK) {
            buffer.copy_from_slice(&file.read_bytes_slice(at..at + CHUNK)?);
        }
        black_box(&buffer);
        Ok(bandwidth(span, start.elapsed()))
    };
    if COLD {
        cool(&scratch.0);
        rates.put("sequential read, cold", 1, read_all(&mut buffer)?, "B/s");
    }
    read_all(&mut buffer)?;
    rates.put("sequential read, cached", 1, read_all(&mut buffer)?, "B/s");

    // As assignment and training read: every row into the batches of an assignment, a sample of
    // every third row into those of a training, and the rows of a few coarse clusters, which are
    // scattered over the file.
    for (title, every, batch_rows) in [
        ("read every row into a batch, cached", 1, 40_960),
        ("read every third row into a batch, cached", 3, 10_240),
        ("read every 500th row into a batch, cached", 500, 10_240),
    ] {
        let file = directory.open_read(name)?;
        let stored = SPAN.min(file.len()) / ROW_BYTES;
        let rows = stored / 3;
        let mut batch = vec![1u8; batch_rows * ROW_BYTES];
        let start = Instant::now();
        for row in 0..rows {
            // Past the last row of the file, the rows after those read before.
            let at = (row * every + row * every / stored) % stored * ROW_BYTES;
            let to = row % batch_rows * ROW_BYTES;
            batch[to..to + ROW_BYTES].copy_from_slice(&file.read_bytes_slice(at..at + ROW_BYTES)?);
        }
        black_box(&batch);
        rates.put(
            title,
            1,
            bandwidth(rows * ROW_BYTES, start.elapsed()),
            "B/s",
        );
    }

    let pages = fs::metadata(&largest)?.len() / PAGE as u64;
    let mut read_random = |count: usize| -> tantivy::Result<f64> {
        let file = directory.open_read(name)?;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let start = Instant::now();
        for _ in 0..count {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let at = ((state >> 20) % pages) as usize * PAGE;
            buffer[..PAGE].copy_from_slice(&file.read_bytes_slice(at..at + PAGE)?);
        }
        black_box(&buffer);
        Ok(count as f64 / start.elapsed().as_secs_f64())
    };
    if COLD {
        cool(&scratch.0);
        rates.put("random 8 KB read, cold", 1, read_random(30_000)?, "read/s");
    }
    warm(&scratch.0);
    read_random(30_000)?;
    let cached = read_random(1_000_000)?;
    rates.put("random 8 KB read, cached", 1, cached, "read/s");

    // What a batch of cluster members asks for: one row in some, in file order, each into its
    // place in memory.
    let mut held = vec![0u8; 16_384 * ROW_BYTES];
    let mut read_scattered = |one_in: usize, rows: usize| -> tantivy::Result<f64> {
        let file = directory.open_read(name)?;
        let rows = rows.min(file.len() / ROW_BYTES / one_in);
        let start = Instant::now();
        for (at, row) in (0..rows).zip((0..held.len()).step_by(ROW_BYTES).cycle()) {
            let from = at * one_in * ROW_BYTES;
            held[row..row + ROW_BYTES]
                .copy_from_slice(&file.read_bytes_slice(from..from + ROW_BYTES)?);
        }
        black_box(&held);
        Ok(rows as f64 / start.elapsed().as_secs_f64())
    };
    for one_in in [3, 8, 64] {
        if COLD {
            cool(&scratch.0);
            let cold = read_scattered(one_in, 50_000)?;
            rates.put(&format!("one row in {one_in}, cold"), 1, cold, "row/s");
        }
        warm(&scratch.0);
        let cached = read_scattered(one_in, 1_000_000)?;
        rates.put(&format!("one row in {one_in}, cached"), 1, cached, "row/s");
    }

    // A merge reads the runs it spilled back a buffer at a time.
    const RUN_BYTES: usize = 2 << 30;
    let mut buffer = vec![7u8; 256 << 10];
    let mut run = directory.open_temp_file()?;
    for _ in 0..RUN_BYTES / buffer.len() {
        run.write_all(&buffer)?;
    }
    run.seek(SeekFrom::Start(0))?;
    let start = Instant::now();
    for _ in 0..RUN_BYTES / buffer.len() {
        run.read_exact(&mut buffer)?;
        black_box(&buffer);
    }
    let rate = bandwidth(RUN_BYTES, start.elapsed());
    rates.put("read a spilled run, cached", 1, rate, "B/s");
    drop(run);

    // A merge syncs each file it ends, so both the cached and the durable rate count. The kernel
    // reclaims and writes back as a file grows, so the file is as long as the merge's largest.
    let span = fs::metadata(&largest)?.len() as usize / CHUNK * CHUNK;
    let mut write_all = |title: &str, chunk: usize, mapped: bool| -> tantivy::Result<()> {
        let path = Path::new("calibration.bin");
        let mut file = directory.open_write(path).unwrap();
        let from = directory.open_read(name)?;
        let source = vec![7u8; chunk];
        let start = Instant::now();
        for at in (0..span / chunk * chunk).step_by(chunk) {
            match mapped {
                true => file.write_all(&from.read_bytes_slice(at..at + chunk)?)?,
                false => file.write_all(&source)?,
            }
        }
        file.flush()?;
        let cached = bandwidth(span, start.elapsed());
        file.terminate()?;
        let durable = bandwidth(span, start.elapsed());
        directory.delete(path).unwrap();
        rates.put(&format!("{title}, cached"), 1, cached, "B/s");
        rates.put(&format!("{title}, synced"), 1, durable, "B/s");
        Ok(())
    };
    write_all("write by 1 MB", CHUNK, false)?;
    write_all("write by 8 KB", PAGE, false)?;
    write_all("write by row", ROW_BYTES, false)?;
    // Copying a segment's rows into another: the source's pages are cached, and mapped as they
    // are read.
    write_all("copy by 1 MB", CHUNK, true)
}

fn calibrate_kernels(rates: &mut Rates) {
    let threads = rayon::current_num_threads();

    // What a stage pays for each time it hands the pool work: a region of one millisecond a
    // thread after the pool has slept, less that millisecond.
    let spin = |time: Duration| {
        let start = Instant::now();
        while start.elapsed() < time {
            std::hint::spin_loop();
        }
    };
    if threads > 1 {
        let (rounds, task) = (200, Duration::from_millis(1));
        let mut spent = Duration::ZERO;
        for _ in 0..rounds {
            spin(2 * task);
            let start = Instant::now();
            (0..threads).into_par_iter().for_each(|_| spin(task));
            spent += start.elapsed() - task;
        }
        let rate = f64::from(rounds) / spent.as_secs_f64();
        rates.put("wake the pool", threads, rate, "region/s");
    }

    const COPY: usize = 32 << 20;
    let copies: Vec<(Vec<u8>, std::sync::Mutex<Vec<u8>>)> = (0..threads)
        .map(|_| (vec![3u8; COPY], std::sync::Mutex::new(vec![0u8; COPY])))
        .collect();
    rates.kernel("memcpy", COPY as f64, "B/s", |thread| {
        let (from, to) = &copies[thread];
        to.lock().unwrap().copy_from_slice(black_box(from));
    });
    // What every byte of a file costs on top of writing it: the checksum its footer holds.
    const BLOCK: usize = 128 << 10;
    rates.kernel("checksum", BLOCK as f64, "B/s", |thread| {
        black_box(crc32fast::hash(black_box(&copies[thread].0[..BLOCK])));
    });
    drop(copies);

    // A row a build writes is first brought to unit length, unless it is already.
    let options = VectorOptions::new(DIM, Metric::Cosine);
    let raw: Vec<u8> = values(DIM, 5)
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    rates.kernel("normalize a row", 1.0, "row/s", |_| {
        let mut row = black_box(&raw).clone();
        assert!(add_row_check(&options, &mut row));
        black_box(row);
    });

    // 8 rows fit a first-level cache with the query; the streamed rows are many times the last
    // level of one.
    const CACHED: usize = 8;
    const STREAMED: usize = 65_536;
    let query = values(DIM, 3);
    let rows = values(STREAMED * DIM * threads.min(8), 5);
    let per_thread = |thread: usize| {
        let at = thread % threads.min(8);
        &rows[at * STREAMED * DIM..][..STREAMED * DIM]
    };
    for (name, kernel) in [
        ("l2 at 768-d", l2_squared as fn(&[f32], &[f32]) -> f32),
        ("dot at 768-d", dot as fn(&[f32], &[f32]) -> f32),
    ] {
        for (held, count) in [("in cache", CACHED), ("streamed", STREAMED)] {
            let name = format!("{name}, {held}");
            rates.kernel(&name, count as f64, "distance/s", |thread| {
                let sum: f32 = per_thread(thread)[..count * DIM]
                    .as_chunks::<DIM>()
                    .0
                    .iter()
                    .map(|row| kernel(black_box(&query), row))
                    .sum();
                black_box(sum);
            });
        }
    }
}

// --- Arguments ---

struct Args(BTreeMap<String, String>);

impl Args {
    fn find(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }

    fn get(&self, key: &str) -> &str {
        self.find(key)
            .unwrap_or_else(|| panic!("{key}= is missing"))
    }
}

fn main() -> io::Result<()> {
    let mut given = std::env::args().skip(1).filter(|arg| arg != "--bench");
    let Some(command) = given.next() else {
        eprintln!("commands: prepare, merge, stages, calibrate");
        return Ok(());
    };
    let pairs = given.map(|arg| {
        let (key, value) = arg.split_once('=').expect("key=value");
        (key.to_string(), value.to_string())
    });
    let args = Args(pairs.collect());
    let ran = match command.as_str() {
        "prepare" => prepare(&args),
        "merge" => merge(&args),
        "stages" => run_stages(&args),
        "calibrate" => calibrate(&args),
        other => panic!("unknown command {other}"),
    };
    ran.map_err(|error| io::Error::other(error.to_string()))
}
