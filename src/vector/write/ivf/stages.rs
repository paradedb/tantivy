//! Where a build's time goes: the stages of an IVF merge, a clock over them and tallies of the
//! work each did, for the stage bench.
//!
//! The merge thread names the stage it is in with [`enter`]. A stage entered inside another takes
//! its time out of the outer one, so the stages' times add up to the time the clock ran. Without
//! the `unstable` feature every call is empty; with it, a call does nothing but a load while no
//! clock runs.
#![cfg_attr(not(feature = "unstable"), allow(dead_code))]

use crate::vector::write::RowAddress;

/// A stage of a merge, in the order a build runs them. The stages outside the vector step are
/// named by the bench from the merge's phase callback; what follows the vector step is charged to
/// [`Stage::VectorRest`].
#[cfg_attr(feature = "unstable", derive(Clone, Copy, Debug, Eq, PartialEq))]
#[repr(u8)]
pub enum Stage {
    /// Opening the source segments and the merge's target.
    MergeSetup,
    DocIdMapping,
    InvertedIndex,
    FastFields,
    Store,
    /// The vector step outside every stage below.
    VectorRest,
    /// Each target document's source row.
    SourceRows,
    /// The rows of the training sample.
    Sample,
    /// Reading them.
    TrainRead,
    /// The sample's coarse clusters.
    TrainMeso,
    /// The final clusters of each coarse one.
    TrainFine,
    /// The router over the final centroids.
    Router,
    /// The final centroids as stored.
    CentroidBytes,
    /// Every row to its clusters.
    Assign,
    /// Reading the rows.
    AssignRead,
    /// Encoding them.
    AssignEncode,
    /// Spilling encoded records.
    RecordSpill,
    /// The encoded records in cluster order.
    RecordSort,
    /// The cluster blocks, written.
    Blocks,
    /// The document-ordered exact rows.
    ExactRows,
    CentroidSlots,
    IdMaps,
    CloseVec,
    CloseCentroids,
}

/// Work a stage did.
#[cfg_attr(feature = "unstable", derive(Clone, Copy, Debug, Eq, PartialEq))]
#[repr(u8)]
pub enum Tally {
    /// Full-precision rows read from a segment.
    FullRows,
    /// Those of them an earlier read of the merge had read, counted while `watch_rereads` is on.
    RereadRows,
    /// Bytes asked of the directory, and the requests.
    BytesRead,
    Reads,
    /// 8 KiB file pages those requests cover, a page once per request.
    PagesRead,
    /// Bytes handed to the directory, and the calls.
    BytesWritten,
    Writes,
    /// Inner products between full-precision rows taken by matrix multiplication.
    Products,
    /// Row copies encoded.
    RowsEncoded,
    /// K-means runs, and the Lloyd steps they took.
    KMeansRuns,
    LloydSteps,
    /// Units the stage handled: clusters trained, or rows assigned.
    Units,
}

#[cfg(feature = "unstable")]
pub use clock::*;

#[cfg(feature = "unstable")]
mod clock {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use super::{RowAddress, Stage, Tally};

    pub const STAGES: usize = Stage::CloseCentroids as usize + 1;
    pub const TALLIES: usize = Tally::Units as usize + 1;

    impl Stage {
        pub const ALL: [Stage; STAGES] = [
            Stage::MergeSetup,
            Stage::DocIdMapping,
            Stage::InvertedIndex,
            Stage::FastFields,
            Stage::Store,
            Stage::VectorRest,
            Stage::SourceRows,
            Stage::Sample,
            Stage::TrainRead,
            Stage::TrainMeso,
            Stage::TrainFine,
            Stage::Router,
            Stage::CentroidBytes,
            Stage::Assign,
            Stage::AssignRead,
            Stage::AssignEncode,
            Stage::RecordSpill,
            Stage::RecordSort,
            Stage::Blocks,
            Stage::ExactRows,
            Stage::CentroidSlots,
            Stage::IdMaps,
            Stage::CloseVec,
            Stage::CloseCentroids,
        ];
    }

    impl Tally {
        pub const ALL: [Tally; TALLIES] = [
            Tally::FullRows,
            Tally::RereadRows,
            Tally::BytesRead,
            Tally::Reads,
            Tally::PagesRead,
            Tally::BytesWritten,
            Tally::Writes,
            Tally::Products,
            Tally::RowsEncoded,
            Tally::KMeansRuns,
            Tally::LloydSteps,
            Tally::Units,
        ];
    }

    static RUNNING: AtomicBool = AtomicBool::new(false);
    static CURRENT: AtomicU8 = AtomicU8::new(0);
    static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
    static COUNTS: [[AtomicU64; TALLIES]; STAGES] =
        [const { [const { AtomicU64::new(0) }; TALLIES] }; STAGES];

    struct Clock {
        last: Instant,
        /// The stages entered and not left, outermost first; never empty.
        stack: Vec<Stage>,
        wall: [Duration; STAGES],
        entered: [u64; STAGES],
    }

    impl Clock {
        /// Charges the time since the last change to the stage in hand.
        fn charge(&mut self) {
            let now = Instant::now();
            let stage = *self.stack.last().expect("a clock has a stage");
            self.wall[stage as usize] += now - self.last;
            self.last = now;
        }
    }

    /// One stage's share of a clock's run.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct StageTime {
        pub wall: Duration,
        pub entered: u64,
        pub tallies: [u64; TALLIES],
    }

    impl StageTime {
        pub fn tally(&self, tally: Tally) -> u64 {
            self.tallies[tally as usize]
        }
    }

    /// Starts the clock in `stage`, with every tally at zero.
    pub fn start(stage: Stage) {
        COUNTS
            .iter()
            .flatten()
            .for_each(|count| count.store(0, Ordering::Relaxed));
        CURRENT.store(stage as u8, Ordering::Relaxed);
        *CLOCK.lock().unwrap() = Some(Clock {
            last: Instant::now(),
            stack: vec![stage],
            wall: [Duration::ZERO; STAGES],
            entered: [0; STAGES],
        });
        RUNNING.store(true, Ordering::SeqCst);
    }

    /// Stops the clock: each stage's time and tallies, by stage.
    pub fn stop() -> Vec<StageTime> {
        let mut clock = CLOCK.lock().unwrap().take().expect("a running clock");
        clock.charge();
        RUNNING.store(false, Ordering::SeqCst);
        (0..STAGES)
            .map(|stage| StageTime {
                wall: clock.wall[stage],
                entered: clock.entered[stage],
                tallies: std::array::from_fn(|at| COUNTS[stage][at].load(Ordering::Relaxed)),
            })
            .collect()
    }

    #[inline]
    fn running() -> bool {
        RUNNING.load(Ordering::Relaxed)
    }

    /// The stage the clock is in.
    pub fn current() -> Stage {
        Stage::ALL[CURRENT.load(Ordering::Relaxed) as usize]
    }

    /// Replaces the outermost stage: the one charged while no entered stage is open.
    pub fn outermost(stage: Stage) {
        if let Some(clock) = CLOCK.lock().unwrap().as_mut() {
            clock.charge();
            clock.stack[0] = stage;
            if clock.stack.len() == 1 {
                CURRENT.store(stage as u8, Ordering::Relaxed);
            }
        }
    }

    /// Leaves its stage when dropped.
    #[must_use]
    pub struct InStage(bool);

    /// Enters `stage` until the returned guard drops. Called on the merge thread.
    #[inline]
    pub(crate) fn enter(stage: Stage) -> InStage {
        if !running() {
            return InStage(false);
        }
        let mut clock = CLOCK.lock().unwrap();
        let Some(clock) = clock.as_mut() else {
            return InStage(false);
        };
        clock.charge();
        clock.stack.push(stage);
        clock.entered[stage as usize] += 1;
        CURRENT.store(stage as u8, Ordering::Relaxed);
        InStage(true)
    }

    impl Drop for InStage {
        fn drop(&mut self) {
            if !self.0 {
                return;
            }
            if let Some(clock) = CLOCK.lock().unwrap().as_mut() {
                clock.charge();
                clock.stack.pop();
                let stage = *clock.stack.last().expect("the outermost stage stays");
                CURRENT.store(stage as u8, Ordering::Relaxed);
            }
        }
    }

    /// Enters the read stage of the stage in hand, where it has one of its own.
    #[inline]
    pub(crate) fn reading() -> InStage {
        match (running(), current()) {
            (true, Stage::Assign) => enter(Stage::AssignRead),
            (true, Stage::TrainMeso | Stage::TrainFine) => enter(Stage::TrainRead),
            _ => InStage(false),
        }
    }

    /// The rows read since the watch began; `None` while nothing watches.
    static SEEN: Mutex<Option<HashSet<RowAddress>>> = Mutex::new(None);

    /// Starts or stops telling rows read again from rows read once. It slows every read down.
    pub fn watch_rereads(on: bool) {
        *SEEN.lock().unwrap() = on.then(HashSet::new);
    }

    /// Counts the full-precision rows at `rows` as read.
    pub(crate) fn full_rows(rows: impl IntoIterator<Item = RowAddress>) {
        if !running() {
            return;
        }
        let mut seen = SEEN.lock().unwrap();
        let (mut read, mut again) = (0, 0);
        for row in rows {
            read += 1;
            again += seen.as_mut().map_or(0, |seen| u64::from(!seen.insert(row)));
        }
        tally(Tally::FullRows, read);
        if seen.is_some() {
            tally(Tally::RereadRows, again);
        }
    }

    /// Adds `n` to the current stage's `tally`, from any thread.
    #[inline]
    pub fn tally(tally: Tally, n: u64) {
        if running() {
            let stage = CURRENT.load(Ordering::Relaxed) as usize;
            COUNTS[stage][tally as usize].fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// Leaves its stage when dropped.
#[cfg(not(feature = "unstable"))]
pub(crate) struct InStage;

#[cfg(not(feature = "unstable"))]
impl Drop for InStage {
    #[inline(always)]
    fn drop(&mut self) {}
}

#[cfg(not(feature = "unstable"))]
#[inline(always)]
pub(crate) fn enter(_: Stage) -> InStage {
    InStage
}

#[cfg(not(feature = "unstable"))]
#[inline(always)]
pub(crate) fn reading() -> InStage {
    InStage
}

#[cfg(not(feature = "unstable"))]
#[inline(always)]
pub(crate) fn full_rows(_: impl IntoIterator<Item = RowAddress>) {}

#[cfg(not(feature = "unstable"))]
#[inline(always)]
pub(crate) fn tally(_: Tally, _: u64) {}
