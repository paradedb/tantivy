//! The probe budget: work units, their pricing and the probe controller.
//!
//! One unit is one cluster of work. An open charges `x` and a cluster's scored rows charge
//! `(1 - x) * (scored_rows / cluster_rows)`, so an exhaustive, unfiltered, delete-free scan
//! charges exactly `C`. The budget is checked only between clusters.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

const ADAPTIVE_PATIENCE_START_WORK: f64 = 500.0;
const ADAPTIVE_PATIENCE_END_WORK: f64 = 2000.0;
const ADAPTIVE_PATIENCE_MAX_FRACTION: f64 = 0.05;

/// Number of rank strata in [`AtomicVectorWork`].
pub const VECTOR_WORK_BUCKETS: usize = 128;

/// Maps a zero-based global candidate rank to a monotonic stratum in
/// `0..VECTOR_WORK_BUCKETS`.
///
/// Ranks `0..64` each have their own stratum so typical top-k searches track prior work at
/// single-rank precision; higher ranks use progressively wider power-of-two strata.
#[inline]
pub fn vector_work_bucket(rank: u32) -> usize {
    let r = rank as usize;
    if r < 64 {
        r
    } else if r < 128 {
        64 + (r - 64) / 4
    } else if r < 384 {
        80 + (r - 128) / 16
    } else if r < 1408 {
        96 + (r - 384) / 64
    } else if r < 5504 {
        112 + (r - 1408) / 512
    } else if r < 21_888 {
        120 + (r - 5504) / 4096
    } else if r < 71_040 {
        124 + (r - 21_888) / 16_384
    } else {
        VECTOR_WORK_BUCKETS - 1
    }
}

/// Actual routed work charged by all participants in one query, stratified by global
/// candidate rank. Located scans are separate.
pub trait SharedVectorWork: Send + Sync {
    /// Adds finite, nonnegative work at global candidate `rank`. Implementations must not lose
    /// concurrent charges.
    fn charge_at(&self, rank: u32, work: f64);
    /// Work charged at strictly earlier rank strata than `rank`.
    fn charged_before(&self, rank: u32) -> f64;
    /// Total work charged by every participant across all ranks.
    fn charged(&self) -> f64;
}

/// A rank-stratified query work ledger that can live in an `Arc` or process-shared memory.
#[derive(Debug)]
#[repr(transparent)]
pub struct AtomicVectorWork([AtomicU64; VECTOR_WORK_BUCKETS]);

impl Default for AtomicVectorWork {
    fn default() -> Self {
        Self(std::array::from_fn(|_| AtomicU64::new(0)))
    }
}

impl AtomicVectorWork {
    /// Reads every rank stratum's current total.
    pub fn snapshot(&self) -> [f64; VECTOR_WORK_BUCKETS] {
        std::array::from_fn(|i| f64::from_bits(self.0[i].load(Ordering::Relaxed)))
    }
}

impl SharedVectorWork for AtomicVectorWork {
    fn charge_at(&self, rank: u32, work: f64) {
        assert!(work.is_finite() && work >= 0.0);
        if work == 0.0 {
            return;
        }
        let bucket = vector_work_bucket(rank);
        let _ = self.0[bucket].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |bits| {
            Some((f64::from_bits(bits) + work).to_bits())
        });
    }

    fn charged_before(&self, rank: u32) -> f64 {
        let end = vector_work_bucket(rank);
        self.0[..end]
            .iter()
            .map(|slot| f64::from_bits(slot.load(Ordering::Relaxed)))
            .sum()
    }

    fn charged(&self) -> f64 {
        self.0
            .iter()
            .map(|slot| f64::from_bits(slot.load(Ordering::Relaxed)))
            .sum()
    }
}

/// How the probe loop stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize)]
pub enum ProbeTermination {
    /// The adaptive estimate reached the requested recall.
    QuantizedRecall,
    /// The work budget was spent.
    Ceiling,
    /// The router ran out of clusters before the budget was spent.
    #[default]
    Exhausted,
}

// --- Work units ---

/// The open share `x = cost / (cost + n_avg)` for a cluster-open cost of `fixed_cost_rows` rows
/// and `n_avg` native docs per cluster.
///
/// Clamped to at most one half: a larger share means opens outweigh rows, which only clusters of
/// under two rows produce.
pub(crate) fn open_share(fixed_cost_rows: f64, n_avg: f64) -> f64 {
    (fixed_cost_rows / (fixed_cost_rows + n_avg.max(0.0))).min(0.5)
}

/// Probe work in average-cluster units; budgets, prices and spends compose only with each other.
#[derive(
    Clone, Copy, PartialEq, PartialOrd, Debug, Default, serde::Serialize, serde::Deserialize,
)]
pub(crate) struct WorkUnits(f64);

impl WorkUnits {
    /// No work.
    pub(crate) const ZERO: WorkUnits = WorkUnits(0.0);

    /// Wraps an amount in work units.
    #[inline]
    pub(crate) fn new(units: f64) -> WorkUnits {
        WorkUnits(units)
    }

    /// Returns the binary64 amount.
    #[inline]
    pub(crate) fn get(self) -> f64 {
        self.0
    }

    /// Returns the amount narrowed to binary32, for the probe statistics.
    #[inline]
    pub(crate) fn to_f32(self) -> f32 {
        self.0 as f32
    }
}

impl std::ops::Add for WorkUnits {
    type Output = WorkUnits;
    #[inline]
    fn add(self, rhs: WorkUnits) -> WorkUnits {
        WorkUnits(self.0 + rhs.0)
    }
}

impl std::ops::AddAssign for WorkUnits {
    #[inline]
    fn add_assign(&mut self, rhs: WorkUnits) {
        self.0 += rhs.0;
    }
}

impl std::ops::Mul<f64> for WorkUnits {
    type Output = WorkUnits;
    /// Scales work by a count.
    #[inline]
    fn mul(self, rhs: f64) -> WorkUnits {
        WorkUnits(self.0 * rhs)
    }
}

/// A segment's work budget and what a cluster open and a scored row cost against it, from
/// [`ProbeParams::resolved_work_budget`](crate::vector::params::ProbeParams::resolved_work_budget).
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct WorkBudget {
    /// Work the segment may spend before the ceiling binds.
    pub(crate) total: WorkUnits,
    /// The per-index open share `x`.
    pub(crate) per_cluster: WorkUnits,
    /// `(1 - x) / n_avg`.
    pub(crate) per_row: WorkUnits,
}

/// Charges cluster opens and scored rows against a budget.
///
/// Only scored rows charge row work, and a cluster is never cut short, so the charge overshoots
/// the budget by at most the last cluster's.
pub(crate) struct WorkMeter {
    budget: WorkBudget,
    charged: WorkUnits,
    last_active_work: WorkUnits,
    shared: Option<Arc<dyn SharedVectorWork>>,
    local_bucket: usize,
    local_in_bucket: f64,
}

impl WorkMeter {
    pub(crate) fn new(budget: WorkBudget, shared: Option<Arc<dyn SharedVectorWork>>) -> Self {
        Self {
            budget,
            charged: WorkUnits::ZERO,
            last_active_work: WorkUnits::ZERO,
            shared,
            local_bucket: 0,
            local_in_bucket: 0.0,
        }
    }

    fn charge_at(&mut self, rank: u32, work: WorkUnits) {
        self.charged += work;
        let bucket = vector_work_bucket(rank);
        if bucket == self.local_bucket {
            self.local_in_bucket += work.get();
        } else {
            self.local_bucket = bucket;
            self.local_in_bucket = work.get();
        }
        if let Some(shared) = &self.shared {
            shared.charge_at(rank, work.get());
        }
    }

    /// Charges one cluster open at global candidate `rank`.
    pub(crate) fn open(&mut self, rank: u32) {
        self.charge_at(rank, self.budget.per_cluster);
    }

    /// Charges `scored` rows out of a cluster holding `cluster_rows` rows at global candidate
    /// `rank`.
    pub(crate) fn rows(&mut self, rank: u32, scored: usize, cluster_rows: usize) {
        if scored == 0 || cluster_rows == 0 {
            return;
        }
        let work = WorkUnits::new(
            (1.0 - self.budget.per_cluster.get()) * (scored as f64 / cluster_rows as f64),
        );
        self.charge_at(rank, work);
    }

    /// Whether charges from strictly earlier ranks have reached the budget.
    pub(crate) fn exhausted_at(&self, rank: u32) -> bool {
        let prior = match &self.shared {
            None => self.charged.get(),
            Some(shared) => {
                let bucket = vector_work_bucket(rank);
                let local = if bucket == self.local_bucket {
                    self.local_in_bucket
                } else {
                    0.0
                };
                shared.charged_before(rank) + local
            }
        };
        prior >= self.budget.total.get()
    }

    /// Whether total charges across all ranks have reached the budget.
    pub(crate) fn exhausted(&self) -> bool {
        self.shared
            .as_ref()
            .map_or(self.charged.get(), |shared| shared.charged())
            >= self.budget.total.get()
    }

    /// Ramps patience from 0% at 500 work units to 5% at 2,000.
    pub(crate) fn adaptive_stop(&mut self, quiet: bool) -> bool {
        if !quiet {
            self.last_active_work = self.charged;
            return false;
        }
        let budget = self.budget.total.get();
        let ramp = (budget - ADAPTIVE_PATIENCE_START_WORK)
            / (ADAPTIVE_PATIENCE_END_WORK - ADAPTIVE_PATIENCE_START_WORK);
        let fraction = ADAPTIVE_PATIENCE_MAX_FRACTION * ramp.clamp(0.0, 1.0);
        self.charged.get() - self.last_active_work.get() >= fraction * budget
    }

    /// The work charged so far.
    pub(crate) fn charged(&self) -> WorkUnits {
        self.charged
    }

    pub(crate) fn budget(&self) -> WorkBudget {
        self.budget
    }
}

// --- Controller ---

/// Decides, from the work meter, whether the next ranked cluster opens.
pub(in crate::vector) struct ProbeController {
    termination: ProbeTermination,
    /// Clusters in the segment and clusters pulled from the ranking so far.
    clusters: usize,
    pulled: usize,
}

impl ProbeController {
    pub(in crate::vector) fn new(clusters: usize) -> Self {
        Self {
            termination: ProbeTermination::Exhausted,
            clusters,
            pulled: 0,
        }
    }

    /// Whether the cluster just pulled from the ranking may open.
    ///
    /// Checked after the pull, so a stop proves another cluster existed.
    pub(in crate::vector) fn admit(&mut self, meter: &WorkMeter, rank: u32) -> bool {
        self.pulled += 1;
        if meter.exhausted_at(rank) {
            self.termination = ProbeTermination::Ceiling;
            return false;
        }
        true
    }

    /// How the probe loop ended and what `meter` charged.
    pub(crate) fn finish(&self, meter: &WorkMeter) -> ProbeOutcome {
        // A stacked ranking sized to the budget can run out as the budget is spent, short of the
        // segment's clusters; that stop is the ceiling's.
        let termination = match self.termination {
            ProbeTermination::Exhausted if self.pulled < self.clusters && meter.exhausted() => {
                ProbeTermination::Ceiling
            }
            termination => termination,
        };
        ProbeOutcome {
            termination,
            work_charged: meter.charged().to_f32(),
            work_budget: meter.budget().total.to_f32(),
        }
    }
}

/// How a routed probe loop ended.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProbeOutcome {
    pub(crate) termination: ProbeTermination,
    /// Work units charged: opens at `x`, scored rows at `(1 - x) * (scored / cluster_rows)`.
    pub(crate) work_charged: f32,
    /// The resolved budget the loop ran against, in work units.
    pub(crate) work_budget: f32,
}

#[cfg(test)]
mod shared_work_tests {
    use super::*;

    #[test]
    fn vector_work_bucket_is_monotonic_and_covers_all_buckets() {
        for r in 0..64u32 {
            assert_eq!(vector_work_bucket(r), r as usize);
        }
        let mut prev = 0;
        let mut seen = [false; VECTOR_WORK_BUCKETS];
        for r in (0..75_000u32).chain([100_000, 1_000_000, u32::MAX]) {
            let b = vector_work_bucket(r);
            assert!(b < VECTOR_WORK_BUCKETS);
            assert!(b >= prev, "bucket regressed at rank {r}: {b} < {prev}");
            seen[b] = true;
            prev = b;
        }
        assert!(seen.iter().all(|&s| s));
        assert_eq!(vector_work_bucket(u32::MAX), VECTOR_WORK_BUCKETS - 1);
    }

    #[test]
    fn rank_stratified_budget_does_not_exhaust_earlier_ranks() {
        let work: Arc<dyn SharedVectorWork> = Arc::new(AtomicVectorWork::default());
        let budget = WorkBudget {
            total: WorkUnits::new(10.0),
            per_cluster: WorkUnits::new(0.25),
            per_row: WorkUnits::new(0.075),
        };
        let mut caller_a = WorkMeter::new(budget, Some(Arc::clone(&work)));
        let mut probed_a = Vec::new();
        for rank in (1..40u32).step_by(2) {
            if caller_a.exhausted_at(rank) {
                break;
            }
            caller_a.open(rank);
            caller_a.rows(rank, 10, 10);
            probed_a.push(rank);
        }
        assert_eq!(probed_a, vec![1, 3, 5, 7, 9, 11, 13, 15, 17, 19]);
        assert_eq!(work.charged(), 10.0);

        let mut caller_b = WorkMeter::new(budget, Some(Arc::clone(&work)));
        let mut probed_b = Vec::new();
        for rank in (0..40u32).step_by(2) {
            if caller_b.exhausted_at(rank) {
                break;
            }
            caller_b.open(rank);
            caller_b.rows(rank, 10, 10);
            probed_b.push(rank);
        }
        assert_eq!(probed_b, vec![0, 2, 4, 6, 8]);
        assert!(caller_b.exhausted_at(10));
    }

    #[test]
    fn single_caller_stops_inside_wide_rank_bucket() {
        let work: Arc<dyn SharedVectorWork> = Arc::new(AtomicVectorWork::default());
        let budget = WorkBudget {
            total: WorkUnits::new(2.0),
            per_cluster: WorkUnits::new(0.25),
            per_row: WorkUnits::new(0.075),
        };
        let mut meter = WorkMeter::new(budget, Some(Arc::clone(&work)));
        let mut probed = Vec::new();
        for rank in 1408..1420u32 {
            assert_eq!(vector_work_bucket(rank), vector_work_bucket(1408));
            if meter.exhausted_at(rank) {
                break;
            }
            meter.open(rank);
            meter.rows(rank, 10, 10);
            probed.push(rank);
        }
        assert_eq!(probed, vec![1408, 1409]);
        assert!(meter.exhausted_at(1410));
    }

    #[test]
    fn adaptive_patience_uses_work_and_resets_on_activity() {
        let mut meter = WorkMeter::new(
            WorkBudget {
                total: WorkUnits::new(1000.0),
                per_cluster: WorkUnits::new(0.25),
                per_row: WorkUnits::new(0.75),
            },
            None,
        );
        meter.open(0);
        meter.rows(0, 1, 1);
        assert!(!meter.adaptive_stop(false));
        for (i, rows) in [4, 8].into_iter().enumerate() {
            let rank = (i + 1) as u32;
            meter.open(rank);
            meter.rows(rank, rows, 1);
            assert!(!meter.adaptive_stop(true));
        }
        for _ in 0..10 {
            assert!(!meter.adaptive_stop(true));
        }
        meter.open(3);
        meter.rows(3, 12, 1);
        assert!(meter.adaptive_stop(true));
        assert!(!meter.adaptive_stop(false));
        meter.open(4);
        meter.rows(4, 1, 1);
        assert!(!meter.adaptive_stop(true));
    }

    #[test]
    fn adaptive_patience_scales_with_budget_without_changing_ceiling() {
        for (budget, stop_at) in [
            (20, 0),
            (49, 0),
            (50, 0),
            (499, 0),
            (500, 0),
            (501, 1),
            (1000, 17),
            (1250, 32),
            (1500, 50),
            (1999, 100),
            (2000, 100),
            (2001, 101),
            (4000, 200),
        ] {
            let mut meter = WorkMeter::new(
                WorkBudget {
                    total: WorkUnits::new(budget as f64),
                    per_cluster: WorkUnits::new(0.5),
                    per_row: WorkUnits::new(0.5),
                },
                None,
            );
            assert_eq!(meter.adaptive_stop(true), stop_at == 0);
            for work in 1..=budget {
                let rank = (work - 1) as u32;
                meter.open(rank);
                meter.rows(rank, 1, 1);
                assert_eq!(meter.adaptive_stop(true), work >= stop_at);
                assert_eq!(meter.exhausted(), work == budget);
            }
        }
    }

    #[test]
    fn concurrent_meters_enforce_one_ceiling() {
        let work: Arc<dyn SharedVectorWork> = Arc::new(AtomicVectorWork::default());
        let barrier = std::sync::Barrier::new(8);
        let charges = std::thread::scope(|scope| {
            (0..8)
                .map(|worker| {
                    let work = Arc::clone(&work);
                    let barrier = &barrier;
                    scope.spawn(move || {
                        let mut meter = WorkMeter::new(
                            WorkBudget {
                                total: WorkUnits::new(20.0),
                                per_cluster: WorkUnits::new(0.25),
                                per_row: WorkUnits::new(0.075),
                            },
                            Some(work),
                        );
                        barrier.wait();
                        let mut rank = worker as u32;
                        while !meter.exhausted_at(rank) {
                            meter.open(rank);
                            meter.rows(rank, 10, 10);
                            rank += 8;
                        }
                        meter.charged().get()
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|t| t.join().unwrap())
                .sum::<f64>()
        });
        assert_eq!(work.charged(), charges);
        assert!(charges >= 20.0);
    }
}
