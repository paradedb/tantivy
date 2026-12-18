//! Distance kernels for the flat vector index.
//!
//! Each kernel uses a chunked-scalar accumulator pattern: an array of
//! `LANES` independent f32 accumulators with no loop-carried dependency,
//! which LLVM vectorizes. Multiplies and adds stay separate steps, never
//! fused, so every target computes the same bits.
//!
//! The kernels that score one vector against several rows at once
//! ([`l2_squared_many`], [`dot_many`], [`l2_squared_bytes_many`]) are
//! written with NEON intrinsics on arm64. They keep the same lanes and add
//! in the same order, so their scores are bit-identical too.
//!
//! `LANES = 16` matches the f32 width of an AVX-512 register
//! (`512 bits / sizeof::<f32>() == 16`), and is a multiple of the AVX2
//! (8) and NEON (4) widths.
//!
//! Kernels are generic over [`VectorElement`]. For `f32` the arithmetic
//! methods compile to plain `fsub` / `fmul` / `fadd`; quantized dtypes
//! plug in their own decode + arithmetic via the trait.

use std::cmp::Ordering;

use crate::schema::{Metric, VectorDType, VectorOptions};
use crate::vector::quantization::VectorNormPolicy;
use crate::vector::{Accumulator, VectorElement};

/// A "higher is better" similarity score — the one ranking convention of the
/// whole vector module.
///
/// The raw kernels below ([`l2_squared`], [`dot`], …) return bare `f32`s in
/// whatever space the math lives in; [`Metric::similarity`] is the boundary
/// that folds them all into similarity space (negating L2) and wraps the
/// result. Downstream code — routing and the result heap —
/// compares `Similarity` values directly and never re-negates, so a distance
/// can't be confused for a similarity without an explicit
/// [`Similarity::new`].
///
/// Ordered totally via [`f32::total_cmp`], so it works directly in heaps and
/// sorts: greater means more similar, and "best-first" always means
/// descending `Similarity`.
#[derive(Clone, Copy, PartialEq, Debug, serde::Serialize, serde::Deserialize)]
pub struct Similarity(f32);

impl Similarity {
    /// Wraps a raw score that is *already* in similarity space (higher is
    /// better). Callers converting from a distance must negate first — that
    /// negation is exactly what this type exists to make explicit.
    #[inline]
    pub(crate) fn new(score: f32) -> Self {
        Similarity(score)
    }

    /// The raw score, e.g. to hand off as a document [`Score`](crate::Score).
    #[inline]
    pub(crate) fn score(self) -> f32 {
        self.0
    }
}

impl Eq for Similarity {}

impl Ord for Similarity {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for Similarity {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// 16 = 512 (avx512 register width) / 32 (sizeof::<f32>() in bits).
const LANES: usize = 16;

/// Squared Euclidean distance.
#[inline]
pub fn l2_squared<T: VectorElement>(a: &[T], b: &[T]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let a_chunks = a.chunks_exact(LANES);
    let b_chunks = b.chunks_exact(LANES);
    let a_tail = a_chunks.remainder();
    let b_tail = b_chunks.remainder();

    let mut sums = [0f32; LANES];
    for (ac, bc) in a_chunks.zip(b_chunks) {
        for i in 0..LANES {
            sums[i] += T::squared_diff(ac[i], bc[i]);
        }
    }
    let mut acc: f32 = sums.iter().sum();
    for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
        acc += T::squared_diff(x, y);
    }
    acc
}

/// Dot product.
#[inline]
pub fn dot<T: VectorElement>(a: &[T], b: &[T]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let a_chunks = a.chunks_exact(LANES);
    let b_chunks = b.chunks_exact(LANES);
    let a_tail = a_chunks.remainder();
    let b_tail = b_chunks.remainder();

    let mut sums = [0f32; LANES];
    for (ac, bc) in a_chunks.zip(b_chunks) {
        for i in 0..LANES {
            sums[i] += T::product(ac[i], bc[i]);
        }
    }
    let mut acc: f32 = sums.iter().sum();
    for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
        acc += T::product(x, y);
    }
    acc
}

/// [`l2_squared`] of `a` and each of `b`, to the bit.
#[inline]
pub fn l2_squared_many<const N: usize>(a: &[f32], b: [&[f32]; N]) -> [f32; N] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    return neon::score_rows::<true, N>(a, b);
    #[cfg(target_arch = "x86_64")]
    if let Some(scores) = x86::score_rows::<true, N>(a, b) {
        return scores;
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    b.map(|b| l2_squared(a, b))
}

/// [`dot`] of `a` and each of `b`, to the bit.
#[inline]
pub fn dot_many<const N: usize>(a: &[f32], b: [&[f32]; N]) -> [f32; N] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    return neon::score_rows::<false, N>(a, b);
    #[cfg(target_arch = "x86_64")]
    if let Some(scores) = x86::score_rows::<false, N>(a, b) {
        return scores;
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    b.map(|b| dot(a, b))
}

/// [`l2_squared_bytes`] of `query` and each of `docs`, to the bit.
#[inline]
pub fn l2_squared_bytes_many<const N: usize>(query: &[f32], docs: [&[u8]; N]) -> [f32; N] {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    return neon::score_encoded_rows::<true, N>(query, docs);
    #[cfg(target_arch = "x86_64")]
    if let Some(scores) = x86::score_encoded_rows::<true, N>(query, docs) {
        return scores;
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    )))]
    docs.map(|doc| l2_squared_bytes(query, doc))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use std::arch::aarch64::*;

    use super::LANES;
    #[cfg(doc)]
    use super::{dot, l2_squared};

    /// The registers [`LANES`] sums take.
    const REGISTERS: usize = LANES / 4;

    /// [`score`] of rows held as values.
    #[inline]
    pub(super) fn score_rows<const L2: bool, const N: usize>(
        a: &[f32],
        b: [&[f32]; N],
    ) -> [f32; N] {
        assert!(b.iter().all(|b| b.len() == a.len()));
        // SAFETY: each of `b` holds as many values as `a`, asserted above.
        unsafe { score::<L2, N>(a, b.map(<[f32]>::as_ptr)) }
    }

    /// [`score`] of rows held as little-endian bytes.
    #[cfg(target_endian = "little")]
    #[inline]
    pub(super) fn score_encoded_rows<const L2: bool, const N: usize>(
        a: &[f32],
        b: [&[u8]; N],
    ) -> [f32; N] {
        assert!(b.iter().all(|b| b.len() == size_of_val(a)));
        // SAFETY: each of `b` holds the bytes of as many values as `a`, asserted above, and every
        // four bytes are a value in the target's byte order.
        unsafe { score::<L2, N>(a, b.map(|b| b.as_ptr().cast())) }
    }

    /// [`l2_squared`] (`L2`) or [`dot`] of `a` and each of `b`, in one pass over `a`.
    ///
    /// A score's additions each wait for the one before in their lane, and a row out of cache for
    /// its first lines; the rows wait together. Every lane adds what it does for a row alone in
    /// the same order, so the scores have the same bits.
    ///
    /// # Safety
    ///
    /// Each of `b` points at `a.len()` readable values, of any alignment.
    #[inline]
    unsafe fn score<const L2: bool, const N: usize>(a: &[f32], b: [*const f32; N]) -> [f32; N] {
        let whole = a.len() / LANES * LANES;
        // SAFETY: NEON is enabled for the whole build, or this module is not compiled.
        let mut sums = [[unsafe { vdupq_n_f32(0.0) }; REGISTERS]; N];
        for at in (0..whole).step_by(LANES) {
            for register in 0..REGISTERS {
                let from = at + 4 * register;
                // SAFETY: `from + 4 <= at + LANES <= whole <= a.len()`, the values the caller
                // guarantees behind each of `b`. The load takes any alignment. NEON is enabled as
                // above.
                unsafe {
                    let x = vld1q_f32(a.as_ptr().add(from));
                    for (sums, b) in sums.iter_mut().zip(b) {
                        let y = vld1q_f32(b.add(from));
                        let term = if L2 {
                            let apart = vsubq_f32(x, y);
                            vmulq_f32(apart, apart)
                        } else {
                            vmulq_f32(x, y)
                        };
                        sums[register] = vaddq_f32(sums[register], term);
                    }
                }
            }
        }
        std::array::from_fn(|of| {
            let mut lanes = [0f32; LANES];
            for (lanes, &sums) in lanes.as_chunks_mut::<4>().0.iter_mut().zip(&sums[of]) {
                // SAFETY: the chunk holds four values. NEON is enabled as above.
                unsafe { vst1q_f32(lanes.as_mut_ptr(), sums) };
            }
            let mut score: f32 = lanes.iter().sum();
            for (at, &x) in a.iter().enumerate().skip(whole) {
                // SAFETY: `at < a.len()`, the values the caller guarantees behind each of `b`.
                let y = unsafe { b[of].add(at).read_unaligned() };
                score += if L2 { (x - y) * (x - y) } else { x * y };
            }
            score
        })
    }
}

/// AVX2 and AVX-512 versions of the NEON kernels, picked from the CPU tier quant detects once per
/// process.
///
/// Each keeps the [`LANES`] sums of the portable kernels, adds to every lane in the same order,
/// multiplying and then adding with no fused step, and reduces the lanes in the same order, so
/// the scores have the same bits.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use quant::cpu::{tier, Tier};

    use super::LANES;
    #[cfg(doc)]
    use super::{dot, l2_squared};

    /// Floats per AVX2 register.
    const AVX2_LANES: usize = 8;

    // The AVX-512 kernel holds the sums in one register.
    const _: () = assert!(LANES == 16 && LANES.is_multiple_of(AVX2_LANES));

    /// [`score`] of rows held as values.
    #[inline]
    pub(super) fn score_rows<const L2: bool, const N: usize>(
        a: &[f32],
        b: [&[f32]; N],
    ) -> Option<[f32; N]> {
        assert!(b.iter().all(|b| b.len() == a.len()));
        // SAFETY: each of `b` holds as many values as `a`, asserted above.
        unsafe { score::<L2, N>(a, b.map(<[f32]>::as_ptr)) }
    }

    /// [`score`] of rows held as little-endian bytes.
    #[inline]
    pub(super) fn score_encoded_rows<const L2: bool, const N: usize>(
        a: &[f32],
        b: [&[u8]; N],
    ) -> Option<[f32; N]> {
        assert!(b.iter().all(|b| b.len() == size_of_val(a)));
        // SAFETY: each of `b` holds the bytes of as many values as `a`, asserted above, and x86-64
        // is little-endian, so every four bytes are a value in the target's byte order.
        unsafe { score::<L2, N>(a, b.map(|b| b.as_ptr().cast())) }
    }

    /// [`l2_squared`] (`L2`) or [`dot`] of `a` and each of `b` with the kernel of the CPU's tier,
    /// or `None` below the AVX2 tier.
    ///
    /// # Safety
    ///
    /// Each of `b` points at `a.len()` readable values, of any alignment.
    #[inline]
    unsafe fn score<const L2: bool, const N: usize>(
        a: &[f32],
        b: [*const f32; N],
    ) -> Option<[f32; N]> {
        match tier() {
            // SAFETY: the tier is only reported when the CPU has avx512f; the caller upholds the
            // rest of the contract.
            Tier::Avx512 => Some(unsafe { score_avx512::<L2, N>(a, b) }),
            // SAFETY: the tier is only reported when the CPU has avx2; the caller upholds the rest
            // of the contract.
            Tier::Avx2 => Some(unsafe { score_avx2::<L2, N>(a, b) }),
            Tier::Baseline | Tier::Popcnt => None,
        }
    }

    /// [`score`] with the [`LANES`] sums of a row in two AVX2 registers.
    ///
    /// # Safety
    ///
    /// The CPU has avx2, and each of `b` points at `a.len()` readable values, of any alignment.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn score_avx2<const L2: bool, const N: usize>(
        a: &[f32],
        b: [*const f32; N],
    ) -> [f32; N] {
        let whole = a.len() / LANES * LANES;
        let mut sums = [[_mm256_setzero_ps(); LANES / AVX2_LANES]; N];
        for at in (0..whole).step_by(LANES) {
            for (register, from) in (at..at + LANES).step_by(AVX2_LANES).enumerate() {
                // SAFETY: `from + AVX2_LANES <= at + LANES <= whole <= a.len()`, the values the
                // caller guarantees behind each of `b`. The loads take any alignment.
                unsafe {
                    let x = _mm256_loadu_ps(a.as_ptr().add(from));
                    for (sums, b) in sums.iter_mut().zip(b) {
                        let y = _mm256_loadu_ps(b.add(from));
                        let term = if L2 {
                            let apart = _mm256_sub_ps(x, y);
                            _mm256_mul_ps(apart, apart)
                        } else {
                            _mm256_mul_ps(x, y)
                        };
                        sums[register] = _mm256_add_ps(sums[register], term);
                    }
                }
            }
        }
        let mut scores = [0f32; N];
        for ((score, sums), b) in scores.iter_mut().zip(&sums).zip(b) {
            let mut lanes = [0f32; LANES];
            for (lanes, &sums) in lanes.as_chunks_mut::<AVX2_LANES>().0.iter_mut().zip(sums) {
                // SAFETY: the chunk holds a register's `AVX2_LANES` values.
                unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sums) };
            }
            // SAFETY: the caller guarantees `a.len()` values behind `b`.
            *score = unsafe { finish::<L2>(&lanes, a, b, whole) };
        }
        scores
    }

    /// [`score`] with the [`LANES`] sums of a row in one AVX-512 register.
    ///
    /// # Safety
    ///
    /// The CPU has avx512f, and each of `b` points at `a.len()` readable values, of any alignment.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn score_avx512<const L2: bool, const N: usize>(
        a: &[f32],
        b: [*const f32; N],
    ) -> [f32; N] {
        let whole = a.len() / LANES * LANES;
        let mut sums = [_mm512_setzero_ps(); N];
        for at in (0..whole).step_by(LANES) {
            // SAFETY: `at + LANES <= whole <= a.len()`, the values the caller guarantees behind
            // each of `b`. The loads take any alignment.
            unsafe {
                let x = _mm512_loadu_ps(a.as_ptr().add(at));
                for (sums, b) in sums.iter_mut().zip(b) {
                    let y = _mm512_loadu_ps(b.add(at));
                    let term = if L2 {
                        let apart = _mm512_sub_ps(x, y);
                        _mm512_mul_ps(apart, apart)
                    } else {
                        _mm512_mul_ps(x, y)
                    };
                    *sums = _mm512_add_ps(*sums, term);
                }
            }
        }
        let mut scores = [0f32; N];
        for ((score, &sums), b) in scores.iter_mut().zip(&sums).zip(b) {
            let mut lanes = [0f32; LANES];
            // SAFETY: `lanes` holds the register's `LANES` values.
            unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), sums) };
            // SAFETY: the caller guarantees `a.len()` values behind `b`.
            *score = unsafe { finish::<L2>(&lanes, a, b, whole) };
        }
        scores
    }

    /// A row's score from its lane sums: the lanes in order, then each value from `whole` on.
    ///
    /// # Safety
    ///
    /// `b` points at `a.len()` readable values, of any alignment.
    #[inline]
    unsafe fn finish<const L2: bool>(
        lanes: &[f32; LANES],
        a: &[f32],
        b: *const f32,
        whole: usize,
    ) -> f32 {
        let mut score: f32 = lanes.iter().sum();
        for (at, &x) in a.iter().enumerate().skip(whole) {
            // SAFETY: `at < a.len()`, the values the caller guarantees behind `b`.
            let y = unsafe { b.add(at).read_unaligned() };
            score += if L2 { (x - y) * (x - y) } else { x * y };
        }
        score
    }
}

/// Hands `each` every item of `rows` with its score, in order: `four` scores four rows at once,
/// and `one` scores each row left over.
#[inline]
fn score_each<I, R>(
    rows: impl IntoIterator<Item = (I, R)>,
    four: impl Fn([R; 4]) -> [f32; 4],
    one: impl Fn(R) -> f32,
    mut each: impl FnMut(I, f32),
) {
    let mut rows = rows.into_iter().fuse();
    loop {
        match std::array::from_fn(|_| rows.next()) {
            [Some(a), Some(b), Some(c), Some(d)] => {
                let items = [a.0, b.0, c.0, d.0];
                for (item, score) in items.into_iter().zip(four([a.1, b.1, c.1, d.1])) {
                    each(item, score);
                }
            }
            last => {
                for (item, row) in last.into_iter().flatten() {
                    each(item, one(row));
                }
                return;
            }
        }
    }
}

/// Hands `each` every item of `rows` with the [`l2_squared`] of its row from `a`, in order.
#[inline]
pub(crate) fn l2_squared_each<'a, I>(
    a: &[f32],
    rows: impl IntoIterator<Item = (I, &'a [f32])>,
    each: impl FnMut(I, f32),
) {
    let four = |rows| l2_squared_many::<4>(a, rows);
    score_each(rows, four, |row| l2_squared(a, row), each);
}

/// Hands `each` every item of `rows` with the [`dot`] of `a` and its row, in order.
#[inline]
pub(crate) fn dot_each<'a, I>(
    a: &[f32],
    rows: impl IntoIterator<Item = (I, &'a [f32])>,
    each: impl FnMut(I, f32),
) {
    let four = |rows| dot_many::<4>(a, rows);
    score_each(rows, four, |row| dot(a, row), each);
}

/// [`l2_squared_each`] of rows held as little-endian bytes.
#[inline]
pub(crate) fn l2_squared_bytes_each<'a, I>(
    a: &[f32],
    rows: impl IntoIterator<Item = (I, &'a [u8])>,
    each: impl FnMut(I, f32),
) {
    let four = |rows| l2_squared_bytes_many::<4>(a, rows);
    score_each(rows, four, |row| l2_squared_bytes(a, row), each);
}

/// Sum of squares (squared L2 norm).
#[inline]
pub(crate) fn norm_squared<T: VectorElement>(a: &[T]) -> f32 {
    norm_squared_wide(a) as f32
}

/// `norm_squared` with wide per-lane accumulation: elements widen to
/// [`VectorElement::Acc`] *before* squaring ([`VectorElement::mul_wide`]),
/// so no finite input can overflow the narrow element type — for f32,
/// any sum of finite squares is finite in f64.
#[inline]
pub(crate) fn norm_squared_wide<T: VectorElement>(a: &[T]) -> f64 {
    let chunks = a.chunks_exact(LANES);
    let tail = chunks.remainder();

    let mut sums = [T::Acc::ZERO; LANES];
    for c in chunks {
        for i in 0..LANES {
            sums[i] = sums[i].add(T::mul_wide(c[i], c[i]));
        }
    }
    let mut acc = T::Acc::ZERO;
    for s in sums {
        acc = acc.add(s);
    }
    for &x in tail {
        acc = acc.add(T::mul_wide(x, x));
    }
    acc.to_f64()
}

/// Cosine similarity: `dot(a, b) / (||a|| * ||b||)`. Returns 0.0 if either
/// vector has zero norm — avoids NaN propagating into top-K heaps.
#[inline]
pub fn cosine<T: VectorElement>(a: &[T], b: &[T]) -> f32 {
    let na = norm_squared(a).sqrt();
    let nb = norm_squared(b).sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot(a, b) / (na * nb)
}

// =====================================================================
// Byte-input variants: avoid materializing the doc-side vector into an
// intermediate scratch buffer. The doc bytes are decoded inline inside
// the chunked accumulator, so the segment scan touches each byte
// exactly once regardless of directory backend (mmap, RAM, or custom).
// =====================================================================

/// `l2_squared` where the doc side is little-endian bytes encoding `T`.
///
/// Uses `chunks_exact` so LLVM sees fixed-length inner slices and can
/// elide bounds checks + autovectorize the chunked accumulator into
/// 4-wide NEON / 8-wide AVX2 / 16-wide AVX-512 SIMD.
#[inline]
pub fn l2_squared_bytes<T: VectorElement>(query: &[T], doc_bytes: &[u8]) -> f32 {
    debug_assert_eq!(doc_bytes.len(), query.len() * T::SIZE_BYTES);
    let q_chunks = query.chunks_exact(LANES);
    let b_chunks = doc_bytes.chunks_exact(LANES * T::SIZE_BYTES);
    let q_tail = q_chunks.remainder();
    let b_tail = b_chunks.remainder();

    let mut sums = [0f32; LANES];
    for (qc, bc) in q_chunks.zip(b_chunks) {
        for i in 0..LANES {
            let v = T::decode_le(&bc[i * T::SIZE_BYTES..(i + 1) * T::SIZE_BYTES]);
            sums[i] += T::squared_diff(qc[i], v);
        }
    }
    let mut acc: f32 = sums.iter().sum();
    for (i, &q) in q_tail.iter().enumerate() {
        let v = T::decode_le(&b_tail[i * T::SIZE_BYTES..(i + 1) * T::SIZE_BYTES]);
        acc += T::squared_diff(q, v);
    }
    acc
}

/// `dot` where the doc side is little-endian bytes encoding `T`.
#[inline]
pub fn dot_bytes<T: VectorElement>(query: &[T], doc_bytes: &[u8]) -> f32 {
    debug_assert_eq!(doc_bytes.len(), query.len() * T::SIZE_BYTES);
    let q_chunks = query.chunks_exact(LANES);
    let b_chunks = doc_bytes.chunks_exact(LANES * T::SIZE_BYTES);
    let q_tail = q_chunks.remainder();
    let b_tail = b_chunks.remainder();

    let mut sums = [0f32; LANES];
    for (qc, bc) in q_chunks.zip(b_chunks) {
        for i in 0..LANES {
            let v = T::decode_le(&bc[i * T::SIZE_BYTES..(i + 1) * T::SIZE_BYTES]);
            sums[i] += T::product(qc[i], v);
        }
    }
    let mut acc: f32 = sums.iter().sum();
    for (i, &q) in q_tail.iter().enumerate() {
        let v = T::decode_le(&b_tail[i * T::SIZE_BYTES..(i + 1) * T::SIZE_BYTES]);
        acc += T::product(q, v);
    }
    acc
}

/// Runs the binary32 byte-backed dot kernel.
#[cfg(feature = "unstable")]
#[doc(hidden)]
#[inline(never)]
pub fn quantization_bench_dot_bytes_f32(query: &[f32], doc_bytes: &[u8]) -> f32 {
    dot_bytes::<f32>(query, doc_bytes)
}

/// `norm_squared` over little-endian bytes encoding `T`.
#[inline]
pub(crate) fn norm_squared_bytes<T: VectorElement>(doc_bytes: &[u8]) -> f32 {
    norm_squared_bytes_wide::<T>(doc_bytes) as f32
}

/// [`norm_squared_wide`] over little-endian bytes encoding `T`.
#[inline]
pub(crate) fn norm_squared_bytes_wide<T: VectorElement>(doc_bytes: &[u8]) -> f64 {
    debug_assert_eq!(doc_bytes.len() % T::SIZE_BYTES, 0);
    let b_chunks = doc_bytes.chunks_exact(LANES * T::SIZE_BYTES);
    let b_tail = b_chunks.remainder();

    let mut sums = [T::Acc::ZERO; LANES];
    for bc in b_chunks {
        for i in 0..LANES {
            let v = T::decode_le(&bc[i * T::SIZE_BYTES..(i + 1) * T::SIZE_BYTES]);
            sums[i] = sums[i].add(T::mul_wide(v, v));
        }
    }
    let mut acc = T::Acc::ZERO;
    for s in sums {
        acc = acc.add(s);
    }
    let tail_dim = b_tail.len() / T::SIZE_BYTES;
    for i in 0..tail_dim {
        let v = T::decode_le(&b_tail[i * T::SIZE_BYTES..(i + 1) * T::SIZE_BYTES]);
        acc = acc.add(T::mul_wide(v, v));
    }
    acc.to_f64()
}

/// Outcome of an in-place normalization attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NormalizeOutcome {
    /// Row rescaled to unit norm.
    Normalized,
    /// Zero vector: normalization is undefined but the data is honest;
    /// row left unchanged. `dot(q, 0) = 0`, so it scores 0 everywhere.
    ZeroSkipped,
    /// With wide accumulation, a non-finite norm occurs IF AND ONLY IF
    /// the input contains a NaN or ±inf element (finite f32 elements
    /// sum to at most ~1.8e80, always finite in f64). Row left
    /// unchanged; the caller decides policy.
    NonFinite,
}

/// L2-normalize a little-endian `T` row in place, with all internal
/// arithmetic in f64 (see [`norm_squared_bytes_wide`]). Elements narrow
/// back to `T` only at write-back, where every value is `<= 1`.
pub(crate) fn normalize_bytes_inplace<T: VectorElement>(row: &mut [u8]) -> NormalizeOutcome {
    normalize_with_norm_squared::<T>(row, norm_squared_bytes_wide::<T>(row))
}

/// [`normalize_bytes_inplace`] with the row's wide squared norm already computed, so a caller
/// that validated the row does not take a second norm pass.
#[inline]
pub(crate) fn normalize_with_norm_squared<T: VectorElement>(
    row: &mut [u8],
    norm_squared: f64,
) -> NormalizeOutcome {
    debug_assert_eq!(row.len() % T::SIZE_BYTES, 0);
    let norm = norm_squared.sqrt();
    if norm == 0.0 {
        return NormalizeOutcome::ZeroSkipped;
    }
    if !norm.is_finite() {
        return NormalizeOutcome::NonFinite;
    }
    let inv = 1.0 / norm;
    for chunk in row.chunks_exact_mut(T::SIZE_BYTES) {
        let scaled = (T::decode_le(chunk).to_f32() as f64 * inv) as f32;
        T::from_f32(scaled).store_le(chunk);
    }
    NormalizeOutcome::Normalized
}

/// [`normalize_bytes_inplace`] for a decoded `f32` row: the same wide norm and the same per-element
/// scaling, so the values equal the decoded bytes that function leaves.
pub(crate) fn normalize_f32_inplace(row: &mut [f32]) -> NormalizeOutcome {
    let norm = norm_squared_wide::<f32>(row).sqrt();
    if norm == 0.0 {
        return NormalizeOutcome::ZeroSkipped;
    }
    if !norm.is_finite() {
        return NormalizeOutcome::NonFinite;
    }
    let inv = 1.0 / norm;
    for value in row {
        *value = (f64::from(*value) * inv) as f32;
    }
    NormalizeOutcome::Normalized
}

/// L2-normalizes `row` in place when `opts` requires write-time unit normalization (see
/// [`VectorOptions::needs_normalization`]).
///
/// Cosine scoring
/// ([`VectorQuery::score_row`](crate::vector::search::prepared::VectorQuery::score_row))
/// is then `dot * inv_norm_q`, with no per-row norm pass.
pub(crate) fn maybe_normalize_bytes(opts: &VectorOptions, row: &mut [u8]) -> NormalizeOutcome {
    debug_assert_eq!(row.len(), opts.bytes_per_vector());
    if !opts.needs_normalization() {
        return NormalizeOutcome::Normalized; // no-op metrics count as fine
    }
    match opts.dtype() {
        VectorDType::F32 => normalize_bytes_inplace::<f32>(row),
    } // exhaustive: a new dtype variant must decide its policy here
}

/// Largest squared norm of a vector stored or scored as given (every metric that does not
/// normalize, such as L2 and inner product): `f32::MAX / 8`, a norm of about 6.5e18.
///
/// Rows and queries with squared norm at most `B^2` keep every centroid, a convex combination of
/// rows, within `B^2` too. Residual norms, squared distances and the `|x|^2 + |c|^2 - 2 x.c` form
/// then stay within `4 B^2 = f32::MAX / 2` in f32 arithmetic, which leaves a factor of 2 for
/// rounding. The bound keeps exact scores and the stored statistics finite in f32. Quantized
/// error widths come from f32 variances in squared score units and can still overflow to +inf
/// above roughly a squared norm of 1e19; an infinite width disables pruning for that row, so
/// results stay correct. Unit-normalized vectors are never bounded.
pub(crate) const MAX_NORM_SQUARED: f64 = f32::MAX as f64 / 8.0;

/// Why a row or a query vector is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InvalidVector {
    /// An element is NaN or infinite. With wide accumulation the squared norm is non-finite if and
    /// only if an element is.
    NonFinite,
    /// A vector used as given has a squared norm above [`MAX_NORM_SQUARED`].
    NormTooLarge,
}

/// The admission rule for rows and queries, applied to a vector's wide squared norm: every
/// policy refuses a non-finite norm, and a vector used as given is also refused above
/// [`MAX_NORM_SQUARED`].
#[inline]
pub(crate) fn admit(norm_squared: f64, policy: VectorNormPolicy) -> Result<(), InvalidVector> {
    if !norm_squared.is_finite() {
        return Err(InvalidVector::NonFinite);
    }
    match policy {
        VectorNormPolicy::None if norm_squared > MAX_NORM_SQUARED => {
            Err(InvalidVector::NormTooLarge)
        }
        VectorNormPolicy::None | VectorNormPolicy::UnitL2 => Ok(()),
    }
}

/// The wide squared norm of a little-endian row of `dtype` elements, from
/// [`norm_squared_bytes_wide`] over the element's accumulator.
#[inline]
pub(crate) fn row_norm_squared(dtype: VectorDType, row: &[u8]) -> f64 {
    match dtype {
        VectorDType::F32 => norm_squared_bytes_wide::<f32>(row),
    }
}

/// [`normalize_with_norm_squared`] for a row of `dtype` elements.
#[inline]
pub(crate) fn normalize_row_with_norm_squared(
    dtype: VectorDType,
    row: &mut [u8],
    norm_squared: f64,
) -> NormalizeOutcome {
    match dtype {
        VectorDType::F32 => normalize_with_norm_squared::<f32>(row, norm_squared),
    }
}

/// `cosine` where the doc side is little-endian bytes encoding `T`.
#[inline]
pub fn cosine_bytes<T: VectorElement>(query: &[T], doc_bytes: &[u8]) -> f32 {
    let nq = norm_squared(query).sqrt();
    let nd = norm_squared_bytes::<T>(doc_bytes).sqrt();
    if nq == 0.0 || nd == 0.0 {
        return 0.0;
    }
    dot_bytes(query, doc_bytes) / (nq * nd)
}

impl Metric {
    /// Compute the [`Similarity`] of two vectors.
    ///
    /// L2 distance is negated (squared, then sign-flipped) here, and only
    /// here, so all metrics share the same "higher is better" convention.
    /// Magnitude differences across metrics are the caller's problem.
    #[inline]
    pub(crate) fn similarity<T: VectorElement>(self, query: &[T], doc: &[T]) -> Similarity {
        Similarity(match self {
            Metric::L2 => -l2_squared(query, doc),
            Metric::Cosine => cosine(query, doc),
            Metric::Dot => dot(query, doc),
        })
    }

    #[inline]
    pub(crate) fn similarity_with_query_norm<T: VectorElement>(
        self,
        query: &[T],
        doc: &[T],
        query_norm: f32,
    ) -> Similarity {
        match self {
            Metric::Cosine => {}
            Metric::L2 | Metric::Dot => return self.similarity(query, doc),
        }
        let doc_norm = norm_squared(doc).sqrt();
        Similarity::new(if query_norm == 0.0 || doc_norm == 0.0 {
            0.0
        } else {
            dot(query, doc) / (query_norm * doc_norm)
        })
    }

    #[inline]
    pub(crate) fn similarity_bytes_with_query_norm<T: VectorElement>(
        self,
        query: &[T],
        doc: &[u8],
        query_norm: f32,
    ) -> Similarity {
        match self {
            Metric::Cosine => {}
            Metric::L2 | Metric::Dot => return self.similarity_bytes(query, doc),
        }
        let doc_norm = norm_squared_bytes::<T>(doc).sqrt();
        Similarity::new(if query_norm == 0.0 || doc_norm == 0.0 {
            0.0
        } else {
            dot_bytes(query, doc) / (query_norm * doc_norm)
        })
    }

    /// Like [`similarity`](Self::similarity), but the doc side is
    /// little-endian bytes — typically a borrowed slice straight out
    /// of the segment's file.
    #[inline]
    pub(crate) fn similarity_bytes<T: VectorElement>(
        self,
        query: &[T],
        doc_bytes: &[u8],
    ) -> Similarity {
        Similarity(match self {
            Metric::L2 => -l2_squared_bytes(query, doc_bytes),
            Metric::Cosine => cosine_bytes(query, doc_bytes),
            Metric::Dot => dot_bytes(query, doc_bytes),
        })
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::schema::{Metric, VectorOptions};

    proptest! {
        /// Rows scored together score as each does alone, to the bit, at every length and held
        /// as values or as bytes.
        #[test]
        fn rows_score_together_as_alone(
            rows in (0usize..70).prop_flat_map(|dim| {
                proptest::collection::vec(proptest::collection::vec(-4.0f32..4.0, dim), 5..14)
            }),
        ) {
            let (a, others) = rows.split_first().unwrap();
            // An odd offset leaves every value unaligned.
            let encoded: Vec<Vec<u8>> = others
                .iter()
                .map(|row| {
                    let bytes = row.iter().flat_map(|value| value.to_le_bytes());
                    std::iter::once(0).chain(bytes).collect()
                })
                .collect();
            let alone = |score: &dyn Fn(&[f32], &[f32]) -> f32| -> Vec<u32> {
                others.iter().map(|b| score(a, b).to_bits()).collect()
            };
            let (l2, dots) = (alone(&l2_squared), alone(&dot));
            let bits = |scores: &[f32]| scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
            let four = std::array::from_fn(|at| &others[at][..]);
            let two = std::array::from_fn(|at| &others[at][..]);
            prop_assert_eq!(bits(&l2_squared_many::<4>(a, four)), &l2[..4]);
            prop_assert_eq!(bits(&l2_squared_many::<2>(a, two)), &l2[..2]);
            prop_assert_eq!(bits(&dot_many::<4>(a, four)), &dots[..4]);
            prop_assert_eq!(bits(&dot_many::<2>(a, two)), &dots[..2]);
            let in_order: Vec<_> = l2.into_iter().enumerate().collect();
            let mut each = Vec::new();
            let values = others.iter().map(|row| &row[..]).enumerate();
            l2_squared_each(a, values, |at, distance| each.push((at, distance.to_bits())));
            prop_assert_eq!(&each, &in_order);
            each.clear();
            let values = others.iter().map(|row| &row[..]).enumerate();
            dot_each(a, values, |at, product| each.push((at, product.to_bits())));
            prop_assert_eq!(each, dots.into_iter().enumerate().collect::<Vec<_>>());
            let mut each = Vec::new();
            each.clear();
            let bytes = encoded.iter().map(|row| &row[1..]).enumerate();
            l2_squared_bytes_each(a, bytes, |at, distance| each.push((at, distance.to_bits())));
            prop_assert_eq!(&each, &in_order);
        }
    }

    /// Values whose sums change with the order they are added in: magnitudes from 2^-20 to 2^21
    /// with both signs.
    fn order_sensitive(len: usize, seed: u64) -> Vec<f32> {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        let mut rng = StdRng::seed_from_u64(seed);
        (0..len)
            .map(|_| {
                let magnitude = 2f32.powi(rng.random_range(-20..=20)) * rng.random_range(1.0..2.0);
                if rng.random() {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect()
    }

    #[test]
    fn order_sensitive_values_round_by_addition_order() {
        let (a, b) = (order_sensitive(768, 0), order_sensitive(768, 1));
        let terms: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).collect();
        let forward: f32 = terms.iter().sum();
        let backward: f32 = terms.iter().rev().sum();
        assert_ne!(forward.to_bits(), backward.to_bits());
    }

    /// Each x86 kernel against the portable kernels, to the bit, whatever tier the CPU reports.
    #[cfg(target_arch = "x86_64")]
    mod x86_kernels {
        use super::super::x86::{score_avx2, score_avx512};
        use super::*;

        #[derive(Clone, Copy, Debug)]
        enum Kernel {
            Avx2,
            Avx512,
        }

        #[derive(Clone, Copy, Debug)]
        enum Scored {
            L2,
            Dot,
            L2Bytes,
        }

        /// Asserts `kernel` scores one to four rows as the portable kernel scores each alone, at
        /// every length up to 70 and at 768, 1024 and 4096.
        fn assert_matches_portable(kernel: Kernel, scored: Scored) {
            let available = match kernel {
                Kernel::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
                Kernel::Avx512 => std::arch::is_x86_feature_detected!("avx512f"),
            };
            assert!(available, "{kernel:?} needs a CPU or emulator that has it");
            for len in (0..=70).chain([768, 1024, 4096]) {
                let a = order_sensitive(len, 0);
                let rows: [Vec<f32>; 4] =
                    std::array::from_fn(|at| order_sensitive(len, at as u64 + 1));
                // A leading byte leaves every value unaligned.
                let encoded = rows.each_ref().map(|row| [vec![0], bytes(row)].concat());
                assert_rows::<1>(kernel, scored, &a, &rows, &encoded);
                assert_rows::<2>(kernel, scored, &a, &rows, &encoded);
                assert_rows::<3>(kernel, scored, &a, &rows, &encoded);
                assert_rows::<4>(kernel, scored, &a, &rows, &encoded);
            }
        }

        fn assert_rows<const N: usize>(
            kernel: Kernel,
            scored: Scored,
            a: &[f32],
            rows: &[Vec<f32>; 4],
            encoded: &[Vec<u8>; 4],
        ) {
            let want: [f32; N] = std::array::from_fn(|at| match scored {
                Scored::L2 => l2_squared(a, &rows[at]),
                Scored::Dot => dot(a, &rows[at]),
                Scored::L2Bytes => l2_squared_bytes(a, &encoded[at][1..]),
            });
            let held: [*const f32; N] = std::array::from_fn(|at| match scored {
                Scored::L2 | Scored::Dot => rows[at].as_ptr(),
                Scored::L2Bytes => encoded[at][1..].as_ptr().cast(),
            });
            // SAFETY: `assert_matches_portable` asserted the CPU has the kernel's feature, and
            // each of `held` points at `a.len()` values.
            let got = unsafe {
                match (kernel, scored) {
                    (Kernel::Avx2, Scored::Dot) => score_avx2::<false, N>(a, held),
                    (Kernel::Avx2, _) => score_avx2::<true, N>(a, held),
                    (Kernel::Avx512, Scored::Dot) => score_avx512::<false, N>(a, held),
                    (Kernel::Avx512, _) => score_avx512::<true, N>(a, held),
                }
            };
            assert_eq!(
                got.map(f32::to_bits),
                want.map(f32::to_bits),
                "{kernel:?} {scored:?}, {N} rows of {}",
                a.len()
            );
        }

        #[test]
        fn l2_squared_many_avx2_matches_portable() {
            assert_matches_portable(Kernel::Avx2, Scored::L2);
        }

        #[test]
        fn dot_many_avx2_matches_portable() {
            assert_matches_portable(Kernel::Avx2, Scored::Dot);
        }

        #[test]
        fn l2_squared_bytes_many_avx2_matches_portable() {
            assert_matches_portable(Kernel::Avx2, Scored::L2Bytes);
        }

        #[test]
        #[ignore = "needs an AVX-512 CPU or emulator; CI runs it under Intel SDE"]
        fn l2_squared_many_avx512_matches_portable() {
            assert_matches_portable(Kernel::Avx512, Scored::L2);
        }

        #[test]
        #[ignore = "needs an AVX-512 CPU or emulator; CI runs it under Intel SDE"]
        fn dot_many_avx512_matches_portable() {
            assert_matches_portable(Kernel::Avx512, Scored::Dot);
        }

        #[test]
        #[ignore = "needs an AVX-512 CPU or emulator; CI runs it under Intel SDE"]
        fn l2_squared_bytes_many_avx512_matches_portable() {
            assert_matches_portable(Kernel::Avx512, Scored::L2Bytes);
        }
    }

    /// The cosine add path writes the same bytes as normalizing with the norm computed inside the
    /// normalization, which is how rows were normalized before the add path validated them,
    /// including a row whose squared norm is far above the bound for rows stored as given.
    #[test]
    fn checked_cosine_rows_normalize_to_the_same_bytes() {
        fn reference_normalize(row: &mut [u8]) -> NormalizeOutcome {
            let norm = norm_squared_bytes_wide::<f32>(row).sqrt();
            if norm == 0.0 {
                return NormalizeOutcome::ZeroSkipped;
            }
            if !norm.is_finite() {
                return NormalizeOutcome::NonFinite;
            }
            let inv = 1.0 / norm;
            for chunk in row.chunks_exact_mut(f32::SIZE_BYTES) {
                let scaled = (f32::decode_le(chunk).to_f32() as f64 * inv) as f32;
                chunk.copy_from_slice(&scaled.to_le_bytes());
            }
            NormalizeOutcome::Normalized
        }

        let mut state = 0x005e_ed0f_c051_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1_u32 << 24) as f32 - 0.5
        };
        let mut cases: Vec<(usize, Vec<f32>)> = vec![(1024, vec![1.0e20; 1024])];
        for (dim, magnitude) in [(3, 1.0_f32), (768, 0.05), (1024, 7.0), (1025, 3.0e15)] {
            for _ in 0..8 {
                cases.push((dim, (0..dim).map(|_| next() * magnitude).collect()));
            }
        }
        for (dim, values) in cases {
            let opts = VectorOptions::new(dim, Metric::Cosine);
            let original: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let norm_squared = row_norm_squared(opts.dtype(), &original);
            assert_eq!(
                admit(norm_squared, VectorNormPolicy::for_options(&opts)),
                Ok(()),
                "dim={dim}"
            );
            let mut checked = original.clone();
            let mut expected = original;
            assert_eq!(
                normalize_row_with_norm_squared(opts.dtype(), &mut checked, norm_squared),
                reference_normalize(&mut expected),
                "dim={dim}"
            );
            assert_eq!(checked, expected, "dim={dim}");
        }
    }

    /// A row and a query at the bound, pointing in opposite directions, keep the f32 distance,
    /// dot product and residual encoding finite: the residual against a centroid at `-x` has
    /// squared norm `4 * MAX_NORM_SQUARED = f32::MAX / 2`.
    #[test]
    fn vectors_at_the_bound_keep_f32_arithmetic_finite() {
        use quant::cascade::{
            encode_batch_in_place, prepare_centroid, LayerKind, LayerSpec, Rotation,
        };
        use quant::model::build_grid;

        // The smallest dimension the quantization grids accept.
        const DIM: usize = 64;
        let mut element = (MAX_NORM_SQUARED / DIM as f64).sqrt() as f32;
        while norm_squared_wide(&vec![element; DIM]) > MAX_NORM_SQUARED {
            element = element.next_down();
        }
        let x = vec![element; DIM];
        let y: Vec<f32> = x.iter().map(|value| -value).collect();
        let norm_squared = norm_squared_wide(&x);
        assert_eq!(admit(norm_squared, VectorNormPolicy::None), Ok(()));
        assert!(norm_squared > MAX_NORM_SQUARED * (1.0 - 1e-6));

        assert!(l2_squared(&x, &y).is_finite());
        assert!(dot(&x, &y).is_finite());

        let layer = |seed| LayerSpec {
            kind: LayerKind::Sign,
            bits: 1,
            rotation: Rotation::SeededFhtChaCha8 { seed },
        };
        let specs = [layer(11), layer(22)];
        let grids = [build_grid(DIM, 1), build_grid(DIM, 1)];
        let mut rows = x.clone();
        let batch =
            encode_batch_in_place(&mut rows, 1, &prepare_centroid(&y, &specs), &specs, &grids);
        let finite_f16 = |bits: u16| bits & 0x7c00 != 0x7c00;
        assert!(batch
            .residual_norms_squared
            .iter()
            .all(|value| value.is_finite()));
        for layer in &batch.layers {
            assert!(layer.scales.iter().all(|value| value.is_finite()));
            assert!(layer.constants.iter().all(|value| value.is_finite()));
            assert!(layer.gammas.iter().copied().all(finite_f16));
            assert!(layer.corrected_error_ratios.iter().copied().all(finite_f16));
        }
        assert!(rows.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn test_l2_squared() {
        let a: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let b: [f32; 4] = [4.0, 3.0, 2.0, 1.0];
        // (1-4)^2 + (2-3)^2 + (3-2)^2 + (4-1)^2 = 9+1+1+9 = 20
        assert!((l2_squared(&a, &b) - 20.0).abs() < 1e-6);
    }

    #[test]
    fn test_dot() {
        let a: [f32; 3] = [1.0, 2.0, 3.0];
        let b: [f32; 3] = [4.0, 5.0, 6.0];
        // 1*4 + 2*5 + 3*6 = 4+10+18 = 32
        assert!((dot(&a, &b) - 32.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_identical() {
        let a: [f32; 2] = [3.0, 4.0];
        assert!((cosine(&a, &a) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_orthogonal() {
        let a: [f32; 2] = [1.0, 0.0];
        let b: [f32; 2] = [0.0, 1.0];
        assert!(cosine(&a, &b).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_opposite() {
        let a: [f32; 2] = [1.0, 0.0];
        let b: [f32; 2] = [-1.0, 0.0];
        assert!((cosine(&a, &b) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_zero_norm() {
        let a: [f32; 2] = [0.0, 0.0];
        let b: [f32; 2] = [1.0, 0.0];
        assert_eq!(cosine(&a, &b), 0.0);
    }

    #[test]
    fn test_higher_is_better_ranking() {
        let query: [f32; 3] = [1.0, 0.0, 0.0];
        let near: [f32; 3] = [1.0, 0.1, 0.0];
        let far: [f32; 3] = [-1.0, 0.0, 0.0];
        for m in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let s_near = m.similarity(&query, &near);
            let s_far = m.similarity(&query, &far);
            assert!(s_near > s_far, "metric {m:?}: {s_near:?} vs {s_far:?}");
        }
    }

    #[test]
    fn test_byte_kernels_match_f32_kernels() {
        // Random-ish data that exercises both the chunked path and the tail.
        let dim = LANES + 5;
        let a: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.137 - 1.3).collect();
        let b: Vec<f32> = (0..dim).map(|i| (i as f32).sin()).collect();
        let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();

        let eps = 1e-5;
        assert!((l2_squared(&a, &b) - l2_squared_bytes::<f32>(&a, &b_bytes)).abs() < eps);
        assert!((dot(&a, &b) - dot_bytes::<f32>(&a, &b_bytes)).abs() < eps);
        assert!((cosine(&a, &b) - cosine_bytes::<f32>(&a, &b_bytes)).abs() < eps);
        assert!((norm_squared(&b) - norm_squared_bytes::<f32>(&b_bytes)).abs() < eps);
    }

    #[test]
    fn test_long_vector_chunking() {
        // Exercise both the chunked path and the tail.
        let dim = LANES * 2 + 3;
        let a: Vec<f32> = (0..dim).map(|i| i as f32 * 0.1).collect();
        let b: Vec<f32> = (0..dim).map(|i| (i + 1) as f32 * 0.1).collect();
        // L2² = sum (-0.1)^2 = dim * 0.01
        let expected = dim as f32 * 0.01;
        assert!((l2_squared(&a, &b) - expected).abs() < 1e-4);
    }

    fn bytes(vec: &[f32]) -> Vec<u8> {
        vec.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn floats(buf: &[u8]) -> Vec<f32> {
        buf.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    #[test]
    fn normalize_scales_to_unit_norm() {
        let mut buf = bytes(&[3.0_f32, 0.0, 4.0]);
        assert_eq!(
            normalize_bytes_inplace::<f32>(&mut buf),
            NormalizeOutcome::Normalized
        );
        let out = floats(&buf);
        let n: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-6, "norm={n}, out={out:?}");
        // Direction preserved (dot with input ⇒ original L2 norm).
        let dot = 3.0 * out[0] + 0.0 * out[1] + 4.0 * out[2];
        assert!((dot - 5.0).abs() < 1e-5, "dot={dot}");
    }

    #[test]
    fn normalize_zero_vector_is_unchanged() {
        let mut buf = bytes(&[0.0_f32, 0.0, 0.0]);
        assert_eq!(
            normalize_bytes_inplace::<f32>(&mut buf),
            NormalizeOutcome::ZeroSkipped
        );
        assert_eq!(floats(&buf), vec![0.0_f32, 0.0, 0.0]);
    }

    #[test]
    fn normalize_already_unit_is_idempotent() {
        let unit = [1.0_f32 / 2.0_f32.sqrt(), 1.0 / 2.0_f32.sqrt()];
        let mut buf = bytes(&unit);
        assert_eq!(
            normalize_bytes_inplace::<f32>(&mut buf),
            NormalizeOutcome::Normalized
        );
        let out = floats(&buf);
        for (a, b) in unit.iter().zip(out.iter()) {
            assert!((a - b).abs() < 1e-6, "drift: {a} -> {b}");
        }
    }

    #[test]
    fn maybe_normalize_routes_only_cosine_f32() {
        let opts = VectorOptions::new(3, Metric::Cosine);
        let mut buf = bytes(&[3.0_f32, 0.0, 4.0]);
        assert_eq!(
            maybe_normalize_bytes(&opts, &mut buf),
            NormalizeOutcome::Normalized
        );
        let out = floats(&buf);
        let n: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (n - 1.0).abs() < 1e-6,
            "Cosine+F32 should normalize, norm={n}"
        );
    }

    #[test]
    fn maybe_normalize_is_noop_for_l2() {
        let opts = VectorOptions::new(3, Metric::L2);
        let input = [3.0_f32, 0.0, 4.0];
        let mut buf = bytes(&input);
        maybe_normalize_bytes(&opts, &mut buf);
        assert_eq!(
            floats(&buf),
            input.to_vec(),
            "L2 must not mutate stored rows"
        );
    }

    #[test]
    fn maybe_normalize_is_noop_for_dot() {
        let opts = VectorOptions::new(3, Metric::Dot);
        let input = [3.0_f32, 0.0, 4.0];
        let mut buf = bytes(&input);
        maybe_normalize_bytes(&opts, &mut buf);
        assert_eq!(
            floats(&buf),
            input.to_vec(),
            "Dot must not mutate stored rows"
        );
    }

    #[test]
    fn wide_accumulation_single_square() {
        // 1e20² = 1e40 overflows f32 (max ~3.4e38); the old narrow kernel
        // returned inf and the guard left the row raw.
        let mut buf = bytes(&[1e20_f32, 1.0]);
        let n2 = norm_squared_bytes_wide::<f32>(&buf);
        assert!(n2.is_finite(), "n2={n2}");
        assert!((n2 - 1e40).abs() / 1e40 < 1e-3, "n2={n2}");
        assert_eq!(
            normalize_bytes_inplace::<f32>(&mut buf),
            NormalizeOutcome::Normalized
        );
        let out = floats(&buf);
        let n: f32 = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-3, "norm={n}, out={out:?}");
        // Direction preserved: dominated by the first component.
        assert!((out[0] - 1.0).abs() < 1e-3, "out={out:?}");
        assert!(out[1] >= 0.0, "out={out:?}");
    }

    #[test]
    fn wide_accumulation_sum_across_dims() {
        // Each square (2.5e35) is a finite f32, but 1536 of them sum to
        // ~3.8e38 > f32::MAX — the old fold overflowed across dimensions.
        let v = vec![5e17_f32; 1536];
        let mut buf = bytes(&v);
        assert!(norm_squared_bytes_wide::<f32>(&buf).is_finite());
        assert_eq!(
            normalize_bytes_inplace::<f32>(&mut buf),
            NormalizeOutcome::Normalized
        );
        let out = floats(&buf);
        let n: f32 = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-3, "norm={n}");
    }

    #[test]
    fn normalize_extreme_norm_exceeding_f32_max() {
        // Norm ≈ 5.2e38 exceeds f32::MAX: the f64 inv multiply is load-
        // bearing all the way to the final narrowing.
        let mut buf = bytes(&[3e38_f32, 3e38, 3e38]);
        assert_eq!(
            normalize_bytes_inplace::<f32>(&mut buf),
            NormalizeOutcome::Normalized
        );
        let out = floats(&buf);
        let n: f32 = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-3, "norm={n}");
        let expected = 1.0 / 3.0_f32.sqrt();
        for v in &out {
            assert!((v - expected).abs() < 1e-3, "out={out:?}");
        }
    }

    #[test]
    fn normalize_classifies_nan_as_non_finite() {
        let original = bytes(&[1.0_f32, f32::NAN, 2.0]);
        let mut buf = original.clone();
        assert_eq!(
            normalize_bytes_inplace::<f32>(&mut buf),
            NormalizeOutcome::NonFinite
        );
        assert_eq!(buf, original, "row must be left byte-identical");
    }

    #[test]
    fn norm_squared_consistency() {
        // The wide-backed wrappers must agree with plain f32 arithmetic
        // on ordinary data.
        let vectors: Vec<Vec<f32>> = vec![
            vec![3.0, 4.0],
            vec![0.1; 33],
            (0..40).map(|i| (i as f32).sin()).collect(),
            vec![-2.5, 7.25, 0.0, 1e-3],
        ];
        for v in vectors {
            let expected: f32 = v.iter().map(|x| x * x).sum();
            let typed = norm_squared(&v);
            let from_bytes = norm_squared_bytes::<f32>(&bytes(&v));
            for got in [typed, from_bytes] {
                assert!(
                    (got - expected).abs() <= expected.abs() * 1e-6,
                    "got={got}, expected={expected}, v={v:?}"
                );
            }
        }
    }

    /// Normalizing a decoded row leaves exactly the values of normalizing its bytes and decoding
    /// them, including the zero and non-finite rows left as they are.
    #[test]
    fn normalize_f32_matches_normalized_bytes() {
        let mut rng = crate::vector::test_support::Lcg(11);
        let mut rows: Vec<Vec<f32>> = (1..40).map(|dim| rng.vector(dim, 1e3)).collect();
        rows.push(vec![0.0; 9]);
        rows.push(vec![1.0, f32::INFINITY, 2.0]);
        rows.push(vec![f32::MAX; 4]);
        rows.push(vec![1e-30; 17]);
        for row in rows {
            let mut bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            let from_bytes = normalize_bytes_inplace::<f32>(&mut bytes);
            let mut values = row.clone();
            let from_values = normalize_f32_inplace(&mut values);
            assert_eq!(from_values, from_bytes, "{row:?}");
            let decoded: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            let values: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
            assert_eq!(values, decoded, "{row:?}");
        }
    }
}
