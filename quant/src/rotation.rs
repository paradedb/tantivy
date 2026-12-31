//! Seeded, format-stable, block-diagonal randomized Hadamard rotation.

#[cfg(debug_assertions)]
use std::cell::Cell;

use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

const ROUNDS: usize = 3;

/// Rows [`Rotation::apply_rows`] takes at a time: the floats of a 128-bit register.
const SIDE_BY_SIDE: usize = 4;

/// Length of the scratch [`Rotation::apply_rows`] grows to for rows of `d` coordinates: a group
/// of rows twice, the one a round gathers from and the one it writes.
pub(crate) const fn rows_scratch_len(d: usize) -> usize {
    2 * SIDE_BY_SIDE * d
}

/// The IEEE-754 binary32 sign bit; XORing it into a float's bits negates the float.
const SIGN_BIT: u32 = 1 << 31;

#[cfg(debug_assertions)]
thread_local! {
    static APPLY_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[derive(Clone, Debug)]
struct Round {
    /// One XOR mask per coordinate: `SIGN_BIT` to negate it, zero to keep it.
    signs: Vec<u32>,
    /// `signs` in gather order, `perm_signs[t] = signs[perm[t]]`, so the forward round flips each
    /// sign while it gathers.
    perm_signs: Vec<u32>,
    perm: Vec<u32>,
    inv_perm: Vec<u32>,
}

#[derive(Clone, Debug)]
/// A seeded orthogonal transform.
pub struct Rotation {
    d: usize,
    rounds: Vec<Round>,
    blocks: Vec<usize>,
}

impl Rotation {
    /// Creates a rotation for `d` coordinates.
    ///
    /// # Panics
    ///
    /// Panics when `d` is zero or exceeds `u32::MAX`.
    pub fn new(d: usize, seed: u64) -> Self {
        assert!(d > 0);
        assert!(u32::try_from(d).is_ok());
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut rounds = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let signs = sign_masks(&mut rng, d);
            let mut perm: Vec<u32> = (0..d as u32).collect();
            for i in (1..d).rev() {
                let j = uniform_below(&mut rng, (i + 1) as u32) as usize;
                perm.swap(i, j);
            }
            let mut inv_perm = vec![0; d];
            for (i, &source) in perm.iter().enumerate() {
                inv_perm[source as usize] = i as u32;
            }
            // The gathers index without bounds checks, so both tables must be permutations of 0..d.
            assert!(
                inv_perm
                    .iter()
                    .enumerate()
                    .all(|(i, &position)| perm[position as usize] as usize == i),
                "rotation permutation is not a bijection"
            );
            let perm_signs = perm.iter().map(|&source| signs[source as usize]).collect();
            rounds.push(Round {
                signs,
                perm_signs,
                perm,
                inv_perm,
            });
        }
        Self {
            d,
            rounds,
            blocks: blocks(d),
        }
    }

    /// Applies the rotation in place.
    ///
    /// # Panics
    ///
    /// Panics when `x` does not match the rotation dimension.
    pub fn apply(&self, x: &mut [f32]) {
        let mut scratch = vec![0.0; self.d];
        self.apply_with_scratch(x, &mut scratch);
    }

    /// Applies the rotation with caller-owned scratch storage.
    ///
    /// # Panics
    ///
    /// Panics when either slice does not match the rotation dimension.
    pub fn apply_with_scratch(&self, x: &mut [f32], scratch: &mut [f32]) {
        assert_eq!(x.len(), self.d);
        assert_eq!(scratch.len(), self.d);
        #[cfg(debug_assertions)]
        APPLY_COUNT.with(|count| count.set(count.get() + 1));
        // Each round gathers into the other buffer and transforms it there, so the result is copied
        // into `x` at most once, after an odd round count leaves it in `scratch`. Negating then
        // permuting equals permuting with the signs in gather order.
        let (mut source, mut target): (&mut [f32], &mut [f32]) = (x, scratch);
        for round in &self.rounds {
            // SAFETY: `Rotation::new` asserts `perm` is a permutation of `0..d`, `perm_signs` has
            // one entry per coordinate, and both buffers have length `d`, asserted above.
            unsafe { gather_signed(source, &round.perm, &round.perm_signs, target) };
            block_hadamard(target, &self.blocks);
            std::mem::swap(&mut source, &mut target);
        }
        if self.rounds.len() % 2 == 1 {
            target.copy_from_slice(source);
        }
    }

    /// Applies the rotation to each row of `rows`, to the bit as [`Self::apply_with_scratch`] does
    /// to the row alone. Grows `scratch` to what it needs.
    ///
    /// # Panics
    ///
    /// Panics when `rows` is not a whole number of rows of the rotation dimension.
    pub fn apply_rows(&self, rows: &mut [f32], scratch: &mut Vec<f32>) {
        assert_eq!(rows.len() % self.d, 0);
        scratch.resize(scratch.len().max(rows_scratch_len(self.d)), 0.0);
        for group in rows.chunks_mut(SIDE_BY_SIDE * self.d) {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if group.len() == SIDE_BY_SIDE * self.d {
                self.apply_side_by_side(group, scratch);
                continue;
            }
            // Fewer rows would leave lanes idle, and cost more together than one after another.
            for row in group.chunks_exact_mut(self.d) {
                self.apply_with_scratch(row, &mut scratch[..self.d]);
            }
        }
    }

    /// Applies the rotation to the [`SIDE_BY_SIDE`] rows of `rows`, held with the same coordinate
    /// of every row in one register: a gather moves a register for each index it loads, and a
    /// butterfly transforms every row.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn apply_side_by_side(&self, rows: &mut [f32], scratch: &mut [f32]) {
        let held = SIDE_BY_SIDE * self.d;
        let (mut source, mut target) = scratch[..2 * held].split_at_mut(held);
        #[cfg(debug_assertions)]
        APPLY_COUNT.with(|count| count.set(count.get() + rows.len() / self.d));
        // SAFETY: this function only compiles when NEON is enabled for the whole build.
        unsafe { neon::interleave(rows, self.d, source) };
        for round in &self.rounds {
            // SAFETY: NEON is enabled as above. `Rotation::new` asserts `perm` is a permutation of
            // `0..d`, `perm_signs` has one entry per coordinate, and both buffers hold
            // `SIDE_BY_SIDE` values per coordinate.
            unsafe {
                neon::gather_signed_side_by_side(source, &round.perm, &round.perm_signs, target)
            };
            let mut offset = 0;
            for &block_len in &self.blocks {
                let block = offset * SIDE_BY_SIDE..(offset + block_len) * SIDE_BY_SIDE;
                // SAFETY: NEON is enabled as above.
                unsafe { neon::hadamard_side_by_side(&mut target[block]) };
                offset += block_len;
            }
            std::mem::swap(&mut source, &mut target);
        }
        // SAFETY: NEON is enabled as above.
        unsafe { neon::deinterleave(source, self.d, rows) };
    }

    /// Applies the inverse rotation in place.
    ///
    /// # Panics
    ///
    /// Panics when `x` does not match the rotation dimension.
    pub fn apply_inverse(&self, x: &mut [f32]) {
        let mut scratch = vec![0.0; self.d];
        self.apply_inverse_with_scratch(x, &mut scratch);
    }

    /// Applies the inverse rotation with caller-owned scratch storage.
    ///
    /// # Panics
    ///
    /// Panics when either slice does not match the rotation dimension.
    pub fn apply_inverse_with_scratch(&self, x: &mut [f32], scratch: &mut [f32]) {
        assert_eq!(x.len(), self.d);
        assert_eq!(scratch.len(), self.d);
        for round in self.rounds.iter().rev() {
            block_hadamard(x, &self.blocks);
            // Permuting back then negating flips each gathered coordinate by its own sign.
            for ((target, &source), &sign) in
                scratch.iter_mut().zip(&round.inv_perm).zip(&round.signs)
            {
                // SAFETY: `Rotation::new` asserts `inv_perm` is a permutation of `0..d`, and
                // `x.len() == d` is asserted above.
                let value = unsafe { *x.get_unchecked(source as usize) };
                *target = f32::from_bits(value.to_bits() ^ sign);
            }
            x.copy_from_slice(scratch);
        }
    }
}

/// Reset the current thread's debug-only `Rotation::apply` counter.
#[cfg(debug_assertions)]
pub fn debug_reset_apply_count() {
    APPLY_COUNT.with(|count| count.set(0));
}

/// Read the current thread's debug-only `Rotation::apply` counter.
#[cfg(debug_assertions)]
pub fn debug_apply_count() -> usize {
    APPLY_COUNT.with(Cell::get)
}

/// One named Hadamard kernel, for benchmarks that time a kernel the dispatcher would not pick on
/// this CPU.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HadamardKernel {
    /// The portable reference transform.
    Portable,
    /// The x86 AVX2 kernel.
    Avx2,
    /// The x86 AVX-512 kernel.
    Avx512,
    /// The aarch64 NEON kernel.
    Neon,
}

impl HadamardKernel {
    /// Every kernel, in report order.
    pub const ALL: [Self; 4] = [Self::Portable, Self::Avx2, Self::Avx512, Self::Neon];

    /// Name for benchmark ids.
    pub fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
        }
    }

    /// Whether this build and CPU can run the kernel.
    pub fn is_available(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => std::arch::is_x86_feature_detected!("avx512f"),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Self::Neon => true,
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// Transforms every block of `x`'s power-of-two decomposition with this kernel, and blocks
    /// shorter than the kernel accepts with the portable transform.
    ///
    /// # Panics
    ///
    /// Panics when the kernel is not available.
    pub fn block_hadamard(self, x: &mut [f32]) {
        assert!(self.is_available(), "{self:?} is unavailable on this CPU");
        let mut rest = x;
        while !rest.is_empty() {
            let block_len = 1usize << (usize::BITS - 1 - rest.len().leading_zeros());
            let (block, tail) = rest.split_at_mut(block_len);
            match self {
                #[cfg(target_arch = "x86_64")]
                Self::Avx2 if block_len >= x86::AVX2_MIN_LEN => {
                    // SAFETY: `is_available` checked that the CPU has avx2.
                    unsafe { x86::hadamard_avx2(block) }
                }
                #[cfg(target_arch = "x86_64")]
                Self::Avx512 if block_len >= x86::MIN_LEN => {
                    // SAFETY: `is_available` checked that the CPU has avx512f.
                    unsafe { x86::hadamard_avx512(block) }
                }
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                Self::Neon if block_len >= neon::MIN_LEN => {
                    // SAFETY: this arm only compiles when NEON is enabled for the whole build.
                    unsafe { neon::hadamard(block) }
                }
                _ => hadamard_portable(block),
            }
            rest = tail;
        }
    }
}

fn blocks(mut d: usize) -> Vec<usize> {
    let mut result = Vec::new();
    while d != 0 {
        let block = 1usize << (usize::BITS - 1 - d.leading_zeros());
        result.push(block);
        d -= block;
    }
    result
}

/// Unbiased uniform in `[0, n)` from the stable raw ChaCha stream.
fn uniform_below(rng: &mut ChaCha8Rng, n: u32) -> u32 {
    debug_assert!(n > 0);
    let zone = (u32::MAX / n) * n;
    loop {
        let x = rng.next_u32();
        if x < zone {
            return x % n;
        }
    }
}

/// Draws one sign bit per coordinate and expands each into an XOR mask.
///
/// The stream is consumed in whole `u64` words, bit `i % 64` of word `i / 64` deciding
/// coordinate `i`, so the stored codes do not depend on the in-memory mask layout.
fn sign_masks(rng: &mut ChaCha8Rng, d: usize) -> Vec<u32> {
    let mut masks = Vec::with_capacity(d);
    for _ in 0..d.div_ceil(64) {
        let word = rng.next_u64();
        let remaining = d - masks.len();
        masks.extend((0..remaining.min(64)).map(|bit| {
            if word & (1_u64 << bit) != 0 {
                SIGN_BIT
            } else {
                0
            }
        }));
    }
    masks
}

/// Writes `target[t] = source[perm[t]]` with `signs[t]` XORed into its bits, on the widest gather
/// the CPU has.
///
/// # Safety
///
/// `perm`, `signs` and `target` have equal length, and every entry of `perm` is below
/// `source.len()`.
unsafe fn gather_signed(source: &[f32], perm: &[u32], signs: &[u32], target: &mut [f32]) {
    debug_assert!(perm.len() == target.len() && signs.len() == target.len());
    // The x86 gathers read each index as a signed 32-bit offset.
    #[cfg(target_arch = "x86_64")]
    if i32::try_from(source.len()).is_ok() {
        match crate::cpu::tier() {
            crate::cpu::Tier::Avx512 => {
                // SAFETY: the tier is only reported when the CPU has avx512f; the caller upholds
                // the length and index contract, and every index fits in an i32.
                unsafe { x86::gather_signed_avx512(source, perm, signs, target) };
                return;
            }
            crate::cpu::Tier::Avx2 => {
                // SAFETY: the tier is only reported when the CPU has avx2; the caller upholds the
                // length and index contract, and every index fits in an i32.
                unsafe { x86::gather_signed_avx2(source, perm, signs, target) };
                return;
            }
            _ => {}
        }
    }
    // SAFETY: the caller upholds the length and index contract.
    unsafe { gather_signed_portable(source, perm, signs, target) };
}

/// Portable gather, and the reference the x86 gathers match bit for bit.
///
/// # Safety
///
/// `perm`, `signs` and `target` have equal length, and every entry of `perm` is below
/// `source.len()`.
unsafe fn gather_signed_portable(source: &[f32], perm: &[u32], signs: &[u32], target: &mut [f32]) {
    for ((target, &index), &sign) in target.iter_mut().zip(perm).zip(signs) {
        // SAFETY: the caller guarantees `index < source.len()`.
        let value = unsafe { *source.get_unchecked(index as usize) };
        *target = f32::from_bits(value.to_bits() ^ sign);
    }
}

fn block_hadamard(x: &mut [f32], blocks: &[usize]) {
    let mut offset = 0;
    for &block_len in blocks {
        hadamard(&mut x[offset..offset + block_len]);
        offset += block_len;
    }
}

/// Normalized Hadamard transform of one power-of-two block, on the widest kernel the CPU has.
fn hadamard(x: &mut [f32]) {
    debug_assert!(x.len().is_power_of_two());
    #[cfg(target_arch = "x86_64")]
    match crate::cpu::tier() {
        crate::cpu::Tier::Avx512 if x.len() >= x86::MIN_LEN => {
            // SAFETY: the tier is only reported when the CPU has avx512f.
            unsafe { x86::hadamard_avx512(x) };
            return;
        }
        crate::cpu::Tier::Avx2 if x.len() >= x86::AVX2_MIN_LEN => {
            // SAFETY: the tier is only reported when the CPU has avx2.
            unsafe { x86::hadamard_avx2(x) };
            return;
        }
        _ => {}
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if x.len() >= neon::MIN_LEN {
        // SAFETY: this branch only compiles when NEON is enabled for the whole build.
        unsafe { neon::hadamard(x) };
        return;
    }
    hadamard_portable(x);
}

/// Portable transform, and the reference every SIMD kernel must match bit-for-bit: one butterfly
/// level per pass in ascending width, then one normalization multiply.
fn hadamard_portable(x: &mut [f32]) {
    debug_assert!(x.len().is_power_of_two());
    let mut width = 1;
    while width < x.len() {
        for chunk in x.chunks_exact_mut(width * 2) {
            let (left, right) = chunk.split_at_mut(width);
            for (a, b) in left.iter_mut().zip(right) {
                let left_value = *a;
                let right_value = *b;
                *a = left_value + right_value;
                *b = left_value - right_value;
            }
        }
        width *= 2;
    }
    let normalization = 1.0 / (x.len() as f32).sqrt();
    for value in x {
        *value *= normalization;
    }
}

/// Runtime-dispatched x86 Hadamard kernels.
///
/// Every coordinate goes through the same additions, subtractions and final multiply, in the same
/// level order, as [`hadamard_portable`], so the output is bit-identical and the stored codes do
/// not depend on the CPU.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::{
        __m256, __m512, _mm256_add_ps, _mm256_blend_ps, _mm256_i32gather_ps, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_mul_ps, _mm256_permute2f128_ps, _mm256_permute_ps,
        _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm256_xor_ps, _mm512_add_ps,
        _mm512_castps_si512, _mm512_castsi512_ps, _mm512_i32gather_ps, _mm512_loadu_ps,
        _mm512_loadu_si512, _mm512_mask_sub_ps, _mm512_mul_ps, _mm512_permute_ps, _mm512_set1_ps,
        _mm512_shuffle_f32x4, _mm512_storeu_ps, _mm512_sub_ps, _mm512_xor_si512,
    };

    /// Sixteen-lane signed gather: `target[t] = source[perm[t]]` with `signs[t]` XORed into its
    /// bits, and the tail shorter than a register through the portable gather.
    ///
    /// # Safety
    ///
    /// The CPU must have AVX-512 F. `perm`, `signs` and `target` have equal length, and every
    /// entry of `perm` is below `source.len()`, which fits in an i32.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn gather_signed_avx512(
        source: &[f32],
        perm: &[u32],
        signs: &[u32],
        target: &mut [f32],
    ) {
        let whole = target.len() - target.len() % LANES;
        for t in (0..whole).step_by(LANES) {
            // SAFETY: `t + LANES <= whole <= target.len()`, and `perm` and `signs` are as long as
            // `target`, so every load and the store stay in bounds. Each index in `perm` is below
            // `source.len()` (`Rotation::new` asserts `perm` is a permutation of `0..d`) and fits
            // in an i32, so every gathered lane reads inside `source`.
            unsafe {
                let index = _mm512_loadu_si512(perm.as_ptr().add(t).cast());
                let sign = _mm512_loadu_si512(signs.as_ptr().add(t).cast());
                let value = _mm512_i32gather_ps::<4>(index, source.as_ptr());
                let flipped =
                    _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(value), sign));
                _mm512_storeu_ps(target.as_mut_ptr().add(t), flipped);
            }
        }
        // SAFETY: the tails of `perm`, `signs` and `target` have equal length and the same indices.
        unsafe {
            super::gather_signed_portable(
                source,
                &perm[whole..],
                &signs[whole..],
                &mut target[whole..],
            )
        };
    }

    /// Eight-lane signed gather with the contract of [`gather_signed_avx512`].
    ///
    /// # Safety
    ///
    /// The CPU must have AVX2. `perm`, `signs` and `target` have equal length, and every entry of
    /// `perm` is below `source.len()`, which fits in an i32.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gather_signed_avx2(
        source: &[f32],
        perm: &[u32],
        signs: &[u32],
        target: &mut [f32],
    ) {
        let whole = target.len() - target.len() % AVX2_LANES;
        for t in (0..whole).step_by(AVX2_LANES) {
            // SAFETY: `t + AVX2_LANES <= whole <= target.len()`, and `perm` and `signs` are as long
            // as `target`, so every load and the store stay in bounds. Each index in `perm` is
            // below `source.len()` (`Rotation::new` asserts `perm` is a permutation of
            // `0..d`) and fits in an i32, so every gathered lane reads inside `source`.
            unsafe {
                let index = _mm256_loadu_si256(perm.as_ptr().add(t).cast());
                let sign = _mm256_loadu_ps(signs.as_ptr().add(t).cast());
                let value = _mm256_i32gather_ps::<4>(source.as_ptr(), index);
                _mm256_storeu_ps(target.as_mut_ptr().add(t), _mm256_xor_ps(value, sign));
            }
        }
        // SAFETY: the tails of `perm`, `signs` and `target` have equal length and the same indices.
        unsafe {
            super::gather_signed_portable(
                source,
                &perm[whole..],
                &signs[whole..],
                &mut target[whole..],
            )
        };
    }

    /// Floats per 512-bit register.
    const LANES: usize = 16;

    /// Shortest block the kernel accepts.
    pub(super) const MIN_LEN: usize = LANES;

    /// # Safety
    ///
    /// The CPU must have AVX-512 F.
    ///
    /// # Panics
    ///
    /// Panics unless `x.len()` is a power of two of at least `MIN_LEN`.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn hadamard_avx512(x: &mut [f32]) {
        assert!(x.len().is_power_of_two() && x.len() >= MIN_LEN);
        let len = x.len();
        let normalization = _mm512_set1_ps(1.0 / (len as f32).sqrt());
        let base = x.as_mut_ptr();

        // Widths 1, 2, 4 and 8 pair lanes of the same register.
        for i in (0..len).step_by(LANES) {
            // SAFETY: `len` is a multiple of `LANES`, so `i + LANES <= len`.
            unsafe {
                let lanes = base.add(i);
                _mm512_storeu_ps(lanes, lane_levels(_mm512_loadu_ps(lanes)));
            }
        }

        // Wider levels pair whole registers, two levels per pass while two remain.
        let mut width = LANES;
        while width * 2 < len {
            for chunk in (0..len).step_by(width * 4) {
                for i in (chunk..chunk + width).step_by(LANES) {
                    // SAFETY: `width` is a multiple of `LANES` and `chunk + 4 * width <= len`, so
                    // all four registers lie inside the slice and do not overlap.
                    unsafe {
                        let a = _mm512_loadu_ps(base.add(i));
                        let b = _mm512_loadu_ps(base.add(i + width));
                        let c = _mm512_loadu_ps(base.add(i + 2 * width));
                        let d = _mm512_loadu_ps(base.add(i + 3 * width));
                        let (ab_sum, ab_diff) = (_mm512_add_ps(a, b), _mm512_sub_ps(a, b));
                        let (cd_sum, cd_diff) = (_mm512_add_ps(c, d), _mm512_sub_ps(c, d));
                        _mm512_storeu_ps(base.add(i), _mm512_add_ps(ab_sum, cd_sum));
                        _mm512_storeu_ps(base.add(i + width), _mm512_add_ps(ab_diff, cd_diff));
                        _mm512_storeu_ps(base.add(i + 2 * width), _mm512_sub_ps(ab_sum, cd_sum));
                        _mm512_storeu_ps(base.add(i + 3 * width), _mm512_sub_ps(ab_diff, cd_diff));
                    }
                }
            }
            width *= 4;
        }
        if width < len {
            debug_assert_eq!(width * 2, len);
            for i in (0..width).step_by(LANES) {
                // SAFETY: `i + LANES <= width` and `2 * width == len`.
                unsafe {
                    let a = _mm512_loadu_ps(base.add(i));
                    let b = _mm512_loadu_ps(base.add(i + width));
                    _mm512_storeu_ps(base.add(i), _mm512_add_ps(a, b));
                    _mm512_storeu_ps(base.add(i + width), _mm512_sub_ps(a, b));
                }
            }
        }

        for i in (0..len).step_by(LANES) {
            // SAFETY: `len` is a multiple of `LANES`, so `i + LANES <= len`.
            unsafe {
                let lanes = base.add(i);
                _mm512_storeu_ps(lanes, _mm512_mul_ps(_mm512_loadu_ps(lanes), normalization));
            }
        }
    }

    /// Runs the width 1, 2, 4 and 8 butterfly levels inside one register.
    ///
    /// Each level swaps the two halves of every pair, adds to get `left + right` in the lower
    /// half, and overwrites the upper half with `left - right`.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn lane_levels(v: __m512) -> __m512 {
        let swapped = _mm512_permute_ps::<0b10_11_00_01>(v);
        let v = _mm512_mask_sub_ps(_mm512_add_ps(v, swapped), 0xAAAA, swapped, v);
        let swapped = _mm512_permute_ps::<0b01_00_11_10>(v);
        let v = _mm512_mask_sub_ps(_mm512_add_ps(v, swapped), 0xCCCC, swapped, v);
        let swapped = _mm512_shuffle_f32x4::<0b10_11_00_01>(v, v);
        let v = _mm512_mask_sub_ps(_mm512_add_ps(v, swapped), 0xF0F0, swapped, v);
        let swapped = _mm512_shuffle_f32x4::<0b01_00_11_10>(v, v);
        _mm512_mask_sub_ps(_mm512_add_ps(v, swapped), 0xFF00, swapped, v)
    }

    /// Floats per 256-bit register.
    const AVX2_LANES: usize = 8;

    /// Shortest block the AVX2 kernel accepts.
    pub(super) const AVX2_MIN_LEN: usize = AVX2_LANES;

    /// # Safety
    ///
    /// The CPU must have AVX2.
    ///
    /// # Panics
    ///
    /// Panics unless `x.len()` is a power of two of at least `AVX2_MIN_LEN`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn hadamard_avx2(x: &mut [f32]) {
        assert!(x.len().is_power_of_two() && x.len() >= AVX2_MIN_LEN);
        let len = x.len();
        let normalization = _mm256_set1_ps(1.0 / (len as f32).sqrt());
        let base = x.as_mut_ptr();

        // Widths 1, 2 and 4 pair lanes of the same register.
        for i in (0..len).step_by(AVX2_LANES) {
            // SAFETY: `len` is a multiple of `AVX2_LANES`, so `i + AVX2_LANES <= len`.
            unsafe {
                let lanes = base.add(i);
                _mm256_storeu_ps(lanes, lane_levels_avx2(_mm256_loadu_ps(lanes)));
            }
        }

        // Wider levels pair whole registers, two levels per pass while two remain.
        let mut width = AVX2_LANES;
        while width * 2 < len {
            for chunk in (0..len).step_by(width * 4) {
                for i in (chunk..chunk + width).step_by(AVX2_LANES) {
                    // SAFETY: `width` is a multiple of `AVX2_LANES` and `chunk + 4 * width <= len`,
                    // so all four registers lie inside the slice and do not overlap.
                    unsafe {
                        let a = _mm256_loadu_ps(base.add(i));
                        let b = _mm256_loadu_ps(base.add(i + width));
                        let c = _mm256_loadu_ps(base.add(i + 2 * width));
                        let d = _mm256_loadu_ps(base.add(i + 3 * width));
                        let (ab_sum, ab_diff) = (_mm256_add_ps(a, b), _mm256_sub_ps(a, b));
                        let (cd_sum, cd_diff) = (_mm256_add_ps(c, d), _mm256_sub_ps(c, d));
                        _mm256_storeu_ps(base.add(i), _mm256_add_ps(ab_sum, cd_sum));
                        _mm256_storeu_ps(base.add(i + width), _mm256_add_ps(ab_diff, cd_diff));
                        _mm256_storeu_ps(base.add(i + 2 * width), _mm256_sub_ps(ab_sum, cd_sum));
                        _mm256_storeu_ps(base.add(i + 3 * width), _mm256_sub_ps(ab_diff, cd_diff));
                    }
                }
            }
            width *= 4;
        }
        if width < len {
            debug_assert_eq!(width * 2, len);
            for i in (0..width).step_by(AVX2_LANES) {
                // SAFETY: `i + AVX2_LANES <= width` and `2 * width == len`.
                unsafe {
                    let a = _mm256_loadu_ps(base.add(i));
                    let b = _mm256_loadu_ps(base.add(i + width));
                    _mm256_storeu_ps(base.add(i), _mm256_add_ps(a, b));
                    _mm256_storeu_ps(base.add(i + width), _mm256_sub_ps(a, b));
                }
            }
        }

        for i in (0..len).step_by(AVX2_LANES) {
            // SAFETY: `len` is a multiple of `AVX2_LANES`, so `i + AVX2_LANES <= len`.
            unsafe {
                let lanes = base.add(i);
                _mm256_storeu_ps(lanes, _mm256_mul_ps(_mm256_loadu_ps(lanes), normalization));
            }
        }
    }

    /// Runs the width 1, 2 and 4 butterfly levels inside one register.
    ///
    /// Each level swaps the two halves of every pair, adds to get `left + right`, and blends
    /// `left - right` into the upper half of the pair.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lane_levels_avx2(v: __m256) -> __m256 {
        let swapped = _mm256_permute_ps::<0b10_11_00_01>(v);
        let v =
            _mm256_blend_ps::<0b1010_1010>(_mm256_add_ps(v, swapped), _mm256_sub_ps(swapped, v));
        let swapped = _mm256_permute_ps::<0b01_00_11_10>(v);
        let v =
            _mm256_blend_ps::<0b1100_1100>(_mm256_add_ps(v, swapped), _mm256_sub_ps(swapped, v));
        let swapped = _mm256_permute2f128_ps::<0x01>(v, v);
        _mm256_blend_ps::<0b1111_0000>(_mm256_add_ps(v, swapped), _mm256_sub_ps(swapped, v))
    }
}

/// NEON Hadamard kernel, bit-identical to [`hadamard_portable`].
///
/// The levels run in the portable order. Inside a register a butterfly is computed as
/// `[right, left] + [left, -right]`, which is `left + right` and `left - right` because IEEE-754
/// subtraction is addition of the negated operand.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use std::arch::aarch64::{
        float32x4_t, float32x4x4_t, uint32x4_t, vaddq_f32, veorq_u32, vextq_f32, vld1q_dup_u32,
        vld1q_f32, vld1q_u32, vld4q_f32, vreinterpretq_f32_u32, vreinterpretq_u32_f32, vrev64q_f32,
        vst1q_f32, vst4q_f32, vsubq_f32,
    };

    use super::SIGN_BIT;

    /// Floats per 128-bit register.
    const LANES: usize = 4;

    /// Shortest block the kernel accepts: the first pass transforms four registers at a time.
    pub(super) const MIN_LEN: usize = 4 * LANES;

    /// Sign masks selecting the `right` lanes of the width 1 and width 2 butterflies.
    const ODD_LANES: [u32; LANES] = [0, SIGN_BIT, 0, SIGN_BIT];
    const UPPER_LANES: [u32; LANES] = [0, 0, SIGN_BIT, SIGN_BIT];

    /// # Panics
    ///
    /// Panics unless `x.len()` is a power of two of at least `MIN_LEN`.
    #[target_feature(enable = "neon")]
    pub(super) fn hadamard(x: &mut [f32]) {
        assert!(x.len().is_power_of_two() && x.len() >= MIN_LEN);
        let len = x.len();
        let base = x.as_mut_ptr();
        // SAFETY: both arrays hold exactly one register of lanes.
        let (odd, upper) = unsafe {
            (
                vld1q_u32(ODD_LANES.as_ptr()),
                vld1q_u32(UPPER_LANES.as_ptr()),
            )
        };

        // Widths 1 and 2 pair lanes of the same register; widths 4 and 8 pair the four registers
        // of one 16-float group.
        for i in (0..len).step_by(MIN_LEN) {
            // SAFETY: `len` is a multiple of `MIN_LEN`, so `i + 4 * LANES <= len`.
            unsafe {
                let group = base.add(i);
                let [a, b, c, d] = two_levels(
                    lane_levels(vld1q_f32(group), odd, upper),
                    lane_levels(vld1q_f32(group.add(LANES)), odd, upper),
                    lane_levels(vld1q_f32(group.add(2 * LANES)), odd, upper),
                    lane_levels(vld1q_f32(group.add(3 * LANES)), odd, upper),
                );
                vst1q_f32(group, a);
                vst1q_f32(group.add(LANES), b);
                vst1q_f32(group.add(2 * LANES), c);
                vst1q_f32(group.add(3 * LANES), d);
            }
        }

        wide_levels(x, MIN_LEN);
        scale(x, 1.0 / (len as f32).sqrt());
    }

    /// [`hadamard`] of `LANES` blocks of one power-of-two length, coordinate `i` of block `b` at
    /// `x[i * LANES + b]`.
    ///
    /// # Panics
    ///
    /// Panics unless `x.len()` is `LANES` times a power of two.
    #[target_feature(enable = "neon")]
    pub(super) fn hadamard_side_by_side(x: &mut [f32]) {
        assert!(x.len().is_power_of_two() && x.len() >= LANES);
        let block_len = x.len() / LANES;
        // Coordinates a width apart are registers `LANES` times as many floats apart.
        wide_levels(x, LANES);
        scale(x, 1.0 / (block_len as f32).sqrt());
    }

    /// Runs the butterfly levels that pair whole registers, from the one whose pairs are `width`
    /// floats apart: three levels per pass while three remain, then the last one or two.
    ///
    /// # Panics
    ///
    /// Panics unless `x.len()` and `width` are powers of two of at least `LANES`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn wide_levels(x: &mut [f32], mut width: usize) {
        let len = x.len();
        assert!(len.is_power_of_two() && width.is_power_of_two() && width >= LANES);
        let base = x.as_mut_ptr();
        while width * 4 < len {
            for chunk in (0..len).step_by(width * 8) {
                for i in (chunk..chunk + width).step_by(LANES) {
                    // SAFETY: `width` is a multiple of `LANES` and `chunk + 8 * width <= len`, both
                    // being powers of two with `8 * width <= len`, so all eight registers lie
                    // inside the slice and do not overlap.
                    unsafe {
                        let at = |pair: usize| vld1q_f32(base.add(i + pair * width));
                        let low = two_levels(at(0), at(1), at(2), at(3));
                        let high = two_levels(at(4), at(5), at(6), at(7));
                        for (pair, (low, high)) in low.into_iter().zip(high).enumerate() {
                            vst1q_f32(base.add(i + pair * width), vaddq_f32(low, high));
                            vst1q_f32(base.add(i + (pair + 4) * width), vsubq_f32(low, high));
                        }
                    }
                }
            }
            width *= 8;
        }
        if width * 2 < len {
            debug_assert_eq!(width * 4, len);
            for chunk in (0..len).step_by(width * 4) {
                for i in (chunk..chunk + width).step_by(LANES) {
                    // SAFETY: `width` is a multiple of `LANES` and `chunk + 4 * width <= len`, both
                    // being powers of two with `4 * width <= len`, so all four registers lie
                    // inside the slice and do not overlap.
                    unsafe {
                        let [a, b, c, d] = two_levels(
                            vld1q_f32(base.add(i)),
                            vld1q_f32(base.add(i + width)),
                            vld1q_f32(base.add(i + 2 * width)),
                            vld1q_f32(base.add(i + 3 * width)),
                        );
                        vst1q_f32(base.add(i), a);
                        vst1q_f32(base.add(i + width), b);
                        vst1q_f32(base.add(i + 2 * width), c);
                        vst1q_f32(base.add(i + 3 * width), d);
                    }
                }
            }
            width *= 4;
        }
        if width < len {
            debug_assert_eq!(width * 2, len);
            for i in (0..width).step_by(LANES) {
                // SAFETY: `i + LANES <= width` and `2 * width == len`.
                unsafe {
                    let a = vld1q_f32(base.add(i));
                    let b = vld1q_f32(base.add(i + width));
                    vst1q_f32(base.add(i), vaddq_f32(a, b));
                    vst1q_f32(base.add(i + width), vsubq_f32(a, b));
                }
            }
        }
    }

    /// Multiplies every value by `factor`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn scale(x: &mut [f32], factor: f32) {
        for value in x {
            *value *= factor;
        }
    }

    /// Writes coordinate `i` of row `b` of `rows`, of `d` coordinates each, to
    /// `out[i * LANES + b]`. The places of the rows short of `LANES` hold the first row.
    ///
    /// # Panics
    ///
    /// Panics unless `rows` holds one to `LANES` rows and `out` holds `LANES`.
    #[target_feature(enable = "neon")]
    pub(super) fn interleave(rows: &[f32], d: usize, out: &mut [f32]) {
        let count = rows.len() / d;
        assert!((1..=LANES).contains(&count) && rows.len() == count * d);
        assert_eq!(out.len(), LANES * d);
        let row = |b: usize| &rows[if b < count { b } else { 0 } * d..][..d];
        let rows = [row(0), row(1), row(2), row(3)];
        let whole = d / LANES * LANES;
        for i in (0..whole).step_by(LANES) {
            // SAFETY: `i + LANES <= d`, the length of each row, and `out` holds `LANES * d`.
            unsafe {
                let columns = float32x4x4_t(
                    vld1q_f32(rows[0].as_ptr().add(i)),
                    vld1q_f32(rows[1].as_ptr().add(i)),
                    vld1q_f32(rows[2].as_ptr().add(i)),
                    vld1q_f32(rows[3].as_ptr().add(i)),
                );
                vst4q_f32(out.as_mut_ptr().add(i * LANES), columns);
            }
        }
        for i in whole..d {
            for (b, row) in rows.iter().enumerate() {
                out[i * LANES + b] = row[i];
            }
        }
    }

    /// Takes back the rows [`interleave`] wrote to `from`, as many as `rows` holds.
    ///
    /// # Panics
    ///
    /// Panics unless `rows` holds one to `LANES` rows of `d` coordinates and `from` holds `LANES`.
    #[target_feature(enable = "neon")]
    pub(super) fn deinterleave(from: &[f32], d: usize, rows: &mut [f32]) {
        let count = rows.len() / d;
        assert!((1..=LANES).contains(&count) && rows.len() == count * d);
        assert_eq!(from.len(), LANES * d);
        let whole = d / LANES * LANES;
        for i in (0..whole).step_by(LANES) {
            // SAFETY: `i + LANES <= d` and `from` holds `LANES * d` values.
            let columns = unsafe { vld4q_f32(from.as_ptr().add(i * LANES)) };
            let columns = [columns.0, columns.1, columns.2, columns.3];
            for (b, column) in columns.into_iter().take(count).enumerate() {
                // SAFETY: `b < count` and `i + LANES <= d`, and `rows` holds `count * d` values.
                unsafe { vst1q_f32(rows.as_mut_ptr().add(b * d + i), column) };
            }
        }
        for i in whole..d {
            for b in 0..count {
                rows[b * d + i] = from[i * LANES + b];
            }
        }
    }

    /// The signed gather of `LANES` rows held as [`interleave`] writes them: coordinate `t` of
    /// each row of `target` is coordinate `perm[t]` of `source`, with `signs[t]` XORed into its
    /// bits.
    ///
    /// # Safety
    ///
    /// `source` and `target` hold `LANES` values per entry of `perm`, `signs` has as many entries,
    /// and every entry of `perm` is below their number.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn gather_signed_side_by_side(
        source: &[f32],
        perm: &[u32],
        signs: &[u32],
        target: &mut [f32],
    ) {
        debug_assert!(signs.len() == perm.len() && source.len() == LANES * perm.len());
        debug_assert!(target.len() == source.len());
        for (t, (&index, sign)) in perm.iter().zip(signs).enumerate() {
            // SAFETY: the caller guarantees `index < perm.len()` and `LANES` values per entry in
            // `source` and `target`; `t < perm.len()`.
            unsafe {
                let values = vld1q_f32(source.as_ptr().add(index as usize * LANES));
                let values = negate(values, vld1q_dup_u32(sign));
                vst1q_f32(target.as_mut_ptr().add(t * LANES), values);
            }
        }
    }

    /// Runs the width 1 and width 2 butterfly levels inside one register.
    #[inline]
    #[target_feature(enable = "neon")]
    fn lane_levels(v: float32x4_t, odd: uint32x4_t, upper: uint32x4_t) -> float32x4_t {
        let v = vaddq_f32(vrev64q_f32(v), negate(v, odd));
        vaddq_f32(vextq_f32::<2>(v, v), negate(v, upper))
    }

    /// Flips the sign of the lanes whose mask holds `SIGN_BIT`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn negate(v: float32x4_t, mask: uint32x4_t) -> float32x4_t {
        vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), mask))
    }

    /// Runs two consecutive butterfly levels over four registers spaced one width apart.
    #[inline]
    #[target_feature(enable = "neon")]
    fn two_levels(
        a: float32x4_t,
        b: float32x4_t,
        c: float32x4_t,
        d: float32x4_t,
    ) -> [float32x4_t; 4] {
        let (ab_sum, ab_diff) = (vaddq_f32(a, b), vsubq_f32(a, b));
        let (cd_sum, cd_diff) = (vaddq_f32(c, d), vsubq_f32(c, d));
        [
            vaddq_f32(ab_sum, cd_sum),
            vaddq_f32(ab_diff, cd_diff),
            vsubq_f32(ab_sum, cd_sum),
            vsubq_f32(ab_diff, cd_diff),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }

    fn input(d: usize, phase: f32) -> Vec<f32> {
        (0..d)
            .map(|i| ((i as f32 + 1.0) * 0.017 + phase).sin())
            .collect()
    }

    #[test]
    fn block_decomposition() {
        assert_eq!(blocks(768), [512, 256]);
        assert_eq!(blocks(1536), [1024, 512]);
        assert_eq!(blocks(128), [128]);
        assert_eq!(blocks(1024), [1024]);
        assert_eq!(blocks(65), [64, 1]);
        assert_eq!(blocks(100), [64, 32, 4]);
        assert_eq!(blocks(300), [256, 32, 8, 4]);
        assert_eq!(blocks(769), [512, 256, 1]);
    }

    #[test]
    fn sampler_sanity() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let mut buckets = [0_u32; 6];
        for _ in 0..60_000 {
            buckets[uniform_below(&mut rng, 6) as usize] += 1;
        }
        for count in buckets {
            assert!((9_500..=10_500).contains(&count), "{buckets:?}");
        }
    }

    #[test]
    fn hadamard_matches_naive_matrix() {
        for len in [2, 4, 8, 16] {
            let original: Vec<f32> = (0..len).map(|i| i as f32 * 0.3 - 0.7).collect();
            let normalization = 1.0 / (len as f32).sqrt();
            let expected: Vec<f32> = (0..len)
                .map(|row| {
                    original
                        .iter()
                        .enumerate()
                        .map(|(column, &value)| {
                            let sign = if (row & column).count_ones() % 2 == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            sign * value * normalization
                        })
                        .sum()
                })
                .collect();
            let mut actual = original;
            hadamard(&mut actual);
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "len={len}: {actual} != {expected}"
                );
            }
        }
    }

    /// Checks a kernel against the portable transform at every power-of-two length it accepts.
    fn assert_bit_identical_to_portable(name: &str, min_len: usize, kernel: impl Fn(&mut [f32])) {
        let mut len = min_len;
        while len <= 4096 {
            // Signed zeros, a wide dynamic range and inexact sums exercise every rounding path.
            let original: Vec<f32> = (0..len)
                .map(|i| match i % 7 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1.0e-30 * (i as f32 + 1.0),
                    3 => -3.0e20 * (i as f32).cos(),
                    _ => ((i as f32 + 1.0) * 0.731).sin(),
                })
                .collect();
            let mut expected = original.clone();
            hadamard_portable(&mut expected);
            let mut actual = original;
            kernel(&mut actual);
            for (i, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{name} len={len}, i={i}: {actual} != {expected}"
                );
            }
            len *= 2;
        }
    }

    #[test]
    fn simd_hadamard_is_bit_identical_to_portable() {
        assert_bit_identical_to_portable("dispatched", 1, hadamard);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 was just detected.
            assert_bit_identical_to_portable("avx2", x86::AVX2_MIN_LEN, |x| unsafe {
                x86::hadamard_avx2(x)
            });
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: avx512f was just detected.
            assert_bit_identical_to_portable("avx512", x86::MIN_LEN, |x| unsafe {
                x86::hadamard_avx512(x)
            });
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: this line only compiles when NEON is enabled for the whole build.
        assert_bit_identical_to_portable("neon", neon::MIN_LEN, |x| unsafe { neon::hadamard(x) });
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// One signed gather by safe indexing: `source[perm[t]]` with `signs[t]` XORed into its bits.
    fn gather_reference(source: &[f32], perm: &[u32], signs: &[u32]) -> Vec<f32> {
        perm.iter()
            .zip(signs)
            .map(|(&index, &sign)| f32::from_bits(source[index as usize].to_bits() ^ sign))
            .collect()
    }

    /// The portable gather matches the safe reference, and each x86 gather, called directly when
    /// the CPU has its feature, matches the portable gather bit for bit, NaN and -0.0 included.
    #[test]
    fn gathers_are_bit_identical_to_portable() {
        for len in [1, 7, 8, 9, 15, 16, 17, 100, 768, 1000, 1024] {
            let rotation = Rotation::new(len, 0x5eed ^ len as u64);
            let round = &rotation.rounds[0];
            let source: Vec<f32> = (0..len)
                .map(|i| match i % 5 {
                    0 => f32::NAN,
                    1 => -0.0,
                    _ => (i as f32 * 0.37).sin(),
                })
                .collect();
            let mut portable = vec![0.0; len];
            // SAFETY: `Rotation::new` builds `perm` as a permutation of `0..len`, and `perm_signs`,
            // `portable` and `perm` all have length `len`.
            unsafe {
                gather_signed_portable(&source, &round.perm, &round.perm_signs, &mut portable)
            };
            assert_eq!(
                bits(&portable),
                bits(&gather_reference(&source, &round.perm, &round.perm_signs)),
                "portable len={len}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut gathered = vec![0.0; len];
                    // SAFETY: the CPU has avx2; the slices are as for the portable gather and
                    // `len` fits in an i32.
                    unsafe {
                        x86::gather_signed_avx2(
                            &source,
                            &round.perm,
                            &round.perm_signs,
                            &mut gathered,
                        )
                    };
                    assert_eq!(bits(&gathered), bits(&portable), "avx2 len={len}");
                }
                if std::arch::is_x86_feature_detected!("avx512f") {
                    let mut gathered = vec![0.0; len];
                    // SAFETY: the CPU has avx512f; the slices are as for the portable gather and
                    // `len` fits in an i32.
                    unsafe {
                        x86::gather_signed_avx512(
                            &source,
                            &round.perm,
                            &round.perm_signs,
                            &mut gathered,
                        )
                    };
                    assert_eq!(bits(&gathered), bits(&portable), "avx512 len={len}");
                }
            }
        }
    }

    /// Rows the side-by-side kernels hold in a register.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const SIDE_BY_SIDE_ROWS: usize = 4;

    /// `rows` held as the side-by-side kernels hold them: coordinate `i` of row `b` at
    /// `i * SIDE_BY_SIDE_ROWS + b`.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn side_by_side(rows: &[Vec<f32>]) -> Vec<f32> {
        let mut held = vec![0.0; SIDE_BY_SIDE_ROWS * rows[0].len()];
        for (row, values) in rows.iter().enumerate() {
            for (at, &value) in values.iter().enumerate() {
                held[at * SIDE_BY_SIDE_ROWS + row] = value;
            }
        }
        held
    }

    /// Row `row` of rows held side by side.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    fn row_of(held: &[f32], row: usize) -> Vec<f32> {
        held.iter()
            .skip(row)
            .step_by(SIDE_BY_SIDE_ROWS)
            .copied()
            .collect()
    }

    /// Four blocks transformed side by side are each block transformed alone by the portable
    /// kernel, bit for bit, signed zeros and a wide range included, at every block length.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn hadamard_side_by_side_is_bit_identical_to_portable() {
        let mut len = 1;
        while len <= 2048 {
            let blocks: Vec<Vec<f32>> = (0..SIDE_BY_SIDE_ROWS)
                .map(|row| {
                    (0..len)
                        .map(|i| match (i + row) % 5 {
                            0 => -0.0,
                            1 => 1.0e-30 * (i as f32 + 1.0),
                            2 => -3.0e20 * (i as f32).cos(),
                            _ => ((i * 4 + row) as f32 * 0.731).sin(),
                        })
                        .collect()
                })
                .collect();
            let mut held = side_by_side(&blocks);
            // SAFETY: this line only compiles when NEON is enabled for the whole build.
            unsafe { neon::hadamard_side_by_side(&mut held) };
            for (row, block) in blocks.iter().enumerate() {
                let mut alone = block.clone();
                hadamard_portable(&mut alone);
                assert_eq!(
                    bits(&row_of(&held, row)),
                    bits(&alone),
                    "len={len}, row {row}"
                );
            }
            len *= 2;
        }
    }

    /// Four rows gathered side by side are each row gathered alone by the reference, bit for bit,
    /// NaN and -0.0 included.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn gather_signed_side_by_side_is_bit_identical_to_reference() {
        for len in [1, 7, 16, 17, 100, 768, 1024] {
            let rotation = Rotation::new(len, 0x5eed ^ len as u64);
            let round = &rotation.rounds[0];
            let rows: Vec<Vec<f32>> = (0..SIDE_BY_SIDE_ROWS)
                .map(|row| {
                    (0..len)
                        .map(|i| match (i + row) % 5 {
                            0 => f32::NAN,
                            1 => -0.0,
                            _ => ((i * 4 + row) as f32 * 0.37).sin(),
                        })
                        .collect()
                })
                .collect();
            let source = side_by_side(&rows);
            let mut target = vec![0.0; source.len()];
            // SAFETY: NEON is enabled for the whole build where this compiles. `Rotation::new`
            // builds `perm` as a permutation of `0..len` and `perm_signs` with one entry each, and
            // `source` and `target` hold `SIDE_BY_SIDE_ROWS` values per entry.
            unsafe {
                neon::gather_signed_side_by_side(
                    &source,
                    &round.perm,
                    &round.perm_signs,
                    &mut target,
                )
            };
            for (row, values) in rows.iter().enumerate() {
                assert_eq!(
                    bits(&row_of(&target, row)),
                    bits(&gather_reference(values, &round.perm, &round.perm_signs)),
                    "len={len}, row {row}"
                );
            }
        }
    }

    /// Rows rotated together are the rows each rotated alone, bit for bit, for every remainder of
    /// a group and for dimensions with a tail past the last register.
    #[test]
    fn rows_rotated_together_match_each_alone() {
        let mut scratch = Vec::new();
        for d in [1, 7, 65, 100, 768, 769, 1024] {
            let rotation = Rotation::new(d, 0xFACE ^ d as u64);
            for count in 0..=9 {
                let mut rows: Vec<f32> = (0..count)
                    .flat_map(|row| input(d, row as f32 * 0.7))
                    .collect();
                if let Some(value) = rows.get_mut(d / 2) {
                    *value = -0.0;
                }
                let mut alone = rows.clone();
                alone
                    .chunks_exact_mut(d)
                    .for_each(|row| rotation.apply(row));
                rotation.apply_rows(&mut rows, &mut scratch);
                assert_eq!(bits(&rows), bits(&alone), "d={d}, {count} rows");
            }
        }
    }

    /// `apply_with_scratch` matches gathering into scratch, copying back into `x` and transforming
    /// it every round, for the odd round count `Rotation::new` builds and for an even one, where
    /// the result never leaves `x`'s buffer pair through a final copy.
    #[test]
    fn apply_with_scratch_matches_copy_back_reference() {
        for d in [100, 768, 1024, 1536] {
            let odd = Rotation::new(d, 0xC0FFEE ^ d as u64);
            let even = Rotation {
                d,
                rounds: odd.rounds[..2].to_vec(),
                blocks: odd.blocks.clone(),
            };
            for rotation in [&odd, &even] {
                let mut expected = input(d, 0.25);
                for round in &rotation.rounds {
                    let scratch = gather_reference(&expected, &round.perm, &round.perm_signs);
                    expected.copy_from_slice(&scratch);
                    block_hadamard(&mut expected, &rotation.blocks);
                }
                let mut x = input(d, 0.25);
                let mut scratch = vec![0.0; d];
                rotation.apply_with_scratch(&mut x, &mut scratch);
                assert_eq!(
                    bits(&x),
                    bits(&expected),
                    "d={d} rounds={}",
                    rotation.rounds.len()
                );
            }
        }
    }

    #[test]
    fn preserves_norm_dot_and_round_trips() {
        for d in [65, 100, 128, 300, 768, 769, 1536] {
            let rotation = Rotation::new(d, 99);
            let original_x = input(d, 0.2);
            let original_y = input(d, 1.1);
            let mut x = original_x.clone();
            let mut y = original_y.clone();
            rotation.apply(&mut x);
            rotation.apply(&mut y);
            let norm_ratio = dot(&x, &x).sqrt() / dot(&original_x, &original_x).sqrt();
            assert!((norm_ratio - 1.0).abs() < 1e-4, "d={d}: {norm_ratio}");
            let original_dot = dot(&original_x, &original_y);
            assert!((dot(&x, &y) - original_dot).abs() / original_dot.abs().max(1.0) < 1e-4);
            rotation.apply_inverse(&mut x);
            for (&actual, &expected) in x.iter().zip(&original_x) {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "d={d}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn caller_scratch_matches_allocating_wrappers() {
        for d in [65, 100, 768, 769] {
            let rotation = Rotation::new(d, 99);
            let original = input(d, 0.73);
            let mut allocating = original.clone();
            rotation.apply(&mut allocating);

            let mut reused = original.clone();
            let mut scratch = vec![f32::NAN; d];
            rotation.apply_with_scratch(&mut reused, &mut scratch);
            assert_eq!(reused, allocating, "forward mismatch at d={d}");

            rotation.apply_inverse_with_scratch(&mut reused, &mut scratch);
            let mut expected = allocating;
            rotation.apply_inverse(&mut expected);
            assert_eq!(reused, expected, "inverse mismatch at d={d}");
        }
    }

    #[test]
    fn determinism_snapshot_and_mixing() {
        let mut x = vec![0.0; 768];
        x[0] = 1.0;
        Rotation::new(768, 42).apply(&mut x);
        let expected = [
            0.008_543_869_f32,
            0.014_860_673,
            -0.086_899_504,
            0.033_396_773,
            -0.006_631_759,
            -0.058_936_73,
            0.015_103_942,
            -0.017_101_934,
        ];
        for (&actual, &expected) in x.iter().take(8).zip(&expected) {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "snapshot actual={:?}",
                &x[..8]
            );
        }
        assert!(x.iter().copied().map(f32::abs).fold(0.0, f32::max) < 0.2);
    }

    #[test]
    fn odd_dimension_determinism_snapshot_and_mixing() {
        let mut first = vec![0.0; 100];
        first[0] = 1.0;
        Rotation::new(100, 42).apply(&mut first);
        let expected = [
            -0.241_009_7_f32,
            0.139_677_18,
            0.124_607_4,
            0.120_030_954,
            0.105_746_36,
            -0.105_746_36,
            0.091_461_78,
            -0.016_017_599,
        ];
        for (&actual, &expected) in first.iter().take(8).zip(&expected) {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "snapshot actual={:?}",
                &first[..8]
            );
        }
        let mut second = vec![0.0; 100];
        second[0] = 1.0;
        Rotation::new(100, 42).apply(&mut second);
        assert_eq!(first, second);
        assert!(
            first.iter().filter(|&&value| value != 0.0).count() >= 90,
            "insufficient mixing: {first:?}"
        );
        assert!(
            first.iter().copied().map(f32::abs).fold(0.0, f32::max) < 0.4,
            "insufficient mixing: {first:?}"
        );
    }

    #[test]
    fn odd_dimensions_mix_impulses() {
        for d in [65, 100, 300, 769] {
            let mut values = vec![0.0; d];
            values[d - 1] = 1.0;
            Rotation::new(d, 0x4d49_5849_4e47).apply(&mut values);
            let support = values.iter().filter(|&&value| value != 0.0).count();
            let max = values.iter().copied().map(f32::abs).fold(0.0, f32::max);
            assert!(support >= d * 3 / 4, "d={d}: support={support}");
            assert!(max < 0.5, "d={d}: max={max}");
        }
    }
}
