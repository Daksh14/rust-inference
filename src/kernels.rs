//! The numeric kernels. Q4_K stores 256 weights in 144 bytes: two f16 scales,
//! 8 pairs of 6-bit scales and mins (one per 32 weights), and 4-bit weights.
//!
//! SIMD paths are selected at compile time via `target_feature`, so build with
//! `-C target-cpu=native`; x86-64 gets only the portable fallbacks otherwise.
//! Used: AVX-512 F+BW, AVX2+FMA, NEON, NEON+dotprod.
//!
//! Float kernels are written once, on top of the vector type in `simd`. Only the
//! integer kernel (`dot_blocks`) is written per architecture.

use crate::model::{MAX_SEQ, ROPE_THETA};
use half::f16;
use rayon::prelude::*;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

const BLOCK: usize = 256;
const BLOCK_BYTES: usize = 144;

type Block = [u8; BLOCK_BYTES];

// ---------------------------------------------------------------------------
// simd: one float vector type per target
// ---------------------------------------------------------------------------

/// `F` is a vector of `N` floats. Every function is safe to call because the module
/// is only compiled when the target has the instructions; `load` and `store` need
/// `N` valid floats at the pointer.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[allow(unused_unsafe)]
mod simd {
    use std::arch::x86_64::*;
    pub type F = __m512;
    pub const N: usize = 16;

    macro_rules! ops {
        ($($name:ident($($a:ident: $t:ty),*) -> $r:ty = $e:expr;)*) => {
            $(#[inline(always)] pub fn $name($($a: $t),*) -> $r { unsafe { $e } })*
        };
    }
    ops! {
        splat(a: f32) -> F = _mm512_set1_ps(a);
        add(a: F, b: F) -> F = _mm512_add_ps(a, b);
        mul(a: F, b: F) -> F = _mm512_mul_ps(a, b);
        max(a: F, b: F) -> F = _mm512_max_ps(a, b);
        abs(a: F) -> F = _mm512_abs_ps(a);
        round(a: F) -> F = _mm512_roundscale_ps::<8>(a);
        // a * b + c
        fma(a: F, b: F, c: F) -> F = _mm512_fmadd_ps(a, b, c);
        // a * 2^n
        ldexp(a: F, n: F) -> F = _mm512_scalef_ps(a, n);
        swap_pairs(a: F) -> F = _mm512_permute_ps::<0b10_11_00_01>(a);
        sum(a: F) -> f32 = _mm512_reduce_add_ps(a);
        hmax(a: F) -> f32 = _mm512_reduce_max_ps(a);
    }
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> F {
        unsafe { _mm512_loadu_ps(p) }
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut f32, a: F) {
        unsafe { _mm512_storeu_ps(p, a) }
    }
    /// The sums of four vectors.
    #[inline(always)]
    pub fn sum4(a: [F; 4]) -> [f32; 4] {
        unsafe {
            let half = |a| {
                let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a)));
                _mm256_add_ps(_mm512_castps512_ps256(a), hi)
            };
            let ab = _mm256_hadd_ps(half(a[0]), half(a[1]));
            let cd = _mm256_hadd_ps(half(a[2]), half(a[3]));
            let r = _mm256_hadd_ps(ab, cd);
            let r = _mm_add_ps(_mm256_castps256_ps128(r), _mm256_extractf128_ps::<1>(r));
            std::mem::transmute(r)
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma",
    not(target_feature = "avx512f")
))]
#[allow(unused_unsafe)]
mod simd {
    use std::arch::x86_64::*;
    pub type F = __m256;
    pub const N: usize = 8;

    macro_rules! ops {
        ($($name:ident($($a:ident: $t:ty),*) -> $r:ty = $e:expr;)*) => {
            $(#[inline(always)] pub fn $name($($a: $t),*) -> $r { unsafe { $e } })*
        };
    }
    ops! {
        splat(a: f32) -> F = _mm256_set1_ps(a);
        add(a: F, b: F) -> F = _mm256_add_ps(a, b);
        mul(a: F, b: F) -> F = _mm256_mul_ps(a, b);
        max(a: F, b: F) -> F = _mm256_max_ps(a, b);
        abs(a: F) -> F = _mm256_andnot_ps(_mm256_set1_ps(-0.0), a);
        round(a: F) -> F = _mm256_round_ps::<8>(a);
        // a * b + c
        fma(a: F, b: F, c: F) -> F = _mm256_fmadd_ps(a, b, c);
        // a * 2^n, for n in -126..=127
        ldexp(a: F, n: F) -> F = _mm256_mul_ps(a, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(
            _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)))));
        swap_pairs(a: F) -> F = _mm256_permute_ps::<0b10_11_00_01>(a);
        sum(a: F) -> f32 = sum4([a, a, a, a])[0];
        hmax(a: F) -> f32 = {
            let m = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m)))
        };
    }
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> F {
        unsafe { _mm256_loadu_ps(p) }
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut f32, a: F) {
        unsafe { _mm256_storeu_ps(p, a) }
    }
    /// The sums of four vectors.
    #[inline(always)]
    pub fn sum4(a: [F; 4]) -> [f32; 4] {
        unsafe {
            let r = _mm256_hadd_ps(_mm256_hadd_ps(a[0], a[1]), _mm256_hadd_ps(a[2], a[3]));
            let r = _mm_add_ps(_mm256_castps256_ps128(r), _mm256_extractf128_ps::<1>(r));
            std::mem::transmute(r)
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unused_unsafe)]
mod simd {
    use std::arch::aarch64::*;
    pub type F = float32x4_t;
    pub const N: usize = 4;

    macro_rules! ops {
        ($($name:ident($($a:ident: $t:ty),*) -> $r:ty = $e:expr;)*) => {
            $(#[inline(always)] pub fn $name($($a: $t),*) -> $r { unsafe { $e } })*
        };
    }
    ops! {
        splat(a: f32) -> F = vdupq_n_f32(a);
        add(a: F, b: F) -> F = vaddq_f32(a, b);
        mul(a: F, b: F) -> F = vmulq_f32(a, b);
        max(a: F, b: F) -> F = vmaxq_f32(a, b);
        abs(a: F) -> F = vabsq_f32(a);
        round(a: F) -> F = vrndnq_f32(a);
        // a * b + c
        fma(a: F, b: F, c: F) -> F = vfmaq_f32(c, a, b);
        // a * 2^n, for n in -126..=127
        ldexp(a: F, n: F) -> F = vmulq_f32(a, vreinterpretq_f32_s32(vshlq_n_s32::<23>(
            vaddq_s32(vcvtnq_s32_f32(n), vdupq_n_s32(127)))));
        swap_pairs(a: F) -> F = vrev64q_f32(a);
        sum(a: F) -> f32 = vaddvq_f32(a);
        hmax(a: F) -> f32 = vmaxvq_f32(a);
    }
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> F {
        unsafe { vld1q_f32(p) }
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut f32, a: F) {
        unsafe { vst1q_f32(p, a) }
    }
    /// The sums of four vectors.
    #[inline(always)]
    pub fn sum4(a: [F; 4]) -> [f32; 4] {
        unsafe {
            let r = vpaddq_f32(vpaddq_f32(a[0], a[1]), vpaddq_f32(a[2], a[3]));
            std::mem::transmute(r)
        }
    }
}

/// Portable fallback, for the compiler to vectorize.
#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx512f"),
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )
)))]
mod simd {
    use std::array::from_fn;
    pub const N: usize = 4;
    pub type F = [f32; N];

    macro_rules! ops {
        ($($name:ident($($a:ident: $t:ty),*) -> $r:ty = $e:expr;)*) => {
            $(#[inline(always)] pub fn $name($($a: $t),*) -> $r { $e })*
        };
    }
    ops! {
        splat(a: f32) -> F = [a; N];
        add(a: F, b: F) -> F = from_fn(|i| a[i] + b[i]);
        mul(a: F, b: F) -> F = from_fn(|i| a[i] * b[i]);
        max(a: F, b: F) -> F = from_fn(|i| if a[i] > b[i] { a[i] } else { b[i] });
        abs(a: F) -> F = a.map(f32::abs);
        // Exact for the small values it gets: adding 1.5 * 2^23 drops the fraction.
        round(a: F) -> F = a.map(|a| (a + 12582912.0) - 12582912.0);
        // a * b + c, rounding twice: a real fma is a slow library call here.
        fma(a: F, b: F, c: F) -> F = from_fn(|i| a[i] * b[i] + c[i]);
        // a * 2^n, for n in -126..=127
        ldexp(a: F, n: F) -> F =
            from_fn(|i| a[i] * f32::from_bits(((n[i] as i32 + 127) as u32) << 23));
        swap_pairs(a: F) -> F = from_fn(|i| a[i ^ 1]);
        sum(a: F) -> f32 = a.iter().sum();
        hmax(a: F) -> f32 = a.into_iter().fold(f32::NEG_INFINITY, f32::max);
        sum4(a: [F; 4]) -> [f32; 4] = a.map(sum);
    }
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> F {
        unsafe { p.cast::<F>().read_unaligned() }
    }
    #[inline(always)]
    pub unsafe fn store(p: *mut f32, a: F) {
        unsafe { p.cast::<F>().write_unaligned(a) }
    }
}

use simd::{F, N};

// ---------------------------------------------------------------------------
// Q4_K block metadata
// ---------------------------------------------------------------------------

/// Scale and min multipliers of a block.
#[inline(always)]
fn block_scales(b: &Block) -> (f32, f32) {
    #[cfg(all(target_arch = "x86_64", target_feature = "f16c"))]
    {
        use std::arch::x86_64::*;
        let both = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        // SAFETY: the target has f16c.
        let [d, dmin, ..]: [f32; 4] =
            unsafe { std::mem::transmute(_mm_cvtph_ps(_mm_cvtsi32_si128(both))) };
        return (d, dmin);
    }
    #[allow(unreachable_code)]
    {
        let f = |i: usize| f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
        (f(0), f(2))
    }
}

/// The 6-bit scales and mins of the 8 groups of 32 weights. The first four of each
/// are in the low bits of their bytes; the other four are split into 4 low bits
/// (bytes 12..16) and 2 high ones (on top of the first four).
#[inline(always)]
fn sub_scales(b: &Block) -> ([u8; 8], [u8; 8]) {
    let word = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (scales, mins, low) = (word(4), word(8), word(12));
    let join = |first: u32, low: u32| {
        let second = (low & 0x0f0f0f0f) | ((first >> 2) & 0x30303030);
        (((second as u64) << 32) | (first & 0x3f3f3f3f) as u64).to_le_bytes()
    };
    (join(scales, low), join(mins, low >> 4))
}

// ---------------------------------------------------------------------------
// dot_blocks: one block of weights with the same block of V input vectors
// ---------------------------------------------------------------------------
//
// Returns, for every vector, the sum of `scale * weight * input` and the sum of
// `min * input` over the block. Scales are applied to vectors of partial sums, so
// there is one horizontal sum per block. Unpacked weights are shared by all V
// vectors. Everything is integer and exact, so all versions agree to the bit.
//
// Largest values: a weight times an input is at most 15 * 127, so the sum of two
// (x86) or four (NEON without dotprod) fits i16. A block sums to at most
// 256 * 63 * 15 * 127 < 2^31.

type Sums<const V: usize> = [(i32, i32); V];

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
#[inline(always)]
fn dot_blocks<const V: usize>(b: &Block, x: [&InputBlock; V]) -> Sums<V> {
    use std::arch::x86_64::*;
    // SAFETY: the target has the instructions. Weights are read at 16 + 32 * (0..4)
    // of 144 bytes, inputs at 64 * (0..4) of 256.
    unsafe {
        let (scales, mins) = sub_scales(b);
        let widen = |a: [u8; 8]| _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(a)));
        let (scales, mins) = (_mm512_castsi128_si512(widen(scales)), widen(mins));
        let mask = _mm512_set1_epi8(15);
        // The low half of a vector takes the low nibbles, the high half the high ones.
        let shift = _mm512_inserti64x4::<1>(_mm512_setzero_si512(), _mm256_set1_epi16(4));
        let pair = _mm512_inserti64x4::<1>(_mm512_setzero_si512(), _mm256_set1_epi16(1));
        let mut acc = [_mm512_setzero_si512(); V];
        for g in 0..4 {
            let w = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * g).cast());
            let w = _mm512_srlv_epi16(_mm512_broadcast_i64x4(w), shift);
            let w = _mm512_and_si512(w, mask);
            let index = _mm512_add_epi16(pair, _mm512_set1_epi16(2 * g as i16));
            let scale = _mm512_permutexvar_epi16(index, scales);
            for v in 0..V {
                let q = _mm512_load_si512(x[v].q.as_ptr().add(64 * g).cast());
                let p = _mm512_madd_epi16(_mm512_maddubs_epi16(w, q), scale);
                acc[v] = _mm512_add_epi32(acc[v], p);
            }
        }
        std::array::from_fn(|v| (_mm512_reduce_add_epi32(acc[v]), dot_mins(mins, x[v])))
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(all(target_feature = "avx512f", target_feature = "avx512bw"))
))]
#[inline(always)]
fn dot_blocks<const V: usize>(b: &Block, x: [&InputBlock; V]) -> Sums<V> {
    use std::arch::x86_64::*;
    // SAFETY: the target has the instructions. Weights are read at 16 + 32 * (0..4)
    // of 144 bytes, inputs at 32 * (0..8) of 256.
    unsafe {
        let (scales, mins) = sub_scales(b);
        let mask = _mm256_set1_epi8(15);
        let mut acc = [_mm256_setzero_si256(); V];
        for g in 0..4 {
            let w = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * g).cast());
            let lo = _mm256_and_si256(w, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask);
            let slo = _mm256_set1_epi16(scales[2 * g] as i16);
            let shi = _mm256_set1_epi16(scales[2 * g + 1] as i16);
            for v in 0..V {
                let q = x[v].q.as_ptr().add(64 * g);
                let plo = _mm256_maddubs_epi16(lo, _mm256_load_si256(q.cast()));
                let phi = _mm256_maddubs_epi16(hi, _mm256_load_si256(q.add(32).cast()));
                acc[v] = _mm256_add_epi32(acc[v], _mm256_madd_epi16(plo, slo));
                acc[v] = _mm256_add_epi32(acc[v], _mm256_madd_epi16(phi, shi));
            }
        }
        let mins = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(mins)));
        std::array::from_fn(|v| {
            let lo = _mm256_castsi256_si128(acc[v]);
            let sum = _mm_add_epi32(lo, _mm256_extracti128_si256::<1>(acc[v]));
            (hsum_epi32(sum), dot_mins(mins, x[v]))
        })
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn dot_mins(mins: std::arch::x86_64::__m128i, x: &InputBlock) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        hsum_epi32(_mm_madd_epi16(
            mins,
            _mm_loadu_si128(x.sums.as_ptr().cast()),
        ))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn hsum_epi32(v: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let v = _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
        _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32::<1>(v)))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_blocks<const V: usize>(b: &Block, x: [&InputBlock; V]) -> Sums<V> {
    use std::arch::aarch64::*;

    /// `acc + scale * dot(w, q)` over 32 weights, in four partial sums.
    #[cfg(target_feature = "dotprod")]
    #[inline(always)]
    unsafe fn add(acc: int32x4_t, w: [int8x16_t; 2], q: *const i8, scale: i16) -> int32x4_t {
        unsafe {
            // `vdotq_s32`, which is not stable yet (rust-lang/rust#117224).
            let sdot = |mut acc: int32x4_t, a: int8x16_t, b: int8x16_t| {
                std::arch::asm!(
                    "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                    inout(vreg) acc, in(vreg) a, in(vreg) b,
                    options(pure, nomem, nostack, preserves_flags)
                );
                acc
            };
            let dot = sdot(vdupq_n_s32(0), w[0], vld1q_s8(q));
            let dot = sdot(dot, w[1], vld1q_s8(q.add(16)));
            vmlaq_n_s32(acc, dot, scale as i32)
        }
    }
    #[cfg(not(target_feature = "dotprod"))]
    #[inline(always)]
    unsafe fn add(acc: int32x4_t, w: [int8x16_t; 2], q: *const i8, scale: i16) -> int32x4_t {
        unsafe {
            let (q0, q1) = (vld1q_s8(q), vld1q_s8(q.add(16)));
            let p = vmull_s8(vget_low_s8(w[0]), vget_low_s8(q0));
            let p = vmlal_high_s8(p, w[0], q0);
            let p = vmlal_s8(p, vget_low_s8(w[1]), vget_low_s8(q1));
            let p = vmlal_high_s8(p, w[1], q1);
            vmlal_high_n_s16(vmlal_n_s16(acc, vget_low_s16(p), scale), p, scale)
        }
    }

    // SAFETY: the target has the instructions. Weights are read at 16 + 32 * (0..4)
    // of 144 bytes, inputs at 32 * (0..8) of 256.
    unsafe {
        let (scales, mins) = sub_scales(b);
        let mask = vdupq_n_u8(15);
        let mut acc = [vdupq_n_s32(0); V];
        for g in 0..4 {
            let w = b.as_ptr().add(16 + 32 * g);
            let w = [vld1q_u8(w), vld1q_u8(w.add(16))];
            let lo = w.map(|w| vreinterpretq_s8_u8(vandq_u8(w, mask)));
            let hi = w.map(|w| vreinterpretq_s8_u8(vshrq_n_u8::<4>(w)));
            for v in 0..V {
                let q = x[v].q.as_ptr().add(64 * g);
                acc[v] = add(acc[v], lo, q, scales[2 * g] as i16);
                acc[v] = add(acc[v], hi, q.add(32), scales[2 * g + 1] as i16);
            }
        }
        let mins = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mins.as_ptr())));
        std::array::from_fn(|v| {
            let sums = vld1q_s16(x[v].sums.as_ptr());
            let m = vmull_s16(vget_low_s16(mins), vget_low_s16(sums));
            (
                vaddvq_s32(acc[v]),
                vaddvq_s32(vmlal_high_s16(m, mins, sums)),
            )
        })
    }
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2")
)))]
#[inline(always)]
fn dot_blocks<const V: usize>(b: &Block, x: [&InputBlock; V]) -> Sums<V> {
    let (scales, mins) = sub_scales(b);
    let mut out = [(0, 0); V];
    for (g, w) in b[16..].as_chunks::<32>().0.iter().enumerate() {
        for (out, x) in out.iter_mut().zip(x) {
            let q: &[i8; 64] = &x.q.as_chunks().0[g];
            // The detour through i16 lets the compiler use `pmaddwd`.
            let (mut lo, mut hi) = (0, 0);
            for i in 0..32 {
                lo += (w[i] & 15) as i16 as i32 * q[i] as i16 as i32;
                hi += (w[i] >> 4) as i16 as i32 * q[i + 32] as i16 as i32;
            }
            out.0 += scales[2 * g] as i32 * lo + scales[2 * g + 1] as i32 * hi;
        }
    }
    for (out, x) in out.iter_mut().zip(x) {
        out.1 = (0..8).map(|j| mins[j] as i32 * x.sums[j] as i32).sum();
    }
    out
}

/// Dot products of a Q4_K row with V input vectors.
#[inline(always)]
fn dot_q4_k<const V: usize>(row: &[Block], x: [&[InputBlock]; V]) -> [f32; V] {
    // Same length for every slice, so that indexing needs no checks.
    let x = x.map(|x| &x[..row.len()]);
    let mut acc = [0.0; V];
    for (i, b) in row.iter().enumerate() {
        let x = x.map(|x| &x[i]);
        let (d, dmin) = block_scales(b);
        let sums = dot_blocks(b, x);
        for v in 0..V {
            let (dots, mins) = sums[v];
            acc[v] += x[v].d * (d * dots as f32 - dmin * mins as f32);
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// dequantize (only used for a few embedding rows per pass)
// ---------------------------------------------------------------------------

#[inline(always)]
fn dequant_group_scalar(bytes: &[u8; 32], shift: u32, mul: f32, sub: f32, out: &mut [f32]) {
    for i in 0..32 {
        let w = ((bytes[i] >> shift) & 15) as f32;
        out[i] = mul * w - sub;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn dequant_group_avx2(bytes: &[u8; 32], shift: u32, mul: f32, sub: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    unsafe {
        let mask = _mm256_set1_epi32(15);
        let mulv = _mm256_set1_ps(mul);
        let subv = _mm256_set1_ps(sub);
        let shiftv = _mm_cvtsi32_si128(shift as i32);
        for i in 0..4 {
            let b8 = _mm_loadl_epi64(bytes.as_ptr().add(i * 8) as *const __m128i);
            let v = _mm256_cvtepu8_epi32(b8);
            let v = _mm256_srl_epi32(v, shiftv);
            let v = _mm256_and_si256(v, mask);
            let vf = _mm256_cvtepi32_ps(v);
            let r = _mm256_sub_ps(_mm256_mul_ps(vf, mulv), subv);
            _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), r);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dequant_group_neon(bytes: &[u8; 32], shift: u32, mul: f32, sub: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    unsafe {
        let mask = vdupq_n_u16(15);
        let mulv = vdupq_n_f32(mul);
        let subv = vdupq_n_f32(sub);
        let sh = vdupq_n_s16(-(shift as i16));
        for i in 0..4 {
            let b8 = vld1_u8(bytes.as_ptr().add(i * 8));
            let v = vshlq_u16(vmovl_u8(b8), sh);
            let v = vandq_u16(v, mask);
            let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(v)));
            let hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(v)));
            vst1q_f32(
                out.as_mut_ptr().add(i * 8),
                vsubq_f32(vmulq_f32(lo, mulv), subv),
            );
            vst1q_f32(
                out.as_mut_ptr().add(i * 8 + 4),
                vsubq_f32(vmulq_f32(hi, mulv), subv),
            );
        }
    }
}

#[inline(always)]
fn dequant_group(bytes: &[u8; 32], shift: u32, mul: f32, sub: f32, out: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        unsafe { dequant_group_avx2(bytes, shift, mul, sub, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { dequant_group_neon(bytes, shift, mul, sub, out) };
        return;
    }
    #[allow(unreachable_code)]
    dequant_group_scalar(bytes, shift, mul, sub, out);
}

pub fn dequantize(row: &[u8], out: &mut [f32]) {
    let blocks = row.as_chunks::<BLOCK_BYTES>().0;
    for (b, out) in blocks.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
        let (d, dmin) = block_scales(b);
        let (scales, mins) = sub_scales(b);
        for (g, chunk) in b[16..].as_chunks::<32>().0.iter().enumerate() {
            for half in 0..2usize {
                let j = 2 * g + half;
                let mul = d * scales[j] as f32;
                let sub = dmin * mins[j] as f32;
                let shift = (half * 4) as u32;
                dequant_group(chunk, shift, mul, sub, &mut out[j * 32..][..32]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Input quantization
// ---------------------------------------------------------------------------

/// 256 input values as i8 with one scale, the same scheme as llama.cpp's Q8_K.
/// Aligned so that no SIMD load of `q` crosses a cache line.
#[derive(Clone)]
#[repr(C, align(64))]
struct InputBlock {
    q: [i8; BLOCK],
    /// Sum of each 32 values of `q`: at most 32 * 127.
    sums: [i16; 8],
    d: f32,
}

/// Input of `gemm`: a batch of quantized vectors. The buffer is allocated once,
/// and one `load` serves every matrix applied to the same input.
pub struct Input {
    blocks: Vec<InputBlock>,
    raw: Vec<f32>,
    /// Blocks per vector.
    width: usize,
    /// Blocks in the batch.
    len: usize,
}

fn abs_max(x: &[f32]) -> f32 {
    let (chunks, rest) = x.as_chunks::<N>();
    let mut m = simd::splat(0.0);
    for c in chunks {
        // SAFETY: `c` has N values.
        m = simd::max(m, simd::abs(unsafe { simd::load(c.as_ptr()) }));
    }
    rest.iter().fold(simd::hmax(m), |m, v| m.max(v.abs()))
}

/// Round `x * inv` (at most 127 in size) half away from zero, like `f32::round`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn quantize(x: &[f32; 32], inv: f32, q: &mut [i8; 32]) -> i16 {
    use std::arch::x86_64::*;
    // SAFETY: the target has the instructions; 4 * 8 floats are read, 32 bytes written.
    unsafe {
        let inv = _mm256_set1_ps(inv);
        // The largest float below 0.5: adding 0.5 itself would round 0.49999997 up.
        let half = _mm256_set1_ps(0.5f32.next_down());
        let sign = _mm256_set1_ps(-0.0);
        let part = |i: usize| {
            let v = _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(8 * i)), inv);
            let half = _mm256_or_ps(half, _mm256_and_ps(v, sign));
            _mm256_cvttps_epi32(_mm256_add_ps(v, half))
        };
        let a = _mm256_packs_epi32(part(0), part(1));
        let b = _mm256_packs_epi32(part(2), part(3));
        // Packing works within 128-bit lanes, so put the groups of 4 back in order.
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
        _mm256_storeu_si256(q.as_mut_ptr().cast(), v);
        // Sum as unsigned bytes, 128 too high each.
        let v = _mm256_xor_si256(v, _mm256_set1_epi8(-128));
        let s = _mm256_sad_epu8(v, _mm256_setzero_si256());
        let s = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
        let s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
        (_mm_cvtsi128_si32(s) - 32 * 128) as i16
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn quantize(x: &[f32; 32], inv: f32, q: &mut [i8; 32]) -> i16 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is always there; 8 * 4 floats are read, 32 bytes written.
    unsafe {
        let part = |i: usize| {
            let v = |i| vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(x.as_ptr().add(i)), inv));
            vcombine_s16(vqmovn_s32(v(i)), vqmovn_s32(v(i + 4)))
        };
        let a = vcombine_s8(vqmovn_s16(part(0)), vqmovn_s16(part(8)));
        let b = vcombine_s8(vqmovn_s16(part(16)), vqmovn_s16(part(24)));
        vst1q_s8(q.as_mut_ptr(), a);
        vst1q_s8(q.as_mut_ptr().add(16), b);
        vaddlvq_s8(a) + vaddlvq_s8(b)
    }
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "avx2")
)))]
#[inline(always)]
fn quantize(x: &[f32; 32], inv: f32, q: &mut [i8; 32]) -> i16 {
    for (q, x) in q.iter_mut().zip(x) {
        let v = x * inv;
        // Unlike `f32::round`, this needs no library call.
        *q = (v + 0.5f32.next_down().copysign(v)) as i8;
    }
    q.iter().map(|&q| q as i16).sum()
}

impl Input {
    pub fn new(max_len: usize) -> Self {
        let empty = InputBlock {
            q: [0; BLOCK],
            sums: [0; 8],
            d: 0.0,
        };
        Self {
            blocks: vec![empty; max_len.div_ceil(BLOCK)],
            raw: vec![0.0; max_len],
            width: 0,
            len: 0,
        }
    }

    /// Load a batch of vectors of length `n`.
    pub fn load(&mut self, x: &[f32], n: usize) {
        assert!(n.is_multiple_of(BLOCK) && x.len().is_multiple_of(n));
        self.raw[..x.len()].copy_from_slice(x);
        (self.width, self.len) = (n / BLOCK, x.len() / BLOCK);
        let blocks = &mut self.blocks[..self.len];
        let load = |(b, x): (&mut InputBlock, &[f32; BLOCK])| {
            let max = abs_max(x);
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            b.d = max / 127.0;
            let q = b.q.as_chunks_mut::<32>().0.iter_mut();
            for ((sum, q), x) in b.sums.iter_mut().zip(q).zip(x.as_chunks::<32>().0) {
                *sum = quantize(x, inv, q);
            }
        };
        let x = x.as_chunks::<BLOCK>().0;
        // A block takes well under 100 ns, so a single vector is not worth waking
        // other threads for.
        const MIN_PARALLEL: usize = 256;
        if self.len < MIN_PARALLEL {
            blocks.iter_mut().zip(x).for_each(load);
        } else {
            blocks
                .par_iter_mut()
                .zip(x)
                .with_min_len(MIN_PARALLEL / 2)
                .for_each(load);
        }
    }

    pub fn raw(&self) -> &[f32] {
        &self.raw[..self.len * BLOCK]
    }

    pub fn vectors(&self) -> usize {
        self.len / self.width
    }
}

// ---------------------------------------------------------------------------
// gemm
// ---------------------------------------------------------------------------

/// Output pointer shared between tasks that write different elements.
struct SharedMut(*mut f32);
unsafe impl Sync for SharedMut {}

impl SharedMut {
    /// # Safety
    /// `i` must be in bounds, and written by one task only.
    #[inline(always)]
    unsafe fn write(&self, i: usize, v: f32) {
        unsafe { *self.0.add(i) = v }
    }
}

/// `y[b] = W * x[b]` for every vector `b` in the batch, on all cores.
pub fn gemm(w: &[u8], x: &Input, y: &mut [f32]) {
    const ROWS_PER_TASK: usize = 32;
    /// Vectors per inner loop, so that they stay in cache across a task's rows.
    const VECS: usize = 16;
    let width = x.width;
    let (w, rest) = w.as_chunks::<BLOCK_BYTES>();
    let n_rows = w.len() / width;
    assert!(rest.is_empty() && w.len() == n_rows * width);
    assert!(y.len() == n_rows * (x.len / width));
    let out = SharedMut(y.as_mut_ptr());
    let out = &out;
    w.par_chunks(ROWS_PER_TASK * width)
        .enumerate()
        .for_each(|(task, rows)| {
            for (c, vecs) in x.blocks[..x.len].chunks(VECS * width).enumerate() {
                let n_vecs = vecs.len() / width;
                let vec = |b: usize| &vecs[b * width..][..width];
                for (r, row) in rows.chunks_exact(width).enumerate() {
                    // SAFETY: in bounds by the assert; the index is unique to
                    // (row, vector).
                    let write = |b: usize, v: f32| unsafe {
                        out.write((c * VECS + b) * n_rows + task * ROWS_PER_TASK + r, v)
                    };
                    let mut b = 0;
                    while b < n_vecs {
                        b += match n_vecs - b {
                            1 => step::<1>(row, vec, b, write),
                            2 => step::<2>(row, vec, b, write),
                            3 => step::<3>(row, vec, b, write),
                            _ => step::<4>(row, vec, b, write),
                        };
                    }
                }
            }
        });
}

/// `y[b] = W * x[b]` for row-major BF16 weights with shape `[rows, width]`.
/// The input vectors are stored consecutively in `Input`'s quantized blocks;
/// dequantizing each vector once keeps the weight stream contiguous and simple.
pub fn gemm_bf16(w: &[u8], rows: usize, x: &[f32], n_vecs: usize, y: &mut [f32]) {
    use half::bf16;

    ensure_bf16_shape(w, rows, x, n_vecs, y);
    let width = x.len() / n_vecs;
    let weights = w.as_chunks::<2>().0;
    y.par_chunks_mut(n_vecs).enumerate().for_each(|(row, out)| {
        let row_weights = &weights[row * width..(row + 1) * width];
        for (batch, result) in out.iter_mut().enumerate() {
            let input = &x[batch * width..(batch + 1) * width];
            let mut sum = 0.0f32;
            for (pair, &value) in row_weights.iter().zip(input) {
                sum += bf16::from_bits(u16::from_le_bytes(*pair)).to_f32() * value;
            }
            *result = sum;
        }
    });
}

fn ensure_bf16_shape(w: &[u8], rows: usize, x: &[f32], n_vecs: usize, y: &[f32]) {
    assert!(n_vecs > 0 && x.len() % n_vecs == 0);
    let width = x.len() / n_vecs;
    assert_eq!(w.len(), rows * width * 2);
    assert_eq!(y.len(), rows * n_vecs);
}

/// Multiply a row with vectors `b..b + V`, and return V.
#[inline(always)]
fn step<'a, const V: usize>(
    row: &[Block],
    vec: impl Fn(usize) -> &'a [InputBlock],
    b: usize,
    write: impl Fn(usize, f32),
) -> usize {
    let dots = dot_q4_k(row, std::array::from_fn::<_, V, _>(|v| vec(b + v)));
    (0..V).for_each(|v| write(b + v, dots[v]));
    V
}

// ---------------------------------------------------------------------------
// floats
// ---------------------------------------------------------------------------

/// View F32 tensor data, without copying.
pub fn floats(bytes: &[u8]) -> &[f32] {
    // SAFETY: any bit pattern is a valid f32.
    let (before, floats, after) = unsafe { bytes.align_to() };
    assert!(before.is_empty() && after.is_empty(), "misaligned tensor");
    floats
}

pub fn bf16_floats(bytes: &[u8]) -> Vec<f32> {
    assert!(
        bytes.len().is_multiple_of(2),
        "BF16 tensor has an odd byte length"
    );
    bytes
        .chunks_exact(2)
        .map(|pair| half::bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32())
        .collect()
}

/// Dot product.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut acc = [simd::splat(0.0); 4];
    let mut i = 0;
    // SAFETY: every access is below `n`, the length of both.
    let at = |i: usize| unsafe { (simd::load(a.as_ptr().add(i)), simd::load(b.as_ptr().add(i))) };
    while i + 4 * N <= n {
        for (k, acc) in acc.iter_mut().enumerate() {
            let (a, b) = at(i + k * N);
            *acc = simd::fma(a, b, *acc);
        }
        i += 4 * N;
    }
    while i + N <= n {
        let (a, b) = at(i);
        acc[0] = simd::fma(a, b, acc[0]);
        i += N;
    }
    let sum = simd::sum(simd::add(
        simd::add(acc[0], acc[1]),
        simd::add(acc[2], acc[3]),
    ));
    a[i..].iter().zip(&b[i..]).fold(sum, |s, (a, b)| s + a * b)
}

// ---------------------------------------------------------------------------
// rms_scale / rmsnorm / rmsnorm_in_place
// ---------------------------------------------------------------------------

/// Factor that brings `x` to a root mean square of 1.
pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
    1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt()
}

/// RMSNorm of every vector in `x` into `y`. The GGUF stores the final multiplier:
/// the original model's `1 + weight` was folded in at conversion.
pub fn rmsnorm(x: &[f32], y: &mut [f32], w: &[f32], eps: f32) {
    for (x, y) in x.chunks_exact(w.len()).zip(y.chunks_exact_mut(w.len())) {
        let scale = rms_scale(x, eps);
        for ((y, x), w) in y.iter_mut().zip(x).zip(w) {
            *y = x * scale * w;
        }
    }
}

pub fn rmsnorm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    for x in x.chunks_exact_mut(w.len()) {
        let scale = rms_scale(x, eps);
        x.iter_mut().zip(w).for_each(|(x, w)| *x *= scale * w);
    }
}

// ---------------------------------------------------------------------------
// rope
// ---------------------------------------------------------------------------

/// Largest supported `head_dim`.
const MAX_HEAD_DIM: usize = 512;

/// Rotations for every position, laid out to be multiplied with a head directly.
struct RopeTable {
    head_dim: usize,
    /// [position][cos, cos for every pair, then -sin, sin for every pair]
    rows: Vec<f32>,
}

fn rope_freqs(head_dim: usize, theta: f32) -> [f32; MAX_HEAD_DIM / 2] {
    assert!(head_dim <= MAX_HEAD_DIM, "head_dim too large");
    let freq = |i: usize| theta.powf(-(i as f32) * (2.0 / head_dim as f32));
    std::array::from_fn(|i| if i < head_dim / 2 { freq(i) } else { 0.0 })
}

/// Fill the table row of a position.
fn rope_row(pos: usize, freqs: &[f32], row: &mut [f32]) {
    let (cos, sin) = row.split_at_mut(row.len() / 2);
    let pairs = cos
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(sin.as_chunks_mut::<2>().0);
    for ((cos, sin), freq) in pairs.zip(freqs) {
        let (s, c) = (pos as f32 * freq).sin_cos();
        (*cos, *sin) = ([c, c], [-s, s]);
    }
}

/// Rotate every head in `x`.
fn rotate(x: &mut [f32], row: &[f32]) {
    let dim = row.len() / 2;
    let (cos, sin) = row.split_at(dim);
    for head in x.chunks_exact_mut(dim) {
        let mut i = 0;
        while i + N <= dim {
            // SAFETY: `head`, `cos` and `sin` all have `dim` values.
            unsafe {
                let v = simd::load(head.as_ptr().add(i));
                let (c, s) = (
                    simd::load(cos.as_ptr().add(i)),
                    simd::load(sin.as_ptr().add(i)),
                );
                let r = simd::add(simd::mul(v, c), simd::mul(simd::swap_pairs(v), s));
                simd::store(head.as_mut_ptr().add(i), r);
            }
            i += N;
        }
        while i < dim {
            let (x0, x1) = (head[i], head[i + 1]);
            head[i] = x0 * cos[i] + x1 * sin[i];
            head[i + 1] = x1 * cos[i] + x0 * sin[i + 1];
            i += 2;
        }
    }
}

/// RoPE on consecutive pairs (llama.cpp's "NORM" layout, which the GGUF's Q/K
/// weights are permuted for). Each `dim` values belong to one position.
///
/// Every layer rotates by the same angles, so they are computed once, on first use,
/// for all `MAX_SEQ` positions and shared by all threads (2 MiB for heads of 128).
pub fn rope(x: &mut [f32], dim: usize, head_dim: usize, pos: usize, theta: f32) {
    static TABLE: OnceLock<RopeTable> = OnceLock::new();
    let row_len = 2 * head_dim;
    let positions = x.len() / dim;
    if theta == ROPE_THETA && pos + positions <= MAX_SEQ {
        let table = TABLE.get_or_init(|| {
            let freqs = rope_freqs(head_dim, theta);
            let mut rows = vec![0.0; MAX_SEQ * row_len];
            rows.par_chunks_exact_mut(row_len)
                .enumerate()
                .for_each(|(pos, row)| rope_row(pos, &freqs, row));
            RopeTable { head_dim, rows }
        });
        if table.head_dim == head_dim {
            let rows = table.rows[pos * row_len..].chunks_exact(row_len);
            for (x, row) in x.chunks_exact_mut(dim).zip(rows) {
                rotate(x, row);
            }
            return;
        }
    }
    // Anything other than the model's own parameters.
    let freqs = rope_freqs(head_dim, theta);
    let mut row = [0.0; 2 * MAX_HEAD_DIM];
    for (b, x) in x.chunks_exact_mut(dim).enumerate() {
        rope_row(pos + b, &freqs, &mut row[..row_len]);
        rotate(x, &row[..row_len]);
    }
}

// ---------------------------------------------------------------------------
// attention
// ---------------------------------------------------------------------------

/// Dot products of `q` with four vectors of the same length.
#[inline(always)]
fn dot4(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len();
    let k = k.map(|k| &k[..n]);
    // Two accumulators per vector: 8 dependency chains are enough to keep the
    // multipliers of current CPUs busy.
    let mut acc = [[simd::splat(0.0); 2]; 4];
    let mut i = 0;
    // SAFETY: every access is below `n`, the length of all five.
    unsafe {
        while i + 2 * N <= n {
            let q0 = simd::load(q.as_ptr().add(i));
            let q1 = simd::load(q.as_ptr().add(i + N));
            for (acc, k) in acc.iter_mut().zip(&k) {
                acc[0] = simd::fma(q0, simd::load(k.as_ptr().add(i)), acc[0]);
                acc[1] = simd::fma(q1, simd::load(k.as_ptr().add(i + N)), acc[1]);
            }
            i += 2 * N;
        }
        while i + N <= n {
            let q0 = simd::load(q.as_ptr().add(i));
            for (acc, k) in acc.iter_mut().zip(&k) {
                acc[0] = simd::fma(q0, simd::load(k.as_ptr().add(i)), acc[0]);
            }
            i += N;
        }
    }
    let mut sums = simd::sum4(acc.map(|[a, b]| simd::add(a, b)));
    for i in i..n {
        for (sum, k) in sums.iter_mut().zip(&k) {
            *sum += q[i] * k[i];
        }
    }
    sums
}

/// `y += a[0] * x[0] + ... + a[3] * x[3]`
#[inline(always)]
fn axpy4(y: &mut [f32], x: [&[f32]; 4], a: [f32; 4]) {
    let n = y.len();
    let x = x.map(|x| &x[..n]);
    let av = a.map(simd::splat);
    let mut i = 0;
    while i + N <= n {
        // SAFETY: every access is below `n`, the length of all five.
        unsafe {
            let mut v = simd::load(y.as_ptr().add(i));
            for (x, &a) in x.iter().zip(&av) {
                v = simd::fma(a, simd::load(x.as_ptr().add(i)), v);
            }
            simd::store(y.as_mut_ptr().add(i), v);
        }
        i += N;
    }
    for i in i..n {
        for (x, a) in x.iter().zip(a) {
            y[i] += a * x[i];
        }
    }
}

/// `exp` for values up to 0, accurate to about 2e-7. Below -87, where `exp` nears the
/// smallest normal float, it returns `exp(-87)`, which is 0 for any softmax.
#[inline(always)]
fn exp(x: F) -> F {
    use simd::{fma, splat};
    let x = simd::max(x, splat(-87.0));
    // x = n * ln(2) + r, with ln(2) in two parts to keep r exact
    let n = simd::round(simd::mul(x, splat(std::f32::consts::LOG2_E)));
    let r = fma(n, splat(-0.693_359_4), x);
    let r = fma(n, splat(2.121_944_4e-4), r);
    let p = splat(1.987_569_2e-4);
    let p = fma(p, r, splat(1.398_199_9e-3));
    let p = fma(p, r, splat(8.333_452e-3));
    let p = fma(p, r, splat(4.166_579_6e-2));
    let p = fma(p, r, splat(1.666_666_6e-1));
    let p = fma(p, r, splat(0.5));
    let p = fma(simd::mul(p, r), r, r);
    simd::ldexp(simd::add(p, splat(1.0)), n)
}

/// One query head over the first `len` positions, which are `stride` apart in
/// `keys` and `values`.
pub fn attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    stride: usize,
    len: usize,
    out: &mut [f32],
) {
    // Whole vectors, so that the softmax has no scalar tail.
    const VECTORS: usize = MAX_SEQ.div_ceil(N);
    let mut scores = [const { MaybeUninit::<[f32; N]>::uninit() }; VECTORS];
    let used = len.div_ceil(N);
    assert!(len > 0 && len <= MAX_SEQ);
    // Padding scores get no weight.
    scores[used - 1].write([f32::NEG_INFINITY; N]);
    let scores: *mut f32 = scores.as_mut_ptr().cast();

    let key = |i: usize| &keys[i * stride..][..q.len()];
    let scale = 1.0 / (q.len() as f32).sqrt();
    let mut i = 0;
    while i + 4 <= len {
        let dots = dot4(q, [key(i), key(i + 1), key(i + 2), key(i + 3)]);
        // SAFETY: `i + 4 <= len`, which fits `scores`.
        unsafe {
            scores
                .add(i)
                .cast::<[f32; 4]>()
                .write(dots.map(|d| d * scale))
        };
        i += 4;
    }
    for i in i..len {
        // SAFETY: as above.
        unsafe { scores.add(i).write(dot(q, key(i)) * scale) };
    }
    // SAFETY: the first `len` scores were just written, and the rest of the last
    // vector before that.
    let scores = unsafe { std::slice::from_raw_parts_mut(scores.cast::<[f32; N]>(), used) };

    // Softmax
    let load = |s: &[f32; N]| unsafe { simd::load(s.as_ptr()) };
    let max = scores
        .iter()
        .fold(simd::splat(f32::NEG_INFINITY), |m, s| simd::max(m, load(s)));
    let minus_max = simd::splat(-simd::hmax(max));
    let mut sum = simd::splat(0.0);
    for s in scores.iter_mut() {
        let e = exp(simd::add(load(s), minus_max));
        sum = simd::add(sum, e);
        // SAFETY: `s` has N values.
        unsafe { simd::store(s.as_mut_ptr(), e) };
    }
    let inv = 1.0 / simd::sum(sum);
    let scores = &scores.as_flattened()[..len];

    out.fill(0.0);
    let dim = out.len();
    let value = |i: usize| &values[i * stride..][..dim];
    let (fours, rest) = scores.as_chunks::<4>();
    for (i, s) in fours.iter().enumerate() {
        let i = 4 * i;
        let v = [value(i), value(i + 1), value(i + 2), value(i + 3)];
        axpy4(out, v, s.map(|s| s * inv));
    }
    for (i, s) in rest.iter().enumerate() {
        let v = value(4 * fours.len() + i);
        out.iter_mut().zip(v).for_each(|(o, v)| *o += s * inv * v);
    }
}
