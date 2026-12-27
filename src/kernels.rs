//! The numeric kernels. Q4_K stores 256 weights in 144 bytes: two f16 scales,
//! 8 pairs of 6-bit scales and mins (one per 32 weights), and 4-bit weights.

use half::f16;
use rayon::prelude::*;

const BLOCK: usize = 256;
const BLOCK_BYTES: usize = 144;

/// Scale and min multipliers of a block.
fn block_scales(b: &[u8; BLOCK_BYTES]) -> (f32, f32) {
    let f = |i: usize| f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
    (f(0), f(2))
}

/// 6-bit scale and min of the `j`th group of 32 weights.
#[inline(always)]
fn sub_scales(b: &[u8; BLOCK_BYTES], j: usize) -> (i32, i32) {
    let s = |i: usize| b[4 + i] as i32;
    if j < 4 {
        (s(j) & 63, s(j + 4) & 63)
    } else {
        let low = s(j + 4);
        (
            (low & 15) | (s(j - 4) >> 6) << 4,
            (low >> 4) | (s(j) >> 6) << 4,
        )
    }
}

/// Dot products of 32 low nibbles with `x[..32]`, and high nibbles with `x[32..]`.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline(always)]
fn dot_nibbles(w: &[u8; 32], x: &[i8; 64]) -> (i32, i32) {
    use std::arch::aarch64::*;
    // SAFETY: the features are enabled, and all loads are inside the arrays.
    unsafe {
        let (w0, w1) = (vld1q_u8(w.as_ptr()), vld1q_u8(w.as_ptr().add(16)));
        let dot = |a, b, i: usize| {
            let sum = vdotq_s32(
                vdupq_n_s32(0),
                vreinterpretq_s8_u8(a),
                vld1q_s8(x.as_ptr().add(i)),
            );
            vaddvq_s32(vdotq_s32(
                sum,
                vreinterpretq_s8_u8(b),
                vld1q_s8(x.as_ptr().add(i + 16)),
            ))
        };
        let low = vdupq_n_u8(15);
        (
            dot(vandq_u8(w0, low), vandq_u8(w1, low), 0),
            dot(vshrq_n_u8::<4>(w0), vshrq_n_u8::<4>(w1), 32),
        )
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
#[inline(always)]
fn dot_nibbles(w: &[u8; 32], x: &[i8; 64]) -> (i32, i32) {
    let (mut lo, mut hi) = (0, 0);
    for i in 0..32 {
        lo += (w[i] & 15) as i32 * x[i] as i32;
        hi += (w[i] >> 4) as i32 * x[i + 32] as i32;
    }
    (lo, hi)
}

/// Dot product of a Q4_K row with the blocks of an input vector.
fn dot_q4_k(row: &[u8], x: &[InputBlock]) -> f32 {
    let mut acc = 0.0;
    for (b, x) in row.as_chunks::<BLOCK_BYTES>().0.iter().zip(x) {
        let (mut dots, mut mins) = (0, 0);
        let groups = b[16..]
            .as_chunks::<32>()
            .0
            .iter()
            .zip(x.q.as_chunks::<64>().0);
        for (g, (w, q)) in groups.enumerate() {
            let (lo, hi) = dot_nibbles(w, q);
            for (j, dot) in [(2 * g, lo), (2 * g + 1, hi)] {
                let (scale, min) = sub_scales(b, j);
                dots += scale * dot;
                mins += min * x.sums[j];
            }
        }
        let (d, dmin) = block_scales(b);
        acc += x.d * (d * dots as f32 - dmin * mins as f32);
    }
    acc
}

pub fn dequantize(row: &[u8], out: &mut [f32]) {
    let blocks = row.as_chunks::<BLOCK_BYTES>().0;
    for (b, out) in blocks.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
        let (d, dmin) = block_scales(b);
        for (j, out) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (scale, min) = sub_scales(b, j);
            for (o, w) in out.iter_mut().zip(&b[16 + j / 2 * 32..]) {
                let w = (w >> (j % 2 * 4)) & 15;
                *o = d * scale as f32 * w as f32 - dmin * min as f32;
            }
        }
    }
}

/// 256 input values as i8 with one scale, the same scheme as llama.cpp's Q8_K.
#[derive(Clone)]
struct InputBlock {
    d: f32,
    /// Sum of each 32 values of `q`.
    sums: [i32; 8],
    q: [i8; BLOCK],
}

/// Input of `gemm`: a batch of quantized vectors. The buffer is allocated once,
/// and one `load` serves every matrix applied to the same input.
pub struct Input {
    blocks: Vec<InputBlock>,
    /// Blocks per vector.
    width: usize,
    /// Blocks in the batch.
    len: usize,
}

impl Input {
    pub fn new(max_len: usize) -> Self {
        let empty = InputBlock {
            d: 0.0,
            sums: [0; 8],
            q: [0; BLOCK],
        };
        Self {
            blocks: vec![empty; max_len.div_ceil(BLOCK)],
            width: 0,
            len: 0,
        }
    }

    /// Load a batch of vectors of length `n`.
    pub fn load(&mut self, x: &[f32], n: usize) {
        assert!(n.is_multiple_of(BLOCK) && x.len().is_multiple_of(n));
        (self.width, self.len) = (n / BLOCK, x.len() / BLOCK);
        let blocks = self.blocks[..self.len].par_iter_mut();
        blocks
            .zip(x.par_chunks(BLOCK))
            .with_min_len(64)
            .for_each(|(b, x)| {
                let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                b.d = max / 127.0;
                for (q, v) in b.q.iter_mut().zip(x) {
                    *q = (v * inv).round() as i8;
                }
                for (sum, q) in b.sums.iter_mut().zip(b.q.as_chunks::<32>().0) {
                    *sum = q.iter().map(|&v| v as i32).sum();
                }
            });
    }
}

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
    let row_bytes = x.width * BLOCK_BYTES;
    let n_rows = w.len() / row_bytes;
    assert!(w.len() == n_rows * row_bytes && y.len() == n_rows * x.len / x.width);
    let out = SharedMut(y.as_mut_ptr());
    w.par_chunks(ROWS_PER_TASK * row_bytes)
        .enumerate()
        .for_each(|(task, rows)| {
            for (c, vecs) in x.blocks[..x.len].chunks(VECS * x.width).enumerate() {
                for (r, row) in rows.chunks_exact(row_bytes).enumerate() {
                    for (b, vec) in vecs.chunks_exact(x.width).enumerate() {
                        let i = (c * VECS + b) * n_rows + task * ROWS_PER_TASK + r;
                        // SAFETY: in bounds by the assert; `i` is unique to (row, vector).
                        unsafe { out.write(i, dot_q4_k(row, vec)) };
                    }
                }
            }
        });
}

/// View F32 tensor data, without copying.
pub fn floats(bytes: &[u8]) -> &[f32] {
    // SAFETY: any bit pattern is a valid f32.
    let (before, floats, after) = unsafe { bytes.align_to() };
    assert!(before.is_empty() && after.is_empty(), "misaligned tensor");
    floats
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Separate sums, so that the compiler can use SIMD.
    let mut acc = [0.0f32; 16];
    for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for i in 0..16 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum()
}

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

/// RoPE on consecutive pairs (llama.cpp's "NORM" layout, which the GGUF's Q/K
/// weights are permuted for). Each `dim` values belong to one position.
pub fn rope(x: &mut [f32], dim: usize, head_dim: usize, pos: usize, theta: f32) {
    for (b, x) in x.chunks_exact_mut(dim).enumerate() {
        for i in 0..head_dim / 2 {
            let freq = theta.powf(-(i as f32) * (2.0 / head_dim as f32));
            let (s, c) = ((pos + b) as f32 * freq).sin_cos();
            for head in x.chunks_exact_mut(head_dim) {
                let (x0, x1) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = x0 * c - x1 * s;
                head[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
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
    let mut scores = [0.0f32; crate::model::MAX_SEQ];
    let scores = &mut scores[..len];
    let scale = 1.0 / (q.len() as f32).sqrt();
    for (s, k) in scores.iter_mut().zip(keys.chunks(stride)) {
        *s = dot(q, &k[..q.len()]) * scale;
    }
    let max = scores.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
    scores.iter_mut().for_each(|s| *s = (*s - max).exp());
    let sum: f32 = scores.iter().sum();
    out.fill(0.0);
    for (s, v) in scores.iter().zip(values.chunks(stride)) {
        out.iter_mut().zip(v).for_each(|(o, v)| *o += s / sum * v);
    }
}
