//! Runs the model on the GPU with Metal. The CPU and GPU share memory, so the
//! weights are used where `LayerStore` put them, without a second copy.

use crate::codec::FoldedKvBits;
use crate::kernels::{dequantize, floats, rms_scale};
use crate::model::{SafeModel, *};
use crate::safetensors::SafeTensors;
use crate::weights::Block;
use anyhow::{Context, Result, anyhow, ensure};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

type Object<T> = Retained<ProtocolObject<T>>;
type Buffer = Object<dyn MTLBuffer>;
type Pipeline = Object<dyn MTLComputePipelineState>;

#[derive(Clone)]
struct MappedTensorBuffer {
    buffer: Buffer,
    offset: usize,
}

/// From this many vectors on, `matmat` is faster than `matvec`.
const MIN_MATMAT: usize = 12;
/// Threads in a SIMD group, and vectors in a `matmat` tile.
const THREADS: usize = 32;
const MAX_WORKING_SET: usize = 20 * 1024 * 1024 * 1024;

/// The device and the compiled kernels.
pub struct Metal {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    /// For 1 and for 2 vectors at once.
    matvec: [Pipeline; 2],
    matvec_bf16: [Pipeline; 2],
    matmat: Pipeline,
    norm: Pipeline,
    rope: Pipeline,
    rope_neox: Pipeline,
    qk_norm: Pipeline,
    attention: Pipeline,
    attention_bf16: Pipeline,
    store_bf16_kv: Pipeline,
    swiglu: Pipeline,
}

impl Metal {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        let source = NSString::from_str(include_str!("shaders.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| anyhow!("compile shaders: {}", e.localizedDescription()))?;
        let pipeline = |name: &str| -> Result<Pipeline> {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .with_context(|| format!("no kernel {name}"))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| anyhow!("kernel {name}: {}", e.localizedDescription()))?;
            ensure!(
                pipeline.threadExecutionWidth() == THREADS,
                "kernel {name}: unexpected SIMD width"
            );
            Ok(pipeline)
        };
        Ok(Self {
            queue: device.newCommandQueue().context("no command queue")?,
            matvec: [pipeline("matvec1")?, pipeline("matvec2")?],
            matvec_bf16: [pipeline("matvec_bf16_1")?, pipeline("matvec_bf16_2")?],
            matmat: pipeline("matmat")?,
            norm: pipeline("norm")?,
            rope: pipeline("rope")?,
            rope_neox: pipeline("rope_neox")?,
            qk_norm: pipeline("qk_norm")?,
            attention: pipeline("attention")?,
            attention_bf16: pipeline("attention_bf16")?,
            store_bf16_kv: pipeline("store_bf16_kv")?,
            swiglu: pipeline("swiglu")?,
            device,
        })
    }

    /// A zeroed buffer of `n` floats, shared with the CPU.
    fn buffer(&self, n: usize) -> Result<Buffer> {
        self.device
            .newBufferWithLength_options(n * 4, MTLResourceOptions::StorageModeShared)
            .context("allocate GPU buffer")
    }

    fn byte_buffer(&self, bytes: usize) -> Result<Buffer> {
        self.device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .context("allocate shared byte buffer")
    }

    /// A buffer that refers to the memory of `block`.
    fn wrap(&self, block: &Block) -> Result<Buffer> {
        let pages = block.pages();
        let pointer = NonNull::from(pages).cast::<c_void>();
        // SAFETY: `pages` is page-aligned, only read by the GPU, and outlives the
        // buffer: `Gpu` drops its buffers before the model.
        unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pointer,
                    pages.len(),
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .context("share weights with the GPU")
    }

    fn tensor_buffer(&self, weights: &SafeTensors, name: &str) -> Result<MappedTensorBuffer> {
        let (info, _) = weights.tensor(name)?;
        let (address, length, offset) = weights.mapped_region(info);
        let pointer =
            NonNull::new(address.cast_mut().cast::<c_void>()).context("empty BF16 tensor")?;
        unsafe {
            self.device
                .newBufferWithBytesNoCopy_length_options_deallocator(
                    pointer,
                    length,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
        }
        .map(|buffer| MappedTensorBuffer { buffer, offset })
        .context("map BF16 tensor into Metal without copying")
    }

    pub fn validate_bf16_matvec(&self) -> Result<()> {
        let weights: Vec<u16> = (0..512)
            .map(|_| half::bf16::from_f32(1.0).to_bits())
            .collect();
        let weight_bytes =
            unsafe { std::slice::from_raw_parts(weights.as_ptr().cast::<u8>(), weights.len() * 2) };
        let weight = unsafe {
            self.device.newBufferWithBytes_length_options(
                NonNull::new(weight_bytes.as_ptr().cast_mut().cast())
                    .context("empty test weights")?,
                weight_bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .context("allocate BF16 test weights")?;
        let input = self.buffer(512)?;
        let output = self.buffer(4)?;
        unsafe { contents(&input) }.copy_from_slice(&[1.0; 512]);
        let pass = Pass::new(self)?;
        pass.matmul_bf16((&weight, 0), (&input, 0), (&output, 0), (2, 256), 2);
        pass.finish()?;
        let actual = unsafe { contents(&output) };
        ensure!(
            actual == [256.0, 256.0, 256.0, 256.0],
            "BF16 Metal matvec mismatch: {actual:?}"
        );
        Ok(())
    }

    fn upload_bf16_layer(
        &self,
        model: &SafeModel,
        layer: usize,
    ) -> Result<Vec<(String, MappedTensorBuffer)>> {
        model
            .layer_tensors(layer)?
            .map(|(name, _)| Ok((name.to_owned(), self.tensor_buffer(&model.weights, name)?)))
            .collect()
    }

    pub fn validate_bf16_layer_upload(&self, model: &SafeModel, layer: usize) -> Result<usize> {
        let buffers = self.upload_bf16_layer(model, layer)?;
        Ok(buffers.len())
    }
}

/// The contents of a shared buffer.
///
/// # Safety
/// The GPU must not be using the buffer, and there must be no other reference.
#[allow(clippy::mut_from_ref)]
unsafe fn contents(buffer: &Buffer) -> &mut [f32] {
    unsafe {
        std::slice::from_raw_parts_mut(buffer.contents().cast().as_ptr(), buffer.length() / 4)
    }
}

/// The folded KVBits exact window is stored as raw BF16 words.
#[allow(clippy::mut_from_ref)]
unsafe fn u16_contents(buffer: &Buffer) -> &mut [u16] {
    unsafe {
        std::slice::from_raw_parts_mut(buffer.contents().cast().as_ptr(), buffer.length() / 2)
    }
}

/// Work being recorded for the GPU.
struct Pass<'a> {
    metal: &'a Metal,
    commands: Object<dyn MTLCommandBuffer>,
    encoder: Object<dyn MTLComputeCommandEncoder>,
}

/// A buffer and an offset in bytes.
type At<'a> = (&'a Buffer, usize);

impl<'a> Pass<'a> {
    fn new(metal: &'a Metal) -> Result<Self> {
        let commands = metal.queue.commandBuffer().context("no command buffer")?;
        let encoder = commands
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .context("no encoder")?;
        Ok(Self {
            metal,
            commands,
            encoder,
        })
    }

    /// Run the recorded work and wait for it.
    fn finish(self) -> Result<()> {
        self.encoder.endEncoding();
        self.commands.commit();
        self.commands.waitUntilCompleted();
        match self.commands.error() {
            Some(e) => Err(anyhow!("GPU: {}", e.localizedDescription())),
            None => Ok(()),
        }
    }

    /// Kernels recorded after this see the results of those before; without it,
    /// they run at the same time.
    fn barrier(&self) {
        self.encoder
            .memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    fn dispatch(
        &self,
        pipeline: &Pipeline,
        buffers: &[At],
        params: &[u32],
        groups: (usize, usize),
    ) {
        let size = |width, height| MTLSize {
            width,
            height,
            depth: 1,
        };
        self.encoder.setComputePipelineState(pipeline);
        // SAFETY: the callers pass what the kernels in shaders.metal expect.
        unsafe {
            for (i, (buffer, offset)) in buffers.iter().enumerate() {
                self.encoder
                    .setBuffer_offset_atIndex(Some(buffer), *offset, i);
            }
            if !params.is_empty() {
                self.encoder.setBytes_length_atIndex(
                    NonNull::from(params).cast(),
                    size_of_val(params),
                    buffers.len(),
                );
            }
        }
        self.encoder
            .dispatchThreadgroups_threadsPerThreadgroup(size(groups.0, groups.1), size(THREADS, 1));
    }

    /// `y[b] = W * x[b]` for `nb` vectors of `n_cols` values.
    fn matmul(&self, w: At, x: At, y: At, (n_rows, n_cols): (usize, usize), nb: usize) {
        let params = [n_rows as u32, (n_cols / 256) as u32, nb as u32];
        if nb < MIN_MATMAT {
            let paired = nb / 2 * 2;
            if paired > 0 {
                let groups = (n_rows / 2, nb / 2);
                self.dispatch(&self.metal.matvec[1], &[w, x, y], &params, groups);
            }
            if paired < nb {
                let buffers = [
                    w,
                    (x.0, x.1 + paired * n_cols * 4),
                    (y.0, y.1 + paired * n_rows * 4),
                ];
                self.dispatch(&self.metal.matvec[0], &buffers, &params, (n_rows / 2, 1));
            }
        } else {
            // SAFETY: a tile of 32 x 256 half floats, within the 32 KiB limit.
            unsafe {
                self.encoder
                    .setThreadgroupMemoryLength_atIndex(32 * 256 * 2, 0)
            };
            let groups = (n_rows / 32, nb.div_ceil(THREADS));
            self.dispatch(&self.metal.matmat, &[w, x, y], &params, groups);
        }
    }

    fn matmul_bf16(&self, w: At, x: At, y: At, (n_rows, n_cols): (usize, usize), nb: usize) {
        let params = [n_rows as u32, (n_cols / 256) as u32, nb as u32];
        let paired = nb / 2 * 2;
        if paired > 0 {
            self.dispatch(
                &self.metal.matvec_bf16[1],
                &[w, x, y],
                &params,
                (n_rows / 2, paired / 2),
            );
        }
        if paired < nb {
            let buffers = [
                w,
                (x.0, x.1 + paired * n_cols * 4),
                (y.0, y.1 + paired * n_rows * 4),
            ];
            self.dispatch(
                &self.metal.matvec_bf16[0],
                &buffers,
                &params,
                (n_rows / 2, 1),
            );
        }
    }

    /// RMSNorm of `count` vectors of length `n`, stored in `y` or added to it.
    fn norm(&self, x: At, w: At, y: At, (n, count): (usize, usize), eps: f32, add: bool) {
        let params = [n as u32, eps.to_bits(), add as u32];
        self.dispatch(&self.metal.norm, &[x, w, y], &params, (count, 1));
    }
}

/// Results between kernels, allocated once for the largest batch.
struct Buffers {
    kv: Buffer,
    x: Buffer,
    h: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    attn_gate: Buffer,
    ff: Buffer,
    ff_up: Buffer,
    out_norm: Buffer,
    logits: Buffer,
}

pub struct Gpu {
    buffers: Buffers,
    /// The weights as buffers, by address.
    weights: RefCell<HashMap<*const u8, Buffer>>,
    metal: Metal,
    model: Model,
}

pub struct SafeGpu {
    metal: Metal,
    model: SafeModel,
    buffers: Buffers,
    codec: FoldedKvBits,
    codes: Vec<u8>,
    pending_code: Vec<f32>,
    cache_view: Vec<f32>,
}

impl SafeGpu {
    pub fn new(metal: Metal, model: SafeModel, codec: FoldedKvBits) -> Result<Self> {
        ensure!(
            codec.layers.len() == model.layers.len(),
            "KVBits codec layer count does not match model"
        );
        ensure!(
            codec.kv_heads * codec.head_dim == model.kv_dim
                && codec.query_heads * codec.head_dim == model.q_dim,
            "KVBits codec head geometry does not match model"
        );
        ensure!(
            codec.sinks == crate::kvbits::SINK_TOKENS
                && codec.window == crate::kvbits::RECENT_TOKENS,
            "KVBits codec must use {} sink and {} recent tokens",
            crate::kvbits::SINK_TOKENS,
            crate::kvbits::RECENT_TOKENS
        );
        let exact_tokens = crate::kvbits::EXACT_TOKENS;
        let cache_bytes = model.layers.len() * 2 * exact_tokens * model.kv_dim * 2;
        let codes_bytes = MAX_SEQ * codec.rank / 2;
        let codec_bytes = codec.encoder_bias.len() * 4
            + codec
                .layers
                .iter()
                .map(|layer| {
                    (layer.encoder.len()
                        + layer.wk.len()
                        + layer.wv.len()
                        + layer.ck_folded.len()
                        + layer.cv_folded.len()
                        + layer.mu.len()
                        + layer.sk.len()
                        + layer.sv.len()
                        + layer.ck.len()
                        + layer.cv.len())
                        * 4
                })
                .sum::<usize>();
        let persistent = cache_bytes
            + codes_bytes
            + codec_bytes
            + codec.rank * 4
            + (model.n_embd * 2 + model.q_dim * 3 + model.kv_dim * 2 + model.n_ff * 2) * 4
            + model.vocab * 4;
        let largest_layer = model.max_layer_bytes()?;
        let (_, lm_head) = model.weights.tensor("lm_head.weight")?;
        let peak = persistent + largest_layer.max(lm_head.len());
        ensure!(
            peak <= MAX_WORKING_SET,
            "SafeGpu working set estimate {:.2} GiB exceeds the 20 GiB cap",
            peak as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        let kv_total = cache_bytes + codes_bytes;
        eprintln!(
            "KVBits cache: rank {}, {} exact tokens ({} sinks + {} recent), {:.0} bytes/token at {} tokens; working-set estimate {:.2} GiB / 20 GiB",
            codec.rank,
            exact_tokens,
            codec.sinks,
            codec.window,
            kv_total as f64 / MAX_SEQ as f64,
            MAX_SEQ,
            peak as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        let batch = |n: usize| metal.buffer(n);
        let buffers = Buffers {
            kv: metal.byte_buffer(model.layers.len() * 2 * exact_tokens * model.kv_dim * 2)?,
            x: batch(model.n_embd)?,
            h: batch(model.n_embd)?,
            q: batch(model.q_dim)?,
            k: batch(model.kv_dim)?,
            v: batch(model.kv_dim)?,
            attn: batch(model.q_dim)?,
            attn_gate: batch(model.q_dim)?,
            ff: batch(model.n_ff)?,
            ff_up: batch(model.n_ff)?,
            out_norm: metal.buffer(model.n_embd)?,
            logits: metal.buffer(model.vocab)?,
        };
        let (_, norm) = model.weights.tensor("model.language_model.norm.weight")?;
        unsafe { contents(&buffers.out_norm) }.copy_from_slice(
            &crate::kernels::bf16_floats(norm)
                .iter()
                .map(|weight| weight + 1.0)
                .collect::<Vec<_>>(),
        );
        Ok(Self {
            metal,
            model,
            buffers,
            codec,
            codes: Vec::with_capacity(codes_bytes),
            pending_code: Vec::new(),
            cache_view: Vec::new(),
        })
    }

    fn float_buffer(&self, values: &[f32]) -> Result<Buffer> {
        let buffer = self.metal.buffer(values.len())?;
        unsafe { contents(&buffer) }.copy_from_slice(values);
        Ok(buffer)
    }

    fn run_layer<'a>(
        &'a self,
        pass: Pass<'a>,
        li: usize,
        pos: usize,
        nb: usize,
    ) -> Result<Pass<'a>> {
        let m = &self.model;
        let b = &self.buffers;
        let names = &m.layers[li];
        let loaded = self.metal.upload_bf16_layer(m, li)?;
        let get = |index: usize| -> Result<MappedTensorBuffer> {
            let name = &names[index];
            loaded
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, buffer)| buffer.clone())
                .context("uploaded Muse layer tensor missing")
        };
        let norm = |index: usize| -> Result<Buffer> {
            let (_, _, bytes) = m.layer_tensor(li, index)?;
            self.float_buffer(
                &crate::kernels::bf16_floats(bytes)
                    .iter()
                    .map(|weight| weight + 1.0)
                    .collect::<Vec<_>>(),
            )
        };
        let (attn_norm, q, k_weight, v_weight, o, attn_gate) =
            (norm(0)?, get(1)?, get(2)?, get(3)?, get(4)?, get(5)?);
        let (post_attn, ffn_norm, post_ffn) = (norm(6)?, norm(7)?, norm(8)?);
        let (gate, up, down) = (get(9)?, get(10)?, get(11)?);
        let (n, hd, q_dim, kv_dim, n_ff) = (m.n_embd, m.head_dim, m.q_dim, m.kv_dim, m.n_ff);
        let heads = q_dim / hd;
        let kv_heads = kv_dim / hd;
        let x = (&b.x, 0);
        let h = (&b.h, 0);
        let qv = (&b.q, 0);
        let attn = (&b.attn, 0);
        let gatev = (&b.attn_gate, 0);
        let ff = (&b.ff, 0);
        let ff_up = (&b.ff_up, 0);
        let exact_tokens = crate::kvbits::EXACT_TOKENS;
        let part = exact_tokens * kv_dim * 2;
        let keys = (&b.kv, 2 * li * part);
        let values = (&b.kv, (2 * li + 1) * part);
        let slot = if pos < self.codec.sinks {
            pos
        } else {
            self.codec.sinks + (pos - self.codec.sinks) % self.codec.window
        };
        let key_new = (&b.kv, keys.1 + slot * kv_dim * 2);
        let value_new = (&b.kv, values.1 + slot * kv_dim * 2);
        let key_state = (&b.k, 0);
        let value_state = (&b.v, 0);
        pass.norm(x, (&attn_norm, 0), h, (n, nb), EPS, false);
        pass.barrier();
        pass.matmul_bf16((&q.buffer, q.offset), h, qv, (q_dim, n), nb);
        pass.matmul_bf16(
            (&attn_gate.buffer, attn_gate.offset),
            h,
            gatev,
            (q_dim, n),
            nb,
        );
        pass.matmul_bf16(
            (&k_weight.buffer, k_weight.offset),
            h,
            key_state,
            (kv_dim, n),
            nb,
        );
        pass.matmul_bf16(
            (&v_weight.buffer, v_weight.offset),
            h,
            value_state,
            (kv_dim, n),
            nb,
        );
        pass.barrier();
        let q_norm = [hd as u32, EPS.to_bits(), 3.87f32.to_bits()];
        let k_norm = [hd as u32, EPS.to_bits(), 1.0f32.to_bits()];
        pass.dispatch(&self.metal.qk_norm, &[qv], &q_norm, (heads * nb, 1));
        pass.dispatch(
            &self.metal.qk_norm,
            &[key_state],
            &k_norm,
            (kv_heads * nb, 1),
        );
        pass.barrier();
        if uses_rope(li) {
            for (tensor, count) in [(qv, heads), (key_state, kv_heads)] {
                let params = [count as u32, hd as u32, pos as u32, ROPE_THETA.to_bits()];
                pass.dispatch(&self.metal.rope_neox, &[tensor], &params, (count, nb));
            }
            pass.barrier();
        }
        let store_params = [kv_dim as u32];
        pass.dispatch(
            &self.metal.store_bf16_kv,
            &[key_state, key_new],
            &store_params,
            (kv_dim / 128, 1),
        );
        pass.dispatch(
            &self.metal.store_bf16_kv,
            &[value_state, value_new],
            &store_params,
            (kv_dim / 128, 1),
        );
        pass.barrier();
        let pass = if pos < exact_tokens {
            unsafe {
                pass.encoder
                    .setThreadgroupMemoryLength_atIndex(exact_tokens * 4, 0)
            };
            let params = [heads as u32, kv_heads as u32, pos as u32];
            pass.dispatch(
                &self.metal.attention_bf16,
                &[qv, gatev, keys, values, attn],
                &params,
                (heads, nb),
            );
            pass.barrier();
            pass
        } else {
            pass.finish()?;
            let recent_start = pos
                .saturating_sub(self.codec.window - 1)
                .max(self.codec.sinks);
            let exact_len = self.codec.sinks + pos - recent_start + 1;
            let mut exact_keys = vec![0.0f32; exact_len * kv_dim];
            let mut exact_values = vec![0.0f32; exact_len * kv_dim];
            let all_cache = unsafe { u16_contents(&b.kv) };
            let layer_base = 2 * li * exact_tokens * kv_dim;
            let key_base = layer_base;
            let value_base = layer_base + exact_tokens * kv_dim;
            for token in 0..self.codec.sinks {
                let dst = token * kv_dim;
                for i in 0..kv_dim {
                    exact_keys[dst + i] = f32::from(half::bf16::from_bits(
                        all_cache[key_base + token * kv_dim + i],
                    ));
                    exact_values[dst + i] = f32::from(half::bf16::from_bits(
                        all_cache[value_base + token * kv_dim + i],
                    ));
                }
            }
            for (offset, token) in (recent_start..=pos).enumerate() {
                let ring = self.codec.sinks + (token - self.codec.sinks) % self.codec.window;
                let dst = (self.codec.sinks + offset) * kv_dim;
                for i in 0..kv_dim {
                    exact_keys[dst + i] = f32::from(half::bf16::from_bits(
                        all_cache[key_base + ring * kv_dim + i],
                    ));
                    exact_values[dst + i] = f32::from(half::bf16::from_bits(
                        all_cache[value_base + ring * kv_dim + i],
                    ));
                }
            }
            let query = unsafe { contents(&b.q) }[..q_dim].to_vec();
            let code_bytes = pos * self.codec.rank / 2;
            let attended = self.codec.attend(
                li,
                pos,
                &query,
                &self.codes[..code_bytes],
                &exact_keys,
                &exact_values,
            )?;
            let gates = unsafe { contents(&b.attn_gate) };
            let output = unsafe { contents(&b.attn) };
            for i in 0..q_dim {
                output[i] = attended[i] / (1.0 + (-gates[i]).exp());
            }
            Pass::new(&self.metal)?
        };
        pass.matmul_bf16((&o.buffer, o.offset), attn, h, (n, q_dim), nb);
        pass.barrier();
        pass.norm(h, (&post_attn, 0), x, (n, nb), POST_NORM_EPS, true);
        pass.barrier();
        pass.norm(x, (&ffn_norm, 0), h, (n, nb), EPS, false);
        pass.barrier();
        pass.matmul_bf16((&gate.buffer, gate.offset), h, ff, (n_ff, n), nb);
        pass.matmul_bf16((&up.buffer, up.offset), h, ff_up, (n_ff, n), nb);
        pass.barrier();
        pass.dispatch(
            &self.metal.swiglu,
            &[ff, ff_up],
            &[],
            (nb * n_ff / 4 / THREADS, 1),
        );
        pass.barrier();
        pass.matmul_bf16((&down.buffer, down.offset), ff, h, (n, n_ff), nb);
        pass.barrier();
        pass.norm(h, (&post_ffn, 0), x, (n, nb), POST_NORM_EPS, true);
        pass.barrier();
        Ok(pass)
    }

    fn run(&mut self, pos: usize, nb: usize, n_logits: usize) -> Result<()> {
        for li in 0..self.model.layers.len() {
            let pass = self.run_layer(Pass::new(&self.metal)?, li, pos, nb)?;
            pass.finish()?;
            let exact_tokens = crate::kvbits::EXACT_TOKENS;
            let slot = if pos < self.codec.sinks {
                pos
            } else {
                self.codec.sinks + (pos - self.codec.sinks) % self.codec.window
            };
            let part = exact_tokens * self.model.kv_dim;
            let cache = unsafe { u16_contents(&self.buffers.kv) };
            let layer_base = 2 * li * part;
            let key = cache[layer_base + slot * self.model.kv_dim
                ..layer_base + (slot + 1) * self.model.kv_dim]
                .iter()
                .map(|&bits| f32::from(half::bf16::from_bits(bits)))
                .collect::<Vec<_>>();
            let value_base = layer_base + part;
            let value = cache[value_base + slot * self.model.kv_dim
                ..value_base + (slot + 1) * self.model.kv_dim]
                .iter()
                .map(|&bits| f32::from(half::bf16::from_bits(bits)))
                .collect::<Vec<_>>();
            self.codec
                .encode_layer(li, pos, &key, &value, &mut self.pending_code)?;
            self.model.evict_layer_pages(li)?;
        }
        let code_start = pos * self.codec.rank / 2;
        self.codes.resize(code_start + self.codec.rank / 2, 0);
        self.codec.pack_token(
            &self.pending_code,
            &mut self.codes[code_start..code_start + self.codec.rank / 2],
        )?;
        let pass = Pass::new(&self.metal)?;
        let n = self.model.n_embd;
        let last = (&self.buffers.x, (nb - n_logits) * n * 4);
        pass.norm(
            last,
            (&self.buffers.out_norm, 0),
            (&self.buffers.h, 0),
            (n, n_logits),
            EPS,
            false,
        );
        pass.barrier();
        let output = self
            .metal
            .tensor_buffer(&self.model.weights, "lm_head.weight")?;
        pass.matmul_bf16(
            (&output.buffer, output.offset),
            (&self.buffers.h, 0),
            (&self.buffers.logits, 0),
            (self.model.vocab, n),
            n_logits,
        );
        pass.finish()?;
        self.model.evict_tensor_pages("lm_head.weight")?;
        Ok(())
    }
}

impl Backend for SafeGpu {
    fn name(&self) -> &'static str {
        "M5 Metal BF16 + KVBits"
    }
    fn vocab(&self) -> usize {
        self.model.vocab
    }
    fn kv_dim(&self) -> usize {
        self.model.kv_dim
    }
    fn guesses(&self) -> usize {
        0
    }
    fn kv(&mut self) -> &mut [f32] {
        &mut self.cache_view
    }
    fn truncate_cache(&mut self, len: usize) {
        self.codes.truncate(len * self.codec.rank / 2);
    }
    fn forward(&mut self, pos: usize, tokens: &[u32], n_logits: usize) -> Result<&[f32]> {
        let (n_embd, vocab) = (self.model.n_embd, self.model.vocab);
        ensure!(
            tokens.len() <= MAX_BATCH && pos + tokens.len() <= MAX_SEQ,
            "sequence exceeds limits"
        );
        ensure!(
            n_logits == 1,
            "KVBits decode currently returns logits for the final token only"
        );
        for (index, &token) in tokens.iter().enumerate() {
            let token_pos = pos + index;
            ensure!(
                token_pos == self.codes.len() / (self.codec.rank / 2),
                "KVBits cache positions must be contiguous"
            );
            self.pending_code.clone_from(&self.codec.encoder_bias);
            let row = &mut unsafe { contents(&self.buffers.x) }[..n_embd];
            self.model.embedding(token, row)?;
            self.model
                .evict_tensor_pages("model.language_model.embed_tokens.weight")?;
            let scale = rms_scale(row, EPS);
            row.iter_mut().for_each(|value| *value *= scale);
            autoreleasepool(|_| self.run(token_pos, 1, 1))?;
        }
        Ok(&unsafe { contents(&self.buffers.logits) }[..n_logits * vocab])
    }
}

impl Gpu {
    pub fn new(metal: Metal, model: Model) -> Result<Self> {
        let m = &model;
        ensure!(
            m.head_dim == 128,
            "the attention kernel needs heads of 128 values"
        );
        let batch = |n: usize| metal.buffer(MAX_BATCH * n);
        let buffers = Buffers {
            kv: metal.buffer(m.layers.len() * 2 * MAX_SEQ * m.kv_dim)?,
            x: batch(m.n_embd)?,
            h: batch(m.n_embd)?,
            q: batch(m.q_dim)?,
            k: batch(m.kv_dim)?,
            v: batch(m.kv_dim)?,
            attn: batch(m.q_dim)?,
            attn_gate: batch(m.q_dim)?,
            ff: batch(m.n_ff)?,
            ff_up: batch(m.n_ff)?,
            out_norm: metal.buffer(m.n_embd)?,
            logits: metal.buffer(MAX_LOGITS * m.vocab)?,
        };
        // SAFETY: the buffer is new.
        unsafe { contents(&buffers.out_norm) }.copy_from_slice(floats(m.file.bytes(&m.out_norm)));
        Ok(Self {
            buffers,
            weights: RefCell::default(),
            metal,
            model,
        })
    }

    fn weights(&self, block: &Block) -> Result<Buffer> {
        let mut weights = self.weights.borrow_mut();
        let key = block.pages().as_ptr();
        if let Some(buffer) = weights.get(&key) {
            return Ok(buffer.clone());
        }
        let buffer = self.metal.wrap(block)?;
        weights.insert(key, buffer.clone());
        Ok(buffer)
    }

    /// Record one layer for `nb` tokens starting at position `pos`.
    fn layer(&self, pass: &Pass, li: usize, block: &Block, pos: usize, nb: usize) -> Result<()> {
        let (m, l, b) = (&self.model, &self.model.layers[li], &self.buffers);
        let (n, hd, q_dim, kv_dim, n_ff) = (m.n_embd, m.head_dim, m.q_dim, m.kv_dim, m.n_ff);
        let (heads, kv_heads) = (q_dim / hd, kv_dim / hd);
        let weights = self.weights(block)?;
        let w = |t: &Tensor| (&weights, block.offset(t));
        let (x, h, q) = ((&b.x, 0), (&b.h, 0), (&b.q, 0));
        let (attn, gate) = ((&b.attn, 0), (&b.attn_gate, 0));
        let (ff, ff_up) = ((&b.ff, 0), (&b.ff_up, 0));
        let part = MAX_SEQ * kv_dim * 4;
        let (keys, values) = ((&b.kv, 2 * li * part), (&b.kv, (2 * li + 1) * part));
        let new = |at: At<'_>| at.1 + pos * kv_dim * 4;
        let (k, v) = ((&b.kv, new(keys)), (&b.kv, new(values)));

        // Attention
        pass.norm(x, w(&l.attn_norm), h, (n, nb), EPS, false);
        pass.barrier();
        pass.matmul(w(&l.q), h, q, (q_dim, n), nb);
        pass.matmul(w(&l.attn_gate), h, gate, (q_dim, n), nb);
        pass.matmul(w(&l.k), h, k, (kv_dim, n), nb);
        pass.matmul(w(&l.v), h, v, (kv_dim, n), nb);
        pass.barrier();
        pass.norm(q, w(&l.q_norm), q, (hd, nb * heads), EPS, false);
        pass.norm(k, w(&l.k_norm), k, (hd, nb * kv_heads), EPS, false);
        pass.barrier();
        if uses_rope(li) {
            for (x, heads) in [(q, heads), (k, kv_heads)] {
                let params = [heads as u32, hd as u32, pos as u32, ROPE_THETA.to_bits()];
                pass.dispatch(&self.metal.rope, &[x], &params, (heads, nb));
            }
            pass.barrier();
        }
        // SAFETY: one score per position.
        unsafe {
            pass.encoder
                .setThreadgroupMemoryLength_atIndex(MAX_SEQ * 4, 0)
        };
        let params = [heads as u32, kv_heads as u32, pos as u32];
        let buffers = [q, gate, keys, values, attn];
        pass.dispatch(&self.metal.attention, &buffers, &params, (heads, nb));
        pass.barrier();
        pass.matmul(w(&l.o), attn, h, (n, q_dim), nb);
        pass.barrier();
        pass.norm(h, w(&l.post_attn_norm), x, (n, nb), POST_NORM_EPS, true);
        pass.barrier();

        // Feed-forward
        pass.norm(x, w(&l.ffn_norm), h, (n, nb), EPS, false);
        pass.barrier();
        pass.matmul(w(&l.gate), h, ff, (n_ff, n), nb);
        pass.matmul(w(&l.up), h, ff_up, (n_ff, n), nb);
        pass.barrier();
        pass.dispatch(
            &self.metal.swiglu,
            &[ff, ff_up],
            &[],
            (nb * n_ff / 4 / THREADS, 1),
        );
        pass.barrier();
        pass.matmul(w(&l.down), ff, h, (n, n_ff), nb);
        pass.barrier();
        pass.norm(h, w(&l.post_ffn_norm), x, (n, nb), POST_NORM_EPS, true);
        pass.barrier();
        Ok(())
    }

    /// Run all layers and put the logits into their buffer.
    fn run(&self, pos: usize, nb: usize, n_logits: usize) -> Result<()> {
        let (m, b) = (&self.model, &self.buffers);
        let n = m.n_embd;
        let mut pass = Pass::new(&self.metal)?;
        for li in 0..m.layers.len() {
            m.store.with_layer(li, |block, pinned| {
                self.layer(&pass, li, block, pos, nb)?;
                if !pinned {
                    // The weights are about to be replaced, so use them now.
                    std::mem::replace(&mut pass, Pass::new(&self.metal)?).finish()?;
                }
                Ok(())
            })?;
        }
        let last = (&b.x, (nb - n_logits) * n * 4);
        pass.norm(last, (&b.out_norm, 0), (&b.h, 0), (n, n_logits), EPS, false);
        pass.barrier();
        let output = m.store.output();
        let w = (&self.weights(output)?, output.offset(&m.output));
        pass.matmul(w, (&b.h, 0), (&b.logits, 0), (m.vocab, n), n_logits);
        pass.finish()
    }
}

impl Backend for Gpu {
    fn name(&self) -> &'static str {
        "GPU"
    }

    fn vocab(&self) -> usize {
        self.model.vocab
    }

    fn kv_dim(&self) -> usize {
        self.model.kv_dim
    }

    /// Processing 2 tokens takes hardly longer than 1, see `matvec`.
    fn guesses(&self) -> usize {
        1
    }

    fn kv(&mut self) -> &mut [f32] {
        // SAFETY: the GPU is idle between calls to `forward`.
        unsafe { contents(&self.buffers.kv) }
    }

    fn forward(&mut self, pos: usize, tokens: &[u32], n_logits: usize) -> Result<&[f32]> {
        let m = &self.model;
        assert!(tokens.len() <= MAX_BATCH && pos + tokens.len() <= MAX_SEQ);
        assert!(n_logits <= tokens.len().min(MAX_LOGITS));
        let embeddings = m.file.bytes(&m.tok_embd);
        let row_bytes = embeddings.len() / m.vocab;
        // SAFETY: the GPU is idle until `run`.
        let x = unsafe { contents(&self.buffers.x) };
        for (x, &token) in x.chunks_exact_mut(m.n_embd).zip(tokens) {
            dequantize(&embeddings[token as usize * row_bytes..][..row_bytes], x);
            let scale = rms_scale(x, EPS);
            x.iter_mut().for_each(|v| *v *= scale);
        }
        autoreleasepool(|_| self.run(pos, tokens.len(), n_logits))?;
        // SAFETY: `run` waited for the GPU.
        Ok(&unsafe { contents(&self.buffers.logits) }[..n_logits * m.vocab])
    }
}
