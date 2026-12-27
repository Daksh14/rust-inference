//! Runs the model on the GPU with Metal. The CPU and GPU share memory, so the
//! weights are used where `LayerStore` put them, without a second copy.

use crate::kernels::{dequantize, floats, rms_scale};
use crate::model::*;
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

/// From this many vectors on, `matmat` is faster than `matvec`.
const MIN_MATMAT: usize = 12;
/// Threads in a SIMD group, and vectors in a `matmat` tile.
const THREADS: usize = 32;

/// The device and the compiled kernels.
pub struct Metal {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    /// For 1 and for 2 vectors at once.
    matvec: [Pipeline; 2],
    matmat: Pipeline,
    norm: Pipeline,
    rope: Pipeline,
    attention: Pipeline,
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
            matmat: pipeline("matmat")?,
            norm: pipeline("norm")?,
            rope: pipeline("rope")?,
            attention: pipeline("attention")?,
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

    fn model(&self) -> &Model {
        &self.model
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
