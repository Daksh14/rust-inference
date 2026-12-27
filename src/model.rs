//! What the model consists of: its dimensions and where its weights are.

use crate::gguf::{GgmlType, Gguf};
use crate::weights::LayerStore;
use anyhow::Result;
use std::ops::Range;
use std::path::Path;

// Muse Glimmer 1.5 constants (from the GGUF metadata / llama.cpp)
pub const ROPE_THETA: f32 = 500000.0;
pub const EPS: f32 = 1e-5;
/// Epsilon of the post-attention and post-FFN norms.
pub const POST_NORM_EPS: f32 = 1e-8;

/// KV cache length: prompt plus reply. The model's sliding window is 2048 tokens,
/// so it never comes into play.
pub const MAX_SEQ: usize = 1024;
/// Most tokens per forward pass.
pub const MAX_BATCH: usize = 256;
/// Most tokens per forward pass to get logits for.
pub const MAX_LOGITS: usize = 2;

/// Every 4th layer uses full attention and gets no RoPE at all.
pub fn uses_rope(layer: usize) -> bool {
    layer % 4 != 3
}

/// Where a tensor is in the model file.
pub type Tensor = Range<usize>;

pub struct Layer {
    pub attn_norm: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub attn_gate: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub post_attn_norm: Tensor,
    pub ffn_norm: Tensor,
    pub post_ffn_norm: Tensor,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

pub struct Model {
    pub n_embd: usize,
    pub n_ff: usize,
    pub head_dim: usize,
    /// Query heads per KV head.
    pub group: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub vocab: usize,
    pub file: Gguf,
    pub tok_embd: Tensor,
    pub out_norm: Tensor,
    pub output: Tensor,
    pub layers: Vec<Layer>,
    pub store: LayerStore,
}

impl Model {
    pub fn load(file: Gguf, path: &Path) -> Result<Self> {
        let dim = |name: &str, i: usize| Ok::<_, anyhow::Error>(file.tensor_info(name)?.dims[i]);
        let (q_dim, kv_dim) = (
            dim("blk.0.attn_q.weight", 1)?,
            dim("blk.0.attn_k.weight", 1)?,
        );
        let n_layer = (0..)
            .take_while(|i| {
                file.tensor_info(&format!("blk.{i}.attn_norm.weight"))
                    .is_ok()
            })
            .count();
        let layers = (0..n_layer)
            .map(|i| {
                let norm = |name| file.tensor(&format!("blk.{i}.{name}.weight"), GgmlType::F32);
                let matrix = |name| file.tensor(&format!("blk.{i}.{name}.weight"), GgmlType::Q4K);
                Ok(Layer {
                    attn_norm: norm("attn_norm")?,
                    q: matrix("attn_q")?,
                    k: matrix("attn_k")?,
                    v: matrix("attn_v")?,
                    o: matrix("attn_output")?,
                    attn_gate: matrix("attn_gate")?,
                    q_norm: norm("attn_q_norm")?,
                    k_norm: norm("attn_k_norm")?,
                    post_attn_norm: norm("post_attention_norm")?,
                    ffn_norm: norm("ffn_norm")?,
                    post_ffn_norm: norm("post_ffw_norm")?,
                    gate: matrix("ffn_gate")?,
                    up: matrix("ffn_up")?,
                    down: matrix("ffn_down")?,
                })
            })
            .collect::<Result<_>>()?;
        let ranges = (0..n_layer)
            .map(|i| file.file_range(&format!("blk.{i}.")))
            .collect::<Result<_>>()?;
        let tok_embd = file.tensor("token_embd.weight", GgmlType::Q4K)?;
        let output = match file.tensor_info("output.weight") {
            Ok(_) => file.tensor("output.weight", GgmlType::Q4K)?,
            Err(_) => tok_embd.clone(),
        };
        Ok(Self {
            n_embd: dim("token_embd.weight", 0)?,
            n_ff: dim("blk.0.ffn_gate.weight", 1)?,
            head_dim: dim("blk.0.attn_q_norm.weight", 0)?,
            group: q_dim / kv_dim,
            q_dim,
            kv_dim,
            vocab: dim("token_embd.weight", 1)?,
            store: LayerStore::open(path, ranges, &output)?,
            out_norm: file.tensor("output_norm.weight", GgmlType::F32)?,
            tok_embd,
            output,
            layers,
            file,
        })
    }
}

/// Something that can run the model.
pub trait Backend {
    fn name(&self) -> &'static str;

    fn model(&self) -> &Model;

    /// How many tokens are worth guessing per pass: every wrong guess costs the time
    /// to process it, and every right one saves a pass.
    fn guesses(&self) -> usize;

    /// Keys and values: [layer][keys, values][position][kv_head][head_dim]
    fn kv(&mut self) -> &mut [f32];

    /// Process consecutive tokens starting at position `pos`, and return the logits
    /// after each of the last `n_logits` of them.
    ///
    /// The model also scales and soft-caps its logits. Both keep their order, so
    /// picking the largest does not need them.
    fn forward(&mut self, pos: usize, tokens: &[u32], n_logits: usize) -> Result<&[f32]>;
}
