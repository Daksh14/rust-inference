//! What the model consists of: its dimensions and where its weights are.

use crate::gguf::{GgmlType, Gguf};
use crate::safetensors::SafeTensors;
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
pub const MAX_SEQ: usize = 32_768;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    GgufQ4K,
    SafeTensorsBf16,
}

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
    pub weight_format: WeightFormat,
    pub file: Gguf,
    pub safetensors: Option<SafeTensors>,
    pub tok_embd: Tensor,
    pub out_norm: Tensor,
    pub output: Tensor,
    pub layers: Vec<Layer>,
    pub store: LayerStore,
}

pub struct SafeModel {
    pub weights: crate::safetensors::SafeTensors,
    pub n_embd: usize,
    pub n_ff: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub vocab: usize,
    pub layers: Vec<[String; 12]>,
}

impl SafeModel {
    pub fn open(folder: &Path) -> Result<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(folder.join("config.json"))?)?;
        let text = &config["text_config"];
        let number = |key: &str| -> Result<usize> {
            text[key]
                .as_u64()
                .map(|value| value as usize)
                .ok_or_else(|| anyhow::anyhow!("missing text_config.{key}"))
        };
        let n_embd = number("hidden_size")?;
        let n_ff = number("intermediate_size")?;
        let head_dim = number("head_dim")?;
        let n_heads = number("num_attention_heads")?;
        let n_kv_heads = number("num_key_value_heads")?;
        let n_layers = number("num_hidden_layers")?;
        let vocab = number("vocab_size")?;
        let weights = crate::safetensors::SafeTensors::open(folder)?;
        let mut layers = Vec::with_capacity(n_layers);
        for layer in 0..n_layers {
            let base = format!("model.language_model.layers.{layer}.");
            let names = [
                "input_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.gate_proj.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ];
            let tensors = names.map(|name| format!("{base}{name}"));
            for name in &tensors {
                weights.tensor(name)?;
            }
            let shape = |index: usize| {
                weights
                    .tensor_info(&tensors[index])
                    .map(|info| info.shape.as_slice())
            };
            ensure_shape(shape(0)?, &[n_embd], &tensors[0])?;
            ensure_shape(shape(1)?, &[n_heads * head_dim, n_embd], &tensors[1])?;
            ensure_shape(shape(2)?, &[n_kv_heads * head_dim, n_embd], &tensors[2])?;
            ensure_shape(shape(3)?, &[n_kv_heads * head_dim, n_embd], &tensors[3])?;
            ensure_shape(shape(4)?, &[n_embd, n_heads * head_dim], &tensors[4])?;
            ensure_shape(shape(5)?, &[n_heads * head_dim, n_embd], &tensors[5])?;
            ensure_shape(shape(6)?, &[n_embd], &tensors[6])?;
            ensure_shape(shape(7)?, &[n_embd], &tensors[7])?;
            ensure_shape(shape(8)?, &[n_embd], &tensors[8])?;
            ensure_shape(shape(9)?, &[n_ff, n_embd], &tensors[9])?;
            ensure_shape(shape(10)?, &[n_ff, n_embd], &tensors[10])?;
            ensure_shape(shape(11)?, &[n_embd, n_ff], &tensors[11])?;
            layers.push(tensors);
        }
        let (embed, _) = weights.tensor("model.language_model.embed_tokens.weight")?;
        ensure_shape(&embed.shape, &[vocab, n_embd], "token embeddings")?;
        let (norm, _) = weights.tensor("model.language_model.norm.weight")?;
        ensure_shape(&norm.shape, &[n_embd], "final norm")?;
        let (head, _) = weights.tensor("lm_head.weight")?;
        ensure_shape(&head.shape, &[vocab, n_embd], "lm head")?;
        Ok(Self {
            weights,
            n_embd,
            n_ff,
            head_dim,
            q_dim: n_heads * head_dim,
            kv_dim: n_kv_heads * head_dim,
            vocab,
            layers,
        })
    }

    pub fn layer_tensors(&self, layer: usize) -> Result<impl Iterator<Item = (&str, &[u8])>> {
        let names = self
            .layers
            .get(layer)
            .ok_or_else(|| anyhow::anyhow!("layer {layer} out of range"))?;
        let tensors = names
            .iter()
            .map(|name| {
                let (_, bytes) = self.weights.tensor(name)?;
                Ok((name.as_str(), bytes))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(tensors.into_iter())
    }

    pub fn layer_tensor(&self, layer: usize, index: usize) -> Result<(&str, &[usize], &[u8])> {
        let name = self
            .layers
            .get(layer)
            .and_then(|tensors| tensors.get(index))
            .ok_or_else(|| anyhow::anyhow!("layer tensor [{layer}][{index}] out of range"))?;
        let (info, bytes) = self.weights.tensor(name)?;
        Ok((name, &info.shape, bytes))
    }

    pub fn embedding(&self, token: u32, output: &mut [f32]) -> Result<()> {
        use half::bf16;
        let (info, bytes) = self
            .weights
            .tensor("model.language_model.embed_tokens.weight")?;
        anyhow::ensure!(
            info.shape == [self.vocab, self.n_embd],
            "embedding shape changed after model validation"
        );
        anyhow::ensure!(
            (token as usize) < self.vocab && output.len() == self.n_embd,
            "embedding lookup shape or token out of range"
        );
        let row = &bytes[token as usize * self.n_embd * 2..][..self.n_embd * 2];
        for (dst, pair) in output.iter_mut().zip(row.chunks_exact(2)) {
            *dst = bf16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32();
        }
        Ok(())
    }

    pub fn layer_bytes(&self, layer: usize) -> Result<usize> {
        self.layer_tensors(layer)
            .map(|tensors| tensors.map(|(_, bytes)| bytes.len()).sum())
    }

    pub fn max_layer_bytes(&self) -> Result<usize> {
        (0..self.layers.len())
            .map(|layer| self.layer_bytes(layer))
            .try_fold(0, |largest, size| size.map(|size| largest.max(size)))
    }

    pub fn evict_layer_pages(&self, layer: usize) -> Result<()> {
        let names = self
            .layers
            .get(layer)
            .ok_or_else(|| anyhow::anyhow!("layer {layer} out of range"))?;
        for name in names {
            let info = self.weights.tensor_info(name)?;
            self.weights.evict_mapped_region(info)?;
        }
        Ok(())
    }

    pub fn evict_tensor_pages(&self, name: &str) -> Result<()> {
        let (info, _) = self.weights.tensor(name)?;
        self.weights.evict_mapped_region(info)
    }
}

fn ensure_shape(actual: &[usize], expected: &[usize], name: &str) -> Result<()> {
    anyhow::ensure!(
        actual == expected,
        "tensor {name} has shape {actual:?}, expected {expected:?}"
    );
    Ok(())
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
            weight_format: WeightFormat::GgufQ4K,
            store: LayerStore::open(path, ranges, &output)?,
            out_norm: file.tensor("output_norm.weight", GgmlType::F32)?,
            tok_embd,
            output,
            layers,
            file,
            safetensors: None,
        })
    }

    pub fn open_safetensors(folder: &Path) -> Result<SafeTensors> {
        SafeTensors::open(folder)
    }
}

/// Something that can run the model.
pub trait Backend {
    fn name(&self) -> &'static str;

    fn vocab(&self) -> usize;

    fn kv_dim(&self) -> usize;

    /// How many tokens are worth guessing per pass: every wrong guess costs the time
    /// to process it, and every right one saves a pass.
    fn guesses(&self) -> usize;

    /// Keys and values: [layer][keys, values][position][kv_head][head_dim]
    fn kv(&mut self) -> &mut [f32];

    /// Discard cached positions after `len` when the next prompt reuses only a prefix.
    fn truncate_cache(&mut self, _len: usize) {}

    /// Process consecutive tokens starting at position `pos`, and return the logits
    /// after each of the last `n_logits` of them.
    ///
    /// The model also scales and soft-caps its logits. Both keep their order, so
    /// picking the largest does not need them.
    fn forward(&mut self, pos: usize, tokens: &[u32], n_logits: usize) -> Result<&[f32]>;
}
