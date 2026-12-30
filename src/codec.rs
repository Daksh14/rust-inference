//! Packed four-bit latent codes used by the KV cache codec.

use anyhow::{Result, ensure};
use std::io::{Cursor, Read};
use std::path::Path;
use std::process::Command;

pub struct LinearCodecLayer {
    pub width: usize,
    pub rank: usize,
    pub encoder: Vec<f32>,
    pub decoder: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct SharedCodec {
    pub rank: usize,
    pub layers: Vec<LinearCodecLayer>,
    pub indices: Vec<Vec<usize>>,
}

/// The folded artifact written by KVBits' runtime Codec.save().
/// Matrices retain their source layouts so Metal can bind them without rebuilding
/// the whitening transforms at inference time.
pub struct FoldedKvBits {
    pub rank: usize,
    pub layer_rank: usize,
    pub global_rank: usize,
    pub levels: usize,
    pub kv_heads: usize,
    pub query_heads: usize,
    pub head_dim: usize,
    pub sinks: usize,
    pub window: usize,
    pub block: usize,
    pub cyclic: bool,
    pub theta: f32,
    pub inv_freq: Vec<f32>,
    pub encoder_bias: Vec<f32>,
    pub layers: Vec<FoldedKvBitsLayer>,
}

pub struct FoldedKvBitsLayer {
    pub encoder: Vec<f32>,
    pub encoder_scale: f32,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub sk: Vec<f32>,
    pub sv: Vec<f32>,
    pub ck_folded: Vec<f32>,
    pub cv_folded: Vec<f32>,
    pub ck: Vec<f32>,
    pub cv: Vec<f32>,
    pub mu: Vec<f32>,
    pub global_half_rank: i32,
    pub start_half_rank: i32,
}

impl FoldedKvBits {
    pub fn load_pt(path: &Path) -> Result<Self> {
        let output = Command::new(python_command())
            .arg("-c")
            .arg(include_str!("../scripts/kvbits_folded_bridge.py"))
            .arg(path)
            .output()?;
        ensure!(
            output.status.success(),
            "could not read folded KVBits .pt: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut reader = Cursor::new(output.stdout);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        ensure!(
            &magic == b"KVFOLD01",
            "invalid folded KVBits bridge response"
        );
        let rank = read_u32(&mut reader)? as usize;
        let layer_rank = read_u32(&mut reader)? as usize;
        let global_rank = read_u32(&mut reader)? as usize;
        let levels = read_u32(&mut reader)? as usize;
        let kv_heads = read_u32(&mut reader)? as usize;
        let query_heads = read_u32(&mut reader)? as usize;
        let head_dim = read_u32(&mut reader)? as usize;
        let layer_count = read_u32(&mut reader)? as usize;
        let sinks = read_u32(&mut reader)? as usize;
        let window = read_u32(&mut reader)? as usize;
        let block = read_u32(&mut reader)? as usize;
        let cyclic = read_u32(&mut reader)? != 0;
        let mut theta_bytes = [0; 4];
        reader.read_exact(&mut theta_bytes)?;
        let theta = f32::from_le_bytes(theta_bytes);
        ensure!(
            rank > 0
                && rank.is_multiple_of(2)
                && layer_rank > 0
                && layer_rank.is_multiple_of(2)
                && layer_rank <= rank,
            "invalid folded KVBits code ranks"
        );
        ensure!(levels == 16, "only the KVBits 4-bit codebook is supported");
        ensure!(
            layer_count == 52 && kv_heads == 2 && head_dim == 128 && query_heads == 32,
            "folded codec dimensions do not match Muse Glimmer 1.5-30B"
        );
        let inv_freq = read_f32_vec(&mut reader)?;
        let encoder_bias = read_f32_vec(&mut reader)?;
        ensure!(
            encoder_bias.len() == rank,
            "folded codec encoder bias shape mismatch"
        );
        let mut layers = Vec::with_capacity(layer_count);
        for layer_index in 0..layer_count {
            let encoder = read_f32_vec(&mut reader)?;
            let mut scale = [0; 4];
            reader.read_exact(&mut scale)?;
            let encoder_scale = f32::from_le_bytes(scale);
            let wk = read_f32_vec(&mut reader)?;
            let wv = read_f32_vec(&mut reader)?;
            let sk = read_f32_vec(&mut reader)?;
            let sv = read_f32_vec(&mut reader)?;
            let ck_folded = read_f32_vec(&mut reader)?;
            let cv_folded = read_f32_vec(&mut reader)?;
            let ck = read_f32_vec(&mut reader)?;
            let cv = read_f32_vec(&mut reader)?;
            let mu = read_f32_vec(&mut reader)?;
            let mut band = [0; 8];
            reader.read_exact(&mut band)?;
            let global_half_rank = i32::from_le_bytes(band[0..4].try_into()?);
            let start_half_rank = i32::from_le_bytes(band[4..8].try_into()?);
            let expected_decoder = kv_heads * head_dim * layer_rank;
            ensure!(
                encoder.len() == 2 * expected_decoder,
                "layer {layer_index} folded encoder shape mismatch"
            );
            ensure!(
                wk.len() == expected_decoder && wv.len() == expected_decoder,
                "layer {layer_index} folded decoder shape mismatch"
            );
            ensure!(
                sk.len() == kv_heads && sv.len() == kv_heads,
                "layer {layer_index} head scale shape mismatch"
            );
            for (name, values) in [
                ("cK_f", &ck_folded),
                ("cV_f", &cv_folded),
                ("cK", &ck),
                ("cV", &cv),
                ("mu", &mu),
            ] {
                ensure!(
                    values.len() == kv_heads * head_dim,
                    "layer {layer_index} {name} shape mismatch"
                );
            }
            ensure!(
                encoder_scale.is_finite(),
                "layer {layer_index} encoder scale is not finite"
            );
            layers.push(FoldedKvBitsLayer {
                encoder,
                encoder_scale,
                wk,
                wv,
                sk,
                sv,
                ck_folded,
                cv_folded,
                ck,
                cv,
                mu,
                global_half_rank,
                start_half_rank,
            });
        }
        ensure!(
            reader.position() as usize == reader.get_ref().len(),
            "unexpected trailing bytes in folded KVBits artifact"
        );
        ensure!(
            theta.is_finite() && theta > 0.0,
            "invalid KVBits RoPE theta"
        );
        ensure!(
            inv_freq.is_empty() || inv_freq.len() == head_dim / 2,
            "folded codec inv_freq shape mismatch"
        );
        Ok(Self {
            rank,
            layer_rank,
            global_rank,
            levels,
            kv_heads,
            query_heads,
            head_dim,
            sinks,
            window,
            block,
            cyclic,
            theta,
            inv_freq,
            encoder_bias,
            layers,
        })
    }

    pub fn begin_token(&self) -> Vec<f32> {
        self.encoder_bias.clone()
    }

    pub fn encode_layer(
        &self,
        layer_index: usize,
        position: usize,
        key: &[f32],
        value: &[f32],
        latent: &mut [f32],
    ) -> Result<()> {
        let layer = self
            .layers
            .get(layer_index)
            .ok_or_else(|| anyhow::anyhow!("KVBits layer out of range"))?;
        let width = self.kv_heads * self.head_dim;
        ensure!(
            key.len() == width && value.len() == width && latent.len() == self.rank,
            "KVBits encoder input shape mismatch"
        );
        let offset = if crate::model::uses_rope(layer_index) {
            self.rope_offset(&layer.mu, position)
        } else {
            vec![0.0; key.len()]
        };
        let stride = self.rank / 2;
        let g2 = layer.global_half_rank.max(0) as usize;
        let b2 = self.layer_rank / 2 - g2;
        for local_byte in 0..g2 + b2 {
            let code_byte = if local_byte < g2 {
                local_byte
            } else {
                g2 + (layer.start_half_rank.max(0) as usize - g2 + local_byte - g2) % (stride - g2)
            };
            for half in 0..2 {
                let local = local_byte * 2 + half;
                let global = code_byte * 2 + half;
                let mut contribution = 0.0f32;
                for i in 0..width {
                    let k = key[i] - offset[i];
                    contribution += k * layer.encoder[i * self.layer_rank + local];
                    contribution += value[i] * layer.encoder[(width + i) * self.layer_rank + local];
                }
                latent[global] += contribution * layer.encoder_scale;
            }
        }
        Ok(())
    }

    pub fn pack_token(&self, latent: &[f32], packed: &mut [u8]) -> Result<()> {
        ensure!(
            latent.len() == self.rank && packed.len() == self.rank / 2,
            "KVBits packed token shape mismatch"
        );
        for (i, pair) in latent.chunks_exact(2).enumerate() {
            let lo = (((pair[0] + 15.0) / 2.0).round_ties_even().clamp(0.0, 15.0)) as u8;
            let hi = (((pair[1] + 15.0) / 2.0).round_ties_even().clamp(0.0, 15.0)) as u8;
            packed[i] = lo | (hi << 4);
        }
        Ok(())
    }

    pub fn attend(
        &self,
        layer_index: usize,
        position: usize,
        query: &[f32],
        codes: &[u8],
        exact_keys: &[f32],
        exact_values: &[f32],
    ) -> Result<Vec<f32>> {
        let layer = self
            .layers
            .get(layer_index)
            .ok_or_else(|| anyhow::anyhow!("KVBits layer out of range"))?;
        let (d, hkv, hq, rank) = (
            self.head_dim,
            self.kv_heads,
            self.query_heads,
            self.layer_rank,
        );
        let width = hkv * d;
        ensure!(query.len() == hq * d, "KVBits query shape mismatch");
        ensure!(
            exact_keys.len() == exact_values.len() && exact_keys.len().is_multiple_of(width),
            "KVBits exact cache shape mismatch"
        );
        let exact_len = exact_keys.len() / width;
        let code_stride = self.rank / 2;
        ensure!(
            codes.len().is_multiple_of(code_stride),
            "KVBits code cache shape mismatch"
        );
        let code_count = codes.len() / code_stride;
        let g = hq / hkv;
        let scale = std::f32::consts::LOG2_E / (d as f32).sqrt();
        let mut output = vec![0.0f32; hq * d];
        let code_start = self.sinks;
        let code_end = position
            .saturating_sub(self.window)
            .saturating_add(1)
            .min(code_count);
        ensure!(
            code_end >= code_start || code_count == 0,
            "KVBits code range is inconsistent with current position"
        );
        let g2 = layer.global_half_rank.max(0) as usize;
        let b2 = rank / 2 - g2;
        let local_len = code_stride - g2;
        let mut z = vec![0.0f32; rank];
        let mut scores = Vec::with_capacity(code_end.saturating_sub(code_start) + exact_len);
        for head in 0..hq {
            let kv = head / g;
            let q = &query[head * d..(head + 1) * d];
            let mut qh = vec![0.0f32; rank];
            for r in 0..rank {
                let mut sum = 0.0;
                for i in 0..d {
                    sum += q[i] * layer.sk[kv] * layer.wk[(kv * d + i) * rank + r];
                }
                qh[r] = sum;
            }
            scores.clear();
            for token in code_start..code_end {
                self.unpack_layer_row(
                    &codes[token * code_stride..(token + 1) * code_stride],
                    g2,
                    b2,
                    layer.start_half_rank.max(0) as usize,
                    local_len,
                    &mut z,
                );
                let mut score = 0.0;
                for r in 0..rank {
                    score += qh[r] * z[r];
                }
                for i in 0..d {
                    score += q[i] * layer.ck_folded[kv * d + i];
                }
                if crate::model::uses_rope(layer_index) {
                    let offset = self.rope_offset(&layer.mu, token);
                    for i in 0..d {
                        score += q[i] * scale * offset[kv * d + i];
                    }
                }
                scores.push(score);
            }
            for token in 0..exact_len {
                let k = &exact_keys[token * width + kv * d..token * width + (kv + 1) * d];
                scores.push(q.iter().zip(k).map(|(a, b)| a * b * scale).sum());
            }
            let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denom: f32 = scores.iter().map(|s| (s - top).exp2()).sum();
            ensure!(
                denom.is_finite() && denom > 0.0,
                "invalid KVBits softmax normalization"
            );
            let mut latent_value = vec![0.0f32; rank];
            let mut coded_mass = 0.0f32;
            for token in code_start..code_end {
                let p = (scores[token - code_start] - top).exp2() / denom;
                coded_mass += p;
                self.unpack_layer_row(
                    &codes[token * code_stride..(token + 1) * code_stride],
                    g2,
                    b2,
                    layer.start_half_rank.max(0) as usize,
                    local_len,
                    &mut z,
                );
                for r in 0..rank {
                    latent_value[r] += p * z[r];
                }
            }
            for i in 0..d {
                let mut value = coded_mass * layer.cv_folded[kv * d + i];
                for r in 0..rank {
                    value += latent_value[r] * layer.wv[(kv * rank + r) * d + i] * layer.sv[kv];
                }
                for token in 0..exact_len {
                    value += (scores[code_end - code_start + token] - top).exp2() / denom
                        * exact_values[token * width + kv * d + i];
                }
                output[head * d + i] = value;
            }
        }
        Ok(output)
    }

    fn unpack_layer_row(
        &self,
        packed: &[u8],
        g2: usize,
        b2: usize,
        start: usize,
        local_len: usize,
        output: &mut [f32],
    ) {
        let mut selected = Vec::with_capacity(g2 + b2);
        selected.extend(0..g2);
        selected.extend((0..b2).map(|i| g2 + (start - g2 + i) % local_len));
        let half = self.layer_rank / 2;
        for i in 0..half {
            let byte = packed[selected[i]];
            output[i] = f32::from(byte & 15) * 2.0 - 15.0;
            output[half + i] = f32::from(byte >> 4) * 2.0 - 15.0;
        }
    }

    fn rope_offset(&self, mu: &[f32], position: usize) -> Vec<f32> {
        let d = self.head_dim;
        let mut result = vec![0.0; mu.len()];
        for head in 0..self.kv_heads {
            for i in 0..d / 2 {
                let inv = self
                    .inv_freq
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| 1.0 / self.theta.powf((2 * i) as f32 / d as f32));
                let angle = position as f32 * inv;
                let (sin, cos) = angle.sin_cos();
                let a = mu[head * d + i];
                let b = mu[head * d + i + d / 2];
                result[head * d + i] = a * cos - b * sin;
                result[head * d + i + d / 2] = b * cos + a * sin;
            }
        }
        result
    }
}

impl SharedCodec {
    pub fn new(
        rank: usize,
        layers: Vec<LinearCodecLayer>,
        indices: Vec<Vec<usize>>,
    ) -> Result<Self> {
        ensure!(
            rank > 0 && rank.is_multiple_of(2),
            "shared code rank must be positive and even"
        );
        ensure!(
            layers.len() == indices.len() && !layers.is_empty(),
            "codec layer and index counts differ"
        );
        for (layer, index) in layers.iter().zip(&indices) {
            ensure!(
                layer.rank == index.len(),
                "layer-local rank does not match its code slice"
            );
            ensure!(
                index.iter().all(|&i| i < rank),
                "codec code index out of range"
            );
        }
        Ok(Self {
            rank,
            layers,
            indices,
        })
    }

    pub fn encode(&self, targets: &[&[f32]], packed: &mut [u8]) -> Result<()> {
        ensure!(
            targets.len() == self.layers.len() && packed.len() == self.rank / 2,
            "shared encode shape mismatch"
        );
        let mut latent = vec![0.0f32; self.rank];
        for ((layer, indices), target) in self.layers.iter().zip(&self.indices).zip(targets) {
            ensure!(target.len() == layer.width, "layer target width mismatch");
            for (local, &global) in indices.iter().enumerate() {
                let mut value = 0.0;
                for (i, &input) in target.iter().enumerate() {
                    value += (input - layer.bias[i]) * layer.encoder[i * layer.rank + local];
                }
                latent[global] += value;
            }
        }
        let mut quantized = vec![0i8; self.rank];
        quantize_symmetric(&latent, 16, &mut quantized)?;
        packed.copy_from_slice(&pack_codes(&quantized)?);
        Ok(())
    }

    pub fn decode_layer(&self, layer: usize, packed: &[u8], output: &mut [f32]) -> Result<()> {
        ensure!(
            packed.len() == self.rank / 2,
            "shared decode code width mismatch"
        );
        let codec = self
            .layers
            .get(layer)
            .ok_or_else(|| anyhow::anyhow!("codec layer out of range"))?;
        let indices = &self.indices[layer];
        let mut all = vec![0i8; self.rank];
        unpack_codes(packed, &mut all)?;
        let local: Vec<f32> = indices.iter().map(|&index| f32::from(all[index])).collect();
        codec.decode(&local, output)
    }

    pub fn load_heal_pt(codec_path: &Path, frame_path: &Path) -> Result<Self> {
        let output = Command::new(python_command())
            .arg("-c")
            .arg(include_str!("../scripts/kvbits_pt_bridge.py"))
            .arg(codec_path)
            .arg(frame_path)
            .output()?;
        ensure!(
            output.status.success(),
            "could not read KVBits .pt files: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut reader = Cursor::new(output.stdout);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        ensure!(&magic == b"KVBITS02", "invalid KVBits bridge response");
        let rank = read_u32(&mut reader)? as usize;
        let layer_rank = read_u32(&mut reader)? as usize;
        let global_rank = read_u32(&mut reader)? as usize;
        let levels = read_u32(&mut reader)?;
        let cyclic = read_u32(&mut reader)? != 0;
        let layer_count = read_u32(&mut reader)? as usize;
        let width = read_u32(&mut reader)? as usize;
        ensure!(levels == 16, "only 4-bit KVBits artifacts are supported");
        let indices = band_indices(layer_count, rank, layer_rank, global_rank, cyclic)?;
        let mut layers = Vec::with_capacity(layer_count);
        for (layer_index, layer_indices) in indices.iter().enumerate() {
            let encoder = read_f32_vec(&mut reader)?;
            let decoder = read_f32_vec(&mut reader)?;
            let bias = read_f32_vec(&mut reader)?;
            ensure!(
                encoder.len() == width * layer_indices.len(),
                "layer {layer_index} encoder shape mismatch"
            );
            ensure!(
                decoder.len() == layer_indices.len() * width,
                "layer {layer_index} decoder shape mismatch"
            );
            ensure!(
                bias.len() == width,
                "layer {layer_index} bias shape mismatch"
            );
            layers.push(LinearCodecLayer::new(
                width,
                layer_indices.len(),
                encoder,
                decoder,
                bias,
            )?);
        }
        Self::new(rank, layers, indices)
    }
}

fn python_command() -> std::ffi::OsString {
    if let Some(python) = std::env::var_os("KVBITS_PYTHON") {
        return python;
    }
    let local = Path::new(".venv-kvbits312/bin/python");
    if local.is_file() {
        local.as_os_str().to_owned()
    } else {
        "python3".into()
    }
}

fn read_u32(reader: &mut impl Read) -> Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_f32_vec(reader: &mut impl Read) -> Result<Vec<f32>> {
    let mut count = [0; 8];
    reader.read_exact(&mut count)?;
    let count = usize::try_from(u64::from_le_bytes(count))?;
    let bytes_len = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("codec tensor too large"))?;
    let mut bytes = vec![0; bytes_len];
    reader.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]]))
        .collect())
}

fn band_indices(
    layers: usize,
    rank: usize,
    layer_rank: usize,
    global: usize,
    cyclic: bool,
) -> Result<Vec<Vec<usize>>> {
    ensure!(
        layers > 0 && rank > 0 && layer_rank > 0,
        "invalid KVBits band dimensions"
    );
    if layer_rank >= rank {
        return Ok(vec![(0..rank).collect(); layers]);
    }
    let local_rank = layer_rank
        .checked_sub(global)
        .ok_or_else(|| anyhow::anyhow!("global code rank exceeds layer rank"))?;
    let local_len = rank - global;
    let span = local_len
        .checked_sub(local_rank)
        .ok_or_else(|| anyhow::anyhow!("layer rank exceeds global rank"))?;
    ensure!(
        global % 64 == 0 && local_rank % 64 == 0,
        "KVBits band sizes must align to 64"
    );
    let mut result = Vec::with_capacity(layers);
    for layer in 0..layers {
        let start = if cyclic {
            global
                + (((layer as f64 * local_len as f64 / layers as f64 / 64.0).round_ties_even()
                    as usize)
                    * 64)
                    % local_len
        } else if layers == 1 {
            global
        } else {
            global
                + ((layer as f64 * span as f64 / (layers - 1) as f64 / 64.0).round_ties_even()
                    as usize)
                    * 64
        };
        let mut ix: Vec<_> = (0..global).collect();
        for offset in 0..local_rank {
            ix.push(global + (start - global + offset) % local_len);
        }
        result.push(ix);
    }
    Ok(result)
}

pub struct PackedCodeCache {
    rank: usize,
    rows: usize,
    data: Vec<u8>,
}

pub struct ExactKvWindow {
    width: usize,
    sinks: usize,
    window: usize,
    seen: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub struct HybridKvCache {
    pub exact: ExactKvWindow,
    pub codes: PackedCodeCache,
    exact_prefix: usize,
}

impl HybridKvCache {
    pub fn new(
        width: usize,
        rank: usize,
        capacity: usize,
        sinks: usize,
        window: usize,
    ) -> Result<Self> {
        Ok(Self {
            exact: ExactKvWindow::new(width, sinks, window)?,
            codes: PackedCodeCache::new(rank, capacity)?,
            exact_prefix: sinks,
        })
    }

    pub fn push_exact(&mut self, key: &[f32], value: &[f32]) -> Result<()> {
        self.exact.push(key, value)
    }

    pub fn push_code(&mut self, code: &[i8]) -> Result<()> {
        self.codes.push(code)
    }

    pub fn exact_prefix(&self) -> usize {
        self.exact_prefix.min(self.exact.len())
    }
}

impl ExactKvWindow {
    pub fn new(width: usize, sinks: usize, window: usize) -> Result<Self> {
        ensure!(
            width > 0 && window > 0,
            "KV width and window must be positive"
        );
        let slots = sinks
            .checked_add(window)
            .ok_or_else(|| anyhow::anyhow!("KV capacity overflow"))?;
        Ok(Self {
            width,
            sinks,
            window,
            seen: 0,
            keys: vec![0.0; slots * width],
            values: vec![0.0; slots * width],
        })
    }

    pub fn push(&mut self, key: &[f32], value: &[f32]) -> Result<()> {
        ensure!(
            key.len() == self.width && value.len() == self.width,
            "KV vector width mismatch"
        );
        let slot = if self.seen < self.sinks {
            self.seen
        } else {
            self.sinks + (self.seen - self.sinks) % self.window
        };
        let start = slot * self.width;
        self.keys[start..start + self.width].copy_from_slice(key);
        self.values[start..start + self.width].copy_from_slice(value);
        self.seen += 1;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.seen
    }
    pub fn capacity(&self) -> usize {
        self.sinks + self.window
    }
    pub fn exact_keys(&self) -> &[f32] {
        &self.keys
    }
    pub fn exact_values(&self) -> &[f32] {
        &self.values
    }
}

impl PackedCodeCache {
    pub fn new(rank: usize, capacity: usize) -> Result<Self> {
        ensure!(
            rank > 0 && rank.is_multiple_of(2),
            "packed code rank must be positive and even"
        );
        Ok(Self {
            rank,
            rows: 0,
            data: vec![0; capacity * (rank / 2)],
        })
    }

    pub fn push(&mut self, code: &[i8]) -> Result<()> {
        ensure!(code.len() == self.rank, "packed cache rank mismatch");
        let stride = self.rank / 2;
        ensure!(self.rows < self.data.len() / stride, "packed cache is full");
        let packed = pack_codes(code)?;
        self.push_packed(&packed)
    }

    pub fn push_packed(&mut self, packed: &[u8]) -> Result<()> {
        let stride = self.rank / 2;
        ensure!(packed.len() == stride, "packed cache row width mismatch");
        ensure!(self.rows < self.data.len() / stride, "packed cache is full");
        let start = self.rows * stride;
        self.data[start..start + stride].copy_from_slice(&packed);
        self.rows += 1;
        Ok(())
    }

    pub fn row(&self, index: usize, output: &mut [i8]) -> Result<()> {
        ensure!(
            index < self.rows && output.len() == self.rank,
            "packed cache row out of range"
        );
        let stride = self.rank / 2;
        unpack_codes(&self.data[index * stride..(index + 1) * stride], output)
    }

    pub fn packed_bytes(&self) -> usize {
        self.rows * self.rank / 2
    }
    pub fn len(&self) -> usize {
        self.rows
    }
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }
}

impl LinearCodecLayer {
    pub fn new(
        width: usize,
        rank: usize,
        encoder: Vec<f32>,
        decoder: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self> {
        ensure!(encoder.len() == width * rank, "encoder shape mismatch");
        ensure!(decoder.len() == rank * width, "decoder shape mismatch");
        ensure!(bias.len() == width, "codec bias shape mismatch");
        Ok(Self {
            width,
            rank,
            encoder,
            decoder,
            bias,
        })
    }

    pub fn encode(&self, input: &[f32], latent: &mut [f32]) -> Result<()> {
        ensure!(
            input.len() == self.width && latent.len() == self.rank,
            "codec encode shape mismatch"
        );
        for (r, out) in latent.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (i, &value) in input.iter().enumerate() {
                sum += (value - self.bias[i]) * self.encoder[i * self.rank + r];
            }
            *out = sum;
        }
        Ok(())
    }

    pub fn decode(&self, latent: &[f32], output: &mut [f32]) -> Result<()> {
        ensure!(
            latent.len() == self.rank && output.len() == self.width,
            "codec decode shape mismatch"
        );
        for (i, out) in output.iter_mut().enumerate() {
            let mut sum = self.bias[i];
            for (r, &code) in latent.iter().enumerate() {
                sum += code * self.decoder[r * self.width + i];
            }
            *out = sum;
        }
        Ok(())
    }
}

pub fn attention_from_codes(
    query: &[f32],
    kv_head: usize,
    kv_heads: usize,
    codes: &[i8],
    decoder: &LinearCodecLayer,
    exact_keys: &[f32],
    exact_values: &[f32],
) -> Result<Vec<f32>> {
    let head_dim = query.len();
    ensure!(
        head_dim > 0 && decoder.width == 2 * kv_heads * head_dim,
        "decoder width does not match KV shape"
    );
    ensure!(
        kv_head < kv_heads && codes.len().is_multiple_of(decoder.rank),
        "invalid code rows or KV head"
    );
    ensure!(
        exact_keys.len() == exact_values.len() && exact_keys.len().is_multiple_of(head_dim),
        "exact KV shape mismatch"
    );
    let exact_len = exact_keys.len() / head_dim;
    let code_len = codes.len() / decoder.rank;
    let mut scores = Vec::with_capacity(code_len + exact_len);
    let mut decoded = vec![0.0; decoder.width];
    let mut latent = vec![0.0; decoder.rank];
    let key_start = kv_head * head_dim;
    for row in codes.chunks_exact(decoder.rank) {
        for (value, &code) in latent.iter_mut().zip(row) {
            *value = f32::from(code);
        }
        decoder.decode(&latent, &mut decoded)?;
        let score = query
            .iter()
            .zip(&decoded[key_start..key_start + head_dim])
            .map(|(q, k)| q * k)
            .sum::<f32>()
            / (head_dim as f32).sqrt();
        scores.push(score);
    }
    for key in exact_keys.chunks_exact(head_dim) {
        scores.push(
            query.iter().zip(key).map(|(q, k)| q * k).sum::<f32>() / (head_dim as f32).sqrt(),
        );
    }
    ensure!(!scores.is_empty(), "attention has no keys");
    let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities: Vec<f32> = scores
        .iter()
        .map(|score| (score - max_score).exp())
        .collect();
    let denominator = probabilities.iter().sum::<f32>();
    ensure!(
        denominator.is_finite() && denominator > 0.0,
        "invalid attention normalization"
    );
    probabilities
        .iter_mut()
        .for_each(|probability| *probability /= denominator);
    let value_start = kv_heads * head_dim + key_start;
    let mut output = vec![0.0; head_dim];
    for (index, row) in codes.chunks_exact(decoder.rank).enumerate() {
        for (value, &code) in latent.iter_mut().zip(row) {
            *value = f32::from(code);
        }
        decoder.decode(&latent, &mut decoded)?;
        let probability = probabilities[index];
        for (out, &value) in output
            .iter_mut()
            .zip(&decoded[value_start..value_start + head_dim])
        {
            *out += probability * value;
        }
    }
    for (index, value) in exact_values.chunks_exact(head_dim).enumerate() {
        let probability = probabilities[code_len + index];
        for (out, &value) in output.iter_mut().zip(value) {
            *out += probability * value;
        }
    }
    Ok(output)
}

pub fn pack_codes(values: &[i8]) -> Result<Vec<u8>> {
    ensure!(
        values.len().is_multiple_of(2),
        "4-bit code count must be even"
    );
    let mut packed = Vec::with_capacity(values.len() / 2);
    for pair in values.chunks_exact(2) {
        ensure!(
            (-15..=15).contains(&pair[0]) && pair[0] % 2 != 0,
            "code must be an odd level in [-15, 15]"
        );
        ensure!(
            (-15..=15).contains(&pair[1]) && pair[1] % 2 != 0,
            "code must be an odd level in [-15, 15]"
        );
        let lo = ((i16::from(pair[0]) + 15) / 2) as u8;
        let hi = ((i16::from(pair[1]) + 15) / 2) as u8;
        packed.push(lo | (hi << 4));
    }
    Ok(packed)
}

pub fn unpack_codes(packed: &[u8], output: &mut [i8]) -> Result<()> {
    ensure!(
        output.len() == packed.len() * 2,
        "packed and output code lengths differ"
    );
    for (byte, pair) in packed.iter().zip(output.chunks_exact_mut(2)) {
        pair[0] = ((byte & 15) as i8) * 2 - 15;
        pair[1] = ((byte >> 4) as i8) * 2 - 15;
    }
    Ok(())
}

pub fn quantize_symmetric(values: &[f32], levels: u8, output: &mut [i8]) -> Result<()> {
    ensure!(levels == 16, "only the 4-bit KVBits codebook is supported");
    ensure!(
        values.len() == output.len(),
        "quantize input and output lengths differ"
    );
    for (&value, code) in values.iter().zip(output) {
        let index = ((value + 15.0) / 2.0).round_ties_even().clamp(0.0, 15.0) as i8;
        *code = index * 2 - 15;
    }
    Ok(())
}

pub fn encode_shared_token(layers: &[(&LinearCodecLayer, &[f32])]) -> Result<Vec<u8>> {
    let first = layers
        .first()
        .ok_or_else(|| anyhow::anyhow!("no KV codec layers"))?
        .0;
    ensure!(
        first.rank.is_multiple_of(2),
        "shared code rank must be even"
    );
    let mut latent = vec![0.0f32; first.rank];
    for (layer, input) in layers {
        ensure!(layer.rank == first.rank, "shared codec ranks differ");
        ensure!(input.len() == layer.width, "layer KV target width mismatch");
        for (index, &value) in input.iter().enumerate() {
            let centered = value - layer.bias[index];
            for (rank, out) in latent.iter_mut().enumerate() {
                *out += centered * layer.encoder[index * layer.rank + rank];
            }
        }
    }
    let mut quantized = vec![0i8; first.rank];
    quantize_symmetric(&latent, 16, &mut quantized)?;
    pack_codes(&quantized)
}
