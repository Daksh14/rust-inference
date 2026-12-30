use crate::kernels::*;
use crate::model::*;
use anyhow::Result;
use rayon::prelude::*;

/// Runs the model on all CPU cores. Every buffer is allocated once, for the
/// largest batch.
pub struct Cpu {
    model: Model,
    kv: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    attn: Vec<f32>,
    attn_gate: Vec<f32>,
    ff: Vec<f32>,
    ff_up: Vec<f32>,
    input: Input,
    logits: Vec<f32>,
}

impl Cpu {
    pub fn new(m: Model) -> Self {
        let buf = |n: usize| vec![0.0f32; MAX_BATCH * n];
        Self {
            kv: vec![0.0; m.layers.len() * 2 * MAX_SEQ * m.kv_dim],
            x: buf(m.n_embd),
            h: buf(m.n_embd),
            q: buf(m.q_dim),
            attn: buf(m.q_dim),
            attn_gate: buf(m.q_dim),
            ff: buf(m.n_ff),
            ff_up: buf(m.n_ff),
            input: Input::new(MAX_BATCH * m.n_embd.max(m.n_ff).max(m.q_dim)),
            logits: vec![0.0; MAX_LOGITS * m.vocab],
            model: m,
        }
    }
}

impl Backend for Cpu {
    fn name(&self) -> &'static str {
        "CPU"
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
        &mut self.kv
    }

    fn forward(&mut self, pos: usize, tokens: &[u32], n_logits: usize) -> Result<&[f32]> {
        let s = self;
        let m = &s.model;
        let (n, hd, group, q_dim, kv_dim) = (m.n_embd, m.head_dim, m.group, m.q_dim, m.kv_dim);
        let nb = tokens.len();
        let x = &mut s.x[..nb * n];
        let h = &mut s.h[..nb * n];
        let q = &mut s.q[..nb * q_dim];
        let attn = &mut s.attn[..nb * q_dim];
        let attn_gate = &mut s.attn_gate[..nb * q_dim];
        let ff = &mut s.ff[..nb * m.n_ff];
        let ff_up = &mut s.ff_up[..nb * m.n_ff];
        let input = &mut s.input;

        let embeddings = m.file.bytes(&m.tok_embd);
        let row_bytes = embeddings.len() / m.vocab;
        for (x, &token) in x.chunks_exact_mut(n).zip(tokens) {
            dequantize(&embeddings[token as usize * row_bytes..][..row_bytes], x);
            let scale = rms_scale(x, EPS);
            x.iter_mut().for_each(|v| *v *= scale);
        }

        let kv_layers = s.kv.chunks_exact_mut(2 * MAX_SEQ * kv_dim);
        for (li, (l, kv)) in m.layers.iter().zip(kv_layers).enumerate() {
            m.store.with_layer(li, |block, _| {
                let w = |t: &Tensor| block.bytes(t);
                let norm = |t: &Tensor| floats(block.bytes(t));
                let (keys, values) = kv.split_at_mut(MAX_SEQ * kv_dim);
                let new = pos * kv_dim..(pos + nb) * kv_dim;

                // Q, gate, and K, V straight into the cache
                rmsnorm(x, h, norm(&l.attn_norm), EPS);
                input.load(h, n);
                gemm(w(&l.q), input, q);
                gemm(w(&l.attn_gate), input, attn_gate);
                gemm(w(&l.v), input, &mut values[new.clone()]);
                let k = &mut keys[new];
                gemm(w(&l.k), input, k);
                rmsnorm_in_place(q, norm(&l.q_norm), EPS);
                rmsnorm_in_place(k, norm(&l.k_norm), EPS);
                if uses_rope(li) {
                    rope(q, q_dim, hd, pos, ROPE_THETA);
                    rope(k, kv_dim, hd, pos, ROPE_THETA);
                }

                // attention * sigmoid(gate), one task per token and head
                let (keys, values) = (&*keys, &*values);
                attn.par_chunks_mut(hd)
                    .zip(q.par_chunks(hd))
                    .zip(attn_gate.par_chunks(hd))
                    .enumerate()
                    .with_min_len(4)
                    .for_each(|(i, ((out, q), gate))| {
                        let (b, head) = (i / (q_dim / hd), i % (q_dim / hd));
                        let offset = head / group * hd;
                        attention(
                            q,
                            &keys[offset..],
                            &values[offset..],
                            kv_dim,
                            pos + b + 1,
                            out,
                        );
                        for (o, g) in out.iter_mut().zip(gate) {
                            *o /= 1.0 + (-g).exp();
                        }
                    });
                input.load(attn, q_dim);
                gemm(w(&l.o), input, h);
                rmsnorm_in_place(h, norm(&l.post_attn_norm), POST_NORM_EPS);
                x.iter_mut().zip(&*h).for_each(|(x, h)| *x += h);

                // SwiGLU feed-forward
                rmsnorm(x, h, norm(&l.ffn_norm), EPS);
                input.load(h, n);
                gemm(w(&l.gate), input, ff);
                gemm(w(&l.up), input, ff_up);
                ff.par_iter_mut()
                    .zip(&*ff_up)
                    .with_min_len(2048)
                    .for_each(|(g, u)| *g = *g / (1.0 + (-*g).exp()) * u);
                input.load(ff, m.n_ff);
                gemm(w(&l.down), input, h);
                rmsnorm_in_place(h, norm(&l.post_ffn_norm), POST_NORM_EPS);
                x.iter_mut().zip(&*h).for_each(|(x, h)| *x += h);
                Ok(())
            })?;
        }

        let last = &mut x[(nb - n_logits) * n..];
        rmsnorm_in_place(last, floats(m.file.bytes(&m.out_norm)), EPS);
        input.load(last, n);
        let logits = &mut s.logits[..n_logits * m.vocab];
        gemm(m.store.output().bytes(&m.output), input, logits);
        Ok(logits)
    }
}
