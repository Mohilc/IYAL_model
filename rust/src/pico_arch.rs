//! Phase 9: Experimental 1.58-bit Ternary Networks (`{-1, 0, +1}` base-3 5-trits/byte),
//! Structured FFN Pruning, and Matched-Budget Micro-Architecture Study (MHA vs MQA vs Shared vs Gated-SSM).

use std::collections::HashMap;
use std::path::Path;

use crate::json::{json_obj, parse_json, JsonValue};
use crate::pico::{PicoConfig, PicoLayerWeights, PicoScratch, PicoTransformerFP32};
use crate::pico_i4::{f16_to_f32, f32_to_f16};
use crate::pico_quant::{eval_backend_dataset, eval_stepper_dataset, load_test_episodes, quantize_vec_sym_i8};
use crate::tensor::{add_inplace, dot_f32_dispatch, gelu, layernorm, rmsnorm, softmax_inplace, KernelMode};

pub const ARCH_MAGIC: &[u8; 4] = b"IYLA";

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x.clamp(-30.0, 30.0)).exp())
}

/// 5 ternary trits `{-1, 0, +1}` packed per byte (`3^5 = 243 <= 255` -> `1.60 bits/weight` theoretical optimal packing).
#[derive(Debug, Clone)]
pub struct QuantMatrixTernary {
    pub rows: usize,
    pub cols: usize,
    pub bytes_per_row: usize,
    pub scales_f16: Vec<u16>,
    pub packed: Vec<u8>,
}

impl QuantMatrixTernary {
    pub fn quantize_absmean_f32(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        let bpr = cols.div_ceil(5);
        let mut scales_f16 = Vec::with_capacity(rows);
        let mut packed = vec![0u8; rows * bpr];
        let p3 = [1u8, 3u8, 9u8, 27u8, 81u8];

        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let sum_abs: f32 = row.iter().map(|v| v.abs()).sum();
            let gamma = (sum_abs / (cols.max(1) as f32)).max(1e-6);
            let s16 = f32_to_f16(gamma);
            let eff_gamma = f16_to_f32(s16).max(1e-6);
            scales_f16.push(s16);

            let dst = &mut packed[r * bpr..(r + 1) * bpr];
            for b in 0..bpr {
                let mut code = 0u8;
                for k in 0..5 {
                    let c = b * 5 + k;
                    let t_u = if c < cols {
                        let q = (row[c] / eff_gamma).round().clamp(-1.0, 1.0) as i8;
                        (q + 1) as u8 // {-1,0,+1} -> {0,1,2}
                    } else {
                        1u8 // 0 pad
                    };
                    code += t_u * p3[k];
                }
                dst[b] = code;
            }
        }

        Self { rows, cols, bytes_per_row: bpr, scales_f16, packed }
    }

    pub fn byte_size(&self) -> usize {
        self.scales_f16.len() * 2 + self.packed.len()
    }

    pub fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let sc = f16_to_f32(self.scales_f16[row]);
        let src = &self.packed[row * self.bytes_per_row..(row + 1) * self.bytes_per_row];
        let mut c = 0usize;
        for &code in src {
            let mut rem = code;
            for _ in 0..5 {
                if c >= self.cols {
                    break;
                }
                let t = (rem % 3) as i8 - 1;
                rem /= 3;
                out[c] = (t as f32) * sc;
                c += 1;
            }
        }
    }

    /// Multiplication-free ternary inner loop (`{-1, 0, +1}` becomes conditional add/subtract!).
    pub fn matvec_ternary_addsub(&self, x: &[f32], act_quant: bool, x_q_buf: &mut [i8], out: &mut [f32]) {
        let x_scale = if act_quant {
            let sc = quantize_vec_sym_i8(x, &mut x_q_buf[..self.cols]);
            if sc == 0.0 {
                out[..self.rows].fill(0.0);
                return;
            }
            sc
        } else {
            1.0
        };

        for r in 0..self.rows {
            let w_scale = f16_to_f32(self.scales_f16[r]);
            let src = &self.packed[r * self.bytes_per_row..(r + 1) * self.bytes_per_row];
            let mut c = 0usize;

            if act_quant {
                let mut acc = 0i32;
                let xq = &x_q_buf[..self.cols];
                for &code in src {
                    let mut rem = code;
                    for _ in 0..5 {
                        if c >= self.cols {
                            break;
                        }
                        let t = (rem % 3) as i8 - 1;
                        rem /= 3;
                        if t > 0 {
                            acc += xq[c] as i32;
                        } else if t < 0 {
                            acc -= xq[c] as i32;
                        }
                        c += 1;
                    }
                }
                out[r] = (acc as f32) * x_scale * w_scale;
            } else {
                let mut acc = 0.0f32;
                for &code in src {
                    let mut rem = code;
                    for _ in 0..5 {
                        if c >= self.cols {
                            break;
                        }
                        let t = (rem % 3) as i8 - 1;
                        rem /= 3;
                        if t > 0 {
                            acc += x[c];
                        } else if t < 0 {
                            acc -= x[c];
                        }
                        c += 1;
                    }
                }
                out[r] = acc * w_scale;
            }
        }
    }
}

struct TernaryLayer {
    ln1_w: Vec<f32>,
    ln1_b: Option<Vec<f32>>,
    wq: QuantMatrixTernary,
    wk: QuantMatrixTernary,
    wv: QuantMatrixTernary,
    wo: QuantMatrixTernary,
    ln2_w: Vec<f32>,
    ln2_b: Option<Vec<f32>>,
    fc1: QuantMatrixTernary,
    fc2: QuantMatrixTernary,
}

pub struct PicoTransformerTernary {
    pub cfg: PicoConfig,
    pub use_rmsnorm: bool,
    pub act_quant: bool,
    pub tok_emb: QuantMatrixTernary,
    pub pos_emb: QuantMatrixTernary,
    layers: Vec<TernaryLayer>,
    ln_f_w: Vec<f32>,
    ln_f_b: Option<Vec<f32>>,
    pub kernel_mode: KernelMode,
}

impl PicoTransformerTernary {
    pub fn from_fp32_ptq(m: &PicoTransformerFP32) -> Self {
        let (v, d, ff, ctx) = (m.cfg.vocab_size, m.cfg.d_model, m.cfg.d_ff, m.cfg.ctx_len);
        let tok_emb = QuantMatrixTernary::quantize_absmean_f32(&m.tok_emb, v, d);
        let pos_emb = QuantMatrixTernary::quantize_absmean_f32(&m.pos_emb, ctx, d);
        let layers = m
            .layers
            .iter()
            .map(|lw| TernaryLayer {
                ln1_w: lw.ln1_w.clone(),
                ln1_b: Some(lw.ln1_b.clone()),
                wq: QuantMatrixTernary::quantize_absmean_f32(&lw.wq, d, d),
                wk: QuantMatrixTernary::quantize_absmean_f32(&lw.wk, d, d),
                wv: QuantMatrixTernary::quantize_absmean_f32(&lw.wv, d, d),
                wo: QuantMatrixTernary::quantize_absmean_f32(&lw.wo, d, d),
                ln2_w: lw.ln2_w.clone(),
                ln2_b: Some(lw.ln2_b.clone()),
                fc1: QuantMatrixTernary::quantize_absmean_f32(&lw.fc1, ff, d),
                fc2: QuantMatrixTernary::quantize_absmean_f32(&lw.fc2, d, ff),
            })
            .collect();
        Self {
            cfg: m.cfg.clone(),
            use_rmsnorm: false,
            act_quant: false,
            tok_emb,
            pos_emb,
            layers,
            ln_f_w: m.ln_f_w.clone(),
            ln_f_b: Some(m.ln_f_b.clone()),
            kernel_mode: m.kernel_mode,
        }
    }

    pub fn from_arch_manifest(manifest_path: &Path) -> Result<Self, String> {
        let raw = load_arch_raw(manifest_path)?;
        let cfg = raw.cfg.clone();
        let (v, d, ff, ctx) = (cfg.vocab_size, cfg.d_model, cfg.d_ff, cfg.ctx_len);
        let tok_emb = QuantMatrixTernary::quantize_absmean_f32(raw.get("tok_emb.weight")?, v, d);
        let pos_emb = QuantMatrixTernary::quantize_absmean_f32(raw.get("pos_emb.weight")?, ctx, d);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(TernaryLayer {
                ln1_w: raw.get(&format!("blocks.{i}.ln1.weight"))?.to_vec(),
                ln1_b: None,
                wq: QuantMatrixTernary::quantize_absmean_f32(raw.get(&format!("blocks.{i}.wq.weight"))?, d, d),
                wk: QuantMatrixTernary::quantize_absmean_f32(raw.get(&format!("blocks.{i}.wk.weight"))?, d, d),
                wv: QuantMatrixTernary::quantize_absmean_f32(raw.get(&format!("blocks.{i}.wv.weight"))?, d, d),
                wo: QuantMatrixTernary::quantize_absmean_f32(raw.get(&format!("blocks.{i}.wo.weight"))?, d, d),
                ln2_w: raw.get(&format!("blocks.{i}.ln2.weight"))?.to_vec(),
                ln2_b: None,
                fc1: QuantMatrixTernary::quantize_absmean_f32(raw.get(&format!("blocks.{i}.fc1.weight"))?, ff, d),
                fc2: QuantMatrixTernary::quantize_absmean_f32(raw.get(&format!("blocks.{i}.fc2.weight"))?, d, ff),
            });
        }
        Ok(Self {
            cfg,
            use_rmsnorm: true,
            act_quant: true,
            tok_emb,
            pos_emb,
            layers,
            ln_f_w: raw.get("ln_f.weight")?.to_vec(),
            ln_f_b: None,
            kernel_mode: detect_kernel(),
        })
    }

    pub fn unique_parameter_count(&self) -> usize {
        let mut p = self.tok_emb.rows * self.tok_emb.cols + self.pos_emb.rows * self.pos_emb.cols + self.ln_f_w.len();
        if let Some(ref b) = self.ln_f_b {
            p += b.len();
        }
        for lw in &self.layers {
            p += lw.ln1_w.len()
                + lw.ln1_b.as_ref().map_or(0, Vec::len)
                + lw.wq.rows * lw.wq.cols
                + lw.wk.rows * lw.wk.cols
                + lw.wv.rows * lw.wv.cols
                + lw.wo.rows * lw.wo.cols
                + lw.ln2_w.len()
                + lw.ln2_b.as_ref().map_or(0, Vec::len)
                + lw.fc1.rows * lw.fc1.cols
                + lw.fc2.rows * lw.fc2.cols;
        }
        p
    }

    pub fn weights_bytes(&self) -> usize {
        let mut b = self.tok_emb.byte_size() + self.pos_emb.byte_size() + self.ln_f_w.len() * 4;
        if let Some(ref lb) = self.ln_f_b {
            b += lb.len() * 4;
        }
        for lw in &self.layers {
            b += lw.ln1_w.len() * 4
                + lw.ln1_b.as_ref().map_or(0, Vec::len) * 4
                + lw.wq.byte_size()
                + lw.wk.byte_size()
                + lw.wv.byte_size()
                + lw.wo.byte_size()
                + lw.ln2_w.len() * 4
                + lw.ln2_b.as_ref().map_or(0, Vec::len) * 4
                + lw.fc1.byte_size()
                + lw.fc2.byte_size();
        }
        b
    }

    fn apply_norm(&self, x: &[f32], w: &[f32], b: Option<&[f32]>, out: &mut [f32]) {
        if self.use_rmsnorm {
            rmsnorm(x, w, self.cfg.norm_eps, out);
        } else {
            layernorm(x, w, b, self.cfg.norm_eps, out);
        }
    }

    pub fn forward_token(
        &self,
        token_id: u16,
        pos: usize,
        kv: &mut crate::pico::PicoKvCache,
        scratch: &mut PicoScratch,
    ) -> Result<(), String> {
        let d = self.cfg.d_model;
        self.tok_emb.dequant_row(token_id as usize, &mut scratch.x);
        self.pos_emb.dequant_row(pos, &mut scratch.proj);
        add_inplace(&mut scratch.x, &scratch.proj);

        for (i, lw) in self.layers.iter().enumerate() {
            self.apply_norm(&scratch.x, &lw.ln1_w, lw.ln1_b.as_deref(), &mut scratch.norm_buf);
            lw.wq.matvec_ternary_addsub(&scratch.norm_buf, self.act_quant, &mut scratch.x_q, &mut scratch.q);
            let k_slot = &mut kv.k[i][pos * d..(pos + 1) * d];
            let v_slot = &mut kv.v[i][pos * d..(pos + 1) * d];
            lw.wk.matvec_ternary_addsub(&scratch.norm_buf, self.act_quant, &mut scratch.x_q, k_slot);
            lw.wv.matvec_ternary_addsub(&scratch.norm_buf, self.act_quant, &mut scratch.x_q, v_slot);

            crate::pico::causal_head_attention(&self.cfg, pos, kv, i, self.kernel_mode, scratch);
            lw.wo.matvec_ternary_addsub(&scratch.attn_out, self.act_quant, &mut scratch.x_q, &mut scratch.proj);
            add_inplace(&mut scratch.x, &scratch.proj);

            self.apply_norm(&scratch.x, &lw.ln2_w, lw.ln2_b.as_deref(), &mut scratch.norm_buf);
            lw.fc1.matvec_ternary_addsub(&scratch.norm_buf, self.act_quant, &mut scratch.x_q, &mut scratch.ff_hidden);
            for v in &mut scratch.ff_hidden {
                *v = gelu(*v);
            }
            lw.fc2.matvec_ternary_addsub(&scratch.ff_hidden, self.act_quant, &mut scratch.x_q, &mut scratch.proj);
            add_inplace(&mut scratch.x, &scratch.proj);
        }
        self.apply_norm(&scratch.x, &self.ln_f_w, self.ln_f_b.as_deref(), &mut scratch.norm_buf);
        self.tok_emb.matvec_ternary_addsub(&scratch.norm_buf, self.act_quant, &mut scratch.x_q, &mut scratch.logits);
        Ok(())
    }
}

/// Unified MQA / Shared-Layer Transformer loaded from `iyal_arch_fp32_v1`.
pub struct GeneralArchTransformer {
    pub cfg: PicoConfig,
    pub exec_layers: usize,
    pub n_kv_heads: usize,
    pub tok_emb: Vec<f32>,
    pub pos_emb: Vec<f32>,
    pub layers: Vec<PicoLayerWeights>,
    pub ln_f_w: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub kernel_mode: KernelMode,
}

impl GeneralArchTransformer {
    pub fn from_arch_manifest(manifest_path: &Path) -> Result<Self, String> {
        let raw = load_arch_raw(manifest_path)?;
        let cfg = raw.cfg.clone();
        let tok_emb = raw.get("tok_emb.weight")?.to_vec();
        let pos_emb = raw.get("pos_emb.weight")?.to_vec();

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(PicoLayerWeights {
                ln1_w: raw.get(&format!("blocks.{i}.ln1.weight"))?.to_vec(),
                ln1_b: raw.get(&format!("blocks.{i}.ln1.bias"))?.to_vec(),
                wq: raw.get(&format!("blocks.{i}.wq.weight"))?.to_vec(),
                wk: raw.get(&format!("blocks.{i}.wk.weight"))?.to_vec(),
                wv: raw.get(&format!("blocks.{i}.wv.weight"))?.to_vec(),
                wo: raw.get(&format!("blocks.{i}.wo.weight"))?.to_vec(),
                ln2_w: raw.get(&format!("blocks.{i}.ln2.weight"))?.to_vec(),
                ln2_b: raw.get(&format!("blocks.{i}.ln2.bias"))?.to_vec(),
                fc1: raw.get(&format!("blocks.{i}.fc1.weight"))?.to_vec(),
                fc2: raw.get(&format!("blocks.{i}.fc2.weight"))?.to_vec(),
            });
        }
        Ok(Self {
            cfg,
            exec_layers: raw.exec_layers,
            n_kv_heads: raw.n_kv_heads,
            tok_emb,
            pos_emb,
            layers,
            ln_f_w: raw.get("ln_f.weight")?.to_vec(),
            ln_f_b: raw.get("ln_f.bias")?.to_vec(),
            kernel_mode: detect_kernel(),
        })
    }

    pub fn unique_parameter_count(&self) -> usize {
        let mut p = self.tok_emb.len() + self.pos_emb.len() + self.ln_f_w.len() + self.ln_f_b.len();
        for lw in &self.layers {
            p += lw.ln1_w.len() + lw.ln1_b.len() + lw.wq.len() + lw.wk.len() + lw.wv.len() + lw.wo.len()
                + lw.ln2_w.len() + lw.ln2_b.len() + lw.fc1.len() + lw.fc2.len();
        }
        p
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.cfg.head_dim()
    }

    pub fn kv_cache_bytes(&self) -> usize {
        self.exec_layers * self.cfg.ctx_len * self.kv_dim() * 2 * 4
    }

    pub fn forward_token(
        &self,
        token_id: u16,
        pos: usize,
        kv_k: &mut [Vec<f32>],
        kv_v: &mut [Vec<f32>],
        s: &mut PicoScratch,
    ) -> Result<(), String> {
        let d = self.cfg.d_model;
        let kv_d = self.kv_dim();
        let nh = self.cfg.n_heads;
        let nkv = self.n_kv_heads;
        let hd = self.cfg.head_dim();
        let rep = nh / nkv.max(1);
        let scale = 1.0f32 / (hd as f32).sqrt();

        let tid = token_id as usize;
        for i in 0..d {
            s.x[i] = self.tok_emb[tid * d + i] + self.pos_emb[pos * d + i];
        }

        for step_idx in 0..self.exec_layers {
            let lw = &self.layers[step_idx % self.layers.len()];
            layernorm(&s.x, &lw.ln1_w, Some(&lw.ln1_b), self.cfg.norm_eps, &mut s.norm_buf);
            crate::tensor::matvec_f32(&lw.wq, &s.norm_buf, &mut s.q, d, d, 1, self.kernel_mode);
            crate::tensor::matvec_f32(
                &lw.wk,
                &s.norm_buf,
                &mut kv_k[step_idx][pos * kv_d..(pos + 1) * kv_d],
                kv_d,
                d,
                1,
                self.kernel_mode,
            );
            crate::tensor::matvec_f32(
                &lw.wv,
                &s.norm_buf,
                &mut kv_v[step_idx][pos * kv_d..(pos + 1) * kv_d],
                kv_d,
                d,
                1,
                self.kernel_mode,
            );

            s.attn_out.fill(0.0);
            for h in 0..nh {
                let kv_h = h / rep;
                let q_off = h * hd;
                let k_off = kv_h * hd;
                let q_h = &s.q[q_off..q_off + hd];
                let scores = &mut s.attn_scores[..=pos];
                for (t, slot) in scores.iter_mut().enumerate() {
                    let k_h = &kv_k[step_idx][t * kv_d + k_off..t * kv_d + k_off + hd];
                    *slot = dot_f32_dispatch(q_h, k_h, self.kernel_mode) * scale;
                }
                softmax_inplace(scores);
                let out_h = &mut s.attn_out[q_off..q_off + hd];
                for (t, &w) in scores.iter().enumerate() {
                    let v_h = &kv_v[step_idx][t * kv_d + k_off..t * kv_d + k_off + hd];
                    for j in 0..hd {
                        out_h[j] += w * v_h[j];
                    }
                }
            }

            crate::tensor::matvec_f32(&lw.wo, &s.attn_out, &mut s.proj, d, d, 1, self.kernel_mode);
            add_inplace(&mut s.x, &s.proj);

            layernorm(&s.x, &lw.ln2_w, Some(&lw.ln2_b), self.cfg.norm_eps, &mut s.norm_buf);
            crate::tensor::matvec_f32(&lw.fc1, &s.norm_buf, &mut s.ff_hidden, self.cfg.d_ff, d, 1, self.kernel_mode);
            for v in &mut s.ff_hidden {
                *v = gelu(*v);
            }
            crate::tensor::matvec_f32(&lw.fc2, &s.ff_hidden, &mut s.proj, d, self.cfg.d_ff, 1, self.kernel_mode);
            add_inplace(&mut s.x, &s.proj);
        }

        layernorm(&s.x, &self.ln_f_w, Some(&self.ln_f_b), self.cfg.norm_eps, &mut s.norm_buf);
        crate::tensor::matvec_f32(&self.tok_emb, &s.norm_buf, &mut s.logits, self.cfg.vocab_size, d, 1, self.kernel_mode);
        Ok(())
    }
}

struct SsmLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    w_gate: Vec<f32>,
    w_decay: Vec<f32>,
    w_val: Vec<f32>,
    w_out: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: Vec<f32>,
    fc2: Vec<f32>,
}

/// 2-layer Gated Diagonal State-Space Byte LM (`O(1)` 512 B recurrent state, ZERO KV cache!).
pub struct PicoGatedSsm {
    pub cfg: PicoConfig,
    pub tok_emb: Vec<f32>,
    layers: Vec<SsmLayer>,
    ln_f_w: Vec<f32>,
    ln_f_b: Vec<f32>,
    pub kernel_mode: KernelMode,
}

impl PicoGatedSsm {
    pub fn from_arch_manifest(manifest_path: &Path) -> Result<Self, String> {
        let raw = load_arch_raw(manifest_path)?;
        let cfg = raw.cfg.clone();
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(SsmLayer {
                ln1_w: raw.get(&format!("blocks.{i}.ln1.weight"))?.to_vec(),
                ln1_b: raw.get(&format!("blocks.{i}.ln1.bias"))?.to_vec(),
                w_gate: raw.get(&format!("blocks.{i}.w_gate.weight"))?.to_vec(),
                w_decay: raw.get(&format!("blocks.{i}.w_decay.weight"))?.to_vec(),
                w_val: raw.get(&format!("blocks.{i}.w_val.weight"))?.to_vec(),
                w_out: raw.get(&format!("blocks.{i}.w_out.weight"))?.to_vec(),
                ln2_w: raw.get(&format!("blocks.{i}.ln2.weight"))?.to_vec(),
                ln2_b: raw.get(&format!("blocks.{i}.ln2.bias"))?.to_vec(),
                fc1: raw.get(&format!("blocks.{i}.fc1.weight"))?.to_vec(),
                fc2: raw.get(&format!("blocks.{i}.fc2.weight"))?.to_vec(),
            });
        }
        Ok(Self {
            cfg,
            tok_emb: raw.get("tok_emb.weight")?.to_vec(),
            layers,
            ln_f_w: raw.get("ln_f.weight")?.to_vec(),
            ln_f_b: raw.get("ln_f.bias")?.to_vec(),
            kernel_mode: detect_kernel(),
        })
    }

    pub fn unique_parameter_count(&self) -> usize {
        let mut p = self.tok_emb.len() + self.ln_f_w.len() + self.ln_f_b.len();
        for lw in &self.layers {
            p += lw.ln1_w.len() + lw.ln1_b.len() + lw.w_gate.len() + lw.w_decay.len()
                + lw.w_val.len() + lw.w_out.len() + lw.ln2_w.len() + lw.ln2_b.len() + lw.fc1.len() + lw.fc2.len();
        }
        p
    }

    pub fn state_bytes(&self) -> usize {
        self.cfg.n_layers * self.cfg.d_model * 4
    }

    pub fn forward_token(
        &self,
        token_id: u16,
        _pos: usize,
        states: &mut [Vec<f32>],
        s: &mut PicoScratch,
    ) -> Result<(), String> {
        let d = self.cfg.d_model;
        let tid = token_id as usize;
        s.x.copy_from_slice(&self.tok_emb[tid * d..(tid + 1) * d]);

        for (i, lw) in self.layers.iter().enumerate() {
            layernorm(&s.x, &lw.ln1_w, Some(&lw.ln1_b), self.cfg.norm_eps, &mut s.norm_buf);
            // Reuse scratch buffers cleanly: `q` = r_gate, `attn_out` = decay, `proj` = v_t
            crate::tensor::matvec_f32(&lw.w_gate, &s.norm_buf, &mut s.q, d, d, 1, self.kernel_mode);
            crate::tensor::matvec_f32(&lw.w_decay, &s.norm_buf, &mut s.attn_out, d, d, 1, self.kernel_mode);
            crate::tensor::matvec_f32(&lw.w_val, &s.norm_buf, &mut s.proj, d, d, 1, self.kernel_mode);

            let st = &mut states[i];
            for j in 0..d {
                let d_t = sigmoid_f32(s.attn_out[j]);
                st[j] = d_t * st[j] + (1.0 - d_t) * s.proj[j];
            }
            crate::tensor::matvec_f32(&lw.w_out, st, &mut s.proj, d, d, 1, self.kernel_mode);
            for j in 0..d {
                s.x[j] += sigmoid_f32(s.q[j]) * s.proj[j];
            }

            layernorm(&s.x, &lw.ln2_w, Some(&lw.ln2_b), self.cfg.norm_eps, &mut s.norm_buf);
            crate::tensor::matvec_f32(&lw.fc1, &s.norm_buf, &mut s.ff_hidden, self.cfg.d_ff, d, 1, self.kernel_mode);
            for v in &mut s.ff_hidden {
                *v = gelu(*v);
            }
            crate::tensor::matvec_f32(&lw.fc2, &s.ff_hidden, &mut s.proj, d, self.cfg.d_ff, 1, self.kernel_mode);
            add_inplace(&mut s.x, &s.proj);
        }

        layernorm(&s.x, &self.ln_f_w, Some(&self.ln_f_b), self.cfg.norm_eps, &mut s.norm_buf);
        crate::tensor::matvec_f32(&self.tok_emb, &s.norm_buf, &mut s.logits, self.cfg.vocab_size, d, 1, self.kernel_mode);
        Ok(())
    }
}

/// Apply magnitude L2 structured FFN neuron pruning (`keep_ratio = 1.0 - prune_frac`) without altering `d_model`.
pub fn structured_prune_ffn(m: &PicoTransformerFP32, prune_frac: f32) -> PicoTransformerFP32 {
    let keep_ff = ((m.cfg.d_ff as f32) * (1.0 - prune_frac)).round().clamp(8.0, m.cfg.d_ff as f32) as usize;
    let d = m.cfg.d_model;
    let old_ff = m.cfg.d_ff;
    let mut out = m.clone();
    out.cfg.d_ff = keep_ff;

    for lw in &mut out.layers {
        let mut scores: Vec<(usize, f32)> = (0..old_ff)
            .map(|h| {
                let fc1_n: f32 = lw.fc1[h * d..(h + 1) * d].iter().map(|v| v * v).sum();
                let fc2_n: f32 = (0..d).map(|r| { let v = lw.fc2[r * old_ff + h]; v * v }).sum();
                (h, (fc1_n * fc2_n).sqrt())
            })
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut keep_idx: Vec<usize> = scores[..keep_ff].iter().map(|x| x.0).collect();
        keep_idx.sort_unstable();

        let mut new_fc1 = Vec::with_capacity(keep_ff * d);
        for &h in &keep_idx {
            new_fc1.extend_from_slice(&lw.fc1[h * d..(h + 1) * d]);
        }
        let mut new_fc2 = Vec::with_capacity(d * keep_ff);
        for r in 0..d {
            for &h in &keep_idx {
                new_fc2.push(lw.fc2[r * old_ff + h]);
            }
        }
        lw.fc1 = new_fc1;
        lw.fc2 = new_fc2;
    }
    out
}

pub fn evaluate_phase9_architectures(
    fp32_manifest: &Path,
    arch_dir: &Path,
    data_jsonl: &Path,
    report_out: Option<&Path>,
) -> Result<JsonValue, String> {
    let episodes = load_test_episodes(data_jsonl)?;
    let fp32 = PicoTransformerFP32::load_from_path(fp32_manifest)?;
    let fp32_eval = eval_backend_dataset(&fp32, &episodes)?;

    // 1. Structured FFN Pruning (25% neurons pruned: d_ff 128 -> 96)
    let pruned = structured_prune_ffn(&fp32, 0.25);
    let pruned_eval = eval_backend_dataset(&pruned, &episodes)?;

    // 2. Post-Training Ternary (without QAT)
    let tern_ptq = PicoTransformerTernary::from_fp32_ptq(&fp32);
    let tern_ptq_eval = eval_stepper_dataset(
        &tern_ptq.cfg,
        tern_ptq.unique_parameter_count(),
        tern_ptq.weights_bytes(),
        crate::pico::PicoKvCache::new(&tern_ptq.cfg).k.iter().map(|v| v.len() * 8).sum(),
        &episodes,
        || crate::pico::PicoKvCache::new(&tern_ptq.cfg),
        |kv| kv.clear(),
        |kv, tid, pos, sc| tern_ptq.forward_token(tid, pos, kv, sc),
    )?;

    // 3. BitNet 1.58-bit Ternary QAT
    let tern_qat = PicoTransformerTernary::from_arch_manifest(&arch_dir.join("ternary_qat.json"))?;
    let tern_qat_eval = eval_stepper_dataset(
        &tern_qat.cfg,
        tern_qat.unique_parameter_count(),
        tern_qat.weights_bytes(),
        crate::pico::PicoKvCache::new(&tern_qat.cfg).k.iter().map(|v| v.len() * 8).sum(),
        &episodes,
        || crate::pico::PicoKvCache::new(&tern_qat.cfg),
        |kv| kv.clear(),
        |kv, tid, pos, sc| tern_qat.forward_token(tid, pos, kv, sc),
    )?;

    // 4. MQA (n_kv_heads=1, d_ff=176, 86,912 params, KV=16,384 B)
    let mqa = GeneralArchTransformer::from_arch_manifest(&arch_dir.join("mqa.json"))?;
    let mqa_kv_ele = mqa.cfg.ctx_len * mqa.kv_dim();
    let mqa_eval = eval_stepper_dataset(
        &mqa.cfg,
        mqa.unique_parameter_count(),
        mqa.unique_parameter_count() * 4,
        mqa.kv_cache_bytes(),
        &episodes,
        || (vec![vec![0.0f32; mqa_kv_ele]; mqa.exec_layers], vec![vec![0.0f32; mqa_kv_ele]; mqa.exec_layers]),
        |(k, v)| { k.iter_mut().for_each(|x| x.fill(0.0)); v.iter_mut().for_each(|x| x.fill(0.0)); },
        |(k, v), tid, pos, sc| mqa.forward_token(tid, pos, k, v, sc),
    )?;

    // 5. Shared Layer (1 block x 2 depth, d_ff=384, 86,656 params)
    let shared = GeneralArchTransformer::from_arch_manifest(&arch_dir.join("shared.json"))?;
    let sh_kv_ele = shared.cfg.ctx_len * shared.kv_dim();
    let shared_eval = eval_stepper_dataset(
        &shared.cfg,
        shared.unique_parameter_count(),
        shared.unique_parameter_count() * 4,
        shared.kv_cache_bytes(),
        &episodes,
        || (vec![vec![0.0f32; sh_kv_ele]; shared.exec_layers], vec![vec![0.0f32; sh_kv_ele]; shared.exec_layers]),
        |(k, v)| { k.iter_mut().for_each(|x| x.fill(0.0)); v.iter_mut().for_each(|x| x.fill(0.0)); },
        |(k, v), tid, pos, sc| shared.forward_token(tid, pos, k, v, sc),
    )?;

    // 6. Gated Diagonal SSM (zero KV cache, 512 B state, 86,912 params)
    let ssm = PicoGatedSsm::from_arch_manifest(&arch_dir.join("gated_ssm.json"))?;
    let ssm_eval = eval_stepper_dataset(
        &ssm.cfg,
        ssm.unique_parameter_count(),
        ssm.unique_parameter_count() * 4,
        ssm.state_bytes(),
        &episodes,
        || vec![vec![0.0f32; ssm.cfg.d_model]; ssm.cfg.n_layers],
        |st| st.iter_mut().for_each(|x| x.fill(0.0)),
        |st, tid, pos, sc| ssm.forward_token(tid, pos, st, sc),
    )?;

    let report = json_obj([
        ("phase", JsonValue::Number(9.0)),
        ("dataset_rows", JsonValue::Number(episodes.len() as f64)),
        ("mha_fp32_baseline", fp32_eval),
        ("structured_pruned_ffn_25pct", pruned_eval),
        ("ternary_1_58b_ptq", tern_ptq_eval),
        ("ternary_1_58b_bitnet_qat", tern_qat_eval),
        ("transformer_mqa_nkv1", mqa_eval),
        ("transformer_shared_2x", shared_eval),
        ("gated_ssm_o1_state", ssm_eval),
    ]);

    if let Some(out) = report_out {
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        std::fs::write(out, report.to_json_string()).map_err(|e| e.to_string())?;
    }
    Ok(report)
}

struct LoadedArchRaw {
    cfg: PicoConfig,
    exec_layers: usize,
    n_kv_heads: usize,
    tensors: HashMap<String, Vec<f32>>,
}

impl LoadedArchRaw {
    fn get(&self, name: &str) -> Result<&[f32], String> {
        self.tensors.get(name).map(Vec::as_slice).ok_or_else(|| format!("Missing arch tensor '{name}'"))
    }
}

fn detect_kernel() -> KernelMode {
    let caps = crate::tensor::CpuFeatures::detect();
    if caps.avx2 && caps.fma { KernelMode::Avx2Fma } else { KernelMode::Scalar }
}

fn load_arch_raw(manifest_path: &Path) -> Result<LoadedArchRaw, String> {
    let json_str = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("Failed reading '{}': {e}", manifest_path.display()))?;
    let root = parse_json(&json_str)?;
    let meta = root.get("meta").ok_or("Missing meta")?;
    let get_u = |k: &str, d: usize| -> usize {
        meta.get(k).and_then(|v| v.as_f64()).map(|n| n as usize).unwrap_or(d)
    };
    let cfg = PicoConfig {
        vocab_size: get_u("vocab_size", 260),
        d_model: get_u("d_model", 64),
        n_layers: get_u("n_layers", 2),
        n_heads: get_u("n_heads", 4),
        d_ff: get_u("d_ff", 128),
        ctx_len: get_u("ctx_len", 64),
        tie_embeddings: true,
        norm_eps: 1e-5,
    };
    let exec_layers = get_u("exec_layers", cfg.n_layers);
    let n_kv_heads = get_u("n_kv_heads", cfg.n_heads);

    let bin_name = root.get("weights_bin").and_then(|v| v.as_str()).ok_or("Missing weights_bin")?;
    let bin_path = manifest_path.parent().unwrap_or_else(|| Path::new(".")).join(bin_name);
    let bin = std::fs::read(&bin_path).map_err(|e| format!("Failed reading '{}': {e}", bin_path.display()))?;
    if bin.len() < 8 || &bin[..4] != ARCH_MAGIC {
        return Err("Invalid IYLA arch magic".into());
    }
    let mut tensors = HashMap::new();
    for t in root.get("tensors").and_then(|v| v.as_array()).ok_or("Missing tensors")? {
        let name = t.get("name").and_then(|v| v.as_str()).ok_or("Missing tensor name")?.to_string();
        let off = t.get("offset").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let nb = t.get("nbytes").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        if off + nb > bin.len() {
            return Err(format!("Arch tensor '{name}' truncated"));
        }
        let mut vals = Vec::with_capacity(nb / 4);
        for c in bin[off..off + nb].chunks_exact(4) {
            vals.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        tensors.insert(name, vals);
    }
    Ok(LoadedArchRaw { cfg, exec_layers, n_kv_heads, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ternary_5trit_pack_and_addsub_matvec() {
        let mut w = vec![0.0f32; 4 * 64];
        for r in 0..4 {
            for c in 0..64 {
                w[r * 64 + c] = match (r + c) % 3 { 0 => 0.3, 1 => -0.3, _ => 0.0 };
            }
        }
        let qt = QuantMatrixTernary::quantize_absmean_f32(&w, 4, 64);
        assert_eq!(qt.bytes_per_row, 13); // 64 / 5 = 13 bytes per row!
        let mut x = vec![0.0f32; 64];
        for c in 0..64 {
            x[c] = ((c as f32) - 31.0) * 0.02;
        }
        let mut xq = vec![0i8; 64];
        let mut out_mul_free = vec![0.0f32; 4];
        qt.matvec_ternary_addsub(&x, false, &mut xq, &mut out_mul_free);

        let mut deq = vec![0.0f32; 64];
        for r in 0..4 {
            qt.dequant_row(r, &mut deq);
            let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            assert!((out_mul_free[r] - ref_dot).abs() < 1e-4, "row {r} mismatch");
        }
    }
}
