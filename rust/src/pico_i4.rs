//! Phase 8: Block-Wise INT4 Weight Packing (`IYL4`), INT8 KV Cache (`PicoKvCacheI8`),
//! Static Buffer Aliasing, and QAT vs PTQ Verification.
//!
//! Block Layout (`Q4_0_SYMM`, group_size = 32):
//! - Per block of 32 weights: `1 x f16` scale (2 B) + `16 x u8` packed nibbles = `18 B / 32 w` (4.5 bpw).
//! - Signed 4-bit range `[-7..+7]` encoded with nibble bias `+8` (`1..=15` low nibble = even col, high = odd col).
//! - Activation vectors quantized per 32-element block with asymmetric midpoint-centered `i8` + exact `i32` matvec.

use std::path::Path;
use std::time::Instant;

use crate::json::{json_obj, parse_json, JsonValue};
use crate::pico::{
    causal_head_attention, forward_last_with_stepper, generate_with_stepper, kernel_label, PicoBackend,
    PicoByteTokenizer, PicoConfig, PicoGenResult, PicoKvCache, PicoSamplingConfig, PicoScratch,
    PicoTransformerFP32,
};
use crate::pico_quant::{
    dot_i8_i32_dispatch, eval_backend_dataset, eval_stepper_dataset, load_test_episodes,
    quantize_vec_asym_i8, quantize_vec_sym_i8, read_f32, read_f32_slice, read_u32, write_f32_slice,
    PicoTransformerI8,
};
use crate::safety::sha256_hex;
use crate::tensor::{add_inplace, gelu, layernorm, softmax_inplace, KernelMode};

pub const PICO_I4_MAGIC: &[u8; 4] = b"IYL4";
pub const PICO_I4_VERSION: u32 = 1;
pub const I4_BLOCK_SIZE: usize = 32;
pub const I4_PACKED_BYTES_PER_BLOCK: usize = 16;

/// Convert FP32 -> IEEE-754 binary16 (round-to-nearest-even, saturates overflow to Inf).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return sign | if mant != 0 { 0x7E00 } else { 0x7C00 };
    }
    let unbiased = exp - 127;
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = -14 - unbiased;
        let full_m = mant | 0x0080_0000;
        let sub = (full_m >> (shift + 13)) as u16;
        return sign | sub;
    }
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let round_bit = (mant >> 12) & 1;
    let mut h_mant = (mant >> 13) as u16;
    if round_bit != 0 && ((mant & 0x0FFF) != 0 || (h_mant & 1) != 0) {
        h_mant += 1;
    }
    sign | h_exp + h_mant
}

/// Convert IEEE-754 binary16 -> FP32.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant != 0 { 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[derive(Debug, Clone)]
pub struct QuantBlockMatrixI4 {
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
    pub scales_f16: Vec<u16>,
    pub packed_q: Vec<u8>,
    pub block_sums: Vec<i32>,
}

impl QuantBlockMatrixI4 {
    pub fn quantize_from_f32(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        let nb = cols.div_ceil(I4_BLOCK_SIZE);
        let total_blocks = rows * nb;
        let mut scales_f16 = Vec::with_capacity(total_blocks);
        let mut packed_q = vec![0x88u8; total_blocks * I4_PACKED_BYTES_PER_BLOCK];
        let mut block_sums = Vec::with_capacity(total_blocks);

        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            for b in 0..nb {
                let start = b * I4_BLOCK_SIZE;
                let end = (start + I4_BLOCK_SIZE).min(cols);
                let blk = &row[start..end];

                let mut amax = 0.0f32;
                for &v in blk {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let raw_scale = if amax > 1e-12 { amax / 7.0f32 } else { 0.0f32 };
                let s_f16 = f32_to_f16(raw_scale);
                let eff_scale = f16_to_f32(s_f16);
                scales_f16.push(s_f16);

                let blk_dst_off = (r * nb + b) * I4_PACKED_BYTES_PER_BLOCK;
                let mut sum_i32 = 0i32;
                for k in (0..I4_BLOCK_SIZE).step_by(2) {
                    let w0 = if k < blk.len() && eff_scale > 0.0 {
                        (blk[k] / eff_scale).round().clamp(-7.0, 7.0) as i8
                    } else {
                        0i8
                    };
                    let w1 = if k + 1 < blk.len() && eff_scale > 0.0 {
                        (blk[k + 1] / eff_scale).round().clamp(-7.0, 7.0) as i8
                    } else {
                        0i8
                    };
                    sum_i32 += w0 as i32 + w1 as i32;
                    let u0 = (w0 + 8) as u8;
                    let u1 = (w1 + 8) as u8;
                    packed_q[blk_dst_off + (k >> 1)] = (u0 & 0x0F) | ((u1 & 0x0F) << 4);
                }
                block_sums.push(sum_i32);
            }
        }

        Self {
            rows,
            cols,
            blocks_per_row: nb,
            scales_f16,
            packed_q,
            block_sums,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.scales_f16.len() * 2 + self.packed_q.len()
    }

    pub fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let nb = self.blocks_per_row;
        for b in 0..nb {
            let sc = f16_to_f32(self.scales_f16[row * nb + b]);
            let p_off = (row * nb + b) * I4_PACKED_BYTES_PER_BLOCK;
            let base_c = b * I4_BLOCK_SIZE;
            for byte_i in 0..I4_PACKED_BYTES_PER_BLOCK {
                let c0 = base_c + byte_i * 2;
                if c0 >= self.cols {
                    break;
                }
                let byte = self.packed_q[p_off + byte_i];
                let w0 = ((byte & 0x0F) as i8) - 8;
                out[c0] = (w0 as f32) * sc;
                if c0 + 1 < self.cols {
                    let w1 = ((byte >> 4) as i8) - 8;
                    out[c0 + 1] = (w1 as f32) * sc;
                }
            }
        }
    }

    /// Block-wise W4A8 integer accumulation matvec:
    /// Unpacks 4-bit nibbles into `[i8; 32]` per block and accumulates integer dot products via `dot_i8_i32_dispatch`.
    pub fn matvec_w4a8(&self, x: &[f32], x_q_buf: &mut [i8], out: &mut [f32], mode: KernelMode) {
        let nb = self.blocks_per_row;
        let mut stack_stats = [(0.0f32, 0.0f32); 64];
        let mut heap_stats = if nb > 64 { Vec::with_capacity(nb) } else { Vec::new() };
        let x_stats: &mut [(f32, f32)] = if nb <= 64 {
            &mut stack_stats[..nb]
        } else {
            heap_stats.resize(nb, (0.0, 0.0));
            &mut heap_stats
        };

        for b in 0..nb {
            let start = b * I4_BLOCK_SIZE;
            let end = (start + I4_BLOCK_SIZE).min(self.cols);
            x_stats[b] = quantize_vec_asym_i8(&x[start..end], &mut x_q_buf[start..end]);
        }

        let mut w_blk = [0i8; I4_BLOCK_SIZE];
        for r in 0..self.rows {
            let mut acc = 0.0f32;
            for b in 0..nb {
                let (scale_x, mid_x) = x_stats[b];
                if scale_x == 0.0 && mid_x == 0.0 {
                    continue;
                }
                let idx = r * nb + b;
                let scale_w = f16_to_f32(self.scales_f16[idx]);
                if scale_w == 0.0 {
                    continue;
                }
                let p_off = idx * I4_PACKED_BYTES_PER_BLOCK;
                let valid = (self.cols - b * I4_BLOCK_SIZE).min(I4_BLOCK_SIZE);
                let dot_i32 = if scale_x > 0.0 {
                    for byte_i in 0..I4_PACKED_BYTES_PER_BLOCK {
                        let byte = self.packed_q[p_off + byte_i];
                        w_blk[byte_i * 2] = ((byte & 0x0F) as i8) - 8;
                        w_blk[byte_i * 2 + 1] = ((byte >> 4) as i8) - 8;
                    }
                    let start = b * I4_BLOCK_SIZE;
                    dot_i8_i32_dispatch(&w_blk[..valid], &x_q_buf[start..start + valid], mode)
                } else {
                    0
                };
                acc += scale_w * ((dot_i32 as f32) * scale_x + mid_x * (self.block_sums[idx] as f32));
            }
            out[r] = acc;
        }
    }

    pub(crate) fn write_to_buf(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        for &sc in &self.scales_f16 {
            buf.extend_from_slice(&sc.to_le_bytes());
        }
        buf.extend_from_slice(&self.packed_q);
    }

    pub(crate) fn read_from_buf(raw: &[u8], pos: &mut usize) -> Result<Self, String> {
        let rows = read_u32(raw, pos)? as usize;
        let cols = read_u32(raw, pos)? as usize;
        let nb = cols.div_ceil(I4_BLOCK_SIZE);
        let total_blocks = rows.checked_mul(nb).ok_or("IYL4 block overflow")?;
        let scale_bytes = total_blocks.checked_mul(2).ok_or("IYL4 scale overflow")?;
        let pack_bytes = total_blocks.checked_mul(I4_PACKED_BYTES_PER_BLOCK).ok_or("IYL4 payload overflow")?;
        if *pos + scale_bytes + pack_bytes > raw.len() {
            return Err("Truncated IYL4 quantized matrix payload".into());
        }
        let mut scales_f16 = Vec::with_capacity(total_blocks);
        for _ in 0..total_blocks {
            let h = u16::from_le_bytes([raw[*pos], raw[*pos + 1]]);
            *pos += 2;
            if !f16_to_f32(h).is_finite() {
                return Err("Non-finite f16 block scale in IYL4".into());
            }
            scales_f16.push(h);
        }
        let packed_q = raw[*pos..*pos + pack_bytes].to_vec();
        *pos += pack_bytes;

        let mut block_sums = Vec::with_capacity(total_blocks);
        for idx in 0..total_blocks {
            let p_off = idx * I4_PACKED_BYTES_PER_BLOCK;
            let mut s = 0i32;
            for byte_i in 0..I4_PACKED_BYTES_PER_BLOCK {
                let byte = packed_q[p_off + byte_i];
                let w0 = ((byte & 0x0F) as i8) - 8;
                let w1 = ((byte >> 4) as i8) - 8;
                s += w0 as i32 + w1 as i32;
            }
            block_sums.push(s);
        }

        Ok(Self {
            rows,
            cols,
            blocks_per_row: nb,
            scales_f16,
            packed_q,
            block_sums,
        })
    }
}

/// Compressed INT8 KV cache (`Q8_0` symmetric per head with IEEE-754 `f16` head scales).
/// For Pico (`n_layers=2, ctx=64, d=64, n_heads=4`): `18,432 B` vs `65,536 B` FP32 KV (`3.556x` SRAM saving).
#[derive(Debug, Clone)]
pub struct PicoKvCacheI8 {
    pub k_q: Vec<Vec<i8>>,
    pub v_q: Vec<Vec<i8>>,
    pub k_scales_f16: Vec<Vec<u16>>,
    pub v_scales_f16: Vec<Vec<u16>>,
}

impl PicoKvCacheI8 {
    pub fn new(cfg: &PicoConfig) -> Self {
        let kv_elems = cfg.ctx_len * cfg.d_model;
        let scale_elems = cfg.ctx_len * cfg.n_heads;
        Self {
            k_q: vec![vec![0i8; kv_elems]; cfg.n_layers],
            v_q: vec![vec![0i8; kv_elems]; cfg.n_layers],
            k_scales_f16: vec![vec![0u16; scale_elems]; cfg.n_layers],
            v_scales_f16: vec![vec![0u16; scale_elems]; cfg.n_layers],
        }
    }

    pub fn clear(&mut self) {
        for x in &mut self.k_q {
            x.fill(0);
        }
        for x in &mut self.v_q {
            x.fill(0);
        }
        for x in &mut self.k_scales_f16 {
            x.fill(0);
        }
        for x in &mut self.v_scales_f16 {
            x.fill(0);
        }
    }

    pub fn byte_size(&self) -> usize {
        self.k_q.iter().map(Vec::len).sum::<usize>()
            + self.v_q.iter().map(Vec::len).sum::<usize>()
            + (self.k_scales_f16.iter().map(Vec::len).sum::<usize>()
                + self.v_scales_f16.iter().map(Vec::len).sum::<usize>())
                * 2
    }

    pub fn store_step(&mut self, cfg: &PicoConfig, layer_idx: usize, pos: usize, k_f32: &[f32], v_f32: &[f32]) {
        let d = cfg.d_model;
        let nh = cfg.n_heads;
        let hd = cfg.head_dim();
        for h in 0..nh {
            let off = h * hd;
            let k_dst = &mut self.k_q[layer_idx][pos * d + off..pos * d + off + hd];
            let v_dst = &mut self.v_q[layer_idx][pos * d + off..pos * d + off + hd];
            let ks = quantize_vec_sym_i8(&k_f32[off..off + hd], k_dst);
            let vs = quantize_vec_sym_i8(&v_f32[off..off + hd], v_dst);
            self.k_scales_f16[layer_idx][pos * nh + h] = f32_to_f16(ks);
            self.v_scales_f16[layer_idx][pos * nh + h] = f32_to_f16(vs);
        }
    }
}

pub fn causal_head_attention_kv_i8(
    cfg: &PicoConfig,
    pos: usize,
    kv: &PicoKvCacheI8,
    layer_idx: usize,
    mode: KernelMode,
    s: &mut PicoScratch,
) {
    let d = cfg.d_model;
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
    let k_all = &kv.k_q[layer_idx];
    let v_all = &kv.v_q[layer_idx];
    let ks_all = &kv.k_scales_f16[layer_idx];
    let vs_all = &kv.v_scales_f16[layer_idx];
    s.attn_out.fill(0.0);

    for h in 0..nh {
        let h_off = h * hd;
        let q_h = &s.q[h_off..h_off + hd];
        let q_scale = quantize_vec_sym_i8(q_h, &mut s.x_q[..hd]);
        let q_i8 = &s.x_q[..hd];
        let scores = &mut s.attn_scores[..=pos];

        for (t, slot) in scores.iter_mut().enumerate() {
            let k_h = &k_all[t * d + h_off..t * d + h_off + hd];
            let k_sc = f16_to_f32(ks_all[t * nh + h]);
            let dot_i32 = dot_i8_i32_dispatch(q_i8, k_h, mode);
            *slot = (dot_i32 as f32) * (q_scale * k_sc * inv_sqrt_hd);
        }
        softmax_inplace(scores);

        let out_h = &mut s.attn_out[h_off..h_off + hd];
        for (t, &w) in scores.iter().enumerate() {
            let sv = f16_to_f32(vs_all[t * nh + h]);
            let eff = w * sv;
            let v_h = &v_all[t * d + h_off..t * d + h_off + hd];
            for j in 0..hd {
                out_h[j] += eff * (v_h[j] as f32);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct PicoLayerWeightsI4 {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: QuantBlockMatrixI4,
    pub wk: QuantBlockMatrixI4,
    pub wv: QuantBlockMatrixI4,
    pub wo: QuantBlockMatrixI4,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub fc1: QuantBlockMatrixI4,
    pub fc2: QuantBlockMatrixI4,
}

#[derive(Debug, Clone)]
pub struct PicoTransformerI4 {
    pub cfg: PicoConfig,
    pub tok_emb: QuantBlockMatrixI4,
    pub pos_emb: QuantBlockMatrixI4,
    pub layers: Vec<PicoLayerWeightsI4>,
    pub ln_f_w: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub lm_head: Option<QuantBlockMatrixI4>,
    pub kernel_mode: KernelMode,
}

impl PicoTransformerI4 {
    pub fn from_fp32(m: &PicoTransformerFP32) -> Self {
        let (v, d, ff, ctx) = (m.cfg.vocab_size, m.cfg.d_model, m.cfg.d_ff, m.cfg.ctx_len);
        let tok_emb = QuantBlockMatrixI4::quantize_from_f32(&m.tok_emb, v, d);
        let pos_emb = QuantBlockMatrixI4::quantize_from_f32(&m.pos_emb, ctx, d);
        let layers = m
            .layers
            .iter()
            .map(|lw| PicoLayerWeightsI4 {
                ln1_w: lw.ln1_w.clone(),
                ln1_b: lw.ln1_b.clone(),
                wq: QuantBlockMatrixI4::quantize_from_f32(&lw.wq, d, d),
                wk: QuantBlockMatrixI4::quantize_from_f32(&lw.wk, d, d),
                wv: QuantBlockMatrixI4::quantize_from_f32(&lw.wv, d, d),
                wo: QuantBlockMatrixI4::quantize_from_f32(&lw.wo, d, d),
                ln2_w: lw.ln2_w.clone(),
                ln2_b: lw.ln2_b.clone(),
                fc1: QuantBlockMatrixI4::quantize_from_f32(&lw.fc1, ff, d),
                fc2: QuantBlockMatrixI4::quantize_from_f32(&lw.fc2, d, ff),
            })
            .collect();
        let lm_head = m
            .lm_head
            .as_ref()
            .map(|h| QuantBlockMatrixI4::quantize_from_f32(h, v, d));

        Self {
            cfg: m.cfg.clone(),
            tok_emb,
            pos_emb,
            layers,
            ln_f_w: m.ln_f_w.clone(),
            ln_f_b: m.ln_f_b.clone(),
            lm_head,
            kernel_mode: m.kernel_mode,
        }
    }

    pub fn unique_parameter_count(&self) -> usize {
        let mut total = self.tok_emb.rows * self.tok_emb.cols
            + self.pos_emb.rows * self.pos_emb.cols
            + self.ln_f_w.len()
            + self.ln_f_b.len();
        for lw in &self.layers {
            total += lw.ln1_w.len()
                + lw.ln1_b.len()
                + lw.wq.rows * lw.wq.cols
                + lw.wk.rows * lw.wk.cols
                + lw.wv.rows * lw.wv.cols
                + lw.wo.rows * lw.wo.cols
                + lw.ln2_w.len()
                + lw.ln2_b.len()
                + lw.fc1.rows * lw.fc1.cols
                + lw.fc2.rows * lw.fc2.cols;
        }
        if let Some(ref h) = self.lm_head {
            total += h.rows * h.cols;
        }
        total
    }

    pub fn weights_bytes(&self) -> usize {
        let mut bytes = self.tok_emb.byte_size()
            + self.pos_emb.byte_size()
            + (self.ln_f_w.len() + self.ln_f_b.len()) * 4;
        for lw in &self.layers {
            bytes += (lw.ln1_w.len() + lw.ln1_b.len() + lw.ln2_w.len() + lw.ln2_b.len()) * 4
                + lw.wq.byte_size()
                + lw.wk.byte_size()
                + lw.wv.byte_size()
                + lw.wo.byte_size()
                + lw.fc1.byte_size()
                + lw.fc2.byte_size();
        }
        if let Some(ref h) = self.lm_head {
            bytes += h.byte_size();
        }
        bytes
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(self.weights_bytes() + 128);
        buf.extend_from_slice(PICO_I4_MAGIC);
        buf.extend_from_slice(&PICO_I4_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.cfg.vocab_size as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cfg.d_model as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cfg.n_layers as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cfg.n_heads as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cfg.d_ff as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cfg.ctx_len as u32).to_le_bytes());
        buf.extend_from_slice(&(if self.cfg.tie_embeddings { 1u32 } else { 0u32 }).to_le_bytes());
        buf.extend_from_slice(&self.cfg.norm_eps.to_le_bytes());

        self.tok_emb.write_to_buf(&mut buf);
        self.pos_emb.write_to_buf(&mut buf);
        for lw in &self.layers {
            write_f32_slice(&mut buf, &lw.ln1_w);
            write_f32_slice(&mut buf, &lw.ln1_b);
            lw.wq.write_to_buf(&mut buf);
            lw.wk.write_to_buf(&mut buf);
            lw.wv.write_to_buf(&mut buf);
            lw.wo.write_to_buf(&mut buf);
            write_f32_slice(&mut buf, &lw.ln2_w);
            write_f32_slice(&mut buf, &lw.ln2_b);
            lw.fc1.write_to_buf(&mut buf);
            lw.fc2.write_to_buf(&mut buf);
        }
        write_f32_slice(&mut buf, &self.ln_f_w);
        write_f32_slice(&mut buf, &self.ln_f_b);
        if let Some(ref h) = self.lm_head {
            buf.push(1);
            h.write_to_buf(&mut buf);
        } else {
            buf.push(0);
        }
        let digest_hex = sha256_hex(&buf);
        buf.extend_from_slice(digest_hex.as_bytes());
        buf
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 8 + 32 + 64 {
            return Err("IYL4 binary too short".into());
        }
        if &raw[..4] != PICO_I4_MAGIC {
            return Err("Invalid IYL4 magic header".into());
        }
        let payload_end = raw.len() - 64;
        let expected_sha = std::str::from_utf8(&raw[payload_end..]).map_err(|_| "Invalid SHA trailer")?;
        let actual_sha = sha256_hex(&raw[..payload_end]);
        if actual_sha != expected_sha {
            return Err("IYL4 SHA-256 checksum verification failed (corrupt or tampered file)".into());
        }

        let payload = &raw[..payload_end];
        let mut pos = 4usize;
        let ver = read_u32(payload, &mut pos)?;
        if ver != PICO_I4_VERSION {
            return Err(format!("Unsupported IYL4 version {ver}"));
        }
        let cfg = PicoConfig {
            vocab_size: read_u32(payload, &mut pos)? as usize,
            d_model: read_u32(payload, &mut pos)? as usize,
            n_layers: read_u32(payload, &mut pos)? as usize,
            n_heads: read_u32(payload, &mut pos)? as usize,
            d_ff: read_u32(payload, &mut pos)? as usize,
            ctx_len: read_u32(payload, &mut pos)? as usize,
            tie_embeddings: read_u32(payload, &mut pos)? != 0,
            norm_eps: read_f32(payload, &mut pos)?,
        };
        cfg.validate()?;

        let d = cfg.d_model;
        let tok_emb = QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?;
        let pos_emb = QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let ln1_w = read_f32_slice(payload, &mut pos, d)?;
            let ln1_b = read_f32_slice(payload, &mut pos, d)?;
            let wq = QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?;
            let wk = QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?;
            let wv = QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?;
            let wo = QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?;
            let ln2_w = read_f32_slice(payload, &mut pos, d)?;
            let ln2_b = read_f32_slice(payload, &mut pos, d)?;
            let fc1 = QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?;
            let fc2 = QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?;
            layers.push(PicoLayerWeightsI4 {
                ln1_w, ln1_b, wq, wk, wv, wo, ln2_w, ln2_b, fc1, fc2,
            });
        }
        let ln_f_w = read_f32_slice(payload, &mut pos, d)?;
        let ln_f_b = read_f32_slice(payload, &mut pos, d)?;
        if pos >= payload.len() {
            return Err("Missing lm_head flag in IYL4".into());
        }
        let has_head = payload[pos] != 0;
        pos += 1;
        let lm_head = if has_head {
            Some(QuantBlockMatrixI4::read_from_buf(payload, &mut pos)?)
        } else {
            None
        };

        let caps = crate::tensor::CpuFeatures::detect();
        let kernel_mode = if caps.avx2 && caps.fma {
            KernelMode::Avx2Fma
        } else {
            KernelMode::Scalar
        };

        Ok(Self {
            cfg,
            tok_emb,
            pos_emb,
            layers,
            ln_f_w,
            ln_f_b,
            lm_head,
            kernel_mode,
        })
    }

    pub fn save_to_file(&self, path: &Path) -> Result<usize, String> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let bytes = self.to_bytes();
        std::fs::write(path, &bytes).map_err(|e| e.to_string())?;
        Ok(bytes.len())
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read(path).map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
        Self::from_bytes(&raw)
    }

    pub fn forward_token(
        &self,
        token_id: u16,
        pos: usize,
        kv: &mut PicoKvCache,
        scratch: &mut PicoScratch,
    ) -> Result<(), String> {
        let tid = token_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(format!("Token ID {tid} out of bounds"));
        }
        if pos >= self.cfg.ctx_len {
            return Err(format!("Position {pos} exceeds ctx_len"));
        }
        let d = self.cfg.d_model;
        self.tok_emb.dequant_row(tid, &mut scratch.x);
        self.pos_emb.dequant_row(pos, &mut scratch.proj);
        add_inplace(&mut scratch.x, &scratch.proj);

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            layernorm(&scratch.x, &lw.ln1_w, Some(&lw.ln1_b), self.cfg.norm_eps, &mut scratch.norm_buf);
            lw.wq.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.q, self.kernel_mode);

            let k_slot = &mut kv.k[layer_idx][pos * d..(pos + 1) * d];
            let v_slot = &mut kv.v[layer_idx][pos * d..(pos + 1) * d];
            lw.wk.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, k_slot, self.kernel_mode);
            lw.wv.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, v_slot, self.kernel_mode);

            causal_head_attention(&self.cfg, pos, kv, layer_idx, self.kernel_mode, scratch);
            lw.wo.matvec_w4a8(&scratch.attn_out, &mut scratch.x_q, &mut scratch.proj, self.kernel_mode);
            add_inplace(&mut scratch.x, &scratch.proj);

            layernorm(&scratch.x, &lw.ln2_w, Some(&lw.ln2_b), self.cfg.norm_eps, &mut scratch.norm_buf);
            lw.fc1.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.ff_hidden, self.kernel_mode);
            for v in &mut scratch.ff_hidden {
                *v = gelu(*v);
            }
            lw.fc2.matvec_w4a8(&scratch.ff_hidden, &mut scratch.x_q, &mut scratch.proj, self.kernel_mode);
            add_inplace(&mut scratch.x, &scratch.proj);
        }

        layernorm(&scratch.x, &self.ln_f_w, Some(&self.ln_f_b), self.cfg.norm_eps, &mut scratch.norm_buf);
        let head = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        head.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.logits, self.kernel_mode);
        Ok(())
    }

    /// Forward pass using INT8 KV cache + aliased scratch buffer (`scratch.proj` + `scratch.attn_out`)
    /// so total runtime KV SRAM drops from `65,536 B` to `18,432 B` (`3.556x` savings).
    pub fn forward_token_kv8(
        &self,
        token_id: u16,
        pos: usize,
        kv: &mut PicoKvCacheI8,
        scratch: &mut PicoScratch,
    ) -> Result<(), String> {
        let tid = token_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(format!("Token ID {tid} out of bounds"));
        }
        if pos >= self.cfg.ctx_len {
            return Err(format!("Position {pos} exceeds ctx_len"));
        }
        self.tok_emb.dequant_row(tid, &mut scratch.x);
        self.pos_emb.dequant_row(pos, &mut scratch.proj);
        add_inplace(&mut scratch.x, &scratch.proj);

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            layernorm(&scratch.x, &lw.ln1_w, Some(&lw.ln1_b), self.cfg.norm_eps, &mut scratch.norm_buf);
            lw.wq.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.q, self.kernel_mode);
            // Alias `scratch.proj` for K and `scratch.attn_out` for V temporarily before attention overwrites `attn_out`.
            lw.wk.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.proj, self.kernel_mode);
            lw.wv.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.attn_out, self.kernel_mode);
            kv.store_step(&self.cfg, layer_idx, pos, &scratch.proj, &scratch.attn_out);

            causal_head_attention_kv_i8(&self.cfg, pos, kv, layer_idx, self.kernel_mode, scratch);
            lw.wo.matvec_w4a8(&scratch.attn_out, &mut scratch.x_q, &mut scratch.proj, self.kernel_mode);
            add_inplace(&mut scratch.x, &scratch.proj);

            layernorm(&scratch.x, &lw.ln2_w, Some(&lw.ln2_b), self.cfg.norm_eps, &mut scratch.norm_buf);
            lw.fc1.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.ff_hidden, self.kernel_mode);
            for v in &mut scratch.ff_hidden {
                *v = gelu(*v);
            }
            lw.fc2.matvec_w4a8(&scratch.ff_hidden, &mut scratch.x_q, &mut scratch.proj, self.kernel_mode);
            add_inplace(&mut scratch.x, &scratch.proj);
        }

        layernorm(&scratch.x, &self.ln_f_w, Some(&self.ln_f_b), self.cfg.norm_eps, &mut scratch.norm_buf);
        let head = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        head.matvec_w4a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.logits, self.kernel_mode);
        Ok(())
    }

    pub fn forward_last_kv8(&self, ids: &[u16]) -> Result<Vec<f32>, String> {
        let mut kv = PicoKvCacheI8::new(&self.cfg);
        forward_last_with_stepper(&self.cfg, ids, |tid, pos, sc| {
            self.forward_token_kv8(tid, pos, &mut kv, sc)
        })
    }

    pub fn generate_kv8(
        &self,
        tok: &PicoByteTokenizer,
        prompt: &str,
        samp: &PicoSamplingConfig,
    ) -> Result<PicoGenResult, String> {
        let mut kv = PicoKvCacheI8::new(&self.cfg);
        generate_with_stepper(&self.cfg, tok, prompt, samp, |tid, pos, sc| {
            self.forward_token_kv8(tid, pos, &mut kv, sc)
        })
    }
}

impl PicoBackend for PicoTransformerI4 {
    fn config(&self) -> &PicoConfig {
        &self.cfg
    }
    fn unique_parameter_count(&self) -> usize {
        self.unique_parameter_count()
    }
    fn weights_bytes(&self) -> usize {
        self.weights_bytes()
    }
    fn kernel_mode(&self) -> KernelMode {
        self.kernel_mode
    }
    fn forward_token(
        &self,
        token_id: u16,
        pos: usize,
        kv: &mut PicoKvCache,
        scratch: &mut PicoScratch,
    ) -> Result<(), String> {
        self.forward_token(token_id, pos, kv, scratch)
    }
}

pub fn quantize_and_export_i4(manifest_path: &Path, out_path: &Path) -> Result<JsonValue, String> {
    let fp32 = PicoTransformerFP32::load_from_path(manifest_path)?;
    let t0 = Instant::now();
    let i4m = PicoTransformerI4::from_fp32(&fp32);
    let file_bytes = i4m.save_to_file(out_path)?;
    let quant_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let fp32_bytes = fp32.weights_bytes();
    let compression = (fp32_bytes as f64) / (file_bytes.max(1) as f64);
    let kv_fp32 = PicoKvCache::new(&fp32.cfg).k.iter().map(|v| v.len() * 8).sum::<usize>();
    let kv_i8 = PicoKvCacheI8::new(&fp32.cfg).byte_size();

    Ok(json_obj([
        ("status", JsonValue::String("ok".into())),
        ("output", JsonValue::String(out_path.to_string_lossy().into_owned())),
        ("params", JsonValue::Number(i4m.unique_parameter_count() as f64)),
        ("fp32_weights_bytes", JsonValue::Number(fp32_bytes as f64)),
        ("int4_weights_bytes", JsonValue::Number(i4m.weights_bytes() as f64)),
        ("int4_file_bytes", JsonValue::Number(file_bytes as f64)),
        ("compression_ratio", JsonValue::Number((compression * 1000.0).round() / 1000.0)),
        ("kv_fp32_bytes", JsonValue::Number(kv_fp32 as f64)),
        ("kv_int8_bytes", JsonValue::Number(kv_i8 as f64)),
        ("kv_compression_ratio", JsonValue::Number(((kv_fp32 as f64) / (kv_i8.max(1) as f64) * 1000.0).round() / 1000.0)),
        ("quantize_ms", JsonValue::Number((quant_ms * 100.0).round() / 100.0)),
        ("kernel", JsonValue::String(kernel_label(i4m.kernel_mode).into())),
    ]))
}

pub fn evaluate_phase8_int4(
    fp32_manifest: &Path,
    qat_manifest_opt: Option<&Path>,
    data_jsonl: &Path,
    vectors_path: Option<&Path>,
    report_out: Option<&Path>,
) -> Result<JsonValue, String> {
    let fp32 = PicoTransformerFP32::load_from_path(fp32_manifest)?;
    let i8m = PicoTransformerI8::from_fp32(&fp32);
    let i4_ptq = PicoTransformerI4::from_fp32(&fp32);

    let episodes = load_test_episodes(data_jsonl)?;
    let fp32_eval = eval_backend_dataset(&fp32, &episodes)?;
    let i8_eval = eval_backend_dataset(&i8m, &episodes)?;
    let i4_ptq_eval = eval_backend_dataset(&i4_ptq, &episodes)?;

    let mut qat_obj = JsonValue::Null;
    let mut qat_kv8_obj = JsonValue::Null;
    let mut i4_qat_opt: Option<PicoTransformerI4> = None;

    if let Some(qp) = qat_manifest_opt {
        if qp.is_file() {
            let qat_fp32 = PicoTransformerFP32::load_from_path(qp)?;
            let qat_i4 = PicoTransformerI4::from_fp32(&qat_fp32);
            qat_obj = eval_backend_dataset(&qat_i4, &episodes)?;
            let kv8_bytes = PicoKvCacheI8::new(&qat_i4.cfg).byte_size();
            qat_kv8_obj = eval_stepper_dataset(
                &qat_i4.cfg,
                qat_i4.unique_parameter_count(),
                qat_i4.weights_bytes(),
                kv8_bytes,
                &episodes,
                || PicoKvCacheI8::new(&qat_i4.cfg),
                |kv| kv.clear(),
                |kv, tid, pos, sc| qat_i4.forward_token_kv8(tid, pos, kv, sc),
            )?;
            i4_qat_opt = Some(qat_i4);
        }
    }

    let mut ptq_argmax = 0usize;
    let mut qat_argmax = 0usize;
    let mut qat_kv8_argmax = 0usize;
    let mut total_cases = 0usize;

    if let Some(vp) = vectors_path {
        if vp.is_file() {
            let v_raw = std::fs::read_to_string(vp).map_err(|e| e.to_string())?;
            let root = parse_json(&v_raw)?;
            if let Some(cases) = root.get("cases").and_then(|v| v.as_array()) {
                let tok = PicoByteTokenizer::default();
                let samp = PicoSamplingConfig {
                    max_new_tokens: fp32.cfg.ctx_len,
                    temperature: 0.0,
                    top_k: 0,
                    seed: 42,
                };
                for c in cases {
                    let prompt = c.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                    let pids: Vec<u16> = c
                        .get("prompt_ids")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_f64().map(|n| n as u16)).collect())
                        .unwrap_or_else(|| tok.encode_prompt(prompt));
                    let f_log = crate::pico::forward_last_with_backend(&fp32, &pids)?;
                    let p_log = crate::pico::forward_last_with_backend(&i4_ptq, &pids)?;
                    let mut dummy = 0u64;
                    let f_top = PicoTransformerFP32::sample_next(&f_log, &samp, &mut dummy);
                    if PicoTransformerFP32::sample_next(&p_log, &samp, &mut dummy) == f_top {
                        ptq_argmax += 1;
                    }
                    if let Some(ref qat) = i4_qat_opt {
                        let q_log = crate::pico::forward_last_with_backend(qat, &pids)?;
                        let kv8_log = qat.forward_last_kv8(&pids)?;
                        if PicoTransformerFP32::sample_next(&q_log, &samp, &mut dummy) == f_top {
                            qat_argmax += 1;
                        }
                        if PicoTransformerFP32::sample_next(&kv8_log, &samp, &mut dummy) == f_top {
                            qat_kv8_argmax += 1;
                        }
                    }
                    total_cases += 1;
                }
            }
        }
    }

    let fp32_b = fp32.weights_bytes();
    let i4_b = i4_ptq.weights_bytes();
    let i4_file_b = i4_ptq.to_bytes().len();
    let kv_fp32 = PicoKvCache::new(&fp32.cfg).k.iter().map(|v| v.len() * 8).sum::<usize>();
    let kv_i8 = PicoKvCacheI8::new(&fp32.cfg).byte_size();
    let scratch_bytes = {
        let sc = PicoScratch::new(&fp32.cfg);
        (sc.x.len()
            + sc.norm_buf.len()
            + sc.q.len()
            + sc.attn_out.len()
            + sc.attn_scores.len()
            + sc.proj.len()
            + sc.ff_hidden.len()
            + sc.logits.len())
            * 4
            + sc.x_q.len()
    };

    let report = json_obj([
        ("phase", JsonValue::Number(8.0)),
        ("dataset_rows", JsonValue::Number(episodes.len() as f64)),
        ("fp32_weights_bytes", JsonValue::Number(fp32_b as f64)),
        ("int4_weights_bytes", JsonValue::Number(i4_b as f64)),
        ("int4_file_bytes", JsonValue::Number(i4_file_b as f64)),
        ("compression_ratio", JsonValue::Number(((fp32_b as f64) / (i4_b.max(1) as f64) * 1000.0).round() / 1000.0)),
        ("file_compression_ratio", JsonValue::Number(((fp32_b as f64) / (i4_file_b.max(1) as f64) * 1000.0).round() / 1000.0)),
        ("kv_fp32_bytes", JsonValue::Number(kv_fp32 as f64)),
        ("kv_int8_bytes", JsonValue::Number(kv_i8 as f64)),
        ("kv_compression_ratio", JsonValue::Number(((kv_fp32 as f64) / (kv_i8.max(1) as f64) * 1000.0).round() / 1000.0)),
        ("scratch_bytes", JsonValue::Number(scratch_bytes as f64)),
        ("total_sram_fp32_kv_bytes", JsonValue::Number((kv_fp32 + scratch_bytes) as f64)),
        ("total_sram_int8_kv_bytes", JsonValue::Number((kv_i8 + scratch_bytes) as f64)),
        ("parity_cases", JsonValue::Number(total_cases as f64)),
        ("ptq_i4_argmax_retained", JsonValue::Number(ptq_argmax as f64)),
        ("qat_i4_argmax_retained", JsonValue::Number(qat_argmax as f64)),
        ("qat_i4_kv8_argmax_retained", JsonValue::Number(qat_kv8_argmax as f64)),
        ("fp32_eval", fp32_eval),
        ("int8_ptq_eval", i8_eval),
        ("int4_ptq_eval", i4_ptq_eval),
        ("int4_qat_eval", qat_obj),
        ("int4_qat_kv8_eval", qat_kv8_obj),
    ]);

    if let Some(out) = report_out {
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        std::fs::write(out, report.to_json_string()).map_err(|e| e.to_string())?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pico::default_pico_manifest_path;

    #[test]
    fn test_f16_conversion_roundtrip() {
        for &val in &[0.0f32, -0.0, 1.0, -1.0, 0.015625, 0.1234, -3.5, 65504.0, 1e-4] {
            let h = f32_to_f16(val);
            let rt = f16_to_f32(h);
            assert!((rt - val).abs() <= val.abs() * 0.002 + 1e-5, "f16 mismatch for {val} -> {rt}");
        }
    }

    #[test]
    fn test_i4_pack_matvec_and_tamper_rejection() {
        let mut w = vec![0.0f32; 4 * 64];
        for r in 0..4 {
            for c in 0..64 {
                w[r * 64 + c] = (((r * 17 + c * 11) % 29) as f32 - 14.0) * 0.05;
            }
        }
        let qm = QuantBlockMatrixI4::quantize_from_f32(&w, 4, 64);
        assert_eq!(qm.byte_size(), 4 * 2 * (2 + 16)); // 4 rows * 2 blocks * 18 bytes = 144 B vs 1024 B FP32

        let mut x = vec![0.0f32; 64];
        for c in 0..64 {
            x[c] = ((c as f32) - 31.5) * 0.04;
        }
        let mut x_q = vec![0i8; 64];
        let mut out_q = vec![0.0f32; 4];
        qm.matvec_w4a8(&x, &mut x_q, &mut out_q, KernelMode::Scalar);

        let mut row_deq = vec![0.0f32; 64];
        for r in 0..4 {
            qm.dequant_row(r, &mut row_deq);
            let ref_dot: f32 = row_deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            assert!((out_q[r] - ref_dot).abs() < 0.02, "row {r}: w4a8={} vs ref={ref_dot}", out_q[r]);
        }

        let Some(manifest) = default_pico_manifest_path() else {
            return;
        };
        let fp32 = PicoTransformerFP32::load_from_manifest(&manifest).unwrap();
        let i4m = PicoTransformerI4::from_fp32(&fp32);
        let mut bytes = i4m.to_bytes();
        let loaded = PicoTransformerI4::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.unique_parameter_count(), 86_912);
        assert!(loaded.weights_bytes() < 52_000, "Expected <52 KB, got {}", loaded.weights_bytes());
        assert_eq!(PicoKvCacheI8::new(&loaded.cfg).byte_size(), 18_432);

        bytes[28] ^= 0x3C;
        assert!(PicoTransformerI4::from_bytes(&bytes).is_err());
    }
}
