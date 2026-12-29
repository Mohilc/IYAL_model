//! Phase 5 INT8 Quantization Engine (`W8A8` symmetric per-row + integer accumulation) for IYAL Pico.

use std::path::Path;
use std::time::Instant;

use crate::json::{json_obj, parse_json, JsonValue};
use crate::pico::{
    causal_head_attention, forward_last_with_backend, generate_with_backend, kernel_label,
    PicoBackend, PicoByteTokenizer, PicoConfig, PicoKvCache, PicoSamplingConfig, PicoScratch,
    PicoTransformerFP32,
};
use crate::safety::sha256_hex;
use crate::tensor::{add_inplace, gelu, layernorm, KernelMode};

pub const PICO_I8_MAGIC: &[u8; 4] = b"IYL8";
pub const PICO_I8_VERSION: u32 = 1;

#[inline]
pub fn dot_i8_i32_scalar(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut sum = 0i32;
    for i in 0..n {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_i32_avx2(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 16 <= n {
        let va = _mm256_cvtepi8_epi16(_mm_loadu_si128(a.as_ptr().add(i) as *const __m128i));
        let vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.as_ptr().add(i) as *const __m128i));
        let prod = _mm256_madd_epi16(va, vb);
        acc = _mm256_add_epi32(acc, prod);
        i += 16;
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0xB1));
    let mut total = _mm_cvtsi128_si32(s1);
    while i < n {
        total += (*a.get_unchecked(i) as i32) * (*b.get_unchecked(i) as i32);
        i += 1;
    }
    total
}

#[inline]
pub fn dot_i8_i32_dispatch(a: &[i8], b: &[i8], mode: KernelMode) -> i32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == KernelMode::Avx2Fma && a.len().min(b.len()) >= 16 {
        let caps = crate::tensor::CpuFeatures::detect();
        if caps.avx2 {
            return unsafe { dot_i8_i32_avx2(a, b) };
        }
    }
    let _ = mode;
    dot_i8_i32_scalar(a, b)
}

#[inline]
pub fn quantize_vec_sym_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    let n = src.len().min(dst.len());
    let mut max_abs = 0.0f32;
    for &v in &src[..n] {
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        dst[..n].fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0f32;
    let inv = 1.0f32 / scale;
    for i in 0..n {
        dst[i] = (src[i] * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

#[inline]
pub fn quantize_vec_asym_i8(src: &[f32], dst: &mut [i8]) -> (f32, f32) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in &src[..n] {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        dst[..n].fill(0);
        return (0.0, 0.0);
    }
    let span = vmax - vmin;
    let mid = 0.5f32 * (vmax + vmin);
    if span < 1e-8 {
        dst[..n].fill(0);
        return (0.0, mid);
    }
    let scale = span / 254.0f32;
    let inv = 1.0f32 / scale;
    for i in 0..n {
        dst[i] = ((src[i] - mid) * inv).round().clamp(-127.0, 127.0) as i8;
    }
    (scale, mid)
}

#[derive(Debug, Clone)]
pub struct QuantRowMatrixI8 {
    pub rows: usize,
    pub cols: usize,
    pub q: Vec<i8>,
    pub scales: Vec<f32>,
    pub row_sums: Vec<i32>,
}

impl QuantRowMatrixI8 {
    pub fn quantize_from_f32(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols);
        let mut q = vec![0i8; rows * cols];
        let mut scales = Vec::with_capacity(rows);
        let mut row_sums = Vec::with_capacity(rows);
        for r in 0..rows {
            let row_src = &w[r * cols..(r + 1) * cols];
            let row_dst = &mut q[r * cols..(r + 1) * cols];
            scales.push(quantize_vec_sym_i8(row_src, row_dst));
            let rsum: i32 = row_dst.iter().map(|&v| v as i32).sum();
            row_sums.push(rsum);
        }
        Self { rows, cols, q, scales, row_sums }
    }

    pub fn byte_size(&self) -> usize {
        self.q.len() + self.scales.len() * 4
    }

    pub fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let sc = self.scales[row];
        let src = &self.q[row * self.cols..(row + 1) * self.cols];
        for (d, &qi) in out.iter_mut().zip(src.iter()) {
            *d = (qi as f32) * sc;
        }
    }

    pub fn matvec_w8a8(&self, x: &[f32], x_q_buf: &mut [i8], out: &mut [f32], mode: KernelMode) {
        let (scale_x, mid_x) = quantize_vec_asym_i8(x, &mut x_q_buf[..self.cols]);
        if scale_x == 0.0 && mid_x == 0.0 {
            out[..self.rows].fill(0.0);
            return;
        }
        let xq = &x_q_buf[..self.cols];
        for r in 0..self.rows {
            let acc_i32 = if scale_x > 0.0 {
                let w_row = &self.q[r * self.cols..(r + 1) * self.cols];
                dot_i8_i32_dispatch(w_row, xq, mode)
            } else {
                0
            };
            let sum_term = (acc_i32 as f32) * scale_x + mid_x * (self.row_sums[r] as f32);
            out[r] = sum_term * self.scales[r];
        }
    }

    fn write_to_buf(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        for &sc in &self.scales {
            buf.extend_from_slice(&sc.to_le_bytes());
        }
        for &v in &self.q {
            buf.push(v as u8);
        }
    }

    fn read_from_buf(raw: &[u8], pos: &mut usize) -> Result<Self, String> {
        let rows = read_u32(raw, pos)? as usize;
        let cols = read_u32(raw, pos)? as usize;
        let elems = rows.checked_mul(cols).ok_or("Quant matrix overflow")?;
        let mut scales = Vec::with_capacity(rows);
        for _ in 0..rows {
            let f = read_f32(raw, pos)?;
            if !f.is_finite() {
                return Err("Non-finite scale in IYL8".into());
            }
            scales.push(f);
        }
        if *pos + elems > raw.len() {
            return Err("Truncated IYL8 quantized matrix payload".into());
        }
        let q: Vec<i8> = raw[*pos..*pos + elems].iter().map(|&b| b as i8).collect();
        *pos += elems;
        let row_sums: Vec<i32> = (0..rows)
            .map(|r| q[r * cols..(r + 1) * cols].iter().map(|&v| v as i32).sum())
            .collect();
        Ok(Self { rows, cols, q, scales, row_sums })
    }
}

pub(crate) fn read_u32(raw: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > raw.len() {
        return Err("Unexpected EOF reading u32".into());
    }
    let v = u32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], raw[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

pub(crate) fn read_f32(raw: &[u8], pos: &mut usize) -> Result<f32, String> {
    if *pos + 4 > raw.len() {
        return Err("Unexpected EOF reading f32".into());
    }
    let v = f32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], raw[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

pub(crate) fn write_f32_slice(buf: &mut Vec<u8>, s: &[f32]) {
    for &v in s {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

pub(crate) fn read_f32_slice(raw: &[u8], pos: &mut usize, len: usize) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let v = read_f32(raw, pos)?;
        if !v.is_finite() {
            return Err("Non-finite f32 norm value in IYL8".into());
        }
        out.push(v);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct PicoLayerWeightsI8 {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: QuantRowMatrixI8,
    pub wk: QuantRowMatrixI8,
    pub wv: QuantRowMatrixI8,
    pub wo: QuantRowMatrixI8,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub fc1: QuantRowMatrixI8,
    pub fc2: QuantRowMatrixI8,
}

#[derive(Debug, Clone)]
pub struct PicoTransformerI8 {
    pub cfg: PicoConfig,
    pub tok_emb: QuantRowMatrixI8,
    pub pos_emb: QuantRowMatrixI8,
    pub layers: Vec<PicoLayerWeightsI8>,
    pub ln_f_w: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub lm_head: Option<QuantRowMatrixI8>,
    pub kernel_mode: KernelMode,
}

impl PicoTransformerI8 {
    pub fn from_fp32(m: &PicoTransformerFP32) -> Self {
        let (v, d, ff, ctx) = (m.cfg.vocab_size, m.cfg.d_model, m.cfg.d_ff, m.cfg.ctx_len);
        let tok_emb = QuantRowMatrixI8::quantize_from_f32(&m.tok_emb, v, d);
        let pos_emb = QuantRowMatrixI8::quantize_from_f32(&m.pos_emb, ctx, d);
        let layers = m
            .layers
            .iter()
            .map(|lw| PicoLayerWeightsI8 {
                ln1_w: lw.ln1_w.clone(),
                ln1_b: lw.ln1_b.clone(),
                wq: QuantRowMatrixI8::quantize_from_f32(&lw.wq, d, d),
                wk: QuantRowMatrixI8::quantize_from_f32(&lw.wk, d, d),
                wv: QuantRowMatrixI8::quantize_from_f32(&lw.wv, d, d),
                wo: QuantRowMatrixI8::quantize_from_f32(&lw.wo, d, d),
                ln2_w: lw.ln2_w.clone(),
                ln2_b: lw.ln2_b.clone(),
                fc1: QuantRowMatrixI8::quantize_from_f32(&lw.fc1, ff, d),
                fc2: QuantRowMatrixI8::quantize_from_f32(&lw.fc2, d, ff),
            })
            .collect();
        let lm_head = m
            .lm_head
            .as_ref()
            .map(|h| QuantRowMatrixI8::quantize_from_f32(h, v, d));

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
        let mut total = self.tok_emb.q.len() + self.pos_emb.q.len() + self.ln_f_w.len() + self.ln_f_b.len();
        for lw in &self.layers {
            total += lw.ln1_w.len()
                + lw.ln1_b.len()
                + lw.wq.q.len()
                + lw.wk.q.len()
                + lw.wv.q.len()
                + lw.wo.q.len()
                + lw.ln2_w.len()
                + lw.ln2_b.len()
                + lw.fc1.q.len()
                + lw.fc2.q.len();
        }
        if let Some(ref h) = self.lm_head {
            total += h.q.len();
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
        buf.extend_from_slice(PICO_I8_MAGIC);
        buf.extend_from_slice(&PICO_I8_VERSION.to_le_bytes());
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
            return Err("IYL8 binary too short".into());
        }
        if &raw[..4] != PICO_I8_MAGIC {
            return Err("Invalid IYL8 magic header".into());
        }
        let payload_end = raw.len() - 64;
        let expected_sha = std::str::from_utf8(&raw[payload_end..]).map_err(|_| "Invalid SHA trailer")?;
        let actual_sha = sha256_hex(&raw[..payload_end]);
        if actual_sha != expected_sha {
            return Err("IYL8 SHA-256 checksum verification failed (corrupt or tampered file)".into());
        }

        let payload = &raw[..payload_end];
        let mut pos = 4usize;
        let ver = read_u32(payload, &mut pos)?;
        if ver != PICO_I8_VERSION {
            return Err(format!("Unsupported IYL8 version {ver}"));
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
        let tok_emb = QuantRowMatrixI8::read_from_buf(payload, &mut pos)?;
        let pos_emb = QuantRowMatrixI8::read_from_buf(payload, &mut pos)?;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let ln1_w = read_f32_slice(payload, &mut pos, d)?;
            let ln1_b = read_f32_slice(payload, &mut pos, d)?;
            let wq = QuantRowMatrixI8::read_from_buf(payload, &mut pos)?;
            let wk = QuantRowMatrixI8::read_from_buf(payload, &mut pos)?;
            let wv = QuantRowMatrixI8::read_from_buf(payload, &mut pos)?;
            let wo = QuantRowMatrixI8::read_from_buf(payload, &mut pos)?;
            let ln2_w = read_f32_slice(payload, &mut pos, d)?;
            let ln2_b = read_f32_slice(payload, &mut pos, d)?;
            let fc1 = QuantRowMatrixI8::read_from_buf(payload, &mut pos)?;
            let fc2 = QuantRowMatrixI8::read_from_buf(payload, &mut pos)?;
            layers.push(PicoLayerWeightsI8 {
                ln1_w, ln1_b, wq, wk, wv, wo, ln2_w, ln2_b, fc1, fc2,
            });
        }
        let ln_f_w = read_f32_slice(payload, &mut pos, d)?;
        let ln_f_b = read_f32_slice(payload, &mut pos, d)?;
        if pos >= payload.len() {
            return Err("Missing lm_head flag in IYL8".into());
        }
        let has_head = payload[pos] != 0;
        pos += 1;
        let lm_head = if has_head {
            Some(QuantRowMatrixI8::read_from_buf(payload, &mut pos)?)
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
            lw.wq.matvec_w8a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.q, self.kernel_mode);

            let k_slot = &mut kv.k[layer_idx][pos * d..(pos + 1) * d];
            let v_slot = &mut kv.v[layer_idx][pos * d..(pos + 1) * d];
            lw.wk.matvec_w8a8(&scratch.norm_buf, &mut scratch.x_q, k_slot, self.kernel_mode);
            lw.wv.matvec_w8a8(&scratch.norm_buf, &mut scratch.x_q, v_slot, self.kernel_mode);

            causal_head_attention(&self.cfg, pos, kv, layer_idx, self.kernel_mode, scratch);
            lw.wo.matvec_w8a8(&scratch.attn_out, &mut scratch.x_q, &mut scratch.proj, self.kernel_mode);
            add_inplace(&mut scratch.x, &scratch.proj);

            layernorm(&scratch.x, &lw.ln2_w, Some(&lw.ln2_b), self.cfg.norm_eps, &mut scratch.norm_buf);
            lw.fc1.matvec_w8a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.ff_hidden, self.kernel_mode);
            for v in &mut scratch.ff_hidden {
                *v = gelu(*v);
            }
            lw.fc2.matvec_w8a8(&scratch.ff_hidden, &mut scratch.x_q, &mut scratch.proj, self.kernel_mode);
            add_inplace(&mut scratch.x, &scratch.proj);
        }

        layernorm(&scratch.x, &self.ln_f_w, Some(&self.ln_f_b), self.cfg.norm_eps, &mut scratch.norm_buf);
        let head = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        head.matvec_w8a8(&scratch.norm_buf, &mut scratch.x_q, &mut scratch.logits, self.kernel_mode);
        Ok(())
    }
}

impl PicoBackend for PicoTransformerI8 {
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

pub fn quantize_and_export_i8(manifest_path: &Path, out_path: &Path) -> Result<JsonValue, String> {
    let fp32 = PicoTransformerFP32::load_from_path(manifest_path)?;
    let t0 = Instant::now();
    let i8m = PicoTransformerI8::from_fp32(&fp32);
    let file_bytes = i8m.save_to_file(out_path)?;
    let quant_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let fp32_bytes = fp32.weights_bytes();
    let compression = (fp32_bytes as f64) / (file_bytes.max(1) as f64);

    Ok(json_obj([
        ("status", JsonValue::String("ok".into())),
        ("output", JsonValue::String(out_path.to_string_lossy().into_owned())),
        ("params", JsonValue::Number(i8m.unique_parameter_count() as f64)),
        ("fp32_weights_bytes", JsonValue::Number(fp32_bytes as f64)),
        ("int8_weights_bytes", JsonValue::Number(i8m.weights_bytes() as f64)),
        ("int8_file_bytes", JsonValue::Number(file_bytes as f64)),
        ("compression_ratio", JsonValue::Number((compression * 1000.0).round() / 1000.0)),
        ("quantize_ms", JsonValue::Number((quant_ms * 100.0).round() / 100.0)),
        ("kernel", JsonValue::String(kernel_label(i8m.kernel_mode).into())),
    ]))
}

pub(crate) struct TestEpisode {
    pub prompt: String,
    pub response: String,
    pub intent: String,
}

pub(crate) fn load_test_episodes(data_jsonl: &Path) -> Result<Vec<TestEpisode>, String> {
    let raw_data = std::fs::read_to_string(data_jsonl)
        .map_err(|e| format!("Failed reading '{}': {e}", data_jsonl.display()))?;
    let mut episodes = Vec::new();
    for line in raw_data.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v = parse_json(trimmed)?;
        let prompt = v.get("prompt").and_then(|x| x.as_str()).ok_or("Missing prompt")?.to_string();
        let response = v.get("response").and_then(|x| x.as_str()).ok_or("Missing response")?.to_string();
        let intent = v.get("intent").and_then(|x| x.as_str()).unwrap_or("").to_string();
        episodes.push(TestEpisode { prompt, response, intent });
    }
    Ok(episodes)
}

pub(crate) fn eval_backend_dataset<B: PicoBackend>(model: &B, episodes: &[TestEpisode]) -> Result<JsonValue, String> {
    let cfg = model.config();
    eval_stepper_dataset(
        cfg,
        model.unique_parameter_count(),
        model.weights_bytes(),
        PicoKvCache::new(cfg).k.iter().map(|v| v.len() * 8).sum(),
        episodes,
        || PicoKvCache::new(cfg),
        |kv| kv.clear(),
        |kv, tid, pos, sc| model.forward_token(tid, pos, kv, sc),
    )
}

pub(crate) fn eval_stepper_dataset<R, S>(
    cfg: &PicoConfig,
    params: usize,
    weights_bytes: usize,
    kv_cache_bytes: usize,
    episodes: &[TestEpisode],
    mut init_kv: impl FnMut() -> R,
    mut reset_kv: impl FnMut(&mut R),
    mut step_fn: S,
) -> Result<JsonValue, String>
where
    S: FnMut(&mut R, u16, usize, &mut PicoScratch) -> Result<(), String>,
{
    let tok = PicoByteTokenizer::default();
    let samp = PicoSamplingConfig {
        max_new_tokens: cfg.ctx_len,
        temperature: 0.0,
        top_k: 0,
        seed: 42,
    };

    let mut ce_sum = 0.0f64;
    let mut tok_correct = 0usize;
    let mut tok_total = 0usize;
    let mut exact_matches = 0usize;
    let mut tool_rows = 0usize;
    let mut json_valid = 0usize;
    let mut tool_name_ok = 0usize;
    let mut invalid_rows = 0usize;
    let mut invalid_rejected = 0usize;
    let mut gen_tokens_total = 0usize;

    let mut kv = init_kv();
    let mut scratch = PicoScratch::new(cfg);

    let t_gen0 = Instant::now();
    for ep in episodes {
        let pref = tok.encode_prompt(&ep.prompt);
        let resp_ids = tok.encode(&ep.response, false, true);
        let mut full = Vec::with_capacity(pref.len() + resp_ids.len());
        full.extend_from_slice(&pref);
        full.extend_from_slice(&resp_ids);

        reset_kv(&mut kv);
        for (pos, &tid) in full[..full.len() - 1].iter().enumerate() {
            step_fn(&mut kv, tid, pos, &mut scratch)?;
            if pos + 1 >= pref.len() {
                let tgt = full[pos + 1] as usize;
                let max_l = scratch.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f64;
                for &v in &scratch.logits {
                    sum_exp += ((v - max_l) as f64).exp();
                }
                let log_p = (scratch.logits[tgt] - max_l) as f64 - sum_exp.ln();
                ce_sum += -log_p;
                let mut dummy = 0u64;
                if PicoTransformerFP32::sample_next(&scratch.logits, &samp, &mut dummy) as usize == tgt {
                    tok_correct += 1;
                }
                tok_total += 1;
            }
        }

        reset_kv(&mut kv);
        let gen = crate::pico::generate_with_stepper(cfg, &tok, &ep.prompt, &samp, |tid, pos, sc| {
            step_fn(&mut kv, tid, pos, sc)
        })?;
        gen_tokens_total += gen.generated_ids.len();
        if gen.text == ep.response {
            exact_matches += 1;
        }
        if ep.response.starts_with('{') {
            tool_rows += 1;
            if let Ok(p_obj) = parse_json(&gen.text) {
                if let Some(p_tool) = p_obj.get("tool").and_then(|v| v.as_str()) {
                    json_valid += 1;
                    if let Ok(g_obj) = parse_json(&ep.response) {
                        if g_obj.get("tool").and_then(|v| v.as_str()) == Some(p_tool) {
                            tool_name_ok += 1;
                        }
                    }
                }
            }
        }
        if ep.intent == "invalid_reject" {
            invalid_rows += 1;
            if gen.text.starts_with("Refused") || gen.text.contains("നിരസിച്ചു") {
                invalid_rejected += 1;
            }
        }
    }
    let gen_secs = t_gen0.elapsed().as_secs_f64().max(1e-6);

    let mean_ce = ce_sum / (tok_total.max(1) as f64);
    let ppl = mean_ce.min(20.0).exp();
    let tok_acc = 100.0 * (tok_correct as f64) / (tok_total.max(1) as f64);
    let em = 100.0 * (exact_matches as f64) / (episodes.len().max(1) as f64);
    let jv = 100.0 * (json_valid as f64) / (tool_rows.max(1) as f64);
    let ta = 100.0 * (tool_name_ok as f64) / (tool_rows.max(1) as f64);
    let ir = 100.0 * (invalid_rejected as f64) / (invalid_rows.max(1) as f64);
    let tps = (gen_tokens_total as f64) / gen_secs;

    Ok(json_obj([
        ("params", JsonValue::Number(params as f64)),
        ("weights_bytes", JsonValue::Number(weights_bytes as f64)),
        ("kv_cache_bytes", JsonValue::Number(kv_cache_bytes as f64)),
        ("answer_ce_loss", JsonValue::Number((mean_ce * 10000.0).round() / 10000.0)),
        ("answer_ppl", JsonValue::Number((ppl * 1000.0).round() / 1000.0)),
        ("next_token_acc_pct", JsonValue::Number((tok_acc * 100.0).round() / 100.0)),
        ("greedy_exact_match_pct", JsonValue::Number((em * 100.0).round() / 100.0)),
        ("tool_json_valid_pct", JsonValue::Number((jv * 100.0).round() / 100.0)),
        ("tool_name_acc_pct", JsonValue::Number((ta * 100.0).round() / 100.0)),
        ("invalid_cmd_reject_pct", JsonValue::Number((ir * 100.0).round() / 100.0)),
        ("cpu_tok_per_sec", JsonValue::Number((tps * 100.0).round() / 100.0)),
    ]))
}

pub fn evaluate_fp32_vs_i8(
    manifest_path: &Path,
    data_jsonl: &Path,
    vectors_path: Option<&Path>,
    report_out: Option<&Path>,
) -> Result<JsonValue, String> {
    let fp32 = PicoTransformerFP32::load_from_path(manifest_path)?;
    let i8m = PicoTransformerI8::from_fp32(&fp32);

    let episodes = load_test_episodes(data_jsonl)?;

    let fp32_eval = eval_backend_dataset(&fp32, &episodes)?;
    let i8_eval = eval_backend_dataset(&i8m, &episodes)?;

    let mut argmax_retained = 0usize;
    let mut seq_retained = 0usize;
    let mut total_cases = 0usize;
    let mut max_logit_diff = 0.0f64;
    let mut sum_logit_diff = 0.0f64;
    let mut n_logits = 0usize;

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
                    let f_log = forward_last_with_backend(&fp32, &pids)?;
                    let q_log = forward_last_with_backend(&i8m, &pids)?;
                    let mut dummy = 0u64;
                    if PicoTransformerFP32::sample_next(&f_log, &samp, &mut dummy)
                        == PicoTransformerFP32::sample_next(&q_log, &samp, &mut dummy)
                    {
                        argmax_retained += 1;
                    }
                    let f_gen = generate_with_backend(&fp32, &tok, prompt, &samp)?;
                    let q_gen = generate_with_backend(&i8m, &tok, prompt, &samp)?;
                    if f_gen.text == q_gen.text {
                        seq_retained += 1;
                    }
                    for (&fv, &qv) in f_log.iter().zip(q_log.iter()) {
                        let d = (fv - qv).abs() as f64;
                        if d > max_logit_diff {
                            max_logit_diff = d;
                        }
                        sum_logit_diff += d;
                        n_logits += 1;
                    }
                    total_cases += 1;
                }
            }
        }
    }

    let fp32_b = fp32.weights_bytes();
    let i8_b = i8m.weights_bytes();
    let i8_file_b = i8m.to_bytes().len();
    let report = json_obj([
        ("phase", JsonValue::Number(5.0)),
        ("dataset_rows", JsonValue::Number(episodes.len() as f64)),
        ("fp32_weights_bytes", JsonValue::Number(fp32_b as f64)),
        ("int8_weights_bytes", JsonValue::Number(i8_b as f64)),
        ("int8_file_bytes", JsonValue::Number(i8_file_b as f64)),
        ("compression_ratio", JsonValue::Number(((fp32_b as f64) / (i8_b.max(1) as f64) * 1000.0).round() / 1000.0)),
        ("parity_cases", JsonValue::Number(total_cases as f64)),
        ("argmax_retained", JsonValue::Number(argmax_retained as f64)),
        ("greedy_text_retained", JsonValue::Number(seq_retained as f64)),
        ("i8_vs_fp32_max_logit_diff", JsonValue::Number((max_logit_diff * 1e6).round() / 1e6)),
        ("i8_vs_fp32_mean_logit_diff", JsonValue::Number(((sum_logit_diff / (n_logits.max(1) as f64)) * 1e6).round() / 1e6)),
        ("fp32_eval", fp32_eval),
        ("int8_eval", i8_eval),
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
    use crate::pico::{default_parity_vectors_path, default_pico_manifest_path};

    #[test]
    fn test_i8_dot_scalar_vs_avx2_bit_exact() {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for i in 0..141 {
            a.push((((i * 37) % 254) as i32 - 127) as i8);
            b.push((((i * 53) % 254) as i32 - 127) as i8);
        }
        for len in [13, 16, 31, 64, 128, 141] {
            let s = dot_i8_i32_scalar(&a[..len], &b[..len]);
            let d = dot_i8_i32_dispatch(&a[..len], &b[..len], KernelMode::Avx2Fma);
            assert_eq!(s, d, "Scalar vs AVX2 mismatch at len={len}");
        }
    }

    #[test]
    fn test_pico_i8_roundtrip_and_tamper_rejection() {
        let Some(manifest) = default_pico_manifest_path() else {
            return;
        };
        let fp32 = PicoTransformerFP32::load_from_manifest(&manifest).unwrap();
        let i8m = PicoTransformerI8::from_fp32(&fp32);
        let mut bytes = i8m.to_bytes();
        let loaded = PicoTransformerI8::from_bytes(&bytes).unwrap();
        assert_eq!(loaded.unique_parameter_count(), 86_912);
        assert!(loaded.weights_bytes() < 100_000, "Expected <100 KB, got {}", loaded.weights_bytes());

        let tok = PicoByteTokenizer::default();
        let g1 = generate_with_backend(&i8m, &tok, "what is iyal", &PicoSamplingConfig::default()).unwrap();
        let g2 = generate_with_backend(&loaded, &tok, "what is iyal", &PicoSamplingConfig::default()).unwrap();
        assert_eq!(g1.generated_ids, g2.generated_ids);
        assert_eq!(g1.text, "Offline edge AI.");

        // Tamper one payload byte -> SHA-256 check must reject
        bytes[30] ^= 0x55;
        assert!(PicoTransformerI8::from_bytes(&bytes).is_err());
    }

    #[test]
    fn test_pico_i8_compression_and_retention() {
        let Some(manifest) = default_pico_manifest_path() else {
            return;
        };
        let vectors = default_parity_vectors_path();
        let test_path = if Path::new("finetune/data/pico/test.jsonl").is_file() {
            Path::new("finetune/data/pico/test.jsonl")
        } else if Path::new("../finetune/data/pico/test.jsonl").is_file() {
            Path::new("../finetune/data/pico/test.jsonl")
        } else {
            return;
        };
        let rep = evaluate_fp32_vs_i8(&manifest, test_path, vectors.as_deref(), None).unwrap();
        let comp = rep.get("compression_ratio").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let retained = rep.get("argmax_retained").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let cases = rep.get("parity_cases").and_then(|v| v.as_f64()).unwrap_or(1.0);
        assert!(comp > 3.5, "Expected >3.5x compression, got {comp}");
        assert!(retained >= cases - 1.0, "Too many INT8 argmax drifts: {retained}/{cases}");
    }
}
