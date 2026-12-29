//! Zero-allocation Flash-XIP INT8 Transformer model view & static SRAM activation arena.

use crate::math::{
    dot_f32_core, dot_i8_i32_core, gelu_tanh_f32, layernorm_core, round_clamped_i8,
    sha256_hex_core, softmax_inplace_core, sqrt_f32,
};
use crate::runtime::RuntimeHooks;

pub const PICO_I8_MAGIC: &[u8; 4] = b"IYL8";
pub const PICO_IYLM_MAGIC: &[u8; 4] = b"IYLM";
pub const PICO_MAX_LAYERS: usize = 2;
pub const PICO_MAX_CTX: usize = 64;
pub const PICO_MAX_DIM: usize = 64;
pub const PICO_MAX_FF: usize = 128;
pub const PICO_MAX_VOCAB: usize = 260;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreError {
    TruncatedBinary,
    InvalidMagic,
    UnsupportedVersion(u32),
    ChecksumMismatch,
    InvalidConfig,
    InsufficientMemory { required: usize, available: usize },
    ContextExceeded { pos: usize, ctx_len: usize },
    TokenOutOfBounds { token_id: u16, vocab_size: usize },
    StackOverflowRisk { free_bytes: usize, min_bytes: usize },
}

#[derive(Debug, Clone, Copy)]
pub struct PicoCoreConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub ctx_len: usize,
    pub tie_embeddings: bool,
    pub norm_eps: f32,
}

impl PicoCoreConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads.max(1)
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.vocab_size == 0
            || self.vocab_size > PICO_MAX_VOCAB
            || self.d_model == 0
            || self.d_model > PICO_MAX_DIM
            || self.n_layers == 0
            || self.n_layers > PICO_MAX_LAYERS
            || self.n_heads == 0
            || self.d_model % self.n_heads != 0
            || self.d_ff == 0
            || self.d_ff > PICO_MAX_FF
            || self.ctx_len == 0
            || self.ctx_len > PICO_MAX_CTX
            || !self.norm_eps.is_finite()
            || self.norm_eps <= 0.0
        {
            return Err(CoreError::InvalidConfig);
        }
        Ok(())
    }

    pub fn required_arena_bytes(&self) -> usize {
        let kv = 2 * self.n_layers * self.ctx_len * self.d_model * 4;
        let scratch = (self.d_model * 5 + self.ctx_len + self.d_ff + self.vocab_size) * 4
            + self.d_model.max(self.d_ff);
        kv + scratch
    }
}

/// Zero-heap static activation + KV-cache arena suitable for `.bss` or stack placement.
#[derive(Clone)]
pub struct StaticArena {
    pub k_cache: [f32; PICO_MAX_LAYERS * PICO_MAX_CTX * PICO_MAX_DIM],
    pub v_cache: [f32; PICO_MAX_LAYERS * PICO_MAX_CTX * PICO_MAX_DIM],
    pub x: [f32; PICO_MAX_DIM],
    pub norm_buf: [f32; PICO_MAX_DIM],
    pub q: [f32; PICO_MAX_DIM],
    pub attn_out: [f32; PICO_MAX_DIM],
    pub attn_scores: [f32; PICO_MAX_CTX],
    pub proj: [f32; PICO_MAX_DIM],
    pub ff_hidden: [f32; PICO_MAX_FF],
    pub logits: [f32; PICO_MAX_VOCAB],
    pub x_q: [i8; PICO_MAX_FF],
}

impl StaticArena {
    pub const fn new() -> Self {
        Self {
            k_cache: [0.0; PICO_MAX_LAYERS * PICO_MAX_CTX * PICO_MAX_DIM],
            v_cache: [0.0; PICO_MAX_LAYERS * PICO_MAX_CTX * PICO_MAX_DIM],
            x: [0.0; PICO_MAX_DIM],
            norm_buf: [0.0; PICO_MAX_DIM],
            q: [0.0; PICO_MAX_DIM],
            attn_out: [0.0; PICO_MAX_DIM],
            attn_scores: [0.0; PICO_MAX_CTX],
            proj: [0.0; PICO_MAX_DIM],
            ff_hidden: [0.0; PICO_MAX_FF],
            logits: [0.0; PICO_MAX_VOCAB],
            x_q: [0; PICO_MAX_FF],
        }
    }

    pub const fn static_byte_size() -> usize {
        core::mem::size_of::<Self>()
    }

    pub fn clear_kv(&mut self) {
        self.k_cache.fill(0.0);
        self.v_cache.fill(0.0);
    }
}

/// Read-only zero-copy reference into Flash/XIP `.iyl8` weight matrix (`rows x cols`).
#[derive(Debug, Clone, Copy)]
pub struct FlashMatrixView<'a> {
    pub rows: usize,
    pub cols: usize,
    pub scales_le: &'a [u8], // rows * 4 little-endian f32 bytes
    pub q_bytes: &'a [u8],   // rows * cols i8 bytes stored as u8
}

#[inline]
fn read_le_f32(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline]
fn read_le_u32(raw: &[u8], pos: &mut usize) -> Result<u32, CoreError> {
    if *pos + 4 > raw.len() {
        return Err(CoreError::TruncatedBinary);
    }
    let v = u32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], raw[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

#[inline]
fn read_f32_bytes<'a>(raw: &'a [u8], pos: &mut usize, count: usize) -> Result<&'a [u8], CoreError> {
    let nbytes = count.checked_mul(4).ok_or(CoreError::TruncatedBinary)?;
    if *pos + nbytes > raw.len() {
        return Err(CoreError::TruncatedBinary);
    }
    let slice = &raw[*pos..*pos + nbytes];
    *pos += nbytes;
    Ok(slice)
}

impl<'a> FlashMatrixView<'a> {
    fn parse(raw: &'a [u8], pos: &mut usize) -> Result<Self, CoreError> {
        let rows = read_le_u32(raw, pos)? as usize;
        let cols = read_le_u32(raw, pos)? as usize;
        let scales_le = read_f32_bytes(raw, pos, rows)?;
        let elems = rows.checked_mul(cols).ok_or(CoreError::TruncatedBinary)?;
        if *pos + elems > raw.len() {
            return Err(CoreError::TruncatedBinary);
        }
        let q_bytes = &raw[*pos..*pos + elems];
        *pos += elems;
        Ok(Self { rows, cols, scales_le, q_bytes })
    }

    #[inline]
    fn scale(&self, row: usize) -> f32 {
        let off = row * 4;
        read_le_f32(&self.scales_le[off..off + 4])
    }

    pub fn dequant_row(&self, row: usize, out: &mut [f32]) {
        let sc = self.scale(row);
        let src = &self.q_bytes[row * self.cols..(row + 1) * self.cols];
        for (dst, &qb) in out.iter_mut().zip(src.iter()) {
            *dst = ((qb as i8) as f32) * sc;
        }
    }

    pub fn matvec_w8a8(&self, x: &[f32], x_q: &mut [i8], out: &mut [f32]) {
        let cols = self.cols;
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &v in &x[..cols] {
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
        let span = vmax - vmin;
        let mid = 0.5 * (vmax + vmin);
        let scale_x = if span < 1e-8 { 0.0 } else { span / 254.0 };
        if scale_x > 0.0 {
            let inv = 1.0 / scale_x;
            for j in 0..cols {
                x_q[j] = round_clamped_i8((x[j] - mid) * inv);
            }
        } else {
            x_q[..cols].fill(0);
        }

        // Exact integer dot product + per-row integer sum offset without SRAM weight tables.
        for r in 0..self.rows {
            let row_u8 = &self.q_bytes[r * cols..(r + 1) * cols];
            let mut dot_i32 = 0i32;
            let mut w_sum = 0i32;
            for j in 0..cols {
                let qw = row_u8[j] as i8;
                w_sum += qw as i32;
                dot_i32 += (qw as i32) * (x_q[j] as i32);
            }
            let acc = (dot_i32 as f32) * scale_x + mid * (w_sum as f32);
            out[r] = acc * self.scale(r);
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FlashLayerView<'a> {
    pub ln1_w: &'a [u8],
    pub ln1_b: &'a [u8],
    pub wq: FlashMatrixView<'a>,
    pub wk: FlashMatrixView<'a>,
    pub wv: FlashMatrixView<'a>,
    pub wo: FlashMatrixView<'a>,
    pub ln2_w: &'a [u8],
    pub ln2_b: &'a [u8],
    pub fc1: FlashMatrixView<'a>,
    pub fc2: FlashMatrixView<'a>,
}

fn fill_f32_from_le(src_le: &[u8], dst: &mut [f32]) {
    for (d, ch) in dst.iter_mut().zip(src_le.chunks_exact(4)) {
        *d = read_le_f32(ch);
    }
}

/// Zero-heap Flash-XIP view over an `.iyl8` binary embedded in Flash `.rodata`.
#[derive(Debug, Clone)]
pub struct FlashI8Model<'a> {
    pub cfg: PicoCoreConfig,
    pub tok_emb: FlashMatrixView<'a>,
    pub pos_emb: FlashMatrixView<'a>,
    pub layers: [Option<FlashLayerView<'a>>; PICO_MAX_LAYERS],
    pub ln_f_w: &'a [u8],
    pub ln_f_b: &'a [u8],
    pub lm_head: Option<FlashMatrixView<'a>>,
    pub flash_bytes: usize,
}

impl<'a> FlashI8Model<'a> {
    /// Parse either raw `.iyl8` (`IYL8`) or compiled `.iyalm` (`IYLM`) directly from Flash `.rodata`.
    pub fn parse(raw: &'a [u8]) -> Result<Self, CoreError> {
        if raw.len() < 16 + 64 {
            return Err(CoreError::TruncatedBinary);
        }
        if &raw[..4] == PICO_IYLM_MAGIC {
            let total_end = raw.len() - 64;
            let expected_sha = &raw[total_end..];
            if sha256_hex_core(&raw[..total_end]).as_slice() != expected_sha {
                return Err(CoreError::ChecksumMismatch);
            }
            let body = &raw[..total_end];
            let mut pos = 4usize;
            let ver = read_le_u32(body, &mut pos)?;
            if ver != 1 {
                return Err(CoreError::UnsupportedVersion(ver));
            }
            let header_len = read_le_u32(body, &mut pos)? as usize;
            if pos + header_len + 4 > body.len() {
                return Err(CoreError::TruncatedBinary);
            }
            pos += header_len;
            let payload_len = read_le_u32(body, &mut pos)? as usize;
            if pos + payload_len > body.len() {
                return Err(CoreError::TruncatedBinary);
            }
            let mut model = Self::parse_iyl8(&body[pos..pos + payload_len])?;
            model.flash_bytes = raw.len();
            return Ok(model);
        }
        Self::parse_iyl8(raw)
    }

    fn parse_iyl8(raw: &'a [u8]) -> Result<Self, CoreError> {
        if raw.len() < 8 + 32 + 64 {
            return Err(CoreError::TruncatedBinary);
        }
        if &raw[..4] != PICO_I8_MAGIC {
            return Err(CoreError::InvalidMagic);
        }
        let payload_end = raw.len() - 64;
        let expected_sha = &raw[payload_end..];
        let actual_sha = sha256_hex_core(&raw[..payload_end]);
        if actual_sha.as_slice() != expected_sha {
            return Err(CoreError::ChecksumMismatch);
        }

        let payload = &raw[..payload_end];
        let mut pos = 4usize;
        let ver = read_le_u32(payload, &mut pos)?;
        if ver != 1 {
            return Err(CoreError::UnsupportedVersion(ver));
        }

        let cfg = PicoCoreConfig {
            vocab_size: read_le_u32(payload, &mut pos)? as usize,
            d_model: read_le_u32(payload, &mut pos)? as usize,
            n_layers: read_le_u32(payload, &mut pos)? as usize,
            n_heads: read_le_u32(payload, &mut pos)? as usize,
            d_ff: read_le_u32(payload, &mut pos)? as usize,
            ctx_len: read_le_u32(payload, &mut pos)? as usize,
            tie_embeddings: read_le_u32(payload, &mut pos)? != 0,
            norm_eps: read_le_f32(read_f32_bytes(payload, &mut pos, 1)?),
        };
        cfg.validate()?;

        let d = cfg.d_model;
        let tok_emb = FlashMatrixView::parse(payload, &mut pos)?;
        let pos_emb = FlashMatrixView::parse(payload, &mut pos)?;
        let mut layers = [None, None];
        for slot in layers.iter_mut().take(cfg.n_layers) {
            let ln1_w = read_f32_bytes(payload, &mut pos, d)?;
            let ln1_b = read_f32_bytes(payload, &mut pos, d)?;
            let wq = FlashMatrixView::parse(payload, &mut pos)?;
            let wk = FlashMatrixView::parse(payload, &mut pos)?;
            let wv = FlashMatrixView::parse(payload, &mut pos)?;
            let wo = FlashMatrixView::parse(payload, &mut pos)?;
            let ln2_w = read_f32_bytes(payload, &mut pos, d)?;
            let ln2_b = read_f32_bytes(payload, &mut pos, d)?;
            let fc1 = FlashMatrixView::parse(payload, &mut pos)?;
            let fc2 = FlashMatrixView::parse(payload, &mut pos)?;
            *slot = Some(FlashLayerView {
                ln1_w, ln1_b, wq, wk, wv, wo, ln2_w, ln2_b, fc1, fc2,
            });
        }
        let ln_f_w = read_f32_bytes(payload, &mut pos, d)?;
        let ln_f_b = read_f32_bytes(payload, &mut pos, d)?;
        if pos >= payload.len() {
            return Err(CoreError::TruncatedBinary);
        }
        let has_head = payload[pos] != 0;
        pos += 1;
        let lm_head = if has_head {
            Some(FlashMatrixView::parse(payload, &mut pos)?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            tok_emb,
            pos_emb,
            layers,
            ln_f_w,
            ln_f_b,
            lm_head,
            flash_bytes: raw.len(),
        })
    }

    pub fn forward_token(
        &self,
        token_id: u16,
        pos: usize,
        arena: &mut StaticArena,
        hooks: &mut dyn RuntimeHooks,
    ) -> Result<(), CoreError> {
        let tid = token_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(CoreError::TokenOutOfBounds {
                token_id,
                vocab_size: self.cfg.vocab_size,
            });
        }
        if pos >= self.cfg.ctx_len {
            return Err(CoreError::ContextExceeded {
                pos,
                ctx_len: self.cfg.ctx_len,
            });
        }
        let stack_free = hooks.stack_free_bytes();
        let min_stack = hooks.min_stack_bytes();
        if stack_free < min_stack {
            return Err(CoreError::StackOverflowRisk {
                free_bytes: stack_free,
                min_bytes: min_stack,
            });
        }

        let d = self.cfg.d_model;
        let ff = self.cfg.d_ff;
        let nh = self.cfg.n_heads;
        let hd = self.cfg.head_dim();
        let scale = 1.0 / sqrt_f32(hd as f32);

        self.tok_emb.dequant_row(tid, &mut arena.x[..d]);
        self.pos_emb.dequant_row(pos, &mut arena.proj[..d]);
        for i in 0..d {
            arena.x[i] += arena.proj[i];
        }

        // Temporary stack-only buffers for small d=64 LayerNorm parameters (256 bytes each).
        let mut ln_w = [0.0f32; PICO_MAX_DIM];
        let mut ln_b = [0.0f32; PICO_MAX_DIM];

        for l_idx in 0..self.cfg.n_layers {
            let lw = self.layers[l_idx].ok_or(CoreError::InvalidConfig)?;
            let kv_base = l_idx * self.cfg.ctx_len * d;
            let k_off = kv_base + pos * d;

            fill_f32_from_le(lw.ln1_w, &mut ln_w[..d]);
            fill_f32_from_le(lw.ln1_b, &mut ln_b[..d]);
            layernorm_core(&arena.x[..d], &ln_w[..d], &ln_b[..d], self.cfg.norm_eps, &mut arena.norm_buf[..d]);

            lw.wq.matvec_w8a8(&arena.norm_buf[..d], &mut arena.x_q, &mut arena.q[..d]);
            lw.wk.matvec_w8a8(&arena.norm_buf[..d], &mut arena.x_q, &mut arena.k_cache[k_off..k_off + d]);
            lw.wv.matvec_w8a8(&arena.norm_buf[..d], &mut arena.x_q, &mut arena.v_cache[k_off..k_off + d]);

            arena.attn_out[..d].fill(0.0);
            for h in 0..nh {
                let h_off = h * hd;
                let scores = &mut arena.attn_scores[..=pos];
                for (t, slot) in scores.iter_mut().enumerate() {
                    let t_off = kv_base + t * d + h_off;
                    *slot = dot_f32_core(&arena.q[h_off..h_off + hd], &arena.k_cache[t_off..t_off + hd]) * scale;
                }
                softmax_inplace_core(scores);
                for (t, &w) in scores.iter().enumerate() {
                    let t_off = kv_base + t * d + h_off;
                    for j in 0..hd {
                        arena.attn_out[h_off + j] += w * arena.v_cache[t_off + j];
                    }
                }
            }

            lw.wo.matvec_w8a8(&arena.attn_out[..d], &mut arena.x_q, &mut arena.proj[..d]);
            for i in 0..d {
                arena.x[i] += arena.proj[i];
            }

            fill_f32_from_le(lw.ln2_w, &mut ln_w[..d]);
            fill_f32_from_le(lw.ln2_b, &mut ln_b[..d]);
            layernorm_core(&arena.x[..d], &ln_w[..d], &ln_b[..d], self.cfg.norm_eps, &mut arena.norm_buf[..d]);
            lw.fc1.matvec_w8a8(&arena.norm_buf[..d], &mut arena.x_q, &mut arena.ff_hidden[..ff]);
            for v in &mut arena.ff_hidden[..ff] {
                *v = gelu_tanh_f32(*v);
            }
            lw.fc2.matvec_w8a8(&arena.ff_hidden[..ff], &mut arena.x_q, &mut arena.proj[..d]);
            for i in 0..d {
                arena.x[i] += arena.proj[i];
            }

            hooks.feed_watchdog(l_idx);
        }

        fill_f32_from_le(self.ln_f_w, &mut ln_w[..d]);
        fill_f32_from_le(self.ln_f_b, &mut ln_b[..d]);
        layernorm_core(&arena.x[..d], &ln_w[..d], &ln_b[..d], self.cfg.norm_eps, &mut arena.norm_buf[..d]);

        let head = self.lm_head.as_ref().unwrap_or(&self.tok_emb);
        head.matvec_w8a8(&arena.norm_buf[..d], &mut arena.x_q, &mut arena.logits[..self.cfg.vocab_size]);
        Ok(())
    }

    pub fn argmax_logit(&self, arena: &StaticArena) -> u16 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in arena.logits[..self.cfg.vocab_size].iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u16
    }

    #[allow(dead_code)]
    pub fn dot_i8(&self, a: &[i8], b: &[i8]) -> i32 {
        dot_i8_i32_core(a, b)
    }
}
