//! Native Zero-Dependency FP32 Inference Engine for IYAL Pico (`TinyByteTransformer`).
//!
//! Matches the Phase 2 PyTorch reference architecture:
//! - Lossless UTF-8 byte vocabulary (`256` bytes + `<pad>`, `<bos>`, `<eos>`, `<unk>` = `260`)
//! - Learned positional embeddings (`ctx_len = 64`) & weight-tied input/output embeddings
//! - Pre-norm causal multi-head attention (`LayerNorm` + `tanh`-GELU MLP) with KV cache

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::json::{parse_json, JsonValue};
use crate::tensor::{
    add_inplace, dot_f32_dispatch, gelu, layernorm, matvec_f32, softmax_inplace, CpuFeatures,
    KernelMode,
};

pub const PICO_MAGIC: &[u8; 4] = b"IYLP";
pub const PICO_FORMAT_VERSION: u32 = 1;
pub const PAD_ID: u16 = 256;
pub const BOS_ID: u16 = 257;
pub const EOS_ID: u16 = 258;
pub const UNK_ID: u16 = 259;
pub const DEFAULT_VOCAB_SIZE: usize = 260;

#[derive(Debug, Clone)]
pub struct PicoByteTokenizer {
    pub vocab_size: usize,
}

impl Default for PicoByteTokenizer {
    fn default() -> Self {
        Self {
            vocab_size: DEFAULT_VOCAB_SIZE,
        }
    }
}

impl PicoByteTokenizer {
    /// Format a raw user prompt into the causal episode prefix `U:{prompt}\nA:`.
    pub fn format_prompt(&self, prompt: &str) -> String {
        format!("U:{prompt}\nA:")
    }

    /// Encode UTF-8 text losslessly into byte token IDs (`0..=255`), optionally wrapping `<bos>`/`<eos>`.
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u16> {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() + 2);
        if add_bos {
            out.push(BOS_ID);
        }
        for &b in bytes {
            out.push(b as u16);
        }
        if add_eos {
            out.push(EOS_ID);
        }
        out
    }

    /// Encode a user prompt using the canonical `<bos>U:{prompt}\nA:` causal prefix.
    pub fn encode_prompt(&self, prompt: &str) -> Vec<u16> {
        let formatted = self.format_prompt(prompt);
        self.encode(&formatted, true, false)
    }

    /// Decode byte/special token IDs back into valid UTF-8 text (lossy on truncated sequences).
    pub fn decode(&self, ids: &[u16], skip_specials: bool) -> String {
        let mut raw = Vec::with_capacity(ids.len());
        for &tid in ids {
            if tid <= 255 {
                raw.push(tid as u8);
            } else if !skip_specials {
                let tag = match tid {
                    PAD_ID => b"<pad>".as_slice(),
                    BOS_ID => b"<bos>".as_slice(),
                    EOS_ID => b"<eos>".as_slice(),
                    UNK_ID => b"<unk>".as_slice(),
                    _ => b"<unk>".as_slice(),
                };
                raw.extend_from_slice(tag);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

#[derive(Debug, Clone)]
pub struct PicoConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub ctx_len: usize,
    pub tie_embeddings: bool,
    pub norm_eps: f32,
}

impl Default for PicoConfig {
    fn default() -> Self {
        Self {
            vocab_size: DEFAULT_VOCAB_SIZE,
            d_model: 64,
            n_layers: 2,
            n_heads: 4,
            d_ff: 128,
            ctx_len: 64,
            tie_embeddings: true,
            norm_eps: 1e-5,
        }
    }
}

impl PicoConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads.max(1)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 || self.d_model == 0 || self.n_layers == 0 || self.n_heads == 0 || self.ctx_len == 0 || self.d_ff == 0 {
            return Err("PicoConfig dimensions must all be non-zero".into());
        }
        if self.d_model % self.n_heads != 0 {
            return Err(format!("d_model ({}) must be divisible by n_heads ({})", self.d_model, self.n_heads));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err("norm_eps must be finite and positive".into());
        }
        Ok(())
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let get_u = |k: &str, def: usize| -> usize {
            v.get(k).and_then(|x| x.as_f64()).map(|n| n.max(0.0) as usize).unwrap_or(def)
        };
        let cfg = Self {
            vocab_size: get_u("vocab_size", DEFAULT_VOCAB_SIZE),
            d_model: get_u("d_model", 64),
            n_layers: get_u("n_layers", 2),
            n_heads: get_u("n_heads", 4),
            d_ff: get_u("d_ff", 128),
            ctx_len: get_u("ctx_len", 64),
            tie_embeddings: v.get("tie_embeddings").and_then(|x| x.as_bool()).unwrap_or(true),
            norm_eps: v.get("norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-5) as f32,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Debug, Clone)]
pub struct PicoLayerWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub fc1: Vec<f32>,
    pub fc2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct PicoKvCache {
    pub k: Vec<Vec<f32>>, // [n_layers][ctx_len * d_model]
    pub v: Vec<Vec<f32>>, // [n_layers][ctx_len * d_model]
}

impl PicoKvCache {
    pub fn new(cfg: &PicoConfig) -> Self {
        let layer_elems = cfg.ctx_len * cfg.d_model;
        Self {
            k: vec![vec![0.0f32; layer_elems]; cfg.n_layers],
            v: vec![vec![0.0f32; layer_elems]; cfg.n_layers],
        }
    }

    pub fn clear(&mut self) {
        for layer in &mut self.k {
            layer.fill(0.0);
        }
        for layer in &mut self.v {
            layer.fill(0.0);
        }
    }
}

#[derive(Debug, Clone)]
pub struct PicoScratch {
    pub x: Vec<f32>,
    pub norm_buf: Vec<f32>,
    pub q: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub attn_scores: Vec<f32>,
    pub proj: Vec<f32>,
    pub ff_hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub x_q: Vec<i8>,
}

impl PicoScratch {
    pub fn new(cfg: &PicoConfig) -> Self {
        Self {
            x: vec![0.0f32; cfg.d_model],
            norm_buf: vec![0.0f32; cfg.d_model],
            q: vec![0.0f32; cfg.d_model],
            attn_out: vec![0.0f32; cfg.d_model],
            attn_scores: vec![0.0f32; cfg.ctx_len],
            proj: vec![0.0f32; cfg.d_model],
            ff_hidden: vec![0.0f32; cfg.d_ff],
            logits: vec![0.0f32; cfg.vocab_size],
            x_q: vec![0i8; cfg.d_model.max(cfg.d_ff)],
        }
    }
}

pub trait PicoBackend {
    fn config(&self) -> &PicoConfig;
    fn unique_parameter_count(&self) -> usize;
    fn weights_bytes(&self) -> usize;
    fn kernel_mode(&self) -> KernelMode;
    fn forward_token(
        &self,
        token_id: u16,
        pos: usize,
        kv: &mut PicoKvCache,
        scratch: &mut PicoScratch,
    ) -> Result<(), String>;
}

pub(crate) fn causal_head_attention(
    cfg: &PicoConfig,
    pos: usize,
    kv: &PicoKvCache,
    layer_idx: usize,
    mode: KernelMode,
    s: &mut PicoScratch,
) {
    let d = cfg.d_model;
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let k_all = &kv.k[layer_idx];
    let v_all = &kv.v[layer_idx];
    s.attn_out.fill(0.0);

    for h in 0..nh {
        let h_off = h * hd;
        let q_h = &s.q[h_off..h_off + hd];
        let scores = &mut s.attn_scores[..=pos];
        for (t, slot) in scores.iter_mut().enumerate() {
            let k_h = &k_all[t * d + h_off..t * d + h_off + hd];
            *slot = dot_f32_dispatch(q_h, k_h, mode) * scale;
        }
        softmax_inplace(scores);

        let out_h = &mut s.attn_out[h_off..h_off + hd];
        for (t, &w) in scores.iter().enumerate() {
            let v_h = &v_all[t * d + h_off..t * d + h_off + hd];
            for j in 0..hd {
                out_h[j] += w * v_h[j];
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct PicoSamplingConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for PicoSamplingConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 48,
            temperature: 0.0,
            top_k: 0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PicoGenResult {
    pub prompt: String,
    pub prompt_ids: Vec<u16>,
    pub generated_ids: Vec<u16>,
    pub text: String,
    pub last_prompt_logits: Vec<f32>,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub tokens_per_sec: f64,
}

#[derive(Debug, Clone)]
pub struct PicoTransformerFP32 {
    pub cfg: PicoConfig,
    pub tok_emb: Vec<f32>,
    pub pos_emb: Vec<f32>,
    pub layers: Vec<PicoLayerWeights>,
    pub ln_f_w: Vec<f32>,
    pub ln_f_b: Vec<f32>,
    pub lm_head: Option<Vec<f32>>,
    pub kernel_mode: KernelMode,
}

struct TensorEntry<'a> {
    offset: usize,
    nbytes: usize,
    shape: Vec<usize>,
    tied_to: Option<&'a str>,
}

fn read_f32_tensor(
    bin: &[u8],
    index: &HashMap<&str, TensorEntry<'_>>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, String> {
    let ent = index
        .get(name)
        .ok_or_else(|| format!("Missing tensor '{name}' in manifest"))?;
    if ent.tied_to.is_some() {
        return Err(format!("Unexpected tied alias for '{name}'"));
    }
    if ent.shape != expected_shape {
        return Err(format!(
            "Shape mismatch for '{name}': got {:?}, expected {:?}",
            ent.shape, expected_shape
        ));
    }
    let expected_elems: usize = expected_shape.iter().product();
    let expected_bytes = expected_elems.checked_mul(4).ok_or("Tensor size overflow")?;
    if ent.nbytes != expected_bytes {
        return Err(format!(
            "Byte count mismatch for '{name}': got {}, expected {expected_bytes}",
            ent.nbytes
        ));
    }
    let end = ent.offset.checked_add(ent.nbytes).ok_or("Offset overflow")?;
    if end > bin.len() {
        return Err(format!("Tensor '{name}' extends past EOF ({end} > {})", bin.len()));
    }
    let slice = &bin[ent.offset..end];
    let mut vals = Vec::with_capacity(expected_elems);
    for chunk in slice.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return Err(format!("Non-finite FP32 value detected in tensor '{name}'"));
        }
        vals.push(v);
    }
    Ok(vals)
}

fn read_ln_pair(
    bin: &[u8],
    index: &HashMap<&str, TensorEntry<'_>>,
    prefix: &str,
    d: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let w = read_f32_tensor(bin, index, &format!("{prefix}.weight"), &[d])?;
    let b = read_f32_tensor(bin, index, &format!("{prefix}.bias"), &[d])?;
    Ok((w, b))
}

impl PicoTransformerFP32 {
    /// Load from either `*.json` manifest or `*.bin` weight file (resolving companion `.json`).
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let manifest_path = if path.extension().and_then(|e| e.to_str()) == Some("bin") {
            path.with_extension("json")
        } else {
            path.to_path_buf()
        };
        Self::load_from_manifest(&manifest_path)
    }

    pub fn load_from_manifest(manifest_path: &Path) -> Result<Self, String> {
        let json_str = std::fs::read_to_string(manifest_path)
            .map_err(|e| format!("Failed reading manifest '{}': {e}", manifest_path.display()))?;
        let root = parse_json(&json_str)?;

        let fmt = root.get("format").and_then(|v| v.as_str()).unwrap_or("");
        if fmt != "iyal_pico_fp32_v1" {
            return Err(format!("Unsupported pico manifest format '{fmt}'"));
        }
        let cfg_val = root.get("config").ok_or("Missing 'config' in manifest")?;
        let cfg = PicoConfig::from_json(cfg_val)?;

        let bin_rel = root
            .get("weights_bin")
            .and_then(|v| v.as_str())
            .ok_or("Missing 'weights_bin' in manifest")?;
        let bin_path = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(bin_rel);
        let bin = std::fs::read(&bin_path)
            .map_err(|e| format!("Failed reading weights '{}': {e}", bin_path.display()))?;
        if bin.len() < 8 || &bin[..4] != PICO_MAGIC {
            return Err("Invalid IYLP weights binary header".into());
        }
        let ver = u32::from_le_bytes([bin[4], bin[5], bin[6], bin[7]]);
        if ver != PICO_FORMAT_VERSION {
            return Err(format!("Unsupported IYLP version {ver}"));
        }

        let tensors_arr = root
            .get("tensors")
            .and_then(|v| v.as_array())
            .ok_or("Missing 'tensors' array in manifest")?;
        let mut index = HashMap::with_capacity(tensors_arr.len());
        for t in tensors_arr {
            let name = t.get("name").and_then(|v| v.as_str()).ok_or("Tensor missing name")?;
            let shape: Vec<usize> = t
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or("Tensor missing shape")?
                .iter()
                .filter_map(|x| x.as_f64().map(|n| n.max(0.0) as usize))
                .collect();
            let tied_to = t.get("tied_to").and_then(|v| v.as_str());
            let offset = t.get("offset").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
            let nbytes = t.get("nbytes").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
            index.insert(
                name,
                TensorEntry {
                    offset,
                    nbytes,
                    shape,
                    tied_to,
                },
            );
        }

        let (d, ff, v, ctx) = (cfg.d_model, cfg.d_ff, cfg.vocab_size, cfg.ctx_len);
        let tok_emb = read_f32_tensor(&bin, &index, "tok_emb.weight", &[v, d])?;
        let pos_emb = read_f32_tensor(&bin, &index, "pos_emb.weight", &[ctx, d])?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let (ln1_w, ln1_b) = read_ln_pair(&bin, &index, &format!("blocks.{i}.ln1"), d)?;
            let wq = read_f32_tensor(&bin, &index, &format!("blocks.{i}.attn.q_proj.weight"), &[d, d])?;
            let wk = read_f32_tensor(&bin, &index, &format!("blocks.{i}.attn.k_proj.weight"), &[d, d])?;
            let wv = read_f32_tensor(&bin, &index, &format!("blocks.{i}.attn.v_proj.weight"), &[d, d])?;
            let wo = read_f32_tensor(&bin, &index, &format!("blocks.{i}.attn.o_proj.weight"), &[d, d])?;
            let (ln2_w, ln2_b) = read_ln_pair(&bin, &index, &format!("blocks.{i}.ln2"), d)?;
            let fc1 = read_f32_tensor(&bin, &index, &format!("blocks.{i}.fc1.weight"), &[ff, d])?;
            let fc2 = read_f32_tensor(&bin, &index, &format!("blocks.{i}.fc2.weight"), &[d, ff])?;
            layers.push(PicoLayerWeights {
                ln1_w,
                ln1_b,
                wq,
                wk,
                wv,
                wo,
                ln2_w,
                ln2_b,
                fc1,
                fc2,
            });
        }
        let (ln_f_w, ln_f_b) = read_ln_pair(&bin, &index, "ln_f", d)?;

        let lm_head = if cfg.tie_embeddings {
            None
        } else {
            Some(read_f32_tensor(&bin, &index, "lm_head.weight", &[v, d])?)
        };

        let caps = CpuFeatures::detect();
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

    pub fn unique_parameter_count(&self) -> usize {
        let mut total = self.tok_emb.len() + self.pos_emb.len() + self.ln_f_w.len() + self.ln_f_b.len();
        for lw in &self.layers {
            total += lw.ln1_w.len()
                + lw.ln1_b.len()
                + lw.wq.len()
                + lw.wk.len()
                + lw.wv.len()
                + lw.wo.len()
                + lw.ln2_w.len()
                + lw.ln2_b.len()
                + lw.fc1.len()
                + lw.fc2.len();
        }
        if let Some(ref h) = self.lm_head {
            total += h.len();
        }
        total
    }

    pub fn weights_bytes(&self) -> usize {
        self.unique_parameter_count() * std::mem::size_of::<f32>()
    }

    fn attention_step(
        &self,
        lw: &PicoLayerWeights,
        pos: usize,
        kv: &mut PicoKvCache,
        layer_idx: usize,
        s: &mut PicoScratch,
    ) {
        let d = self.cfg.d_model;
        let mode = self.kernel_mode;

        layernorm(&s.x, &lw.ln1_w, Some(&lw.ln1_b), self.cfg.norm_eps, &mut s.norm_buf);
        matvec_f32(&lw.wq, &s.norm_buf, &mut s.q, d, d, 1, mode);

        let k_slot = &mut kv.k[layer_idx][pos * d..(pos + 1) * d];
        let v_slot = &mut kv.v[layer_idx][pos * d..(pos + 1) * d];
        matvec_f32(&lw.wk, &s.norm_buf, k_slot, d, d, 1, mode);
        matvec_f32(&lw.wv, &s.norm_buf, v_slot, d, d, 1, mode);

        causal_head_attention(&self.cfg, pos, kv, layer_idx, mode, s);

        matvec_f32(&lw.wo, &s.attn_out, &mut s.proj, d, d, 1, mode);
        add_inplace(&mut s.x, &s.proj);
    }

    fn ffn_step(&self, lw: &PicoLayerWeights, s: &mut PicoScratch) {
        let d = self.cfg.d_model;
        let ff = self.cfg.d_ff;
        let mode = self.kernel_mode;

        layernorm(&s.x, &lw.ln2_w, Some(&lw.ln2_b), self.cfg.norm_eps, &mut s.norm_buf);
        matvec_f32(&lw.fc1, &s.norm_buf, &mut s.ff_hidden, ff, d, 1, mode);
        for v in &mut s.ff_hidden {
            *v = gelu(*v);
        }
        matvec_f32(&lw.fc2, &s.ff_hidden, &mut s.proj, d, ff, 1, mode);
        add_inplace(&mut s.x, &s.proj);
    }

    /// Run single autoregressive step for `token_id` at `pos`, storing logits into `scratch.logits`.
    pub fn forward_token(
        &self,
        token_id: u16,
        pos: usize,
        kv: &mut PicoKvCache,
        scratch: &mut PicoScratch,
    ) -> Result<(), String> {
        self.forward_token_internal(token_id, pos, kv, scratch, None)
    }

    fn forward_token_internal(
        &self,
        token_id: u16,
        pos: usize,
        kv: &mut PicoKvCache,
        scratch: &mut PicoScratch,
        mut trace: Option<&mut PicoLayerTrace>,
    ) -> Result<(), String> {
        let tid = token_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(format!("Token ID {tid} out of bounds (vocab_size={})", self.cfg.vocab_size));
        }
        if pos >= self.cfg.ctx_len {
            return Err(format!("Position {pos} exceeds ctx_len ({})", self.cfg.ctx_len));
        }
        let d = self.cfg.d_model;
        let tok_slice = &self.tok_emb[tid * d..(tid + 1) * d];
        let pos_slice = &self.pos_emb[pos * d..(pos + 1) * d];
        for i in 0..d {
            scratch.x[i] = tok_slice[i] + pos_slice[i];
        }
        if let Some(ref mut tr) = trace {
            tr.after_embed = scratch.x.clone();
            tr.after_blocks.clear();
        }

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            self.attention_step(lw, pos, kv, layer_idx, scratch);
            self.ffn_step(lw, scratch);
            if let Some(ref mut tr) = trace {
                tr.after_blocks.push(scratch.x.clone());
            }
        }

        layernorm(&scratch.x, &self.ln_f_w, Some(&self.ln_f_b), self.cfg.norm_eps, &mut scratch.norm_buf);
        if let Some(ref mut tr) = trace {
            tr.after_ln_f = scratch.norm_buf.clone();
        }
        let head = self.lm_head.as_deref().unwrap_or(&self.tok_emb);
        matvec_f32(head, &scratch.norm_buf, &mut scratch.logits, self.cfg.vocab_size, d, 1, self.kernel_mode);
        if let Some(ref mut tr) = trace {
            tr.logits = scratch.logits.clone();
        }
        Ok(())
    }

    /// Run causal sequence pass returning intermediate final-position layer activations + logits.
    pub fn forward_last_trace(&self, ids: &[u16]) -> Result<PicoLayerTrace, String> {
        if ids.is_empty() {
            return Err("Input sequence cannot be empty".into());
        }
        if ids.len() > self.cfg.ctx_len {
            return Err(format!("Sequence length {} exceeds ctx_len {}", ids.len(), self.cfg.ctx_len));
        }
        let mut kv = PicoKvCache::new(&self.cfg);
        let mut scratch = PicoScratch::new(&self.cfg);
        let mut trace = PicoLayerTrace::default();
        for (idx, &tid) in ids.iter().enumerate() {
            let capture = if idx + 1 == ids.len() { Some(&mut trace) } else { None };
            self.forward_token_internal(tid, idx, &mut kv, &mut scratch, capture)?;
        }
        Ok(trace)
    }

    /// Run full causal sequence forward pass and return logits for the final position `[vocab_size]`.
    pub fn forward_last(&self, ids: &[u16]) -> Result<Vec<f32>, String> {
        forward_last_with_backend(self, ids)
    }

    /// Generate tokens autoregressively given raw prompt text (`<bos>U:{prompt}\nA:` format).
    pub fn generate_prompt(
        &self,
        tok: &PicoByteTokenizer,
        prompt: &str,
        samp: &PicoSamplingConfig,
    ) -> Result<PicoGenResult, String> {
        generate_with_backend(self, tok, prompt, samp)
    }

    /// Sample next token ID cleanly with greedy argmax (`temperature <= 0`) or temperature/top-k.
    pub fn sample_next(logits: &[f32], cfg: &PicoSamplingConfig, rng_state: &mut u64) -> u16 {
        if cfg.temperature <= 0.0 {
            let mut best_id = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = i;
                }
            }
            return best_id as u16;
        }

        let inv_t = 1.0f32 / cfg.temperature;
        let mut candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_t))
            .collect();
        if cfg.top_k > 0 && cfg.top_k < candidates.len() {
            candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            candidates.truncate(cfg.top_k);
        }

        let max_l = candidates.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
        let mut probs = Vec::with_capacity(candidates.len());
        let mut sum = 0.0f32;
        for &(_, v) in &candidates {
            let p = (v - max_l).exp();
            probs.push(p);
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return candidates.first().map(|c| c.0 as u16).unwrap_or(EOS_ID);
        }

        // SplitMix64 / xorshift64* step for deterministic CPU sampling without external crates
        let mut x = *rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *rng_state = x;
        let u = ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);

        let target = u * sum;
        let mut cdf = 0.0f32;
        for ((id, _), p) in candidates.into_iter().zip(probs.into_iter()) {
            cdf += p;
            if cdf >= target {
                return id as u16;
            }
        }
        EOS_ID
    }
}

impl PicoBackend for PicoTransformerFP32 {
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

pub fn forward_last_with_backend<B: PicoBackend>(model: &B, ids: &[u16]) -> Result<Vec<f32>, String> {
    let mut kv = PicoKvCache::new(model.config());
    forward_last_with_stepper(model.config(), ids, |tid, pos, sc| {
        model.forward_token(tid, pos, &mut kv, sc)
    })
}

pub(crate) fn forward_last_with_stepper<F>(
    cfg: &PicoConfig,
    ids: &[u16],
    mut step_fn: F,
) -> Result<Vec<f32>, String>
where
    F: FnMut(u16, usize, &mut PicoScratch) -> Result<(), String>,
{
    if ids.is_empty() {
        return Err("Input sequence cannot be empty".into());
    }
    if ids.len() > cfg.ctx_len {
        return Err(format!("Sequence length {} exceeds ctx_len {}", ids.len(), cfg.ctx_len));
    }
    let mut scratch = PicoScratch::new(cfg);
    for (pos, &tid) in ids.iter().enumerate() {
        step_fn(tid, pos, &mut scratch)?;
    }
    Ok(scratch.logits)
}

pub fn generate_with_backend<B: PicoBackend>(
    model: &B,
    tok: &PicoByteTokenizer,
    prompt: &str,
    samp: &PicoSamplingConfig,
) -> Result<PicoGenResult, String> {
    let mut kv = PicoKvCache::new(model.config());
    generate_with_stepper(model.config(), tok, prompt, samp, |tid, pos, sc| {
        model.forward_token(tid, pos, &mut kv, sc)
    })
}

pub(crate) fn generate_with_stepper<F>(
    cfg: &PicoConfig,
    tok: &PicoByteTokenizer,
    prompt: &str,
    samp: &PicoSamplingConfig,
    mut step_fn: F,
) -> Result<PicoGenResult, String>
where
    F: FnMut(u16, usize, &mut PicoScratch) -> Result<(), String>,
{
    let t0 = Instant::now();
    let prompt_ids = tok.encode_prompt(prompt);
    if prompt_ids.len() >= cfg.ctx_len {
        return Err(format!(
            "Prompt uses {} tokens, leaving no room inside ctx_len={}",
            prompt_ids.len(),
            cfg.ctx_len
        ));
    }
    let mut scratch = PicoScratch::new(cfg);
    for (pos, &tid) in prompt_ids.iter().enumerate() {
        step_fn(tid, pos, &mut scratch)?;
    }
    let last_prompt_logits = scratch.logits.clone();
    let mut rng_state = samp.seed ^ 0xA076_1D64_78BD_642F;

    let max_gen = samp.max_new_tokens.min(cfg.ctx_len - prompt_ids.len());
    let mut generated_ids = Vec::with_capacity(max_gen);
    let mut pos = prompt_ids.len();
    let mut ttft_ms = 0.0f64;

    for step in 0..max_gen {
        let next_id = PicoTransformerFP32::sample_next(&scratch.logits, samp, &mut rng_state);
        if step == 0 {
            ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        if next_id == EOS_ID {
            break;
        }
        generated_ids.push(next_id);
        if pos + 1 >= cfg.ctx_len {
            break;
        }
        step_fn(next_id, pos, &mut scratch)?;
        pos += 1;
    }

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tps = if generated_ids.is_empty() {
        0.0
    } else {
        (generated_ids.len() as f64) / (total_ms / 1000.0).max(1e-6)
    };
    let text = tok.decode(&generated_ids, true);

    Ok(PicoGenResult {
        prompt: prompt.to_string(),
        prompt_ids,
        generated_ids,
        text,
        last_prompt_logits,
        ttft_ms,
        total_ms,
        tokens_per_sec: tps,
    })
}

pub fn default_pico_manifest_path() -> Option<std::path::PathBuf> {
    for cand in [
        "finetune/checkpoints/pico/iyal_pico_fp32.json",
        "../finetune/checkpoints/pico/iyal_pico_fp32.json",
    ] {
        let p = Path::new(cand);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

pub fn default_parity_vectors_path() -> Option<std::path::PathBuf> {
    for cand in [
        "finetune/checkpoints/pico/parity_vectors.json",
        "../finetune/checkpoints/pico/parity_vectors.json",
    ] {
        let p = Path::new(cand);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

#[derive(Debug, Clone, Default)]
pub struct PicoLayerTrace {
    pub after_embed: Vec<f32>,
    pub after_blocks: Vec<Vec<f32>>,
    pub after_ln_f: Vec<f32>,
    pub logits: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct PicoParityReport {
    pub total_cases: usize,
    pub total_logits_compared: usize,
    pub scalar_argmax_matches: usize,
    pub avx2_argmax_matches: usize,
    pub greedy_seq_matches: usize,
    pub text_matches: usize,
    pub scalar_max_abs_diff: f64,
    pub scalar_mean_abs_diff: f64,
    pub avx2_max_abs_diff: f64,
    pub avx2_mean_abs_diff: f64,
    pub scalar_vs_avx2_max_abs_diff: f64,
}

impl PicoParityReport {
    pub fn passed(&self, max_tol: f64) -> bool {
        self.total_cases > 0
            && self.scalar_argmax_matches == self.total_cases
            && self.avx2_argmax_matches == self.total_cases
            && self.greedy_seq_matches == self.total_cases
            && self.text_matches == self.total_cases
            && self.scalar_max_abs_diff < max_tol
            && self.avx2_max_abs_diff < max_tol
    }

    pub fn to_json(&self) -> JsonValue {
        crate::json::json_obj([
            ("total_cases", JsonValue::Number(self.total_cases as f64)),
            ("total_logits_compared", JsonValue::Number(self.total_logits_compared as f64)),
            ("scalar_argmax_matches", JsonValue::Number(self.scalar_argmax_matches as f64)),
            ("avx2_argmax_matches", JsonValue::Number(self.avx2_argmax_matches as f64)),
            ("greedy_seq_matches", JsonValue::Number(self.greedy_seq_matches as f64)),
            ("text_matches", JsonValue::Number(self.text_matches as f64)),
            ("scalar_max_abs_diff", JsonValue::Number(self.scalar_max_abs_diff)),
            ("scalar_mean_abs_diff", JsonValue::Number(self.scalar_mean_abs_diff)),
            ("avx2_max_abs_diff", JsonValue::Number(self.avx2_max_abs_diff)),
            ("avx2_mean_abs_diff", JsonValue::Number(self.avx2_mean_abs_diff)),
            ("scalar_vs_avx2_max_abs_diff", JsonValue::Number(self.scalar_vs_avx2_max_abs_diff)),
        ])
    }
}

pub fn verify_python_parity(manifest_path: &Path, vectors_path: &Path) -> Result<PicoParityReport, String> {
    let mut scalar_model = PicoTransformerFP32::load_from_path(manifest_path)?;
    scalar_model.kernel_mode = KernelMode::Scalar;
    let mut avx2_model = scalar_model.clone();
    let caps = CpuFeatures::detect();
    avx2_model.kernel_mode = if caps.avx2 && caps.fma {
        KernelMode::Avx2Fma
    } else {
        KernelMode::Scalar
    };

    let raw = std::fs::read_to_string(vectors_path)
        .map_err(|e| format!("Failed reading parity vectors '{}': {e}", vectors_path.display()))?;
    let root = parse_json(&raw)?;
    let cases = root
        .get("cases")
        .and_then(|v| v.as_array())
        .ok_or("Missing 'cases' array in parity_vectors.json")?;
    if cases.is_empty() {
        return Err("No parity test cases present".into());
    }

    let tok = PicoByteTokenizer::default();
    let greedy_cfg = PicoSamplingConfig {
        max_new_tokens: avx2_model.cfg.ctx_len,
        temperature: 0.0,
        top_k: 0,
        seed: 42,
    };

    let mut rep = PicoParityReport {
        total_cases: cases.len(),
        total_logits_compared: 0,
        scalar_argmax_matches: 0,
        avx2_argmax_matches: 0,
        greedy_seq_matches: 0,
        text_matches: 0,
        scalar_max_abs_diff: 0.0,
        scalar_mean_abs_diff: 0.0,
        avx2_max_abs_diff: 0.0,
        avx2_mean_abs_diff: 0.0,
        scalar_vs_avx2_max_abs_diff: 0.0,
    };
    let mut s_sum = 0.0f64;
    let mut a_sum = 0.0f64;

    for case in cases {
        let prompt = case.get("prompt").and_then(|v| v.as_str()).ok_or("Case missing prompt")?;
        let prompt_ids: Vec<u16> = case
            .get("prompt_ids")
            .and_then(|v| v.as_array())
            .ok_or("Case missing prompt_ids")?
            .iter()
            .filter_map(|x| x.as_f64().map(|n| n as u16))
            .collect();
        let py_argmax = case.get("last_token_argmax").and_then(|v| v.as_f64()).ok_or("Missing argmax")? as u16;
        let py_logits: Vec<f64> = case
            .get("last_token_logits")
            .and_then(|v| v.as_array())
            .ok_or("Missing last_token_logits")?
            .iter()
            .filter_map(|x| x.as_f64())
            .collect();
        let py_gen_ids: Vec<u16> = case
            .get("greedy_generated_ids")
            .and_then(|v| v.as_array())
            .ok_or("Missing greedy_generated_ids")?
            .iter()
            .filter_map(|x| x.as_f64().map(|n| n as u16))
            .collect();
        let py_text = case.get("greedy_decoded_text").and_then(|v| v.as_str()).ok_or("Missing text")?;

        let s_logits = scalar_model.forward_last(&prompt_ids)?;
        let a_logits = avx2_model.forward_last(&prompt_ids)?;
        if s_logits.len() != py_logits.len() || a_logits.len() != py_logits.len() {
            return Err(format!("Logit dim mismatch on prompt '{prompt}'"));
        }

        let mut dummy_rng = 0u64;
        if PicoTransformerFP32::sample_next(&s_logits, &greedy_cfg, &mut dummy_rng) == py_argmax {
            rep.scalar_argmax_matches += 1;
        }
        if PicoTransformerFP32::sample_next(&a_logits, &greedy_cfg, &mut dummy_rng) == py_argmax {
            rep.avx2_argmax_matches += 1;
        }

        for ((&sv, &av), &pv) in s_logits.iter().zip(a_logits.iter()).zip(py_logits.iter()) {
            let ds = (sv as f64 - pv).abs();
            let da = (av as f64 - pv).abs();
            let dsa = (sv as f64 - av as f64).abs();
            if ds > rep.scalar_max_abs_diff {
                rep.scalar_max_abs_diff = ds;
            }
            if da > rep.avx2_max_abs_diff {
                rep.avx2_max_abs_diff = da;
            }
            if dsa > rep.scalar_vs_avx2_max_abs_diff {
                rep.scalar_vs_avx2_max_abs_diff = dsa;
            }
            s_sum += ds;
            a_sum += da;
            rep.total_logits_compared += 1;
        }

        let gen = avx2_model.generate_prompt(&tok, prompt, &greedy_cfg)?;
        if gen.generated_ids == py_gen_ids {
            rep.greedy_seq_matches += 1;
        }
        if gen.text == py_text {
            rep.text_matches += 1;
        }
    }

    let denom = rep.total_logits_compared.max(1) as f64;
    rep.scalar_mean_abs_diff = s_sum / denom;
    rep.avx2_mean_abs_diff = a_sum / denom;
    Ok(rep)
}

pub(crate) fn kernel_label(mode: KernelMode) -> &'static str {
    match mode {
        KernelMode::Scalar => "scalar",
        KernelMode::Avx2Fma => "avx2_fma",
    }
}

fn run_pico_bench_backend<B: PicoBackend>(
    model: &B,
    runtime_name: &str,
    load_ms: f64,
    iters: usize,
    max_tokens: usize,
    seed: u64,
) -> i32 {
    let tok = PicoByteTokenizer::default();
    let prompts = [
        "what is iyal",
        "fan on cheyyu",
        "room11 temp?",
        "write gpio 99 high",
    ];
    let samp = PicoSamplingConfig {
        max_new_tokens: max_tokens,
        temperature: 0.0,
        top_k: 0,
        seed,
    };
    let t0 = Instant::now();
    let mut total_tok = 0usize;
    for iter in 0..iters {
        for p in prompts {
            match generate_with_backend(model, &tok, p, &samp) {
                Ok(res) => total_tok += res.generated_ids.len(),
                Err(e) => {
                    eprintln!("Bench failed on iter {iter}: {e}");
                    return 1;
                }
            }
        }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tps = (total_tok as f64) / (total_ms / 1000.0).max(1e-6);
    println!(
        "{{\"runtime\":\"{}\",\"params\":{},\"weights_bytes\":{},\"kernel\":\"{}\",\"load_ms\":{:.3},\"runs\":{},\"total_tokens\":{},\"total_ms\":{:.3},\"tok_per_sec\":{:.2}}}",
        runtime_name,
        model.unique_parameter_count(),
        model.weights_bytes(),
        kernel_label(model.kernel_mode()),
        load_ms,
        iters * prompts.len(),
        total_tok,
        total_ms,
        tps
    );
    0
}

enum LoadedQuantPico {
    I8(crate::pico_quant::PicoTransformerI8),
    I4(crate::pico_i4::PicoTransformerI4),
}

fn load_quant_pico_if_applicable(path: &Path) -> Result<Option<LoadedQuantPico>, String> {
    match path.extension().and_then(|e| e.to_str()) {
        Some("iyl4") => crate::pico_i4::PicoTransformerI4::load_from_file(path).map(|m| Some(LoadedQuantPico::I4(m))),
        Some("iyl8") => crate::pico_quant::PicoTransformerI8::load_from_file(path).map(|m| Some(LoadedQuantPico::I8(m))),
        Some("iyalm") => {
            let raw = std::fs::read(path).map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
            let (_hdr, payload, _sha) = crate::compiler_iyalm::parse_iyalm_raw(&raw)?;
            if payload.starts_with(b"IYL4") {
                crate::pico_i4::PicoTransformerI4::from_bytes(payload).map(|m| Some(LoadedQuantPico::I4(m)))
            } else if payload.starts_with(b"IYL8") {
                crate::pico_quant::PicoTransformerI8::from_bytes(payload).map(|m| Some(LoadedQuantPico::I8(m)))
            } else {
                Err("Unknown payload inside .iyalm".into())
            }
        }
        _ => Ok(None),
    }
}

pub fn handle_pico_cli(args: &[String]) -> i32 {
    let sub = args.first().map(String::as_str).unwrap_or("help");
    let mut model_path: Option<std::path::PathBuf> = None;
    let mut qat_model_path: Option<std::path::PathBuf> = None;
    let mut vectors_path: Option<std::path::PathBuf> = None;
    let mut data_path: Option<std::path::PathBuf> = None;
    let mut out_path: Option<std::path::PathBuf> = None;
    let mut target_str: String = "esp32".into();
    let mut quant_str: String = "i8".into();
    let mut deploy_dir: Option<std::path::PathBuf> = None;
    let mut max_tokens: usize = 48;
    let mut temp: f32 = 0.0;
    let mut top_k: usize = 0;
    let mut seed: u64 = 42;
    let mut iters: usize = 10;
    let mut pos_args: Vec<String> = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--qat-model" if i + 1 < args.len() => {
                qat_model_path = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--vectors" if i + 1 < args.len() => {
                vectors_path = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--data" if i + 1 < args.len() => {
                data_path = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--target" if i + 1 < args.len() => {
                target_str = args[i + 1].clone();
                i += 2;
            }
            "--quant" if i + 1 < args.len() => {
                quant_str = args[i + 1].clone();
                i += 2;
            }
            "--deploy-dir" if i + 1 < args.len() => {
                deploy_dir = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(48);
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(42);
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(10).max(1);
                i += 2;
            }
            other => {
                pos_args.push(other.to_string());
                i += 1;
            }
        }
    }

    let resolve_manifest = || -> Result<std::path::PathBuf, String> {
        if let Some(ref p) = model_path {
            return Ok(p.clone());
        }
        if sub == "inspect" {
            if let Some(arg_p) = pos_args.first() {
                return Ok(std::path::PathBuf::from(arg_p));
            }
        }
        default_pico_manifest_path().ok_or_else(|| {
            "No Pico FP32 checkpoint found (run Phase 2 trainer or pass --model <path.json>)".into()
        })
    };

    match sub {
        "inspect" => {
            let path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let t0 = Instant::now();
            if path.extension().and_then(|e| e.to_str()) == Some("iyalm") {
                match crate::compiler_iyalm::inspect_iyalm(&path) {
                    Ok(rep) => {
                        println!("{}", rep.to_json_string());
                        return 0;
                    }
                    Err(e) => {
                        eprintln!("IYALM inspect failed: {e}");
                        return 1;
                    }
                }
            }
            if path.extension().and_then(|e| e.to_str()) == Some("iyl4") {
                match crate::pico_i4::PicoTransformerI4::load_from_file(&path) {
                    Ok(m) => {
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let summary = crate::json::json_obj([
                            ("format", crate::json::JsonValue::String("iyal_pico_i4_v1".into())),
                            ("path", crate::json::JsonValue::String(path.to_string_lossy().into_owned())),
                            ("vocab_size", crate::json::JsonValue::Number(m.cfg.vocab_size as f64)),
                            ("d_model", crate::json::JsonValue::Number(m.cfg.d_model as f64)),
                            ("n_layers", crate::json::JsonValue::Number(m.cfg.n_layers as f64)),
                            ("n_heads", crate::json::JsonValue::Number(m.cfg.n_heads as f64)),
                            ("d_ff", crate::json::JsonValue::Number(m.cfg.d_ff as f64)),
                            ("ctx_len", crate::json::JsonValue::Number(m.cfg.ctx_len as f64)),
                            ("tie_embeddings", crate::json::JsonValue::Bool(m.cfg.tie_embeddings)),
                            ("unique_params", crate::json::JsonValue::Number(m.unique_parameter_count() as f64)),
                            ("weights_bytes", crate::json::JsonValue::Number(m.weights_bytes() as f64)),
                            ("kernel", crate::json::JsonValue::String(kernel_label(m.kernel_mode).into())),
                            ("load_ms", crate::json::JsonValue::Number((load_ms * 100.0).round() / 100.0)),
                        ]);
                        println!("{}", summary.to_json_string());
                        return 0;
                    }
                    Err(e) => {
                        eprintln!("Pico i4 inspect failed: {e}");
                        return 1;
                    }
                }
            }
            if path.extension().and_then(|e| e.to_str()) == Some("iyl8") {
                match crate::pico_quant::PicoTransformerI8::load_from_file(&path) {
                    Ok(m) => {
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let summary = crate::json::json_obj([
                            ("format", crate::json::JsonValue::String("iyal_pico_i8_v1".into())),
                            ("path", crate::json::JsonValue::String(path.to_string_lossy().into_owned())),
                            ("vocab_size", crate::json::JsonValue::Number(m.cfg.vocab_size as f64)),
                            ("d_model", crate::json::JsonValue::Number(m.cfg.d_model as f64)),
                            ("n_layers", crate::json::JsonValue::Number(m.cfg.n_layers as f64)),
                            ("n_heads", crate::json::JsonValue::Number(m.cfg.n_heads as f64)),
                            ("d_ff", crate::json::JsonValue::Number(m.cfg.d_ff as f64)),
                            ("ctx_len", crate::json::JsonValue::Number(m.cfg.ctx_len as f64)),
                            ("tie_embeddings", crate::json::JsonValue::Bool(m.cfg.tie_embeddings)),
                            ("unique_params", crate::json::JsonValue::Number(m.unique_parameter_count() as f64)),
                            ("weights_bytes", crate::json::JsonValue::Number(m.weights_bytes() as f64)),
                            ("kernel", crate::json::JsonValue::String(kernel_label(m.kernel_mode).into())),
                            ("load_ms", crate::json::JsonValue::Number((load_ms * 100.0).round() / 100.0)),
                        ]);
                        println!("{}", summary.to_json_string());
                        return 0;
                    }
                    Err(e) => {
                        eprintln!("Pico i8 inspect failed: {e}");
                        return 1;
                    }
                }
            }
            match PicoTransformerFP32::load_from_path(&path) {
                Ok(m) => {
                    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let summary = crate::json::json_obj([
                        ("format", crate::json::JsonValue::String("iyal_pico_fp32_v1".into())),
                        ("manifest", crate::json::JsonValue::String(path.to_string_lossy().into_owned())),
                        ("vocab_size", crate::json::JsonValue::Number(m.cfg.vocab_size as f64)),
                        ("d_model", crate::json::JsonValue::Number(m.cfg.d_model as f64)),
                        ("n_layers", crate::json::JsonValue::Number(m.cfg.n_layers as f64)),
                        ("n_heads", crate::json::JsonValue::Number(m.cfg.n_heads as f64)),
                        ("d_ff", crate::json::JsonValue::Number(m.cfg.d_ff as f64)),
                        ("ctx_len", crate::json::JsonValue::Number(m.cfg.ctx_len as f64)),
                        ("tie_embeddings", crate::json::JsonValue::Bool(m.cfg.tie_embeddings)),
                        ("unique_params", crate::json::JsonValue::Number(m.unique_parameter_count() as f64)),
                        ("weights_bytes", crate::json::JsonValue::Number(m.weights_bytes() as f64)),
                        ("kernel", crate::json::JsonValue::String(kernel_label(m.kernel_mode).into())),
                        ("load_ms", crate::json::JsonValue::Number((load_ms * 100.0).round() / 100.0)),
                    ]);
                    println!("{}", summary.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("Pico inspect failed: {e}");
                    1
                }
            }
        }
        "run" => {
            let prompt = pos_args.first().map(String::as_str).unwrap_or("what is iyal");
            let path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let t_load = Instant::now();
            let tok = PicoByteTokenizer::default();
            let samp = PicoSamplingConfig {
                max_new_tokens: max_tokens,
                temperature: temp,
                top_k,
                seed,
            };
            match load_quant_pico_if_applicable(&path) {
                Ok(Some(LoadedQuantPico::I4(model))) => {
                    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                    match model.generate_kv8(&tok, prompt, &samp) {
                        Ok(res) => {
                            println!(
                                "[pico-i4+kv8 | params={} | weights={} B | kv={} B | kernel={} | load={:.2} ms | ttft={:.2} ms | total={:.2} ms | gen={} tok | {:.1} tok/s]\n{}",
                                model.unique_parameter_count(),
                                model.weights_bytes(),
                                crate::pico_i4::PicoKvCacheI8::new(&model.cfg).byte_size(),
                                kernel_label(model.kernel_mode),
                                load_ms,
                                res.ttft_ms,
                                res.total_ms,
                                res.generated_ids.len(),
                                res.tokens_per_sec,
                                res.text
                            );
                            return 0;
                        }
                        Err(e) => {
                            eprintln!("Pico i4 generate failed: {e}");
                            return 1;
                        }
                    }
                }
                Ok(Some(LoadedQuantPico::I8(model))) => {
                    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                    match generate_with_backend(&model, &tok, prompt, &samp) {
                        Ok(res) => {
                            println!(
                                "[pico-i8 | params={} | weights={} B | kernel={} | load={:.2} ms | ttft={:.2} ms | total={:.2} ms | gen={} tok | {:.1} tok/s]\n{}",
                                model.unique_parameter_count(),
                                model.weights_bytes(),
                                kernel_label(model.kernel_mode),
                                load_ms,
                                res.ttft_ms,
                                res.total_ms,
                                res.generated_ids.len(),
                                res.tokens_per_sec,
                                res.text
                            );
                            return 0;
                        }
                        Err(e) => {
                            eprintln!("Pico i8 generate failed: {e}");
                            return 1;
                        }
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    eprintln!("Pico quantized load failed: {e}");
                    return 1;
                }
            }
            let model = match PicoTransformerFP32::load_from_path(&path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Pico load failed: {e}");
                    return 1;
                }
            };
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            match model.generate_prompt(&tok, prompt, &samp) {
                Ok(res) => {
                    println!(
                        "[pico-fp32 | params={} | kernel={} | load={:.2} ms | ttft={:.2} ms | total={:.2} ms | gen={} tok | {:.1} tok/s]\n{}",
                        model.unique_parameter_count(),
                        kernel_label(model.kernel_mode),
                        load_ms,
                        res.ttft_ms,
                        res.total_ms,
                        res.generated_ids.len(),
                        res.tokens_per_sec,
                        res.text
                    );
                    0
                }
                Err(e) => {
                    eprintln!("Pico generate failed: {e}");
                    1
                }
            }
        }
        "bench" => {
            let path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let t_load = Instant::now();
            match load_quant_pico_if_applicable(&path) {
                Ok(Some(LoadedQuantPico::I4(model))) => {
                    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                    return run_pico_bench_backend(&model, "iyal-rs-pico-i4", load_ms, iters, max_tokens, seed);
                }
                Ok(Some(LoadedQuantPico::I8(model))) => {
                    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
                    return run_pico_bench_backend(&model, "iyal-rs-pico-i8", load_ms, iters, max_tokens, seed);
                }
                Ok(None) => {}
                Err(e) => {
                    eprintln!("Pico quantized load failed: {e}");
                    return 1;
                }
            }
            let model = match PicoTransformerFP32::load_from_path(&path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Pico load failed: {e}");
                    return 1;
                }
            };
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            run_pico_bench_backend(&model, "iyal-rs-pico-fp32", load_ms, iters, max_tokens, seed)
        }
        "parity" => {
            let m_path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let v_path = match vectors_path.or_else(default_parity_vectors_path) {
                Some(p) => p,
                None => {
                    eprintln!("No parity_vectors.json found (pass --vectors <path>)");
                    return 1;
                }
            };
            match verify_python_parity(&m_path, &v_path) {
                Ok(rep) => {
                    println!("{}", rep.to_json().to_json_string());
                    if rep.passed(1e-4) { 0 } else { 2 }
                }
                Err(e) => {
                    eprintln!("Parity check failed: {e}");
                    1
                }
            }
        }
        "trace" => {
            let prompt = pos_args.first().map(String::as_str).unwrap_or("what is iyal");
            let m_path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let model = match PicoTransformerFP32::load_from_path(&m_path) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("Pico load failed: {e}");
                    return 1;
                }
            };
            let tok = PicoByteTokenizer::default();
            let ids = tok.encode_prompt(prompt);
            match model.forward_last_trace(&ids) {
                Ok(tr) => {
                    let blocks_json: Vec<JsonValue> = tr
                        .after_blocks
                        .into_iter()
                        .map(|blk| JsonValue::Array(blk.into_iter().map(|v| JsonValue::Number(v as f64)).collect()))
                        .collect();
                    let out = crate::json::json_obj([
                        ("prompt", JsonValue::String(prompt.into())),
                        ("prompt_ids", JsonValue::Array(ids.into_iter().map(|x| JsonValue::Number(x as f64)).collect())),
                        ("after_embed", JsonValue::Array(tr.after_embed.into_iter().map(|v| JsonValue::Number(v as f64)).collect())),
                        ("after_blocks", JsonValue::Array(blocks_json)),
                        ("after_ln_f", JsonValue::Array(tr.after_ln_f.into_iter().map(|v| JsonValue::Number(v as f64)).collect())),
                        ("logits", JsonValue::Array(tr.logits.into_iter().map(|v| JsonValue::Number(v as f64)).collect())),
                    ]);
                    println!("{}", out.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("Trace failed: {e}");
                    1
                }
            }
        }
        "quantize" => {
            let m_path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let dst = out_path.unwrap_or_else(|| PathBuf::from("finetune/checkpoints/pico/iyal_pico_i8.iyl8"));
            match crate::pico_quant::quantize_and_export_i8(&m_path, &dst) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("INT8 quantization failed: {e}");
                    1
                }
            }
        }
        "eval-i8" => {
            let m_path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let d_path = data_path.unwrap_or_else(|| PathBuf::from("finetune/data/pico/test.jsonl"));
            let v_path = vectors_path.or_else(default_parity_vectors_path);
            let dst = out_path.unwrap_or_else(|| PathBuf::from("benchmarks/phase5_int8_report.json"));
            match crate::pico_quant::evaluate_fp32_vs_i8(&m_path, &d_path, v_path.as_deref(), Some(&dst)) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("INT8 evaluation failed: {e}");
                    1
                }
            }
        }
        "quantize-i4" => {
            let m_path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let dst = out_path.unwrap_or_else(|| PathBuf::from("finetune/checkpoints/pico/iyal_pico_i4.iyl4"));
            match crate::pico_i4::quantize_and_export_i4(&m_path, &dst) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("INT4 quantization failed: {e}");
                    1
                }
            }
        }
        "eval-i4" => {
            let m_path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let default_qat = PathBuf::from("finetune/checkpoints/pico/iyal_pico_qat_fp32.json");
            let qat_p = qat_model_path.or_else(|| if default_qat.is_file() { Some(default_qat) } else { None });
            let d_path = data_path.unwrap_or_else(|| PathBuf::from("finetune/data/pico/test.jsonl"));
            let v_path = vectors_path.or_else(default_parity_vectors_path);
            let dst = out_path.unwrap_or_else(|| PathBuf::from("benchmarks/phase8_int4_report.json"));
            match crate::pico_i4::evaluate_phase8_int4(&m_path, qat_p.as_deref(), &d_path, v_path.as_deref(), Some(&dst)) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("INT4 evaluation failed: {e}");
                    1
                }
            }
        }
        "eval-arch" => {
            let m_path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let d_path = data_path.unwrap_or_else(|| PathBuf::from("finetune/data/pico/test.jsonl"));
            let arch_dir = PathBuf::from("finetune/checkpoints/pico/arch_research");
            let dst = out_path.unwrap_or_else(|| PathBuf::from("benchmarks/phase9_arch_report.json"));
            match crate::pico_arch::evaluate_phase9_architectures(&m_path, &arch_dir, &d_path, Some(&dst)) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("Phase 9 architecture evaluation failed: {e}");
                    1
                }
            }
        }
        "compile" => {
            let m_path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let target = match crate::compiler_iyalm::EmbeddedTarget::from_str(&target_str) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let quant = match crate::compiler_iyalm::IyalmQuant::from_str(&quant_str) {
                Ok(q) => q,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            let default_name = format!("models/pico/iyal_pico_{}_{}.iyalm", target.as_str(), quant.as_str());
            let dst = out_path.unwrap_or_else(|| PathBuf::from(default_name));
            match crate::compiler_iyalm::compile_pico_to_iyalm(&m_path, target, quant, &dst, deploy_dir.as_deref()) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("IYALM compilation failed: {e}");
                    1
                }
            }
        }
        "verify" => {
            let path = match resolve_manifest() {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return 1;
                }
            };
            match crate::compiler_iyalm::verify_iyalm_file(&path) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("IYALM verification failed: {e}");
                    1
                }
            }
        }
        "agent" => {
            let prompt = pos_args.first().map(String::as_str).unwrap_or("fan on cheyyu");
            let confirmed = args.iter().any(|a| a == "--confirm");
            let mut eng = crate::pico_agent::PicoIntelligenceEngine::load_default(model_path.as_deref());
            println!("{}", eng.handle_turn(prompt, confirmed).to_json_string());
            0
        }
        "eval-safety" => {
            let dst = out_path.unwrap_or_else(|| PathBuf::from("benchmarks/phase11_safety_report.json"));
            match crate::pico_agent::evaluate_phase11_safety(model_path.as_deref(), Some(&dst)) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("Safety evaluation failed: {e}");
                    1
                }
            }
        }
        _ => {
            println!("Usage: iyal pico <inspect|run|bench|parity|trace|quantize|eval-i8|quantize-i4|eval-i4|eval-arch|compile|verify|agent \"<prompt>\" [--confirm]|eval-safety>");
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::json_obj;

    fn write_synthetic_pico_bundle(dir: &Path, cfg: &PicoConfig, corrupt_nan: bool) -> std::path::PathBuf {
        let mut bin = Vec::new();
        bin.extend_from_slice(PICO_MAGIC);
        bin.extend_from_slice(&PICO_FORMAT_VERSION.to_le_bytes());

        let mut tensor_specs: Vec<(&str, Vec<usize>)> = vec![
            ("tok_emb.weight", vec![cfg.vocab_size, cfg.d_model]),
            ("pos_emb.weight", vec![cfg.ctx_len, cfg.d_model]),
        ];
        let layer_names: Vec<Vec<(String, Vec<usize>)>> = (0..cfg.n_layers)
            .map(|i| {
                vec![
                    (format!("blocks.{i}.ln1.weight"), vec![cfg.d_model]),
                    (format!("blocks.{i}.ln1.bias"), vec![cfg.d_model]),
                    (format!("blocks.{i}.attn.q_proj.weight"), vec![cfg.d_model, cfg.d_model]),
                    (format!("blocks.{i}.attn.k_proj.weight"), vec![cfg.d_model, cfg.d_model]),
                    (format!("blocks.{i}.attn.v_proj.weight"), vec![cfg.d_model, cfg.d_model]),
                    (format!("blocks.{i}.attn.o_proj.weight"), vec![cfg.d_model, cfg.d_model]),
                    (format!("blocks.{i}.ln2.weight"), vec![cfg.d_model]),
                    (format!("blocks.{i}.ln2.bias"), vec![cfg.d_model]),
                    (format!("blocks.{i}.fc1.weight"), vec![cfg.d_ff, cfg.d_model]),
                    (format!("blocks.{i}.fc2.weight"), vec![cfg.d_model, cfg.d_ff]),
                ]
            })
            .collect();
        for llist in &layer_names {
            for (nm, sh) in llist {
                tensor_specs.push((nm.as_str(), sh.clone()));
            }
        }
        tensor_specs.push(("ln_f.weight", vec![cfg.d_model]));
        tensor_specs.push(("ln_f.bias", vec![cfg.d_model]));

        let mut json_tensors = Vec::new();
        let mut seed = 1337u64;
        for (idx, (name, shape)) in tensor_specs.into_iter().enumerate() {
            let offset = bin.len();
            let elems: usize = shape.iter().product();
            let nbytes = elems * 4;
            for k in 0..elems {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let val = if name.ends_with(".weight") && name.contains("ln") {
                    1.0f32
                } else if name.ends_with(".bias") {
                    0.0f32
                } else {
                    (((seed >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.08
                };
                let write_v = if corrupt_nan && idx == 0 && k == 3 { f32::NAN } else { val };
                bin.extend_from_slice(&write_v.to_le_bytes());
            }
            json_tensors.push(json_obj([
                ("name", JsonValue::String(name.to_string())),
                ("shape", JsonValue::Array(shape.into_iter().map(|d| JsonValue::Number(d as f64)).collect())),
                ("dtype", JsonValue::String("f32".into())),
                ("offset", JsonValue::Number(offset as f64)),
                ("nbytes", JsonValue::Number(nbytes as f64)),
            ]));
        }

        std::fs::create_dir_all(dir).unwrap();
        let bin_path = dir.join("test_pico.bin");
        std::fs::write(&bin_path, &bin).unwrap();

        let manifest = json_obj([
            ("format", JsonValue::String("iyal_pico_fp32_v1".into())),
            (
                "config",
                json_obj([
                    ("vocab_size", JsonValue::Number(cfg.vocab_size as f64)),
                    ("d_model", JsonValue::Number(cfg.d_model as f64)),
                    ("n_layers", JsonValue::Number(cfg.n_layers as f64)),
                    ("n_heads", JsonValue::Number(cfg.n_heads as f64)),
                    ("d_ff", JsonValue::Number(cfg.d_ff as f64)),
                    ("ctx_len", JsonValue::Number(cfg.ctx_len as f64)),
                    ("tie_embeddings", JsonValue::Bool(cfg.tie_embeddings)),
                    ("norm_eps", JsonValue::Number(cfg.norm_eps as f64)),
                ]),
            ),
            ("weights_bin", JsonValue::String("test_pico.bin".into())),
            ("tensors", JsonValue::Array(json_tensors)),
        ]);
        let json_path = dir.join("test_pico.json");
        std::fs::write(&json_path, manifest.to_json_string()).unwrap();
        json_path
    }

    #[test]
    fn test_pico_tokenizer_roundtrip_ascii_and_malayalam() {
        let tok = PicoByteTokenizer::default();
        assert_eq!(tok.vocab_size, 260);
        for s in [
            "Calculate 12*12",
            r#"{"tool":"esp32","a":"read","k":"temp"}"#,
            "നമസ്കാരം! താപം?",
        ] {
            let ids = tok.encode(s, true, true);
            assert_eq!(ids.first().copied(), Some(BOS_ID));
            assert_eq!(ids.last().copied(), Some(EOS_ID));
            assert_eq!(tok.decode(&ids, true), s);
        }
        let pref = tok.encode_prompt("hi");
        assert_eq!(
            pref,
            vec![BOS_ID, b'U' as u16, b':' as u16, b'h' as u16, b'i' as u16, b'\n' as u16, b'A' as u16, b':' as u16]
        );
    }

    #[test]
    fn test_pico_fp32_manifest_load_bounds_and_nan_rejection() {
        let tmp = std::env::temp_dir().join("iyal_pico_phase3_load_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let cfg = PicoConfig::default();

        let good_manifest = write_synthetic_pico_bundle(&tmp.join("good"), &cfg, false);
        let model = PicoTransformerFP32::load_from_path(&good_manifest).unwrap();
        assert_eq!(model.unique_parameter_count(), 86_912);
        assert_eq!(model.weights_bytes(), 86_912 * 4);

        let nan_manifest = write_synthetic_pico_bundle(&tmp.join("nan"), &cfg, true);
        let err_nan = PicoTransformerFP32::load_from_path(&nan_manifest).unwrap_err();
        assert!(err_nan.contains("Non-finite"));

        let trunc_bin = tmp.join("good").join("test_pico.bin");
        let mut raw = std::fs::read(&trunc_bin).unwrap();
        raw.truncate(64);
        std::fs::write(&trunc_bin, raw).unwrap();
        assert!(PicoTransformerFP32::load_from_path(&good_manifest).is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_pico_fp32_causality_kv_consistency_and_sampling() {
        let tmp = std::env::temp_dir().join("iyal_pico_phase3_math_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let cfg = PicoConfig {
            vocab_size: 260,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            d_ff: 64,
            ctx_len: 32,
            tie_embeddings: true,
            norm_eps: 1e-5,
        };
        let manifest = write_synthetic_pico_bundle(&tmp, &cfg, false);
        let model = PicoTransformerFP32::load_from_manifest(&manifest).unwrap();

        // 1. Causal mask invariance: mutating position 3 must leave logits at position 2 identical
        let p_a = [BOS_ID, b'U' as u16, b':' as u16, b'a' as u16];
        let p_b = [BOS_ID, b'U' as u16, b':' as u16, b'z' as u16];
        let log_a_prefix = model.forward_last(&p_a[..3]).unwrap();
        let mut kv_a = PicoKvCache::new(&cfg);
        let mut kv_b = PicoKvCache::new(&cfg);
        let mut s_a = PicoScratch::new(&cfg);
        let mut s_b = PicoScratch::new(&cfg);
        for i in 0..3 {
            model.forward_token(p_a[i], i, &mut kv_a, &mut s_a).unwrap();
            model.forward_token(p_b[i], i, &mut kv_b, &mut s_b).unwrap();
        }
        let max_prefix_diff = s_a
            .logits
            .iter()
            .zip(log_a_prefix.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_prefix_diff < 1e-6, "prefix mismatch={max_prefix_diff}");
        assert_eq!(s_a.logits, s_b.logits);

        // Mutating token 3 alters step 3 logits while leaving previous KV states untouched
        model.forward_token(p_a[3], 3, &mut kv_a, &mut s_a).unwrap();
        model.forward_token(p_b[3], 3, &mut kv_b, &mut s_b).unwrap();
        let diff_step3 = s_a
            .logits
            .iter()
            .zip(s_b.logits.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_step3 > 1e-5);

        // 2. Greedy & seeded temperature sampling generation
        let tok = PicoByteTokenizer::default();
        let res_greedy = model
            .generate_prompt(
                &tok,
                "hi",
                &PicoSamplingConfig {
                    max_new_tokens: 6,
                    temperature: 0.0,
                    top_k: 0,
                    seed: 42,
                },
            )
            .unwrap();
        assert!(res_greedy.last_prompt_logits.len() == cfg.vocab_size);
        assert!(res_greedy.generated_ids.len() <= 6);

        let res_temp = model
            .generate_prompt(
                &tok,
                "hi",
                &PicoSamplingConfig {
                    max_new_tokens: 6,
                    temperature: 0.8,
                    top_k: 16,
                    seed: 99,
                },
            )
            .unwrap();
        assert!(res_temp.generated_ids.len() <= 6);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_pico_fp32_trained_checkpoint_smoke() {
        let Some(manifest) = default_pico_manifest_path() else {
            return;
        };
        let model = PicoTransformerFP32::load_from_manifest(&manifest).unwrap();
        assert_eq!(model.unique_parameter_count(), 86_912);
        let tok = PicoByteTokenizer::default();
        let res = model
            .generate_prompt(&tok, "what is iyal", &PicoSamplingConfig::default())
            .unwrap();
        assert!(!res.generated_ids.is_empty());
        assert_eq!(res.text, "Offline edge AI.");
    }

    #[test]
    fn test_pico_fp32_python_parity_suite() {
        let Some(manifest) = default_pico_manifest_path() else {
            return;
        };
        let Some(vectors) = default_parity_vectors_path() else {
            return;
        };
        let rep = verify_python_parity(&manifest, &vectors).unwrap();
        assert!(
            rep.passed(1e-4),
            "Parity failed: {}",
            rep.to_json().to_json_string()
        );
    }
}
