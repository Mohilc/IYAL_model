//! Pure-Rust Transformer Inference Engine (Llama/TinyStories/Qwen3 GQA + KV Cache + Sampler).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::compiler::{ggml_type_from_id, inspect_iyal};
use crate::json::parse_json;
use crate::model::gguf::{parse_gguf, GgmlType};
use crate::quantization::{accum_weighted_q8_0, dequantize_row, quantize_q8_0_into, vec_dot_q8_0_f32};
use crate::safety::lint_template_safety;
use crate::tensor::{
    add_inplace, apply_rope_partial, delta_net_head_step, l2_norm_inplace, matvec_quant, rmsnorm,
    sigmoid, softplus, softmax_inplace, swiglu_into,
};
use crate::tokenizer::{BpeTokenizer, Utf8StreamDecoder};

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub architecture: String,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ff_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub full_attention_interval: usize,
    pub nextn_predict_layers: usize,
    pub recurrent_layers: Vec<bool>,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct QuantTensor {
    pub gtype: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct TransformerLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: QuantTensor,
    pub wk: QuantTensor,
    pub wv: QuantTensor,
    pub wo: QuantTensor,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantTensor,
    pub w_up: QuantTensor,
    pub w_down: QuantTensor,
}

#[derive(Debug, Clone)]
pub struct Qwen35AttnLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq_gate: QuantTensor,
    pub wk: QuantTensor,
    pub wv: QuantTensor,
    pub wo: QuantTensor,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub w_gate: QuantTensor,
    pub w_up: QuantTensor,
    pub w_down: QuantTensor,
}

#[derive(Debug, Clone)]
pub struct Qwen35DeltaNetLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wqkv_gate: Option<QuantTensor>,
    pub wqkv: Option<QuantTensor>,
    pub wgate: Option<QuantTensor>,
    pub ssm_conv1d: Vec<f32>,
    pub ssm_beta_alpha: Option<QuantTensor>,
    pub ssm_beta: Option<QuantTensor>,
    pub ssm_alpha: Option<QuantTensor>,
    pub ssm_a: Vec<f32>,
    pub ssm_dt_bias: Vec<f32>,
    pub ssm_norm: Vec<f32>,
    pub ssm_out: QuantTensor,
    pub post_attn_norm: Vec<f32>,
    pub w_gate: QuantTensor,
    pub w_up: QuantTensor,
    pub w_down: QuantTensor,
}

#[derive(Debug, Clone)]
pub enum LayerWeights {
    Standard(TransformerLayerWeights),
    Qwen35Attn(Qwen35AttnLayerWeights),
    Qwen35DeltaNet(Qwen35DeltaNetLayerWeights),
}

#[derive(Debug, Clone)]
pub enum KvCacheStorage {
    Q8_0 {
        k: Vec<Vec<u8>>,
        v: Vec<Vec<u8>>,
        head_bytes: usize,
    },
    F32 {
        k: Vec<Vec<f32>>,
        v: Vec<Vec<f32>>,
    },
}

#[derive(Debug, Clone)]
struct ScratchBuffers {
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att_out: Vec<f32>,
    proj: Vec<f32>,
    hb1: Vec<f32>,
    hb2: Vec<f32>,
    h_act: Vec<f32>,
    norm_tmp: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
    q_gate_full: Vec<f32>,
    attn_gate: Vec<f32>,
    qkv_z: Vec<f32>,
    conv_out: Vec<f32>,
    beta_alpha: Vec<f32>,
    ssm_out_buf: Vec<f32>,
    delta_tmp: Vec<f32>,
}

pub struct NativeTransformer {
    pub cfg: TransformerConfig,
    pub tok_embeddings: QuantTensor,
    pub output_norm: Vec<f32>,
    pub output_proj: Option<QuantTensor>,
    pub layers: Vec<LayerWeights>,
    pub kv_cache: KvCacheStorage,
    pub conv_states: Vec<Vec<f32>>,
    pub ssm_states: Vec<Vec<f32>>,
    scratch: ScratchBuffers,
    pub threads: usize,
}

#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub max_tokens: usize,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.1,
            seed: 42,
            max_tokens: 128,
        }
    }
}

pub struct Sampler {
    rng_state: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self { rng_state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed } }
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &[f32], recent_tokens: &[u32], cfg: &SamplingConfig) -> u32 {
        let mut adjusted = logits.to_vec();
        if (cfg.repeat_penalty - 1.0).abs() > 1e-4 {
            let win = &recent_tokens[recent_tokens.len().saturating_sub(64)..];
            for &tid in win {
                if let Some(slot) = adjusted.get_mut(tid as usize) {
                    if *slot > 0.0 {
                        *slot /= cfg.repeat_penalty;
                    } else {
                        *slot *= cfg.repeat_penalty;
                    }
                }
            }
        }

        if cfg.temperature <= 0.0 {
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in adjusted.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i;
                }
            }
            return best_id as u32;
        }

        let inv_t = 1.0 / cfg.temperature;
        let mut pairs: Vec<(usize, f32)> = adjusted.iter().enumerate().map(|(i, &v)| (i, v * inv_t)).collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if cfg.top_k > 0 && pairs.len() > cfg.top_k {
            pairs.truncate(cfg.top_k);
        }

        let mx = pairs.first().map(|p| p.1).unwrap_or(0.0);
        let mut probs: Vec<(usize, f32)> = pairs.iter().map(|&(i, v)| (i, (v - mx).exp())).collect();
        let sum: f32 = probs.iter().map(|p| p.1).sum::<f32>().max(1e-12);
        for p in &mut probs {
            p.1 /= sum;
        }

        if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for p in &probs {
                cum += p.1;
                keep += 1;
                if cum >= cfg.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        let tot: f32 = probs.iter().map(|p| p.1).sum::<f32>().max(1e-12);
        let r = self.next_f32() * tot;
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if acc >= r {
                return id as u32;
            }
        }
        probs[0].0 as u32
    }
}

struct TensorSliceMeta {
    gtype: GgmlType,
    dims: Vec<u64>,
    abs_offset: u64,
    byte_size: u64,
}

impl NativeTransformer {
    pub fn from_synthetic(
        cfg: TransformerConfig,
        layers: Vec<TransformerLayerWeights>,
        tok_embeddings: QuantTensor,
        output_norm: Vec<f32>,
        output_proj: QuantTensor,
        threads: usize,
    ) -> Self {
        let wrapped: Vec<LayerWeights> = layers.into_iter().map(LayerWeights::Standard).collect();
        Self::from_layers(cfg, wrapped, tok_embeddings, output_norm, Some(output_proj), threads)
    }

    pub fn from_layers(
        cfg: TransformerConfig,
        layers: Vec<LayerWeights>,
        tok_embeddings: QuantTensor,
        output_norm: Vec<f32>,
        output_proj: Option<QuantTensor>,
        threads: usize,
    ) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let is_recr = |l: usize| cfg.recurrent_layers.get(l).copied().unwrap_or(false);
        let kv_cache = if cfg.head_dim > 0 && cfg.head_dim % 32 == 0 {
            let head_bytes = (cfg.head_dim / 32) * 34;
            let row_bytes = cfg.n_kv_heads * head_bytes;
            let k = (0..cfg.n_layers)
                .map(|l| if is_recr(l) { Vec::new() } else { vec![0u8; cfg.max_seq_len * row_bytes] })
                .collect();
            let v = (0..cfg.n_layers)
                .map(|l| if is_recr(l) { Vec::new() } else { vec![0u8; cfg.max_seq_len * row_bytes] })
                .collect();
            KvCacheStorage::Q8_0 { k, v, head_bytes }
        } else {
            let k = (0..cfg.n_layers)
                .map(|l| if is_recr(l) { Vec::new() } else { vec![0.0f32; cfg.max_seq_len * kv_dim] })
                .collect();
            let v = (0..cfg.n_layers)
                .map(|l| if is_recr(l) { Vec::new() } else { vec![0.0f32; cfg.max_seq_len * kv_dim] })
                .collect();
            KvCacheStorage::F32 { k, v }
        };

        let ssm_k_dim = cfg.ssm_group_count * cfg.ssm_state_size;
        let ssm_v_dim = cfg.ssm_inner_size;
        let conv_dim = ssm_k_dim * 2 + ssm_v_dim;
        let conv_hist = cfg.ssm_conv_kernel.saturating_sub(1);
        let ssm_head_dim = if cfg.ssm_time_step_rank > 0 {
            cfg.ssm_inner_size / cfg.ssm_time_step_rank
        } else {
            cfg.ssm_state_size
        };
        let conv_states = (0..cfg.n_layers)
            .map(|l| if is_recr(l) { vec![0.0f32; conv_hist * conv_dim] } else { Vec::new() })
            .collect();
        let ssm_states = (0..cfg.n_layers)
            .map(|l| {
                if is_recr(l) {
                    vec![0.0f32; cfg.ssm_time_step_rank * ssm_head_dim * ssm_head_dim]
                } else {
                    Vec::new()
                }
            })
            .collect();

        let scratch = ScratchBuffers {
            xb: vec![0.0f32; cfg.n_embd],
            q: vec![0.0f32; q_dim],
            k: vec![0.0f32; kv_dim],
            v: vec![0.0f32; kv_dim],
            att_out: vec![0.0f32; q_dim],
            proj: vec![0.0f32; cfg.n_embd],
            hb1: vec![0.0f32; cfg.ff_dim],
            hb2: vec![0.0f32; cfg.ff_dim],
            h_act: vec![0.0f32; cfg.ff_dim],
            norm_tmp: vec![0.0f32; cfg.head_dim.max(ssm_head_dim).max(1)],
            scores: vec![0.0f32; cfg.max_seq_len.max(1)],
            logits: vec![0.0f32; cfg.vocab_size],
            q_gate_full: vec![0.0f32; if cfg.architecture == "qwen35" { q_dim * 2 } else { 0 }],
            attn_gate: vec![0.0f32; if cfg.architecture == "qwen35" { q_dim } else { 0 }],
            qkv_z: vec![0.0f32; conv_dim + ssm_v_dim],
            conv_out: vec![0.0f32; conv_dim],
            beta_alpha: vec![0.0f32; cfg.ssm_time_step_rank * 2],
            ssm_out_buf: vec![0.0f32; ssm_v_dim],
            delta_tmp: vec![0.0f32; ssm_head_dim],
        };
        Self {
            cfg,
            tok_embeddings,
            output_norm,
            output_proj,
            layers,
            kv_cache,
            conv_states,
            ssm_states,
            scratch,
            threads: threads.max(1),
        }
    }

    pub fn load_from_path(path: &Path, threads: usize, ctx_override: Option<usize>) -> Result<(Self, BpeTokenizer), String> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if ext == "iyal" {
            Self::load_iyal(path, threads, ctx_override)
        } else {
            Self::load_gguf(path, threads, ctx_override)
        }
    }

    fn validate_arch_and_tensors<'a, I>(arch: &str, names: I) -> Result<(), String>
    where
        I: Iterator<Item = &'a str>,
    {
        let mut has_ssm = false;
        let mut has_tok = false;
        let mut has_out_norm = false;
        for name in names {
            if name.contains(".ssm_conv1d") || name.contains(".ssm_in") {
                has_ssm = true;
            }
            if name == "token_embd.weight" {
                has_tok = true;
            }
            if name == "output_norm.weight" {
                has_out_norm = true;
            }
        }
        if !["llama", "qwen2", "qwen3", "qwen35"].contains(&arch) {
            return Err(format!("Unsupported native architecture '{arch}'"));
        }
        if has_ssm && arch != "qwen35" {
            return Err(format!(
                "Architecture '{arch}' contains unexpected recurrent SSM tensors."
            ));
        }
        if !has_tok || !has_out_norm {
            return Err(format!(
                "Model missing required embedding/norm tensors (token_embd={has_tok}, output_norm={has_out_norm})"
            ));
        }
        Ok(())
    }

    fn validate_config_invariants(cfg: &TransformerConfig) -> Result<(), String> {
        if cfg.n_layers == 0 || cfg.n_layers > 256 {
            return Err(format!("Model n_layers={} out of safe bounds (1..=256)", cfg.n_layers));
        }
        if cfg.n_embd == 0 || cfg.n_embd > 65_536 {
            return Err(format!("Model n_embd={} out of safe bounds (1..=65536)", cfg.n_embd));
        }
        if cfg.n_heads == 0 || cfg.n_heads > 256 {
            return Err(format!("Model n_heads={} out of safe bounds (1..=256)", cfg.n_heads));
        }
        if cfg.n_kv_heads == 0 || cfg.n_kv_heads > cfg.n_heads || (cfg.n_heads % cfg.n_kv_heads != 0) {
            return Err(format!(
                "Invalid GQA head configuration: n_heads={}, n_kv_heads={}",
                cfg.n_heads, cfg.n_kv_heads
            ));
        }
        if cfg.head_dim == 0 || cfg.head_dim > 512 {
            return Err(format!("Model head_dim={} out of safe bounds (1..=512)", cfg.head_dim));
        }
        if cfg.ff_dim == 0 || cfg.ff_dim > 262_144 {
            return Err(format!("Model ff_dim={} out of safe bounds (1..=262144)", cfg.ff_dim));
        }
        if cfg.vocab_size == 0 || cfg.vocab_size > 1_000_000 {
            return Err(format!("Model vocab_size={} out of safe bounds (1..=1000000)", cfg.vocab_size));
        }
        if cfg.max_seq_len == 0 || cfg.max_seq_len > 131_072 {
            return Err(format!("Model max_seq_len={} out of safe bounds (1..=131072)", cfg.max_seq_len));
        }
        if !cfg.rms_eps.is_finite() || cfg.rms_eps <= 0.0 || !cfg.rope_theta.is_finite() || cfg.rope_theta <= 0.0 {
            return Err("Invalid non-finite or non-positive rms_eps/rope_theta hyperparameters".into());
        }
        if cfg.architecture == "qwen35"
            && (cfg.ssm_group_count == 0
                || cfg.ssm_time_step_rank == 0
                || cfg.ssm_state_size == 0
                || cfg.ssm_inner_size == 0
                || cfg.ssm_conv_kernel == 0)
        {
            return Err("Invalid Qwen3.5 zero SSM hyperparameter".into());
        }
        Ok(())
    }

    fn build_from_tensor_map(
        mut cfg: TransformerConfig,
        mut f: File,
        tmap: HashMap<String, TensorSliceMeta>,
        threads: usize,
    ) -> Result<Self, String> {
        const MAX_TENSOR_ALLOC_BYTES: u64 = 2 * 1024 * 1024 * 1024;
        Self::validate_arch_and_tensors(&cfg.architecture, tmap.keys().map(String::as_str))?;
        Self::validate_config_invariants(&cfg)?;

        let read_raw = |f: &mut File, name: &str| -> Result<(GgmlType, Vec<u64>, Vec<u8>), String> {
            let meta = tmap.get(name).ok_or_else(|| format!("Missing required tensor '{name}'"))?;
            if meta.byte_size > MAX_TENSOR_ALLOC_BYTES {
                return Err(format!("Tensor '{name}' size {} exceeds 2 GB allocation cap", meta.byte_size));
            }
            let mut buf = vec![0u8; meta.byte_size as usize];
            f.seek(SeekFrom::Start(meta.abs_offset)).map_err(|e| e.to_string())?;
            f.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Ok((meta.gtype, meta.dims.clone(), buf))
        };

        let read_vec_f32 = |f: &mut File, name: &str, expected: usize| -> Result<Vec<f32>, String> {
            let (gt, _dims, bytes) = read_raw(f, name)?;
            let vec = dequantize_row(gt, &bytes, expected)?;
            if vec.iter().any(|v| !v.is_finite()) {
                return Err(format!("Corrupted non-finite (NaN/Inf) weight detected in tensor '{name}'"));
            }
            Ok(vec)
        };

        let read_quant = |f: &mut File, name: &str| -> Result<QuantTensor, String> {
            let (gtype, dims, bytes) = read_raw(f, name)?;
            let cols = *dims.first().unwrap_or(&1) as usize;
            let rows = *dims.get(1).unwrap_or(&1) as usize;
            Ok(QuantTensor { gtype, rows, cols, bytes })
        };

        let tok_embeddings = read_quant(&mut f, "token_embd.weight")?;
        let (tok_be, tok_bb) = tok_embeddings.gtype.block_layout().ok_or("Invalid embed layout")?;
        let emb_row_bytes = (cfg.n_embd as u64).div_ceil(tok_be) * tok_bb;
        let min_emb_bytes = (cfg.vocab_size as u64)
            .checked_mul(emb_row_bytes)
            .ok_or("Embedding byte size overflow")?;
        if (tok_embeddings.bytes.len() as u64) < min_emb_bytes {
            return Err(format!(
                "token_embd.weight truncated ({} < {min_emb_bytes} bytes for vocab={})",
                tok_embeddings.bytes.len(),
                cfg.vocab_size
            ));
        }
        let output_norm = read_vec_f32(&mut f, "output_norm.weight", cfg.n_embd)?;
        let output_proj = if tmap.contains_key("output.weight") {
            Some(read_quant(&mut f, "output.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        if cfg.architecture == "qwen35" {
            if cfg.recurrent_layers.len() != cfg.n_layers {
                let interval = cfg.full_attention_interval.max(1);
                cfg.recurrent_layers = (0..cfg.n_layers)
                    .map(|l| {
                        tmap.contains_key(&format!("blk.{l}.ssm_conv1d.weight"))
                            || ((l + 1) % interval != 0)
                    })
                    .collect();
            }
            let ssm_k_dim = cfg.ssm_group_count * cfg.ssm_state_size;
            let conv_dim = ssm_k_dim * 2 + cfg.ssm_inner_size;
            let conv_elems = cfg.ssm_conv_kernel * conv_dim;
            let nv = cfg.ssm_time_step_rank;
            let hv_dim = if nv > 0 { cfg.ssm_inner_size / nv } else { cfg.ssm_state_size };

            for l in 0..cfg.n_layers {
                let p = |suffix: &str| format!("blk.{l}.{suffix}");
                let is_recr = cfg.recurrent_layers[l] || tmap.contains_key(&p("ssm_conv1d.weight"));
                cfg.recurrent_layers[l] = is_recr;
                if is_recr {
                    let wqkv_gate = if tmap.contains_key(&p("attn_qkv_gate.weight")) {
                        Some(read_quant(&mut f, &p("attn_qkv_gate.weight"))?)
                    } else {
                        None
                    };
                    let (wqkv, wgate) = if wqkv_gate.is_none() {
                        (
                            Some(read_quant(&mut f, &p("attn_qkv.weight"))?),
                            Some(read_quant(&mut f, &p("attn_gate.weight"))?),
                        )
                    } else {
                        (None, None)
                    };
                    let ssm_beta_alpha = if tmap.contains_key(&p("ssm_beta_alpha.weight")) {
                        Some(read_quant(&mut f, &p("ssm_beta_alpha.weight"))?)
                    } else {
                        None
                    };
                    let (ssm_beta, ssm_alpha) = if ssm_beta_alpha.is_none() {
                        (
                            Some(read_quant(&mut f, &p("ssm_beta.weight"))?),
                            Some(read_quant(&mut f, &p("ssm_alpha.weight"))?),
                        )
                    } else {
                        (None, None)
                    };
                    layers.push(LayerWeights::Qwen35DeltaNet(Qwen35DeltaNetLayerWeights {
                        attn_norm: read_vec_f32(&mut f, &p("attn_norm.weight"), cfg.n_embd)?,
                        wqkv_gate,
                        wqkv,
                        wgate,
                        ssm_conv1d: read_vec_f32(&mut f, &p("ssm_conv1d.weight"), conv_elems)?,
                        ssm_beta_alpha,
                        ssm_beta,
                        ssm_alpha,
                        ssm_a: read_vec_f32(&mut f, &p("ssm_a"), nv)?,
                        ssm_dt_bias: read_vec_f32(&mut f, &p("ssm_dt.bias"), nv)?,
                        ssm_norm: read_vec_f32(&mut f, &p("ssm_norm.weight"), hv_dim)?,
                        ssm_out: read_quant(&mut f, &p("ssm_out.weight"))?,
                        post_attn_norm: read_vec_f32(&mut f, &p("post_attention_norm.weight"), cfg.n_embd)?,
                        w_gate: read_quant(&mut f, &p("ffn_gate.weight"))?,
                        w_up: read_quant(&mut f, &p("ffn_up.weight"))?,
                        w_down: read_quant(&mut f, &p("ffn_down.weight"))?,
                    }));
                } else {
                    layers.push(LayerWeights::Qwen35Attn(Qwen35AttnLayerWeights {
                        attn_norm: read_vec_f32(&mut f, &p("attn_norm.weight"), cfg.n_embd)?,
                        wq_gate: read_quant(&mut f, &p("attn_q.weight"))?,
                        wk: read_quant(&mut f, &p("attn_k.weight"))?,
                        wv: read_quant(&mut f, &p("attn_v.weight"))?,
                        wo: read_quant(&mut f, &p("attn_output.weight"))?,
                        q_norm: read_vec_f32(&mut f, &p("attn_q_norm.weight"), cfg.head_dim)?,
                        k_norm: read_vec_f32(&mut f, &p("attn_k_norm.weight"), cfg.head_dim)?,
                        post_attn_norm: read_vec_f32(&mut f, &p("post_attention_norm.weight"), cfg.n_embd)?,
                        w_gate: read_quant(&mut f, &p("ffn_gate.weight"))?,
                        w_up: read_quant(&mut f, &p("ffn_up.weight"))?,
                        w_down: read_quant(&mut f, &p("ffn_down.weight"))?,
                    }));
                }
            }
        } else {
            for l in 0..cfg.n_layers {
                let p = |suffix: &str| format!("blk.{l}.{suffix}");
                let q_norm = if tmap.contains_key(&p("attn_q_norm.weight")) {
                    Some(read_vec_f32(&mut f, &p("attn_q_norm.weight"), cfg.head_dim)?)
                } else {
                    None
                };
                let k_norm = if tmap.contains_key(&p("attn_k_norm.weight")) {
                    Some(read_vec_f32(&mut f, &p("attn_k_norm.weight"), cfg.head_dim)?)
                } else {
                    None
                };
                layers.push(LayerWeights::Standard(TransformerLayerWeights {
                    attn_norm: read_vec_f32(&mut f, &p("attn_norm.weight"), cfg.n_embd)?,
                    wq: read_quant(&mut f, &p("attn_q.weight"))?,
                    wk: read_quant(&mut f, &p("attn_k.weight"))?,
                    wv: read_quant(&mut f, &p("attn_v.weight"))?,
                    wo: read_quant(&mut f, &p("attn_output.weight"))?,
                    q_norm,
                    k_norm,
                    ffn_norm: read_vec_f32(&mut f, &p("ffn_norm.weight"), cfg.n_embd)?,
                    w_gate: read_quant(&mut f, &p("ffn_gate.weight"))?,
                    w_up: read_quant(&mut f, &p("ffn_up.weight"))?,
                    w_down: read_quant(&mut f, &p("ffn_down.weight"))?,
                }));
            }
        }

        Ok(Self::from_layers(cfg, layers, tok_embeddings, output_norm, output_proj, threads))
    }

    pub fn load_gguf(path: &Path, threads: usize, ctx_override: Option<usize>) -> Result<(Self, BpeTokenizer), String> {
        let gguf = parse_gguf(path, true)?;
        Self::validate_arch_and_tensors(&gguf.architecture, gguf.tensors.iter().map(|t| t.name.as_str()))?;
        if let Some(ct) = gguf.meta_str("tokenizer.chat_template") {
            let tmpl_audit = lint_template_safety(ct);
            if !tmpl_audit.safe {
                return Err(format!("Blocked unsafe GGUF chat_template: {}", tmpl_audit.findings[0].detail));
            }
        }
        let tok = BpeTokenizer::from_gguf(&gguf)?;
        let n_embd = gguf.meta_u64("embedding_length").unwrap_or(512) as usize;
        let n_heads = gguf.meta_u64("attention.head_count").unwrap_or(8) as usize;
        let n_kv_heads = gguf.meta_u64("attention.head_count_kv").unwrap_or(n_heads as u64) as usize;
        let head_dim = gguf
            .meta_u64("attention.key_length")
            .unwrap_or((n_embd / n_heads.max(1)) as u64) as usize;
        let raw_layers = gguf.meta_u64("block_count").unwrap_or(1) as usize;
        let nextn_predict_layers = gguf.meta_u64("nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = if gguf.architecture == "qwen35" && raw_layers > nextn_predict_layers {
            raw_layers - nextn_predict_layers
        } else {
            raw_layers
        };
        let ff_dim = gguf.meta_u64("feed_forward_length").unwrap_or((n_embd * 3) as u64) as usize;
        let train_ctx = gguf.meta_u64("context_length").unwrap_or(2048) as usize;
        let rope_dim = gguf.meta_u64("rope.dimension_count").unwrap_or(head_dim as u64) as usize;
        let full_attention_interval = gguf.meta_u64("attention.full_attention_interval").unwrap_or(4) as usize;
        let recurrent_layers = if gguf.architecture == "qwen35" {
            if let Some(arr) = gguf.meta_i64_array("attention.recurrent_layers") {
                (0..n_layers)
                    .map(|l| arr.get(l).copied().unwrap_or(0) != 0)
                    .collect()
            } else {
                (0..n_layers)
                    .map(|l| (l + 1) % full_attention_interval.max(1) != 0)
                    .collect()
            }
        } else {
            vec![false; n_layers]
        };
        let is_qwen35 = gguf.architecture == "qwen35";
        let cfg = TransformerConfig {
            architecture: gguf.architecture.clone(),
            n_layers,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            ff_dim,
            vocab_size: tok.vocab.len(),
            max_seq_len: ctx_override.unwrap_or(train_ctx).min(train_ctx),
            rms_eps: gguf.meta_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            rope_theta: gguf.meta_f64("rope.freq_base").unwrap_or(10000.0) as f32,
            rope_dim,
            full_attention_interval,
            nextn_predict_layers,
            recurrent_layers,
            ssm_conv_kernel: gguf.meta_u64("ssm.conv_kernel").unwrap_or(if is_qwen35 { 4 } else { 0 }) as usize,
            ssm_state_size: gguf.meta_u64("ssm.state_size").unwrap_or(if is_qwen35 { 128 } else { 0 }) as usize,
            ssm_group_count: gguf.meta_u64("ssm.group_count").unwrap_or(if is_qwen35 { 16 } else { 0 }) as usize,
            ssm_time_step_rank: gguf.meta_u64("ssm.time_step_rank").unwrap_or(if is_qwen35 { 16 } else { 0 }) as usize,
            ssm_inner_size: gguf.meta_u64("ssm.inner_size").unwrap_or(if is_qwen35 { 2048 } else { 0 }) as usize,
        };
        let mut tmap = HashMap::with_capacity(gguf.tensors.len());
        for t in gguf.tensors {
            tmap.insert(
                t.name,
                TensorSliceMeta {
                    gtype: t.ggml_type,
                    dims: t.dims,
                    abs_offset: gguf.tensor_data_offset + t.offset,
                    byte_size: t.byte_size,
                },
            );
        }
        let f = File::open(path).map_err(|e| e.to_string())?;
        let model = Self::build_from_tensor_map(cfg, f, tmap, threads)?;
        Ok((model, tok))
    }

    pub fn load_iyal(path: &Path, threads: usize, ctx_override: Option<usize>) -> Result<(Self, BpeTokenizer), String> {
        let info = inspect_iyal(path)?;
        let arch = info.header_json.get("architecture").and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
        let mut tmap = HashMap::new();
        if let Some(arr) = info.header_json.get("tensors").and_then(|v| v.as_array()) {
            for item in arr {
                let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let tid = item.get("type_id").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                let off_f = item.get("offset").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                let bsz_f = item.get("byte_size").and_then(|v| v.as_f64()).unwrap_or(-1.0);
                if name.is_empty()
                    || !tid.is_finite()
                    || tid < 0.0
                    || !off_f.is_finite()
                    || off_f < 0.0
                    || !bsz_f.is_finite()
                    || bsz_f < 0.0
                {
                    return Err("Malformed tensor descriptor in IYAL header".into());
                }
                let gtype = ggml_type_from_id(tid as u32);
                if gtype == GgmlType::Unknown {
                    return Err(format!("Unsupported/unknown GGML type id in IYAL tensor '{name}'"));
                }
                let off = off_f as u64;
                let bsz = bsz_f as u64;
                let abs_offset = info
                    .tensor_data_offset
                    .checked_add(off)
                    .ok_or("IYAL tensor offset overflow")?;
                let abs_end = abs_offset.checked_add(bsz).ok_or("IYAL tensor end overflow")?;
                if abs_end > info.file_size.saturating_sub(8) {
                    return Err(format!("IYAL tensor '{name}' exceeds file bounds"));
                }
                let dims: Vec<u64> = item
                    .get("dims")
                    .and_then(|v| v.as_array())
                    .map(|d| d.iter().filter_map(|n| n.as_f64().filter(|x| x.is_finite() && *x >= 1.0).map(|x| x as u64)).collect())
                    .unwrap_or_default();
                if dims.is_empty() {
                    return Err(format!("Missing/invalid dimensions for IYAL tensor '{name}'"));
                }
                tmap.insert(
                    name,
                    TensorSliceMeta {
                        gtype,
                        dims,
                        abs_offset,
                        byte_size: bsz,
                    },
                );
            }
        }
        Self::validate_arch_and_tensors(&arch, tmap.keys().map(String::as_str))?;

        let mut f = File::open(path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(info.vocab_json_offset)).map_err(|e| e.to_string())?;
        let mut vbuf = vec![0u8; info.vocab_json_len as usize];
        f.read_exact(&mut vbuf).map_err(|e| e.to_string())?;
        let vj = parse_json(&String::from_utf8_lossy(&vbuf))?;
        if let Some(ct) = vj.get("chat_template").and_then(|v| v.as_str()) {
            let tmpl_audit = lint_template_safety(ct);
            if !tmpl_audit.safe {
                return Err(format!("Blocked unsafe IYAL chat_template: {}", tmpl_audit.findings[0].detail));
            }
        }
        let vocab: Vec<String> = vj
            .get("tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let merges: Vec<(String, String)> = vj
            .get("merges")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().and_then(|s| s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string()))))
                    .collect()
            })
            .unwrap_or_default();
        let bos = vj.get("bos_token_id").and_then(|v| v.as_f64()).map(|n| n as u32);
        let eos = vj.get("eos_token_id").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
        let pre = vj.get("pre").and_then(|v| v.as_str()).unwrap_or("default");
        let tok = BpeTokenizer::from_vocab_and_merges(vocab, merges, bos, eos).with_pre_type(pre);

        let c = info.header_json.get("config").ok_or("Missing IYAL config")?;
        let n_embd = c.get("n_embd").and_then(|v| v.as_f64()).unwrap_or(512.0) as usize;
        let n_heads = c.get("n_heads").and_then(|v| v.as_f64()).unwrap_or(8.0) as usize;
        let n_kv_heads = c.get("n_kv_heads").and_then(|v| v.as_f64()).unwrap_or(n_heads as f64) as usize;
        let head_dim = c
            .get("head_dim")
            .and_then(|v| v.as_f64())
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or_else(|| n_embd / n_heads.max(1));
        let raw_layers = c.get("n_layers").and_then(|v| v.as_f64()).unwrap_or(1.0) as usize;
        let nextn_predict_layers = c.get("nextn_predict_layers").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let is_qwen35 = arch == "qwen35";
        let n_layers = if is_qwen35 && raw_layers > nextn_predict_layers {
            raw_layers - nextn_predict_layers
        } else {
            raw_layers
        };
        let ff_dim = c.get("feed_forward_length").and_then(|v| v.as_f64()).unwrap_or((n_embd * 3) as f64) as usize;
        let train_ctx = c.get("context_length").and_then(|v| v.as_f64()).unwrap_or(2048.0) as usize;
        let rope_dim = c
            .get("rope_dim")
            .and_then(|v| v.as_f64())
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or(head_dim);
        let full_attention_interval = c
            .get("full_attention_interval")
            .and_then(|v| v.as_f64())
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .unwrap_or(4);
        let recurrent_layers = if is_qwen35 {
            if let Some(arr) = c.get("recurrent_layers").and_then(|v| v.as_array()) {
                (0..n_layers)
                    .map(|l| arr.get(l).and_then(|x| x.as_f64()).unwrap_or(0.0) != 0.0)
                    .collect()
            } else {
                (0..n_layers)
                    .map(|l| {
                        tmap.contains_key(&format!("blk.{l}.ssm_conv1d.weight"))
                            || ((l + 1) % full_attention_interval != 0)
                    })
                    .collect()
            }
        } else {
            vec![false; n_layers]
        };
        let mut ssm_conv_kernel = c.get("ssm_conv_kernel").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let mut ssm_state_size = c.get("ssm_state_size").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let mut ssm_group_count = c.get("ssm_group_count").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let mut ssm_time_step_rank = c.get("ssm_time_step_rank").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let mut ssm_inner_size = c.get("ssm_inner_size").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        if is_qwen35 && ssm_conv_kernel == 0 {
            ssm_conv_kernel = 4;
            ssm_state_size = 128;
            ssm_group_count = 16;
            ssm_time_step_rank = 16;
            ssm_inner_size = 2048;
        }
        let cfg = TransformerConfig {
            architecture: arch,
            n_layers,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            ff_dim,
            vocab_size: tok.vocab.len(),
            max_seq_len: ctx_override.unwrap_or(train_ctx).min(train_ctx),
            rms_eps: c.get("rms_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
            rope_theta: c.get("rope_theta").and_then(|v| v.as_f64()).unwrap_or(10000.0) as f32,
            rope_dim,
            full_attention_interval,
            nextn_predict_layers,
            recurrent_layers,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
        };
        let model = Self::build_from_tensor_map(cfg, f, tmap, threads)?;
        Ok((model, tok))
    }

    pub fn clear_cache(&mut self) {
        match &mut self.kv_cache {
            KvCacheStorage::Q8_0 { k, v, .. } => {
                for c in k {
                    c.fill(0);
                }
                for c in v {
                    c.fill(0);
                }
            }
            KvCacheStorage::F32 { k, v } => {
                for c in k {
                    c.fill(0.0);
                }
                for c in v {
                    c.fill(0.0);
                }
            }
        }
        for c in &mut self.conv_states {
            c.fill(0.0);
        }
        for c in &mut self.ssm_states {
            c.fill(0.0);
        }
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, String> {
        self.forward_step(token, pos, true)?;
        Ok(self.scratch.logits.clone())
    }

    fn forward_step(&mut self, token: u32, pos: usize, compute_logits: bool) -> Result<(), String> {
        if pos >= self.cfg.max_seq_len {
            return Err(format!("Context overflow at pos={pos} (max={})", self.cfg.max_seq_len));
        }
        let tid = token as usize;
        if tid >= self.cfg.vocab_size {
            return Err(format!("Token id {tid} out of vocab bounds {}", self.cfg.vocab_size));
        }

        let d = self.cfg.n_embd;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let hd = self.cfg.head_dim;
        let ff = self.cfg.ff_dim;
        let eps = self.cfg.rms_eps;
        let rot_dim = self.cfg.rope_dim.min(hd);
        let kv_mul = (self.cfg.n_heads / self.cfg.n_kv_heads.max(1)).max(1);

        // Embedding lookup from quantized/F32 embedding row
        let (blk_e, blk_b) = self.tok_embeddings.gtype.block_layout().ok_or("Invalid embed layout")?;
        let row_bytes = (d as u64).div_ceil(blk_e) * blk_b;
        let row_start = tid * (row_bytes as usize);
        let mut x = dequantize_row(
            self.tok_embeddings.gtype,
            &self.tok_embeddings.bytes[row_start..row_start + (row_bytes as usize)],
            d,
        )?;

        let s = &mut self.scratch;
        let kv = &mut self.kv_cache;
        let conv_states = &mut self.conv_states;
        let ssm_states = &mut self.ssm_states;

        for l in 0..self.cfg.n_layers {
            match &self.layers[l] {
                LayerWeights::Standard(lw) => {
                    rmsnorm(&x, &lw.attn_norm, eps, &mut s.xb);
                    matvec_quant(lw.wq.gtype, &lw.wq.bytes, &s.xb, &mut s.q, q_dim, d, self.threads)?;
                    matvec_quant(lw.wk.gtype, &lw.wk.bytes, &s.xb, &mut s.k, kv_dim, d, self.threads)?;
                    matvec_quant(lw.wv.gtype, &lw.wv.bytes, &s.xb, &mut s.v, kv_dim, d, self.threads)?;

                    if let Some(qn) = &lw.q_norm {
                        for h in 0..self.cfg.n_heads {
                            let qh = &mut s.q[h * hd..(h + 1) * hd];
                            s.norm_tmp[..hd].copy_from_slice(qh);
                            rmsnorm(&s.norm_tmp[..hd], qn, eps, qh);
                        }
                    }
                    if let Some(kn) = &lw.k_norm {
                        for h in 0..self.cfg.n_kv_heads {
                            let kh = &mut s.k[h * hd..(h + 1) * hd];
                            s.norm_tmp[..hd].copy_from_slice(kh);
                            rmsnorm(&s.norm_tmp[..hd], kn, eps, kh);
                        }
                    }

                    apply_rope_partial(&mut s.q, self.cfg.n_heads, hd, rot_dim, pos, self.cfg.rope_theta);
                    apply_rope_partial(&mut s.k, self.cfg.n_kv_heads, hd, rot_dim, pos, self.cfg.rope_theta);

                    Self::causal_gqa_step(
                        kv,
                        l,
                        pos,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        hd,
                        kv_dim,
                        kv_mul,
                        &s.q,
                        &s.k,
                        &s.v,
                        &mut s.scores,
                        &mut s.att_out,
                    );

                    matvec_quant(lw.wo.gtype, &lw.wo.bytes, &s.att_out, &mut s.proj, d, q_dim, self.threads)?;
                    add_inplace(&mut x, &s.proj);

                    rmsnorm(&x, &lw.ffn_norm, eps, &mut s.xb);
                    matvec_quant(lw.w_gate.gtype, &lw.w_gate.bytes, &s.xb, &mut s.hb1, ff, d, self.threads)?;
                    matvec_quant(lw.w_up.gtype, &lw.w_up.bytes, &s.xb, &mut s.hb2, ff, d, self.threads)?;
                    swiglu_into(&s.hb1, &s.hb2, &mut s.h_act);
                    matvec_quant(lw.w_down.gtype, &lw.w_down.bytes, &s.h_act, &mut s.proj, d, ff, self.threads)?;
                    add_inplace(&mut x, &s.proj);
                }
                LayerWeights::Qwen35Attn(lw) => {
                    rmsnorm(&x, &lw.attn_norm, eps, &mut s.xb);
                    matvec_quant(lw.wq_gate.gtype, &lw.wq_gate.bytes, &s.xb, &mut s.q_gate_full, q_dim * 2, d, self.threads)?;
                    for h in 0..self.cfg.n_heads {
                        let sb = h * 2 * hd;
                        s.q[h * hd..(h + 1) * hd].copy_from_slice(&s.q_gate_full[sb..sb + hd]);
                        s.attn_gate[h * hd..(h + 1) * hd].copy_from_slice(&s.q_gate_full[sb + hd..sb + 2 * hd]);
                    }
                    matvec_quant(lw.wk.gtype, &lw.wk.bytes, &s.xb, &mut s.k, kv_dim, d, self.threads)?;
                    matvec_quant(lw.wv.gtype, &lw.wv.bytes, &s.xb, &mut s.v, kv_dim, d, self.threads)?;

                    for h in 0..self.cfg.n_heads {
                        let qh = &mut s.q[h * hd..(h + 1) * hd];
                        s.norm_tmp[..hd].copy_from_slice(qh);
                        rmsnorm(&s.norm_tmp[..hd], &lw.q_norm, eps, qh);
                    }
                    for h in 0..self.cfg.n_kv_heads {
                        let kh = &mut s.k[h * hd..(h + 1) * hd];
                        s.norm_tmp[..hd].copy_from_slice(kh);
                        rmsnorm(&s.norm_tmp[..hd], &lw.k_norm, eps, kh);
                    }

                    apply_rope_partial(&mut s.q, self.cfg.n_heads, hd, rot_dim, pos, self.cfg.rope_theta);
                    apply_rope_partial(&mut s.k, self.cfg.n_kv_heads, hd, rot_dim, pos, self.cfg.rope_theta);

                    Self::causal_gqa_step(
                        kv,
                        l,
                        pos,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        hd,
                        kv_dim,
                        kv_mul,
                        &s.q,
                        &s.k,
                        &s.v,
                        &mut s.scores,
                        &mut s.att_out,
                    );

                    for i in 0..q_dim {
                        s.att_out[i] *= sigmoid(s.attn_gate[i]);
                    }
                    matvec_quant(lw.wo.gtype, &lw.wo.bytes, &s.att_out, &mut s.proj, d, q_dim, self.threads)?;
                    add_inplace(&mut x, &s.proj);

                    rmsnorm(&x, &lw.post_attn_norm, eps, &mut s.xb);
                    matvec_quant(lw.w_gate.gtype, &lw.w_gate.bytes, &s.xb, &mut s.hb1, ff, d, self.threads)?;
                    matvec_quant(lw.w_up.gtype, &lw.w_up.bytes, &s.xb, &mut s.hb2, ff, d, self.threads)?;
                    swiglu_into(&s.hb1, &s.hb2, &mut s.h_act);
                    matvec_quant(lw.w_down.gtype, &lw.w_down.bytes, &s.h_act, &mut s.proj, d, ff, self.threads)?;
                    add_inplace(&mut x, &s.proj);
                }
                LayerWeights::Qwen35DeltaNet(lw) => {
                    rmsnorm(&x, &lw.attn_norm, eps, &mut s.xb);

                    let nk = self.cfg.ssm_group_count;
                    let nv = self.cfg.ssm_time_step_rank;
                    let sv = self.cfg.ssm_state_size;
                    let key_dim = nk * sv;
                    let z_dim = self.cfg.ssm_inner_size;
                    let qkv_dim = key_dim * 2 + z_dim;
                    let hv_dim = z_dim / nv.max(1);

                    if let Some(wqkv_z) = &lw.wqkv_gate {
                        matvec_quant(wqkv_z.gtype, &wqkv_z.bytes, &s.xb, &mut s.qkv_z, qkv_dim + z_dim, d, self.threads)?;
                    } else if let (Some(wqkv), Some(wg)) = (&lw.wqkv, &lw.wgate) {
                        matvec_quant(wqkv.gtype, &wqkv.bytes, &s.xb, &mut s.qkv_z[..qkv_dim], qkv_dim, d, self.threads)?;
                        matvec_quant(wg.gtype, &wg.bytes, &s.xb, &mut s.qkv_z[qkv_dim..qkv_dim + z_dim], z_dim, d, self.threads)?;
                    }

                    if let Some(wba) = &lw.ssm_beta_alpha {
                        matvec_quant(wba.gtype, &wba.bytes, &s.xb, &mut s.beta_alpha, nv * 2, d, self.threads)?;
                    } else if let (Some(wb), Some(wa)) = (&lw.ssm_beta, &lw.ssm_alpha) {
                        matvec_quant(wb.gtype, &wb.bytes, &s.xb, &mut s.beta_alpha[..nv], nv, d, self.threads)?;
                        matvec_quant(wa.gtype, &wa.bytes, &s.xb, &mut s.beta_alpha[nv..2 * nv], nv, d, self.threads)?;
                    }

                    // Causal depthwise conv1d + SiLU over qkv_mixed
                    let conv_k = self.cfg.ssm_conv_kernel.max(1);
                    let hist_len = conv_k - 1;
                    let cs = &mut conv_states[l];
                    let cw = &lw.ssm_conv1d;
                    if conv_k == 4 {
                        for c in 0..qkv_dim {
                            let ho = c * 3;
                            let wo = c * 4;
                            let cur = s.qkv_z[c];
                            let raw = cs[ho] * cw[wo]
                                + cs[ho + 1] * cw[wo + 1]
                                + cs[ho + 2] * cw[wo + 2]
                                + cur * cw[wo + 3];
                            cs[ho] = cs[ho + 1];
                            cs[ho + 1] = cs[ho + 2];
                            cs[ho + 2] = cur;
                            s.conv_out[c] = crate::tensor::silu(raw);
                        }
                    } else {
                        for c in 0..qkv_dim {
                            let ho = c * hist_len;
                            let wo = c * conv_k;
                            let cur = s.qkv_z[c];
                            let mut raw = cur * cw[wo + hist_len];
                            for k_idx in 0..hist_len {
                                raw += cs[ho + k_idx] * cw[wo + k_idx];
                            }
                            for k_idx in 0..hist_len.saturating_sub(1) {
                                cs[ho + k_idx] = cs[ho + k_idx + 1];
                            }
                            if hist_len > 0 {
                                cs[ho + hist_len - 1] = cur;
                            }
                            s.conv_out[c] = crate::tensor::silu(raw);
                        }
                    }

                    let (q_all, kv_rest) = s.conv_out[..qkv_dim].split_at_mut(key_dim);
                    let (k_all, v_all) = kv_rest.split_at_mut(key_dim);
                    for hk in 0..nk {
                        l2_norm_inplace(&mut q_all[hk * sv..(hk + 1) * sv], eps);
                        l2_norm_inplace(&mut k_all[hk * sv..(hk + 1) * sv], eps);
                    }

                    let gdn_scale = 1.0 / (hv_dim as f32).sqrt();
                    let state_stride = hv_dim * hv_dim;
                    let st = &mut ssm_states[l];
                    for h in 0..nv {
                        let hk = h % nk.max(1);
                        let beta = sigmoid(s.beta_alpha[h]);
                        let gate = softplus(s.beta_alpha[nv + h] + lw.ssm_dt_bias[h]) * lw.ssm_a[h];
                        let decay = gate.exp();
                        delta_net_head_step(
                            &mut st[h * state_stride..(h + 1) * state_stride],
                            &q_all[hk * sv..(hk + 1) * sv],
                            &k_all[hk * sv..(hk + 1) * sv],
                            &v_all[h * hv_dim..(h + 1) * hv_dim],
                            decay,
                            beta,
                            gdn_scale,
                            &mut s.delta_tmp[..hv_dim],
                            &mut s.ssm_out_buf[h * hv_dim..(h + 1) * hv_dim],
                        );
                    }

                    let z_slice = &s.qkv_z[qkv_dim..qkv_dim + z_dim];
                    for h in 0..nv {
                        let out_h = &mut s.ssm_out_buf[h * hv_dim..(h + 1) * hv_dim];
                        s.norm_tmp[..hv_dim].copy_from_slice(out_h);
                        rmsnorm(&s.norm_tmp[..hv_dim], &lw.ssm_norm, eps, out_h);
                        let zh = &z_slice[h * hv_dim..(h + 1) * hv_dim];
                        for i in 0..hv_dim {
                            out_h[i] *= crate::tensor::silu(zh[i]);
                        }
                    }

                    matvec_quant(lw.ssm_out.gtype, &lw.ssm_out.bytes, &s.ssm_out_buf[..z_dim], &mut s.proj, d, z_dim, self.threads)?;
                    add_inplace(&mut x, &s.proj);

                    rmsnorm(&x, &lw.post_attn_norm, eps, &mut s.xb);
                    matvec_quant(lw.w_gate.gtype, &lw.w_gate.bytes, &s.xb, &mut s.hb1, ff, d, self.threads)?;
                    matvec_quant(lw.w_up.gtype, &lw.w_up.bytes, &s.xb, &mut s.hb2, ff, d, self.threads)?;
                    swiglu_into(&s.hb1, &s.hb2, &mut s.h_act);
                    matvec_quant(lw.w_down.gtype, &lw.w_down.bytes, &s.h_act, &mut s.proj, d, ff, self.threads)?;
                    add_inplace(&mut x, &s.proj);
                }
            }
        }

        if compute_logits {
            rmsnorm(&x, &self.output_norm, eps, &mut s.xb);
            let vocab_threads = if self.cfg.vocab_size >= 32768 {
                self.threads.max(2).min(4)
            } else {
                self.threads
            };
            let head_proj = self.output_proj.as_ref().unwrap_or(&self.tok_embeddings);
            matvec_quant(
                head_proj.gtype,
                &head_proj.bytes,
                &s.xb,
                &mut s.logits,
                self.cfg.vocab_size,
                d,
                vocab_threads,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn causal_gqa_step(
        kv: &mut KvCacheStorage,
        layer: usize,
        pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        hd: usize,
        kv_dim: usize,
        kv_mul: usize,
        q: &[f32],
        k_in: &[f32],
        v_in: &[f32],
        scores: &mut [f32],
        att_out: &mut [f32],
    ) {
        att_out.fill(0.0);
        let scale = 1.0 / (hd as f32).sqrt();
        match kv {
            KvCacheStorage::Q8_0 { k, v, head_bytes } => {
                let hb = *head_bytes;
                let row_b = n_kv_heads * hb;
                let off = pos * row_b;
                quantize_q8_0_into(&k_in[..kv_dim], &mut k[layer][off..off + row_b]);
                quantize_q8_0_into(&v_in[..kv_dim], &mut v[layer][off..off + row_b]);
                for h in 0..n_heads {
                    let qh = &q[h * hd..(h + 1) * hd];
                    let kvh = h / kv_mul;
                    for t in 0..=pos {
                        let ko = t * row_b + kvh * hb;
                        scores[t] = vec_dot_q8_0_f32(&k[layer][ko..ko + hb], qh) * scale;
                    }
                    softmax_inplace(&mut scores[..=pos]);
                    let out_h = &mut att_out[h * hd..(h + 1) * hd];
                    for t in 0..=pos {
                        let vo = t * row_b + kvh * hb;
                        accum_weighted_q8_0(scores[t], &v[layer][vo..vo + hb], out_h);
                    }
                }
            }
            KvCacheStorage::F32 { k, v } => {
                let kc_off = pos * kv_dim;
                k[layer][kc_off..kc_off + kv_dim].copy_from_slice(&k_in[..kv_dim]);
                v[layer][kc_off..kc_off + kv_dim].copy_from_slice(&v_in[..kv_dim]);
                for h in 0..n_heads {
                    let qh = &q[h * hd..(h + 1) * hd];
                    let kvh = h / kv_mul;
                    for t in 0..=pos {
                        let ko = t * kv_dim + kvh * hd;
                        let kh = &k[layer][ko..ko + hd];
                        let mut dot = 0.0f32;
                        for i in 0..hd {
                            dot += qh[i] * kh[i];
                        }
                        scores[t] = dot * scale;
                    }
                    softmax_inplace(&mut scores[..=pos]);
                    let out_h = &mut att_out[h * hd..(h + 1) * hd];
                    for t in 0..=pos {
                        let a = scores[t];
                        let vo = t * kv_dim + kvh * hd;
                        let vh = &v[layer][vo..vo + hd];
                        for i in 0..hd {
                            out_h[i] += a * vh[i];
                        }
                    }
                }
            }
        }
    }

    pub fn generate<F>(
        &mut self,
        tok: &BpeTokenizer,
        prompt: &str,
        cfg: &SamplingConfig,
        cancel: Option<&AtomicBool>,
        mut on_text: F,
    ) -> Result<(String, usize), String>
    where
        F: FnMut(&str),
    {
        self.clear_cache();
        let prompt_ids = tok.encode(prompt, tok.bos_id.is_some());
        if prompt_ids.is_empty() {
            return Err("Prompt produced zero tokens".into());
        }
        let max_ctx = self.cfg.max_seq_len;
        let keep_prompt = if prompt_ids.len() >= max_ctx {
            &prompt_ids[prompt_ids.len() - (max_ctx / 2)..]
        } else {
            &prompt_ids[..]
        };

        let last_p = keep_prompt.len() - 1;
        for (pos, &id) in keep_prompt.iter().enumerate() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok((String::new(), 0));
            }
            self.forward_step(id, pos, pos == last_p)?;
        }

        let mut sampler = Sampler::new(cfg.seed);
        let mut decoder = Utf8StreamDecoder::new();
        let mut all_ids = keep_prompt.to_vec();
        let mut generated_text = String::new();
        let mut gen_count = 0usize;
        let mut pos = keep_prompt.len();

        while gen_count < cfg.max_tokens && pos < max_ctx {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break;
            }
            let next_id = sampler.sample(&self.scratch.logits, &all_ids, cfg);
            if tok.stop_ids.contains(&next_id) {
                break;
            }
            all_ids.push(next_id);
            gen_count += 1;
            let piece = decoder.push_bytes(&tok.token_to_bytes(next_id));
            if !piece.is_empty() {
                on_text(&piece);
                generated_text.push_str(&piece);
            }
            if pos + 1 < max_ctx && gen_count < cfg.max_tokens {
                self.forward_step(next_id, pos, true)?;
            }
            pos += 1;
        }
        let tail = decoder.flush();
        if !tail.is_empty() {
            on_text(&tail);
            generated_text.push_str(&tail);
        }
        Ok((generated_text, gen_count))
    }
}
