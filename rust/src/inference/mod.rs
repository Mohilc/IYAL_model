//! Pure-Rust Transformer Inference Engine (Llama/TinyStories/Qwen3 GQA + KV Cache + Sampler).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::compiler::{ggml_type_from_id, inspect_iyal};
use crate::json::parse_json;
use crate::model::gguf::{parse_gguf, GgmlType};
use crate::quantization::dequantize_row;
use crate::tensor::{add_inplace, apply_rope, matvec_quant, rmsnorm, softmax_inplace, swiglu_into};
use crate::tokenizer::{BpeTokenizer, Utf8StreamDecoder};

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

pub struct NativeTransformer {
    pub cfg: TransformerConfig,
    pub tok_embeddings: QuantTensor,
    pub output_norm: Vec<f32>,
    pub output_proj: QuantTensor,
    pub layers: Vec<TransformerLayerWeights>,
    pub k_cache: Vec<Vec<f32>>,
    pub v_cache: Vec<Vec<f32>>,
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
    pub fn from_synthetic(cfg: TransformerConfig, layers: Vec<TransformerLayerWeights>, tok_embeddings: QuantTensor, output_norm: Vec<f32>, output_proj: QuantTensor, threads: usize) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let k_cache = vec![vec![0.0f32; cfg.max_seq_len * kv_dim]; cfg.n_layers];
        let v_cache = vec![vec![0.0f32; cfg.max_seq_len * kv_dim]; cfg.n_layers];
        Self {
            cfg,
            tok_embeddings,
            output_norm,
            output_proj,
            layers,
            k_cache,
            v_cache,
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
        for name in names {
            if name.contains(".ssm_conv1d") || name.contains(".ssm_in") {
                has_ssm = true;
                break;
            }
        }
        if has_ssm || arch == "qwen35" {
            return Err(format!(
                "Architecture '{arch}' uses hybrid Gated DeltaNet recurrent state (ssm_conv1d/ssm_in) tensors; full native DeltaNet recurrence is pending parity verification in Phase 6b. Llama/TinyStories/Qwen2/Qwen3 dense transformer architectures execute natively."
            ));
        }
        if !["llama", "qwen2", "qwen3"].contains(&arch) {
            return Err(format!("Unsupported native architecture '{arch}'"));
        }
        Ok(())
    }

    fn build_from_tensor_map(
        cfg: TransformerConfig,
        mut f: File,
        tmap: HashMap<String, TensorSliceMeta>,
        threads: usize,
    ) -> Result<Self, String> {
        Self::validate_arch_and_tensors(&cfg.architecture, tmap.keys().map(String::as_str))?;

        let read_raw = |f: &mut File, name: &str| -> Result<(GgmlType, Vec<u64>, Vec<u8>), String> {
            let meta = tmap.get(name).ok_or_else(|| format!("Missing required tensor '{name}'"))?;
            let mut buf = vec![0u8; meta.byte_size as usize];
            f.seek(SeekFrom::Start(meta.abs_offset)).map_err(|e| e.to_string())?;
            f.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Ok((meta.gtype, meta.dims.clone(), buf))
        };

        let read_vec_f32 = |f: &mut File, name: &str, expected: usize| -> Result<Vec<f32>, String> {
            let (gt, _dims, bytes) = read_raw(f, name)?;
            dequantize_row(gt, &bytes, expected)
        };

        let read_quant = |f: &mut File, name: &str| -> Result<QuantTensor, String> {
            let (gtype, dims, bytes) = read_raw(f, name)?;
            let cols = *dims.first().unwrap_or(&1) as usize;
            let rows = *dims.get(1).unwrap_or(&1) as usize;
            Ok(QuantTensor { gtype, rows, cols, bytes })
        };

        let tok_embeddings = read_quant(&mut f, "token_embd.weight")?;
        let output_norm = read_vec_f32(&mut f, "output_norm.weight", cfg.n_embd)?;
        let output_proj = if tmap.contains_key("output.weight") {
            read_quant(&mut f, "output.weight")?
        } else {
            tok_embeddings.clone()
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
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
            layers.push(TransformerLayerWeights {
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
            });
        }

        Ok(Self::from_synthetic(cfg, layers, tok_embeddings, output_norm, output_proj, threads))
    }

    pub fn load_gguf(path: &Path, threads: usize, ctx_override: Option<usize>) -> Result<(Self, BpeTokenizer), String> {
        let gguf = parse_gguf(path, true)?;
        Self::validate_arch_and_tensors(&gguf.architecture, gguf.tensors.iter().map(|t| t.name.as_str()))?;
        let tok = BpeTokenizer::from_gguf(&gguf)?;
        let n_embd = gguf.meta_u64("embedding_length").unwrap_or(512) as usize;
        let n_heads = gguf.meta_u64("attention.head_count").unwrap_or(8) as usize;
        let n_kv_heads = gguf.meta_u64("attention.head_count_kv").unwrap_or(n_heads as u64) as usize;
        let head_dim = gguf
            .meta_u64("attention.key_length")
            .unwrap_or((n_embd / n_heads.max(1)) as u64) as usize;
        let n_layers = gguf.meta_u64("block_count").unwrap_or(1) as usize;
        let ff_dim = gguf.meta_u64("feed_forward_length").unwrap_or((n_embd * 3) as u64) as usize;
        let train_ctx = gguf.meta_u64("context_length").unwrap_or(2048) as usize;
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
                let tid = item.get("type_id").and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
                let off = item.get("offset").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
                let bsz = item.get("byte_size").and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
                let dims = item
                    .get("dims")
                    .and_then(|v| v.as_array())
                    .map(|d| d.iter().filter_map(|n| n.as_f64().map(|x| x as u64)).collect())
                    .unwrap_or_default();
                tmap.insert(
                    name,
                    TensorSliceMeta {
                        gtype: ggml_type_from_id(tid),
                        dims,
                        abs_offset: info.tensor_data_offset + off,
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
        let tok = BpeTokenizer::from_vocab_and_merges(vocab, merges, bos, eos);

        let c = info.header_json.get("config").ok_or("Missing IYAL config")?;
        let n_embd = c.get("n_embd").and_then(|v| v.as_f64()).unwrap_or(512.0) as usize;
        let n_heads = c.get("n_heads").and_then(|v| v.as_f64()).unwrap_or(8.0) as usize;
        let n_kv_heads = c.get("n_kv_heads").and_then(|v| v.as_f64()).unwrap_or(n_heads as f64) as usize;
        let n_layers = c.get("n_layers").and_then(|v| v.as_f64()).unwrap_or(1.0) as usize;
        let ff_dim = c.get("feed_forward_length").and_then(|v| v.as_f64()).unwrap_or((n_embd * 3) as f64) as usize;
        let train_ctx = c.get("context_length").and_then(|v| v.as_f64()).unwrap_or(2048.0) as usize;
        let cfg = TransformerConfig {
            architecture: arch,
            n_layers,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim: n_embd / n_heads.max(1),
            ff_dim,
            vocab_size: tok.vocab.len(),
            max_seq_len: ctx_override.unwrap_or(train_ctx).min(train_ctx),
            rms_eps: c.get("rms_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
            rope_theta: c.get("rope_theta").and_then(|v| v.as_f64()).unwrap_or(10000.0) as f32,
        };
        let model = Self::build_from_tensor_map(cfg, f, tmap, threads)?;
        Ok((model, tok))
    }

    pub fn clear_cache(&mut self) {
        for c in &mut self.k_cache {
            c.fill(0.0);
        }
        for c in &mut self.v_cache {
            c.fill(0.0);
        }
    }

    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, String> {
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

        let mut xb = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut att_out = vec![0.0f32; q_dim];
        let mut proj = vec![0.0f32; d];
        let mut hb1 = vec![0.0f32; ff];
        let mut hb2 = vec![0.0f32; ff];
        let mut h_act = vec![0.0f32; ff];
        let mut scores = vec![0.0f32; pos + 1];

        for l in 0..self.cfg.n_layers {
            let lw = &self.layers[l];
            rmsnorm(&x, &lw.attn_norm, self.cfg.rms_eps, &mut xb);

            matvec_quant(lw.wq.gtype, &lw.wq.bytes, &xb, &mut q, q_dim, d, self.threads)?;
            matvec_quant(lw.wk.gtype, &lw.wk.bytes, &xb, &mut k, kv_dim, d, self.threads)?;
            matvec_quant(lw.wv.gtype, &lw.wv.bytes, &xb, &mut v, kv_dim, d, self.threads)?;

            if let Some(qn) = &lw.q_norm {
                for h in 0..self.cfg.n_heads {
                    let s = &mut q[h * hd..(h + 1) * hd];
                    let tmp = s.to_vec();
                    rmsnorm(&tmp, qn, self.cfg.rms_eps, s);
                }
            }
            if let Some(kn) = &lw.k_norm {
                for h in 0..self.cfg.n_kv_heads {
                    let s = &mut k[h * hd..(h + 1) * hd];
                    let tmp = s.to_vec();
                    rmsnorm(&tmp, kn, self.cfg.rms_eps, s);
                }
            }

            apply_rope(&mut q, self.cfg.n_heads, hd, pos, self.cfg.rope_theta);
            apply_rope(&mut k, self.cfg.n_kv_heads, hd, pos, self.cfg.rope_theta);

            let kc_off = pos * kv_dim;
            self.k_cache[l][kc_off..kc_off + kv_dim].copy_from_slice(&k);
            self.v_cache[l][kc_off..kc_off + kv_dim].copy_from_slice(&v);

            att_out.fill(0.0);
            let scale = 1.0 / (hd as f32).sqrt();
            for h in 0..self.cfg.n_heads {
                let qh = &q[h * hd..(h + 1) * hd];
                let kvh = h / kv_mul;
                for t in 0..=pos {
                    let ko = t * kv_dim + kvh * hd;
                    let kh = &self.k_cache[l][ko..ko + hd];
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
                    let vh = &self.v_cache[l][vo..vo + hd];
                    for i in 0..hd {
                        out_h[i] += a * vh[i];
                    }
                }
            }

            matvec_quant(lw.wo.gtype, &lw.wo.bytes, &att_out, &mut proj, d, q_dim, self.threads)?;
            add_inplace(&mut x, &proj);

            rmsnorm(&x, &lw.ffn_norm, self.cfg.rms_eps, &mut xb);
            matvec_quant(lw.w_gate.gtype, &lw.w_gate.bytes, &xb, &mut hb1, ff, d, self.threads)?;
            matvec_quant(lw.w_up.gtype, &lw.w_up.bytes, &xb, &mut hb2, ff, d, self.threads)?;
            swiglu_into(&hb1, &hb2, &mut h_act);
            matvec_quant(lw.w_down.gtype, &lw.w_down.bytes, &h_act, &mut proj, d, ff, self.threads)?;
            add_inplace(&mut x, &proj);
        }

        rmsnorm(&x, &self.output_norm, self.cfg.rms_eps, &mut xb);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        matvec_quant(
            self.output_proj.gtype,
            &self.output_proj.bytes,
            &xb,
            &mut logits,
            self.cfg.vocab_size,
            d,
            self.threads,
        )?;
        Ok(logits)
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

        let mut logits = Vec::new();
        for (pos, &id) in keep_prompt.iter().enumerate() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok((String::new(), 0));
            }
            logits = self.forward_token(id, pos)?;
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
            let next_id = sampler.sample(&logits, &all_ids, cfg);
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
                logits = self.forward_token(next_id, pos)?;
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
