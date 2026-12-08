//! Pure-Rust hardware-aware `.iyal` v1 Model Compiler, Optimizer, and Streaming Serializer.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::hardware::detect_device;
use crate::json::{json_obj, parse_json, JsonValue};
use crate::model::gguf::{align_up, parse_gguf, GgmlType, GgufMetaValue, GgufModelInfo, GgufTensorInfo};
use crate::tensor::{matvec_f32, CpuFeatures, KernelMode};

pub const IYAL_MAGIC: [u8; 4] = *b"IYAL";
pub const IYAL_VERSION: u32 = 1;
const MAX_IYAL_HEADER_BYTES: usize = 64 * 1024 * 1024;
const MAX_IYAL_VOCAB_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IyalProfile {
    Portable = 0,
    Optimized = 1,
}

impl IyalProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::Optimized => "optimized",
        }
    }
}

#[derive(Debug, Clone)]
pub struct OptimizationProfile {
    pub recommended_threads: usize,
    pub recommended_kernel: KernelMode,
    pub cpu_features: String,
    pub context_length: usize,
    pub kv_cache_type: String,
    pub weight_mem_mb: f64,
    pub kv_mem_mb: f64,
    pub activation_mem_mb: f64,
    pub total_est_ram_mb: f64,
    pub thread_bench_ms: Vec<(usize, &'static str, f64)>,
}

#[derive(Debug, Clone)]
pub struct IyalHeaderInfo {
    pub version: u32,
    pub profile: String,
    pub file_size: u64,
    pub tensor_data_offset: u64,
    pub header_json: JsonValue,
    pub vocab_json_offset: u64,
    pub vocab_json_len: u64,
    pub expected_checksum: u64,
}

#[inline]
fn fnv1a_update(mut h: u64, data: &[u8]) -> u64 {
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01B3);
    }
    h
}

pub fn estimate_memory_mb(gguf: &GgufModelInfo, ctx_len: usize) -> (f64, f64, f64) {
    let weight_mb = (gguf.total_tensor_bytes as f64) / (1024.0 * 1024.0);
    let n_layers = gguf.meta_u64("block_count").unwrap_or(24) as f64;
    let n_kv = gguf.meta_u64("attention.head_count_kv").unwrap_or(2) as f64;
    let head_dim = gguf
        .meta_u64("attention.key_length")
        .or_else(|| {
            let embd = gguf.meta_u64("embedding_length")?;
            let heads = gguf.meta_u64("attention.head_count")?;
            Some(embd / heads.max(1))
        })
        .unwrap_or(64) as f64;
    // 2 (K+V) * layers * ctx * n_kv * head_dim * 2 bytes (F16)
    let kv_bytes = 2.0 * n_layers * (ctx_len as f64) * n_kv * head_dim * 2.0;
    let kv_mb = kv_bytes / (1024.0 * 1024.0);
    let embd = gguf.meta_u64("embedding_length").unwrap_or(1024) as f64;
    let ff = gguf.meta_u64("feed_forward_length").unwrap_or((embd * 3.0) as u64) as f64;
    let act_mb = ((embd * 8.0 + ff * 3.0) * 4.0) / (1024.0 * 1024.0) + 16.0;
    (
        (weight_mb * 100.0).round() / 100.0,
        (kv_mb * 100.0).round() / 100.0,
        (act_mb * 100.0).round() / 100.0,
    )
}

/// Real CPU kernel + thread-count calibration (Scalar vs AVX2+FMA across 1, 2, 4 threads).
pub fn auto_optimize_hardware(gguf: &GgufModelInfo) -> OptimizationProfile {
    let dev = detect_device();
    let caps = CpuFeatures::detect();

    // Benchmark representative GEMV matrix (512 x 1024) on this exact CPU:
    let rows = 512usize;
    let cols = 1024usize;
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
    let mut out = vec![0.0f32; rows];

    let mut candidates: Vec<(usize, KernelMode, &'static str)> = vec![
        (1, KernelMode::Scalar, "scalar-1t"),
        (2, KernelMode::Scalar, "scalar-2t"),
    ];
    if caps.avx2 && caps.fma {
        candidates.push((1, KernelMode::Avx2Fma, "avx2-fma-1t"));
        candidates.push((2, KernelMode::Avx2Fma, "avx2-fma-2t"));
        if dev.logical_cores >= 4 {
            candidates.push((4, KernelMode::Avx2Fma, "avx2-fma-4t"));
        }
    } else if dev.logical_cores >= 4 {
        candidates.push((4, KernelMode::Scalar, "scalar-4t"));
    }

    let mut results = Vec::new();
    let mut best_ms = f64::MAX;
    let mut best_t = dev.physical_cores.max(1);
    let mut best_mode = if caps.avx2 && caps.fma { KernelMode::Avx2Fma } else { KernelMode::Scalar };

    // Warmup
    matvec_f32(&w, &x, &mut out, rows, cols, 1, best_mode);
    for (t, mode, label) in candidates {
        let t0 = Instant::now();
        for _ in 0..12 {
            matvec_f32(&w, &x, &mut out, rows, cols, t, mode);
        }
        let ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        results.push((t, label, ms));
        if ms < best_ms {
            best_ms = ms;
            best_t = t;
            best_mode = mode;
        }
    }

    // Quantized Q4_K kernel benchmark on native CPU
    let q4_row_bytes = (cols / 256) * 144;
    let mut q4_w = vec![0u8; rows * q4_row_bytes];
    for r in 0..rows {
        let off = r * q4_row_bytes;
        q4_w[off] = 0x00;
        q4_w[off + 1] = 0x3C; // f16 1.0
        q4_w[off + 4] = 1;
        q4_w[off + 16] = ((r & 7) as u8) | 0x10;
    }
    for (q_mode, q_label) in [
        (KernelMode::Scalar, "q4k-scalar-1t"),
        (KernelMode::Avx2Fma, "q4k-avx2-1t"),
    ] {
        if q_mode == KernelMode::Avx2Fma && !(caps.avx2 && caps.fma) {
            continue;
        }
        let t0 = Instant::now();
        for _ in 0..12 {
            let _ = crate::tensor::matvec_quant_with_mode(
                crate::model::gguf::GgmlType::Q4K,
                &q4_w,
                &x,
                &mut out,
                rows,
                cols,
                1,
                q_mode,
            );
        }
        let ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        results.push((1, q_label, ms));
    }
    if caps.avx2 && caps.fma && dev.logical_cores >= 2 {
        let v_rows = 4096usize;
        let mut q4_v = vec![0u8; v_rows * q4_row_bytes];
        for r in 0..v_rows {
            q4_v[r * q4_row_bytes + 1] = 0x3C;
        }
        let mut v_out = vec![0.0f32; v_rows];
        for (vt, vlabel) in [(1usize, "q4k-vocab4k-1t"), (dev.logical_cores.min(2), "q4k-vocab4k-2t")] {
            let t0 = Instant::now();
            let _ = crate::tensor::matvec_quant_with_mode(
                crate::model::gguf::GgmlType::Q4K,
                &q4_v,
                &x,
                &mut v_out,
                v_rows,
                cols,
                vt,
                KernelMode::Avx2Fma,
            );
            let ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
            results.push((vt, vlabel, ms));
        }
    }

    let train_ctx = gguf.meta_u64("context_length").unwrap_or(2048) as usize;
    let ctx_len = if dev.available_ram_gb < 1.5 {
        train_ctx.min(1024)
    } else if dev.total_ram_gb <= 8.5 {
        train_ctx.min(2048)
    } else {
        train_ctx.min(4096)
    };
    let (w_mb, kv_mb, act_mb) = estimate_memory_mb(gguf, ctx_len);
    let tot_mb = ((w_mb + kv_mb + act_mb) * 100.0).round() / 100.0;

    OptimizationProfile {
        recommended_threads: best_t,
        recommended_kernel: best_mode,
        cpu_features: caps.summary(),
        context_length: ctx_len,
        kv_cache_type: if dev.total_ram_gb <= 8.5 { "q8_0".into() } else { "f16".into() },
        weight_mem_mb: w_mb,
        kv_mem_mb: kv_mb,
        activation_mem_mb: act_mb,
        total_est_ram_mb: tot_mb,
        thread_bench_ms: results,
    }
}

pub fn compile_gguf_to_iyal(
    gguf_path: &Path,
    out_path: &Path,
    profile: IyalProfile,
    opt: Option<&OptimizationProfile>,
) -> Result<JsonValue, String> {
    let t0 = Instant::now();
    let gguf = parse_gguf(gguf_path, true)?;
    if let Some(ct) = gguf.meta_str("tokenizer.chat_template") {
        let audit = crate::safety::lint_template_safety(ct);
        if !audit.safe {
            return Err(format!(
                "Refusing to compile GGUF with unsafe chat_template: {}",
                audit.findings[0].detail
            ));
        }
    }
    let computed_opt;
    let opt_ref = match opt {
        Some(o) => o,
        None => {
            computed_opt = auto_optimize_hardware(&gguf);
            &computed_opt
        }
    };

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp_path = Path::new(&format!("{}.tmp", out_path.display())).to_path_buf();

    let n_layers = gguf.meta_u64("block_count").unwrap_or(0);
    let n_embd = gguf.meta_u64("embedding_length").unwrap_or(0);
    let n_heads = gguf.meta_u64("attention.head_count").unwrap_or(0);
    let n_kv_heads = gguf.meta_u64("attention.head_count_kv").unwrap_or(0);
    let head_dim = gguf
        .meta_u64("attention.key_length")
        .unwrap_or_else(|| if n_heads > 0 { n_embd / n_heads } else { 0 });
    let ff_len = gguf.meta_u64("feed_forward_length").unwrap_or(0);
    let ctx_max = gguf.meta_u64("context_length").unwrap_or(2048);
    let eps = gguf.meta_f64("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
    let rope_theta = gguf.meta_f64("rope.freq_base").unwrap_or(10000.0);
    let rope_dim = gguf.meta_u64("rope.dimension_count").unwrap_or(head_dim);
    let rope_sections = gguf
        .meta_i64_array("rope.dimension_sections")
        .unwrap_or(&[])
        .iter()
        .map(|&v| JsonValue::Number(v as f64))
        .collect::<Vec<_>>();
    let full_attention_interval = gguf.meta_u64("attention.full_attention_interval").unwrap_or(0);
    let nextn_predict_layers = gguf.meta_u64("nextn_predict_layers").unwrap_or(0);
    let recurrent_layers = gguf
        .meta_i64_array("attention.recurrent_layers")
        .unwrap_or(&[])
        .iter()
        .map(|&v| JsonValue::Number(v as f64))
        .collect::<Vec<_>>();
    let ssm_conv_kernel = gguf.meta_u64("ssm.conv_kernel").unwrap_or(0);
    let ssm_state_size = gguf.meta_u64("ssm.state_size").unwrap_or(0);
    let ssm_group_count = gguf.meta_u64("ssm.group_count").unwrap_or(0);
    let ssm_time_step_rank = gguf.meta_u64("ssm.time_step_rank").unwrap_or(0);
    let ssm_inner_size = gguf.meta_u64("ssm.inner_size").unwrap_or(0);

    let vocab_tokens = match gguf.metadata.get("tokenizer.ggml.tokens") {
        Some(GgufMetaValue::StringArray(v)) => v.iter().map(|s| JsonValue::String(s.clone())).collect(),
        _ => Vec::new(),
    };
    let merges = match gguf.metadata.get("tokenizer.ggml.merges") {
        Some(GgufMetaValue::StringArray(m)) => m.iter().map(|s| JsonValue::String(s.clone())).collect(),
        _ => Vec::new(),
    };
    let vocab_len = vocab_tokens.len();

    let vocab_json = json_obj([
        ("model", JsonValue::String(gguf.meta_str("tokenizer.ggml.model").unwrap_or("gpt2").into())),
        ("pre", JsonValue::String(gguf.meta_str("tokenizer.ggml.pre").unwrap_or("default").into())),
        ("bos_token_id", match gguf.metadata.get("tokenizer.ggml.bos_token_id").and_then(GgufMetaValue::as_u64) {
            Some(n) => JsonValue::Number(n as f64),
            None => JsonValue::Null,
        }),
        ("eos_token_id", JsonValue::Number(gguf.metadata.get("tokenizer.ggml.eos_token_id").and_then(GgufMetaValue::as_u64).unwrap_or(0) as f64)),
        ("chat_template", JsonValue::String(gguf.meta_str("tokenizer.chat_template").unwrap_or("").into())),
        ("tokens", JsonValue::Array(vocab_tokens)),
        ("merges", JsonValue::Array(merges)),
    ]);
    let vocab_bytes = vocab_json.to_json_string().into_bytes();

    // Repack/preserve sequential aligned 32-byte layout for fast zero-seek streaming:
    let mut tensor_entries = Vec::with_capacity(gguf.tensors.len());
    let mut new_offset: u64 = 0;
    let mut tensor_copy_plan: Vec<(&GgufTensorInfo, u64)> = Vec::with_capacity(gguf.tensors.len());
    for t in &gguf.tensors {
        let aligned_off = align_up(new_offset, 32)?;
        tensor_entries.push(json_obj([
            ("name", JsonValue::String(t.name.clone())),
            ("type", JsonValue::String(t.ggml_type.name().into())),
            ("type_id", JsonValue::Number((t.ggml_type as u32) as f64)),
            ("dims", JsonValue::Array(t.dims.iter().map(|&d| JsonValue::Number(d as f64)).collect())),
            ("offset", JsonValue::Number(aligned_off as f64)),
            ("byte_size", JsonValue::Number(t.byte_size as f64)),
        ]));
        tensor_copy_plan.push((t, aligned_off));
        new_offset = aligned_off + t.byte_size;
    }

    let quant_hist = JsonValue::Object(
        gguf.type_histogram
            .iter()
            .map(|(k, &v)| (k.clone(), JsonValue::Number(v as f64)))
            .collect::<BTreeMap<_, _>>(),
    );

    let header_json = json_obj([
        ("format", JsonValue::String("IYAL-MODEL-V1".into())),
        ("profile", JsonValue::String(profile.as_str().into())),
        ("architecture", JsonValue::String(gguf.architecture.clone())),
        ("model_name", JsonValue::String(gguf.model_name.clone())),
        ("original_source", JsonValue::String(gguf_path.to_string_lossy().into_owned())),
        ("license", JsonValue::String(gguf.license.clone())),
        ("config", json_obj([
            ("n_layers", JsonValue::Number(n_layers as f64)),
            ("n_embd", JsonValue::Number(n_embd as f64)),
            ("n_heads", JsonValue::Number(n_heads as f64)),
            ("n_kv_heads", JsonValue::Number(n_kv_heads as f64)),
            ("head_dim", JsonValue::Number(head_dim as f64)),
            ("feed_forward_length", JsonValue::Number(ff_len as f64)),
            ("context_length", JsonValue::Number(ctx_max as f64)),
            ("vocab_size", JsonValue::Number(vocab_len as f64)),
            ("rms_eps", JsonValue::Number(eps)),
            ("rope_theta", JsonValue::Number(rope_theta)),
            ("rope_dim", JsonValue::Number(rope_dim as f64)),
            ("rope_sections", JsonValue::Array(rope_sections)),
            ("full_attention_interval", JsonValue::Number(full_attention_interval as f64)),
            ("nextn_predict_layers", JsonValue::Number(nextn_predict_layers as f64)),
            ("recurrent_layers", JsonValue::Array(recurrent_layers)),
            ("ssm_conv_kernel", JsonValue::Number(ssm_conv_kernel as f64)),
            ("ssm_state_size", JsonValue::Number(ssm_state_size as f64)),
            ("ssm_group_count", JsonValue::Number(ssm_group_count as f64)),
            ("ssm_time_step_rank", JsonValue::Number(ssm_time_step_rank as f64)),
            ("ssm_inner_size", JsonValue::Number(ssm_inner_size as f64)),
        ])),
        ("execution_plan", json_obj([
            ("threads", JsonValue::Number(opt_ref.recommended_threads as f64)),
            ("kernel", JsonValue::String(match opt_ref.recommended_kernel {
                KernelMode::Avx2Fma => "avx2_fma",
                KernelMode::Scalar => "scalar",
            }.into())),
            ("context_length", JsonValue::Number(opt_ref.context_length as f64)),
            ("kv_cache", JsonValue::String(opt_ref.kv_cache_type.clone())),
        ])),
        ("memory_plan", json_obj([
            ("weights_mb", JsonValue::Number(opt_ref.weight_mem_mb)),
            ("kv_cache_mb", JsonValue::Number(opt_ref.kv_mem_mb)),
            ("activations_mb", JsonValue::Number(opt_ref.activation_mem_mb)),
            ("estimated_total_ram_mb", JsonValue::Number(opt_ref.total_est_ram_mb)),
        ])),
        ("hardware_compatibility", json_obj([
            ("cpu_features", JsonValue::String(opt_ref.cpu_features.clone())),
            ("portable", JsonValue::Bool(profile == IyalProfile::Portable)),
        ])),
        ("quantization", quant_hist),
        ("tensor_count", JsonValue::Number(gguf.tensors.len() as f64)),
        ("total_tensor_bytes", JsonValue::Number(new_offset as f64)),
        ("tensors", JsonValue::Array(tensor_entries)),
    ]);
    let header_bytes = header_json.to_json_string().into_bytes();

    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let result_write = (|| -> Result<u64, String> {
        let out_file = File::create(&tmp_path).map_err(|e| format!("Cannot create {}: {e}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(1024 * 1024, out_file);
        let mut src = BufReader::with_capacity(1024 * 1024, File::open(gguf_path).map_err(|e| e.to_string())?);

        let mut csum: u64 = 0xcbf2_9ce4_8422_2325;
        let mut write_hashed = |buf: &[u8]| -> Result<(), String> {
            csum = fnv1a_update(csum, buf);
            w.write_all(buf).map_err(|e| e.to_string())
        };

        write_hashed(&IYAL_MAGIC)?;
        write_hashed(&IYAL_VERSION.to_le_bytes())?;
        write_hashed(&(profile as u32).to_le_bytes())?;
        write_hashed(&created.to_le_bytes())?;
        write_hashed(&(header_bytes.len() as u32).to_le_bytes())?;
        write_hashed(&header_bytes)?;
        write_hashed(&(vocab_bytes.len() as u64).to_le_bytes())?;
        write_hashed(&vocab_bytes)?;

        let pre_data_pos = 4 + 4 + 4 + 8 + 4 + header_bytes.len() as u64 + 8 + vocab_bytes.len() as u64;
        let aligned_data_pos = align_up(pre_data_pos, 32)?;
        let pad = (aligned_data_pos - pre_data_pos) as usize;
        if pad > 0 {
            let z = vec![0u8; pad];
            write_hashed(&z)?;
        }

        // Stream tensor weights sequentially in 2 MB chunks (zero full-model RAM duplication).
        let mut copy_buf = vec![0u8; 2 * 1024 * 1024];
        let mut written_rel = 0u64;
        for (t, target_off) in tensor_copy_plan {
            if target_off > written_rel {
                let gap = target_off - written_rel;
                if gap > 4096 {
                    return Err(format!("Excessive tensor alignment gap ({gap} bytes)"));
                }
                let p = gap as usize;
                let z = vec![0u8; p];
                write_hashed(&z)?;
                written_rel = target_off;
            }
            src.seek(SeekFrom::Start(gguf.tensor_data_offset + t.offset))
                .map_err(|e| e.to_string())?;
            let mut rem = t.byte_size as usize;
            while rem > 0 {
                let take = rem.min(copy_buf.len());
                src.read_exact(&mut copy_buf[..take]).map_err(|e| e.to_string())?;
                write_hashed(&copy_buf[..take])?;
                rem -= take;
            }
            written_rel += t.byte_size;
        }
        w.write_all(&csum.to_le_bytes()).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
        Ok(csum)
    })();

    match result_write {
        Ok(csum) => {
            if out_path.exists() {
                let _ = std::fs::remove_file(out_path);
            }
            std::fs::rename(&tmp_path, out_path).map_err(|e| e.to_string())?;
            let out_bytes = out_path.metadata().map(|m| m.len()).unwrap_or(0);
            let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
            Ok(json_obj([
                ("status", JsonValue::String("ok".into())),
                ("output", JsonValue::String(out_path.to_string_lossy().into_owned())),
                ("profile", JsonValue::String(profile.as_str().into())),
                ("architecture", JsonValue::String(gguf.architecture)),
                ("tensor_count", JsonValue::Number(gguf.tensors.len() as f64)),
                ("size_bytes", JsonValue::Number(out_bytes as f64)),
                ("checksum_fnv64", JsonValue::String(format!("{csum:#018x}"))),
                ("elapsed_ms", JsonValue::Number(elapsed_ms)),
            ]))
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            Err(e)
        }
    }
}

pub fn inspect_iyal(path: &Path) -> Result<IyalHeaderInfo, String> {
    let mut f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let file_size = f.metadata().map_err(|e| e.to_string())?.len();
    if file_size < 40 {
        return Err("File too small for IYAL format".into());
    }
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if magic != IYAL_MAGIC {
        return Err("Invalid magic: expected IYAL".into());
    }
    let mut u4 = [0u8; 4];
    let mut u8b = [0u8; 8];
    f.read_exact(&mut u4).map_err(|e| e.to_string())?;
    let version = u32::from_le_bytes(u4);
    if version != IYAL_VERSION {
        return Err(format!("Unsupported IYAL version {version}"));
    }
    f.read_exact(&mut u4).map_err(|e| e.to_string())?;
    let profile = if u32::from_le_bytes(u4) == 1 { "optimized" } else { "portable" }.to_string();
    f.read_exact(&mut u8b).map_err(|e| e.to_string())?; // timestamp
    f.read_exact(&mut u4).map_err(|e| e.to_string())?;
    let hdr_len = u32::from_le_bytes(u4) as usize;
    if hdr_len == 0 || hdr_len > MAX_IYAL_HEADER_BYTES {
        return Err("IYAL header JSON size out of safe bounds".into());
    }
    let cur_pos = f.stream_position().map_err(|e| e.to_string())?;
    if cur_pos.checked_add(hdr_len as u64).is_none_or(|end| end > file_size) {
        return Err("IYAL header JSON exceeds file bounds".into());
    }
    let mut hdr_buf = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_buf).map_err(|e| e.to_string())?;
    let header_json = parse_json(&String::from_utf8_lossy(&hdr_buf))?;

    f.read_exact(&mut u8b).map_err(|e| e.to_string())?;
    let vocab_len = u64::from_le_bytes(u8b);
    if vocab_len > MAX_IYAL_VOCAB_BYTES {
        return Err(format!("IYAL vocab payload {vocab_len} exceeds 64 MB safety limit"));
    }
    let vocab_off = f.stream_position().map_err(|e| e.to_string())?;
    let pre_data = vocab_off.checked_add(vocab_len).ok_or("Vocab offset overflow")?;
    let tensor_data_offset = align_up(pre_data, 32)?;
    if tensor_data_offset.checked_add(8).is_none_or(|end| end > file_size) {
        return Err("IYAL tensor offset out of file bounds".into());
    }
    if let Some(arr) = header_json.get("tensors").and_then(|v| v.as_array()) {
        if arr.len() > 100_000 {
            return Err("IYAL tensor table exceeds safety limit".into());
        }
        let data_end_limit = file_size - 8;
        let mut spans: Vec<(u64, u64)> = Vec::with_capacity(arr.len());
        for item in arr {
            let off_f = item.get("offset").and_then(|v| v.as_f64()).unwrap_or(-1.0);
            let bsz_f = item.get("byte_size").and_then(|v| v.as_f64()).unwrap_or(-1.0);
            if !off_f.is_finite() || !bsz_f.is_finite() || off_f < 0.0 || bsz_f < 0.0 {
                return Err("IYAL contains negative or non-finite tensor offset/size".into());
            }
            let off = off_f as u64;
            let bsz = bsz_f as u64;
            let abs_start = tensor_data_offset.checked_add(off).ok_or("IYAL tensor start overflow")?;
            let abs_end = abs_start.checked_add(bsz).ok_or("IYAL tensor end overflow")?;
            if abs_end > data_end_limit {
                return Err("IYAL tensor bounds exceed checksummed payload region".into());
            }
            spans.push((abs_start, abs_end));
        }
        spans.sort_unstable();
        for win in spans.windows(2) {
            if win[1].0 < win[0].1 {
                return Err("Overlapping tensor regions detected in IYAL header".into());
            }
        }
    }
    f.seek(SeekFrom::Start(file_size - 8)).map_err(|e| e.to_string())?;
    f.read_exact(&mut u8b).map_err(|e| e.to_string())?;
    let expected_checksum = u64::from_le_bytes(u8b);

    Ok(IyalHeaderInfo {
        version,
        profile,
        file_size,
        tensor_data_offset,
        header_json,
        vocab_json_offset: vocab_off,
        vocab_json_len: vocab_len,
        expected_checksum,
    })
}

pub fn verify_iyal(path: &Path) -> Result<JsonValue, String> {
    let info = inspect_iyal(path)?;
    let mut f = BufReader::with_capacity(1024 * 1024, File::open(path).map_err(|e| e.to_string())?);
    let mut csum: u64 = 0xcbf2_9ce4_8422_2325;
    let mut buf = vec![0u8; 2 * 1024 * 1024];
    let mut rem = (info.file_size - 8) as usize;
    while rem > 0 {
        let take = rem.min(buf.len());
        f.read_exact(&mut buf[..take]).map_err(|e| e.to_string())?;
        csum = fnv1a_update(csum, &buf[..take]);
        rem -= take;
    }
    let valid = csum == info.expected_checksum;
    if !valid {
        return Err(format!(
            "Checksum mismatch: computed {csum:#018x}, expected {:#018x}",
            info.expected_checksum
        ));
    }
    let arch = info.header_json.get("architecture").and_then(|v| v.as_str()).unwrap_or("unknown");
    let tcnt = info.header_json.get("tensor_count").and_then(|v| v.as_f64()).unwrap_or(0.0);
    Ok(json_obj([
        ("status", JsonValue::String("verified".into())),
        ("architecture", JsonValue::String(arch.into())),
        ("profile", JsonValue::String(info.profile)),
        ("tensor_count", JsonValue::Number(tcnt)),
        ("checksum_fnv64", JsonValue::String(format!("{csum:#018x}"))),
    ]))
}

pub fn ggml_type_from_id(id: u32) -> GgmlType {
    GgmlType::from_u32(id)
}
