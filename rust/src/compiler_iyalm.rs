//! Phase 10: Universal Embedded Model Compiler (`.iyalm`)
//!
//! Pipeline:
//!   Input model (IYLP FP32) -> Architecture validation -> Hardware target profile
//!   -> Quantization (INT8 W8A8 or INT4 W4A8+KV8) -> Tensor packing -> Static memory planning
//!   -> Export `.iyalm` (metadata, tensor shapes, tokenizer config, quant info, provenance, SHA-256)
//!   -> Round-trip verification & live smoke inference -> Optional MCU deployment package.
//!
//! Note: File container wrapping is strictly for integrity, provenance, and zero-copy Flash mapping;
//! compute and memory savings arise solely from the quantized representations and memory plan.

use std::fmt::Write as _;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::json::{json_obj, parse_json, JsonValue};
use crate::pico::{
    generate_with_backend, PicoByteTokenizer, PicoConfig, PicoKvCache, PicoSamplingConfig,
    PicoScratch, PicoTransformerFP32,
};
use crate::pico_i4::{PicoKvCacheI8, PicoTransformerI4};
use crate::pico_quant::PicoTransformerI8;
use crate::safety::{sha256_file_hex, sha256_hex};

pub const IYLM_MAGIC: &[u8; 4] = b"IYLM";
pub const IYLM_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddedTarget {
    Esp32,
    Esp32S3,
    Desktop,
}

impl EmbeddedTarget {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "esp32" => Ok(Self::Esp32),
            "esp32-s3" | "esp32s3" | "s3" => Ok(Self::Esp32S3),
            "desktop" | "host" | "laptop" => Ok(Self::Desktop),
            other => Err(format!("Unsupported .iyalm target '{other}' (expected esp32 | esp32-s3 | desktop)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Esp32 => "esp32",
            Self::Esp32S3 => "esp32-s3",
            Self::Desktop => "desktop",
        }
    }

    pub fn profile(self) -> HardwareLimits {
        match self {
            Self::Esp32 => HardwareLimits {
                name: "ESP32 (Xtensa LX6 Dual-Core 240MHz, No PSRAM)",
                flash_partition_bytes: 1_572_864,
                safe_sram_bytes: 327_680,
                psram_bytes: 0,
                min_stack_guard_bytes: 8_192,
                flash_xip: true,
            },
            Self::Esp32S3 => HardwareLimits {
                name: "ESP32-S3 (Xtensa LX7 240MHz SIMD, 8MB PSRAM)",
                flash_partition_bytes: 4_194_304,
                safe_sram_bytes: 380_000,
                psram_bytes: 8_388_608,
                min_stack_guard_bytes: 12_288,
                flash_xip: true,
            },
            Self::Desktop => HardwareLimits {
                name: "Desktop / Mobile Host (x86_64 / ARM64)",
                flash_partition_bytes: 512_000_000,
                safe_sram_bytes: 1_073_741_824,
                psram_bytes: 0,
                min_stack_guard_bytes: 65_536,
                flash_xip: false,
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HardwareLimits {
    pub name: &'static str,
    pub flash_partition_bytes: usize,
    pub safe_sram_bytes: usize,
    pub psram_bytes: usize,
    pub min_stack_guard_bytes: usize,
    pub flash_xip: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IyalmQuant {
    Int8,
    Int4Kv8,
}

impl IyalmQuant {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "i8" | "int8" | "w8a8" => Ok(Self::Int8),
            "i4" | "int4" | "w4a8" | "i4-kv8" => Ok(Self::Int4Kv8),
            other => Err(format!("Unsupported .iyalm quant '{other}' (expected i8 | i4)")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Int8 => "i8",
            Self::Int4Kv8 => "i4",
        }
    }
}

pub fn compile_pico_to_iyalm(
    manifest_path: &Path,
    target: EmbeddedTarget,
    quant: IyalmQuant,
    out_path: &Path,
    deploy_dir: Option<&Path>,
) -> Result<JsonValue, String> {
    let t0 = Instant::now();
    // 1. Input load & architecture validation
    let fp32 = PicoTransformerFP32::load_from_path(manifest_path)?;
    fp32.cfg.validate()?;
    let bin_path = manifest_path.with_extension("bin");
    let source_sha = if bin_path.is_file() {
        sha256_file_hex(&bin_path)?
    } else {
        sha256_file_hex(manifest_path)?
    };
    let limits = target.profile();

    // 2. Quantize & pack inner representation + compute static SRAM plan
    let (inner_payload, weights_bytes, kv_sram_bytes, quant_desc, scale_format) = match quant {
        IyalmQuant::Int8 => {
            let m = PicoTransformerI8::from_fp32(&fp32);
            (m.to_bytes(), m.weights_bytes(), PicoKvCache::new(&fp32.cfg).k.iter().map(|v| v.len() * 8).sum::<usize>(), "w8a8_sym_row_i8", "f32_per_row")
        }
        IyalmQuant::Int4Kv8 => {
            let m = PicoTransformerI4::from_fp32(&fp32);
            (m.to_bytes(), m.weights_bytes(), PicoKvCacheI8::new(&fp32.cfg).byte_size(), "w4a8_block32_kv8", "f16_per_32_block")
        }
    };

    let scratch_sram_bytes = {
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
    let total_runtime_sram = kv_sram_bytes + scratch_sram_bytes;
    let total_sram_with_stack = total_runtime_sram + limits.min_stack_guard_bytes;

    // Tensor metadata summary
    let tensor_table = build_pico_tensor_summary(&fp32.cfg, quant);

    let now_unix = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let est_total_flash = 4 + 4 + 4 + 2048 + 4 + inner_payload.len() + 64;
    if est_total_flash > limits.flash_partition_bytes {
        return Err(format!(
            "Target {} flash budget exceeded: compiled ~{} B > {} B",
            target.as_str(),
            est_total_flash,
            limits.flash_partition_bytes
        ));
    }
    if total_sram_with_stack > limits.safe_sram_bytes && limits.psram_bytes == 0 {
        return Err(format!(
            "Target {} SRAM budget exceeded: runtime+stack {} B > safe {} B",
            target.as_str(),
            total_sram_with_stack,
            limits.safe_sram_bytes
        ));
    }
    let sram_headroom = limits.safe_sram_bytes.saturating_sub(total_sram_with_stack);

    // Build self-describing metadata header
    let mut header = json_obj([
        ("format", JsonValue::String("IYAL-EMBEDDED-V1".into())),
        ("target_hardware", JsonValue::String(target.as_str().into())),
        ("target_name", JsonValue::String(limits.name.into())),
        ("architecture", json_obj([
            ("family", JsonValue::String("tiny_byte_transformer".into())),
            ("vocab_size", JsonValue::Number(fp32.cfg.vocab_size as f64)),
            ("d_model", JsonValue::Number(fp32.cfg.d_model as f64)),
            ("n_layers", JsonValue::Number(fp32.cfg.n_layers as f64)),
            ("n_heads", JsonValue::Number(fp32.cfg.n_heads as f64)),
            ("d_ff", JsonValue::Number(fp32.cfg.d_ff as f64)),
            ("ctx_len", JsonValue::Number(fp32.cfg.ctx_len as f64)),
            ("tie_embeddings", JsonValue::Bool(fp32.cfg.tie_embeddings)),
            ("norm_eps", JsonValue::Number(fp32.cfg.norm_eps as f64)),
            ("unique_params", JsonValue::Number(fp32.unique_parameter_count() as f64)),
        ])),
        ("tokenizer", json_obj([
            ("kind", JsonValue::String("byte_utf8".into())),
            ("vocab_size", JsonValue::Number(260.0)),
            ("pad_id", JsonValue::Number(0.0)),
            ("bos_id", JsonValue::Number(1.0)),
            ("eos_id", JsonValue::Number(2.0)),
            ("unk_id", JsonValue::Number(3.0)),
        ])),
        ("quantization", json_obj([
            ("scheme", JsonValue::String(quant_desc.into())),
            ("scale_format", JsonValue::String(scale_format.into())),
            ("inner_format", JsonValue::String(if quant == IyalmQuant::Int8 { "IYL8" } else { "IYL4" }.into())),
            ("packed_weights_bytes", JsonValue::Number(weights_bytes as f64)),
        ])),
        ("provenance", json_obj([
            ("source_manifest", JsonValue::String(manifest_path.to_string_lossy().into_owned())),
            ("source_weights_sha256", JsonValue::String(source_sha)),
            ("compiler", JsonValue::String("iyal-compiler-iyalm-v1".into())),
            ("compiled_unix_s", JsonValue::Number(now_unix as f64)),
            ("license", JsonValue::String("Apache-2.0".into())),
            ("honesty_note", JsonValue::String("File format ensures integrity and XIP layout; runtime savings derive from quantization and SRAM planning.".into())),
        ])),
        ("memory_requirements", json_obj([
            ("flash_xip", JsonValue::Bool(limits.flash_xip)),
            ("packed_payload_bytes", JsonValue::Number(inner_payload.len() as f64)),
            ("kv_cache_sram_bytes", JsonValue::Number(kv_sram_bytes as f64)),
            ("scratch_sram_bytes", JsonValue::Number(scratch_sram_bytes as f64)),
            ("total_runtime_sram_bytes", JsonValue::Number(total_runtime_sram as f64)),
            ("stack_guard_bytes", JsonValue::Number(limits.min_stack_guard_bytes as f64)),
            ("safe_sram_budget_bytes", JsonValue::Number(limits.safe_sram_bytes as f64)),
            ("sram_headroom_bytes", JsonValue::Number(sram_headroom as f64)),
            ("fits_target_limits", JsonValue::Bool(true)),
        ])),
        ("tensors", JsonValue::Array(tensor_table)),
    ]);

    let header_bytes = header.to_json_string().into_bytes();
    let mut bin = Vec::with_capacity(16 + header_bytes.len() + inner_payload.len() + 64);
    bin.extend_from_slice(IYLM_MAGIC);
    bin.extend_from_slice(&IYLM_VERSION.to_le_bytes());
    bin.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    bin.extend_from_slice(&header_bytes);
    bin.extend_from_slice(&(inner_payload.len() as u32).to_le_bytes());
    bin.extend_from_slice(&inner_payload);
    let container_sha = sha256_hex(&bin);
    bin.extend_from_slice(container_sha.as_bytes());

    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let tmp = Path::new(&format!("{}.tmp", out_path.display())).to_path_buf();
    std::fs::write(&tmp, &bin).map_err(|e| e.to_string())?;
    if out_path.exists() {
        let _ = std::fs::remove_file(out_path);
    }
    std::fs::rename(&tmp, out_path).map_err(|e| e.to_string())?;

    // 3. Immediate round-trip verification & live smoke inference
    let verify_rep = verify_iyalm_file(out_path)?;
    let _ = &mut header;

    if let Some(ddir) = deploy_dir {
        emit_mcu_deploy_bundle(out_path, &bin, &verify_rep, &container_sha, ddir)?;
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    Ok(json_obj([
        ("status", JsonValue::String("compiled_and_verified".into())),
        ("output", JsonValue::String(out_path.to_string_lossy().into_owned())),
        ("target", JsonValue::String(target.as_str().into())),
        ("quant", JsonValue::String(quant.as_str().into())),
        ("file_bytes", JsonValue::Number(bin.len() as f64)),
        ("kv_sram_bytes", JsonValue::Number(kv_sram_bytes as f64)),
        ("scratch_sram_bytes", JsonValue::Number(scratch_sram_bytes as f64)),
        ("sram_headroom_bytes", JsonValue::Number(sram_headroom as f64)),
        ("sha256", JsonValue::String(container_sha)),
        ("compile_ms", JsonValue::Number(elapsed_ms)),
        ("verification", verify_rep),
    ]))
}

pub fn inspect_iyalm(path: &Path) -> Result<JsonValue, String> {
    let raw = std::fs::read(path).map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    let (header, _payload, sha) = parse_iyalm_raw(&raw)?;
    Ok(json_obj([
        ("path", JsonValue::String(path.to_string_lossy().into_owned())),
        ("file_bytes", JsonValue::Number(raw.len() as f64)),
        ("sha256", JsonValue::String(sha)),
        ("metadata", header),
    ]))
}

pub fn verify_iyalm_file(path: &Path) -> Result<JsonValue, String> {
    let raw = std::fs::read(path).map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    let (header, payload, sha) = parse_iyalm_raw(&raw)?;
    let tok = PicoByteTokenizer::default();
    let samp = PicoSamplingConfig::default();

    let (params, weights_b, smoke_text, smoke_tool) = if payload.starts_with(b"IYL8") {
        let m = PicoTransformerI8::from_bytes(payload)?;
        let g1 = generate_with_backend(&m, &tok, "what is iyal", &samp)?;
        let g2 = generate_with_backend(&m, &tok, "fan on cheyyu", &samp)?;
        (m.unique_parameter_count(), m.weights_bytes(), g1.text, g2.text)
    } else if payload.starts_with(b"IYL4") {
        let m = PicoTransformerI4::from_bytes(payload)?;
        let g1 = m.generate_kv8(&tok, "what is iyal", &samp)?;
        let g2 = m.generate_kv8(&tok, "fan on cheyyu", &samp)?;
        (m.unique_parameter_count(), m.weights_bytes(), g1.text, g2.text)
    } else {
        return Err("Unknown inner payload magic inside .iyalm".into());
    };

    Ok(json_obj([
        ("verified", JsonValue::Bool(true)),
        ("sha256", JsonValue::String(sha)),
        ("target_hardware", JsonValue::String(header.get("target_hardware").and_then(|v| v.as_str()).unwrap_or("unknown").into())),
        ("params", JsonValue::Number(params as f64)),
        ("weights_bytes", JsonValue::Number(weights_b as f64)),
        ("file_bytes", JsonValue::Number(raw.len() as f64)),
        ("smoke_what_is_iyal", JsonValue::String(smoke_text)),
        ("smoke_fan_on", JsonValue::String(smoke_tool)),
    ]))
}

pub(crate) fn parse_iyalm_raw(raw: &[u8]) -> Result<(JsonValue, &[u8], String), String> {
    if raw.len() < 16 + 64 {
        return Err("IYLM binary too short".into());
    }
    if &raw[..4] != IYLM_MAGIC {
        return Err("Invalid IYLM magic header".into());
    }
    let body_end = raw.len() - 64;
    let expected_sha = std::str::from_utf8(&raw[body_end..]).map_err(|_| "Invalid IYLM SHA trailer")?;
    let actual_sha = sha256_hex(&raw[..body_end]);
    if actual_sha != expected_sha {
        return Err("IYLM SHA-256 verification failed (corrupt or tampered file)".into());
    }
    let body = &raw[..body_end];
    let ver = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
    if ver != IYLM_VERSION {
        return Err(format!("Unsupported IYLM version {ver}"));
    }
    let hdr_len = u32::from_le_bytes([body[8], body[9], body[10], body[11]]) as usize;
    if 12 + hdr_len + 4 > body.len() {
        return Err("Truncated IYLM metadata header".into());
    }
    let hdr_str = std::str::from_utf8(&body[12..12 + hdr_len]).map_err(|_| "Invalid UTF-8 metadata")?;
    let header = parse_json(hdr_str)?;
    let pay_off = 12 + hdr_len;
    let pay_len = u32::from_le_bytes([body[pay_off], body[pay_off + 1], body[pay_off + 2], body[pay_off + 3]]) as usize;
    let pay_start = pay_off + 4;
    if pay_start + pay_len != body.len() {
        return Err("Corrupt IYLM payload bounds".into());
    }
    Ok((header, &body[pay_start..pay_start + pay_len], actual_sha))
}

fn emit_mcu_deploy_bundle(
    iyalm_path: &Path,
    bin: &[u8],
    verify_rep: &JsonValue,
    sha: &str,
    dir: &Path,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let model_name = iyalm_path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    std::fs::write(dir.join(&model_name), bin).map_err(|e| e.to_string())?;

    // Emit C/C++ ESP-IDF / Arduino PROGMEM header
    let mut hdr = String::with_capacity(bin.len() * 6 + 512);
    let _ = writeln!(hdr, "// Auto-generated by iyal-compiler-iyalm-v1 (SHA-256: {sha})");
    let _ = writeln!(hdr, "#pragma once\n#include <stdint.h>\n#include <stddef.h>");
    let _ = writeln!(hdr, "static const size_t IYAL_PICO_MODEL_LEN = {};", bin.len());
    hdr.push_str("alignas(16) static const uint8_t IYAL_PICO_MODEL_BYTES[] = {\n  ");
    for (i, b) in bin.iter().enumerate() {
        let _ = write!(hdr, "0x{b:02X},");
        if (i + 1) % 16 == 0 {
            hdr.push_str("\n  ");
        }
    }
    hdr.push_str("\n};\n");
    std::fs::write(dir.join("iyal_pico_model.h"), &hdr).map_err(|e| e.to_string())?;

    // Emit Rust Flash-XIP include snippet
    let rs_embed = format!(
        "// Auto-generated by iyal-compiler-iyalm-v1 (SHA-256: {sha})\n\
         pub static IYAL_PICO_IYALM: &[u8] = include_bytes!(\"{model_name}\");\n"
    );
    std::fs::write(dir.join("iyal_pico_embed.rs"), rs_embed).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("compile_verify.json"), verify_rep.to_json_string()).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("SHA256SUMS.txt"), format!("{sha}  {model_name}\n")).map_err(|e| e.to_string())?;
    Ok(())
}

fn build_pico_tensor_summary(cfg: &PicoConfig, quant: IyalmQuant) -> Vec<JsonValue> {
    let dt = match quant { IyalmQuant::Int8 => "i8_sym_row", IyalmQuant::Int4Kv8 => "i4_blk32_f16" };
    let mut list = vec![
        json_obj([("name", JsonValue::String("tok_emb.weight".into())), ("shape", JsonValue::Array(vec![JsonValue::Number(cfg.vocab_size as f64), JsonValue::Number(cfg.d_model as f64)])), ("dtype", JsonValue::String(dt.into()))]),
        json_obj([("name", JsonValue::String("pos_emb.weight".into())), ("shape", JsonValue::Array(vec![JsonValue::Number(cfg.ctx_len as f64), JsonValue::Number(cfg.d_model as f64)])), ("dtype", JsonValue::String(dt.into()))]),
    ];
    for l in 0..cfg.n_layers {
        for suffix in ["wq", "wk", "wv", "wo"] {
            list.push(json_obj([
                ("name", JsonValue::String(format!("blocks.{l}.{suffix}.weight"))),
                ("shape", JsonValue::Array(vec![JsonValue::Number(cfg.d_model as f64), JsonValue::Number(cfg.d_model as f64)])),
                ("dtype", JsonValue::String(dt.into())),
            ]));
        }
        list.push(json_obj([
            ("name", JsonValue::String(format!("blocks.{l}.fc1.weight"))),
            ("shape", JsonValue::Array(vec![JsonValue::Number(cfg.d_ff as f64), JsonValue::Number(cfg.d_model as f64)])),
            ("dtype", JsonValue::String(dt.into())),
        ]));
        list.push(json_obj([
            ("name", JsonValue::String(format!("blocks.{l}.fc2.weight"))),
            ("shape", JsonValue::Array(vec![JsonValue::Number(cfg.d_model as f64), JsonValue::Number(cfg.d_ff as f64)])),
            ("dtype", JsonValue::String(dt.into())),
        ]));
    }
    list
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pico::default_pico_manifest_path;

    #[test]
    fn test_compile_pico_iyalm_esp32_and_tamper_rejection() {
        let Some(manifest) = default_pico_manifest_path() else {
            return;
        };
        let dir = std::env::temp_dir().join("iyal_test_iyalm");
        let _ = std::fs::remove_dir_all(&dir);
        let i8_out = dir.join("pico_esp32_i8.iyalm");
        let i4_out = dir.join("pico_esp32_i4.iyalm");

        let r8 = compile_pico_to_iyalm(&manifest, EmbeddedTarget::Esp32, IyalmQuant::Int8, &i8_out, None).unwrap();
        assert_eq!(r8.get("status").and_then(|v| v.as_str()), Some("compiled_and_verified"));
        assert!(r8.get("file_bytes").and_then(|v| v.as_f64()).unwrap() < 100_000.0);

        let r4 = compile_pico_to_iyalm(&manifest, EmbeddedTarget::Esp32S3, IyalmQuant::Int4Kv8, &i4_out, Some(&dir.join("pkg"))).unwrap();
        assert!(r4.get("file_bytes").and_then(|v| v.as_f64()).unwrap() < 60_000.0);
        assert!(dir.join("pkg/iyal_pico_model.h").is_file());
        assert!(dir.join("pkg/iyal_pico_embed.rs").is_file());

        // Tamper one metadata/payload byte -> SHA-256 verification must reject
        let mut raw = std::fs::read(&i8_out).unwrap();
        raw[20] ^= 0x5A;
        std::fs::write(&i8_out, &raw).unwrap();
        assert!(verify_iyalm_file(&i8_out).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
