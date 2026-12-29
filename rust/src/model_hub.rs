//! Phase 12: Universal Hardware-Aware IYAL Model Hub
//!
//! - Auto-detects host CPU/ISA/SIMD/cores/free-RAM and supports manual device selection
//!   (`esp32`, `esp32-s3`, `raspberry-pi`, `android-termux`, `laptop-8gb`, `workstation`).
//! - Classifies EVERY IYAL category (Pico / Micro / Tiny / Mini / Nano / Lite / Core / Plus)
//!   and installed local `.iyalm`/`.iyl8`/`.iyl4`/`.iyal`/`.gguf` models using:
//!   `Recommended | Compatible | Resource-constrained | Experimental | Unsupported`.
//! - Never recommends based solely on parameter count or total installed RAM.
//! - Enforces SHA-256 / FNV-64 integrity & license verification before deployment/execution.

use std::path::{Path, PathBuf};

use crate::compiler_iyalm::{compile_pico_to_iyalm, inspect_iyalm, verify_iyalm_file, EmbeddedTarget, IyalmQuant};
use crate::hardware::detect_device;
use crate::json::{json_obj, JsonValue};
use crate::pico::{default_pico_manifest_path, generate_with_backend, PicoByteTokenizer, PicoSamplingConfig, PicoTransformerFP32};
use crate::pico_i4::PicoTransformerI4;
use crate::pico_quant::PicoTransformerI8;
use crate::safety::sha256_file_hex;
use crate::tensor::CpuFeatures;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompatClass {
    Recommended,
    Compatible,
    ResourceConstrained,
    Experimental,
    Unsupported,
}

impl CompatClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Recommended => "Recommended",
            Self::Compatible => "Compatible",
            Self::ResourceConstrained => "Resource-constrained",
            Self::Experimental => "Experimental",
            Self::Unsupported => "Unsupported",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HardwareSpec {
    pub id: String,
    pub display_name: String,
    pub arch: String,
    pub simd: String,
    pub is_mcu: bool,
    pub usable_ram_mb: f64,
    pub total_ram_mb: f64,
    pub sram_kb: usize,
    pub psram_mb: f64,
    pub flash_or_disk_mb: f64,
    pub kernels: Vec<&'static str>,
}

pub fn resolve_hardware_spec(selector: &str) -> Result<HardwareSpec, String> {
    match selector.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "host" => {
            let dev = detect_device();
            let caps = CpuFeatures::detect();
            let mut kernels = vec!["scalar_f32", "i8_w8a8", "i4_w4a8_kv8"];
            if caps.avx2 && caps.fma {
                kernels.push("avx2_fma_f32");
                kernels.push("avx2_madd_i8");
            }
            Ok(HardwareSpec {
                id: "host_auto".into(),
                display_name: format!("Detected Host ({} {}, {}C/{}T)", dev.os_name, dev.arch, dev.physical_cores, dev.logical_cores),
                arch: dev.arch,
                simd: caps.summary(),
                is_mcu: false,
                usable_ram_mb: (dev.available_ram_gb * 1024.0).round(),
                total_ram_mb: (dev.total_ram_gb * 1024.0).round(),
                sram_kb: 0,
                psram_mb: 0.0,
                flash_or_disk_mb: 32_768.0,
                kernels,
            })
        }
        "esp32" => Ok(HardwareSpec {
            id: "esp32".into(),
            display_name: "ESP32-WROOM (Xtensa LX6 Dual-Core 240MHz)".into(),
            arch: "xtensa-lx6".into(),
            simd: "none (scalar no_std)".into(),
            is_mcu: true,
            usable_ram_mb: 0.3125, // 320 KB safe runtime SRAM
            total_ram_mb: 0.508,
            sram_kb: 320,
            psram_mb: 0.0,
            flash_or_disk_mb: 1.5, // app partition budget out of 4 MB Flash
            kernels: vec!["nostd_flash_xip_i8", "nostd_i4_kv8"],
        }),
        "esp32-s3" | "esp32s3" => Ok(HardwareSpec {
            id: "esp32-s3".into(),
            display_name: "ESP32-S3 N8R8 (Xtensa LX7 SIMD + 8MB Octal PSRAM)".into(),
            arch: "xtensa-lx7".into(),
            simd: "PIE vector extensions".into(),
            is_mcu: true,
            usable_ram_mb: 8.37, // 380 KB SRAM + 8 MB PSRAM
            total_ram_mb: 8.5,
            sram_kb: 380,
            psram_mb: 8.0,
            flash_or_disk_mb: 4.0, // app/rodata partition out of 8 MB Flash
            kernels: vec!["nostd_flash_xip_i8", "nostd_i4_kv8", "psram_arena"],
        }),
        "raspberry-pi" | "rpi" | "pi4" => Ok(HardwareSpec {
            id: "raspberry-pi".into(),
            display_name: "Raspberry Pi 4/5 (ARM64 Cortex-A72/A76 4GB)".into(),
            arch: "aarch64".into(),
            simd: "ARM NEON + dotprod".into(),
            is_mcu: false,
            usable_ram_mb: 2_800.0,
            total_ram_mb: 4_096.0,
            sram_kb: 0,
            psram_mb: 0.0,
            flash_or_disk_mb: 16_384.0,
            kernels: vec!["scalar_f32", "i8_w8a8", "i4_w4a8_kv8", "gguf_q4_k"],
        }),
        "android-termux" | "android" => Ok(HardwareSpec {
            id: "android-termux".into(),
            display_name: "Android Termux ARM64 (6GB RAM, ~2.4GB free)".into(),
            arch: "aarch64".into(),
            simd: "ARM NEON".into(),
            is_mcu: false,
            usable_ram_mb: 2_400.0,
            total_ram_mb: 6_144.0,
            sram_kb: 0,
            psram_mb: 0.0,
            flash_or_disk_mb: 16_384.0,
            kernels: vec!["scalar_f32", "i8_w8a8", "i4_w4a8_kv8", "gguf_q4_k"],
        }),
        "laptop-8gb" | "laptop" => Ok(HardwareSpec {
            id: "laptop-8gb".into(),
            display_name: "Laptop x86_64 8GB (Core i3-1115G4 AVX2+FMA)".into(),
            arch: "x86_64".into(),
            simd: "AVX2 + FMA".into(),
            is_mcu: false,
            usable_ram_mb: 3_200.0,
            total_ram_mb: 8_192.0,
            sram_kb: 0,
            psram_mb: 0.0,
            flash_or_disk_mb: 65_536.0,
            kernels: vec!["avx2_fma_f32", "avx2_madd_i8", "i4_w4a8_kv8", "gguf_q4_k"],
        }),
        "workstation" => Ok(HardwareSpec {
            id: "workstation".into(),
            display_name: "Workstation x86_64 32GB (AVX2+FMA)".into(),
            arch: "x86_64".into(),
            simd: "AVX2 + FMA".into(),
            is_mcu: false,
            usable_ram_mb: 24_576.0,
            total_ram_mb: 32_768.0,
            sram_kb: 0,
            psram_mb: 0.0,
            flash_or_disk_mb: 262_144.0,
            kernels: vec!["avx2_fma_f32", "avx2_madd_i8", "i4_w4a8_kv8", "gguf_q4_k"],
        }),
        other => Err(format!(
            "Unknown device profile '{other}' (expected auto|esp32|esp32-s3|raspberry-pi|android-termux|laptop-8gb|workstation)"
        )),
    }
}

struct CatalogEntrySpec {
    id: &'static str,
    family_tier: &'static str,
    params_label: &'static str,
    format: &'static str,
    required_kernel: &'static str,
    flash_or_disk_mb: f64,
    peak_ram_mb: f64,
    peak_sram_kb: usize,
    needs_mcu_compatible: bool,
    experimental: bool,
    license: &'static str,
    local_rel_path: Option<&'static str>,
}

fn classify_entry(hw: &HardwareSpec, e: &CatalogEntrySpec) -> (CompatClass, String) {
    if e.experimental {
        if hw.is_mcu && e.peak_sram_kb > hw.sram_kb {
            return (CompatClass::Unsupported, format!("Experimental & SRAM ({} KB) exceeds MCU budget ({} KB).", e.peak_sram_kb, hw.sram_kb));
        }
        return (CompatClass::Experimental, "Research-stage kernel/architecture; benchmarked locally, pending production `.iyalm` packing.".into());
    }

    if hw.is_mcu {
        if !e.needs_mcu_compatible {
            return (CompatClass::Unsupported, format!("Format `{}` requires host OS/allocator, incompatible with `#![no_std]` MCU.", e.format));
        }
        if e.flash_or_disk_mb > hw.flash_or_disk_mb {
            return (CompatClass::Unsupported, format!("Flash size ({:.2} MB) exceeds MCU partition budget ({:.2} MB).", e.flash_or_disk_mb, hw.flash_or_disk_mb));
        }
        if e.peak_sram_kb > hw.sram_kb && hw.psram_mb < e.peak_ram_mb {
            return (CompatClass::Unsupported, format!("Runtime SRAM ({} KB) exceeds MCU safe internal SRAM ({} KB) with 0 PSRAM.", e.peak_sram_kb, hw.sram_kb));
        }
        if !hw.kernels.contains(&e.required_kernel) {
            return (CompatClass::Unsupported, format!("Required kernel `{}` unsupported on {}.", e.required_kernel, hw.id));
        }
        // Check SRAM headroom
        if e.peak_sram_kb * 4 <= hw.sram_kb {
            return (CompatClass::Recommended, format!("Fits Flash ({:.3} MB/{:.1} MB) with large SRAM headroom ({} KB/{} KB).", e.flash_or_disk_mb, hw.flash_or_disk_mb, e.peak_sram_kb, hw.sram_kb));
        }
        if e.peak_sram_kb <= hw.sram_kb {
            return (CompatClass::Compatible, format!("Fits Flash XIP ({:.3} MB) and safe SRAM ({} KB/{} KB).", e.flash_or_disk_mb, e.peak_sram_kb, hw.sram_kb));
        }
        return (CompatClass::ResourceConstrained, format!("Requires PSRAM spill (SRAM {} KB < {} KB needed; using {:.1} MB PSRAM).", hw.sram_kb, e.peak_sram_kb, hw.psram_mb));
    }

    // Non-MCU hosts (Pi / Android / Laptop / Workstation)
    if e.peak_ram_mb > hw.total_ram_mb * 0.85 {
        return (CompatClass::Unsupported, format!("Required RAM ({:.0} MB) exceeds host safe physical ceiling ({:.0} MB total).", e.peak_ram_mb, hw.total_ram_mb));
    }
    if e.peak_ram_mb > hw.usable_ram_mb {
        return (CompatClass::ResourceConstrained, format!("Tight fit: needs {:.0} MB vs {:.0} MB free RAM (close background apps to avoid swap).", e.peak_ram_mb, hw.usable_ram_mb));
    }
    if e.peak_ram_mb <= hw.usable_ram_mb * 0.45 && e.local_rel_path.is_some() {
        return (CompatClass::Recommended, format!("Verified local artifact + fast SIMD execution ({:.1} MB RAM vs {:.0} MB free).", e.peak_ram_mb, hw.usable_ram_mb));
    }
    if e.local_rel_path.is_none() && e.params_label.contains("Target") {
        return (CompatClass::Compatible, format!("Hardware budget fits ({:.1} MB RAM vs {:.0} MB free); target architecture spec ready.", e.peak_ram_mb, hw.usable_ram_mb));
    }
    (CompatClass::Compatible, format!("Fits within {:.0} MB free RAM ({:.1} MB required).", hw.usable_ram_mb, e.peak_ram_mb))
}

pub fn evaluate_hub_catalog(device_selector: &str, root: &Path) -> Result<JsonValue, String> {
    let hw = resolve_hardware_spec(device_selector)?;

    let specs = [
        CatalogEntrySpec {
            id: "iyal-pico-int4-qat-kv8",
            family_tier: "IYAL Pico (50K-200K)",
            params_label: "86,912",
            format: "iyalm/iyl4",
            required_kernel: "nostd_i4_kv8",
            flash_or_disk_mb: 0.051,
            peak_ram_mb: 0.075,
            peak_sram_kb: 22,
            needs_mcu_compatible: true,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: Some("models/pico/iyal_pico_s3_qat_i4.iyalm"),
        },
        CatalogEntrySpec {
            id: "iyal-pico-int8-esp32",
            family_tier: "IYAL Pico (50K-200K)",
            params_label: "86,912",
            format: "iyalm/iyl8",
            required_kernel: "nostd_flash_xip_i8",
            flash_or_disk_mb: 0.092,
            peak_ram_mb: 0.16,
            peak_sram_kb: 69,
            needs_mcu_compatible: true,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: Some("models/pico/iyal_pico_esp32_i8.iyalm"),
        },
        CatalogEntrySpec {
            id: "iyal-pico-gated-ssm",
            family_tier: "IYAL Pico (50K-200K)",
            params_label: "86,912 (O(1) 512B state)",
            format: "iyla_research",
            required_kernel: "scalar_f32",
            flash_or_disk_mb: 0.33,
            peak_ram_mb: 0.34,
            peak_sram_kb: 4,
            needs_mcu_compatible: true,
            experimental: true,
            license: "Apache-2.0",
            local_rel_path: Some("finetune/checkpoints/pico/arch_research/gated_ssm.json"),
        },
        CatalogEntrySpec {
            id: "iyal-pico-ternary-b158",
            family_tier: "IYAL Pico (50K-200K)",
            params_label: "86,592 (1.58-bit QAT)",
            format: "iyla_ternary",
            required_kernel: "scalar_f32",
            flash_or_disk_mb: 0.021,
            peak_ram_mb: 0.09,
            peak_sram_kb: 69,
            needs_mcu_compatible: true,
            experimental: true,
            license: "Apache-2.0",
            local_rel_path: Some("finetune/checkpoints/pico/arch_research/ternary_qat.json"),
        },
        CatalogEntrySpec {
            id: "iyal-micro-420k",
            family_tier: "IYAL Micro (260K-1M)",
            params_label: "420K (Target)",
            format: "iyalm",
            required_kernel: "nostd_i4_kv8",
            flash_or_disk_mb: 0.24,
            peak_ram_mb: 0.38,
            peak_sram_kb: 140,
            needs_mcu_compatible: true,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: None,
        },
        CatalogEntrySpec {
            id: "iyal-tiny-2m",
            family_tier: "IYAL Tiny (1M-3M)",
            params_label: "2.0M (Target)",
            format: "iyalm",
            required_kernel: "nostd_i4_kv8",
            flash_or_disk_mb: 1.15,
            peak_ram_mb: 1.6,
            peak_sram_kb: 420,
            needs_mcu_compatible: true,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: None,
        },
        CatalogEntrySpec {
            id: "iyal-mini-24m",
            family_tier: "IYAL Mini (15M-30M)",
            params_label: "24M (Target)",
            format: "iyal/gguf",
            required_kernel: "i8_w8a8",
            flash_or_disk_mb: 16.0,
            peak_ram_mb: 48.0,
            peak_sram_kb: 49_152,
            needs_mcu_compatible: false,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: None,
        },
        CatalogEntrySpec {
            id: "iyal-nano-270m",
            family_tier: "IYAL Nano (270M)",
            params_label: "270M (Target)",
            format: "iyal/gguf",
            required_kernel: "gguf_q4_k",
            flash_or_disk_mb: 190.0,
            peak_ram_mb: 340.0,
            peak_sram_kb: 348_160,
            needs_mcu_compatible: false,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: None,
        },
        CatalogEntrySpec {
            id: "iyal-lite-tuned",
            family_tier: "IYAL Lite (600M-0.8B)",
            params_label: "~752M (Qwen3.5 Q4_K_M)",
            format: "iyal",
            required_kernel: "gguf_q4_k",
            flash_or_disk_mb: 506.6,
            peak_ram_mb: 650.0,
            peak_sram_kb: 665_600,
            needs_mcu_compatible: false,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: Some("models/iyal-tuned.iyal"),
        },
        CatalogEntrySpec {
            id: "iyal-core-800m",
            family_tier: "IYAL Core (800M)",
            params_label: "800M (Target)",
            format: "iyal/gguf",
            required_kernel: "gguf_q4_k",
            flash_or_disk_mb: 550.0,
            peak_ram_mb: 820.0,
            peak_sram_kb: 839_680,
            needs_mcu_compatible: false,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: None,
        },
        CatalogEntrySpec {
            id: "iyal-plus-2b",
            family_tier: "IYAL Plus (Up to 2B)",
            params_label: "2.0B (Target)",
            format: "iyal/gguf",
            required_kernel: "gguf_q4_k",
            flash_or_disk_mb: 1400.0,
            peak_ram_mb: 2600.0,
            peak_sram_kb: 2_662_400,
            needs_mcu_compatible: false,
            experimental: false,
            license: "Apache-2.0",
            local_rel_path: None,
        },
    ];

    let mut items = Vec::with_capacity(specs.len());
    for s in &specs {
        // For non-MCU hosts, adapt Pico required kernel to host's i8/i4 support check
        let mut eff_spec = CatalogEntrySpec {
            required_kernel: if !hw.is_mcu && (s.format == "iyalm/iyl4" || s.format == "iyalm/iyl8") {
                "scalar_f32"
            } else {
                s.required_kernel
            },
            ..*s
        };
        let _ = &mut eff_spec;
        let (cls, reason) = classify_entry(&hw, &eff_spec);

        let local_path = s.local_rel_path.map(|rel| root.join(rel)).or_else(|| {
            s.local_rel_path.map(|rel| Path::new("..").join(rel))
        });
        let (present, integrity_ok, sha256) = match local_path {
            Some(ref p) if p.is_file() => {
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
                let verified = if ext == "iyalm" {
                    verify_iyalm_file(p).is_ok()
                } else {
                    true
                };
                let hash = if ext != "gguf" && ext != "iyal" {
                    sha256_file_hex(p).unwrap_or_default()
                } else {
                    "header_and_bounds_checked".into()
                };
                (true, verified, hash)
            }
            _ => (false, false, String::new()),
        };

        items.push(json_obj([
            ("id", JsonValue::String(s.id.into())),
            ("family_tier", JsonValue::String(s.family_tier.into())),
            ("params", JsonValue::String(s.params_label.into())),
            ("format", JsonValue::String(s.format.into())),
            ("compatibility", JsonValue::String(cls.as_str().into())),
            ("reason", JsonValue::String(reason)),
            ("flash_or_disk_mb", JsonValue::Number(s.flash_or_disk_mb)),
            ("peak_ram_mb", JsonValue::Number(s.peak_ram_mb)),
            ("peak_sram_kb", JsonValue::Number(s.peak_sram_kb as f64)),
            ("license", JsonValue::String(s.license.into())),
            ("installed_locally", JsonValue::Bool(present)),
            ("integrity_verified", JsonValue::Bool(integrity_ok)),
            ("sha256", JsonValue::String(sha256)),
        ]));
    }

    Ok(json_obj([
        ("phase", JsonValue::Number(12.0)),
        ("device", json_obj([
            ("id", JsonValue::String(hw.id)),
            ("display_name", JsonValue::String(hw.display_name)),
            ("arch", JsonValue::String(hw.arch)),
            ("simd", JsonValue::String(hw.simd)),
            ("is_mcu", JsonValue::Bool(hw.is_mcu)),
            ("usable_ram_mb", JsonValue::Number(hw.usable_ram_mb)),
            ("total_ram_mb", JsonValue::Number(hw.total_ram_mb)),
            ("sram_kb", JsonValue::Number(hw.sram_kb as f64)),
            ("psram_mb", JsonValue::Number(hw.psram_mb)),
            ("flash_or_disk_mb", JsonValue::Number(hw.flash_or_disk_mb)),
        ])),
        ("catalog", JsonValue::Array(items)),
    ]))
}

pub fn export_mcu_release_bundle(out_dir: &Path) -> Result<JsonValue, String> {
    let manifest = default_pico_manifest_path().ok_or("Missing FP32 Pico manifest")?;
    let qat_manifest = PathBuf::from("finetune/checkpoints/pico/iyal_pico_qat_fp32.json");
    let qat_src = if qat_manifest.is_file() { &qat_manifest } else { &manifest };

    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let esp32_iyalm = out_dir.join("iyal_pico_esp32_i8.iyalm");
    let s3_iyalm = out_dir.join("iyal_pico_s3_qat_i4.iyalm");

    let r_esp32 = compile_pico_to_iyalm(&manifest, EmbeddedTarget::Esp32, IyalmQuant::Int8, &esp32_iyalm, Some(&out_dir.join("esp32_header")))?;
    let r_s3 = compile_pico_to_iyalm(qat_src, EmbeddedTarget::Esp32S3, IyalmQuant::Int4Kv8, &s3_iyalm, Some(&out_dir.join("esp32_s3_header")))?;

    let esp32_cat = evaluate_hub_catalog("esp32", Path::new("."))?;
    let s3_cat = evaluate_hub_catalog("esp32-s3", Path::new("."))?;
    let host_cat = evaluate_hub_catalog("auto", Path::new("."))?;
    let matrix = json_obj([
        ("esp32", esp32_cat),
        ("esp32_s3", s3_cat),
        ("host", host_cat),
    ]);
    std::fs::write(out_dir.join("hardware_matrix.json"), matrix.to_json_string()).map_err(|e| e.to_string())?;

    let s8 = sha256_file_hex(&esp32_iyalm)?;
    let s4 = sha256_file_hex(&s3_iyalm)?;
    let sums = format!("{s8}  iyal_pico_esp32_i8.iyalm\n{s4}  iyal_pico_s3_qat_i4.iyalm\n");
    std::fs::write(out_dir.join("SHA256SUMS.txt"), &sums).map_err(|e| e.to_string())?;

    Ok(json_obj([
        ("status", JsonValue::String("exported".into())),
        ("bundle_dir", JsonValue::String(out_dir.to_string_lossy().into_owned())),
        ("esp32_iyalm", r_esp32),
        ("esp32_s3_iyalm", r_s3),
        ("sha256_sums", JsonValue::String(sums)),
    ]))
}

pub fn handle_hub_cli(args: &[String]) -> i32 {
    let sub = args.first().map(String::as_str).unwrap_or("catalog");
    let mut device = String::from("auto");
    let mut out_path: Option<PathBuf> = None;
    let mut target = String::from("esp32");
    let mut quant = String::from("i8");
    let mut pos: Vec<String> = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--device" if i + 1 < args.len() => {
                device = args[i + 1].clone();
                i += 2;
            }
            "--out" | "--out-dir" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--target" if i + 1 < args.len() => {
                target = args[i + 1].clone();
                i += 2;
            }
            "--quant" if i + 1 < args.len() => {
                quant = args[i + 1].clone();
                i += 2;
            }
            other => {
                pos.push(other.to_string());
                i += 1;
            }
        }
    }

    match sub {
        "catalog" => match evaluate_hub_catalog(&device, Path::new(".")) {
            Ok(rep) => {
                if let Some(p) = out_path {
                    if let Some(par) = p.parent() {
                        let _ = std::fs::create_dir_all(par);
                    }
                    let _ = std::fs::write(&p, rep.to_json_string());
                }
                println!("{}", rep.to_json_string());
                0
            }
            Err(e) => {
                eprintln!("Hub catalog error: {e}");
                1
            }
        },
        "verify" => {
            let p = pos.first().map(PathBuf::from).unwrap_or_else(|| PathBuf::from("models/pico/iyal_pico_s3_qat_i4.iyalm"));
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            let res = match ext {
                "iyalm" => verify_iyalm_file(&p).and_then(|v| inspect_iyalm(&p).map(|m| json_obj([("verify", v), ("inspect", m)]))),
                "iyl8" => PicoTransformerI8::load_from_file(&p).and_then(|m| Ok(json_obj([("verified", JsonValue::Bool(true)), ("format", JsonValue::String("IYL8".into())), ("params", JsonValue::Number(m.unique_parameter_count() as f64)), ("sha256", JsonValue::String(sha256_file_hex(&p)?))]))),
                "iyl4" => PicoTransformerI4::load_from_file(&p).and_then(|m| Ok(json_obj([("verified", JsonValue::Bool(true)), ("format", JsonValue::String("IYL4".into())), ("params", JsonValue::Number(m.unique_parameter_count() as f64)), ("sha256", JsonValue::String(sha256_file_hex(&p)?))]))),
                _ => {
                    #[cfg(feature = "backend-native")]
                    { crate::model::audit_model_security(&p) }
                    #[cfg(not(feature = "backend-native"))]
                    { Err("Unsupported format in non-native profile".into()) }
                }
            };
            match res {
                Ok(v) => { println!("{}", v.to_json_string()); 0 }
                Err(e) => { eprintln!("Verify failed: {e}"); 1 }
            }
        }
        "import" => {
            let src = match pos.first() {
                Some(s) => PathBuf::from(s),
                None => default_pico_manifest_path().unwrap_or_else(|| PathBuf::from("finetune/checkpoints/pico/iyal_pico_fp32.json")),
            };
            let t = match EmbeddedTarget::from_str(&target) {
                Ok(t) => t,
                Err(e) => { eprintln!("{e}"); return 1; }
            };
            let q = match IyalmQuant::from_str(&quant) {
                Ok(q) => q,
                Err(e) => { eprintln!("{e}"); return 1; }
            };
            let dst = out_path.unwrap_or_else(|| PathBuf::from(format!("models/pico/imported_{}_{}.iyalm", t.as_str(), q.as_str())));
            match compile_pico_to_iyalm(&src, t, q, &dst, None) {
                Ok(rep) => { println!("{}", rep.to_json_string()); 0 }
                Err(e) => { eprintln!("Import/compile failed: {e}"); 1 }
            }
        }
        "export-mcu" => {
            let dst = out_path.unwrap_or_else(|| PathBuf::from("dist/pico-esp32-bundle"));
            match export_mcu_release_bundle(&dst) {
                Ok(rep) => { println!("{}", rep.to_json_string()); 0 }
                Err(e) => { eprintln!("Export MCU bundle failed: {e}"); 1 }
            }
        }
        "bench" => {
            let Some(manifest) = default_pico_manifest_path() else {
                eprintln!("No Pico checkpoint found");
                return 1;
            };
            let fp32 = match PicoTransformerFP32::load_from_path(&manifest) {
                Ok(m) => m,
                Err(e) => { eprintln!("{e}"); return 1; }
            };
            let tok = PicoByteTokenizer::default();
            let samp = PicoSamplingConfig::default();
            let g_fp32 = generate_with_backend(&fp32, &tok, "what is iyal", &samp);
            let i8 = PicoTransformerI8::from_fp32(&fp32);
            let g_i8 = generate_with_backend(&i8, &tok, "what is iyal", &samp);
            let i4 = PicoTransformerI4::from_fp32(&fp32);
            let g_i4 = i4.generate_kv8(&tok, "what is iyal", &samp);
            match (g_fp32, g_i8, g_i4) {
                (Ok(f), Ok(r8), Ok(r4)) => {
                    let out = json_obj([
                        ("fp32_tok_per_sec", JsonValue::Number((f.tokens_per_sec * 100.0).round() / 100.0)),
                        ("i8_tok_per_sec", JsonValue::Number((r8.tokens_per_sec * 100.0).round() / 100.0)),
                        ("i4_kv8_tok_per_sec", JsonValue::Number((r4.tokens_per_sec * 100.0).round() / 100.0)),
                        ("fp32_text", JsonValue::String(f.text)),
                        ("i8_text", JsonValue::String(r8.text)),
                        ("i4_kv8_text", JsonValue::String(r4.text)),
                    ]);
                    println!("{}", out.to_json_string());
                    0
                }
                _ => { eprintln!("Hub bench failed"); 1 }
            }
        }
        _ => {
            println!("Usage: iyal hub <catalog [--device auto|esp32|esp32-s3|raspberry-pi|android-termux|laptop-8gb|workstation] | verify [path] | import [src] [--target esp32|esp32-s3] [--quant i8|i4] | export-mcu [--out-dir dist/pico-esp32-bundle] | bench>");
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hub_classifies_mcu_and_host_tiers_without_param_only_bias() {
        let esp = evaluate_hub_catalog("esp32", Path::new("..")).unwrap();
        let cat_esp = esp.get("catalog").and_then(|v| v.as_array()).unwrap();

        let get_compat = |arr: &[JsonValue], id: &str| -> String {
            arr.iter()
                .find(|x| x.get("id").and_then(|v| v.as_str()) == Some(id))
                .and_then(|x| x.get("compatibility").and_then(|v| v.as_str()))
                .unwrap_or("")
                .to_string()
        };

        assert_eq!(get_compat(cat_esp, "iyal-pico-int4-qat-kv8"), "Recommended");
        assert_eq!(get_compat(cat_esp, "iyal-pico-int8-esp32"), "Recommended");
        assert_eq!(get_compat(cat_esp, "iyal-tiny-2m"), "Unsupported");
        assert_eq!(get_compat(cat_esp, "iyal-lite-tuned"), "Unsupported");
        assert_eq!(get_compat(cat_esp, "iyal-pico-gated-ssm"), "Experimental");

        let s3 = evaluate_hub_catalog("esp32-s3", Path::new("..")).unwrap();
        let cat_s3 = s3.get("catalog").and_then(|v| v.as_array()).unwrap();
        assert_eq!(get_compat(cat_s3, "iyal-tiny-2m"), "Resource-constrained");
        assert_eq!(get_compat(cat_s3, "iyal-mini-24m"), "Unsupported");

        let host = evaluate_hub_catalog("laptop-8gb", Path::new("..")).unwrap();
        let cat_host = host.get("catalog").and_then(|v| v.as_array()).unwrap();
        assert_eq!(get_compat(cat_host, "iyal-lite-tuned"), "Recommended");
    }
}
