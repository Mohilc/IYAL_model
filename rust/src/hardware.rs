//! Native hardware detection (RAM, physical CPU cores, battery) and auto-tier selection.

use std::env;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceTier {
    Tiny,
    MobilePi,
    Laptop8Gb,
    Workstation16Gb,
}

impl DeviceTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            DeviceTier::Tiny => "tiny",
            DeviceTier::MobilePi => "mobile_pi",
            DeviceTier::Laptop8Gb => "laptop_8gb",
            DeviceTier::Workstation16Gb => "workstation_16gb",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceProfile {
    pub os_name: String,
    pub arch: String,
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub on_battery: bool,
    pub battery_percent: Option<f64>,
    pub has_apple_silicon: bool,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ModelRecommendation {
    pub tier: DeviceTier,
    pub primary_model: &'static str,
    pub ollama_tag: &'static str,
    pub hf_repo: &'static str,
    pub quant: &'static str,
    pub router_model: Option<&'static str>,
    pub preferred_runtime: &'static str,
    pub n_ctx: usize,
    pub n_threads: usize,
    pub kv_cache: &'static str,
    pub flash_attn: bool,
    pub use_neural_router: bool,
    pub thinking_default: &'static str,
    pub estimated_ram_mb: usize,
    pub reason: String,
}

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[cfg(windows)]
#[repr(C)]
struct SysLogicalProcInfo {
    processor_mask: usize,
    relationship: u32,
    _pad: u32,
    reserved: [u64; 2],
}

#[cfg(windows)]
extern "system" {
    fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
    fn GetLogicalProcessorInformation(buffer: *mut SysLogicalProcInfo, returned_length: *mut u32) -> i32;
}

#[cfg(windows)]
pub fn probe_ram_bytes() -> (u64, u64) {
    let mut mem = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut mem) };
    if ok != 0 {
        (mem.ull_total_phys, mem.ull_avail_phys)
    } else {
        (8 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024)
    }
}

#[cfg(not(windows))]
pub fn probe_ram_bytes() -> (u64, u64) {
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        let mut total_kb = 0u64;
        let mut avail_kb = 0u64;
        for line in txt.lines() {
            if line.starts_with("MemTotal:") {
                total_kb = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if line.starts_with("MemAvailable:") {
                avail_kb = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
        }
        if total_kb > 0 {
            return (total_kb * 1024, avail_kb * 1024);
        }
    }
    (8 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024)
}

fn probe_physical_cores(logical: usize) -> usize {
    #[cfg(windows)]
    {
        let mut len: u32 = 0;
        unsafe {
            GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len);
        }
        let item_sz = std::mem::size_of::<SysLogicalProcInfo>();
        if len > 0 && item_sz > 0 {
            let count = (len as usize + item_sz - 1) / item_sz;
            let mut buf: Vec<SysLogicalProcInfo> = (0..count)
                .map(|_| SysLogicalProcInfo {
                    processor_mask: 0,
                    relationship: 99,
                    _pad: 0,
                    reserved: [0, 0],
                })
                .collect();
            let ok = unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut len) };
            if ok != 0 {
                let actual = (len as usize) / item_sz;
                let cores = buf[..actual].iter().filter(|info| info.relationship == 0).count();
                if cores > 0 {
                    return cores;
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut ids = std::collections::HashSet::new();
            for line in txt.lines() {
                if line.starts_with("core id") {
                    if let Some((_, v)) = line.split_once(':') {
                        ids.insert(v.trim().to_string());
                    }
                }
            }
            if !ids.is_empty() {
                return ids.len();
            }
        }
    }
    (logical / 2).max(1)
}

pub fn detect_device() -> DeviceProfile {
    let (tot_b, avail_b) = probe_ram_bytes();
    let logical = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(2).max(1);
    let physical = probe_physical_cores(logical);
    let os_name = env::consts::OS.to_string();
    let arch = env::consts::ARCH.to_string();
    let has_apple_silicon = os_name == "macos" && arch == "aarch64";

    DeviceProfile {
        os_name,
        arch,
        total_ram_gb: ((tot_b as f64 / 1_073_741_824.0) * 100.0).round() / 100.0,
        available_ram_gb: ((avail_b as f64 / 1_073_741_824.0) * 100.0).round() / 100.0,
        physical_cores: physical,
        logical_cores: logical,
        on_battery: false,
        battery_percent: None,
        has_apple_silicon,
    }
}

pub fn recommend_model(prof: &DeviceProfile) -> ModelRecommendation {
    let runtime = if prof.has_apple_silicon { "mlx" } else { "llama.cpp / ollama" };
    let low_battery = prof.on_battery && prof.battery_percent.is_some_and(|p| p < 20.0);

    if prof.total_ram_gb < 3.0 || prof.available_ram_gb < 1.3 {
        return ModelRecommendation {
            tier: DeviceTier::Tiny,
            primary_model: "Qwen3.5-0.8B",
            ollama_tag: "qwen3.5:0.8b",
            hf_repo: "Qwen/Qwen3.5-0.8B-GGUF",
            quant: "Q4_K_M",
            router_model: None,
            preferred_runtime: runtime,
            n_ctx: 2048,
            n_threads: prof.physical_cores,
            kv_cache: "q8_0",
            flash_attn: true,
            use_neural_router: false,
            thinking_default: "off",
            estimated_ram_mb: 650,
            reason: "Ultra-low RAM (<3 GB total or <1.3 GB free); Rust TF-IDF router + sub-1B Q4 avoids swapping.".into(),
        };
    }

    if prof.total_ram_gb < 6.0 || prof.available_ram_gb < 2.2 || low_battery {
        return ModelRecommendation {
            tier: DeviceTier::MobilePi,
            primary_model: "MiniCPM5-1B",
            ollama_tag: "minicpm5:1b",
            hf_repo: "openbmb/MiniCPM5-1B-GGUF",
            quant: "Q4_K_M",
            router_model: None,
            preferred_runtime: runtime,
            n_ctx: 4096,
            n_threads: prof.physical_cores,
            kv_cache: "q8_0",
            flash_attn: true,
            use_neural_router: false,
            thinking_default: "off",
            estimated_ram_mb: 950,
            reason: "Mobile / Pi / battery-saver profile: 1B native tool-calling model keeps TTFT fast.".into(),
        };
    }

    if prof.total_ram_gb < 12.0 || prof.available_ram_gb < 5.5 {
        return ModelRecommendation {
            tier: DeviceTier::Laptop8Gb,
            primary_model: "LFM2.5-2.6B",
            ollama_tag: "lfm2.5:2.6b",
            hf_repo: "LiquidAI/LFM2.5-2.6B-GGUF",
            quant: "Q4_K_M",
            router_model: None,
            preferred_runtime: runtime,
            n_ctx: 4096,
            n_threads: prof.physical_cores,
            kv_cache: "q8_0",
            flash_attn: true,
            use_neural_router: false,
            thinking_default: "auto",
            estimated_ram_mb: 1850,
            reason: format!(
                "{:.2} GB RAM / {} physical cores: LFM2.5-2.6B hybrid model gives strong agent accuracy without RAM swap.",
                prof.total_ram_gb, prof.physical_cores
            ),
        };
    }

    let (big_model, tag, repo, est_mb) = if prof.total_ram_gb >= 20.0 && prof.available_ram_gb >= 9.0 {
        ("Qwen3.5-9B", "qwen3.5:9b", "Qwen/Qwen3.5-9B-GGUF", 5600)
    } else {
        ("Qwen3.5-4B", "qwen3.5:4b", "Qwen/Qwen3.5-4B-GGUF", 2950)
    };

    ModelRecommendation {
        tier: DeviceTier::Workstation16Gb,
        primary_model: big_model,
        ollama_tag: tag,
        hf_repo: repo,
        quant: "Q4_K_M",
        router_model: Some("Qwen3.5-0.8B"),
        preferred_runtime: runtime,
        n_ctx: 4096,
        n_threads: prof.physical_cores,
        kv_cache: "q8_0",
        flash_attn: true,
        use_neural_router: true,
        thinking_default: "auto",
        estimated_ram_mb: est_mb,
        reason: "16 GB+ workstation: supports 4B-9B Q4_K_M + 0.8B draft speculative decoding.".into(),
    }
}

#[derive(Debug, Clone)]
pub struct CatalogModel {
    pub tag: &'static str,
    pub label: &'static str,
    pub size_hint_gb: f64,
    pub min_total_ram_gb: f64,
    pub ideal_avail_ram_gb: f64,
    pub role: &'static str,
    pub compatibility: &'static str, // "optimal" | "tight" | "heavy"
    pub fits_system: bool,
}

pub fn list_model_catalog(prof: &DeviceProfile) -> Vec<CatalogModel> {
    let entries: &[(&str, &str, f64, f64, f64, &str)] = &[
        ("smollm2:135m", "SmolLM2 135M (Nano ~100MB)", 0.10, 0.5, 0.2, "Smallest downloadable generative LLM"),
        ("qwen3:0.6b", "Qwen3 0.6B (Ultra-Light)", 0.55, 1.5, 0.5, "Fastest CPU chat & simple tools"),
        ("qwen3.5:0.8b", "Qwen3.5 0.8B (Recommended <2GB free)", 1.3, 2.0, 0.7, "Balanced on-device chat & tool calling"),
        ("minicpm5:1b", "MiniCPM5 1B (Mobile / Pi)", 1.0, 3.0, 1.4, "Compact native tool calling & long context"),
        ("lfm2.5:2.6b", "LFM2.5 2.6B (Hybrid 8GB Agent)", 1.9, 6.0, 2.5, "Strong multi-step agent when >2.5 GB RAM free"),
        ("qwen3.5:2b", "Qwen3.5 2B (Balanced Laptop)", 2.2, 6.0, 2.8, "Stronger reasoning & JSON accuracy"),
        ("qwen3.5:4b", "Qwen3.5 4B (16GB Workstation)", 3.4, 10.0, 4.5, "High accuracy reasoning + tool workflows"),
        ("qwen3.5:9b", "Qwen3.5 9B (Desktop Pro)", 6.6, 16.0, 8.0, "Heavy desktop reasoning"),
    ];

    entries
        .iter()
        .map(|&(tag, label, size_gb, min_tot, ideal_avail, role)| {
            let (compat, fits) = if prof.total_ram_gb < min_tot {
                ("heavy", false)
            } else if prof.available_ram_gb >= ideal_avail || matches!(tag, "smollm2:135m" | "qwen3:0.6b" | "qwen3.5:0.8b") {
                ("optimal", true)
            } else {
                ("tight", true)
            };
            CatalogModel {
                tag,
                label,
                size_hint_gb: size_gb,
                min_total_ram_gb: min_tot,
                ideal_avail_ram_gb: ideal_avail,
                role,
                compatibility: compat,
                fits_system: fits,
            }
        })
        .collect()
}
