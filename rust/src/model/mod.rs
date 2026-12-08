//! Native Model Manager, Registry (`model_registry.json`), Compatibility Scorer, and CLI subcommands.

pub mod discovery;
pub mod gguf;

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::compiler::{auto_optimize_hardware, compile_gguf_to_iyal, estimate_memory_mb, inspect_iyal, verify_iyal, IyalProfile};
use crate::hardware::detect_device;
use crate::inference::{NativeTransformer, SamplingConfig};
use crate::json::{json_obj, parse_json, JsonValue};
use crate::safety::{lint_template_safety, lint_text_safety, sha256_file_hex};
use crate::tensor::CpuFeatures;

use discovery::discover_all_models;
use gguf::parse_gguf;

#[derive(Debug, Clone)]
pub struct ModelRecord {
    pub id: String,
    pub name: String,
    pub source_path: String,
    pub format: String, // "gguf" | "iyal"
    pub architecture: String,
    pub quant_summary: String,
    pub file_bytes: u64,
    pub tensor_count: usize,
    pub context_length: u64,
    pub vocab_size: u64,
    pub license: String,
    pub est_ram_mb: f64,
    pub compatibility: String,
    pub compat_reason: String,
    pub optimized_profile: Option<JsonValue>,
}

impl ModelRecord {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("id", JsonValue::String(self.id.clone())),
            ("name", JsonValue::String(self.name.clone())),
            ("source_path", JsonValue::String(self.source_path.clone())),
            ("format", JsonValue::String(self.format.clone())),
            ("architecture", JsonValue::String(self.architecture.clone())),
            ("quant_summary", JsonValue::String(self.quant_summary.clone())),
            ("file_bytes", JsonValue::Number(self.file_bytes as f64)),
            ("tensor_count", JsonValue::Number(self.tensor_count as f64)),
            ("context_length", JsonValue::Number(self.context_length as f64)),
            ("vocab_size", JsonValue::Number(self.vocab_size as f64)),
            ("license", JsonValue::String(self.license.clone())),
            ("est_ram_mb", JsonValue::Number(self.est_ram_mb)),
            ("compatibility", JsonValue::String(self.compatibility.clone())),
            ("compat_reason", JsonValue::String(self.compat_reason.clone())),
            ("optimized_profile", self.optimized_profile.clone().unwrap_or(JsonValue::Null)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        let id = v.get("id")?.as_str()?.to_string();
        Some(Self {
            id,
            name: v.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            source_path: v.get("source_path").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            format: v.get("format").and_then(|x| x.as_str()).unwrap_or("gguf").to_string(),
            architecture: v.get("architecture").and_then(|x| x.as_str()).unwrap_or("unknown").to_string(),
            quant_summary: v.get("quant_summary").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            file_bytes: v.get("file_bytes").and_then(|x| x.as_f64()).unwrap_or(0.0) as u64,
            tensor_count: v.get("tensor_count").and_then(|x| x.as_f64()).unwrap_or(0.0) as usize,
            context_length: v.get("context_length").and_then(|x| x.as_f64()).unwrap_or(2048.0) as u64,
            vocab_size: v.get("vocab_size").and_then(|x| x.as_f64()).unwrap_or(0.0) as u64,
            license: v.get("license").and_then(|x| x.as_str()).unwrap_or("unspecified").to_string(),
            est_ram_mb: v.get("est_ram_mb").and_then(|x| x.as_f64()).unwrap_or(0.0),
            compatibility: v.get("compatibility").and_then(|x| x.as_str()).unwrap_or("compatible").to_string(),
            compat_reason: v.get("compat_reason").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            optimized_profile: v.get("optimized_profile").filter(|x| !matches!(x, JsonValue::Null)).cloned(),
        })
    }
}

pub struct ModelRegistry {
    pub path: PathBuf,
    pub models: Vec<ModelRecord>,
}

impl ModelRegistry {
    pub fn load(data_dir: &Path) -> Self {
        let path = data_dir.join("model_registry.json");
        let mut models = Vec::new();
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(v) = parse_json(&raw) {
                if let Some(arr) = v.get("models").and_then(|x| x.as_array()) {
                    for item in arr {
                        if let Some(rec) = ModelRecord::from_json(item) {
                            models.push(rec);
                        }
                    }
                }
            }
        }
        Self { path, models }
    }

    pub fn save(&self) -> Result<(), String> {
        if let Some(p) = self.path.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let root = json_obj([(
            "models",
            JsonValue::Array(self.models.iter().map(ModelRecord::to_json).collect()),
        )]);
        let tmp = PathBuf::from(format!("{}.tmp", self.path.display()));
        std::fs::write(&tmp, root.to_json_string()).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &self.path).map_err(|e| e.to_string())
    }

    pub fn resolve(&self, query: &str) -> Option<&ModelRecord> {
        let q = query.trim();
        self.models
            .iter()
            .find(|m| m.id == q || m.name == q || Path::new(&m.source_path) == Path::new(q))
    }

    pub fn upsert(&mut self, rec: ModelRecord) {
        self.models.retain(|m| m.id != rec.id && m.source_path != rec.source_path);
        self.models.push(rec);
    }
}

pub fn classify_ram_compatibility(est_ram_mb: f64, arch: &str) -> (String, String) {
    let dev = detect_device();
    let avail_mb = dev.available_ram_gb * 1024.0;
    let total_mb = dev.total_ram_gb * 1024.0;

    let arch_supported = ["llama", "qwen2", "qwen3", "qwen35"].contains(&arch);
    if !arch_supported {
        return (
            "unsupported".into(),
            format!("Architecture '{arch}' is not yet in supported native profiles."),
        );
    }
    let arch_note = if arch == "qwen35" {
        " GGUF/tokenizer/quant supported; native Gated DeltaNet runtime pending Phase 6b (use Ollama/llama-server for live generation)."
    } else {
        ""
    };

    if est_ram_mb <= avail_mb * 0.72 {
        (
            "optimal".into(),
            format!("Fits comfortably in current free RAM ({avail_mb:.0} MB free vs ~{est_ram_mb:.0} MB needed).{arch_note}"),
        )
    } else if est_ram_mb <= avail_mb * 1.15 {
        (
            "compatible".into(),
            format!("Compatible on this host ({avail_mb:.0} MB free vs ~{est_ram_mb:.0} MB needed).{arch_note}"),
        )
    } else if est_ram_mb <= total_mb * 0.78 {
        (
            "tight".into(),
            format!("Tight RAM fit: close heavy background apps before loading (~{est_ram_mb:.0} MB needed, {avail_mb:.0} MB free).{arch_note}"),
        )
    } else {
        (
            "heavy".into(),
            format!("Exceeds safe memory envelope (~{est_ram_mb:.0} MB needed vs {total_mb:.0} MB total RAM).{arch_note}"),
        )
    }
}

fn validate_model_path_arg(path: &Path) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!("Model file not found: {}", path.display()));
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if ext != "gguf" && ext != "iyal" {
        return Err(format!("Unsupported model extension '.{ext}' (expected .gguf or .iyal)"));
    }
    Ok(())
}

/// Comprehensive security & supply-chain audit for local GGUF / .iyal model binaries.
/// Checks binary structure, non-overlapping tensor bounds, architecture invariants,
/// chat_template/metadata SSTI & injection payloads, FNV-64 checksum (.iyal), and SHA-256 digest.
pub fn audit_model_security(path: &Path) -> Result<JsonValue, String> {
    use std::io::{Read, Seek, SeekFrom};

    validate_model_path_arg(path)?;
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let file_bytes = path.metadata().map_err(|e| e.to_string())?.len();
    let mut findings: Vec<JsonValue> = Vec::new();
    let mut checks_passed: Vec<JsonValue> = Vec::new();
    let mut checksum_fnv64 = String::new();
    let architecture: String;

    if ext == "iyal" {
        let info = inspect_iyal(path)?;
        let ver = verify_iyal(path)?;
        checksum_fnv64 = ver
            .get("checksum_fnv64")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        checks_passed.push(JsonValue::String("iyal_header_and_tensor_bounds".into()));
        checks_passed.push(JsonValue::String("iyal_fnv64_full_checksum".into()));

        architecture = info
            .header_json
            .get("architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        if !["llama", "qwen2", "qwen3", "qwen35"].contains(&architecture.as_str()) {
            findings.push(json_obj([
                ("rule", JsonValue::String("unsupported_architecture".into())),
                ("detail", JsonValue::String(format!("Untrusted/unsupported architecture '{architecture}'"))),
            ]));
        } else {
            checks_passed.push(JsonValue::String("architecture_allowlist".into()));
        }

        let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(info.vocab_json_offset)).map_err(|e| e.to_string())?;
        let mut vbuf = vec![0u8; info.vocab_json_len as usize];
        f.read_exact(&mut vbuf).map_err(|e| e.to_string())?;
        let vj = parse_json(&String::from_utf8_lossy(&vbuf))?;
        if let Some(ct) = vj.get("chat_template").and_then(|v| v.as_str()) {
            for fnd in lint_template_safety(ct).findings {
                findings.push(json_obj([
                    ("rule", JsonValue::String(fnd.rule.into())),
                    ("detail", JsonValue::String(fnd.detail)),
                ]));
            }
        }
        for field in ["model_name", "license"] {
            if let Some(val) = info.header_json.get(field).and_then(|v| v.as_str()) {
                for fnd in lint_text_safety(val).findings {
                    findings.push(json_obj([
                        ("rule", JsonValue::String(fnd.rule.into())),
                        ("detail", JsonValue::String(fnd.detail)),
                    ]));
                }
            }
        }
        checks_passed.push(JsonValue::String("template_and_metadata_safety".into()));
    } else {
        let gguf = parse_gguf(path, true)?;
        checks_passed.push(JsonValue::String("gguf_header_bounds_and_non_overlap".into()));
        architecture = gguf.architecture.clone();
        if !["llama", "qwen2", "qwen3", "qwen35"].contains(&architecture.as_str()) {
            findings.push(json_obj([
                ("rule", JsonValue::String("unsupported_architecture".into())),
                ("detail", JsonValue::String(format!("Untrusted/unsupported architecture '{architecture}'"))),
            ]));
        } else {
            checks_passed.push(JsonValue::String("architecture_allowlist".into()));
        }
        if let Some(ct) = gguf.meta_str("tokenizer.chat_template") {
            for fnd in lint_template_safety(ct).findings {
                findings.push(json_obj([
                    ("rule", JsonValue::String(fnd.rule.into())),
                    ("detail", JsonValue::String(fnd.detail)),
                ]));
            }
        }
        for key in ["general.name", "general.license", "general.description"] {
            if let Some(val) = gguf.meta_str(key) {
                for fnd in lint_text_safety(val).findings {
                    findings.push(json_obj([
                        ("rule", JsonValue::String(fnd.rule.into())),
                        ("detail", JsonValue::String(fnd.detail)),
                    ]));
                }
            }
        }
        checks_passed.push(JsonValue::String("template_and_metadata_safety".into()));
    }

    let sha256 = sha256_file_hex(path)?;
    checks_passed.push(JsonValue::String("sha256_file_digest".into()));

    let status = if findings.is_empty() { "clean" } else { "blocked" };
    Ok(json_obj([
        ("status", JsonValue::String(status.into())),
        ("format", JsonValue::String(ext)),
        ("architecture", JsonValue::String(architecture)),
        ("file_bytes", JsonValue::Number(file_bytes as f64)),
        ("sha256", JsonValue::String(sha256)),
        ("checksum_fnv64", JsonValue::String(checksum_fnv64)),
        ("checks_passed", JsonValue::Array(checks_passed)),
        ("findings", JsonValue::Array(findings)),
    ]))
}

pub fn inspect_path_record(path: &Path) -> Result<ModelRecord, String> {
    if !path.is_file() {
        return Err(format!("Model file not found: {}", path.display()));
    }
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
    let abs_str = std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .to_string();

    if ext == "iyal" {
        let info = inspect_iyal(path)?;
        let arch = info.header_json.get("architecture").and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
        let name = info.header_json.get("model_name").and_then(|v| v.as_str()).unwrap_or(&stem).to_string();
        let license = info.header_json.get("license").and_then(|v| v.as_str()).unwrap_or("unspecified").to_string();
        let tcnt = info.header_json.get("tensor_count").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let c = info.header_json.get("config");
        let ctx = c.and_then(|x| x.get("context_length")).and_then(|v| v.as_f64()).unwrap_or(2048.0) as u64;
        let vocab = c.and_then(|x| x.get("vocab_size")).and_then(|v| v.as_f64()).unwrap_or(0.0) as u64;
        let est_ram = info
            .header_json
            .get("memory_plan")
            .and_then(|m| m.get("estimated_total_ram_mb"))
            .and_then(|v| v.as_f64())
            .unwrap_or((info.file_size as f64) / (1024.0 * 1024.0) + 64.0);
        let (compat, reason) = classify_ram_compatibility(est_ram, &arch);
        return Ok(ModelRecord {
            id: stem,
            name,
            source_path: abs_str,
            format: "iyal".into(),
            architecture: arch,
            quant_summary: format!("{} (.iyal v{})", info.profile, info.version),
            file_bytes: info.file_size,
            tensor_count: tcnt,
            context_length: ctx,
            vocab_size: vocab,
            license,
            est_ram_mb: est_ram,
            compatibility: compat,
            compat_reason: reason,
            optimized_profile: info.header_json.get("execution_plan").cloned(),
        });
    }

    let gguf = parse_gguf(path, false)?;
    let (w_mb, kv_mb, act_mb) = estimate_memory_mb(&gguf, 2048);
    let est_ram = ((w_mb + kv_mb + act_mb) * 100.0).round() / 100.0;
    let q_parts: Vec<String> = gguf.type_histogram.iter().map(|(k, v)| format!("{k}:{v}")).collect();
    let vocab_size = match gguf.metadata.get("tokenizer.ggml.tokens") {
        Some(gguf::GgufMetaValue::StringArray(a)) => a.len() as u64,
        Some(gguf::GgufMetaValue::SkippedArray { len, .. }) => *len,
        _ => 0,
    };
    let (compat, reason) = classify_ram_compatibility(est_ram, &gguf.architecture);
    Ok(ModelRecord {
        id: stem,
        name: gguf.model_name.clone(),
        source_path: abs_str,
        format: "gguf".into(),
        architecture: gguf.architecture.clone(),
        quant_summary: q_parts.join(", "),
        file_bytes: gguf.file_size,
        tensor_count: gguf.tensors.len(),
        context_length: gguf.meta_u64("context_length").unwrap_or(2048),
        vocab_size,
        license: gguf.license,
        est_ram_mb: est_ram,
        compatibility: compat,
        compat_reason: reason,
        optimized_profile: None,
    })
}

fn resolve_model_path<'a>(reg: &'a ModelRegistry, arg: &'a str) -> Option<PathBuf> {
    let direct = Path::new(arg);
    if direct.is_file() {
        return Some(direct.to_path_buf());
    }
    if let Some(rec) = reg.resolve(arg) {
        let p = PathBuf::from(&rec.source_path);
        if p.is_file() {
            return Some(p);
        }
    }
    let in_models = Path::new("models").join(arg);
    if in_models.is_file() {
        return Some(in_models);
    }
    None
}

pub fn handle_model_cli(args: &[String], data_dir: &Path) -> i32 {
    let sub = args.first().map(String::as_str).unwrap_or("help");
    let mut reg = ModelRegistry::load(data_dir);

    match sub {
        "list" => {
            if reg.models.is_empty() {
                println!("No imported models in registry ({}).", reg.path.display());
                println!("Run `iyal model discover` or `iyal model import <path.gguf>` first.");
            } else {
                println!("=== IYAL Native Model Registry ({}) ===", reg.models.len());
                for m in &reg.models {
                    println!(
                        "- {:22} | {:4} | arch={:7} | {:.1} MB | ram~{:.0} MB [{}] | {}",
                        m.id,
                        m.format,
                        m.architecture,
                        (m.file_bytes as f64) / (1024.0 * 1024.0),
                        m.est_ram_mb,
                        m.compatibility,
                        m.source_path
                    );
                }
            }
            0
        }
        "discover" => {
            let extra: Vec<PathBuf> = args.iter().skip(1).map(PathBuf::from).collect();
            let found = discover_all_models(&extra);
            println!("=== Discovered Models ({}) ===", found.len());
            for d in found {
                println!(
                    "- {:32} | {:11} | {:7.1} MB | valid_gguf={:<5} | {} ({})",
                    d.display_name,
                    d.source,
                    (d.size_bytes as f64) / (1024.0 * 1024.0),
                    d.gguf_valid,
                    d.note,
                    d.path.display()
                );
            }
            0
        }
        "import" => {
            let Some(path_arg) = args.get(1) else {
                eprintln!("Usage: iyal model import <path.gguf|.iyal>");
                return 1;
            };
            match inspect_path_record(Path::new(path_arg)) {
                Ok(rec) => {
                    println!("Imported model '{}' ({}) -> arch={}, tensors={}, quant=[{}]", rec.id, rec.format, rec.architecture, rec.tensor_count, rec.quant_summary);
                    println!("Compatibility  : [{}] {}", rec.compatibility.to_uppercase(), rec.compat_reason);
                    println!("Original file  : {} (preserved untouched)", rec.source_path);
                    reg.upsert(rec);
                    if let Err(e) = reg.save() {
                        eprintln!("Failed to save registry: {e}");
                        return 1;
                    }
                    0
                }
                Err(e) => {
                    eprintln!("Import failed: {e}");
                    1
                }
            }
        }
        "inspect" | "info" => {
            let Some(target) = args.get(1) else {
                eprintln!("Usage: iyal model {sub} <model_or_path>");
                return 1;
            };
            let Some(p) = resolve_model_path(&reg, target) else {
                eprintln!("Model '{target}' not found in registry or filesystem.");
                return 1;
            };
            match inspect_path_record(&p) {
                Ok(rec) => {
                    println!("{}", rec.to_json().to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("Inspect error: {e}");
                    1
                }
            }
        }
        "optimize" => {
            let Some(target) = args.get(1) else {
                eprintln!("Usage: iyal model optimize <model_or_path> [--auto]");
                return 1;
            };
            let Some(p) = resolve_model_path(&reg, target) else {
                eprintln!("Model '{target}' not found.");
                return 1;
            };
            match parse_gguf(&p, false) {
                Ok(g) => {
                    let prof = auto_optimize_hardware(&g);
                    println!("=== IYAL Hardware Auto-Optimizer ===");
                    println!("CPU ISA Detected   : {}", prof.cpu_features);
                    println!("Selected Threads   : {} | Kernel: {:?}", prof.recommended_threads, prof.recommended_kernel);
                    println!("Selected Context   : {} | KV Cache: {}", prof.context_length, prof.kv_cache_type);
                    println!("Memory Estimate    : weights={:.1} MB + kv={:.1} MB + act={:.1} MB = {:.1} MB", prof.weight_mem_mb, prof.kv_mem_mb, prof.activation_mem_mb, prof.total_est_ram_mb);
                    for (t, lbl, ms) in &prof.thread_bench_ms {
                        println!("  Kernel bench     : {:14} ({} threads) -> {:.2} ms (12x512x1024 GEMV)", lbl, t, ms);
                    }
                    if let Some(mut rec) = inspect_path_record(&p).ok() {
                        rec.optimized_profile = Some(json_obj([
                            ("threads", JsonValue::Number(prof.recommended_threads as f64)),
                            ("kernel", JsonValue::String(format!("{:?}", prof.recommended_kernel))),
                            ("context_length", JsonValue::Number(prof.context_length as f64)),
                            ("kv_cache", JsonValue::String(prof.kv_cache_type.clone())),
                            ("est_total_ram_mb", JsonValue::Number(prof.total_est_ram_mb)),
                        ]));
                        reg.upsert(rec);
                        let _ = reg.save();
                    }
                    0
                }
                Err(e) => {
                    eprintln!("Optimize error: {e}");
                    1
                }
            }
        }
        "convert" => {
            let Some(target) = args.get(1) else {
                eprintln!("Usage: iyal model convert <model_or_gguf_path> [--output <path.iyal>] [--profile portable|optimized]");
                return 1;
            };
            let Some(src_path) = resolve_model_path(&reg, target) else {
                eprintln!("Source GGUF model '{target}' not found.");
                return 1;
            };
            let mut out_path = src_path.with_extension("iyal");
            let mut profile = IyalProfile::Optimized;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--output" | "-o" if i + 1 < args.len() => {
                        out_path = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--profile" if i + 1 < args.len() => {
                        profile = if args[i + 1] == "portable" { IyalProfile::Portable } else { IyalProfile::Optimized };
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            println!("Compiling '{}' -> '{}' (profile={})...", src_path.display(), out_path.display(), profile.as_str());
            match compile_gguf_to_iyal(&src_path, &out_path, profile, None) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    if let Ok(rec) = inspect_path_record(&out_path) {
                        reg.upsert(rec);
                        let _ = reg.save();
                    }
                    0
                }
                Err(e) => {
                    eprintln!("Conversion failed: {e}");
                    1
                }
            }
        }
        "verify" => {
            let Some(target) = args.get(1) else {
                eprintln!("Usage: iyal model verify <model_or_path>");
                return 1;
            };
            let Some(p) = resolve_model_path(&reg, target) else {
                eprintln!("Model '{target}' not found.");
                return 1;
            };
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            let res = if ext == "iyal" {
                verify_iyal(&p)
            } else {
                parse_gguf(&p, false).map(|g| {
                    json_obj([
                        ("status", JsonValue::String("verified".into())),
                        ("format", JsonValue::String("gguf".into())),
                        ("version", JsonValue::Number(g.version as f64)),
                        ("architecture", JsonValue::String(g.architecture)),
                        ("tensor_count", JsonValue::Number(g.tensors.len() as f64)),
                    ])
                })
            };
            match res {
                Ok(v) => {
                    println!("{}", v.to_json_string());
                    0
                }
                Err(e) => {
                    eprintln!("Verification FAILED: {e}");
                    1
                }
            }
        }
        "benchmark" => {
            let Some(target) = args.get(1) else {
                eprintln!("Usage: iyal model benchmark <model_or_path>");
                return 1;
            };
            let Some(p) = resolve_model_path(&reg, target) else {
                eprintln!("Model '{target}' not found.");
                return 1;
            };
            let t0 = Instant::now();
            let caps = CpuFeatures::detect();
            println!("CPU Features: {}", caps.summary());
            match NativeTransformer::load_from_path(&p, detect_device().logical_cores.clamp(1, 4), Some(512)) {
                Ok((mut model, tok)) => {
                    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let t_gen = Instant::now();
                    let samp = SamplingConfig { max_tokens: 16, ..Default::default() };
                    match model.generate(&tok, "Hello", &samp, None, |_| {}) {
                        Ok((txt, cnt)) => {
                            let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
                            let tps = (cnt as f64) / (gen_ms / 1000.0).max(1e-6);
                            println!("Native load={load_ms:.1} ms | generated {cnt} tokens in {gen_ms:.1} ms ({tps:.2} tok/s): {txt}");
                            0
                        }
                        Err(e) => {
                            eprintln!("Generation error: {e}");
                            1
                        }
                    }
                }
                Err(e) => {
                    let parse_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    println!("Inspect/load check finished in {parse_ms:.1} ms: {e}");
                    if let Ok(g) = parse_gguf(&p, false) {
                        let opt = auto_optimize_hardware(&g);
                        println!("Kernel scaling results: {:?}", opt.thread_bench_ms);
                    }
                    0
                }
            }
        }
        "scan" => {
            let Some(target) = args.get(1) else {
                eprintln!("Usage: iyal model scan <model_or_path>");
                return 1;
            };
            let Some(p) = resolve_model_path(&reg, target) else {
                eprintln!("Model '{target}' not found.");
                return 1;
            };
            match audit_model_security(&p) {
                Ok(rep) => {
                    println!("{}", rep.to_json_string());
                    if rep.get("status").and_then(|v| v.as_str()) == Some("clean") {
                        0
                    } else {
                        2
                    }
                }
                Err(e) => {
                    eprintln!("Security scan FAILED: {e}");
                    1
                }
            }
        }
        "remove" => {
            let Some(target) = args.get(1) else {
                eprintln!("Usage: iyal model remove <model_id_or_name>");
                return 1;
            };
            let before = reg.models.len();
            reg.models.retain(|m| m.id != *target && m.name != *target);
            if reg.models.len() == before {
                eprintln!("Model '{target}' not found in registry.");
                1
            } else {
                let _ = reg.save();
                println!("Removed '{target}' from registry (original file on disk was NOT deleted).");
                0
            }
        }
        _ => {
            println!("Usage: iyal model <list | discover | inspect <m> | import <path> | scan <m> | convert <m> [--output out.iyal] [--profile portable|optimized] | optimize <m> --auto | verify <m> | benchmark <m> | info <m> | remove <m>>");
            0
        }
    }
}
