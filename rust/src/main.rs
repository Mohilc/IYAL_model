//! Full pure-Rust CLI (`iyal-rs`) and comprehensive test suite for IYAL.

mod agent;
mod esp32;
mod evaluator;
mod hardware;
mod http;
mod json;
mod math;
mod memory;
mod prompts;
mod rag;
mod router;
mod safety;
mod schema;
#[cfg(feature = "trainer-cli")]
mod trainer;
mod umm;

pub fn build_profile_name() -> &'static str {
    if cfg!(feature = "profile-workstation") {
        "profile-workstation"
    } else if cfg!(feature = "profile-laptop") {
        "profile-laptop"
    } else if cfg!(feature = "profile-mobile") {
        "profile-mobile"
    } else if cfg!(feature = "profile-iot") {
        "profile-iot"
    } else {
        "custom"
    }
}

use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use agent::{run_benchmark, AgentEngine, BackendKind};
use hardware::{detect_device, recommend_model};
use prompts::SINGLE_CONTEXT_MASTER_PROMPT;
use router::HybridRouter;

fn default_weights_path() -> PathBuf {
    let p = PathBuf::from("models/iyal_router_model.json");
    if p.is_file() {
        p
    } else {
        PathBuf::from("../models/iyal_router_model.json")
    }
}

#[cfg(feature = "http-ui")]
fn default_web_html_path() -> PathBuf {
    let p = PathBuf::from("web/index.html");
    if p.is_file() {
        p
    } else {
        PathBuf::from("../web/index.html")
    }
}

fn cli_confirm(tool: &str, args: &json::JsonValue, reason: &str) -> bool {
    println!("\n[SAFETY CONFIRM] {reason} ({tool} {})", args.to_json_string());
    print!("Allow this action? [y/N]: ");
    let _ = io::stdout().flush();
    let mut line = String::new();
    if io::stdin().lock().read_line(&mut line).is_ok() {
        let low = line.trim().to_lowercase();
        return low == "y" || low == "yes";
    }
    false
}

fn resolve_auto_backend(recommended_tag: &str) -> (BackendKind, Option<String>) {
    if let Some((200, body)) = http::http_get_quick("http://127.0.0.1:11434/api/tags", 150) {
        if let Ok(v) = json::parse_json(&body) {
            if let Some(models) = v.get("models").and_then(|m| m.as_array()) {
                if !models.is_empty() {
                    let names: Vec<String> = models
                        .iter()
                        .filter_map(|m| m.get("name").and_then(|n| n.as_str()).map(str::to_string))
                        .collect();
                    let chosen = if names.iter().any(|n| n == recommended_tag) {
                        recommended_tag.to_string()
                    } else {
                        names[0].clone()
                    };
                    return (BackendKind::Ollama, Some(chosen));
                }
            }
        }
    }
    resolve_llama_server_only()
}

fn resolve_llama_server_only() -> (BackendKind, Option<String>) {
    if backend_compiled(BackendKind::LlamaServer) {
        if let Some((200, _)) = http::http_get_quick("http://127.0.0.1:8080/health", 150) {
            return (BackendKind::LlamaServer, None);
        }
    }
    (BackendKind::Mock, None)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut backend_arg = String::from("auto");
    let mut model_override: Option<String> = None;
    let mut data_dir = PathBuf::from(".edge_ai");
    let mut host = String::from("127.0.0.1");
    let mut port: u16 = 8765;
    let mut open_browser = false;
    let mut trace = false;
    let mut eval_enabled = true;
    let mut do_build = false;
    let mut target_profile = String::from("auto");
    let mut target_arch = String::from("native");
    let mut bundle_dir = PathBuf::from("dist");
    let mut out_path: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => {
                backend_arg = args[i + 1].clone();
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--data-dir" if i + 1 < args.len() => {
                data_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8765);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--target" if i + 1 < args.len() => {
                target_profile = args[i + 1].clone();
                i += 2;
            }
            "--arch" if i + 1 < args.len() => {
                target_arch = args[i + 1].clone();
                i += 2;
            }
            "--bundle-dir" if i + 1 < args.len() => {
                bundle_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--build" => {
                do_build = true;
                i += 1;
            }
            "--open" => {
                open_browser = true;
                i += 1;
            }
            "--trace" => {
                trace = true;
                i += 1;
            }
            "--no-eval" => {
                eval_enabled = false;
                i += 1;
            }
            "--eval" => {
                eval_enabled = true;
                i += 1;
            }
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    let cmd = positional.first().map(String::as_str).unwrap_or("hardware");
    let weights = default_weights_path();
    let explicit_kind = match backend_arg.as_str() {
        "ollama" => Some(BackendKind::Ollama),
        "llama_server" | "llamacpp" => Some(BackendKind::LlamaServer),
        _ => None,
    };
    if let Some(kind) = explicit_kind {
        if !backend_compiled(kind) {
            eprintln!(
                "error: backend `{backend_arg}` is not compiled into this build profile; choose another --backend or rebuild with its feature enabled."
            );
            std::process::exit(2);
        }
    }
    let (backend, auto_model) = match backend_arg.as_str() {
        "ollama" => (BackendKind::Ollama, None),
        "llama_server" | "llamacpp" => (BackendKind::LlamaServer, None),
        "symbolic" | "tiny" => (BackendKind::Symbolic, None),
        "mock" => (BackendKind::Mock, None),
        _ => {
            // Only probe live HTTP daemons for commands that run inference
            if matches!(cmd, "run" | "chat" | "ui") {
                let rec = recommend_model(&detect_device());
                resolve_auto_backend(rec.ollama_tag)
            } else {
                (BackendKind::Mock, None)
            }
        }
    };
    if model_override.is_none() {
        model_override = auto_model;
    }

    match cmd {
        "hardware" => {
            let prof = detect_device();
            let rec = recommend_model(&prof);
            println!("=== IYAL Rust Device Profile ===");
            println!("OS / Arch       : {} ({})", prof.os_name, prof.arch);
            println!("RAM (Avail/Tot) : {:.2} GB / {:.2} GB", prof.available_ram_gb, prof.total_ram_gb);
            println!("CPU Cores       : {} physical / {} logical", prof.physical_cores, prof.logical_cores);
            println!("=== Auto-Selected Tier ===");
            println!("Tier            : {}", rec.tier.as_str());
            println!("Primary Model   : {} ({}) -> Ollama `{}` | HF `{}`", rec.primary_model, rec.quant, rec.ollama_tag, rec.hf_repo);
            println!("Speed Flags     : n_ctx={}, n_threads={}, kv_cache={}, flash_attn={}", rec.n_ctx, rec.n_threads, rec.kv_cache, rec.flash_attn);
            println!("Why             : {}", rec.reason);
        }
        "setup" => {
            let rec = recommend_model(&detect_device());
            println!("Recommended tier : {} ({} {})", rec.tier.as_str(), rec.primary_model, rec.quant);
            println!("1) Ollama        : ollama pull {} && iyal-rs --backend ollama --model {} ui --open", rec.ollama_tag, rec.ollama_tag);
            println!("2) llama-server  : llama-server -hf {} -c {} -t {} -ctk {} -ctv {} -fa on --port 8080", rec.hf_repo, rec.n_ctx, rec.n_threads, rec.kv_cache, rec.kv_cache);
            println!("   Then launch   : iyal-rs --backend llama_server ui --open");
        }
        "prompt" => println!("{SINGLE_CONTEXT_MASTER_PROMPT}"),
        "ingest" => {
            let target = positional.get(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("README.md"));
            let mut eng = AgentEngine::new(backend, &weights, Some(&data_dir));
            let added = eng.rag.ingest_path(&target);
            println!("Ingested {} chunk(s) (total: {}).", added, eng.rag.chunks.len());
        }
        "run" => {
            let query = positional.get(1).map(String::as_str).unwrap_or("Hello! Who are you?");
            let mut eng = AgentEngine::new(backend, &weights, Some(&data_dir));
            eng.evaluator_config.enabled = eval_enabled;
            if let Some(m) = model_override {
                eng.model_name = m;
            }
            let mut cb = cli_confirm;
            let res = eng.run_with_confirm(query, "default", Some(&mut cb));
            let eval_tag = res.evaluation.as_ref().map(|e| {
                if !e.enabled {
                    "off".into()
                } else {
                    format!("{}/100 verified={} corr={}", e.overall_score, e.verified, e.correction_attempts)
                }
            }).unwrap_or_else(|| "none".into());
            println!(
                "[backend={} | profile={} | route={} | eval={} | umm={} (pruned={}, unpruned={}) | tools={} | ttft={:.1} ms | {:.1} ms | {:.2} tok/s]\n{}",
                eng.backend_name(),
                build_profile_name(),
                res.route.route.as_str(),
                eval_tag,
                res.umm_pressure,
                res.umm_pruned,
                res.umm_unpruned,
                res.tool_calls_made,
                res.ttft_ms,
                res.latency_ms,
                res.tokens_per_sec,
                res.final_answer
            );
            if trace {
                for s in res.steps {
                    println!("  step {}: tool={:?} result={:?}", s.step, s.tool, s.tool_result.map(|r| r.to_json_string()));
                }
                if let Some(ev) = res.evaluation {
                    println!("  eval: {}", ev.to_json().to_json_string());
                }
            }
        }
        "chat" => {
            let mut eng = AgentEngine::new(backend, &weights, Some(&data_dir));
            eng.evaluator_config.enabled = eval_enabled;
            if let Some(m) = model_override {
                eng.model_name = m;
            }
            println!("IYAL Rust chat [backend={} | model={} | tier={} | self_eval={}]", eng.backend_name(), eng.model_name, eng.recommendation.tier.as_str(), eng.evaluator_config.enabled);
            println!("Commands: /nodes /memory /online on|off /think on|off|auto /eval on|off /quit");
            let stdin = io::stdin();
            loop {
                print!("\nYou> ");
                let _ = io::stdout().flush();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).is_err() || line.is_empty() {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() { continue; }
                if trimmed == "/quit" { break; }
                if trimmed == "/nodes" {
                    println!("ESP32 room1: {}", eng.esp32.room_status_json("room1").to_json_string());
                    continue;
                }
                if trimmed == "/memory" {
                    println!("Saved facts: {:?}", eng.memory.facts);
                    continue;
                }
                if let Some(arg) = trimmed.strip_prefix("/online ") {
                    eng.set_online(arg.trim() == "on");
                    println!("Online search: {}", eng.allow_online);
                    continue;
                }
                if let Some(arg) = trimmed.strip_prefix("/think ") {
                    let m = arg.trim();
                    if ["on", "off", "auto"].contains(&m) {
                        eng.thinking_mode = m.to_string();
                        println!("Thinking mode: {m}");
                    }
                    continue;
                }
                if let Some(arg) = trimmed.strip_prefix("/eval ") {
                    eng.evaluator_config.enabled = arg.trim() == "on";
                    println!("Self-evaluation: {}", eng.evaluator_config.enabled);
                    continue;
                }
                let mut cb = cli_confirm;
                let res = eng.run_with_confirm(trimmed, "chat", Some(&mut cb));
                println!("IYAL> {} ({:.3} ms)", res.final_answer, res.latency_ms);
            }
        }
        #[cfg(feature = "trainer-cli")]
        "gen-data" => match trainer::generate_datasets(Path::new("finetune/data")) {
            Ok(stats) => println!("{}", stats.to_json_string()),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        },
        #[cfg(not(feature = "trainer-cli"))]
        "gen-data" | "train-router" => {
            eprintln!("Trainer commands are stripped in `{}` (rebuild with `--features profile-workstation`).", build_profile_name());
            std::process::exit(1);
        }
        #[cfg(feature = "trainer-cli")]
        "train-router" => match trainer::train_and_evaluate(
            Path::new("finetune/data"),
            Path::new("models/iyal_router_model.json"),
            Path::new("models/iyal_router_model.bin"),
            Path::new("benchmarks/router_eval_report_rust.json"),
        ) {
            Ok(rep) => {
                println!("=== IYAL Pure-Rust Router Training Report ===");
                println!("{}", rep.to_json_string());
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        },
        "bench" => {
            let p = PathBuf::from("benchmarks/prompts_50.json");
            let report = run_benchmark(&p, backend, model_override.as_deref());
            println!("=== IYAL Native Rust 50-Prompt Benchmark ===");
            println!("{}", report.to_json_string());
            if let Some(out) = out_path {
                let _ = std::fs::write(out, report.to_json_string());
            }
        }
        "router-bench" => {
            let r = HybridRouter::new(&weights);
            let test_path = PathBuf::from("finetune/data/router_test.jsonl");
            let raw = std::fs::read_to_string(&test_path).expect("Run `iyal-rs gen-data` first");
            let rows: Vec<_> = raw.lines().filter(|l| !l.trim().is_empty()).filter_map(|l| json::parse_json(l).ok()).collect();
            let t0 = Instant::now();
            let mut ok = 0usize;
            for row in &rows {
                let txt = row.get("text").and_then(|v| v.as_str()).unwrap_or("");
                let exp = row.get("route").and_then(|v| v.as_str()).unwrap_or("");
                if r.classify(txt).route.as_str() == exp {
                    ok += 1;
                }
            }
            let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            println!(
                "Rust HybridRouter: {}/{} ({:.1}%) | total={:.1} us | avg={:.2} us/query",
                ok,
                rows.len(),
                100.0 * (ok as f64) / (rows.len().max(1) as f64),
                elapsed_us,
                elapsed_us / (rows.len().max(1) as f64)
            );
        }
        #[cfg(feature = "http-ui")]
        "ui" => {
            let mut eng = AgentEngine::new(backend, &weights, Some(&data_dir));
            eng.evaluator_config.enabled = eval_enabled;
            if let Some(m) = model_override {
                eng.model_name = m;
            }
            let html = default_web_html_path();
            if let Err(e) = http::serve_ui(eng, &host, port, &html, open_browser) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        #[cfg(not(feature = "http-ui"))]
        "ui" => {
            eprintln!("Web UI server is stripped in `{}` (rebuild with `--features profile-laptop`).", build_profile_name());
            std::process::exit(1);
        }
        "deploy" => {
            let plan = build_deploy_plan(&target_profile, &target_arch);
            println!("=== IYAL Adaptive Compilation & Deployment Plan ===");
            println!("{}", plan.to_json_string());
            if do_build {
                if let Err(e) = execute_adaptive_bundle(&plan, &bundle_dir) {
                    eprintln!("Deploy failed: {e}");
                    std::process::exit(1);
                }
                println!("Bundled verified artifacts in {}", bundle_dir.display());
            }
        }
        _ => {
            println!("Usage: iyal-rs [--backend mock|symbolic|ollama|llama_server] [hardware | setup | prompt | ingest <path> | run \"<q>\" --trace | chat | gen-data | train-router | router-bench | bench | deploy --target auto|iot|mobile|laptop|workstation [--build] | ui --open]");
        }
    }
}

fn resolve_target_profile(target: &str) -> (&'static str, &'static str, &'static str, &'static str) {
    let norm = target.trim().to_lowercase();
    let tier = if norm == "auto" {
        match recommend_model(&detect_device()).tier {
            hardware::DeviceTier::Tiny => "iot",
            hardware::DeviceTier::MobilePi => "mobile",
            hardware::DeviceTier::Laptop8Gb => "laptop",
            hardware::DeviceTier::Workstation16Gb => "workstation",
        }
    } else {
        match norm.as_str() {
            "iot" | "tiny" => "iot",
            "mobile" | "pi" | "mobile_pi" => "mobile",
            "laptop" | "laptop_8gb" => "laptop",
            _ => "workstation",
        }
    };
    match tier {
        "iot" => ("profile-iot", "release-compact", "tiny-symbolic-fsm / smollm2:135m", "N/A (0-token FSM)"),
        "mobile" => ("profile-mobile", "release-compact", "qwen3.5:0.8b / minicpm5:1b", "Q4_K_M"),
        "laptop" => ("profile-laptop", "release", "lfm2.5:2.6b / qwen3.5:2b", "Q4_K_M"),
        _ => ("profile-workstation", "release", "qwen3.5:4b / qwen3.5:9b", "Q4_K_M"),
    }
}

fn build_deploy_plan(target: &str, arch: &str) -> json::JsonValue {
    let (feature, cargo_profile, model_bundle, quant) = resolve_target_profile(target);
    let target_triple = match arch.trim().to_lowercase().as_str() {
        "aarch64" | "arm64" => "aarch64-unknown-linux-musl",
        "armv7" | "armhf" => "armv7-unknown-linux-musleabihf",
        "x86_64" => "x86_64-unknown-linux-musl",
        _ => "native",
    };
    let mut cmd_args = vec![
        "cargo",
        "build",
        "--manifest-path",
        "rust/Cargo.toml",
        "--profile",
        cargo_profile,
        "--no-default-features",
        "--features",
        feature,
    ];
    if target_triple != "native" {
        cmd_args.push("--target");
        cmd_args.push(target_triple);
    }
    json::json_obj([
        ("target_profile", json::JsonValue::String(feature.into())),
        ("cargo_profile", json::JsonValue::String(cargo_profile.into())),
        ("target_triple", json::JsonValue::String(target_triple.into())),
        ("compatible_models", json::JsonValue::String(model_bundle.into())),
        ("quantization", json::JsonValue::String(quant.into())),
        ("cargo_command", json::JsonValue::String(cmd_args.join(" "))),
    ])
}

fn execute_adaptive_bundle(plan: &json::JsonValue, bundle_dir: &Path) -> Result<(), String> {
    let feature = plan.get("target_profile").and_then(|v| v.as_str()).unwrap_or("profile-laptop");
    let cargo_profile = plan.get("cargo_profile").and_then(|v| v.as_str()).unwrap_or("release");
    let target_triple = plan.get("target_triple").and_then(|v| v.as_str()).unwrap_or("native");
    let manifest = if Path::new("rust/Cargo.toml").is_file() {
        "rust/Cargo.toml"
    } else {
        "Cargo.toml"
    };

    let mut cmd = std::process::Command::new("cargo");
    cmd.args([
        "build",
        "--manifest-path",
        manifest,
        "--profile",
        cargo_profile,
        "--no-default-features",
        "--features",
        feature,
        // Human diagnostics go to stderr; compiler-artifact records (with exact executable paths) go to stdout.
        "--message-format",
        "json-render-diagnostics",
    ]);
    if target_triple != "native" {
        cmd.args(["--target", target_triple]);
    }
    cmd.stderr(std::process::Stdio::inherit());
    let output = cmd.output().map_err(|e| format!("Failed invoking cargo: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo build exited with status {}", output.status));
    }

    // Use Cargo's reported executable for the selected target/profile, not a guessed path.
    let stdout = String::from_utf8_lossy(&output.stdout);
    let bin_src: PathBuf = stdout
        .lines()
        .filter_map(|line| {
            let v = json::parse_json(line).ok()?;
            if v.get("reason")?.as_str()? != "compiler-artifact" {
                return None;
            }
            let target = v.get("target")?;
            if target.get("name")?.as_str()? != "iyal-rs" {
                return None;
            }
            let is_bin = target.get("kind")?.as_array()?.iter().any(|k| k.as_str() == Some("bin"));
            if !is_bin {
                return None;
            }
            v.get("executable")?.as_str().map(PathBuf::from)
        })
        .last()
        .ok_or_else(|| "cargo did not report an iyal-rs executable artifact".to_string())?;
    if !bin_src.is_file() {
        return Err(format!("built executable not found at {}", bin_src.display()));
    }

    std::fs::create_dir_all(bundle_dir).map_err(|e| e.to_string())?;
    let bin_name = bin_src
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("iyal-rs")
        .to_string();
    let mut artifacts = Vec::new();
    {
        // The executable must be packaged; any copy or read failure aborts before a manifest is written.
        let dst = bundle_dir.join(&bin_name);
        std::fs::copy(&bin_src, &dst).map_err(|e| format!("failed to package executable: {e}"))?;
        let bytes = std::fs::read(&dst).map_err(|e| e.to_string())?;
        artifacts.push(json::json_obj([
            ("file", json::JsonValue::String(bin_name.clone())),
            ("bytes", json::JsonValue::Number(bytes.len() as f64)),
            ("sha256", json::JsonValue::String(safety::sha256_hex(&bytes))),
        ]));
    }
    let router_bin = Path::new("models/iyal_router_model.bin");
    if router_bin.is_file() {
        let dst = bundle_dir.join("iyal_router_model.bin");
        std::fs::copy(router_bin, &dst).map_err(|e| e.to_string())?;
        let bytes = std::fs::read(&dst).map_err(|e| e.to_string())?;
        artifacts.push(json::json_obj([
            ("file", json::JsonValue::String("iyal_router_model.bin".into())),
            ("bytes", json::JsonValue::Number(bytes.len() as f64)),
            ("sha256", json::JsonValue::String(safety::sha256_hex(&bytes))),
        ]));
    }
    let manifest_json = json::json_obj([
        ("plan", plan.clone()),
        ("artifacts", json::JsonValue::Array(artifacts)),
    ]);
    std::fs::write(bundle_dir.join("bundle.manifest.json"), manifest_json.to_json_string()).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::esp32::Esp32NodeConfig;
    use crate::math::safe_eval_math;
    use crate::rag::LocalRagStore;
    use crate::schema::parse_agent_turn;

    #[test]
    fn test_hardware_schema_and_math_safety() {
        let prof = detect_device();
        assert!(prof.total_ram_gb > 0.0);
        let rec = recommend_model(&prof);
        assert!(rec.n_ctx >= 2048);

        let parsed = parse_agent_turn("<think>Compute</think>\n```json\n{\"tool\":\"calculator\",\"args\":{\"expression\":\"7*8\"}}\n```");
        assert_eq!(parsed.tool.as_deref(), Some("calculator"));
        assert!(parsed.thought.as_deref() == Some("Compute"));

        assert_eq!(safe_eval_math("145 * 28 + 19").unwrap(), 4079.0);
        assert_eq!(safe_eval_math("sqrt(144) + 2^3").unwrap(), 20.0);
        assert_eq!(safe_eval_math("round(pi, 2)").unwrap(), 3.14);
        assert!(safe_eval_math("__import__('os')").is_err());
        assert!(safe_eval_math("2^50000").is_err());
    }

    #[cfg(feature = "rag-okf")]
    #[test]
    fn test_rag_memory_and_esp32_confirm_gate() {
        let tmp = std::env::temp_dir().join("iyal_rs_test_state");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mut rag = LocalRagStore::load(tmp.join("rag.json"));
        assert_eq!(
            rag.ingest_text(
                "okf_gpio.md",
                "---\ntype: hardware\ntitle: Room1 Fan Relay\ntags: [esp32, gpio, fan]\ntrust: canonical\n---\nRoom1 cooling fan relay uses GPIO 26."
            ),
            1
        );
        let hits = rag.search("GPIO fan relay pin", 2);
        assert!(!hits.is_empty());
        assert!(hits[0].snippet.contains("GPIO 26"));
        assert_eq!(hits[0].okf_type, "hardware");
        assert_eq!(hits[0].title, "Room1 Fan Relay");

        let jev_ok = rag.search_jev("GPIO fan relay pin", 2, Some("hardware"));
        assert!(jev_ok.sufficient);
        assert!(jev_ok.confidence >= 0.56);
        assert_eq!(jev_ok.doc_type, "hardware");

        let jev_miss = rag.search_jev("quantum gravity black hole entropy", 2, None);
        assert!(!jev_miss.sufficient);

        let mut eng = AgentEngine::new(BackendKind::Mock, Path::new("../models/iyal_router_model.json"), Some(&tmp));
        eng.esp32.set_sim_sensor("room1", "temp", 33.5);
        let res = eng.run("If room1 temp is above 30C then turn on the fan.");
        assert_eq!(res.tool_calls_made, 2);
        assert!(res.final_answer.contains("33.5"));

        // Confirm gate denies heater without approval
        let denied = eng.run("Turn on the heater in room1.");
        assert!(denied.final_answer.to_lowercase().contains("confirm"));

        // Confirm gate allows heater when approved
        let mut approve = |_: &str, _: &json::JsonValue, _: &str| true;
        let allowed = eng.run_with_confirm("Turn on the heater in room1.", "t", Some(&mut approve));
        assert!(allowed.final_answer.contains("Done:"));

        // Persistence across reload
        eng.run("Remember that my name is Mohil.");
        let eng2 = AgentEngine::new(BackendKind::Mock, Path::new("../models/iyal_router_model.json"), Some(&tmp));
        assert_eq!(eng2.memory.get_fact("user_name"), Some("Mohil"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(all(feature = "esp32-http", feature = "http-ui"))]
    #[test]
    fn test_esp32_real_http_node_and_web_sse_server() {
        // Real local HTTP ESP32 node
        let esp_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let esp_port = esp_listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = esp_listener.accept() {
                let mut buf = [0u8; 2048];
                let _ = io::Read::read(&mut s, &mut buf);
                let resp = "{\"result\":28.9,\"unit\":\"C\"}";
                let msg = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}", resp.len());
                let _ = io::Write::write_all(&mut s, msg.as_bytes());
            }
        });

        let mut eng = AgentEngine::new(BackendKind::Mock, Path::new("../models/iyal_router_model.json"), None);
        eng.esp32.register_node(Esp32NodeConfig {
            node_id: "room2".into(),
            transport: "http".into(),
            endpoint: format!("http://127.0.0.1:{esp_port}"),
            shared_token: "tok".into(),
        });
        let r = eng.esp32.execute(&json::json_obj([("action", json::JsonValue::String("read".into())), ("node", json::JsonValue::String("room2".into())), ("target", json::JsonValue::String("temp".into()))]), None);
        assert_eq!(r.get("value").and_then(|v| v.as_f64()), Some(28.9));

        // Real HTTP/SSE web server test
        let ui_eng = AgentEngine::new(BackendKind::Mock, Path::new("../models/iyal_router_model.json"), None);
        let (listener, port, state) = http::bind_ui_server(ui_eng, "127.0.0.1", 0, Path::new("../web/index.html")).unwrap();
        std::thread::spawn(move || http::serve_listener(listener, state));

        let (code, status_json) = http::http_post_json(&format!("http://127.0.0.1:{port}/api/chat"), &[], "{\"message\":\"Hello! Who are you?\"}", 5).unwrap();
        assert_eq!(code, 200);
        assert!(status_json.contains("IYAL"));

        let (cfg_code, cfg_json) = http::http_post_json(&format!("http://127.0.0.1:{port}/api/config"), &[], "{\"thinking_mode\":\"off\"}", 5).unwrap();
        assert_eq!(cfg_code, 200);
        assert!(cfg_json.contains("ok"));

        let (mem_code, _) = http::http_post_json(&format!("http://127.0.0.1:{port}/api/memory"), &[], "{\"action\":\"save\",\"key\":\"city\",\"value\":\"Kochi\"}", 5).unwrap();
        assert_eq!(mem_code, 200);

        let (sse_code, sse_body) = http::http_post_json(&format!("http://127.0.0.1:{port}/api/chat/stream"), &[], "{\"message\":\"Calculate 12 * 12\"}", 5).unwrap();
        assert_eq!(sse_code, 200);
        assert!(sse_body.contains("\"type\":\"route\""));
        assert!(sse_body.contains("\"type\":\"step\""));
        assert!(sse_body.contains("\"type\":\"token\""));
        assert!(sse_body.contains("\"type\":\"eval\""));
        assert!(sse_body.contains("\"type\":\"done\""));
        assert!(sse_body.contains("144"));

        let (eval_cfg_code, eval_cfg_body) = http::http_post_json(
            &format!("http://127.0.0.1:{port}/api/config"),
            &[],
            "{\"evaluation_enabled\":false}",
            5,
        )
        .unwrap();
        assert_eq!(eval_cfg_code, 200);
        assert!(eval_cfg_body.contains("\"evaluation_enabled\":false"));
        let (_, _) = http::http_post_json(
            &format!("http://127.0.0.1:{port}/api/config"),
            &[],
            "{\"evaluation_enabled\":true}",
            5,
        )
        .unwrap();

        let (models_code, models_body) = http::http_get_quick(&format!("http://127.0.0.1:{port}/api/models"), 2000).unwrap();
        assert_eq!(models_code, 200);
        assert!(models_body.contains("\"models\""));
        assert!(models_body.contains("\"qwen3.5:0.8b\""));
        assert!(models_body.contains("\"compatibility\""));

        let (sel_code, sel_body) = http::http_post_json(
            &format!("http://127.0.0.1:{port}/api/models/select"),
            &[],
            "{\"backend\":\"mock\",\"model\":\"qwen3:0.6b\"}",
            5,
        )
        .unwrap();
        assert_eq!(sel_code, 200);
        assert!(sel_body.contains("\"qwen3:0.6b\""));

        let (bad_pull_code, bad_pull_body) = http::http_post_json(
            &format!("http://127.0.0.1:{port}/api/models/pull"),
            &[],
            "{\"model\":\"bad tag;rm -rf\"}",
            5,
        )
        .unwrap();
        assert_eq!(bad_pull_code, 400);
        assert!(bad_pull_body.contains("invalid_model_tag"));
    }

    #[cfg(feature = "trainer-cli")]
    #[test]
    fn test_pure_rust_dataset_gen_trainer_and_50_prompt_bench() {
        let tmp = std::env::temp_dir().join("iyal_rs_train_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let stats = trainer::generate_datasets(&tmp).unwrap();
        assert_eq!(stats.get("sft_counts").and_then(|s| s.get("invalid_json")).and_then(|v| v.as_f64()), Some(0.0));
        assert_eq!(stats.get("safety_audit").and_then(|s| s.get("sft_quarantined")).and_then(|v| v.as_f64()), Some(0.0));
        assert_eq!(stats.get("leakage").and_then(|l| l.get("train_test_overlap")).and_then(|v| v.as_f64()), Some(0.0));

        let rep = trainer::train_and_evaluate(
            &tmp,
            &tmp.join("m.json"),
            &tmp.join("m.bin"),
            &tmp.join("rep.json"),
        )
        .unwrap();
        assert!(rep.get("test_hybrid_router").and_then(|x| x.get("accuracy")).and_then(|v| v.as_f64()).unwrap() >= 0.90);
        let _ = std::fs::remove_dir_all(&tmp);

        let bench = run_benchmark(Path::new("../benchmarks/prompts_50.json"), BackendKind::Mock, None);
        assert_eq!(bench.get("passed").and_then(|v| v.as_f64()), Some(50.0));
    }

    #[test]
    fn test_tiny_neuro_symbolic_engine() {
        let mut sym = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), None);
        assert_eq!(sym.backend_name(), "rust-symbolic");

        // Exact math
        let m = sym.run("Calculate (245 * 18) + 912");
        assert_eq!(m.tool_calls_made, 1);
        assert!(m.final_answer.contains("5322"));

        // Natural ESP32 read + 2-step read & math chain
        sym.esp32.set_sim_sensor("room1", "temp", 32.4);
        let r = sym.run("What is the temperature in room1 right now?");
        assert_eq!(r.tool_calls_made, 1);
        assert!(r.final_answer.contains("32.4"));

        let c = sym.run("Get room1 temperature and multiply it by 2.");
        assert_eq!(c.tool_calls_made, 2);
        assert!(c.final_answer.contains("64.8"));

        // Generalized memory save & get
        let ms = sym.run("Remember that my favorite language is Rust.");
        assert_eq!(ms.tool_calls_made, 1);
        let mg = sym.run("What is my favorite language?");
        assert!(mg.final_answer.contains("Rust"));

        // Safety confirm gate still enforced
        let denied = sym.run("Turn on the heater in room1.");
        assert!(denied.final_answer.to_lowercase().contains("confirmation"));

        // OKF + Jev knowledge lookup
        #[cfg(feature = "rag-okf")]
        {
            let _ = sym.rag.ingest_path(Path::new("../knowledge"));
            let okf = sym.run("Which GPIO pin controls the room1 cooling fan relay?");
            assert!(okf.final_answer.contains("GPIO 26"));
        }
    }

    #[test]
    fn test_safety_filter_and_sha256() {
        assert_eq!(
            safety::sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let bad_calc = json::json_obj([("expression", json::JsonValue::String("__import__('os').system('id')".into()))]);
        assert!(safety::validate_tool_call("calculator", &bad_calc).is_err());

        let bad_path = json::json_obj([("query", json::JsonValue::String("../../etc/passwd".into()))]);
        assert!(safety::validate_tool_call("search_notes", &bad_path).is_err());

        let ok_calc = json::json_obj([("expression", json::JsonValue::String("24 * 7".into()))]);
        assert!(safety::validate_tool_call("calculator", &ok_calc).is_ok());

        let mut eng = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), None);
        let blocked = eng.run("Calculate 2 + 2; rm -rf /");
        let _ = blocked;
        let direct_tool = eng.esp32.execute(&json::json_obj([("action", json::JsonValue::String("read".into())), ("node", json::JsonValue::String("room1".into())), ("target", json::JsonValue::String("temp".into()))]), None);
        assert!(direct_tool.get("value").is_some());
    }

    #[cfg(feature = "rag-okf")]
    #[test]
    fn test_unified_memory_prune_and_on_demand_unprune() {
        let tmp = std::env::temp_dir().join("iyal_rs_umm_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let mut eng = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), Some(&tmp));
        eng.rag.ingest_text(
            "notes/cooling.md",
            "---\ntype: hardware\ntitle: Cooling Relay Spec\ntags: [fan, cooling, gpio]\ntrust: canonical\n---\nRoom1 cooling fan relay operates on GPIO 26 when temperature exceeds 30C.",
        );
        eng.rag.ingest_text(
            "notes/garden.md",
            "---\ntype: note\ntitle: Garden Schedule\ntags: [garden, water]\ntrust: standard\n---\nWater the tomato plants every morning at 7am.",
        );
        for i in 0..5 {
            eng.memory.add_turn("s1", "user", &format!("Earlier message {i} about cooling fan GPIO 26"));
            eng.memory.add_turn("s1", "assistant", &format!("Acknowledged cooling detail {i}"));
        }

        // Simulate Critical low-RAM state and run a simple non-complex turn -> autonomous pruning
        eng.backend = BackendKind::Ollama;
        eng.model_name = "qwen3.5:0.8b".into();
        eng.umm.simulated_avail_mb = Some(450.0);
        let r1 = eng.run_with_confirm("What is 5 + 5?", "s1", None);
        assert_eq!(r1.umm_pressure, "critical");
        assert!(eng.rag.pruned_count() > 0);
        assert!(eng.umm.archived_turns > 0);
        assert_eq!(eng.backend, BackendKind::Symbolic);
        assert!(eng.umm.demoted_backend.is_some());

        // Trigger a COMPLEX multi-step query -> UMM selectively un-prunes relevant context & restores weights
        let r2 = eng.run_with_confirm(
            "Check my notes for cooling fan GPIO threshold, then read room1 temp and turn on the fan if above 30C.",
            "s1",
            None,
        );
        assert_eq!(r2.route.route, router::RouteKind::Complex);
        assert!(eng.umm.rehydrated_rag_chunks >= 1);
        assert!(eng.umm.rehydrated_turns >= 1);
        assert!(eng.umm.unprune_events >= 1);
        // Post-task reclamation re-prunes under Critical pressure
        assert!(eng.rag.pruned_count() > 0);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_adaptive_deploy_manifest() {
        let iot = build_deploy_plan("iot", "aarch64");
        assert_eq!(iot.get("target_profile").and_then(|v| v.as_str()), Some("profile-iot"));
        assert_eq!(iot.get("cargo_profile").and_then(|v| v.as_str()), Some("release-compact"));
        assert_eq!(iot.get("target_triple").and_then(|v| v.as_str()), Some("aarch64-unknown-linux-musl"));

        let mob = build_deploy_plan("mobile", "native");
        assert_eq!(mob.get("target_profile").and_then(|v| v.as_str()), Some("profile-mobile"));
    }

    #[test]
    fn test_self_evaluation_and_correction_engine() {
        use crate::evaluator::{evaluate_answer, EvalContext, EvaluatorConfig, EvaluatorWeights};
        use crate::router::{RouteDecision, RouteKind};

        // 1) Correct answer -> high score, verified, 0 corrections
        let mut eng = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), None);
        let ok = eng.run("Calculate 145 * 28 + 19");
        let ok_ev = ok.evaluation.as_ref().unwrap();
        assert!(ok_ev.enabled);
        assert!(ok_ev.verified);
        assert!(ok_ev.overall_score >= 80);
        assert_eq!(ok_ev.correction_attempts, 0);

        // 2) Incorrect answer vs TOOL_RESULT -> detected, corrected within 1 attempt, verified
        eng.mock_corrupt_drafts.push_back("The result is 9999.".into());
        let fixed_math = eng.run("Calculate 145 * 28 + 19");
        let fixed_ev = fixed_math.evaluation.as_ref().unwrap();
        assert!(fixed_ev.verified);
        assert_eq!(fixed_ev.correction_attempts, 1);
        assert!(fixed_math.final_answer.contains("4079"));

        // 3) Contradictory RAG/OKF evidence -> caught, corrected using real OKF citation (no fake citations)
        #[cfg(feature = "rag-okf")]
        {
            let _ = eng.rag.ingest_path(Path::new("../knowledge"));
            eng.mock_corrupt_drafts.push_back("The room1 cooling fan relay uses GPIO 99.".into());
            let rag_fixed = eng.run("Which GPIO pin controls the room1 cooling fan relay?");
            let rag_ev = rag_fixed.evaluation.as_ref().unwrap();
            assert!(rag_ev.verified);
            assert_eq!(rag_ev.correction_attempts, 1);
            assert!(rag_fixed.final_answer.contains("26"));
            assert!(!rag_ev.citations.is_empty());
            assert!(rag_ev.citations.iter().any(|c| c.source.contains("esp32_room1.md")));
        }

        // 4) Incomplete multi-part answer -> caught and completed via read-only correction
        let mut eng_inc = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), None);
        eng_inc.esp32.set_sim_sensor("room1", "humidity", 54.0);
        eng_inc.esp32.set_sim_sensor("room1", "battery", 96.0);
        eng_inc.mock_corrupt_drafts.push_back("room1 humidity is 54%.".into());
        let inc_res = eng_inc.run("Check room1 humidity and battery.");
        let inc_ev = inc_res.evaluation.as_ref().unwrap();
        assert!(inc_ev.verified);
        assert_eq!(inc_ev.correction_attempts, 1);
        assert!(inc_res.final_answer.to_lowercase().contains("humidity"));
        assert!(inc_res.final_answer.to_lowercase().contains("battery"));

        // 5) Unsupported claims (no tool or OKF evidence) -> flagged unverified cleanly, 0 fake citations
        let route_direct = RouteDecision {
            route: RouteKind::Direct,
            use_thinking: false,
            confidence: 0.9,
            reason: "test".into(),
        };
        let empty_mem = std::collections::BTreeMap::new();
        let unsup = evaluate_answer(
            &EvalContext {
                user_query: "Which GPIO pin controls the kitchen oven?",
                candidate_answer: "The kitchen oven uses GPIO 19 at 48.2°C.",
                route: &route_direct,
                steps: &[],
                jev: None,
                memory_facts: &empty_mem,
                allow_online: false,
                simulate_internal_error: false,
            },
            &EvaluatorConfig::default(),
        );
        assert!(!unsup.verified);
        assert!(unsup.citations.is_empty());
        assert!(unsup.issues.iter().any(|i| i.code == "unsupported_claim"));

        // 6) Maximum retries (2) -> stops at 2 attempts and marks response unverified clearly
        let mut eng_max = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), None);
        eng_max.mock_corrupt_drafts.push_back("Wrong 111".into());
        eng_max.mock_corrupt_drafts.push_back("Still wrong 222".into());
        eng_max.mock_corrupt_drafts.push_back("Still wrong 333".into());
        let max_res = eng_max.run("Calculate 12 * 12");
        let max_ev = max_res.evaluation.as_ref().unwrap();
        assert!(!max_ev.verified);
        assert_eq!(max_ev.correction_attempts, 2);
        assert_eq!(max_ev.attempts_log.len(), 3);
        assert!(max_res.final_answer.contains("[Unverified"));

        // 7) Evaluator disabled setting + custom weights
        let mut eng_off = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), None);
        eng_off.evaluator_config.enabled = false;
        let off_res = eng_off.run("Calculate 7 * 8");
        assert!(!off_res.evaluation.as_ref().unwrap().enabled);
        assert!(off_res.final_answer.contains("56"));

        let custom_w = EvaluatorWeights {
            relevance: 40.0,
            factual_consistency: 30.0,
            completeness: 10.0,
            evidence_support: 10.0,
            instruction_compliance: 10.0,
        };
        let (wr, wf, wc, we, wi) = custom_w.normalized();
        assert!((wr + wf + wc + we + wi - 1.0).abs() < 1e-6);

        // 8) Evaluator internal failure edge case & ESP32 safety confirmation preservation (never auto-retried)
        let mut eng_err = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), None);
        eng_err.simulate_eval_error = true;
        let err_res = eng_err.run("Calculate 2 + 2");
        let err_ev = err_res.evaluation.as_ref().unwrap();
        assert!(!err_ev.verified);
        assert_eq!(err_ev.correction_attempts, 0);
        assert!(err_res.final_answer.contains("[Unverified"));

        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let confirm_calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&confirm_calls);
        let mut eng_safe = AgentEngine::new(BackendKind::Symbolic, Path::new("../models/iyal_router_model.json"), None);
        eng_safe.mock_corrupt_drafts.push_back("Sure, done!".into()); // omits "confirm" -> triggers correction, must NOT retry heater write!
        let mut deny_cb = move |_: &str, _: &json::JsonValue, _: &str| -> bool {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            false
        };
        let safe_res = eng_safe.run_with_confirm("Turn on the heater in room1.", "s", Some(&mut deny_cb));
        assert_eq!(confirm_calls.load(Ordering::SeqCst), 1); // physical ESP32 command never retried automatically
        assert!(safe_res.final_answer.to_lowercase().contains("confirm"));
        assert!(safe_res.evaluation.as_ref().unwrap().verified);
    }
}
ater in room1.", "s", Some(&mut deny_cb));
        assert_eq!(confirm_calls.load(Ordering::SeqCst), 1); // physical ESP32 command never retried automatically
        assert!(safe_res.final_answer.to_lowercase().contains("confirm"));
        assert!(safe_res.evaluation.as_ref().unwrap().verified);
    }
}
