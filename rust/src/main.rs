//! Full pure-Rust CLI (`iyal-rs`) and comprehensive test suite for IYAL.

mod agent;
mod esp32;
mod hardware;
mod http;
mod json;
mod math;
mod memory;
mod prompts;
mod rag;
mod router;
mod schema;
mod trainer;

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
    if let Some((200, _)) = http::http_get_quick("http://127.0.0.1:8080/health", 150) {
        return (BackendKind::LlamaServer, None);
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
            "--open" => {
                open_browser = true;
                i += 1;
            }
            "--trace" => {
                trace = true;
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
            if let Some(m) = model_override {
                eng.model_name = m;
            }
            let mut cb = cli_confirm;
            let res = eng.run_with_confirm(query, "default", Some(&mut cb));
            println!(
                "[backend={} | route={} | tools={} | ttft={:.1} ms | {:.1} ms | {:.2} tok/s]\n{}",
                eng.backend_name(),
                res.route.route.as_str(),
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
            }
        }
        "chat" => {
            let mut eng = AgentEngine::new(backend, &weights, Some(&data_dir));
            if let Some(m) = model_override {
                eng.model_name = m;
            }
            println!("IYAL Rust chat [backend={} | model={} | tier={}]", eng.backend_name(), eng.model_name, eng.recommendation.tier.as_str());
            println!("Commands: /nodes /memory /online on|off /think on|off|auto /quit");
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
                let mut cb = cli_confirm;
                let res = eng.run_with_confirm(trimmed, "chat", Some(&mut cb));
                println!("IYAL> {} ({:.3} ms)", res.final_answer, res.latency_ms);
            }
        }
        "gen-data" => match trainer::generate_datasets(Path::new("finetune/data")) {
            Ok(stats) => println!("{}", stats.to_json_string()),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        },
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
        "ui" => {
            let mut eng = AgentEngine::new(backend, &weights, Some(&data_dir));
            if let Some(m) = model_override {
                eng.model_name = m;
            }
            let html = default_web_html_path();
            if let Err(e) = http::serve_ui(eng, &host, port, &html, open_browser) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        _ => {
            println!("Usage: iyal-rs [--backend mock|ollama|llama_server] [hardware | setup | prompt | ingest <path> | run \"<q>\" --trace | chat | gen-data | train-router | router-bench | bench | ui --open]");
        }
    }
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
        assert!(sse_body.contains("\"type\":\"done\""));
        assert!(sse_body.contains("144"));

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

    #[test]
    fn test_pure_rust_dataset_gen_trainer_and_50_prompt_bench() {
        let tmp = std::env::temp_dir().join("iyal_rs_train_test");
        let _ = std::fs::remove_dir_all(&tmp);
        let stats = trainer::generate_datasets(&tmp).unwrap();
        assert_eq!(stats.get("sft_counts").and_then(|s| s.get("invalid_json")).and_then(|v| v.as_f64()), Some(0.0));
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
        let _ = sym.rag.ingest_path(Path::new("../knowledge"));
        let okf = sym.run("Which GPIO pin controls the room1 cooling fan relay?");
        assert!(okf.final_answer.contains("GPIO 26"));
    }
}
