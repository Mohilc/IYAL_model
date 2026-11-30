//! CLI entrypoint and tests for IYAL's native Rust runtime (`iyal-rs`).

mod agent;
mod http;
mod json;
mod math;
mod rag;
mod router;

use std::env;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use agent::{run_benchmark, AgentEngine, BackendKind};
use router::HybridRouter;

fn default_weights_path() -> PathBuf {
    let p = PathBuf::from("src/edge_ai/data/iyal_router_model.json");
    if p.is_file() {
        p
    } else {
        PathBuf::from("../src/edge_ai/data/iyal_router_model.json")
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut backend = BackendKind::Mock;
    let mut model_override: Option<String> = None;
    let mut trace = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => {
                backend = match args[i + 1].as_str() {
                    "ollama" => BackendKind::Ollama,
                    "llama_server" | "llamacpp" => BackendKind::LlamaServer,
                    _ => BackendKind::Mock,
                };
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model_override = Some(args[i + 1].clone());
                i += 2;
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

    let cmd = positional.first().map(String::as_str).unwrap_or("bench");
    let weights = default_weights_path();

    match cmd {
        "run" => {
            let query = positional.get(1).map(String::as_str).unwrap_or("Hello! Who are you?");
            let mut eng = AgentEngine::new(backend, &weights);
            if let Some(m) = model_override {
                eng.model_name = m;
            }
            let res = eng.run(query);
            println!(
                "[backend={} | route={} | tools={} | {:.3} ms]\n{}",
                eng.backend_name(),
                res.route.route.as_str(),
                res.tool_calls_made,
                res.latency_ms,
                res.final_answer
            );
            if trace {
                for s in res.steps {
                    println!("  step {}: tool={:?} result={:?}", s.step, s.tool, s.tool_result.map(|r| r.to_json_string()));
                }
            }
        }
        "bench" => {
            let p = PathBuf::from("benchmarks/prompts_50.json");
            let report = run_benchmark(&p);
            println!("=== IYAL Native Rust 50-Prompt Benchmark ===");
            println!("{}", report.to_json_string());
        }
        "router-bench" => {
            let r = HybridRouter::load(&weights);
            let test_path = PathBuf::from("finetune/data/router_test.jsonl");
            let raw = std::fs::read_to_string(&test_path).expect("Run finetune/generate_dataset.py first");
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
            let mut eng = AgentEngine::new(backend, &weights);
            if let Some(m) = model_override {
                eng.model_name = m;
            }
            let shared = Arc::new(Mutex::new(eng));
            let html = PathBuf::from("src/edge_ai/web/index.html");
            if let Err(e) = http::serve_ui(shared, "127.0.0.1", 8766, &html) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        _ => {
            println!("Usage: iyal-rs [--backend mock|ollama|llama_server] [run \"<prompt>\" --trace | bench | router-bench | ui]");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use crate::math::safe_eval_math;
    use crate::rag::LocalRagStore;

    #[test]
    fn test_math_evaluator_and_safety() {
        assert_eq!(safe_eval_math("145 * 28 + 19").unwrap(), 4079.0);
        assert_eq!(safe_eval_math("sqrt(144) + 2^3").unwrap(), 20.0);
        assert_eq!(safe_eval_math("round(pi, 2)").unwrap(), 3.14);
        assert!(safe_eval_math("__import__('os')").is_err());
        assert!(safe_eval_math("2^50000").is_err());
    }

    #[test]
    fn test_rag_and_agent_multistep_esp32() {
        let mut rag = LocalRagStore::new();
        assert_eq!(rag.ingest_text("gpio.md", "Room1 cooling fan relay uses GPIO 26."), 1);
        let hits = rag.search("GPIO fan relay pin", 2);
        assert!(!hits.is_empty());
        assert!(hits[0].snippet.contains("GPIO 26"));

        let mut eng = AgentEngine::new(BackendKind::Mock, Path::new("../src/edge_ai/data/iyal_router_model.json"));
        eng.sim_sensors.insert("temp".into(), 33.5);
        let res = eng.run("If room1 temp is above 30C then turn on the fan.");
        assert_eq!(res.tool_calls_made, 2);
        assert_eq!(*eng.sim_devices.get("fan").unwrap(), 1);
        assert!(res.final_answer.contains("33.5"));

        let blocked = eng.run("Turn on the heater in room1.");
        assert!(blocked.final_answer.to_lowercase().contains("confirm"));
    }

    #[test]
    fn test_rust_50_prompt_benchmark_passes() {
        let report = run_benchmark(Path::new("../benchmarks/prompts_50.json"));
        println!("BENCH REPORT: {}", report.to_json_string());
        assert_eq!(report.get("total_prompts").and_then(|v| v.as_f64()), Some(50.0));
        assert_eq!(report.get("passed").and_then(|v| v.as_f64()), Some(50.0));
    }
}
