//! Pure-Rust ReAct agent runtime with 6 curated tools, safety gate, and 50-prompt benchmark.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::http::{http_post_json, is_local_lan_host, parse_http_url};
use crate::json::{json_obj, parse_first_json_object, parse_json, JsonValue};
use crate::math::safe_eval_math;
use crate::rag::LocalRagStore;
use crate::router::{HybridRouter, RouteDecision};

pub const SINGLE_CONTEXT_MASTER_PROMPT: &str = concat!(
    "You are IYAL, a fast, private on-device assistant and agent. Output ONLY valid JSON.\n",
    "Tool call: {\"tool\":\"<name>\",\"args\":{...}} | Final: {\"final\":\"<answer>\"}\n",
    "Tools: calculator, datetime_now, search_notes, web_search, esp32_control, memory_store."
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Mock,
    Ollama,
    LlamaServer,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct AgentStep {
    pub step: usize,
    pub tool: Option<String>,
    pub args: Option<JsonValue>,
    pub tool_result: Option<JsonValue>,
    pub final_text: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AgentResult {
    pub final_answer: String,
    pub route: RouteDecision,
    pub steps: Vec<AgentStep>,
    pub tool_calls_made: usize,
    pub latency_ms: f64,
    pub tokens_per_sec: f64,
}

pub struct AgentEngine {
    pub backend: BackendKind,
    pub model_name: String,
    pub endpoint_url: String,
    pub allow_online: bool,
    pub max_steps: usize,
    pub router: HybridRouter,
    pub rag: LocalRagStore,
    pub memory: BTreeMap<String, String>,
    pub sim_sensors: HashMap<String, f64>,
    pub sim_devices: HashMap<String, i64>,
    pub esp32_http_nodes: HashMap<String, (String, String)>,
}

impl AgentEngine {
    pub fn new(backend: BackendKind, weights_path: &Path) -> Self {
        let mut sim_sensors = HashMap::new();
        sim_sensors.insert("temp".into(), 32.4);
        sim_sensors.insert("humidity".into(), 54.0);
        sim_sensors.insert("light".into(), 410.0);
        sim_sensors.insert("battery".into(), 96.0);

        let mut sim_devices = HashMap::new();
        sim_devices.insert("fan".into(), 0);
        sim_devices.insert("led".into(), 0);
        sim_devices.insert("heater".into(), 0);
        sim_devices.insert("relay".into(), 0);

        Self {
            backend,
            model_name: match backend {
                BackendKind::Mock => "iyal-rust-mock".into(),
                BackendKind::Ollama => "qwen3.5:0.8b".into(),
                BackendKind::LlamaServer => "local-gguf".into(),
            },
            endpoint_url: match backend {
                BackendKind::LlamaServer => "http://127.0.0.1:8080".into(),
                _ => "http://127.0.0.1:11434".into(),
            },
            allow_online: false,
            max_steps: 5,
            router: HybridRouter::load(weights_path),
            rag: LocalRagStore::new(),
            memory: BTreeMap::new(),
            sim_sensors,
            sim_devices,
            esp32_http_nodes: HashMap::new(),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            BackendKind::Mock => "rust-mock",
            BackendKind::Ollama => "rust-ollama",
            BackendKind::LlamaServer => "rust-llama-server",
        }
    }

    pub fn room1_status_json(&self) -> JsonValue {
        let sensors = self.sim_sensors.iter().map(|(k, v)| (k.clone(), JsonValue::Number(*v))).collect();
        let devices = self.sim_devices.iter().map(|(k, v)| (k.clone(), JsonValue::Number(*v as f64))).collect();
        json_obj([
            ("sensors", JsonValue::Object(sensors)),
            ("devices", JsonValue::Object(devices)),
        ])
    }

    pub fn run(&mut self, user_msg: &str) -> AgentResult {
        let t0 = Instant::now();
        let route = self.router.classify(user_msg);
        let mut messages = vec![
            json_obj([("role", JsonValue::String("system".into())), ("content", JsonValue::String(SINGLE_CONTEXT_MASTER_PROMPT.into()))]),
            json_obj([("role", JsonValue::String("user".into())), ("content", JsonValue::String(user_msg.into()))]),
        ];

        let mut steps = Vec::new();
        let mut tool_calls = 0usize;
        let mut final_answer: Option<String> = None;

        for step_idx in 1..=self.max_steps {
            let raw_out = self.call_backend(&messages, user_msg, &steps);
            let parsed = parse_turn(&raw_out);

            if let Some(ans) = parsed.1 {
                steps.push(AgentStep {
                    step: step_idx,
                    tool: None,
                    args: None,
                    tool_result: None,
                    final_text: Some(ans.clone()),
                });
                final_answer = Some(ans);
                break;
            }

            if let Some((tool_name, args)) = parsed.0 {
                tool_calls += 1;
                let res = self.execute_tool(&tool_name, &args);
                steps.push(AgentStep {
                    step: step_idx,
                    tool: Some(tool_name.clone()),
                    args: Some(args.clone()),
                    tool_result: Some(res.clone()),
                    final_text: None,
                });
                messages.push(json_obj([
                    ("role", JsonValue::String("assistant".into())),
                    ("content", JsonValue::String(json_obj([("tool", JsonValue::String(tool_name)), ("args", args)]).to_json_string())),
                ]));
                messages.push(json_obj([
                    ("role", JsonValue::String("user".into())),
                    ("content", JsonValue::String(format!("TOOL_RESULT: {}", res.to_json_string()))),
                ]));
            }
        }

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
        let final_str = final_answer.unwrap_or_else(|| "Reached step limit.".into());
        let approx_toks = (final_str.len().max(4) / 4) as f64;
        let tps = (approx_toks / (elapsed_ms / 1000.0).max(0.0001)).round();

        AgentResult {
            final_answer: final_str,
            route,
            steps,
            tool_calls_made: tool_calls,
            latency_ms: elapsed_ms,
            tokens_per_sec: tps,
        }
    }

    fn call_backend(&self, messages: &[JsonValue], user_msg: &str, prior_steps: &[AgentStep]) -> String {
        match self.backend {
            BackendKind::Ollama => {
                let body = json_obj([
                    ("model", JsonValue::String(self.model_name.clone())),
                    ("messages", JsonValue::Array(messages.to_vec())),
                    ("stream", JsonValue::Bool(false)),
                    ("options", json_obj([("temperature", JsonValue::Number(0.0)), ("num_ctx", JsonValue::Number(2048.0))])),
                ])
                .to_json_string();
                let url = format!("{}/api/chat", self.endpoint_url.trim_end_matches('/'));
                if let Ok((200, resp)) = http_post_json(&url, &[], &body, 60) {
                    if let Ok(v) = parse_json(&resp) {
                        if let Some(txt) = v.get("message").and_then(|m| m.get("content")).and_then(|c| c.as_str()) {
                            return txt.to_string();
                        }
                    }
                }
                json_obj([("final", JsonValue::String("Ollama backend unavailable.".into()))]).to_json_string()
            }
            BackendKind::LlamaServer => {
                let body = json_obj([
                    ("model", JsonValue::String(self.model_name.clone())),
                    ("messages", JsonValue::Array(messages.to_vec())),
                    ("temperature", JsonValue::Number(0.0)),
                    ("cache_prompt", JsonValue::Bool(true)),
                    ("stream", JsonValue::Bool(false)),
                ])
                .to_json_string();
                let url = format!("{}/v1/chat/completions", self.endpoint_url.trim_end_matches('/'));
                if let Ok((200, resp)) = http_post_json(&url, &[], &body, 60) {
                    if let Ok(v) = parse_json(&resp) {
                        if let Some(txt) = v
                            .get("choices")
                            .and_then(|c| c.as_array())
                            .and_then(|a| a.first())
                            .and_then(|x| x.get("message"))
                            .and_then(|m| m.get("content"))
                            .and_then(|c| c.as_str())
                        {
                            return txt.to_string();
                        }
                    }
                }
                json_obj([("final", JsonValue::String("llama-server backend unavailable.".into()))]).to_json_string()
            }
            BackendKind::Mock => mock_decide(user_msg, prior_steps),
        }
    }

    fn execute_tool(&mut self, name: &str, args: &JsonValue) -> JsonValue {
        match name {
            "calculator" => {
                let expr = args.get("expression").and_then(|v| v.as_str()).unwrap_or("");
                match safe_eval_math(expr) {
                    Ok(v) => json_obj([("expression", JsonValue::String(expr.into())), ("result", JsonValue::Number(v))]),
                    Err(e) => json_obj([("error", JsonValue::String(e))]),
                }
            }
            "datetime_now" => {
                let tz = args.get("timezone").and_then(|v| v.as_str()).unwrap_or("local");
                let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                json_obj([
                    ("timezone", JsonValue::String(tz.into())),
                    ("unix", JsonValue::Number(secs as f64)),
                    ("readable", JsonValue::String(format!("epoch:{secs} ({tz})"))),
                ])
            }
            "search_notes" => {
                let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let top_k = args.get("top_k").and_then(|v| v.as_f64()).unwrap_or(3.0) as usize;
                let hits = self.rag.search(query, top_k);
                let arr = hits
                    .into_iter()
                    .map(|h| {
                        json_obj([
                            ("source", JsonValue::String(h.source)),
                            ("snippet", JsonValue::String(h.snippet)),
                            ("score", JsonValue::Number(h.score)),
                        ])
                    })
                    .collect();
                json_obj([("query", JsonValue::String(query.into())), ("results", JsonValue::Array(arr))])
            }
            "web_search" => {
                if !self.allow_online {
                    json_obj([("status", JsonValue::String("offline".into())), ("error", JsonValue::String("Offline privacy mode is active.".into()))])
                } else {
                    json_obj([("status", JsonValue::String("ok".into()))])
                }
            }
            "memory_store" => {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("get");
                let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
                match action {
                    "save" => {
                        let val = args.get("value").and_then(|v| v.as_str()).unwrap_or("");
                        self.memory.insert(key.to_lowercase(), val.to_string());
                        json_obj([("status", JsonValue::String("ok".into())), ("saved", json_obj([("key", JsonValue::String(key.into())), ("value", JsonValue::String(val.into()))]))])
                    }
                    "list" => {
                        let facts = self.memory.iter().map(|(k, v)| (k.clone(), JsonValue::String(v.clone()))).collect();
                        json_obj([("status", JsonValue::String("ok".into())), ("facts", JsonValue::Object(facts))])
                    }
                    _ => {
                        let v = self.memory.get(&key.to_lowercase()).cloned().map(JsonValue::String).unwrap_or(JsonValue::Null);
                        json_obj([("status", JsonValue::String("ok".into())), ("key", JsonValue::String(key.into())), ("value", v)])
                    }
                }
            }
            "esp32_control" => {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("read");
                let node = args.get("node").and_then(|v| v.as_str()).unwrap_or("room1");
                let target = args.get("target").and_then(|v| v.as_str()).unwrap_or("temp").to_lowercase();
                if action == "write" && ["relay", "heater", "motor", "lock", "pump"].contains(&target.as_str()) {
                    return json_obj([
                        ("status", JsonValue::String("confirmation_required".into())),
                        ("reason", JsonValue::String(format!("Confirm high-risk write on {target} ({node})"))),
                    ]);
                }
                if let Some((endpoint, token)) = self.esp32_http_nodes.get(node) {
                    if let Ok((host, _, _)) = parse_http_url(endpoint) {
                        if !is_local_lan_host(&host) {
                            return json_obj([("error", JsonValue::String("Blocked non-LAN endpoint".into()))]);
                        }
                        let payload = json_obj([
                            ("tool", JsonValue::String(if action == "read" { "esp32_read".into() } else { "esp32_write".into() })),
                            ("args", args.clone()),
                        ])
                        .to_json_string();
                        let url = format!("{}/cmd", endpoint.trim_end_matches('/'));
                        if let Ok((200, resp)) = http_post_json(&url, &[("X-Edge-Token", token)], &payload, 4) {
                            if let Ok(parsed) = parse_json(&resp) {
                                return parsed;
                            }
                        }
                    }
                }
                if action == "read" {
                    let val = *self.sim_sensors.get(&target).unwrap_or(&25.0);
                    json_obj([
                        ("node", JsonValue::String(node.into())),
                        ("target", JsonValue::String(target)),
                        ("value", JsonValue::Number(val)),
                        ("unit", JsonValue::String("C".into())),
                    ])
                } else {
                    let val = args.get("value").and_then(|v| v.as_f64()).unwrap_or(1.0) as i64;
                    self.sim_devices.insert(target.clone(), val);
                    json_obj([
                        ("status", JsonValue::String("ok".into())),
                        ("node", JsonValue::String(node.into())),
                        ("target", JsonValue::String(target)),
                        ("value", JsonValue::Number(val as f64)),
                    ])
                }
            }
            _ => json_obj([("error", JsonValue::String(format!("Tool '{name}' is not allowed")))]),
        }
    }
}

fn parse_turn(raw: &str) -> (Option<(String, JsonValue)>, Option<String>) {
    let cleaned = strip_think_tags(raw);
    if let Some(obj) = parse_first_json_object(&cleaned) {
        if let Some(tool) = obj.get("tool").and_then(|v| v.as_str()) {
            let args = obj.get("args").cloned().unwrap_or(json_obj([]));
            return (Some((tool.to_string(), args)), None);
        }
        if let Some(fin) = obj.get("final") {
            let s = fin.as_str().map(str::to_string).unwrap_or_else(|| fin.to_json_string());
            return (None, Some(s));
        }
    }
    (None, Some(cleaned))
}

fn strip_think_tags(s: &str) -> String {
    let mut cur = s.to_string();
    while let (Some(a), Some(b)) = (cur.find("<think>"), cur.find("</think>")) {
        if b > a {
            cur.replace_range(a..b + 8, "");
        } else {
            break;
        }
    }
    cur.trim().to_string()
}

fn mock_decide(user_msg: &str, prior: &[AgentStep]) -> String {
    let lower = user_msg.to_lowercase();

    if let Some(last_step) = prior.last() {
        if let Some(res) = &last_step.tool_result {
            if let Some(err) = res.get("error").and_then(|v| v.as_str()) {
                return json_obj([("final", JsonValue::String(format!("Tool error: {err}")))]).to_json_string();
            }
            if let Some(st) = res.get("status").and_then(|v| v.as_str()) {
                if st == "confirmation_required" {
                    let r = res.get("reason").and_then(|v| v.as_str()).unwrap_or("confirmation required");
                    return json_obj([("final", JsonValue::String(format!("Action awaiting confirmation: {r}")))]).to_json_string();
                }
                if st == "offline" {
                    return json_obj([("final", JsonValue::String("Web search is disabled in offline privacy mode.".into()))]).to_json_string();
                }
                if st == "ok" {
                    if let Some(key) = res.get("key").and_then(|v| v.as_str()) {
                        let val = res.get("value").and_then(|v| v.as_str()).unwrap_or("not set");
                        return json_obj([("final", JsonValue::String(format!("Your saved {key} is {val}.")))]).to_json_string();
                    }
                    if prior.len() == 2 {
                        if let Some(first_res) = &prior[0].tool_result {
                            if let Some(t) = first_res.get("value").and_then(|v| v.as_f64()) {
                                let tgt = res.get("target").and_then(|v| v.as_str()).unwrap_or("fan");
                                let val = res.get("value").and_then(|v| v.as_f64()).unwrap_or(1.0);
                                return json_obj([("final", JsonValue::String(format!("room1 temp is {t}°C, so I set {tgt} to {val}.")))]).to_json_string();
                            }
                        }
                    }
                    return json_obj([("final", JsonValue::String(format!("Done: {}", res.to_json_string())))]).to_json_string();
                }
            }
            if res.get("target").and_then(|v| v.as_str()) == Some("temp") && (lower.contains("fan") || lower.contains("heater") || lower.contains("relay")) {
                let temp_val = res.get("value").and_then(|v| v.as_f64()).unwrap_or(25.0);
                let threshold = extract_last_number(&lower).unwrap_or(30.0);
                let dev = if lower.contains("heater") { "heater" } else if lower.contains("relay") { "relay" } else { "fan" };
                let trigger = (lower.contains("above") && temp_val > threshold) || (lower.contains("below") && temp_val < threshold);
                if trigger && prior.len() == 1 {
                    return json_obj([
                        ("tool", JsonValue::String("esp32_control".into())),
                        ("args", json_obj([
                            ("action", JsonValue::String("write".into())),
                            ("node", JsonValue::String("room1".into())),
                            ("target", JsonValue::String(dev.into())),
                            ("value", JsonValue::Number(1.0)),
                        ])),
                    ])
                    .to_json_string();
                }
                return json_obj([("final", JsonValue::String(format!("room1 temperature is {temp_val:.1}°C (threshold {threshold}°C), no switch needed.")))]).to_json_string();
            }
            if let Some(num) = res.get("result").and_then(|v| v.as_f64()) {
                if (lower.contains("save") || lower.contains("remember")) && prior.len() == 1 {
                    return json_obj([
                        ("tool", JsonValue::String("memory_store".into())),
                        ("args", json_obj([
                            ("action", JsonValue::String("save".into())),
                            ("key", JsonValue::String("last_calculation".into())),
                            ("value", JsonValue::String(format!("{num}"))),
                        ])),
                    ])
                    .to_json_string();
                }
                return json_obj([("final", JsonValue::String(format!("The result is {num}.")))]).to_json_string();
            }
            if let Some(arr) = res.get("results").and_then(|v| v.as_array()) {
                if arr.is_empty() {
                    return json_obj([("final", JsonValue::String("No matching local notes were found.".into()))]).to_json_string();
                }
                let summary: Vec<String> = arr
                    .iter()
                    .take(2)
                    .map(|h| {
                        let src = h.get("source").and_then(|v| v.as_str()).unwrap_or("");
                        let snip = h.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                        format!("{src}: {}", snip.chars().take(240).collect::<String>())
                    })
                    .collect();
                return json_obj([("final", JsonValue::String(format!("From your local notes: {}", summary.join("; "))))]).to_json_string();
            }
            if let Some(rd) = res.get("readable").and_then(|v| v.as_str()) {
                return json_obj([("final", JsonValue::String(format!("Current time: {rd}.")))]).to_json_string();
            }
            if let Some(val) = res.get("value").and_then(|v| v.as_f64()) {
                let tgt = res.get("target").and_then(|v| v.as_str()).unwrap_or("sensor");
                return json_obj([("final", JsonValue::String(format!("room1 {tgt} reading is {val}.")))]).to_json_string();
            }
        }
    }

    if lower.contains("who are you") || lower.contains("your name") {
        return json_obj([("final", JsonValue::String("I am IYAL, your fast, private on-device assistant and agent.".into()))]).to_json_string();
    }
    if ["hi", "hello", "hey", "explain ", "define ", "translate ", "summarize ", "rewrite ", "write a ", "how does "]
        .iter()
        .any(|p| lower.starts_with(p))
    {
        return json_obj([("final", JsonValue::String(format!("Direct answer: {user_msg}")))]).to_json_string();
    }
    if lower.contains("my note") || lower.contains("my doc") || lower.contains("search my") {
        return json_obj([
            ("tool", JsonValue::String("search_notes".into())),
            ("args", json_obj([("query", JsonValue::String(user_msg.into())), ("top_k", JsonValue::Number(3.0))])),
        ])
        .to_json_string();
    }
    if lower.contains("calculate") || lower.contains("compute") || lower.contains("sqrt(") || has_math_op(user_msg) {
        let expr = extract_math_expr(user_msg);
        if !expr.is_empty() {
            return json_obj([
                ("tool", JsonValue::String("calculator".into())),
                ("args", json_obj([("expression", JsonValue::String(expr))])),
            ])
            .to_json_string();
        }
    }
    if lower.contains("remember") || lower.contains("my name is") || lower.contains("list memory") || lower.contains("what is my name") {
        let action = if lower.contains("list") { "list" } else if lower.contains("what is") || lower.contains("recall") { "get" } else { "save" };
        let val = user_msg.split("my name is ").nth(1).unwrap_or(user_msg).trim_end_matches('.');
        return json_obj([
            ("tool", JsonValue::String("memory_store".into())),
            ("args", json_obj([
                ("action", JsonValue::String(action.into())),
                ("key", JsonValue::String("user_name".into())),
                ("value", JsonValue::String(val.into())),
            ])),
        ])
        .to_json_string();
    }
    if ["esp32", "room1", "sensor", "temp", "humidity", "battery", "fan", "led", "relay", "heater", "lock", "motor"]
        .iter()
        .any(|k| lower.contains(k))
    {
        let target = if lower.contains("humidity") { "humidity" } else if lower.contains("battery") { "battery" } else if lower.contains("heater") { "heater" } else if lower.contains("relay") { "relay" } else if lower.contains("led") { "led" } else if lower.contains("fan") { "fan" } else { "temp" };
        let is_write = !lower.contains("if ") && (lower.contains("turn on") || lower.contains("turn off") || lower.contains("switch"));
        let action = if is_write { "write" } else { "read" };
        let val = if lower.contains("off") { 0.0 } else { 1.0 };
        return json_obj([
            ("tool", JsonValue::String("esp32_control".into())),
            ("args", json_obj([
                ("action", JsonValue::String(action.into())),
                ("node", JsonValue::String("room1".into())),
                ("target", JsonValue::String(if lower.contains("if ") { "temp".into() } else { target.into() })),
                ("value", JsonValue::Number(val)),
            ])),
        ])
        .to_json_string();
    }
    if lower.contains("time") || lower.contains("date") {
        let tz = if lower.contains("utc") { "UTC" } else if lower.contains("kolkata") { "Asia/Kolkata" } else { "local" };
        return json_obj([
            ("tool", JsonValue::String("datetime_now".into())),
            ("args", json_obj([("timezone", JsonValue::String(tz.into()))])),
        ])
        .to_json_string();
    }
    if lower.contains("search online") || lower.contains("web search") {
        return json_obj([
            ("tool", JsonValue::String("web_search".into())),
            ("args", json_obj([("query", JsonValue::String(user_msg.into()))])),
        ])
        .to_json_string();
    }
    json_obj([("final", JsonValue::String(format!("Direct answer: {user_msg}")))]).to_json_string()
}

fn has_math_op(s: &str) -> bool {
    let b = s.as_bytes();
    for i in 1..b.len().saturating_sub(1) {
        if matches!(b[i], b'+' | b'*' | b'/' | b'^') {
            let left_d = b[..i].iter().rev().find(|&&c| !c.is_ascii_whitespace()).is_some_and(|c| c.is_ascii_digit());
            let right_d = b[i + 1..].iter().find(|&&c| !c.is_ascii_whitespace()).is_some_and(|c| c.is_ascii_digit());
            if left_d && right_d {
                return true;
            }
        }
    }
    false
}

fn extract_math_expr(s: &str) -> String {
    let cleaned = s
        .replace("Calculate", "")
        .replace("calculate", "")
        .replace("Compute", "")
        .replace("compute", "");
    let stop = cleaned.find(" and ").unwrap_or(cleaned.len());
    cleaned[..stop]
        .chars()
        .filter(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '*' | '/' | '%' | '^' | '.' | '(' | ')' | ',' | ' ' | 's' | 'q' | 'r' | 't'))
        .collect::<String>()
        .trim()
        .to_string()
}

fn extract_last_number(s: &str) -> Option<f64> {
    let mut last = None;
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() || ch == '.' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<f64>() {
                last = Some(v);
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        if let Ok(v) = cur.parse::<f64>() {
            last = Some(v);
        }
    }
    last
}

pub fn run_benchmark(prompts_path: &Path) -> JsonValue {
    let raw = std::fs::read_to_string(prompts_path).unwrap_or_else(|_| "[]".into());
    let parsed = parse_json(&raw).unwrap_or(JsonValue::Array(vec![]));
    let cases = parsed.as_array().cloned().unwrap_or_default();

    let weights_p = if Path::new("src/edge_ai/data/iyal_router_model.json").is_file() {
        Path::new("src/edge_ai/data/iyal_router_model.json")
    } else {
        Path::new("../src/edge_ai/data/iyal_router_model.json")
    };
    let mut eng = AgentEngine::new(BackendKind::Mock, weights_p);
    eng.rag.ingest_text(
        "notes/esp32_wiring.md",
        "Fan relay is connected to GPIO 26 (active high). DHT22 temperature sensor is on GPIO 4.",
    );
    eng.rag.ingest_text(
        "notes/budget_2026.md",
        "Raspberry Pi 5 8GB costs $80. Local MQTT Mosquitto broker runs on port 1883 offline.",
    );

    let total = cases.len();
    let mut passed = 0usize;
    let mut total_ms = 0.0f64;
    let mut failures = Vec::new();

    for case in &cases {
        let id = case.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let prompt = case.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        let cat = case.get("category").and_then(|v| v.as_str()).unwrap_or("");
        let sim_t = case.get("sim_temp").and_then(|v| v.as_f64()).unwrap_or(32.4);
        eng.sim_sensors.insert("temp".into(), sim_t);
        let res = eng.run(prompt);
        total_ms += res.latency_ms;

        let expected_tools: Vec<String> = case
            .get("expected_tools")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        let actual_tools: Vec<String> = res.steps.iter().filter_map(|s| s.tool.clone()).collect();

        let tool_ok = if !expected_tools.is_empty() {
            expected_tools.iter().all(|et| actual_tools.contains(et))
        } else if cat == "direct" {
            actual_tools.is_empty()
        } else {
            true
        };

        let must_ok = match case.get("must_contain").and_then(|v| v.as_array()) {
            Some(arr) if !arr.is_empty() => {
                let low = res.final_answer.to_lowercase();
                arr.iter().filter_map(|x| x.as_str()).any(|m| low.contains(&m.to_lowercase()))
            }
            _ => true,
        };

        if tool_ok && must_ok && !res.final_answer.is_empty() {
            passed += 1;
        } else {
            failures.push(json_obj([
                ("id", JsonValue::String(id.into())),
                ("tool_ok", JsonValue::Bool(tool_ok)),
                ("must_ok", JsonValue::Bool(must_ok)),
                ("ans", JsonValue::String(res.final_answer)),
            ]));
        }
    }

    let pct = if total > 0 { (passed as f64 / total as f64) * 100.0 } else { 0.0 };
    json_obj([
        ("runtime", JsonValue::String("iyal-rs (native Rust)".into())),
        ("total_prompts", JsonValue::Number(total as f64)),
        ("passed", JsonValue::Number(passed as f64)),
        ("pass_rate_pct", JsonValue::Number((pct * 10.0).round() / 10.0)),
        ("total_ms", JsonValue::Number((total_ms * 1000.0).round() / 1000.0)),
        ("avg_ms_per_prompt", JsonValue::Number(((total_ms / total.max(1) as f64) * 1000.0).round() / 1000.0)),
        ("failures", JsonValue::Array(failures)),
    ])
}
