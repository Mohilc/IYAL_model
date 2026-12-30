//! Pure-Rust HTTP/1.1 client and multi-threaded HTTP/SSE Web UI server with interactive confirm.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpStream};
use std::time::Duration;

pub fn is_local_lan_host(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']').to_lowercase();
    if h == "localhost" || h == "127.0.0.1" || h == "::1" || h.ends_with(".local") {
        return true;
    }
    if let Ok(ip) = h.parse::<IpAddr>() {
        return match ip {
            IpAddr::V4(v4) => v4.is_loopback() || v4.is_private(),
            IpAddr::V6(v6) => v6.is_loopback(),
        };
    }
    false
}

pub fn parse_http_url(url: &str) -> Result<(String, u16, String), String> {
    let u = url.trim();
    if u.chars().any(|c| matches!(c, '\r' | '\n' | '\0' | ' ' | '\t')) {
        return Err("URL contains invalid control or whitespace characters".into());
    }
    let rest = u.strip_prefix("http://").ok_or("Only local http:// URLs are supported")?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if host_port.is_empty() || host_port.contains('@') {
        return Err("Invalid or credentialed URL host authority".into());
    }
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse::<u16>().map_err(|_| "Bad port")?),
        None => (host_port.to_string(), 80u16),
    };
    if host.trim().is_empty() {
        return Err("Empty HTTP host".into());
    }
    Ok((host, port, path.to_string()))
}

#[allow(dead_code)]
pub fn http_get_quick(url: &str, timeout_ms: u64) -> Option<(u16, String)> {
    let (host, port, path) = parse_http_url(url).ok()?;
    let addr: std::net::SocketAddr = format!("{host}:{port}").parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(timeout_ms)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(timeout_ms)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut raw_bytes = Vec::new();
    stream.take(4 * 1024 * 1024).read_to_end(&mut raw_bytes).ok()?;
    let raw = String::from_utf8_lossy(&raw_bytes);
    let (head, body) = raw.split_once("\r\n\r\n")?;
    let status = head.lines().next()?.split_whitespace().nth(1)?.parse::<u16>().ok()?;
    Some((status, body.to_string()))
}

#[allow(dead_code)]
pub fn http_post_json(
    url: &str,
    headers: &[(&str, &str)],
    body: &str,
    timeout_s: u64,
) -> Result<(u16, String), String> {
    let (host, port, path) = parse_http_url(url)?;
    let addr = format!("{host}:{port}");
    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("Connect failed ({addr}): {e}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_s)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(timeout_s)));

    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in headers {
        if k.chars().any(|c| matches!(c, '\r' | '\n' | '\0' | ':'))
            || v.chars().any(|c| matches!(c, '\r' | '\n' | '\0'))
        {
            return Err("HTTP header contains invalid control characters".into());
        }
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    req.push_str(body);
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;

    let mut raw_bytes = Vec::new();
    stream
        .take(8 * 1024 * 1024)
        .read_to_end(&mut raw_bytes)
        .map_err(|e| e.to_string())?;
    let raw = String::from_utf8_lossy(&raw_bytes);
    let (head, resp_body) = raw.split_once("\r\n\r\n").ok_or("Malformed HTTP response")?;
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    Ok((status, resp_body.to_string()))
}

/// Stream HTTP lines from Ollama or OpenAI/llama-server chunked/SSE responses for zero-lag TTFT.
#[allow(dead_code)]
pub fn http_post_stream<F>(
    url: &str,
    body: &str,
    timeout_s: u64,
    mut on_line: F,
) -> Result<u16, String>
where
    F: FnMut(&str),
{
    let (host, port, path) = parse_http_url(url)?;
    let addr = format!("{host}:{port}");
    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("Connect failed ({addr}): {e}"))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_s)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(timeout_s)));

    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(body.as_bytes()).map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);

    let mut is_chunked = false;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).is_err() || h.trim().is_empty() {
            break;
        }
        if h.to_lowercase().contains("transfer-encoding") && h.to_lowercase().contains("chunked") {
            is_chunked = true;
        }
    }

    if status != 200 {
        return Ok(status);
    }

    if is_chunked {
        let mut partial = String::new();
        loop {
            let mut size_line = String::new();
            if reader.read_line(&mut size_line).unwrap_or(0) == 0 {
                break;
            }
            let hex = size_line.trim().split(';').next().unwrap_or("");
            let Ok(chunk_len) = usize::from_str_radix(hex, 16) else { break };
            if chunk_len == 0 {
                break;
            }
            let mut buf = vec![0u8; chunk_len];
            if reader.read_exact(&mut buf).is_err() {
                break;
            }
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
            partial.push_str(&String::from_utf8_lossy(&buf));
            while let Some(pos) = partial.find('\n') {
                let line = partial[..pos].trim().to_string();
                partial.drain(..=pos);
                if !line.is_empty() {
                    on_line(&line);
                }
            }
        }
        if !partial.trim().is_empty() {
            on_line(partial.trim());
        }
    } else {
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        on_line(trimmed);
                    }
                }
            }
        }
    }
    Ok(status)
}

#[cfg(feature = "http-ui")]
mod ui_server {
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::agent::{run_benchmark, AgentEngine, BackendKind};
#[cfg(feature = "backend-native")]
use crate::compiler::{auto_optimize_hardware, compile_gguf_to_iyal, IyalProfile};
use crate::evaluator::EvaluatorWeights;
use crate::hardware::list_model_catalog;
use crate::http::{http_get_quick, http_post_stream};
use crate::json::{json_obj, parse_json, JsonValue};
#[cfg(feature = "backend-native")]
use crate::model::{audit_model_security, discovery::discover_all_models, gguf::parse_gguf, inspect_path_record, ModelRegistry};
use crate::retrieval::LocalHttpFeedRetriever;
use crate::router::HybridRouter;
use crate::tensor::CpuFeatures;

#[derive(Default)]
pub struct ConfirmationBroker {
    pending: Mutex<HashMap<String, Arc<(Mutex<Option<bool>>, Condvar)>>>,
}

impl ConfirmationBroker {
    pub fn request(&self, tx: &mpsc::Sender<Option<String>>, tool: &str, args: &JsonValue, reason: &str) -> bool {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let cid = format!("c_{:x}", nanos & 0xffff_ffff);
        let pair = Arc::new((Mutex::new(None), Condvar::new()));
        self.pending.lock().unwrap().insert(cid.clone(), Arc::clone(&pair));

        let ev = json_obj([
            ("type", JsonValue::String("confirm_required".into())),
            ("confirm_id", JsonValue::String(cid.clone())),
            ("tool", JsonValue::String(tool.into())),
            ("args", args.clone()),
            ("reason", JsonValue::String(reason.into())),
        ]);
        let _ = tx.send(Some(format!("data: {}\n\n", ev.to_json_string())));

        let (lock, cvar) = &*pair;
        let guard = lock.lock().unwrap();
        let (res, _) = cvar.wait_timeout_while(guard, Duration::from_secs(45), |v| v.is_none()).unwrap();
        let approved = res.unwrap_or(false);
        self.pending.lock().unwrap().remove(&cid);
        approved
    }

    pub fn resolve(&self, confirm_id: &str, approved: bool) -> bool {
        if let Some(pair) = self.pending.lock().unwrap().get(confirm_id).cloned() {
            let (lock, cvar) = &*pair;
            let mut g = lock.lock().unwrap();
            *g = Some(approved);
            cvar.notify_all();
            return true;
        }
        false
    }
}

pub struct ServerState {
    pub engine: Mutex<AgentEngine>,
    pub broker: ConfirmationBroker,
    pub html: Vec<u8>,
}

pub fn bind_ui_server(engine: AgentEngine, host: &str, port: u16, web_html_path: &Path) -> Result<(TcpListener, u16, Arc<ServerState>), String> {
    let listener = TcpListener::bind((host, port)).map_err(|e| format!("Bind failed: {e}"))?;
    let actual_port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let html = std::fs::read(web_html_path)
        .unwrap_or_else(|_| b"<html><body><h1>IYAL Rust Server</h1></body></html>".to_vec());
    let state = Arc::new(ServerState {
        engine: Mutex::new(engine),
        broker: ConfirmationBroker::default(),
        html,
    });
    Ok((listener, actual_port, state))
}

pub fn serve_listener(listener: TcpListener, state: Arc<ServerState>) {
    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            let st = Arc::clone(&state);
            std::thread::spawn(move || handle_client(stream, st));
        }
    }
}

pub fn serve_ui(engine: AgentEngine, host: &str, port: u16, web_html_path: &Path, open_browser: bool) -> Result<(), String> {
    let (listener, actual_port, state) = bind_ui_server(engine, host, port, web_html_path)?;
    let url_host = if host == "0.0.0.0" { "127.0.0.1" } else { host };
    let url = format!("http://{url_host}:{actual_port}");
    println!("IYAL Rust UI listening at {url} (Ctrl+C to stop)");
    if open_browser {
        open_url_in_browser(&url);
    }
    serve_listener(listener, state);
    Ok(())
}

fn open_url_in_browser(url: &str) {
    #[cfg(windows)]
    {
        let _ = Command::new("cmd").args(["/c", "start", "", url]).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
    #[cfg(all(not(windows), not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
}

pub fn handle_client(mut stream: TcpStream, state: Arc<ServerState>) {
    const MAX_HTTP_BODY_BYTES: usize = 4 * 1024 * 1024;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.len() > 4096 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let (method, path) = (parts[0], parts[1]);

    let mut content_len: usize = 0;
    let mut origin_hdr: Option<String> = None;
    let mut header_count = 0usize;
    loop {
        let mut hline = String::new();
        if reader.read_line(&mut hline).is_err() || hline.trim().is_empty() {
            break;
        }
        header_count += 1;
        if header_count > 64 || hline.len() > 8192 {
            write_http(&mut stream, 400, "application/json", b"{\"error\":\"headers_too_large\"}");
            return;
        }
        if let Some((k, v)) = hline.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = match v.trim().parse::<usize>() {
                    Ok(n) => n,
                    Err(_) => {
                        write_http(&mut stream, 400, "application/json", b"{\"error\":\"invalid_content_length\"}");
                        return;
                    }
                };
            } else if k.trim().eq_ignore_ascii_case("origin") {
                origin_hdr = Some(v.trim().to_string());
            }
        }
    }

    if content_len > MAX_HTTP_BODY_BYTES {
        write_http(&mut stream, 413, "application/json", b"{\"error\":\"payload_too_large\"}");
        return;
    }

    if method == "POST" {
        if let Some(ref orig) = origin_hdr {
            if !is_trusted_origin(orig) {
                write_http(&mut stream, 403, "application/json", b"{\"error\":\"forbidden_cross_origin\"}");
                return;
            }
        }
    }

    let mut body_buf = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body_buf).is_err() {
        return;
    }
    let body_str = String::from_utf8_lossy(&body_buf);

    if method == "GET" && path == "/api/health" {
        write_http(&mut stream, 200, "application/json", b"{\"ok\":true}");
        return;
    }

    if method == "GET" && (path == "/" || path == "/index.html") {
        write_http(&mut stream, 200, "text/html; charset=utf-8", &state.html);
        return;
    }

    if method == "GET" && path == "/api/status" {
        let eng = state.engine.lock().unwrap();
        let payload = json_obj([
            ("ai_name", JsonValue::String("IYAL".into())),
            ("allow_online", JsonValue::Bool(eng.allow_online)),
            ("thinking_mode", JsonValue::String(eng.thinking_mode.clone())),
            (
                "backend",
                json_obj([
                    ("name", JsonValue::String(eng.backend_name().into())),
                    ("kind", JsonValue::String(backend_kind_str(eng.backend).into())),
                    ("model", JsonValue::String(eng.model_name.clone())),
                    ("endpoint", JsonValue::String(eng.endpoint_url.clone())),
                ]),
            ),
            ("device", json_obj([
                ("os_name", JsonValue::String(eng.device.os_name.clone())),
                ("total_ram_gb", JsonValue::Number(eng.device.total_ram_gb)),
                ("available_ram_gb", JsonValue::Number(eng.device.available_ram_gb)),
                ("physical_cores", JsonValue::Number(eng.device.physical_cores as f64)),
                ("logical_cores", JsonValue::Number(eng.device.logical_cores as f64)),
                ("cpu_features", JsonValue::String(CpuFeatures::detect().summary())),
            ])),
            ("recommendation", json_obj([
                ("tier", JsonValue::String(eng.recommendation.tier.as_str().into())),
                ("primary_model", JsonValue::String(eng.recommendation.primary_model.into())),
                ("quant", JsonValue::String(eng.recommendation.quant.into())),
                ("n_ctx", JsonValue::Number(eng.recommendation.n_ctx as f64)),
            ])),
            ("rag_chunks", JsonValue::Number(eng.rag.chunks.len() as f64)),
            ("umm", eng.umm.status_json(&eng.rag)),
            ("evaluation_enabled", JsonValue::Bool(eng.evaluator_config.enabled)),
            ("evaluator_weights", eng.evaluator_config.weights.to_json()),
            ("build_profile", JsonValue::String(crate::build_profile_name().into())),
            ("memory_facts", JsonValue::Object(eng.memory.facts.iter().map(|(k, v)| (k.clone(), JsonValue::String(v.clone()))).collect())),
            ("esp32_room1", eng.esp32.room_status_json("room1")),
        ]);
        write_http(&mut stream, 200, "application/json; charset=utf-8", payload.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/config" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let mut eng = state.engine.lock().unwrap();
        if let Some(bk) = req_json.get("backend").and_then(|v| v.as_str()) {
            eng.backend = parse_backend_kind(bk, BackendKind::Mock);
            if eng.backend == BackendKind::Symbolic && req_json.get("model").is_none() {
                eng.model_name = "tiny-symbolic-fsm".into();
            }
            if req_json.get("endpoint").is_none() {
                eng.endpoint_url = match eng.backend {
                    BackendKind::LlamaServer => "http://127.0.0.1:8080".into(),
                    _ => "http://127.0.0.1:11434".into(),
                };
            }
        }
        if let Some(m) = req_json.get("model").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
            eng.model_name = m.trim().to_string();
        }
        if let Some(ep) = req_json.get("endpoint").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
            match crate::http::parse_http_url(ep.trim()) {
                Ok((host, _, _)) if crate::http::is_local_lan_host(&host) => {
                    eng.endpoint_url = ep.trim().to_string();
                }
                _ => {
                    write_http(&mut stream, 400, "application/json", b"{\"error\":\"invalid_or_non_lan_endpoint\"}");
                    return;
                }
            }
        }
        if let Some(tm) = req_json.get("thinking_mode").and_then(|v| v.as_str()) {
            eng.thinking_mode = tm.to_string();
        }
        if let Some(on) = req_json.get("allow_online").and_then(|v| v.as_bool()) {
            eng.set_online(on);
        }
        if let Some(ev_on) = req_json.get("evaluation_enabled").and_then(|v| v.as_bool()) {
            eng.evaluator_config.enabled = ev_on;
        }
        if let Some(w_obj) = req_json.get("evaluator_weights") {
            if w_obj.as_object().is_some() {
                eng.evaluator_config.weights = EvaluatorWeights::from_json(w_obj);
            }
        }
        let ok = json_obj([
            ("status", JsonValue::String("ok".into())),
            ("backend", JsonValue::String(eng.backend_name().into())),
            ("model", JsonValue::String(eng.model_name.clone())),
            ("evaluation_enabled", JsonValue::Bool(eng.evaluator_config.enabled)),
        ]);
        write_http(&mut stream, 200, "application/json", ok.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/memory" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let action = req_json.get("action").and_then(|v| v.as_str()).unwrap_or("save");
        let key = req_json.get("key").and_then(|v| v.as_str()).unwrap_or("");
        let mut eng = state.engine.lock().unwrap();
        if action == "delete" {
            eng.memory.delete_fact(key);
        } else if !key.trim().is_empty() {
            let val = req_json.get("value").and_then(|v| v.as_str()).unwrap_or("");
            if let Err(err) = eng.memory.save_fact(key, val) {
                let err_json = json_obj([("error", JsonValue::String(err))]).to_json_string();
                write_http(&mut stream, 400, "application/json", err_json.as_bytes());
                return;
            }
        }
        write_http(&mut stream, 200, "application/json", b"{\"status\":\"ok\"}");
        return;
    }

    if method == "POST" && path == "/api/session/clear" {
        let mut eng = state.engine.lock().unwrap();
        if eng.memory.clear_session("web").is_err() {
            write_http(&mut stream, 500, "application/json", b"{\"status\":\"error\",\"error\":\"failed to clear session history\"}");
            return;
        }
        write_http(&mut stream, 200, "application/json", b"{\"status\":\"ok\"}");
        return;
    }

    if method == "POST" && path == "/api/chat" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let msg = req_json.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let res = {
            let mut eng = state.engine.lock().unwrap();
            if let Some(tm) = req_json.get("thinking_mode").and_then(|v| v.as_str()) {
                eng.thinking_mode = tm.to_string();
            }
            if let Some(on) = req_json.get("allow_online").and_then(|v| v.as_bool()) {
                eng.set_online(on);
            }
            if let Some(ev_on) = req_json.get("evaluation_enabled").and_then(|v| v.as_bool()) {
                eng.evaluator_config.enabled = ev_on;
            }
            eng.run(&msg)
        };
        let eval_json = res.evaluation.as_ref().map(|e| e.to_json()).unwrap_or(JsonValue::Null);
        let resp = json_obj([
            ("final_answer", JsonValue::String(res.final_answer)),
            ("route", JsonValue::String(res.route.route.as_str().into())),
            ("retrieval_source", JsonValue::String(res.retrieval_source)),
            ("local_confidence", JsonValue::Number(res.local_confidence)),
            ("tool_calls_made", JsonValue::Number(res.tool_calls_made as f64)),
            ("ttft_ms", JsonValue::Number(res.ttft_ms)),
            ("latency_ms", JsonValue::Number(res.latency_ms)),
            ("tokens_per_sec", JsonValue::Number(res.tokens_per_sec)),
            ("evaluation", eval_json),
        ]);
        write_http(&mut stream, 200, "application/json; charset=utf-8", resp.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/chat/stream" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let msg = req_json.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let (tx, rx) = mpsc::channel::<Option<String>>();
        let st_worker = Arc::clone(&state);
        std::thread::spawn(move || {
            let mut eng = st_worker.engine.lock().unwrap();
            if let Some(tm) = req_json.get("thinking_mode").and_then(|v| v.as_str()) {
                eng.thinking_mode = tm.to_string();
            }
            if let Some(on) = req_json.get("allow_online").and_then(|v| v.as_bool()) {
                eng.set_online(on);
            }
            if let Some(ev_on) = req_json.get("evaluation_enabled").and_then(|v| v.as_bool()) {
                eng.evaluator_config.enabled = ev_on;
            }
            let pre_route = eng.router.classify_with_mode(&msg, &eng.thinking_mode);
            let route_ev = json_obj([
                ("type", JsonValue::String("route".into())),
                ("route", JsonValue::String(pre_route.route.as_str().into())),
                ("use_thinking", JsonValue::Bool(pre_route.use_thinking)),
            ]);
            let _ = tx.send(Some(format!("data: {}\n\n", route_ev.to_json_string())));

            let tx_c = tx.clone();
            let st_c = Arc::clone(&st_worker);
            let mut confirm_cb = move |tool: &str, args: &JsonValue, reason: &str| -> bool {
                st_c.broker.request(&tx_c, tool, args, reason)
            };
            let tx_tok = tx.clone();
            let mut token_cb = move |tok: &str| {
                let ev = json_obj([("type", JsonValue::String("token".into())), ("token", JsonValue::String(tok.into()))]);
                let _ = tx_tok.send(Some(format!("data: {}\n\n", ev.to_json_string())));
            };
            let tx_step = tx.clone();
            let mut step_cb = move |step: usize, tool: &str, args: &JsonValue, res: &JsonValue| {
                let ev = json_obj([
                    ("type", JsonValue::String("step".into())),
                    ("step", JsonValue::Number(step as f64)),
                    ("tool", JsonValue::String(tool.into())),
                    ("args", args.clone()),
                    ("result", res.clone()),
                ]);
                let _ = tx_step.send(Some(format!("data: {}\n\n", ev.to_json_string())));
            };

            let res = eng.run_with_events(&msg, "web", Some(&mut confirm_cb), Some(&mut token_cb), Some(&mut step_cb));
            let eval_json = res.evaluation.as_ref().map(|e| e.to_json()).unwrap_or(JsonValue::Null);
            let eval_ev = json_obj([
                ("type", JsonValue::String("eval".into())),
                ("evaluation", eval_json.clone()),
            ]);
            let _ = tx.send(Some(format!("data: {}\n\n", eval_ev.to_json_string())));
            let done_ev = json_obj([
                ("type", JsonValue::String("done".into())),
                ("final_answer", JsonValue::String(res.final_answer)),
                ("route", JsonValue::String(res.route.route.as_str().into())),
                ("retrieval_source", JsonValue::String(res.retrieval_source)),
                ("local_confidence", JsonValue::Number(res.local_confidence)),
                ("tool_calls_made", JsonValue::Number(res.tool_calls_made as f64)),
                ("ttft_ms", JsonValue::Number(res.ttft_ms)),
                ("latency_ms", JsonValue::Number(res.latency_ms)),
                ("tokens_per_sec", JsonValue::Number(res.tokens_per_sec)),
                ("evaluation", eval_json),
            ]);
            let _ = tx.send(Some(format!("data: {}\n\n", done_ev.to_json_string())));
            let _ = tx.send(None);
        });

        while let Ok(Some(ev)) = rx.recv() {
            if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                break;
            }
        }
        return;
    }

    if method == "POST" && path == "/api/confirm" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let cid = req_json.get("confirm_id").and_then(|v| v.as_str()).unwrap_or("");
        let approved = req_json.get("approved").and_then(|v| v.as_bool()).unwrap_or(false);
        let ok = state.broker.resolve(cid, approved);
        write_http(&mut stream, 200, "application/json", json_obj([("resolved", JsonValue::Bool(ok))]).to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/rag/ingest" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let src = req_json.get("source").and_then(|v| v.as_str()).unwrap_or("notes/web.md");
        if src.contains("..") || src.contains('\0') || src.starts_with('/') || src.starts_with('\\') {
            write_http(&mut stream, 400, "application/json", b"{\"error\":\"invalid_rag_source_path\"}");
            return;
        }
        let content = req_json.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let chunks = state.engine.lock().unwrap().rag.ingest_text(src, content);
        let resp = json_obj([("status", JsonValue::String("ok".into())), ("chunks_added", JsonValue::Number(chunks as f64))]);
        write_http(&mut stream, 200, "application/json", resp.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/esp32/sim" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let node = req_json.get("node").and_then(|v| v.as_str()).unwrap_or("room1");
        let mut eng = state.engine.lock().unwrap();
        if let Some(dev) = req_json.get("device").and_then(|v| v.as_str()) {
            let val = req_json.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0) as i64;
            eng.esp32.sim_devices.entry(node.to_string()).or_default().insert(dev.to_string(), val);
        } else {
            let sensor = req_json.get("sensor").and_then(|v| v.as_str()).unwrap_or("temp");
            let val = req_json.get("value").and_then(|v| v.as_f64()).unwrap_or(25.0);
            eng.esp32.set_sim_sensor(node, sensor, val);
        }
        write_http(&mut stream, 200, "application/json", b"{\"status\":\"ok\"}");
        return;
    }

    if method == "POST" && path == "/api/bench" {
        let (backend, model_opt) = {
            let eng = state.engine.lock().unwrap();
            (eng.backend, Some(eng.model_name.clone()))
        };
        let report = run_benchmark(Path::new("benchmarks/prompts_50.json"), backend, model_opt.as_deref());
        write_http(&mut stream, 200, "application/json", report.to_json_string().as_bytes());
        return;
    }

    if method == "GET" && (path == "/api/hub" || path.starts_with("/api/hub?")) {
        let dev = path
            .split_once("device=")
            .map(|(_, r)| r.split('&').next().unwrap_or("auto"))
            .unwrap_or("auto");
        match crate::model_hub::evaluate_hub_catalog(dev, Path::new(".")) {
            Ok(rep) => write_http(&mut stream, 200, "application/json", rep.to_json_string().as_bytes()),
            Err(e) => write_http(&mut stream, 400, "application/json", json_obj([("error", JsonValue::String(e))]).to_json_string().as_bytes()),
        }
        return;
    }

    if method == "POST" && path == "/api/hub/download" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let id = req_json.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
        let dev = req_json.get("device").and_then(|v| v.as_str()).unwrap_or("auto");
        let force = req_json.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
        match crate::model_hub::download_model_for_hardware(id, dev, Path::new("models/downloads"), force, None) {
            Ok(rep) => write_http(&mut stream, 200, "application/json", rep.to_json_string().as_bytes()),
            Err(e) => write_http(&mut stream, 400, "application/json", json_obj([("error", JsonValue::String(e))]).to_json_string().as_bytes()),
        }
        return;
    }

    if method == "GET" && path == "/api/models" {
        let (active_backend, active_model, endpoint_url, device, rec_primary) = {
            let eng = state.engine.lock().unwrap();
            (
                eng.backend,
                eng.model_name.clone(),
                eng.endpoint_url.clone(),
                eng.device.clone(),
                eng.recommendation.primary_model,
            )
        };
        let ollama_url = ollama_base_url(&endpoint_url, active_backend);
        let (ollama_running, installed_map) = fetch_ollama_tags(&ollama_url);
        let catalog = list_model_catalog(&device);
        let local_ggufs = scan_local_gguf_models(Path::new("models"));

        let mut catalog_tags: Vec<String> = Vec::new();
        let mut model_items: Vec<JsonValue> = Vec::new();

        let rec_tag = catalog
            .iter()
            .find(|c| c.tag == rec_primary && c.fits_system)
            .or_else(|| catalog.iter().find(|c| c.compatibility == "optimal" && is_ollama_tag_installed(&installed_map, c.tag).is_some()))
            .or_else(|| catalog.iter().find(|c| c.compatibility == "optimal"))
            .or_else(|| catalog.iter().find(|c| c.fits_system))
            .map(|c| c.tag)
            .unwrap_or("qwen3.5:0.8b");

        for cm in &catalog {
            catalog_tags.push(cm.tag.to_string());
            let installed_size = is_ollama_tag_installed(&installed_map, cm.tag);
            let installed = installed_size.is_some();
            let size_gb = installed_size.filter(|&s| s > 0.0).unwrap_or(cm.size_hint_gb);
            let active = active_backend == BackendKind::Ollama && is_same_model_tag(&active_model, cm.tag);
            model_items.push(json_obj([
                ("tag", JsonValue::String(cm.tag.into())),
                ("label", JsonValue::String(cm.label.into())),
                ("size_gb", JsonValue::Number(size_gb)),
                ("min_total_ram_gb", JsonValue::Number(cm.min_total_ram_gb)),
                ("ideal_avail_ram_gb", JsonValue::Number(cm.ideal_avail_ram_gb)),
                ("role", JsonValue::String(cm.role.into())),
                ("compatibility", JsonValue::String(cm.compatibility.into())),
                ("fits_system", JsonValue::Bool(cm.fits_system)),
                ("installed", JsonValue::Bool(installed)),
                ("active", JsonValue::Bool(active)),
                ("recommended", JsonValue::Bool(cm.tag == rec_tag)),
                ("source", JsonValue::String("catalog".into())),
            ]));
        }

        let mut custom_tags: Vec<(&String, &f64)> = installed_map
            .iter()
            .filter(|(name, _)| !catalog_tags.iter().any(|ct| is_same_model_tag(name, ct)))
            .collect();
        custom_tags.sort_by(|a, b| a.0.cmp(b.0));

        for (name, &size_gb) in custom_tags {
            let min_ram = ((size_gb * 1.65).max(1.0) * 10.0).round() / 10.0;
            let compatibility = if size_gb * 1.4 <= device.available_ram_gb.max(1.4) && min_ram <= device.total_ram_gb {
                "optimal"
            } else if min_ram <= device.total_ram_gb {
                "tight"
            } else {
                "heavy"
            };
            let fits_system = compatibility != "heavy";
            let active = active_backend == BackendKind::Ollama && is_same_model_tag(&active_model, name);
            model_items.push(json_obj([
                ("tag", JsonValue::String(name.clone())),
                ("label", JsonValue::String(name.clone())),
                ("size_gb", JsonValue::Number(size_gb)),
                ("min_total_ram_gb", JsonValue::Number(min_ram)),
                ("ideal_avail_ram_gb", JsonValue::Number((size_gb * 1.4 * 10.0).round() / 10.0)),
                ("role", JsonValue::String("Custom Installed Ollama Model".into())),
                ("compatibility", JsonValue::String(compatibility.into())),
                ("fits_system", JsonValue::Bool(fits_system)),
                ("installed", JsonValue::Bool(true)),
                ("active", JsonValue::Bool(active)),
                ("recommended", JsonValue::Bool(false)),
                ("source", JsonValue::String("ollama_custom".into())),
            ]));
        }

        let gguf_items: Vec<JsonValue> = local_ggufs
            .into_iter()
            .map(|(name, size_gb)| {
                json_obj([
                    ("name", JsonValue::String(name.clone())),
                    ("path", JsonValue::String(format!("models/{name}"))),
                    ("size_gb", JsonValue::Number(size_gb)),
                    ("active", JsonValue::Bool(active_backend == BackendKind::LlamaServer && active_model == name)),
                ])
            })
            .collect();

        let payload = json_obj([
            ("ollama_running", JsonValue::Bool(ollama_running)),
            ("ollama_endpoint", JsonValue::String(ollama_url)),
            (
                "active_backend",
                JsonValue::String(backend_kind_str(active_backend).into()),
            ),
            ("active_model", JsonValue::String(active_model)),
            ("recommended_tag", JsonValue::String(rec_tag.into())),
            (
                "device",
                json_obj([
                    ("os_name", JsonValue::String(device.os_name)),
                    ("total_ram_gb", JsonValue::Number(device.total_ram_gb)),
                    ("available_ram_gb", JsonValue::Number(device.available_ram_gb)),
                    ("physical_cores", JsonValue::Number(device.physical_cores as f64)),
                    ("logical_cores", JsonValue::Number(device.logical_cores as f64)),
                ]),
            ),
            ("models", JsonValue::Array(model_items)),
            ("local_ggufs", JsonValue::Array(gguf_items)),
        ]);
        write_http(&mut stream, 200, "application/json; charset=utf-8", payload.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/models/select" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let model = req_json.get("model").and_then(|v| v.as_str()).unwrap_or("").trim();
        let backend_str = req_json.get("backend").and_then(|v| v.as_str()).unwrap_or("ollama");
        let mut eng = state.engine.lock().unwrap();
        let target_backend = parse_backend_kind(backend_str, BackendKind::Ollama);
        let valid_native_path = target_backend == BackendKind::Native
            && is_safe_model_path_str(model, &["gguf", "iyal"])
            && Path::new(model).is_file();
        if !valid_native_path && !is_valid_model_tag(model) {
            write_http(&mut stream, 400, "application/json", b"{\"error\":\"invalid_model_tag\"}");
            return;
        }
        eng.backend = target_backend;
        eng.endpoint_url = match eng.backend {
            BackendKind::LlamaServer => "http://127.0.0.1:8080".into(),
            _ => ollama_base_url(&eng.endpoint_url, eng.backend),
        };
        eng.model_name = model.to_string();
        let kind_str = backend_kind_str(eng.backend);
        let ok = json_obj([
            ("status", JsonValue::String("ok".into())),
            ("kind", JsonValue::String(kind_str.into())),
            ("backend", JsonValue::String(eng.backend_name().into())),
            ("model", JsonValue::String(eng.model_name.clone())),
        ]);
        write_http(&mut stream, 200, "application/json", ok.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/models/pull" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let tag = req_json.get("model").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if !is_valid_model_tag(&tag) {
            write_http(&mut stream, 400, "application/json", b"{\"error\":\"invalid_model_tag\"}");
            return;
        }
        let ollama_url = {
            let eng = state.engine.lock().unwrap();
            ollama_base_url(&eng.endpoint_url, eng.backend)
        };
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let init_ev = json_obj([
            ("type", JsonValue::String("progress".into())),
            ("model", JsonValue::String(tag.clone())),
            ("status", JsonValue::String("Connecting to Ollama...".into())),
            ("percent", JsonValue::Number(0.0)),
        ]);
        let _ = write_sse_event(&mut stream, &init_ev);

        let pull_body = json_obj([
            ("name", JsonValue::String(tag.clone())),
            ("stream", JsonValue::Bool(true)),
        ])
        .to_json_string();
        let mut pull_err: Option<String> = None;
        let pull_res = http_post_stream(&format!("{ollama_url}/api/pull"), &pull_body, 600, |line| {
            if let Ok(v) = parse_json(line) {
                if let Some(err) = v.get("error").and_then(|e| e.as_str()) {
                    pull_err = Some(err.to_string());
                    let ev = json_obj([
                        ("type", JsonValue::String("error".into())),
                        ("model", JsonValue::String(tag.clone())),
                        ("error", JsonValue::String(err.into())),
                    ]);
                    let _ = write_sse_event(&mut stream, &ev);
                    return;
                }
                let status = v.get("status").and_then(|s| s.as_str()).unwrap_or("pulling");
                let completed = v.get("completed").and_then(|n| n.as_f64()).unwrap_or(0.0);
                let total = v.get("total").and_then(|n| n.as_f64()).unwrap_or(0.0);
                let percent = if total > 0.0 {
                    ((completed / total) * 100.0).clamp(0.0, 100.0)
                } else if status == "success" {
                    100.0
                } else {
                    -1.0
                };
                let ev = json_obj([
                    ("type", JsonValue::String("progress".into())),
                    ("model", JsonValue::String(tag.clone())),
                    ("status", JsonValue::String(status.into())),
                    ("completed", JsonValue::Number(completed)),
                    ("total", JsonValue::Number(total)),
                    ("percent", JsonValue::Number(percent)),
                ]);
                let _ = write_sse_event(&mut stream, &ev);
            }
        });

        match pull_res {
            Err(e) => {
                let ev = json_obj([
                    ("type", JsonValue::String("error".into())),
                    ("model", JsonValue::String(tag)),
                    ("error", JsonValue::String(e)),
                ]);
                let _ = write_sse_event(&mut stream, &ev);
            }
            Ok(code) if code != 200 => {
                let ev = json_obj([
                    ("type", JsonValue::String("error".into())),
                    ("model", JsonValue::String(tag)),
                    ("error", JsonValue::String(format!("Ollama returned HTTP {code}"))),
                ]);
                let _ = write_sse_event(&mut stream, &ev);
            }
            Ok(_) if pull_err.is_none() => {
                {
                    let mut eng = state.engine.lock().unwrap();
                    eng.backend = BackendKind::Ollama;
                    eng.endpoint_url = ollama_url;
                    eng.model_name = tag.clone();
                }
                let done_ev = json_obj([
                    ("type", JsonValue::String("done".into())),
                    ("model", JsonValue::String(tag)),
                    ("backend", JsonValue::String("ollama".into())),
                ]);
                let _ = write_sse_event(&mut stream, &done_ev);
            }
            Ok(_) => {}
        }
        return;
    }

    #[cfg(feature = "backend-native")]
    if method == "GET" && path == "/api/native/models" {
        let data_dir = {
            let eng = state.engine.lock().unwrap();
            eng.data_dir.clone().unwrap_or_else(|| PathBuf::from(".edge_ai"))
        };
        let reg = ModelRegistry::load(&data_dir);
        let disc = discover_all_models(&[])
            .into_iter()
            .map(|d| {
                json_obj([
                    ("source", JsonValue::String(d.source)),
                    ("display_name", JsonValue::String(d.display_name)),
                    ("path", JsonValue::String(d.path.to_string_lossy().into_owned())),
                    ("size_mb", JsonValue::Number((d.size_bytes as f64) / (1024.0 * 1024.0))),
                    ("gguf_valid", JsonValue::Bool(d.gguf_valid)),
                    ("note", JsonValue::String(d.note)),
                ])
            })
            .collect();
        let reg_arr = reg.models.iter().map(|m| m.to_json()).collect();
        let payload = json_obj([
            ("cpu_features", JsonValue::String(CpuFeatures::detect().summary())),
            ("registry", JsonValue::Array(reg_arr)),
            ("discovered", JsonValue::Array(disc)),
        ]);
        write_http(&mut stream, 200, "application/json; charset=utf-8", payload.to_json_string().as_bytes());
        return;
    }

    #[cfg(feature = "backend-native")]
    if method == "POST" && path == "/api/native/import" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let raw_path = req_json.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
        if !is_safe_model_path_str(raw_path, &["gguf", "iyal"]) {
            write_http(&mut stream, 400, "application/json", b"{\"error\":\"unsafe_or_invalid_model_path\"}");
            return;
        }
        if let Ok(audit) = audit_model_security(Path::new(raw_path)) {
            if audit.get("status").and_then(|v| v.as_str()) != Some("clean") {
                let err = json_obj([
                    ("error", JsonValue::String("model_security_scan_blocked".into())),
                    ("scan", audit),
                ]);
                write_http(&mut stream, 400, "application/json", err.to_json_string().as_bytes());
                return;
            }
        }
        let data_dir = {
            let eng = state.engine.lock().unwrap();
            eng.data_dir.clone().unwrap_or_else(|| PathBuf::from(".edge_ai"))
        };
        match inspect_path_record(Path::new(raw_path)) {
            Ok(rec) => {
                let mut reg = ModelRegistry::load(&data_dir);
                let out = rec.to_json();
                reg.upsert(rec);
                let _ = reg.save();
                write_http(&mut stream, 200, "application/json", out.to_json_string().as_bytes());
            }
            Err(e) => {
                let err = json_obj([("error", JsonValue::String(e))]);
                write_http(&mut stream, 400, "application/json", err.to_json_string().as_bytes());
            }
        }
        return;
    }

    #[cfg(feature = "backend-native")]
    if method == "POST" && path == "/api/native/scan" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let raw_path = req_json.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
        if !is_safe_model_path_str(raw_path, &["gguf", "iyal"]) {
            write_http(&mut stream, 400, "application/json", b"{\"error\":\"unsafe_or_invalid_model_path\"}");
            return;
        }
        match audit_model_security(Path::new(raw_path)) {
            Ok(rep) => write_http(&mut stream, 200, "application/json", rep.to_json_string().as_bytes()),
            Err(e) => {
                let err = json_obj([("error", JsonValue::String(e))]);
                write_http(&mut stream, 400, "application/json", err.to_json_string().as_bytes());
            }
        }
        return;
    }

    #[cfg(feature = "backend-native")]
    if method == "POST" && path == "/api/native/optimize" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let raw_path = req_json.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
        if !is_safe_model_path_str(raw_path, &["gguf"]) {
            write_http(&mut stream, 400, "application/json", b"{\"error\":\"unsafe_or_invalid_model_path\"}");
            return;
        }
        match parse_gguf(Path::new(raw_path), false) {
            Ok(g) => {
                let prof = auto_optimize_hardware(&g);
                let benches = prof
                    .thread_bench_ms
                    .iter()
                    .map(|(t, l, ms)| {
                        json_obj([
                            ("threads", JsonValue::Number(*t as f64)),
                            ("label", JsonValue::String((*l).into())),
                            ("ms", JsonValue::Number(*ms)),
                        ])
                    })
                    .collect();
                let payload = json_obj([
                    ("cpu_features", JsonValue::String(prof.cpu_features)),
                    ("recommended_threads", JsonValue::Number(prof.recommended_threads as f64)),
                    ("kernel", JsonValue::String(format!("{:?}", prof.recommended_kernel))),
                    ("context_length", JsonValue::Number(prof.context_length as f64)),
                    ("kv_cache", JsonValue::String(prof.kv_cache_type)),
                    ("total_est_ram_mb", JsonValue::Number(prof.total_est_ram_mb)),
                    ("benchmarks", JsonValue::Array(benches)),
                ]);
                write_http(&mut stream, 200, "application/json", payload.to_json_string().as_bytes());
            }
            Err(e) => {
                let err = json_obj([("error", JsonValue::String(e))]);
                write_http(&mut stream, 400, "application/json", err.to_json_string().as_bytes());
            }
        }
        return;
    }

    #[cfg(feature = "backend-native")]
    if method == "POST" && path == "/api/native/convert" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let raw_path = req_json.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
        if !is_safe_model_path_str(raw_path, &["gguf"]) {
            write_http(&mut stream, 400, "application/json", b"{\"error\":\"unsafe_or_invalid_model_path\"}");
            return;
        }
        let profile = if req_json.get("profile").and_then(|v| v.as_str()) == Some("portable") {
            IyalProfile::Portable
        } else {
            IyalProfile::Optimized
        };
        let src_p = Path::new(raw_path);
        let out_p = match req_json
            .get("output")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            Some(out_raw) => {
                if !is_safe_model_path_str(out_raw.trim(), &["iyal"]) {
                    write_http(&mut stream, 400, "application/json", b"{\"error\":\"unsafe_output_model_path\"}");
                    return;
                }
                PathBuf::from(out_raw.trim())
            }
            None => src_p.with_extension("iyal"),
        };
        let data_dir = {
            let eng = state.engine.lock().unwrap();
            eng.data_dir.clone().unwrap_or_else(|| PathBuf::from(".edge_ai"))
        };
        match compile_gguf_to_iyal(src_p, &out_p, profile, None) {
            Ok(rep) => {
                if let Ok(rec) = inspect_path_record(&out_p) {
                    let mut reg = ModelRegistry::load(&data_dir);
                    reg.upsert(rec);
                    let _ = reg.save();
                }
                write_http(&mut stream, 200, "application/json", rep.to_json_string().as_bytes());
            }
            Err(e) => {
                let err = json_obj([("error", JsonValue::String(e))]);
                write_http(&mut stream, 400, "application/json", err.to_json_string().as_bytes());
            }
        }
        return;
    }

    if method == "GET" && path == "/api/align/status" {
        let eng = state.engine.lock().unwrap();
        let st = eng.alignment.status_json();
        write_http(&mut stream, 200, "application/json", st.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/align/feedback" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let prompt = req_json.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        let route = req_json.get("route").and_then(|v| v.as_str()).unwrap_or("TOOL");
        let chosen = req_json.get("chosen").and_then(|v| v.as_str()).unwrap_or("");
        let rejected = req_json.get("rejected").and_then(|v| v.as_str());
        let reason = req_json.get("reason").and_then(|v| v.as_str()).unwrap_or("user_feedback");
        let eng = state.engine.lock().unwrap();
        match eng.alignment.record_user_feedback(prompt, route, chosen, rejected, reason) {
            Ok(sample) => write_http(&mut stream, 200, "application/json", sample.to_json().to_json_string().as_bytes()),
            Err(e) => {
                let err = json_obj([("error", JsonValue::String(e))]);
                write_http(&mut stream, 400, "application/json", err.to_json_string().as_bytes());
            }
        }
        return;
    }

    if method == "POST" && path == "/api/align/curate" {
        let mut eng = state.engine.lock().unwrap();
        let w_json = eng.router.weights_json_path.clone();
        let w_bin = eng.router.weights_bin_path.clone();
        match eng.alignment.curate_and_realign_router(
            Path::new("finetune/data"),
            &w_json,
            &w_bin,
            Path::new("benchmarks/router_eval_report_rust.json"),
        ) {
            Ok(rep) => {
                eng.router = HybridRouter::new(&w_json);
                write_http(&mut stream, 200, "application/json", rep.to_json_string().as_bytes());
            }
            Err(e) => {
                let err = json_obj([("error", JsonValue::String(e))]);
                write_http(&mut stream, 400, "application/json", err.to_json_string().as_bytes());
            }
        }
        return;
    }

    if method == "POST" && path == "/api/retrieval/config" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let mut eng = state.engine.lock().unwrap();
        if let Some(th) = req_json.get("local_confidence_threshold").and_then(|v| v.as_f64()) {
            eng.set_local_confidence_threshold(th);
        }
        if let Some(url) = req_json.get("feed_url").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
            match crate::http::parse_http_url(url) {
                Ok((host, _, _)) if crate::http::is_local_lan_host(&host) => {
                    let label = req_json.get("label").and_then(|v| v.as_str()).unwrap_or("custom_feed");
                    eng.register_retriever(Box::new(LocalHttpFeedRetriever::new(label, url)));
                }
                _ => {
                    write_http(&mut stream, 400, "application/json", b"{\"error\":\"invalid_or_non_lan_feed_url\"}");
                    return;
                }
            }
        }
        let ok = json_obj([
            ("status", JsonValue::String("ok".into())),
            ("local_confidence_threshold", JsonValue::Number(eng.retriever.local_confidence_threshold)),
            ("retrievers_count", JsonValue::Number(eng.retriever.retrievers.len() as f64)),
        ]);
        write_http(&mut stream, 200, "application/json", ok.to_json_string().as_bytes());
        return;
    }

    write_http(&mut stream, 404, "application/json", b"{\"error\":\"not_found\"}");
}

fn backend_kind_str(b: BackendKind) -> &'static str {
    match b {
        BackendKind::Mock => "mock",
        BackendKind::Symbolic => "symbolic",
        BackendKind::Native => "native",
        BackendKind::Ollama => "ollama",
        BackendKind::LlamaServer => "llama_server",
    }
}

fn parse_backend_kind(s: &str, default: BackendKind) -> BackendKind {
    match s {
        "mock" => BackendKind::Mock,
        "symbolic" | "tiny" => BackendKind::Symbolic,
        "native" | "iyal" => BackendKind::Native,
        "ollama" => BackendKind::Ollama,
        "llama_server" | "llamacpp" => BackendKind::LlamaServer,
        _ => default,
    }
}

fn is_safe_model_path_str(raw: &str, allowed_exts: &[&str]) -> bool {
    let s = raw.trim();
    if s.is_empty() || s.len() > 512 || s.contains('\0') {
        return false;
    }
    let p = Path::new(s);
    if p.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return false;
    }
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    allowed_exts.iter().any(|&a| a == ext)
}

fn is_trusted_origin(origin: &str) -> bool {
    let stripped = origin
        .trim()
        .strip_prefix("http://")
        .or_else(|| origin.trim().strip_prefix("https://"));
    let Some(rest) = stripped else { return false };
    let host_port = rest.split('/').next().unwrap_or("");
    if host_port.is_empty() || host_port.contains('@') {
        return false;
    }
    let host = host_port
        .rsplit_once(':')
        .map(|(h, _)| h)
        .unwrap_or(host_port);
    crate::http::is_local_lan_host(host)
}

fn is_valid_model_tag(tag: &str) -> bool {
    !tag.is_empty()
        && tag.len() <= 80
        && !tag.contains("..")
        && !tag.starts_with('/')
        && !tag.starts_with(':')
        && tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '-' | '/'))
}

fn ollama_base_url(endpoint: &str, backend: BackendKind) -> String {
    if backend == BackendKind::Ollama && !endpoint.trim().is_empty() {
        endpoint.trim().trim_end_matches('/').to_string()
    } else {
        "http://127.0.0.1:11434".to_string()
    }
}

fn is_same_model_tag(a: &str, b: &str) -> bool {
    a == b || a.strip_suffix(":latest").unwrap_or(a) == b.strip_suffix(":latest").unwrap_or(b)
}

fn is_ollama_tag_installed(installed: &HashMap<String, f64>, tag: &str) -> Option<f64> {
    if let Some(&sz) = installed.get(tag) {
        return Some(sz);
    }
    installed
        .iter()
        .find(|(k, _)| is_same_model_tag(k, tag))
        .map(|(_, &sz)| sz)
}

fn fetch_ollama_tags(base_url: &str) -> (bool, HashMap<String, f64>) {
    let mut map = HashMap::new();
    let Some((200, body)) = http_get_quick(&format!("{base_url}/api/tags"), 400) else {
        return (false, map);
    };
    if let Ok(parsed) = parse_json(&body) {
        if let Some(arr) = parsed.get("models").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                    let bytes = item.get("size").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let gb = (bytes / 1_073_741_824.0 * 100.0).round() / 100.0;
                    map.insert(name.to_string(), gb);
                }
            }
        }
    }
    (true, map)
}

fn scan_local_gguf_models(dir: &Path) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for ent in entries.flatten() {
        let path = ent.path();
        if path.is_file() {
            if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                if ext.eq_ignore_ascii_case("gguf") {
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        let bytes = ent.metadata().map(|m| m.len() as f64).unwrap_or(0.0);
                        let gb = (bytes / 1_073_741_824.0 * 100.0).round() / 100.0;
                        out.push((name.to_string(), gb));
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn write_sse_event(stream: &mut TcpStream, ev: &JsonValue) -> std::io::Result<()> {
    let line = format!("data: {}\n\n", ev.to_json_string());
    stream.write_all(line.as_bytes())?;
    stream.flush()
}

fn write_http(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Error",
    };
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\nCross-Origin-Resource-Policy: same-origin\r\nContent-Security-Policy: default-src 'self' 'unsafe-inline'\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
}
}

#[cfg(feature = "http-ui")]
pub use ui_server::*;
