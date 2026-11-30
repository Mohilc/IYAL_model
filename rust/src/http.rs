//! Pure-Rust HTTP/1.1 client (Ollama, llama-server, ESP32 LAN) and HTTP/SSE Web UI server.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::agent::{AgentEngine, run_benchmark};
use crate::json::{json_obj, parse_json, JsonValue};

pub fn is_local_lan_host(host: &str) -> bool {
    let h = host.trim().to_lowercase();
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
    let rest = url.strip_prefix("http://").ok_or("Only local http:// URLs are supported")?;
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = match host_port.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse::<u16>().map_err(|_| "Bad port")?),
        None => (host_port.to_string(), 80u16),
    };
    Ok((host, port, path.to_string()))
}

pub fn http_post_json(
    url: &str,
    headers: &[(&str, &str)],
    body: &str,
    timeout_s: u64,
) -> Result<(u16, String), String> {
    let (host, port, path) = parse_http_url(url)?;
    let addr = format!("{host}:{port}");
    let mut stream = TcpStream::connect(&addr).map_err(|e| format!("Connect failed ({addr}): {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_s)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(timeout_s)));

    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(body.as_bytes()).map_err(|e| e.to_string())?;

    let mut raw = String::new();
    stream.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let (head, resp_body) = raw.split_once("\r\n\r\n").ok_or("Malformed HTTP response")?;
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    Ok((status, resp_body.to_string()))
}

pub fn serve_ui(engine: Arc<Mutex<AgentEngine>>, host: &str, port: u16, web_html_path: &Path) -> Result<(), String> {
    let listener = TcpListener::bind((host, port)).map_err(|e| format!("Bind failed: {e}"))?;
    let actual_port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let html_bytes = Arc::new(
        std::fs::read(web_html_path)
            .unwrap_or_else(|_| b"<html><body><h1>IYAL Rust Server</h1></body></html>".to_vec()),
    );
    println!("IYAL Rust UI listening at http://{host}:{actual_port} (Ctrl+C to stop)");

    for conn in listener.incoming() {
        if let Ok(stream) = conn {
            let eng = Arc::clone(&engine);
            let html = Arc::clone(&html_bytes);
            std::thread::spawn(move || handle_client(stream, eng, html));
        }
    }
    Ok(())
}

fn handle_client(mut stream: TcpStream, engine: Arc<Mutex<AgentEngine>>, html: Arc<Vec<u8>>) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let (method, path) = (parts[0], parts[1]);

    let mut content_len: usize = 0;
    loop {
        let mut hline = String::new();
        if reader.read_line(&mut hline).is_err() || hline.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body_buf = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body_buf).is_err() {
        return;
    }
    let body_str = String::from_utf8_lossy(&body_buf);

    if method == "GET" && (path == "/" || path == "/index.html") {
        write_http(&mut stream, 200, "text/html; charset=utf-8", &html);
        return;
    }

    if method == "GET" && path == "/api/status" {
        let eng = engine.lock().unwrap();
        let payload = json_obj([
            ("ai_name", JsonValue::String("IYAL".into())),
            ("allow_online", JsonValue::Bool(eng.allow_online)),
            ("backend", json_obj([("name", JsonValue::String(eng.backend_name().into())), ("model", JsonValue::String(eng.model_name.clone()))])),
            ("device", json_obj([
                ("os_name", JsonValue::String(std::env::consts::OS.into())),
                ("total_ram_gb", JsonValue::Number(0.0)),
                ("available_ram_gb", JsonValue::Number(0.0)),
                ("physical_cores", JsonValue::Number(std::thread::available_parallelism().map(|p| p.get()).unwrap_or(2) as f64)),
                ("logical_cores", JsonValue::Number(std::thread::available_parallelism().map(|p| p.get()).unwrap_or(2) as f64)),
            ])),
            ("recommendation", json_obj([("tier", JsonValue::String("rust-native".into()))])),
            ("rag_chunks", JsonValue::Number(eng.rag.chunks.len() as f64)),
            ("memory_facts", JsonValue::Object(eng.memory.iter().map(|(k, v)| (k.clone(), JsonValue::String(v.clone()))).collect())),
            ("esp32_room1", eng.room1_status_json()),
        ]);
        write_http(&mut stream, 200, "application/json; charset=utf-8", payload.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/chat" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let msg = req_json.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let mut eng = engine.lock().unwrap();
        let res = eng.run(&msg);
        let resp = json_obj([
            ("final_answer", JsonValue::String(res.final_answer)),
            ("route", JsonValue::String(res.route.route.as_str().into())),
            ("tool_calls_made", JsonValue::Number(res.tool_calls_made as f64)),
            ("latency_ms", JsonValue::Number(res.latency_ms)),
            ("tokens_per_sec", JsonValue::Number(res.tokens_per_sec)),
        ]);
        write_http(&mut stream, 200, "application/json; charset=utf-8", resp.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/chat/stream" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let msg = req_json.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let res = {
            let mut eng = engine.lock().unwrap();
            eng.run(&msg)
        };
        let done_ev = json_obj([
            ("type", JsonValue::String("done".into())),
            ("final_answer", JsonValue::String(res.final_answer)),
            ("route", JsonValue::String(res.route.route.as_str().into())),
            ("tool_calls_made", JsonValue::Number(res.tool_calls_made as f64)),
            ("latency_ms", JsonValue::Number(res.latency_ms)),
            ("tokens_per_sec", JsonValue::Number(res.tokens_per_sec)),
        ]);
        let sse = format!("data: {}\n\n", done_ev.to_json_string());
        write_http(&mut stream, 200, "text/event-stream", sse.as_bytes());
        return;
    }

    if method == "POST" && path == "/api/rag/ingest" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let src = req_json.get("source").and_then(|v| v.as_str()).unwrap_or("notes/web.md");
        let content = req_json.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let chunks = {
            let mut eng = engine.lock().unwrap();
            eng.rag.ingest_text(src, content)
        };
        let resp = json_obj([("status", JsonValue::String("ok".into())), ("chunks_added", JsonValue::Number(chunks as f64))]);
        write_http(&mut stream, 200, "application/json", resp.to_json_string().as_bytes());
        return;
    }

    if method == "POST" && path == "/api/esp32/sim" {
        let req_json = parse_json(&body_str).unwrap_or(JsonValue::Null);
        let sensor = req_json.get("sensor").and_then(|v| v.as_str()).unwrap_or("temp");
        let val = req_json.get("value").and_then(|v| v.as_f64()).unwrap_or(25.0);
        {
            let mut eng = engine.lock().unwrap();
            eng.sim_sensors.insert(sensor.to_string(), val);
        }
        write_http(&mut stream, 200, "application/json", b"{\"status\":\"ok\"}");
        return;
    }

    if method == "POST" && path == "/api/bench" {
        let report = run_benchmark(Path::new("benchmarks/prompts_50.json"));
        write_http(&mut stream, 200, "application/json", report.to_json_string().as_bytes());
        return;
    }

    write_http(&mut stream, 404, "application/json", b"{\"error\":\"not_found\"}");
}

fn write_http(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) {
    let hdr = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
}
