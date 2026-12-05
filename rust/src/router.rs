//! Ultra-fast hybrid router with zero-parse binary weight loading (`IYALR1`) + JSON fallback.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::json::{parse_json, JsonValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteKind {
    Direct,
    Tool,
    Complex,
}

impl RouteKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            RouteKind::Direct => "DIRECT",
            RouteKind::Tool => "TOOL",
            RouteKind::Complex => "COMPLEX",
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct RouteDecision {
    pub route: RouteKind,
    pub use_thinking: bool,
    pub confidence: f64,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct SparseSoftmaxModel {
    pub classes: Vec<String>,
    pub idf: HashMap<String, f64>,
    pub weights: HashMap<String, Vec<f64>>,
    pub bias: Vec<f64>,
    pub hashed: HashMap<u64, (f32, Vec<f32>)>,
}

pub fn fnv1a_64_parts(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &p in parts {
        for &b in p {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

pub fn build_hashed_table(idf: &HashMap<String, f64>, weights: &HashMap<String, Vec<f64>>) -> HashMap<u64, (f32, Vec<f32>)> {
    let mut hashed = HashMap::with_capacity(weights.len());
    for (feat, w) in weights {
        let idf_v = idf.get(feat).copied().unwrap_or(1.0) as f32;
        let wf32: Vec<f32> = w.iter().map(|&x| x as f32).collect();
        hashed.insert(fnv1a_64_parts(&[feat.as_bytes()]), (idf_v, wf32));
    }
    hashed
}

impl SparseSoftmaxModel {
    pub fn from_maps(
        classes: Vec<String>,
        idf: HashMap<String, f64>,
        weights: HashMap<String, Vec<f64>>,
        bias: Vec<f64>,
    ) -> Self {
        let hashed = build_hashed_table(&idf, &weights);
        Self { classes, idf, weights, bias, hashed }
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let classes: Vec<String> = v
            .get("classes")
            .and_then(|x| x.as_array())
            .ok_or("Missing classes")?
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect();
        let bias: Vec<f64> = v
            .get("bias")
            .and_then(|x| x.as_array())
            .ok_or("Missing bias")?
            .iter()
            .filter_map(|x| x.as_f64())
            .collect();

        let mut idf = HashMap::new();
        if let Some(obj) = v.get("idf").and_then(|x| x.as_object()) {
            for (k, val) in obj {
                if let Some(n) = val.as_f64() {
                    idf.insert(k.clone(), n);
                }
            }
        }

        let mut weights = HashMap::new();
        if let Some(obj) = v.get("weights").and_then(|x| x.as_object()) {
            for (k, arr) in obj {
                if let Some(items) = arr.as_array() {
                    weights.insert(k.clone(), items.iter().filter_map(|x| x.as_f64()).collect());
                }
            }
        }

        Ok(Self::from_maps(classes, idf, weights, bias))
    }

    pub fn predict(&self, text: &str) -> (String, f64) {
        let hashes = extract_ngram_hashes(text);
        let mut counts: HashMap<u64, usize> = HashMap::with_capacity(hashes.len());
        for h in hashes {
            *counts.entry(h).or_insert(0) += 1;
        }

        let mut vec: Vec<(u64, f64)> = Vec::new();
        let mut sq_norm = 0.0;
        for (h, cnt) in &counts {
            if let Some(&(idf_val, _)) = self.hashed.get(h) {
                let v = (1.0 + (*cnt as f64).ln()) * (idf_val as f64);
                sq_norm += v * v;
                vec.push((*h, v));
            }
        }
        let norm = sq_norm.sqrt();
        let mut scores = self.bias.clone();
        if norm > 0.0 {
            for (h, val) in vec {
                let scaled = val / norm;
                if let Some((_, w)) = self.hashed.get(&h) {
                    for (i, &wi) in w.iter().enumerate() {
                        if i < scores.len() {
                            scores[i] += (wi as f64) * scaled;
                        }
                    }
                }
            }
        }

        let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
        let tot: f64 = exps.iter().sum::<f64>().max(1e-12);
        let mut best_idx = 0;
        let mut best_p = -1.0;
        for (i, &e) in exps.iter().enumerate() {
            let p = e / tot;
            if p > best_p {
                best_p = p;
                best_idx = i;
            }
        }
        let label = self.classes.get(best_idx).cloned().unwrap_or_else(|| "TOOL".into());
        (label, best_p)
    }
}

pub fn extract_ngram_hashes(text: &str) -> Vec<u64> {
    let norm: String = text.trim().to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in norm.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }

    let mut hashes = Vec::with_capacity(words.len() * 2 + norm.len() * 2);
    for w in &words {
        hashes.push(fnv1a_64_parts(&[b"w:", w.as_bytes()]));
    }
    for win in words.windows(2) {
        hashes.push(fnv1a_64_parts(&[b"wb:", win[0].as_bytes(), b"_", win[1].as_bytes()]));
    }
    let padded: Vec<char> = format!("^{norm}$").chars().collect();
    let mut tmp = String::with_capacity(16);
    for n in [3usize, 4usize] {
        let prefix = if n == 3 { b"c3:" } else { b"c4:" };
        for win in padded.windows(n) {
            tmp.clear();
            for &ch in win {
                tmp.push(ch);
            }
            hashes.push(fnv1a_64_parts(&[prefix, tmp.as_bytes()]));
        }
    }
    hashes
}

pub fn extract_ngrams(text: &str) -> Vec<String> {
    let norm: String = text.trim().to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
    let mut words = Vec::new();
    let mut cur = String::new();
    for ch in norm.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }

    let mut feats = Vec::with_capacity(words.len() * 2 + norm.len() * 2);
    for w in &words {
        feats.push(format!("w:{w}"));
    }
    for win in words.windows(2) {
        feats.push(format!("wb:{}_{}", win[0], win[1]));
    }
    let padded: Vec<char> = format!("^{norm}$").chars().collect();
    for n in [3usize, 4usize] {
        for win in padded.windows(n) {
            let s: String = win.iter().collect();
            feats.push(format!("c{n}:{s}"));
        }
    }
    feats
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    if *pos + 4 > bytes.len() { return None; }
    let v = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().ok()?);
    *pos += 4;
    Some(v)
}

fn read_u64(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    if *pos + 8 > bytes.len() { return None; }
    let v = u64::from_le_bytes(bytes[*pos..*pos + 8].try_into().ok()?);
    *pos += 8;
    Some(v)
}

fn read_f32(bytes: &[u8], pos: &mut usize) -> Option<f32> {
    if *pos + 4 > bytes.len() { return None; }
    let v = f32::from_le_bytes(bytes[*pos..*pos + 4].try_into().ok()?);
    *pos += 4;
    Some(v)
}

fn read_f64(bytes: &[u8], pos: &mut usize) -> Option<f64> {
    if *pos + 8 > bytes.len() { return None; }
    let v = f64::from_le_bytes(bytes[*pos..*pos + 8].try_into().ok()?);
    *pos += 8;
    Some(v)
}

fn read_model_bin_v2(bytes: &[u8], pos: &mut usize) -> Option<SparseSoftmaxModel> {
    if *pos >= bytes.len() { return None; }
    let n_cls = bytes[*pos] as usize;
    *pos += 1;
    let mut classes = Vec::with_capacity(n_cls);
    for _ in 0..n_cls {
        if *pos >= bytes.len() { return None; }
        let len = bytes[*pos] as usize;
        *pos += 1;
        if *pos + len > bytes.len() { return None; }
        classes.push(std::str::from_utf8(&bytes[*pos..*pos + len]).ok()?.to_string());
        *pos += len;
    }
    let mut bias = Vec::with_capacity(n_cls);
    for _ in 0..n_cls {
        bias.push(read_f32(bytes, pos)? as f64);
    }
    let n_w = read_u32(bytes, pos)? as usize;
    let mut hashed = HashMap::with_capacity(n_w);
    for _ in 0..n_w {
        let hash = read_u64(bytes, pos)?;
        let idf_v = read_f32(bytes, pos)?;
        let scale = read_f32(bytes, pos)?;
        if *pos + n_cls > bytes.len() { return None; }
        let mut w_vec = Vec::with_capacity(n_cls);
        for c in 0..n_cls {
            let q = bytes[*pos + c] as i8;
            w_vec.push((q as f32) * scale);
        }
        *pos += n_cls;
        hashed.insert(hash, (idf_v, w_vec));
    }
    Some(SparseSoftmaxModel {
        classes,
        idf: HashMap::new(),
        weights: HashMap::new(),
        bias,
        hashed,
    })
}

fn read_model_bin(bytes: &[u8], pos: &mut usize) -> Option<SparseSoftmaxModel> {
    let n_cls = read_u32(bytes, pos)? as usize;
    let mut classes = Vec::with_capacity(n_cls);
    for _ in 0..n_cls {
        let len = read_u32(bytes, pos)? as usize;
        if *pos + len > bytes.len() { return None; }
        classes.push(std::str::from_utf8(&bytes[*pos..*pos + len]).ok()?.to_string());
        *pos += len;
    }
    let mut bias = Vec::with_capacity(n_cls);
    for _ in 0..n_cls {
        bias.push(read_f64(bytes, pos)?);
    }
    let n_w = read_u32(bytes, pos)? as usize;
    let mut idf = HashMap::with_capacity(n_w);
    let mut weights = HashMap::with_capacity(n_w);
    for _ in 0..n_w {
        let flen = read_u32(bytes, pos)? as usize;
        if *pos + flen > bytes.len() { return None; }
        let feat = std::str::from_utf8(&bytes[*pos..*pos + flen]).ok()?.to_string();
        *pos += flen;
        let idf_v = read_f64(bytes, pos)?;
        let mut w_vec = Vec::with_capacity(n_cls);
        for _ in 0..n_cls {
            w_vec.push(read_f64(bytes, pos)?);
        }
        idf.insert(feat.clone(), idf_v);
        weights.insert(feat, w_vec);
    }
    Some(SparseSoftmaxModel::from_maps(classes, idf, weights, bias))
}

pub fn load_binary_bundle(path: &Path) -> Option<(SparseSoftmaxModel, SparseSoftmaxModel)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.starts_with(b"IYALR2") {
        let mut pos = 6usize;
        let rm = read_model_bin_v2(&bytes, &mut pos)?;
        let tm = read_model_bin_v2(&bytes, &mut pos)?;
        return Some((rm, tm));
    }
    if bytes.starts_with(b"IYALR1") {
        let mut pos = 6usize;
        let rm = read_model_bin(&bytes, &mut pos)?;
        let tm = read_model_bin(&bytes, &mut pos)?;
        return Some((rm, tm));
    }
    None
}

#[allow(dead_code)]
pub struct HybridRouter {
    pub route_model: OnceLock<Option<SparseSoftmaxModel>>,
    pub tool_model: OnceLock<Option<SparseSoftmaxModel>>,
    pub weights_json_path: PathBuf,
    pub weights_bin_path: PathBuf,
}

impl HybridRouter {
    pub fn new(weights_json_path: &Path) -> Self {
        let weights_bin_path = weights_json_path.with_extension("bin");
        Self {
            route_model: OnceLock::new(),
            tool_model: OnceLock::new(),
            weights_json_path: weights_json_path.to_path_buf(),
            weights_bin_path,
        }
    }

    fn get_route_model(&self) -> Option<&SparseSoftmaxModel> {
        self.route_model
            .get_or_init(|| {
                if let Some((rm, _)) = load_binary_bundle(&self.weights_bin_path) {
                    return Some(rm);
                }
                let raw = std::fs::read_to_string(&self.weights_json_path).ok()?;
                let v = parse_json(&raw).ok()?;
                v.get("route_classifier").and_then(|c| SparseSoftmaxModel::from_json(c).ok())
            })
            .as_ref()
    }

    pub fn classify_with_mode(&self, user_msg: &str, thinking_mode: &str) -> RouteDecision {
        let mut dec = self.classify(user_msg);
        dec.use_thinking = match thinking_mode {
            "on" => true,
            "off" => false,
            _ => dec.route == RouteKind::Complex,
        };
        dec
    }

    pub fn classify(&self, user_msg: &str) -> RouteDecision {
        let trimmed = user_msg.trim();
        let lower = trimmed.to_lowercase();
        let stripped = strip_polite_prefix(&lower);

        let is_complex_kw = (lower.contains("if ") && (lower.contains("then") || lower.contains("turn") || lower.contains("set") || lower.contains("switch")))
            || lower.contains(" and save")
            || lower.contains(" and remember")
            || lower.contains("step by step");

        if !is_complex_kw
            && ["hi", "hello", "hey", "explain ", "define ", "translate ", "summarize ", "rewrite ", "write a ", "how does "]
                .iter()
                .any(|p| stripped.starts_with(p) || stripped == *p)
        {
            return RouteDecision {
                route: RouteKind::Direct,
                use_thinking: false,
                confidence: 0.92,
                reason: "Direct explanation/translation/chat rule.".into(),
            };
        }

        let has_tool = has_tool_signal(&lower);
        if is_complex_kw && (has_tool || lower.split_whitespace().count() > 8) {
            return RouteDecision {
                route: RouteKind::Complex,
                use_thinking: true,
                confidence: 0.92,
                reason: "Multi-step conditional rule.".into(),
            };
        }

        if has_tool {
            return RouteDecision {
                route: RouteKind::Tool,
                use_thinking: false,
                confidence: 0.95,
                reason: "Deterministic tool signal.".into(),
            };
        }

        if let Some(rm) = self.get_route_model() {
            let (lbl, conf) = rm.predict(trimmed);
            if conf >= 0.55 {
                let rk = match lbl.as_str() {
                    "DIRECT" => RouteKind::Direct,
                    "COMPLEX" => RouteKind::Complex,
                    _ => RouteKind::Tool,
                };
                return RouteDecision {
                    route: rk,
                    use_thinking: rk == RouteKind::Complex,
                    confidence: conf,
                    reason: format!("Trained TF-IDF softmax router ({lbl})."),
                };
            }
        }

        if lower.split_whitespace().count() <= 5 {
            RouteDecision {
                route: RouteKind::Direct,
                use_thinking: false,
                confidence: 0.85,
                reason: "Short direct message.".into(),
            }
        } else {
            RouteDecision {
                route: RouteKind::Tool,
                use_thinking: false,
                confidence: 0.6,
                reason: "Fallback single-context tool allowance.".into(),
            }
        }
    }
}

fn strip_polite_prefix(mut s: &str) -> &str {
    loop {
        let before = s;
        for prefix in ["please ", "could you ", "can you ", "iyal, ", "iyal "] {
            if let Some(rest) = s.strip_prefix(prefix) {
                s = rest.trim_start();
            }
        }
        if s == before {
            break;
        }
    }
    s
}

fn has_tool_signal(lower: &str) -> bool {
    let has_math = lower.contains("calculate")
        || lower.contains("compute")
        || lower.contains("sqrt(")
        || contains_binary_math(lower);
    let has_time = ["what time", "current time", "current local time", "today's date", "timezone", "utc", "asia/kolkata"]
        .iter()
        .any(|k| lower.contains(k));
    let has_rag = ["my note", "my notes", "search notes", "my docs", "manual", "pdf"]
        .iter()
        .any(|k| lower.contains(k));
    let has_mem = ["remember that", "my name is", "what is my name", "recall", "list memory", "save preference"]
        .iter()
        .any(|k| lower.contains(k));
    let has_web = ["search online", "web search", "search the web", "look up online"]
        .iter()
        .any(|k| lower.contains(k));
    let has_esp = ["esp32", "room1", "room2", "garage", "sensor", "temp", "humidity", "battery", "fan", "led", "relay", "heater", "lock", "motor", "servo", "pump", "light"]
        .iter()
        .any(|k| contains_word(lower, k));
    has_math || has_time || has_rag || has_mem || has_web || has_esp
}

fn contains_word(hay: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = hay[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || !hay[..abs].chars().last().is_some_and(|c| c.is_ascii_alphanumeric());
        let end = abs + needle.len();
        let right_ok = end == hay.len() || !hay[end..].chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        start = abs + needle.len();
    }
    false
}

fn contains_binary_math(s: &str) -> bool {
    let b = s.as_bytes();
    for i in 1..b.len().saturating_sub(1) {
        if matches!(b[i], b'+' | b'-' | b'*' | b'/' | b'%' | b'^') {
            let left_digit = b[..i].iter().rev().find(|&&c| !c.is_ascii_whitespace()).is_some_and(|c| c.is_ascii_digit());
            let right_digit = b[i + 1..].iter().find(|&&c| !c.is_ascii_whitespace()).is_some_and(|c| c.is_ascii_digit());
            if left_digit && right_digit {
                return true;
            }
        }
    }
    false
}
