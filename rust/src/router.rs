//! Ultra-fast hybrid router loading trained TF-IDF softmax weights from Python export.

use std::collections::HashMap;
use std::path::Path;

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

pub struct SparseSoftmaxModel {
    pub classes: Vec<String>,
    pub idf: HashMap<String, f64>,
    pub weights: HashMap<String, Vec<f64>>,
    pub bias: Vec<f64>,
}

impl SparseSoftmaxModel {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let classes = v
            .get("classes")
            .and_then(|x| x.as_array())
            .ok_or("Missing classes")?
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect::<Vec<_>>();
        let bias = v
            .get("bias")
            .and_then(|x| x.as_array())
            .ok_or("Missing bias")?
            .iter()
            .filter_map(|x| x.as_f64())
            .collect::<Vec<_>>();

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

        Ok(Self { classes, idf, weights, bias })
    }

    pub fn predict(&self, text: &str) -> (String, f64) {
        let feats = extract_ngrams(text);
        let mut counts: HashMap<String, usize> = HashMap::with_capacity(feats.len());
        for f in feats {
            *counts.entry(f).or_insert(0) += 1;
        }

        let mut vec: Vec<(&str, f64)> = Vec::new();
        let mut sq_norm = 0.0;
        for (feat, cnt) in &counts {
            if let Some(&idf_val) = self.idf.get(feat) {
                let tf = 1.0 + (*cnt as f64).ln();
                let v = tf * idf_val;
                sq_norm += v * v;
                vec.push((feat.as_str(), v));
            }
        }
        let norm = sq_norm.sqrt();
        let mut scores = self.bias.clone();
        if norm > 0.0 {
            for (feat, val) in vec {
                let scaled = val / norm;
                if let Some(w) = self.weights.get(feat) {
                    for (i, &wi) in w.iter().enumerate() {
                        if i < scores.len() {
                            scores[i] += wi * scaled;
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

#[allow(dead_code)]
pub struct HybridRouter {
    pub route_model: Option<SparseSoftmaxModel>,
    pub tool_model: Option<SparseSoftmaxModel>,
}

impl HybridRouter {
    pub fn load(weights_path: &Path) -> Self {
        if let Ok(raw) = std::fs::read_to_string(weights_path) {
            if let Ok(v) = parse_json(&raw) {
                let route_model = v.get("route_classifier").and_then(|c| SparseSoftmaxModel::from_json(c).ok());
                let tool_model = v.get("tool_classifier").and_then(|c| SparseSoftmaxModel::from_json(c).ok());
                return Self { route_model, tool_model };
            }
        }
        Self { route_model: None, tool_model: None }
    }

    pub fn classify(&self, user_msg: &str) -> RouteDecision {
        let trimmed = user_msg.trim();
        let lower = trimmed.to_lowercase();

        // Strip polite prefixes before checking direct explanation/translation verbs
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

        if let Some(rm) = &self.route_model {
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
