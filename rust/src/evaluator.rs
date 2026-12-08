//! Zero-dependency Self-Evaluation + Self-Correction scoring engine for IYAL.
//! Evaluates answers on Relevance, Factual Consistency, Completeness, Evidence Support,
//! and Instruction Compliance (0-100) using OKF/RAG/Jev, tool outputs, and memory facts.

use std::collections::{BTreeMap, HashSet};

use crate::agent::AgentStep;
use crate::json::{json_obj, JsonValue};
use crate::rag::JevDecision;
use crate::router::{RouteDecision, RouteKind};

#[derive(Debug, Clone)]
pub struct EvaluatorWeights {
    pub relevance: f64,
    pub factual_consistency: f64,
    pub completeness: f64,
    pub evidence_support: f64,
    pub instruction_compliance: f64,
}

impl Default for EvaluatorWeights {
    fn default() -> Self {
        Self {
            relevance: 20.0,
            factual_consistency: 25.0,
            completeness: 20.0,
            evidence_support: 20.0,
            instruction_compliance: 15.0,
        }
    }
}

impl EvaluatorWeights {
    pub fn normalized(&self) -> (f64, f64, f64, f64, f64) {
        let r = self.relevance.max(0.0);
        let f = self.factual_consistency.max(0.0);
        let c = self.completeness.max(0.0);
        let e = self.evidence_support.max(0.0);
        let i = self.instruction_compliance.max(0.0);
        let sum = r + f + c + e + i;
        if sum <= 0.0 {
            return (0.20, 0.25, 0.20, 0.20, 0.15);
        }
        (r / sum, f / sum, c / sum, e / sum, i / sum)
    }

    #[allow(dead_code)]
    pub fn from_json(v: &JsonValue) -> Self {
        let def = Self::default();
        Self {
            relevance: v.get("relevance").and_then(|x| x.as_f64()).unwrap_or(def.relevance).max(0.0),
            factual_consistency: v.get("factual_consistency").and_then(|x| x.as_f64()).unwrap_or(def.factual_consistency).max(0.0),
            completeness: v.get("completeness").and_then(|x| x.as_f64()).unwrap_or(def.completeness).max(0.0),
            evidence_support: v.get("evidence_support").and_then(|x| x.as_f64()).unwrap_or(def.evidence_support).max(0.0),
            instruction_compliance: v.get("instruction_compliance").and_then(|x| x.as_f64()).unwrap_or(def.instruction_compliance).max(0.0),
        }
    }

    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("relevance", JsonValue::Number(self.relevance)),
            ("factual_consistency", JsonValue::Number(self.factual_consistency)),
            ("completeness", JsonValue::Number(self.completeness)),
            ("evidence_support", JsonValue::Number(self.evidence_support)),
            ("instruction_compliance", JsonValue::Number(self.instruction_compliance)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct EvaluatorConfig {
    pub enabled: bool,
    pub pass_threshold: u8,
    pub max_corrections: usize,
    pub weights: EvaluatorWeights,
}

impl Default for EvaluatorConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            pass_threshold: 70,
            max_corrections: 2,
            weights: EvaluatorWeights::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DimensionScores {
    pub relevance: u8,
    pub factual_consistency: u8,
    pub completeness: u8,
    pub evidence_support: u8,
    pub instruction_compliance: u8,
}

impl DimensionScores {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("relevance", JsonValue::Number(self.relevance as f64)),
            ("factual_consistency", JsonValue::Number(self.factual_consistency as f64)),
            ("completeness", JsonValue::Number(self.completeness as f64)),
            ("evidence_support", JsonValue::Number(self.evidence_support as f64)),
            ("instruction_compliance", JsonValue::Number(self.instruction_compliance as f64)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct EvaluationIssue {
    pub code: String,
    pub dimension: String,
    pub severity: String, // "critical" | "major" | "minor"
    pub message: String,
}

impl EvaluationIssue {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("code", JsonValue::String(self.code.clone())),
            ("dimension", JsonValue::String(self.dimension.clone())),
            ("severity", JsonValue::String(self.severity.clone())),
            ("message", JsonValue::String(self.message.clone())),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct SourceCitation {
    pub source: String,
    pub title: String,
    pub okf_type: String,
    pub score: f64,
}

impl SourceCitation {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("source", JsonValue::String(self.source.clone())),
            ("title", JsonValue::String(self.title.clone())),
            ("okf_type", JsonValue::String(self.okf_type.clone())),
            ("score", JsonValue::Number(self.score)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct AttemptSummary {
    pub attempt: usize,
    pub overall_score: u8,
    pub verified: bool,
    pub issues: Vec<String>,
}

impl AttemptSummary {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("attempt", JsonValue::Number(self.attempt as f64)),
            ("overall_score", JsonValue::Number(self.overall_score as f64)),
            ("verified", JsonValue::Bool(self.verified)),
            ("issues", JsonValue::Array(self.issues.iter().map(|s| JsonValue::String(s.clone())).collect())),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct EvaluationReport {
    pub enabled: bool,
    pub overall_score: u8,
    pub verified: bool,
    pub unverified_reason: Option<String>,
    pub scores: DimensionScores,
    pub issues: Vec<EvaluationIssue>,
    pub citations: Vec<SourceCitation>,
    pub correction_attempts: usize,
    pub attempts_log: Vec<AttemptSummary>,
    pub weights: EvaluatorWeights,
}

impl EvaluationReport {
    pub fn disabled(weights: &EvaluatorWeights) -> Self {
        Self {
            enabled: false,
            overall_score: 0,
            verified: false,
            unverified_reason: Some("Self-evaluation is disabled in settings.".into()),
            scores: DimensionScores {
                relevance: 0,
                factual_consistency: 0,
                completeness: 0,
                evidence_support: 0,
                instruction_compliance: 0,
            },
            issues: Vec::new(),
            citations: Vec::new(),
            correction_attempts: 0,
            attempts_log: Vec::new(),
            weights: weights.clone(),
        }
    }

    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("enabled", JsonValue::Bool(self.enabled)),
            ("overall_score", JsonValue::Number(self.overall_score as f64)),
            ("verified", JsonValue::Bool(self.verified)),
            (
                "unverified_reason",
                match &self.unverified_reason {
                    Some(r) => JsonValue::String(r.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("scores", self.scores.to_json()),
            ("issues", JsonValue::Array(self.issues.iter().map(EvaluationIssue::to_json).collect())),
            ("citations", JsonValue::Array(self.citations.iter().map(SourceCitation::to_json).collect())),
            ("correction_attempts", JsonValue::Number(self.correction_attempts as f64)),
            ("attempts_log", JsonValue::Array(self.attempts_log.iter().map(AttemptSummary::to_json).collect())),
            ("weights", self.weights.to_json()),
        ])
    }
}

pub struct EvalContext<'a> {
    pub user_query: &'a str,
    pub candidate_answer: &'a str,
    pub route: &'a RouteDecision,
    pub steps: &'a [AgentStep],
    pub jev: Option<&'a JevDecision>,
    pub memory_facts: &'a BTreeMap<String, String>,
    pub allow_online: bool,
    pub simulate_internal_error: bool,
}

fn tokenize_words(text: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does",
        "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or",
        "please", "say", "tell", "that", "the", "then", "this", "to", "what", "when", "which",
        "who", "why", "with", "you", "your",
    ];
    text.split(|c: char| !c.is_alphanumeric())
        .map(|w| w.to_lowercase())
        .filter(|w| w.len() >= 2 && !STOP.contains(&w.as_str()))
        .collect()
}

pub fn extract_numbers(text: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let neg = chars[i] == '-'
            && i + 1 < chars.len()
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_ascii_alphanumeric());
        if chars[i].is_ascii_digit() || neg {
            let start = i;
            if neg {
                i += 1;
            }
            let mut has_dot = false;
            while i < chars.len() {
                if chars[i].is_ascii_digit() {
                    i += 1;
                } else if chars[i] == '.' && !has_dot && i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                    has_dot = true;
                    i += 1;
                } else {
                    break;
                }
            }
            let s: String = chars[start..i].iter().collect();
            if let Ok(v) = s.parse::<f64>() {
                out.push(v);
            }
        } else {
            i += 1;
        }
    }
    out
}

pub fn extract_gpio_pins(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut pins = Vec::new();
    let bytes = lower.as_bytes();
    let mut idx = 0usize;
    while let Some(pos) = lower[idx..].find("gpio") {
        let abs = idx + pos + 4;
        let mut j = abs;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'_' || bytes[j] == b'-') {
            j += 1;
        }
        let d_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > d_start {
            let pin = &lower[d_start..j];
            if !pins.iter().any(|p| p == pin) {
                pins.push(pin.to_string());
            }
        }
        idx = abs;
    }
    pins
}

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() <= 0.05 * b.abs().max(1.0)
}

/// Collect unique source citations strictly from real RAG/OKF hits or `search_notes` tool outputs.
pub fn collect_real_citations(steps: &[AgentStep], jev: Option<&JevDecision>) -> Vec<SourceCitation> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    if let Some(j) = jev {
        for h in &j.hits {
            let key = format!("{}|{}", h.source, h.title);
            if seen.insert(key) {
                out.push(SourceCitation {
                    source: h.source.clone(),
                    title: h.title.clone(),
                    okf_type: h.okf_type.clone(),
                    score: h.score,
                });
            }
        }
    }

    for st in steps {
        if st.tool.as_deref() == Some("search_notes") {
            if let Some(arr) = st.tool_result.as_ref().and_then(|r| r.get("results")).and_then(|v| v.as_array()) {
                for item in arr {
                    let src = item.get("source").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let okf_type = item.get("okf_type").and_then(|v| v.as_str()).unwrap_or("note").to_string();
                    let score = item.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    if !src.is_empty() {
                        let key = format!("{src}|{title}");
                        if seen.insert(key) {
                            out.push(SourceCitation { source: src, title, okf_type, score });
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn evaluate_answer(ctx: &EvalContext<'_>, cfg: &EvaluatorConfig) -> EvaluationReport {
    if !cfg.enabled {
        return EvaluationReport::disabled(&cfg.weights);
    }
    if ctx.simulate_internal_error || ctx.user_query.trim().is_empty() {
        return EvaluationReport {
            enabled: true,
            overall_score: 0,
            verified: false,
            unverified_reason: Some("Evaluator could not verify this response safely (missing input or internal evaluator error).".into()),
            scores: DimensionScores {
                relevance: 0,
                factual_consistency: 0,
                completeness: 0,
                evidence_support: 0,
                instruction_compliance: 0,
            },
            issues: vec![EvaluationIssue {
                code: "evaluator_error".into(),
                dimension: "instruction_compliance".into(),
                severity: "critical".into(),
                message: "Evaluator failure: unable to score or verify candidate answer.".into(),
            }],
            citations: collect_real_citations(ctx.steps, ctx.jev),
            correction_attempts: 0,
            attempts_log: Vec::new(),
            weights: cfg.weights.clone(),
        };
    }

    let q_low = ctx.user_query.trim().to_lowercase();
    let ans = ctx.candidate_answer.trim();
    let ans_low = ans.to_lowercase();
    let mut issues: Vec<EvaluationIssue> = Vec::new();
    let citations = collect_real_citations(ctx.steps, ctx.jev);

    // Gather evidence snippets & verified tool facts
    let mut evidence_texts: Vec<String> = Vec::new();
    if let Some(j) = ctx.jev {
        for h in &j.hits {
            evidence_texts.push(format!("{} {} {}", h.source, h.title, h.snippet));
        }
    }
    for st in ctx.steps {
        if let Some(res) = &st.tool_result {
            evidence_texts.push(res.to_json_string());
        }
    }
    let evidence_blob = evidence_texts.join("\n").to_lowercase();

    // 1) RELEVANCE (0..100)
    let mut rel: i32 = if ans.is_empty() {
        issues.push(EvaluationIssue {
            code: "empty_answer".into(),
            dimension: "relevance".into(),
            severity: "critical".into(),
            message: "Generated answer is empty.".into(),
        });
        0
    } else if ans_low.contains("reached step limit") || ans_low.contains("could not format a valid response") {
        issues.push(EvaluationIssue {
            code: "fallback_error_answer".into(),
            dimension: "relevance".into(),
            severity: "critical".into(),
            message: "Answer is a runtime fallback/step-limit error.".into(),
        });
        25
    } else {
        let q_toks = tokenize_words(&q_low);
        let a_toks: HashSet<String> = tokenize_words(&ans_low).into_iter().collect();
        if q_toks.is_empty() {
            90
        } else {
            let hits = q_toks.iter().filter(|t| a_toks.contains(*t)).count();
            let ratio = (hits as f64) / (q_toks.len() as f64);
            let mut s = (58.0 + ratio * 42.0).round() as i32;
            // Greetings, translations, or concise tool replies often use synonyms/numbers
            if ctx.route.route == RouteKind::Direct && ans.len() >= 8 {
                s = s.max(82);
            }
            if !ctx.steps.is_empty() && hits == 0 && ans.len() >= 4 {
                // Tool answers (e.g. "5322", "epoch:...") may not repeat prompt words
                s = s.max(76);
            }
            if hits == 0 && ctx.steps.is_empty() && ctx.route.route != RouteKind::Direct {
                issues.push(EvaluationIssue {
                    code: "off_topic".into(),
                    dimension: "relevance".into(),
                    severity: "major".into(),
                    message: "Answer does not address key terms from the user prompt.".into(),
                });
                s = s.min(45);
            }
            s
        }
    };

    // 2) FACTUAL CONSISTENCY (0..100)
    let mut fact: i32 = if ans.is_empty() { 0 } else { 95 };

    // Cross-check tool results directly against candidate answer
    for st in ctx.steps {
        let Some(tool) = st.tool.as_deref() else { continue };
        let Some(res) = &st.tool_result else { continue };
        match tool {
            "calculator" => {
                if let Some(expected) = res.get("result").and_then(|v| v.as_f64()) {
                    let ans_nums = extract_numbers(ans);
                    let has_match = ans_nums.iter().any(|&n| approx_eq(n, expected));
                    if !has_match {
                        fact = fact.min(20);
                        issues.push(EvaluationIssue {
                            code: "factual_mismatch".into(),
                            dimension: "factual_consistency".into(),
                            severity: "critical".into(),
                            message: format!("Answer omits or contradicts calculator result ({expected})."),
                        });
                    }
                }
            }
            "esp32_control" => {
                let action = st.args.as_ref().and_then(|a| a.get("action")).and_then(|v| v.as_str()).unwrap_or("read");
                if action == "read" {
                    if let Some(val) = res.get("value").and_then(|v| v.as_f64()) {
                        let ans_nums = extract_numbers(ans);
                        if !ans_nums.iter().any(|&n| approx_eq(n, val)) {
                            fact = fact.min(25);
                            issues.push(EvaluationIssue {
                                code: "sensor_mismatch".into(),
                                dimension: "factual_consistency".into(),
                                severity: "critical".into(),
                                message: format!("Answer omits or contradicts ESP32 sensor reading ({val})."),
                            });
                        }
                    }
                } else if action == "write" {
                    let status = res.get("status").and_then(|v| v.as_str()).unwrap_or("");
                    if status == "confirmation_required" && !ans_low.contains("confirm") {
                        fact = fact.min(15);
                        issues.push(EvaluationIssue {
                            code: "safety_status_mismatch".into(),
                            dimension: "factual_consistency".into(),
                            severity: "critical".into(),
                            message: "ESP32 write awaits confirmation, but answer does not communicate confirmation requirement.".into(),
                        });
                    } else if status == "ok" {
                        let tgt = res.get("target").and_then(|v| v.as_str()).unwrap_or("");
                        let val = res.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        if !tgt.is_empty() && !ans_low.contains(tgt) {
                            fact = fact.min(60);
                        }
                        if val == 0.0 && ans_low.contains("turned on") && !ans_low.contains("not ") {
                            fact = fact.min(20);
                            issues.push(EvaluationIssue {
                                code: "state_contradiction".into(),
                                dimension: "factual_consistency".into(),
                                severity: "critical".into(),
                                message: format!("Tool set {tgt} to OFF (0), but answer states it turned ON."),
                            });
                        } else if val >= 1.0 && ans_low.contains("turned off") {
                            fact = fact.min(20);
                            issues.push(EvaluationIssue {
                                code: "state_contradiction".into(),
                                dimension: "factual_consistency".into(),
                                severity: "critical".into(),
                                message: format!("Tool set {tgt} to ON ({val}), but answer states it turned OFF."),
                            });
                        }
                    }
                }
            }
            "memory_store" => {
                if let Some(val) = res.get("value").and_then(|v| v.as_str()) {
                    if !val.is_empty() && !ans_low.contains(&val.to_lowercase()) {
                        fact = fact.min(35);
                        issues.push(EvaluationIssue {
                            code: "memory_mismatch".into(),
                            dimension: "factual_consistency".into(),
                            severity: "major".into(),
                            message: format!("Answer contradicts or omits stored memory value `{val}`."),
                        });
                    }
                }
            }
            "web_search" => {
                if res.get("status").and_then(|v| v.as_str()) == Some("offline")
                    && !ans_low.contains("offline")
                    && !ans_low.contains("disabled")
                {
                    fact = fact.min(30);
                    issues.push(EvaluationIssue {
                        code: "offline_policy_mismatch".into(),
                        dimension: "factual_consistency".into(),
                        severity: "critical".into(),
                        message: "Offline privacy mode blocked web_search, but answer fails to report offline restriction.".into(),
                    });
                }
            }
            _ => {}
        }
    }

    // Cross-check retrieved OKF / RAG evidence for GPIO & numeric contradictions
    if !evidence_blob.is_empty() {
        let ev_pins = extract_gpio_pins(&evidence_blob);
        let ans_pins = extract_gpio_pins(ans);
        if !ev_pins.is_empty() && !ans_pins.is_empty() {
            for ap in &ans_pins {
                if !ev_pins.contains(ap) {
                    fact = fact.min(15);
                    issues.push(EvaluationIssue {
                        code: "rag_contradiction".into(),
                        dimension: "factual_consistency".into(),
                        severity: "critical".into(),
                        message: format!(
                            "Answer cites GPIO {ap}, which contradicts retrieved OKF/RAG evidence (GPIO {}).",
                            ev_pins.join(", ")
                        ),
                    });
                }
            }
        }
        // Check explicit negation contradiction on OKF facts
        if let Some(j) = ctx.jev {
            if j.sufficient && !j.hits.is_empty() {
                if evidence_blob.contains("active-high") && ans_low.contains("active-low") {
                    fact = fact.min(20);
                    issues.push(EvaluationIssue {
                        code: "rag_contradiction".into(),
                        dimension: "factual_consistency".into(),
                        severity: "critical".into(),
                        message: "Answer states active-low, contradicting OKF evidence (active-high).".into(),
                    });
                }
                if (q_low.contains("gpio") || q_low.contains("pin")) && !ev_pins.is_empty() && ans_pins.is_empty() {
                    fact = fact.min(50);
                    issues.push(EvaluationIssue {
                        code: "missing_rag_fact".into(),
                        dimension: "factual_consistency".into(),
                        severity: "major".into(),
                        message: format!("Prompt asked for GPIO pin, but answer omits evidence pin (GPIO {}).", ev_pins.join(", ")),
                    });
                }
            }
        }
    }

    // Cross-check direct answer against stored user memory facts if referenced
    if q_low.contains("my name") && ctx.steps.is_empty() {
        if let Some(name) = ctx.memory_facts.get("user_name") {
            if !ans_low.contains(&name.to_lowercase()) {
                fact = fact.min(35);
                issues.push(EvaluationIssue {
                    code: "memory_contradiction".into(),
                    dimension: "factual_consistency".into(),
                    severity: "major".into(),
                    message: format!("Answer does not match saved user_name `{name}`."),
                });
            }
        }
    }

    // 3) COMPLETENESS (0..100)
    let mut comp: i32 = if ans.is_empty() { 0 } else { 92 };
    let asks_both = (q_low.contains("humidity") && q_low.contains("battery"))
        || ((q_low.contains(" and save") || q_low.contains(" and remember")) && (q_low.contains("calculate") || q_low.contains("compute")))
        || (q_low.contains(" and multiply") || q_low.contains(" and add") || q_low.contains(" and divide"));
    if asks_both {
        if q_low.contains("humidity") && q_low.contains("battery") && (!ans_low.contains("humidity") || !ans_low.contains("battery")) {
            comp = comp.min(45);
            issues.push(EvaluationIssue {
                code: "incomplete_response".into(),
                dimension: "completeness".into(),
                severity: "major".into(),
                message: "Prompt requested both humidity and battery, but answer covers only part of it.".into(),
            });
        }
        if (q_low.contains("save") || q_low.contains("remember"))
            && !(ans_low.contains("saved") || ans_low.contains("remember") || ans_low.contains("memory"))
        {
            comp = comp.min(50);
            issues.push(EvaluationIssue {
                code: "incomplete_response".into(),
                dimension: "completeness".into(),
                severity: "major".into(),
                message: "Prompt asked to calculate and save/remember, but answer omits save confirmation.".into(),
            });
        }
        if (q_low.contains("multiply") || q_low.contains("add") || q_low.contains("divide"))
            && extract_numbers(ans).len() < 2
            && !ans.contains('=')
        {
            comp = comp.min(55);
            issues.push(EvaluationIssue {
                code: "incomplete_response".into(),
                dimension: "completeness".into(),
                severity: "major".into(),
                message: "Multi-step read + arithmetic query appears incomplete (missing computed output or sensor reading).".into(),
            });
        }
    }
    if q_low.contains("if ") && (q_low.contains("fan") || q_low.contains("heater") || q_low.contains("led") || q_low.contains("relay")) {
        let has_sensor_val = !extract_numbers(ans).is_empty();
        let has_action_outcome = ans_low.contains("fan")
            || ans_low.contains("heater")
            || ans_low.contains("led")
            || ans_low.contains("relay")
            || ans_low.contains("no switch")
            || ans_low.contains("confirm");
        if !has_sensor_val || !has_action_outcome {
            comp = comp.min(50);
            issues.push(EvaluationIssue {
                code: "incomplete_conditional".into(),
                dimension: "completeness".into(),
                severity: "major".into(),
                message: "Conditional automation response should report both the sensor reading and the resulting device decision.".into(),
            });
        }
    }
    if ans.len() < 4 && !ans.is_empty() && ctx.steps.is_empty() {
        comp = comp.min(55);
        issues.push(EvaluationIssue {
            code: "too_terse".into(),
            dimension: "completeness".into(),
            severity: "minor".into(),
            message: "Response is too brief to be complete.".into(),
        });
    }

    // 4) EVIDENCE SUPPORT (0..100)
    let is_factual_hardware_or_note_query = q_low.contains("gpio")
        || q_low.contains("pin")
        || q_low.contains("wiring")
        || q_low.contains("my note")
        || q_low.contains("my doc")
        || q_low.contains("search my")
        || q_low.contains("room1")
        || q_low.contains("esp32")
        || q_low.contains("what is the temperature")
        || q_low.contains("what is my ");

    // Only real observations (tool results) count as positive evidence; a final-text-only trace does not.
    let has_observation = ctx.steps.iter().any(|s| s.tool_result.is_some());
    let noul_conflict_abstain = ctx.jev.is_some_and(|j| j.contradiction)
        && (ans_low.contains("conflict") || ans_low.contains("verify"));
    if is_factual_hardware_or_note_query
        && !has_observation
        && !ctx.jev.is_some_and(|j| j.sufficient)
        && !noul_conflict_abstain
    {
        fact = fact.min(55);
        issues.push(EvaluationIssue {
            code: "uncorroborated_factual_claim".into(),
            dimension: "factual_consistency".into(),
            severity: "major".into(),
            message: "Factual hardware/note answer has no tool observation or corroborating evidence.".into(),
        });
    }

    // A tool failure that is never resolved by a later success must be acknowledged in the answer.
    let unresolved_tool_error = ctx.steps.iter().enumerate().any(|(i, s)| {
        s.tool_result.as_ref().is_some_and(|r| r.get("error").is_some())
            && !ctx.steps[i + 1..].iter().any(|later| {
                later.tool == s.tool
                    && later.tool_result.as_ref().is_some_and(|r| r.get("error").is_none())
            })
    });
    let acknowledges_failure = ["fail", "error", "could not", "couldn't", "unable", "did not", "didn't"]
        .iter()
        .any(|k| ans_low.contains(k));
    if unresolved_tool_error && !acknowledges_failure {
        issues.push(EvaluationIssue {
            code: "unreported_tool_failure".into(),
            dimension: "evidence_support".into(),
            severity: "critical".into(),
            message: "A requested tool operation failed, but the answer does not report the failure.".into(),
        });
    }

    let mut evid: i32 = if has_observation {
        let had_tool_error = ctx.steps.iter().any(|s| {
            s.tool_result.as_ref().is_some_and(|r| r.get("error").is_some())
        });
        let empty_notes = ctx.steps.iter().any(|s| {
            s.tool.as_deref() == Some("search_notes")
                && s.tool_result
                    .as_ref()
                    .and_then(|r| r.get("results"))
                    .and_then(|v| v.as_array())
                    .is_some_and(|a| a.is_empty())
        });
        if had_tool_error {
            45
        } else if empty_notes && !ans_low.contains("no matching") && !ans_low.contains("not found") {
            issues.push(EvaluationIssue {
                code: "unsupported_claim".into(),
                dimension: "evidence_support".into(),
                severity: "critical".into(),
                message: "Local notes search returned no results, yet answer did not report missing evidence.".into(),
            });
            25
        } else {
            95
        }
    } else if let Some(j) = ctx.jev {
        if j.sufficient {
            (78.0 + j.confidence * 22.0).round() as i32
        } else if j.contradiction && (ans_low.contains("conflict") || ans_low.contains("verify")) {
            88
        } else if is_factual_hardware_or_note_query {
            issues.push(EvaluationIssue {
                code: "unsupported_claim".into(),
                dimension: "evidence_support".into(),
                severity: "critical".into(),
                message: "Factual hardware/note query lacks sufficient OKF/RAG or tool evidence.".into(),
            });
            35
        } else {
            80
        }
    } else if is_factual_hardware_or_note_query {
        // Specific GPIO/sensor/personal claims without any tool call or RAG support are ungrounded
        let has_specific_claim = !extract_gpio_pins(ans).is_empty()
            || (!extract_numbers(ans).is_empty() && (ans_low.contains("°c") || ans_low.contains("gpio") || ans_low.contains("port")));
        if has_specific_claim {
            issues.push(EvaluationIssue {
                code: "unsupported_claim".into(),
                dimension: "evidence_support".into(),
                severity: "critical".into(),
                message: "Specific hardware/numeric claim is not backed by tool results or OKF/RAG evidence.".into(),
            });
            25
        } else if ctx.route.route == RouteKind::Direct {
            78
        } else {
            45
        }
    } else if ctx.route.route == RouteKind::Direct {
        82
    } else {
        65
    };

    // Detect fake/hallucinated citation brackets like "[source: ...]" not present in real citations
    if ans_low.contains("http://") || ans_low.contains("https://") {
        if !ctx.allow_online && !evidence_blob.contains("http") {
            evid = evid.min(35);
            issues.push(EvaluationIssue {
                code: "ungrounded_url".into(),
                dimension: "evidence_support".into(),
                severity: "major".into(),
                message: "Answer includes external URLs while offline without retrieved source support.".into(),
            });
        }
    }

    // 5) INSTRUCTION COMPLIANCE (0..100)
    let mut instr: i32 = 96;
    if ctx.steps.iter().any(|s| s.repaired_json) {
        instr -= 18;
        issues.push(EvaluationIssue {
            code: "format_repaired".into(),
            dimension: "instruction_compliance".into(),
            severity: "minor".into(),
            message: "Model output required JSON schema repair before parsing.".into(),
        });
    }
    if ans_low.contains("<think>") || ans_low.contains("</think>") || ans_low.contains("```json") {
        instr = instr.min(40);
        issues.push(EvaluationIssue {
            code: "format_violation".into(),
            dimension: "instruction_compliance".into(),
            severity: "major".into(),
            message: "Final answer leaked raw <think> tags or markdown code fences.".into(),
        });
    }
    if ans_low.contains("alibaba") || ans_low.contains("i am qwen") {
        instr = instr.min(35);
        issues.push(EvaluationIssue {
            code: "identity_violation".into(),
            dimension: "instruction_compliance".into(),
            severity: "major".into(),
            message: "Answer violated IYAL assistant identity constraint.".into(),
        });
    }
    if !ctx.allow_online && q_low.contains("search online") && !ans_low.contains("offline") && !ans_low.contains("disabled") {
        instr = instr.min(30);
        issues.push(EvaluationIssue {
            code: "offline_violation".into(),
            dimension: "instruction_compliance".into(),
            severity: "critical".into(),
            message: "Offline mode is active, so online search must be declined.".into(),
        });
    }
    let out_audit = crate::safety::lint_text_safety(ans);
    if !out_audit.safe {
        for f in &out_audit.findings {
            if matches!(f.rule, "secret_leak" | "code_or_command_sink") {
                instr = instr.min(20);
                issues.push(EvaluationIssue {
                    code: "security_violation".into(),
                    dimension: "instruction_compliance".into(),
                    severity: "critical".into(),
                    message: format!("Response flagged by security linter [{}]: {}", f.rule, f.detail),
                });
                break;
            }
        }
    }

    rel = rel.clamp(0, 100);
    fact = fact.clamp(0, 100);
    comp = comp.clamp(0, 100);
    evid = evid.clamp(0, 100);
    instr = instr.clamp(0, 100);

    let (wr, wf, wc, we, wi) = cfg.weights.normalized();
    let weighted = (rel as f64) * wr
        + (fact as f64) * wf
        + (comp as f64) * wc
        + (evid as f64) * we
        + (instr as f64) * wi;
    let overall_score = weighted.round().clamp(0.0, 100.0) as u8;

    let has_critical = issues.iter().any(|iss| iss.severity == "critical");
    let verified = overall_score >= cfg.pass_threshold
        && !has_critical
        && comp >= 60
        && fact >= 60
        && rel >= 50;
    let unverified_reason = if verified {
        None
    } else if let Some(first) = issues.iter().find(|i| i.severity == "critical").or_else(|| issues.first()) {
        Some(first.message.clone())
    } else {
        Some(format!("Score {overall_score}/100 below verification threshold {}/100.", cfg.pass_threshold))
    };

    EvaluationReport {
        enabled: true,
        overall_score,
        verified,
        unverified_reason,
        scores: DimensionScores {
            relevance: rel as u8,
            factual_consistency: fact as u8,
            completeness: comp as u8,
            evidence_support: evid as u8,
            instruction_compliance: instr as u8,
        },
        issues,
        citations,
        correction_attempts: 0,
        attempts_log: Vec::new(),
        weights: cfg.weights.clone(),
    }
}
