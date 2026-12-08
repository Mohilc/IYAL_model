//! Continuous Weight-Alignment & Fine-Tuning Feedback Pipeline (Pure-Rust std).
//!
//! Collects low-confidence telemetry, repaired JSON turns, and human corrections into a
//! structured JSONL feedback queue (`alignment_feedback.jsonl`), then curates leakage-free
//! SFT/DPO/Router datasets and immediately realigns local `IYALR2` router weights.

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::json::{json_obj, parse_json, JsonValue};
use crate::math::{current_unix_secs, format_unix_datetime};
use crate::prompts::SINGLE_CONTEXT_MASTER_PROMPT;
use crate::schema::parse_agent_turn;
#[cfg(feature = "trainer-cli")]
use crate::trainer::{generate_datasets_with_extra, train_and_evaluate};

#[derive(Debug, Clone)]
pub struct AlignmentSample {
    pub timestamp_iso: String,
    pub prompt: String,
    pub route: String,
    pub chosen_json: String,
    pub rejected_json: String,
    pub reason: String,
    pub confidence: f64,
    pub repaired_json: bool,
    pub rating: String, // "approved" | "corrected" | "auto_telemetry"
}

impl AlignmentSample {
    pub fn to_json(&self) -> JsonValue {
        json_obj([
            ("timestamp", JsonValue::String(self.timestamp_iso.clone())),
            ("prompt", JsonValue::String(self.prompt.clone())),
            ("route", JsonValue::String(self.route.clone())),
            ("chosen_json", JsonValue::String(self.chosen_json.clone())),
            ("rejected_json", JsonValue::String(self.rejected_json.clone())),
            ("reason", JsonValue::String(self.reason.clone())),
            ("confidence", JsonValue::Number(self.confidence)),
            ("repaired_json", JsonValue::Bool(self.repaired_json)),
            ("rating", JsonValue::String(self.rating.clone())),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        Some(Self {
            timestamp_iso: v.get("timestamp").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            prompt: v.get("prompt").and_then(|x| x.as_str())?.to_string(),
            route: v.get("route").and_then(|x| x.as_str()).unwrap_or("TOOL").to_string(),
            chosen_json: v.get("chosen_json").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            rejected_json: v.get("rejected_json").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            reason: v.get("reason").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            confidence: v.get("confidence").and_then(|x| x.as_f64()).unwrap_or(0.0),
            repaired_json: v.get("repaired_json").and_then(|x| x.as_bool()).unwrap_or(false),
            rating: v.get("rating").and_then(|x| x.as_str()).unwrap_or("auto_telemetry").to_string(),
        })
    }
}

/// Extensible feedback persistence interface for local JSONL, remote queues, or SQLite stores.
pub trait AlignmentFeedbackSink: Send + Sync {
    fn name(&self) -> &str;
    fn record(&self, sample: &AlignmentSample) -> Result<(), String>;
}

pub struct JsonlFeedbackSink {
    pub path: PathBuf,
}

impl AlignmentFeedbackSink for JsonlFeedbackSink {
    fn name(&self) -> &str {
        "jsonl_feedback_sink"
    }

    fn record(&self, sample: &AlignmentSample) -> Result<(), String> {
        if let Some(p) = self.path.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|e| e.to_string())?;
        writeln!(f, "{}", sample.to_json().to_json_string()).map_err(|e| e.to_string())
    }
}

pub struct AlignmentPipeline {
    pub feedback_path: Option<PathBuf>,
    sink: Option<Box<dyn AlignmentFeedbackSink>>,
}

impl AlignmentPipeline {
    pub fn disabled() -> Self {
        Self { feedback_path: None, sink: None }
    }

    pub fn open(data_dir: &Path) -> Self {
        let p = data_dir.join("alignment_feedback.jsonl");
        Self {
            feedback_path: Some(p.clone()),
            sink: Some(Box::new(JsonlFeedbackSink { path: p })),
        }
    }

    pub fn with_sink(&mut self, sink: Box<dyn AlignmentFeedbackSink>) {
        self.sink = Some(sink);
    }

    pub fn record_user_feedback(
        &self,
        prompt: &str,
        route: &str,
        chosen_json: &str,
        rejected_json: Option<&str>,
        reason: &str,
    ) -> Result<AlignmentSample, String> {
        let raw_chosen = chosen_json.trim();
        if raw_chosen.is_empty() {
            return Err("chosen_json cannot be empty".into());
        }
        let normalized_chosen = if raw_chosen.starts_with('{') {
            raw_chosen.to_string()
        } else {
            json_obj([("final", JsonValue::String(raw_chosen.into()))]).to_json_string()
        };
        let parsed = parse_agent_turn(&normalized_chosen);
        if parsed.repaired || (parsed.tool.is_none() && parsed.final_text.is_none()) {
            return Err("chosen_json must be plain text or strictly valid {\"tool\":...,\"args\":{...}} / {\"final\":\"...\"} JSON".into());
        }
        let safety_audit = crate::safety::audit_training_sample(prompt, &normalized_chosen);
        if !safety_audit.safe {
            let f = &safety_audit.findings[0];
            return Err(format!("Feedback rejected by alignment safety policy [{}]: {}", f.rule, f.detail));
        }
        let normalized_rejected = match rejected_json.map(str::trim).filter(|s| !s.is_empty()) {
            None => String::new(),
            Some(r) if r.starts_with('{') => r.to_string(),
            Some(r) => json_obj([("final", JsonValue::String(r.into()))]).to_json_string(),
        };
        let (_, ts, _, _, _) = format_unix_datetime(current_unix_secs(), "UTC");
        let sample = AlignmentSample {
            timestamp_iso: ts,
            prompt: prompt.trim().to_string(),
            route: route.trim().to_uppercase(),
            chosen_json: normalized_chosen,
            rejected_json: normalized_rejected.clone(),
            reason: reason.trim().to_string(),
            confidence: 1.0,
            repaired_json: false,
            rating: if !normalized_rejected.is_empty() {
                "corrected".into()
            } else {
                "approved".into()
            },
        };
        if let Some(ref s) = self.sink {
            s.record(&sample)?;
        }
        Ok(sample)
    }

    pub fn maybe_capture_auto_telemetry(
        &self,
        prompt: &str,
        route: &str,
        final_answer: &str,
        local_conf: f64,
        repaired_json: bool,
        used_external: bool,
    ) {
        let Some(ref sink) = self.sink else { return };
        // Only log high-signal drift cases: JSON format repair, external fallback retrieval, or low confidence.
        if !repaired_json && !used_external && local_conf >= 0.70 {
            return;
        }
        if prompt.trim().is_empty() || final_answer.trim().is_empty() {
            return;
        }
        let reason = if repaired_json {
            "json_repaired"
        } else if used_external {
            "external_retrieval_augmented"
        } else {
            "low_local_confidence"
        };
        let (_, ts, _, _, _) = format_unix_datetime(current_unix_secs(), "UTC");
        let chosen = json_obj([("final", JsonValue::String(final_answer.chars().take(320).collect()))]).to_json_string();
        let sample = AlignmentSample {
            timestamp_iso: ts,
            prompt: prompt.trim().to_string(),
            route: route.to_string(),
            chosen_json: chosen,
            rejected_json: String::new(),
            reason: reason.into(),
            confidence: (local_conf * 1000.0).round() / 1000.0,
            repaired_json,
            rating: "auto_telemetry".into(),
        };
        let _ = sink.record(&sample);
    }

    pub fn load_samples(&self) -> Vec<AlignmentSample> {
        let Some(ref p) = self.feedback_path else { return Vec::new() };
        let Ok(raw) = std::fs::read_to_string(p) else { return Vec::new() };
        raw.lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| parse_json(l).ok())
            .filter_map(|v| AlignmentSample::from_json(&v))
            .collect()
    }

    pub fn status_json(&self) -> JsonValue {
        let samples = self.load_samples();
        let mut repaired = 0usize;
        let mut sft_ready = 0usize;
        let mut dpo_ready = 0usize;
        for s in &samples {
            if s.repaired_json {
                repaired += 1;
            }
            if !s.chosen_json.trim().is_empty() && matches!(s.rating.as_str(), "approved" | "corrected" | "auto_telemetry") {
                sft_ready += 1;
            }
            if !s.chosen_json.trim().is_empty() && !s.rejected_json.trim().is_empty() {
                dpo_ready += 1;
            }
        }
        json_obj([
            ("feedback_path", JsonValue::String(self.feedback_path.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default())),
            ("total_samples", JsonValue::Number(samples.len() as f64)),
            ("sft_candidates", JsonValue::Number(sft_ready as f64)),
            ("dpo_candidates", JsonValue::Number(dpo_ready as f64)),
            ("repaired_json_events", JsonValue::Number(repaired as f64)),
        ])
    }

    /// Merge verified feedback samples into SFT/DPO/Router training splits and retrain local IYALR2 router.
    pub fn curate_and_realign_router(
        &self,
        dataset_dir: &Path,
        weights_json_out: &Path,
        weights_bin_out: &Path,
        report_out: &Path,
    ) -> Result<JsonValue, String> {
        let samples = self.load_samples();
        let mut seen_prompts = HashSet::new();
        let mut extra_sft = Vec::new();
        let mut extra_dpo = Vec::new();
        let mut extra_rtr = Vec::new();

        for s in &samples {
            let key = s.prompt.trim().to_lowercase();
            if key.is_empty() || !seen_prompts.insert(key) {
                continue;
            }
            let parsed = parse_agent_turn(&s.chosen_json);
            if parsed.repaired || (parsed.tool.is_none() && parsed.final_text.is_none()) {
                continue;
            }
            if matches!(s.rating.as_str(), "approved" | "corrected" | "auto_telemetry") && parsed.final_text.is_some() {
                let sft_row = json_obj([(
                    "messages",
                    JsonValue::Array(vec![
                        json_obj([("role", JsonValue::String("system".into())), ("content", JsonValue::String(SINGLE_CONTEXT_MASTER_PROMPT.into()))]),
                        json_obj([("role", JsonValue::String("user".into())), ("content", JsonValue::String(s.prompt.clone()))]),
                        json_obj([("role", JsonValue::String("assistant".into())), ("content", JsonValue::String(s.chosen_json.clone()))]),
                    ]),
                )]);
                extra_sft.push(sft_row);
            }
            if !s.rejected_json.trim().is_empty() {
                let dpo_row = json_obj([
                    ("prompt", JsonValue::String(format!("<|system|>\n{SINGLE_CONTEXT_MASTER_PROMPT}\n<|user|>\n{}\n<|assistant|>\n", s.prompt))),
                    ("chosen", JsonValue::String(s.chosen_json.clone())),
                    ("rejected", JsonValue::String(s.rejected_json.clone())),
                ]);
                extra_dpo.push(dpo_row);
            }
            if ["DIRECT", "TOOL", "COMPLEX"].contains(&s.route.as_str()) {
                let tool_lbl = parsed.tool.unwrap_or_else(|| "none".into());
                extra_rtr.push((s.prompt.clone(), s.route.clone(), tool_lbl));
            }
        }

        #[cfg(feature = "trainer-cli")]
        {
            let ds_stats = generate_datasets_with_extra(dataset_dir, &extra_sft, &extra_dpo, &extra_rtr)?;
            let router_report = train_and_evaluate(dataset_dir, weights_json_out, weights_bin_out, report_out)?;
            Ok(json_obj([
                ("status", JsonValue::String("realigned".into())),
                ("curated_sft", JsonValue::Number(extra_sft.len() as f64)),
                ("curated_dpo", JsonValue::Number(extra_dpo.len() as f64)),
                ("curated_router", JsonValue::Number(extra_rtr.len() as f64)),
                ("dataset_stats", ds_stats),
                ("router_report", router_report),
            ]))
        }
        #[cfg(not(feature = "trainer-cli"))]
        {
            let _ = (dataset_dir, weights_json_out, weights_bin_out, report_out, extra_sft, extra_dpo, extra_rtr);
            Err("Router curation & retraining requires `trainer-cli` (rebuild with `--features profile-workstation`).".into())
        }
    }
}
