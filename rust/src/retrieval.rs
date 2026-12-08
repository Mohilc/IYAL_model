//! Extensible Confidence-Gated External & Real-Time Retrieval Pipeline (Pure-Rust std).
//!
//! Queries local OKF + Jev knowledge first (0 ms, fully private). Invokes registered
//! `ExternalRetriever` plugins ONLY when `local_confidence < local_confidence_threshold`,
//! keeping SLM weights static and tiny while staying current on real-time/future facts.

use std::process::Command;

use crate::http::http_get_quick;
use crate::json::{parse_json, JsonValue};
use crate::math::{current_unix_secs, format_unix_datetime};
use crate::rag::{JevDecision, LocalRagStore, RagHit};
use crate::router::RouteKind;
use crate::safety::{lint_text_safety, sanitize_prompt_fragment};

#[derive(Debug, Clone)]
pub struct ExternalDoc {
    pub source: String,
    pub title: String,
    pub snippet: String,
    pub timestamp_iso: String,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct RetrievalOutcome {
    pub used_external: bool,
    pub source_label: String,
    pub local_confidence: f64,
    pub threshold: f64,
    pub jev: JevDecision,
    pub external_docs: Vec<ExternalDoc>,
    pub ingested_chunks: usize,
}

/// Extensible plugin boundary for real-time feeds, enterprise APIs, or web search backends.
pub trait ExternalRetriever: Send + Sync {
    fn name(&self) -> &str;
    fn is_remote(&self) -> bool {
        true
    }
    fn fetch(&self, query: &str, max_results: usize) -> Result<Vec<ExternalDoc>, String>;
}

pub fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(*b as char),
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

/// Queries local/LAN HTTP JSON endpoints via pure-Rust TCP sockets (0 external crates).
/// Supports `{ "title": "...", "snippet": "..." }`, `{ "results": [...] }`, or `[ ... ]`.
pub struct LocalHttpFeedRetriever {
    pub label: String,
    pub endpoint_base: String,
    pub timeout_ms: u64,
}

impl LocalHttpFeedRetriever {
    pub fn new(label: impl Into<String>, endpoint_base: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            endpoint_base: endpoint_base.into(),
            timeout_ms: 800,
        }
    }
}

impl ExternalRetriever for LocalHttpFeedRetriever {
    fn name(&self) -> &str {
        &self.label
    }

    fn is_remote(&self) -> bool {
        false
    }

    fn fetch(&self, query: &str, max_results: usize) -> Result<Vec<ExternalDoc>, String> {
        let base = self.endpoint_base.trim().trim_end_matches('/');
        if base.is_empty() {
            return Ok(Vec::new());
        }
        let sep = if base.contains('?') { '&' } else { '?' };
        let url = format!("{base}{sep}q={}", percent_encode(query));
        let (status, body) = http_get_quick(&url, self.timeout_ms)
            .ok_or_else(|| format!("Feed '{}' unavailable at {base}", self.label))?;
        if status != 200 {
            return Err(format!("Feed '{}' returned HTTP {status}", self.label));
        }
        let val = parse_json(&body)?;
        let (ts, _, _, _, _) = format_unix_datetime(current_unix_secs(), "UTC");
        let mut docs = Vec::new();
        let items: Vec<&JsonValue> = if let Some(arr) = val.as_array() {
            arr.iter().collect()
        } else if let Some(arr) = val.get("results").and_then(|v| v.as_array()) {
            arr.iter().collect()
        } else if val.as_object().is_some() {
            vec![&val]
        } else {
            Vec::new()
        };
        for item in items.into_iter().take(max_results.max(1)) {
            let title = item
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or(&self.label)
                .to_string();
            let snippet = item
                .get("snippet")
                .or_else(|| item.get("extract"))
                .or_else(|| item.get("summary"))
                .or_else(|| item.get("content"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if !snippet.is_empty() {
                let snip_audit = lint_text_safety(&snippet);
                let title_audit = lint_text_safety(&title);
                if !snip_audit.safe || !title_audit.safe {
                    continue;
                }
                docs.push(ExternalDoc {
                    source: item
                        .get("url")
                        .or_else(|| item.get("source"))
                        .and_then(|v| v.as_str())
                        .unwrap_or(base)
                        .to_string(),
                    title: sanitize_prompt_fragment(&title),
                    snippet: sanitize_prompt_fragment(&snippet).chars().take(360).collect(),
                    timestamp_iso: ts.clone(),
                    score: item.get("score").and_then(|v| v.as_f64()).unwrap_or(0.85),
                });
            }
        }
        Ok(docs)
    }
}

/// Fetches live HTTPS context from public DuckDuckGo/Wikipedia JSON APIs when online search is explicitly enabled.
pub struct OnlineWebApiRetriever;

impl OnlineWebApiRetriever {
    fn curl_json(url: &str) -> Option<JsonValue> {
        let out = Command::new("curl")
            .args(["-sL", "--max-time", "4", "--max-filesize", "524288", "-A", "IYAL-Edge-Agent/2.0", url])
            .output()
            .ok()?;
        if !out.status.success() || out.stdout.len() > 524_288 {
            return None;
        }
        let txt = String::from_utf8_lossy(&out.stdout);
        parse_json(&txt).ok()
    }
}

impl ExternalRetriever for OnlineWebApiRetriever {
    fn name(&self) -> &str {
        "online_web_api"
    }

    fn fetch(&self, query: &str, max_results: usize) -> Result<Vec<ExternalDoc>, String> {
        let enc = percent_encode(query);
        let (ts, _, _, _, _) = format_unix_datetime(current_unix_secs(), "UTC");
        let mut docs = Vec::new();

        // 1. DuckDuckGo Instant Answer JSON API
        if let Some(ddg) = Self::curl_json(&format!("https://api.duckduckgo.com/?q={enc}&format=json&no_html=1&skip_disambig=1")) {
            let abs = ddg.get("AbstractText").and_then(|v| v.as_str()).unwrap_or("").trim();
            if !abs.is_empty() {
                let heading = ddg.get("Heading").and_then(|v| v.as_str()).unwrap_or(query);
                let src = ddg.get("AbstractURL").and_then(|v| v.as_str()).unwrap_or("https://duckduckgo.com");
                docs.push(ExternalDoc {
                    source: src.to_string(),
                    title: heading.to_string(),
                    snippet: abs.chars().take(360).collect(),
                    timestamp_iso: ts.clone(),
                    score: 0.80,
                });
            }
            if let Some(topics) = ddg.get("RelatedTopics").and_then(|v| v.as_array()) {
                for t in topics {
                    if docs.len() >= max_results {
                        break;
                    }
                    if let Some(txt) = t.get("Text").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
                        let url = t.get("FirstURL").and_then(|v| v.as_str()).unwrap_or("https://duckduckgo.com");
                        docs.push(ExternalDoc {
                            source: url.to_string(),
                            title: query.to_string(),
                            snippet: txt.chars().take(300).collect(),
                            timestamp_iso: ts.clone(),
                            score: 0.72,
                        });
                    }
                }
            }
        }

        // 2. Wikipedia OpenSearch / Query extracts fallback for crisp encyclopedic facts
        if docs.is_empty() {
            let wp_url = format!(
                "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={enc}&utf8=&format=json&srlimit={}",
                max_results.clamp(1, 3)
            );
            if let Some(wp) = Self::curl_json(&wp_url) {
                if let Some(arr) = wp.get("query").and_then(|q| q.get("search")).and_then(|s| s.as_array()) {
                    for hit in arr.iter().take(max_results.max(1)) {
                        let title = hit.get("title").and_then(|v| v.as_str()).unwrap_or(query);
                        let raw_snip = hit.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                        let clean_snip = strip_html_tags(raw_snip);
                        if !clean_snip.is_empty() {
                            docs.push(ExternalDoc {
                                source: format!("https://en.wikipedia.org/wiki/{}", percent_encode(title)),
                                title: title.to_string(),
                                snippet: clean_snip.chars().take(320).collect(),
                                timestamp_iso: ts.clone(),
                                score: 0.75,
                            });
                        }
                    }
                }
            }
        }

        Ok(docs)
    }
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.replace("&quot;", "\"").replace("&amp;", "&").replace("&#039;", "'")
}

/// Orchestrates local-first Jev retrieval and falls back to registered external providers ONLY when local confidence < threshold.
pub struct ConfidenceGatedRetriever {
    pub local_confidence_threshold: f64,
    pub auto_cache_external: bool,
    pub retrievers: Vec<Box<dyn ExternalRetriever>>,
}

impl Default for ConfidenceGatedRetriever {
    fn default() -> Self {
        Self {
            local_confidence_threshold: 0.56,
            auto_cache_external: true,
            retrievers: vec![Box::new(OnlineWebApiRetriever)],
        }
    }
}

impl ConfidenceGatedRetriever {
    pub fn register(&mut self, retriever: Box<dyn ExternalRetriever>) {
        self.retrievers.insert(0, retriever);
    }

    pub fn should_attempt_external(&self, query: &str, route_kind: RouteKind, local_conf: f64) -> bool {
        if local_conf >= self.local_confidence_threshold {
            return false;
        }
        let lower = query.trim().to_lowercase();
        if matches!(lower.trim_end_matches('!'), "hi" | "hello" | "hey" | "ok" | "thanks") {
            return false;
        }
        let looks_like_chat_rewrite = ["translate ", "rewrite ", "write a "]
            .iter()
            .any(|p| lower.starts_with(p));
        if looks_like_chat_rewrite && route_kind == RouteKind::Direct {
            return false;
        }
        lower.split_whitespace().count() >= 3
    }

    pub fn resolve_context(
        &self,
        query: &str,
        rag: &mut LocalRagStore,
        route_kind: RouteKind,
        allow_online: bool,
    ) -> RetrievalOutcome {
        self.resolve_context_with_threshold(query, rag, route_kind, allow_online, self.local_confidence_threshold)
    }

    pub fn resolve_context_with_threshold(
        &self,
        query: &str,
        rag: &mut LocalRagStore,
        route_kind: RouteKind,
        allow_online: bool,
        min_confidence: f64,
    ) -> RetrievalOutcome {
        let jev = if !rag.chunks.is_empty() {
            rag.search_jev_with_threshold(query, 2, None, min_confidence)
        } else {
            JevDecision {
                sufficient: false,
                confidence: 0.0,
                coverage: 0.0,
                contradiction: false,
                abstain: true,
                noul_reason: "empty_rag".into(),
                doc_type: "general".into(),
                hits: Vec::new(),
            }
        };

        if jev.contradiction {
            return RetrievalOutcome {
                used_external: false,
                source_label: "noul_conflict".into(),
                local_confidence: jev.confidence,
                threshold: min_confidence,
                jev,
                external_docs: Vec::new(),
                ingested_chunks: 0,
            };
        }

        // Threshold met locally: return local context with ZERO external network/feed calls.
        if jev.sufficient && jev.confidence >= min_confidence && !jev.hits.is_empty() {
            return RetrievalOutcome {
                used_external: false,
                source_label: "local_okf".into(),
                local_confidence: jev.confidence,
                threshold: min_confidence,
                jev,
                external_docs: Vec::new(),
                ingested_chunks: 0,
            };
        }

        if !self.should_attempt_external(query, route_kind, jev.confidence) {
            return RetrievalOutcome {
                used_external: false,
                source_label: "none".into(),
                local_confidence: jev.confidence,
                threshold: min_confidence,
                jev,
                external_docs: Vec::new(),
                ingested_chunks: 0,
            };
        }

        let mut fetched = Vec::new();
        let mut used_name = String::new();
        for r in &self.retrievers {
            if r.is_remote() && !allow_online {
                continue;
            }
            if let Ok(docs) = r.fetch(query, 2) {
                if !docs.is_empty() {
                    used_name = r.name().to_string();
                    fetched = docs;
                    break;
                }
            }
        }

        let mut ingested = 0usize;
        if self.auto_cache_external && !fetched.is_empty() {
            for (idx, doc) in fetched.iter().enumerate() {
                let src_key = format!(
                    "external/{}_{}.md",
                    used_name,
                    super::router::fnv1a_64_parts(&[doc.source.as_bytes(), doc.title.as_bytes()]) ^ (idx as u64)
                );
                let clean_title = doc.title.replace('\n', " ");
                let okf_doc = format!(
                    "---\ntype: external\ntitle: {}\ntags: [realtime, {}]\ntrust: external\n---\n# {}\n{}\n",
                    clean_title,
                    used_name,
                    clean_title,
                    doc.snippet
                );
                ingested += rag.ingest_text(&src_key, &okf_doc);
            }
        }

        RetrievalOutcome {
            used_external: !fetched.is_empty(),
            source_label: if fetched.is_empty() { "none".into() } else { format!("external:{used_name}") },
            local_confidence: jev.confidence,
            threshold: min_confidence,
            jev,
            external_docs: fetched,
            ingested_chunks: ingested,
        }
    }

    pub fn fetch_live_only(&self, query: &str, allow_online: bool, max_results: usize) -> Vec<ExternalDoc> {
        for r in &self.retrievers {
            if r.is_remote() && !allow_online {
                continue;
            }
            if let Ok(docs) = r.fetch(query, max_results) {
                if !docs.is_empty() {
                    return docs;
                }
            }
        }
        Vec::new()
    }
}

pub fn format_context_block(outcome: &RetrievalOutcome) -> Option<(String, Option<String>)> {
    if outcome.jev.contradiction {
        let mut block = format!(
            "\n\n[Noul Conflict Warning | reason={} | action=ABSTAIN_OR_VERIFY]",
            outcome.jev.noul_reason
        );
        for h in &outcome.jev.hits {
            let short: String = h.snippet.chars().take(180).collect();
            block.push_str(&format!("\n- ({}: {}) {}", h.okf_type, h.title, short));
        }
        let fb = Some(format!(
            "[Noul Conflict Detected] Conflicting local facts found: {}. Please verify before acting.",
            outcome.jev.noul_reason
        ));
        return Some((block, fb));
    }
    if outcome.used_external && !outcome.external_docs.is_empty() {
        let mut block = format!(
            "\n\n[External Real-Time Context | source={} | local_conf={:.2} < {:.2}]",
            outcome.source_label, outcome.local_confidence, outcome.threshold
        );
        for d in &outcome.external_docs {
            let safe_title = sanitize_prompt_fragment(&d.title).replace(['\r', '\n'], " ");
            let safe_snip = sanitize_prompt_fragment(&d.snippet).replace(['\r', '\n'], " ");
            block.push_str(&format!("\n- ({safe_title} @ {}) {safe_snip}", d.timestamp_iso));
        }
        let first = &outcome.external_docs[0];
        let fallback = Some(format!(
            "[{}: {}] {}",
            outcome.source_label,
            sanitize_prompt_fragment(&first.title),
            sanitize_prompt_fragment(&first.snippet)
        ));
        return Some((block, fallback));
    }
    if outcome.jev.confidence >= outcome.threshold && !outcome.jev.hits.is_empty() {
        let hits: &[RagHit] = &outcome.jev.hits;
        let mut block = format!(
            "\n\n[OKF+Jev Verified Context | type={} | conf={:.2}]",
            outcome.jev.doc_type, outcome.jev.confidence
        );
        for h in hits {
            let short: String = sanitize_prompt_fragment(&h.snippet).chars().take(240).collect();
            let safe_title = sanitize_prompt_fragment(&h.title);
            block.push_str(&format!("\n- ({}: {safe_title}) {short}", h.okf_type));
        }
        let first = &hits[0];
        let short: String = sanitize_prompt_fragment(&first.snippet).chars().take(240).collect();
        let fallback = Some(format!("[OKF+Jev: {}] {}", sanitize_prompt_fragment(&first.title), short));
        return Some((block, fallback));
    }
    None
}
