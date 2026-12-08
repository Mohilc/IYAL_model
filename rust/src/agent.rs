//! Pure-Rust ReAct agent orchestrator with constrained JSON/GBNF, memory, RAG, and ESP32.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::alignment::AlignmentPipeline;
use crate::esp32::{ConfirmationFn, Esp32Bridge, StepFn, TokenFn};
use crate::evaluator::{evaluate_answer, AttemptSummary, EvalContext, EvaluationReport, EvaluatorConfig};
use crate::hardware::{detect_device, recommend_model, DeviceProfile, ModelRecommendation};
#[cfg(any(feature = "backend-ollama", feature = "backend-llamaserver"))]
use crate::http::http_post_stream;
#[cfg(feature = "backend-native")]
use crate::inference::{NativeTransformer, SamplingConfig};
use crate::json::{json_obj, parse_json, JsonValue};
use crate::math::safe_eval_math;
use crate::memory::MemoryStore;
#[cfg(feature = "backend-native")]
use crate::model::ModelRegistry;
use crate::prompts::build_routed_system_prompt;
use crate::rag::{JevDecision, LocalRagStore};
use crate::retrieval::{format_context_block, ConfidenceGatedRetriever, ExternalRetriever};
use crate::router::{HybridRouter, RouteDecision, RouteKind};
use crate::safety::{detect_prompt_attack, redact_sensitive_output, sanitize_prompt_fragment, validate_tool_call};
#[cfg(feature = "backend-llamaserver")]
use crate::schema::AGENT_GBNF_GRAMMAR;
use crate::schema::parse_agent_turn;
#[cfg(feature = "backend-native")]
use crate::tokenizer::BpeTokenizer;
use crate::umm::UnifiedMemoryManager;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Mock,
    Symbolic,
    Native,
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
    pub repaired_json: bool,
}

#[derive(Debug, Clone)]
pub struct AgentResult {
    pub final_answer: String,
    pub route: RouteDecision,
    pub steps: Vec<AgentStep>,
    pub tool_calls_made: usize,
    pub latency_ms: f64,
    pub ttft_ms: f64,
    pub tokens_per_sec: f64,
    pub retrieval_source: String,
    pub local_confidence: f64,
    pub umm_pressure: String,
    pub umm_pruned: usize,
    pub umm_unpruned: usize,
    pub evaluation: Option<EvaluationReport>,
}

pub struct AgentEngine {
    pub backend: BackendKind,
    pub model_name: String,
    #[allow(dead_code)]
    pub endpoint_url: String,
    pub allow_online: bool,
    pub thinking_mode: String,
    pub max_steps: usize,
    pub context_budget_tokens: usize,
    #[allow(dead_code)]
    pub device: DeviceProfile,
    pub recommendation: ModelRecommendation,
    pub router: HybridRouter,
    pub rag: LocalRagStore,
    pub memory: MemoryStore,
    pub esp32: Esp32Bridge,
    pub retriever: ConfidenceGatedRetriever,
    pub alignment: AlignmentPipeline,
    #[allow(dead_code)]
    pub data_dir: Option<PathBuf>,
    #[cfg(feature = "backend-native")]
    native_cache: Option<(String, NativeTransformer, BpeTokenizer)>,
    pub umm: UnifiedMemoryManager,
    pub evaluator_config: EvaluatorConfig,
    pub simulate_eval_error: bool,
    pub mock_corrupt_drafts: VecDeque<String>,
}

impl AgentEngine {
    pub fn new(backend: BackendKind, weights_path: &Path, data_dir: Option<&Path>) -> Self {
        let device = detect_device();
        let recommendation = recommend_model(&device);
        let mut rag = match data_dir {
            Some(dir) => LocalRagStore::load(dir.join("iyal_rag.json")),
            None => LocalRagStore::new(),
        };
        if data_dir.is_some() && !rag.has_source_prefix("knowledge/") {
            let kdir = if Path::new("knowledge").is_dir() {
                Some(Path::new("knowledge"))
            } else if Path::new("../knowledge").is_dir() {
                Some(Path::new("../knowledge"))
            } else {
                None
            };
            if let Some(dir) = kdir {
                let _ = rag.ingest_path(dir);
            }
        }
        let mem_path = data_dir
            .map(|d| d.join("iyal_memory.json"))
            .unwrap_or_else(|| PathBuf::from(".edge_ai/iyal_memory.json"));
        let memory = if data_dir.is_some() {
            MemoryStore::load(mem_path)
        } else {
            MemoryStore {
                path: mem_path,
                facts: Default::default(),
                summaries: Default::default(),
                turns: Default::default(),
            }
        };

        let mut esp32 = Esp32Bridge::new(true);
        if let Some(dir) = data_dir {
            esp32.load_nodes_file(&dir.join("esp32_nodes.json"));
        }
        let alignment = match data_dir {
            Some(dir) => AlignmentPipeline::open(dir),
            None => AlignmentPipeline::disabled(),
        };
        let context_budget_tokens = 3000;
        let umm = UnifiedMemoryManager::new(context_budget_tokens);

        Self {
            backend,
            model_name: match backend {
                BackendKind::Mock => format!("rust-mock-{}", recommendation.primary_model),
                BackendKind::Symbolic => "tiny-symbolic-fsm".into(),
                BackendKind::Native => "models/iyal-tuned-Q4_K_M.gguf".into(),
                BackendKind::Ollama => recommendation.ollama_tag.into(),
                BackendKind::LlamaServer => "local-gguf".into(),
            },
            endpoint_url: match backend {
                BackendKind::LlamaServer => "http://127.0.0.1:8080".into(),
                _ => "http://127.0.0.1:11434".into(),
            },
            allow_online: false,
            thinking_mode: "auto".into(),
            max_steps: 5,
            context_budget_tokens,
            device,
            recommendation,
            router: HybridRouter::new(weights_path),
            rag,
            memory,
            esp32,
            retriever: ConfidenceGatedRetriever::default(),
            alignment,
            data_dir: data_dir.map(Path::to_path_buf),
            #[cfg(feature = "backend-native")]
            native_cache: None,
            umm,
            evaluator_config: EvaluatorConfig::default(),
            simulate_eval_error: false,
            mock_corrupt_drafts: VecDeque::new(),
        }
    }

    #[allow(dead_code)]
    pub fn register_retriever(&mut self, r: Box<dyn ExternalRetriever>) {
        self.retriever.register(r);
    }

    #[allow(dead_code)]
    pub fn set_local_confidence_threshold(&mut self, threshold: f64) {
        self.retriever.local_confidence_threshold = threshold.clamp(0.05, 0.99);
    }

    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            BackendKind::Mock => "rust-mock",
            BackendKind::Symbolic => "rust-symbolic",
            BackendKind::Native => "rust-native",
            BackendKind::Ollama => "rust-ollama",
            BackendKind::LlamaServer => "rust-llama-server",
        }
    }

    pub fn set_online(&mut self, enabled: bool) {
        self.allow_online = enabled;
        // Preserve ESP32 LAN isolation even when web search is enabled so HTTP device tokens never leave the LAN.
        self.esp32.lan_only = true;
    }

    pub fn run(&mut self, user_msg: &str) -> AgentResult {
        self.run_with_confirm(user_msg, "default", None)
    }

    pub fn run_with_confirm(
        &mut self,
        user_msg: &str,
        session_id: &str,
        confirm: Option<&mut ConfirmationFn>,
    ) -> AgentResult {
        self.run_with_events(user_msg, session_id, confirm, None, None)
    }

    pub fn run_with_events(
        &mut self,
        user_msg: &str,
        session_id: &str,
        mut confirm: Option<&mut ConfirmationFn>,
        mut on_token: Option<&mut TokenFn>,
        mut on_step: Option<&mut StepFn>,
    ) -> AgentResult {
        let t0 = Instant::now();
        let mut first_token_ms: Option<f64> = None;
        let mut route = self.router.classify_with_mode(user_msg, &self.thinking_mode);
        if self.thinking_mode == "auto" && self.recommendation.thinking_default == "off" {
            route.use_thinking = false;
        }
        let umm_plan = self.umm.prepare_turn(
            user_msg,
            route.route,
            session_id,
            self.context_budget_tokens,
            &mut self.backend,
            &mut self.model_name,
            &mut self.rag,
            &mut self.memory,
        );

        if let Some(finding) = detect_prompt_attack(user_msg) {
            let blocked_msg = format!("Blocked by input security policy [{}]: {}", finding.rule, finding.detail);
            first_token_ms = Some((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0);
            if let Some(cb) = on_token.as_deref_mut() {
                cb(&blocked_msg);
            }
            self.umm.reclaim_after_task(session_id, &mut self.backend, &mut self.model_name, &mut self.rag, &mut self.memory);
            let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
            let eval_rep = if self.evaluator_config.enabled {
                let mut r = evaluate_answer(
                    &EvalContext {
                        user_query: user_msg,
                        candidate_answer: &blocked_msg,
                        route: &route,
                        steps: &[],
                        jev: None,
                        memory_facts: &self.memory.facts,
                        allow_online: self.allow_online,
                        simulate_internal_error: self.simulate_eval_error,
                    },
                    &self.evaluator_config,
                );
                r.verified = true;
                r.unverified_reason = None;
                r
            } else {
                EvaluationReport::disabled(&self.evaluator_config.weights)
            };
            return AgentResult {
                final_answer: blocked_msg,
                route,
                steps: Vec::new(),
                tool_calls_made: 0,
                latency_ms: elapsed_ms,
                ttft_ms: first_token_ms.unwrap_or(elapsed_ms),
                tokens_per_sec: 0.0,
                retrieval_source: "security_guard".into(),
                local_confidence: 1.0,
                umm_pressure: umm_plan.pressure.as_str().into(),
                umm_pruned: umm_plan.pruned_now,
                umm_unpruned: umm_plan.unpruned_now,
                evaluation: Some(eval_rep),
            };
        }

        if self.backend != BackendKind::Mock {
            if let Some((sym_steps, mut sym_tools, sym_ans)) =
                self.try_symbolic_plan(user_msg, &mut confirm, &mut on_step)
            {
                let mut sym_steps = sym_steps;
                let jev_hit = if !self.rag.chunks.is_empty() {
                    Some(self.rag.search_jev_with_threshold(user_msg, 2, None, umm_plan.jev_min_confidence))
                } else {
                    None
                };
                let initial_ans = self.mock_corrupt_drafts.pop_front().unwrap_or(sym_ans);
                let (final_sym_ans, eval_rep) = self.evaluate_and_correct(
                    user_msg,
                    initial_ans,
                    &route,
                    &mut sym_steps,
                    &mut sym_tools,
                    jev_hit.as_ref(),
                    &[],
                );
                first_token_ms = Some((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0);
                if let Some(cb) = on_token.as_deref_mut() {
                    cb(&final_sym_ans);
                }
                if self.rag.path.is_some() {
                    self.memory.add_turn(session_id, "user", user_msg);
                    self.memory.add_turn(session_id, "assistant", &final_sym_ans);
                    self.memory.maybe_summarize(session_id, umm_plan.effective_budget_tokens, 4);
                }
                self.umm.reclaim_after_task(session_id, &mut self.backend, &mut self.model_name, &mut self.rag, &mut self.memory);
                let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
                return AgentResult {
                    final_answer: final_sym_ans,
                    route,
                    steps: sym_steps,
                    tool_calls_made: sym_tools,
                    latency_ms: elapsed_ms,
                    ttft_ms: first_token_ms.unwrap_or(elapsed_ms),
                    tokens_per_sec: 0.0,
                    retrieval_source: "symbolic_fsm".into(),
                    local_confidence: jev_hit.as_ref().map(|j| j.confidence).unwrap_or(1.0),
                    umm_pressure: umm_plan.pressure.as_str().into(),
                    umm_pruned: umm_plan.pruned_now,
                    umm_unpruned: umm_plan.unpruned_now,
                    evaluation: Some(eval_rep),
                };
            }
        }
        let retrieval = if self.backend != BackendKind::Mock {
            Some(self.retriever.resolve_context_with_threshold(
                user_msg,
                &mut self.rag,
                route.route,
                self.allow_online,
                umm_plan.jev_min_confidence,
            ))
        } else {
            None
        };
        let jev_hit = retrieval.as_ref().map(|r| r.jev.clone());
        let retrieval_source = retrieval
            .as_ref()
            .map(|r| r.source_label.clone())
            .unwrap_or_else(|| "none".into());
        let local_confidence = retrieval.as_ref().map(|r| r.local_confidence).unwrap_or(0.0);
        let used_external = retrieval.as_ref().is_some_and(|r| r.used_external);
        if retrieval
            .as_ref()
            .is_some_and(|r| r.used_external || (r.jev.sufficient && (r.local_confidence >= 0.65 || route.route == RouteKind::Tool)))
        {
            // Context grounded by local OKF+Jev or real-time external retrieval: keep tool overhead off.
            route.route = RouteKind::Direct;
        }
        let nodes = self.esp32.list_nodes();
        let relevant_facts = self.memory.relevant_facts_map(user_msg, 12);
        let mut sys_prompt = build_routed_system_prompt(
            route.route == RouteKind::Direct || (umm_plan.compact_prompt && route.route != RouteKind::Complex),
            route.use_thinking,
            self.allow_online,
            &relevant_facts,
            self.memory.get_summary(session_id),
            &nodes,
        );
        let mut jev_summary_fallback: Option<String> = None;
        if let Some(ref out) = retrieval {
            if let Some((block, fb)) = format_context_block(out) {
                jev_summary_fallback = fb;
                sys_prompt.push_str(&block);
            }
        }

        let mut messages = vec![json_obj([
            ("role", JsonValue::String("system".into())),
            ("content", JsonValue::String(sys_prompt)),
        ])];
        for (role, content) in self.memory.get_recent_turns(session_id, umm_plan.effective_budget_tokens / 2) {
            messages.push(json_obj([
                ("role", JsonValue::String(role.into())),
                ("content", JsonValue::String(sanitize_prompt_fragment(content))),
            ]));
        }
        messages.push(json_obj([
            ("role", JsonValue::String("user".into())),
            ("content", JsonValue::String(sanitize_prompt_fragment(user_msg))),
        ]));

        let mut steps = Vec::new();
        let mut tool_calls = 0usize;
        let mut final_answer: Option<String> = None;
        let mut measured_tps: Option<f64> = None;

        for step_idx in 1..=self.max_steps {
            let mut step_tok = |tok: &str| {
                if first_token_ms.is_none() {
                    first_token_ms = Some((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0);
                }
                if let Some(cb) = on_token.as_deref_mut() {
                    cb(tok);
                }
            };
            let (raw_out, step_tps) = self.call_backend(&messages, user_msg, &steps, route.use_thinking, &mut step_tok);
            if step_tps.is_some() {
                measured_tps = step_tps;
            }
            let parsed = parse_agent_turn(&raw_out);

            if parsed.kind == "final" || parsed.tool.is_none() {
                let mut ans = parsed.final_text.unwrap_or_default();
                if ans.trim().is_empty() {
                    if let Some(ref okf) = jev_summary_fallback {
                        ans = okf.clone();
                        if let Some(cb) = on_token.as_deref_mut() {
                            cb(&ans);
                        }
                    } else if self.backend == BackendKind::Ollama {
                        if let Some(plain) = self.recover_ollama_plain(&messages) {
                            ans = plain;
                            if let Some(cb) = on_token.as_deref_mut() {
                                cb(&ans);
                            }
                        } else {
                            ans = "Model returned an empty JSON payload; please try again or use a clearer prompt.".into();
                        }
                    } else {
                        ans = "Model returned an empty reply.".into();
                    }
                }
                steps.push(AgentStep {
                    step: step_idx,
                    tool: None,
                    args: None,
                    tool_result: None,
                    final_text: Some(ans.clone()),
                    repaired_json: parsed.repaired,
                });
                final_answer = Some(ans);
                break;
            }

            let tool_name = parsed.tool.unwrap_or_default();
            let args = parsed.args.unwrap_or_else(|| json_obj([]));
            tool_calls += 1;

            let res = self.execute_tool(
                &tool_name,
                &args,
                match confirm.as_deref_mut() {
                    Some(cb) => Some(cb),
                    None => None,
                },
            );
            if let Some(cb) = on_step.as_deref_mut() {
                cb(step_idx, &tool_name, &args, &res);
            }
            steps.push(AgentStep {
                step: step_idx,
                tool: Some(tool_name.clone()),
                args: Some(args.clone()),
                tool_result: Some(res.clone()),
                final_text: None,
                repaired_json: parsed.repaired,
            });
            messages.push(json_obj([
                ("role", JsonValue::String("assistant".into())),
                ("content", JsonValue::String(json_obj([("tool", JsonValue::String(tool_name)), ("args", args)]).to_json_string())),
            ]));
            let suffix = if route.route == RouteKind::Tool {
                "\nNow answer the user concisely inside {\"final\":\"...\"} using TOOL_RESULT. Do NOT call any tool."
            } else {
                "\nCheck the user request: if another tool action is still needed (e.g., esp32_control write or memory_store save), call it now via {\"tool\":...,\"args\":{...}}. Otherwise reply {\"final\":\"...\"}."
            };
            messages.push(json_obj([
                ("role", JsonValue::String("user".into())),
                ("content", JsonValue::String(format!("TOOL_RESULT: {}{suffix}", res.to_json_string()))),
            ]));
        }

        let initial_final = self.mock_corrupt_drafts.pop_front().unwrap_or_else(|| {
            final_answer.unwrap_or_else(|| format!("Reached step limit ({}).", self.max_steps))
        });
        let (mut final_str, eval_rep) = self.evaluate_and_correct(
            user_msg,
            initial_final,
            &route,
            &mut steps,
            &mut tool_calls,
            jev_hit.as_ref(),
            &messages,
        );
        let node_secrets: Vec<&str> = self.esp32.nodes.values().map(|n| n.shared_token.as_str()).collect();
        let (redacted_final, redactions) = redact_sensitive_output(&final_str, &node_secrets);
        if redactions > 0 {
            final_str = redacted_final;
        }
        let any_repaired = steps.iter().any(|s| s.repaired_json);
        if self.backend != BackendKind::Mock && redactions == 0 {
            self.alignment.maybe_capture_auto_telemetry(
                user_msg,
                route.route.as_str(),
                &final_str,
                local_confidence,
                any_repaired,
                used_external,
            );
        }
        if self.rag.path.is_some() {
            self.memory.add_turn(session_id, "user", user_msg);
            self.memory.add_turn(session_id, "assistant", &final_str);
            self.memory.maybe_summarize(session_id, umm_plan.effective_budget_tokens, 4);
        }
        self.umm.reclaim_after_task(session_id, &mut self.backend, &mut self.model_name, &mut self.rag, &mut self.memory);

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 1000.0).round() / 1000.0;
        let approx_toks = (final_str.len().max(4) / 4) as f64;
        let tps = measured_tps.unwrap_or_else(|| (approx_toks / (elapsed_ms / 1000.0).max(0.0001)).round());

        AgentResult {
            final_answer: final_str,
            route,
            steps,
            tool_calls_made: tool_calls,
            latency_ms: elapsed_ms,
            ttft_ms: first_token_ms.unwrap_or(elapsed_ms),
            tokens_per_sec: tps,
            retrieval_source,
            local_confidence,
            umm_pressure: umm_plan.pressure.as_str().into(),
            umm_pruned: umm_plan.pruned_now,
            umm_unpruned: umm_plan.unpruned_now,
            evaluation: Some(eval_rep),
        }
    }

    /// Evaluate candidate answer and perform up to 2 safe, read-only self-correction passes.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_and_correct(
        &mut self,
        user_msg: &str,
        initial_answer: String,
        route: &RouteDecision,
        steps: &mut Vec<AgentStep>,
        tool_calls: &mut usize,
        jev_hit: Option<&JevDecision>,
        messages: &[JsonValue],
    ) -> (String, EvaluationReport) {
        if !self.evaluator_config.enabled {
            return (initial_answer, EvaluationReport::disabled(&self.evaluator_config.weights));
        }

        // Pull read-only OKF/RAG evidence if none was fetched yet and store is populated
        let fallback_jev = if jev_hit.is_none() && !self.rag.chunks.is_empty() {
            Some(self.rag.search_jev(user_msg, 2, None))
        } else {
            None
        };
        let active_jev = jev_hit.or(fallback_jev.as_ref());

        let mut current = initial_answer;
        let mut attempts_log: Vec<AttemptSummary> = Vec::new();
        let mut report = evaluate_answer(
            &EvalContext {
                user_query: user_msg,
                candidate_answer: &current,
                route,
                steps,
                jev: active_jev,
                memory_facts: &self.memory.facts,
                allow_online: self.allow_online,
                simulate_internal_error: self.simulate_eval_error,
            },
            &self.evaluator_config,
        );
        attempts_log.push(AttemptSummary {
            attempt: 0,
            overall_score: report.overall_score,
            verified: report.verified,
            issues: report.issues.iter().map(|i| i.message.clone()).collect(),
        });

        let max_corr = self.evaluator_config.max_corrections.min(2);
        let mut corrections_made = 0usize;

        if !report.verified && !self.simulate_eval_error {
            for attempt in 1..=max_corr {
                corrections_made = attempt;
                current = if let Some(forced) = self.mock_corrupt_drafts.pop_front() {
                    forced
                } else {
                    self.generate_corrected_answer(
                        user_msg,
                        &current,
                        &report,
                        steps,
                        tool_calls,
                        active_jev,
                        messages,
                    )
                };

                report = evaluate_answer(
                    &EvalContext {
                        user_query: user_msg,
                        candidate_answer: &current,
                        route,
                        steps,
                        jev: active_jev,
                        memory_facts: &self.memory.facts,
                        allow_online: self.allow_online,
                        simulate_internal_error: self.simulate_eval_error,
                    },
                    &self.evaluator_config,
                );
                attempts_log.push(AttemptSummary {
                    attempt,
                    overall_score: report.overall_score,
                    verified: report.verified,
                    issues: report.issues.iter().map(|i| i.message.clone()).collect(),
                });
                if report.verified {
                    break;
                }
            }
        }

        report.correction_attempts = corrections_made;
        report.attempts_log = attempts_log;

        if !report.verified {
            let reason = report
                .unverified_reason
                .as_deref()
                .unwrap_or("Could not verify response against retrieved evidence.");
            if current.trim().is_empty() {
                current = format!("Unable to verify an accurate answer ({reason}).");
            } else if !current.contains("[Unverified") {
                current = format!("{current}\n\n[Unverified ({}/100): {reason}]", report.overall_score);
            }
        }

        if !report.citations.is_empty() && !current.contains("Source:") && !current.contains("Sources:") {
            let refs: Vec<String> = report
                .citations
                .iter()
                .take(2)
                .map(|c| {
                    if c.title.is_empty() {
                        c.source.clone()
                    } else {
                        format!("{} ({})", c.title, c.source)
                    }
                })
                .collect();
            if !refs.is_empty() && corrections_made > 0 {
                current.push_str(&format!("\nSources: {}", refs.join("; ")));
            }
        }

        (current, report)
    }

    /// Generate a corrected answer using ONLY verified read-only evidence & LLM/symbolic repair.
    /// Hard safety invariant: NEVER retries or issues physical `esp32_control` writes.
    #[allow(clippy::too_many_arguments)]
    fn generate_corrected_answer(
        &mut self,
        user_msg: &str,
        prior_answer: &str,
        report: &EvaluationReport,
        steps: &mut Vec<AgentStep>,
        tool_calls: &mut usize,
        jev_hit: Option<&JevDecision>,
        messages: &[JsonValue],
    ) -> String {
        // 1) Read-only evidence repair if the draft missed tool/OKF facts or contained formatting tags
        let cleaned_prior = prior_answer
            .replace("<think>", "")
            .replace("</think>", "")
            .replace("```json", "")
            .replace("```", "")
            .trim()
            .to_string();

        // Check if we can synthesize an exact grounded repair from existing TOOL_RESULTs or read-only tools
        if let Some(repaired) = self.repair_from_verified_evidence(user_msg, steps, tool_calls, jev_hit) {
            return repaired;
        }

        // 2) For live LLM backends (Native / Ollama / LlamaServer), run a single critique regeneration pass
        // without physical tool execution.
        if matches!(self.backend, BackendKind::Native | BackendKind::Ollama | BackendKind::LlamaServer) && !messages.is_empty() {
            let issue_list: Vec<String> = report.issues.iter().map(|i| format!("- [{}] {}", i.code, i.message)).collect();
            let mut evidence_lines = Vec::new();
            for st in steps.iter() {
                if let (Some(t), Some(r)) = (&st.tool, &st.tool_result) {
                    evidence_lines.push(format!("TOOL_RESULT ({t}): {}", r.to_json_string()));
                }
            }
            if let Some(j) = jev_hit {
                for h in &j.hits {
                    evidence_lines.push(format!("OKF ({} | {}): {}", h.source, h.title, h.snippet.chars().take(220).collect::<String>()));
                }
            }
            let critique = format!(
                "SELF-CORRECTION REQUIRED.\nPrevious answer: {cleaned_prior}\nIssues found:\n{}\nVerified evidence:\n{}\nRules: Fix every listed issue, do NOT invent facts or citations, do NOT output <think> or markdown fences, and do NOT call physical device writes. Reply ONLY with {{\"final\":\"...\"}}.",
                issue_list.join("\n"),
                if evidence_lines.is_empty() { "None".into() } else { evidence_lines.join("\n") }
            );
            let mut corr_msgs = messages.to_vec();
            corr_msgs.push(json_obj([("role", JsonValue::String("user".into())), ("content", JsonValue::String(critique))]));
            let mut noop = |_: &str| {};
            let (raw, _) = self.call_backend(&corr_msgs, user_msg, steps, false, &mut noop);
            let parsed = parse_agent_turn(&raw);
            if let Some(txt) = parsed.final_text {
                if !txt.trim().is_empty() {
                    return txt;
                }
            }
        }

        // 3) Fallback safe repair: strip formatting issues or surface memory/direct repair if valid
        if !cleaned_prior.is_empty() && cleaned_prior != prior_answer {
            return cleaned_prior;
        }
        prior_answer.to_string()
    }

    fn repair_from_verified_evidence(
        &mut self,
        user_msg: &str,
        steps: &mut Vec<AgentStep>,
        tool_calls: &mut usize,
        jev_hit: Option<&JevDecision>,
    ) -> Option<String> {
        let lower = user_msg.to_lowercase();

        // Repair using existing executed TOOL_RESULTs (never re-running physical writes!)
        if !steps.is_empty() {
            let mut parts: Vec<String> = Vec::new();
            for st in steps.iter() {
                let Some(tool) = st.tool.as_deref() else { continue };
                let Some(res) = &st.tool_result else { continue };
                match tool {
                    "calculator" => {
                        if let Some(num) = res.get("result").and_then(|v| v.as_f64()) {
                            let expr = res.get("expression").and_then(|v| v.as_str()).unwrap_or("expression");
                            parts.push(format!("{expr} = {num}"));
                        }
                    }
                    "esp32_control" => {
                        let action = st.args.as_ref().and_then(|a| a.get("action")).and_then(|v| v.as_str()).unwrap_or("read");
                        if action == "read" {
                            if let Some(val) = res.get("value").and_then(|v| v.as_f64()) {
                                let tgt = res.get("target").and_then(|v| v.as_str()).unwrap_or("sensor");
                                let unit = res.get("unit").and_then(|v| v.as_str()).unwrap_or("");
                                parts.push(format!("room1 {tgt} is {val}{unit}"));
                            }
                        } else if res.get("status").and_then(|v| v.as_str()) == Some("confirmation_required") {
                            let reason = res.get("reason").and_then(|v| v.as_str()).unwrap_or("confirmation required");
                            parts.push(format!("Action awaiting confirmation: {reason}"));
                        } else if res.get("status").and_then(|v| v.as_str()) == Some("ok") {
                            let tgt = res.get("target").and_then(|v| v.as_str()).unwrap_or("device");
                            match res.get("value").and_then(|v| v.as_f64()) {
                                Some(val) => parts.push(format!("set {tgt} to {val}")),
                                None => parts.push(format!("set {tgt} (acknowledged)")),
                            }
                        }
                    }
                    "memory_store" => {
                        if let Some(val) = res.get("value").and_then(|v| v.as_str()) {
                            let k = res.get("key").and_then(|v| v.as_str()).unwrap_or("fact");
                            if !val.is_empty() {
                                parts.push(format!("saved {k} is {val}"));
                            }
                        } else if res.get("saved").is_some() {
                            parts.push("saved to memory".into());
                        }
                    }
                    "search_notes" => {
                        if let Some(arr) = res.get("results").and_then(|v| v.as_array()) {
                            if arr.is_empty() {
                                parts.push("No matching local notes were found in the knowledge store".into());
                            } else if let Some(first) = arr.first() {
                                let title = first.get("title").and_then(|v| v.as_str()).unwrap_or("");
                                let snip = first.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                                parts.push(format!("[{title}] {}", snip.chars().take(240).collect::<String>()));
                            }
                        }
                    }
                    "web_search" => {
                        if res.get("status").and_then(|v| v.as_str()) == Some("offline") {
                            parts.push("Web search is disabled in offline privacy mode".into());
                        }
                    }
                    "datetime_now" => {
                        if let Some(rd) = res.get("readable").and_then(|v| v.as_str()) {
                            parts.push(format!("Current time: {rd}"));
                        }
                    }
                    _ => {}
                }
            }
            // Also include any missing secondary sensor/save facts if prompt asked for both
            if lower.contains("humidity") && lower.contains("battery") && parts.len() == 1 {
                let want = if parts[0].contains("humidity") { "battery" } else { "humidity" };
                let args = json_obj([
                    ("action", JsonValue::String("read".into())),
                    ("node", JsonValue::String("room1".into())),
                    ("target", JsonValue::String(want.into())),
                ]);
                let extra = self.execute_tool("esp32_control", &args, None);
                *tool_calls += 1;
                let next_step = steps.len() + 1;
                steps.push(AgentStep {
                    step: next_step,
                    tool: Some("esp32_control".into()),
                    args: Some(args),
                    tool_result: Some(extra.clone()),
                    final_text: None,
                    repaired_json: false,
                });
                if let Some(v) = extra.get("value").and_then(|x| x.as_f64()) {
                    parts.push(format!("room1 {want} is {v}%"));
                }
            }
            if !parts.is_empty() {
                return Some(format!("{}.", parts.join("; ")));
            }
        }

        // Repair using retrieved OKF / RAG / Jev evidence if sufficient
        if let Some(j) = jev_hit {
            if j.sufficient {
                if let Some(hit) = j.hits.first() {
                    return Some(format!(
                        "According to {}: {}",
                        if hit.title.is_empty() { &hit.source } else { &hit.title },
                        hit.snippet.chars().take(260).collect::<String>()
                    ));
                }
            }
        }

        // Read-only math repair if prompt is arithmetic without tool call
        if !lower.contains("if ") && (lower.contains("calculate") || lower.contains("compute") || has_math_op(user_msg)) {
            let expr = extract_math_expr(user_msg);
            if !expr.is_empty() && safe_eval_math(&expr).is_ok() {
                let args = json_obj([("expression", JsonValue::String(expr.clone()))]);
                let res = self.execute_tool("calculator", &args, None);
                *tool_calls += 1;
                let next_step = steps.len() + 1;
                steps.push(AgentStep {
                    step: next_step,
                    tool: Some("calculator".into()),
                    args: Some(args),
                    tool_result: Some(res.clone()),
                    final_text: None,
                    repaired_json: false,
                });
                if let Some(num) = res.get("result").and_then(|v| v.as_f64()) {
                    return Some(format!("{expr} = {num}."));
                }
            }
        }

        // Read-only memory repair
        if lower.contains("my name") && steps.is_empty() {
            if let Some(name) = self.memory.get_fact("user_name") {
                return Some(format!("Your saved name is {name}."));
            }
        }

        None
    }

    fn call_backend<F>(&mut self, messages: &[JsonValue], user_msg: &str, prior_steps: &[AgentStep], think_on: bool, on_tok: &mut F) -> (String, Option<f64>)
    where
        F: FnMut(&str),
    {
        match self.backend {
            BackendKind::Ollama => {
                #[cfg(feature = "backend-ollama")]
                {
                let effective_ctx = if think_on { self.recommendation.n_ctx } else { self.recommendation.n_ctx.min(1024) };
                let body = json_obj([
                    ("model", JsonValue::String(self.model_name.clone())),
                    ("messages", JsonValue::Array(messages.to_vec())),
                    ("think", JsonValue::Bool(think_on)),
                    ("format", JsonValue::String("json".into())),
                    ("keep_alive", JsonValue::String("15m".into())),
                    ("stream", JsonValue::Bool(true)),
                    (
                        "options",
                        json_obj([
                            ("temperature", JsonValue::Number(0.0)),
                            ("num_ctx", JsonValue::Number(effective_ctx as f64)),
                            ("num_thread", JsonValue::Number(self.recommendation.n_threads as f64)),
                            ("num_predict", JsonValue::Number(160.0)),
                            ("repeat_penalty", JsonValue::Number(1.1)),
                        ]),
                    ),
                ])
                .to_json_string();
                let url = format!("{}/api/chat", self.endpoint_url.trim_end_matches('/'));
                let mut acc = String::new();
                let mut real_tps: Option<f64> = None;
                if let Ok(200) = http_post_stream(&url, &body, 120, |line| {
                    if let Ok(v) = parse_json(line) {
                        if let Some(tok) = v.get("message").and_then(|m| m.get("content")).and_then(|c| c.as_str()) {
                            if !tok.is_empty() {
                                acc.push_str(tok);
                                on_tok(tok);
                            }
                        }
                        if v.get("done").and_then(|d| d.as_bool()) == Some(true) {
                            if let (Some(cnt), Some(dur_ns)) = (
                                v.get("eval_count").and_then(|x| x.as_f64()),
                                v.get("eval_duration").and_then(|x| x.as_f64()),
                            ) {
                                if dur_ns > 0.0 {
                                    real_tps = Some(((cnt / (dur_ns / 1e9)) * 100.0).round() / 100.0);
                                }
                            }
                        }
                    }
                }) {
                    if !acc.is_empty() {
                        return (acc, real_tps);
                    }
                }
                (json_obj([("final", JsonValue::String("Ollama backend unavailable (ensure `ollama serve` is running).".into()))]).to_json_string(), None)
                }
                #[cfg(not(feature = "backend-ollama"))]
                {
                    let _ = (messages, think_on, on_tok);
                    (json_obj([("final", JsonValue::String("Ollama backend is disabled in this compile profile.".into()))]).to_json_string(), None)
                }
            }
            BackendKind::LlamaServer => {
                #[cfg(feature = "backend-llamaserver")]
                {
                let body = json_obj([
                    ("model", JsonValue::String(self.model_name.clone())),
                    ("messages", JsonValue::Array(messages.to_vec())),
                    ("grammar", JsonValue::String(AGENT_GBNF_GRAMMAR.into())),
                    ("temperature", JsonValue::Number(0.0)),
                    ("cache_prompt", JsonValue::Bool(true)),
                    ("stream", JsonValue::Bool(true)),
                ])
                .to_json_string();
                let url = format!("{}/v1/chat/completions", self.endpoint_url.trim_end_matches('/'));
                let mut acc = String::new();
                if let Ok(200) = http_post_stream(&url, &body, 120, |line| {
                    let raw = line.strip_prefix("data:").map(str::trim).unwrap_or(line);
                    if raw == "[DONE]" { return; }
                    if let Ok(v) = parse_json(raw) {
                        if let Some(tok) = v
                            .get("choices")
                            .and_then(|c| c.as_array())
                            .and_then(|a| a.first())
                            .and_then(|x| x.get("delta"))
                            .and_then(|m| m.get("content"))
                            .and_then(|c| c.as_str())
                        {
                            if !tok.is_empty() {
                                acc.push_str(tok);
                                on_tok(tok);
                            }
                        }
                    }
                }) {
                    if !acc.is_empty() {
                        return (acc, None);
                    }
                }
                (json_obj([("final", JsonValue::String("llama-server backend unavailable (start `llama-server --port 8080`).".into()))]).to_json_string(), None)
                }
                #[cfg(not(feature = "backend-llamaserver"))]
                {
                    let _ = (messages, think_on, on_tok);
                    (json_obj([("final", JsonValue::String("llama-server backend is disabled in this compile profile.".into()))]).to_json_string(), None)
                }
            }
            BackendKind::Mock => {
                let raw = mock_decide(user_msg, prior_steps);
                let parsed = parse_agent_turn(&raw);
                if let Some(ans) = parsed.final_text {
                    for word in ans.split_inclusive(' ') {
                        on_tok(word);
                    }
                }
                (raw, None)
            }
            BackendKind::Symbolic => {
                let msg = "Tiny Symbolic mode (<2 MB) handles tools, math, memory, ESP32, and OKF facts instantly; select Ollama, GGUF, or Native for open-ended chat.";
                on_tok(msg);
                (json_obj([("final", JsonValue::String(msg.into()))]).to_json_string(), None)
            }
            BackendKind::Native => {
                #[cfg(feature = "backend-native")]
                {
                // Strictly execute natively in pure Rust; NEVER silently fall back to Ollama.
                let model_key = self.model_name.clone();
                let mut resolved = PathBuf::from(&model_key);
                if !resolved.is_file() {
                    if let Some(dir) = &self.data_dir {
                        let reg = ModelRegistry::load(dir);
                        if let Some(rec) = reg.resolve(&model_key) {
                            resolved = PathBuf::from(&rec.source_path);
                        }
                    }
                }
                let need_load = self
                    .native_cache
                    .as_ref()
                    .is_none_or(|(p, _, _)| p != &resolved.to_string_lossy());
                if need_load {
                    match NativeTransformer::load_from_path(
                        &resolved,
                        self.device.logical_cores.clamp(1, 4),
                        Some(self.recommendation.n_ctx.min(2048)),
                    ) {
                        Ok((m, tok)) => {
                            self.native_cache = Some((resolved.to_string_lossy().into_owned(), m, tok));
                        }
                        Err(e) => {
                            let err_msg = format!("Native engine cannot load '{}': {e}", self.model_name);
                            on_tok(&err_msg);
                            return (json_obj([("final", JsonValue::String(err_msg))]).to_json_string(), None);
                        }
                    }
                }

                let t_gen = Instant::now();
                let (_, model, tok) = self.native_cache.as_mut().unwrap();
                let mut base_prompt = String::new();
                if messages.is_empty() {
                    base_prompt = tok.format_chatml("You are IYAL.", user_msg);
                } else {
                    for m in messages {
                        let raw_role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                        let role = match raw_role {
                            "system" | "user" | "assistant" => raw_role,
                            _ => "user",
                        };
                        let raw_content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
                        let content = sanitize_prompt_fragment(raw_content);
                        base_prompt.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                    }
                    base_prompt.push_str("<|im_start|>assistant\n");
                }
                let supports_think = tok.token_to_id.contains_key("<think>")
                    || tok.chat_template.as_deref().is_some_and(|t| t.contains("<think>"));
                let prompt = if !think_on && supports_think {
                    format!("{base_prompt}<think>\n\n</think>\n\n")
                } else {
                    base_prompt
                };
                let samp = SamplingConfig { max_tokens: 128, ..Default::default() };
                match model.generate(tok, &prompt, &samp, None, |piece| on_tok(piece)) {
                    Ok((text, cnt)) => {
                        let secs = t_gen.elapsed().as_secs_f64().max(1e-4);
                        let tps = (((cnt as f64) / secs) * 100.0).round() / 100.0;
                        let wrapped = if text.trim().starts_with('{') {
                            text
                        } else {
                            json_obj([("final", JsonValue::String(text))]).to_json_string()
                        };
                        (wrapped, Some(tps))
                    }
                    Err(e) => {
                        let err_msg = format!("Native inference error: {e}");
                        on_tok(&err_msg);
                        (json_obj([("final", JsonValue::String(err_msg))]).to_json_string(), None)
                    }
                }
                }
                #[cfg(not(feature = "backend-native"))]
                {
                    let _ = (messages, think_on, on_tok);
                    (json_obj([("final", JsonValue::String("Native engine backend is disabled in this compile profile.".into()))]).to_json_string(), None)
                }
            }
        }
    }

    fn recover_ollama_plain(&self, messages: &[JsonValue]) -> Option<String> {
        #[cfg(feature = "backend-ollama")]
        {
        let body = json_obj([
            ("model", JsonValue::String(self.model_name.clone())),
            ("messages", JsonValue::Array(messages.to_vec())),
            ("think", JsonValue::Bool(false)),
            ("keep_alive", JsonValue::String("15m".into())),
            ("stream", JsonValue::Bool(true)),
            (
                "options",
                json_obj([
                    ("temperature", JsonValue::Number(0.0)),
                    ("num_ctx", JsonValue::Number(self.recommendation.n_ctx.min(1024) as f64)),
                    ("num_predict", JsonValue::Number(128.0)),
                ]),
            ),
        ])
        .to_json_string();
        let url = format!("{}/api/chat", self.endpoint_url.trim_end_matches('/'));
        let mut acc = String::new();
        if let Ok(200) = http_post_stream(&url, &body, 60, |line| {
            if let Ok(v) = parse_json(line) {
                if let Some(tok) = v.get("message").and_then(|m| m.get("content")).and_then(|c| c.as_str()) {
                    acc.push_str(tok);
                }
            }
        }) {
            let parsed = parse_agent_turn(&acc);
            if let Some(ft) = parsed.final_text.filter(|s| !s.trim().is_empty()) {
                return Some(ft);
            }
            let cleaned = acc.trim();
            if !cleaned.is_empty() && cleaned != "{}" && cleaned != "{\"final\":\"\"}" {
                return Some(cleaned.to_string());
            }
        }
        None
        }
        #[cfg(not(feature = "backend-ollama"))]
        {
            let _ = messages;
            None
        }
    }

    fn run_tool_step(
        &mut self,
        step_idx: usize,
        tool: &str,
        args: JsonValue,
        confirm: &mut Option<&mut ConfirmationFn>,
        on_step: &mut Option<&mut StepFn>,
        steps: &mut Vec<AgentStep>,
    ) -> JsonValue {
        let res = self.execute_tool(tool, &args, confirm.as_deref_mut());
        if let Some(cb) = on_step.as_deref_mut() {
            cb(step_idx, tool, &args, &res);
        }
        steps.push(AgentStep {
            step: step_idx,
            tool: Some(tool.to_string()),
            args: Some(args),
            tool_result: Some(res.clone()),
            final_text: None,
            repaired_json: false,
        });
        res
    }

    /// Finite-State Neuro-Symbolic planner: solves unambiguous tools/chains in <1 ms with 0 LLM tokens.
    fn try_symbolic_plan(
        &mut self,
        user_msg: &str,
        confirm: &mut Option<&mut ConfirmationFn>,
        on_step: &mut Option<&mut StepFn>,
    ) -> Option<(Vec<AgentStep>, usize, String)> {
        let lower = user_msg.trim().to_lowercase();
        if lower.is_empty() {
            return None;
        }
        let mut steps = Vec::new();
        let mut tools = 0usize;

        let is_doc_or_explain = lower.contains("gpio")
            || lower.contains("pin")
            || lower.contains("wiring")
            || lower.contains("diagram")
            || lower.contains("my note")
            || lower.contains("my doc")
            || lower.contains("search notes")
            || lower.starts_with("translate ")
            || lower.starts_with("rewrite ")
            || lower.starts_with("explain ")
            || lower.starts_with("why ")
            || lower.starts_with("how does ")
            || lower.starts_with("compare ")
            || lower.starts_with("define ")
            || lower.starts_with("summarize ");

        // State A: Multi-step ESP32 sensor read + arithmetic chain
        let mentions_sensor = lower.contains("room1") && (lower.contains("temp") || lower.contains("humidity") || lower.contains("battery"));
        let has_chain_op = ["multiply", "times", "divide", "add ", "plus ", "minus ", "subtract", " * ", " / ", " + "]
            .iter()
            .any(|k| lower.contains(k));
        if mentions_sensor && has_chain_op && !is_doc_or_explain {
            if let Some(rhs) = extract_last_number(&lower) {
                let sensor = if lower.contains("humidity") { "humidity" } else if lower.contains("battery") { "battery" } else { "temp" };
                let r1 = self.run_tool_step(
                    1,
                    "esp32_control",
                    json_obj([("action", JsonValue::String("read".into())), ("node", JsonValue::String("room1".into())), ("target", JsonValue::String(sensor.into()))]),
                    confirm,
                    on_step,
                    &mut steps,
                );
                tools += 1;
                if let Some(val) = r1.get("value").and_then(|v| v.as_f64()) {
                    let op = if lower.contains("multiply") || lower.contains("times") || lower.contains(" * ") {
                        "*"
                    } else if lower.contains("divide") || lower.contains(" / ") {
                        "/"
                    } else if lower.contains("subtract") || lower.contains("minus") {
                        "-"
                    } else {
                        "+"
                    };
                    let expr = format!("{val} {op} {rhs}");
                    let r2 = self.run_tool_step(
                        2,
                        "calculator",
                        json_obj([("expression", JsonValue::String(expr.clone()))]),
                        confirm,
                        on_step,
                        &mut steps,
                    );
                    tools += 1;
                    if let Some(ans_num) = r2.get("result").and_then(|v| v.as_f64()) {
                        let unit = r1.get("unit").and_then(|u| u.as_str()).unwrap_or("");
                        let ans = format!("room1 {sensor} is {val}{unit}, and {expr} = {ans_num}.");
                        steps.push(AgentStep { step: 3, tool: None, args: None, tool_result: None, final_text: Some(ans.clone()), repaired_json: false });
                        return Some((steps, tools, ans));
                    }
                }
            }
        }

        // State B: Conditional ESP32 automation ("If room1 temp is above/below X then turn on/off fan/heater/led")
        if lower.contains("if ") && (lower.contains("room1") || lower.contains("temp") || lower.contains("humidity"))
            && ["fan", "heater", "relay", "led", "lock", "motor"].iter().any(|d| lower.contains(d))
        {
            let sensor = if lower.contains("humidity") { "humidity" } else { "temp" };
            let r1 = self.run_tool_step(
                1,
                "esp32_control",
                json_obj([("action", JsonValue::String("read".into())), ("node", JsonValue::String("room1".into())), ("target", JsonValue::String(sensor.into()))]),
                confirm,
                on_step,
                &mut steps,
            );
            tools += 1;
            let cur = r1.get("value").and_then(|v| v.as_f64()).unwrap_or(25.0);
            let thresh = extract_last_number(&lower).unwrap_or(30.0);
            let is_below = lower.contains("below") || lower.contains("under") || lower.contains('<');
            let triggered = if is_below { cur < thresh } else { cur > thresh };
            if triggered {
                let dev = if lower.contains("heater") { "heater" } else if lower.contains("relay") { "relay" } else if lower.contains("led") { "led" } else { "fan" };
                let desired = if lower.contains("turn off") || lower.contains("switch off") { 0.0 } else { 1.0 };
                let r2 = self.run_tool_step(
                    2,
                    "esp32_control",
                    json_obj([
                        ("action", JsonValue::String("write".into())),
                        ("node", JsonValue::String("room1".into())),
                        ("target", JsonValue::String(dev.into())),
                        ("value", JsonValue::Number(desired)),
                    ]),
                    confirm,
                    on_step,
                    &mut steps,
                );
                tools += 1;
                let msg = if r2.get("status").and_then(|s| s.as_str()) == Some("confirmation_required") {
                    format!("Action awaiting confirmation: {}", r2.get("reason").and_then(|s| s.as_str()).unwrap_or("confirm required"))
                } else {
                    format!("room1 {sensor} is {cur:.1}, so I set {dev} to {desired}.")
                };
                steps.push(AgentStep { step: 3, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
                return Some((steps, tools, msg));
            }
            let msg = format!("room1 {sensor} is {cur:.1} (threshold {thresh}), no switch needed.");
            steps.push(AgentStep { step: 2, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
            return Some((steps, tools, msg));
        }

        // State C: Standalone safe AST calculator (plus optional save/remember chaining)
        if !lower.contains("if ") && (lower.contains("calculate") || lower.contains("compute") || lower.contains("sqrt(") || has_math_op(user_msg)) {
            let expr = extract_math_expr(user_msg);
            if !expr.is_empty() && safe_eval_math(&expr).is_ok() {
                let r1 = self.run_tool_step(1, "calculator", json_obj([("expression", JsonValue::String(expr.clone()))]), confirm, on_step, &mut steps);
                tools += 1;
                if let Some(num) = r1.get("result").and_then(|v| v.as_f64()) {
                    if lower.contains("save") || lower.contains("remember") {
                        let _ = self.run_tool_step(
                            2,
                            "memory_store",
                            json_obj([
                                ("action", JsonValue::String("save".into())),
                                ("key", JsonValue::String("last_calculation".into())),
                                ("value", JsonValue::String(format!("{num}"))),
                            ]),
                            confirm,
                            on_step,
                            &mut steps,
                        );
                        tools += 1;
                        let msg = format!("{expr} = {num}, saved to memory.");
                        steps.push(AgentStep { step: 3, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
                        return Some((steps, tools, msg));
                    }
                    let msg = format!("The result of {expr} is {num}.");
                    steps.push(AgentStep { step: 2, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
                    return Some((steps, tools, msg));
                }
            }
        }

        // State D: Direct ESP32 sensor read or actuator control
        if !is_doc_or_explain
            && ["esp32", "room1", "sensor", "temp", "humidity", "battery", "fan", "led", "relay", "heater", "lock", "motor"]
                .iter()
                .any(|k| lower.contains(k))
        {
            let target = if lower.contains("humidity") {
                "humidity"
            } else if lower.contains("battery") {
                "battery"
            } else if lower.contains("heater") {
                "heater"
            } else if lower.contains("relay") {
                "relay"
            } else if lower.contains("led") {
                "led"
            } else if lower.contains("fan") {
                "fan"
            } else if lower.contains("lock") {
                "lock"
            } else {
                "temp"
            };
            let is_write = lower.contains("turn on")
                || lower.contains("turn off")
                || lower.contains("switch on")
                || lower.contains("switch off")
                || lower.contains("unlock")
                || lower.contains("start the");
            let action = if is_write { "write" } else { "read" };
            let val = if lower.contains("off") { 0.0 } else { 1.0 };
            let args = if is_write {
                json_obj([
                    ("action", JsonValue::String("write".into())),
                    ("node", JsonValue::String("room1".into())),
                    ("target", JsonValue::String(target.into())),
                    ("value", JsonValue::Number(val)),
                ])
            } else {
                json_obj([
                    ("action", JsonValue::String(action.into())),
                    ("node", JsonValue::String("room1".into())),
                    ("target", JsonValue::String(target.into())),
                ])
            };
            let r1 = self.run_tool_step(1, "esp32_control", args, confirm, on_step, &mut steps);
            tools += 1;
            let msg = if r1.get("status").and_then(|s| s.as_str()) == Some("confirmation_required") {
                format!("Action awaiting confirmation: {}", r1.get("reason").and_then(|s| s.as_str()).unwrap_or("confirm required"))
            } else if let Some(v) = r1.get("value").and_then(|x| x.as_f64()) {
                let unit = r1.get("unit").and_then(|u| u.as_str()).unwrap_or("");
                if is_write {
                    format!("Set room1 {target} to {v}.")
                } else {
                    format!("room1 {target} is {v}{unit}.")
                }
            } else {
                format!("Done: {}", r1.to_json_string())
            };
            steps.push(AgentStep { step: 2, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
            return Some((steps, tools, msg));
        }

        // State E: Generalized memory save / recall / list
        if let Some((act, key, val)) = extract_memory_command(user_msg) {
            let mut a = vec![("action", JsonValue::String(act.clone()))];
            if !key.is_empty() {
                a.push(("key", JsonValue::String(key.clone())));
            }
            if !val.is_empty() {
                a.push(("value", JsonValue::String(val.clone())));
            }
            let r1 = self.run_tool_step(1, "memory_store", json_obj(a), confirm, on_step, &mut steps);
            tools += 1;
            let msg = if r1.get("error").is_some() {
                // Never echo a rejected value back to the user; the tool error may contain it.
                if r1.get("safety_blocked").is_some() {
                    format!("I did not save {key}: the request was rejected by the memory safety policy.")
                } else {
                    format!("I could not complete the memory {act} for {key}.")
                }
            } else if act == "list" {
                format!("Saved memory: {}", r1.get("facts").map(|f| f.to_json_string()).unwrap_or_else(|| "{}".into()))
            } else if act == "delete" {
                let del = r1.get("deleted").and_then(|v| v.as_bool()).unwrap_or(false);
                if del {
                    format!("Deleted {key} from memory.")
                } else {
                    format!("{key} was not set in memory.")
                }
            } else if act == "get" {
                let got = r1.get("value").and_then(|v| v.as_str()).unwrap_or("not set");
                format!("Your saved {key} is {got}.")
            } else {
                format!("Saved {key} = {val} in memory.")
            };
            steps.push(AgentStep { step: 2, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
            return Some((steps, tools, msg));
        }

        // State F & F2: Datetime lookup (+ optional 2-step memory save), explicit note search, offline web gate
        let wants_datetime_kw = lower.contains("local time")
            || lower.contains("what time")
            || lower.contains("current time")
            || lower.contains("utc time")
            || lower.contains("today's date")
            || lower.contains("todays date")
            || lower.contains("current date")
            || lower.contains("what date")
            || lower.contains("what is the date")
            || lower.contains("date today")
            || lower.contains("what year is it")
            || lower.contains("what month is it")
            || lower.contains("date and time");
        if wants_datetime_kw {
            let tz = if lower.contains("utc") {
                "UTC"
            } else if lower.contains("kolkata") || lower.contains("india") || lower.contains("ist") {
                "Asia/Kolkata"
            } else if lower.contains("new_york") || lower.contains("new york") {
                "America/New_York"
            } else if lower.contains("london") {
                "Europe/London"
            } else if lower.contains("tokyo") {
                "Asia/Tokyo"
            } else {
                "local"
            };
            let r1 = self.run_tool_step(1, "datetime_now", json_obj([("timezone", JsonValue::String(tz.into()))]), confirm, on_step, &mut steps);
            tools += 1;
            let rd = r1.get("readable").and_then(|v| v.as_str()).unwrap_or("unknown");
            if lower.contains("save") || lower.contains("remember") {
                let key = extract_save_key(&lower).unwrap_or_else(|| "last_time_check".into());
                let _r2 = self.run_tool_step(
                    2,
                    "memory_store",
                    json_obj([
                        ("action", JsonValue::String("save".into())),
                        ("key", JsonValue::String(key.clone())),
                        ("value", JsonValue::String(rd.into())),
                    ]),
                    confirm,
                    on_step,
                    &mut steps,
                );
                tools += 1;
                let msg = format!("Current date & time is {rd}; saved {key} in memory.");
                steps.push(AgentStep { step: 3, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
                return Some((steps, tools, msg));
            }
            let msg = format!("Current date & time: {rd}.");
            steps.push(AgentStep { step: 2, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
            return Some((steps, tools, msg));
        }
        if !self.allow_online && (lower.contains("search online") || lower.contains("web search")) {
            let _ = self.run_tool_step(1, "web_search", json_obj([("query", JsonValue::String(user_msg.into()))]), confirm, on_step, &mut steps);
            tools += 1;
            let msg = "Web search is disabled in offline privacy mode.".to_string();
            steps.push(AgentStep { step: 2, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
            return Some((steps, tools, msg));
        }
        if lower.contains("my note") || lower.contains("my doc") || lower.contains("search notes") {
            let r1 = self.run_tool_step(
                1,
                "search_notes",
                json_obj([("query", JsonValue::String(user_msg.into())), ("top_k", JsonValue::Number(2.0))]),
                confirm,
                on_step,
                &mut steps,
            );
            tools += 1;
            let msg = if let Some(first) = r1.get("results").and_then(|v| v.as_array()).and_then(|a| a.first()) {
                let title = first.get("title").and_then(|v| v.as_str()).unwrap_or("note");
                let snip = first.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                format!("[{title}] {}", snip.chars().take(260).collect::<String>())
            } else {
                "No matching local notes were found.".to_string()
            };
            steps.push(AgentStep { step: 2, tool: None, args: None, tool_result: None, final_text: Some(msg.clone()), repaired_json: false });
            return Some((steps, tools, msg));
        }

        // State G (Symbolic-only mode): answer OKF+Jev canonical docs or greetings with zero LLM
        if self.backend == BackendKind::Symbolic {
            if lower.contains("who are you") || lower.contains("your name") || matches!(lower.trim_end_matches('!'), "hi" | "hello" | "hey") {
                return Some((steps, tools, "I am IYAL running in Tiny Neuro-Symbolic mode (<2 MB, instant zero-LLM execution).".into()));
            }
            if !self.rag.chunks.is_empty() {
                let jev = self.rag.search_jev(user_msg, 2, None);
                if jev.contradiction {
                    return Some((steps, tools, format!("[Noul Conflict Detected] Conflicting local facts found: {}. Please verify before acting.", jev.noul_reason)));
                }
                if jev.sufficient {
                    if let Some(hit) = jev.hits.first() {
                        return Some((steps, tools, format!("[OKF+Jev: {}] {}", hit.title, hit.snippet.chars().take(280).collect::<String>())));
                    }
                }
            }
        }

        None
    }

    fn execute_tool(&mut self, name: &str, args: &JsonValue, confirm: Option<&mut ConfirmationFn>) -> JsonValue {
        if let Err(reason) = validate_tool_call(name, args) {
            return json_obj([
                ("error", JsonValue::String(reason)),
                ("safety_blocked", JsonValue::Bool(true)),
            ]);
        }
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
                let secs = crate::math::current_unix_secs();
                let (iso_date, readable, _, _, _) = crate::math::format_unix_datetime(secs, tz);
                json_obj([
                    ("timezone", JsonValue::String(tz.into())),
                    ("iso_date", JsonValue::String(iso_date)),
                    ("readable", JsonValue::String(readable)),
                    ("unix", JsonValue::Number(secs as f64)),
                ])
            }
            "search_notes" => {
                let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let top_k = args.get("top_k").and_then(|v| v.as_f64()).unwrap_or(3.0) as usize;
                let type_filter = args.get("type").and_then(|v| v.as_str());
                let jev = self.rag.search_jev(query, top_k, type_filter);
                let arr = jev
                    .hits
                    .into_iter()
                    .map(|h| {
                        json_obj([
                            ("source", JsonValue::String(h.source)),
                            ("okf_type", JsonValue::String(h.okf_type)),
                            ("title", JsonValue::String(h.title)),
                            ("snippet", JsonValue::String(h.snippet)),
                            ("score", JsonValue::Number(h.score)),
                        ])
                    })
                    .collect();
                json_obj([
                    ("query", JsonValue::String(query.into())),
                    ("sufficient", JsonValue::Bool(jev.sufficient)),
                    ("confidence", JsonValue::Number(jev.confidence)),
                    ("coverage", JsonValue::Number(jev.coverage)),
                    ("contradiction", JsonValue::Bool(jev.contradiction)),
                    ("abstain", JsonValue::Bool(jev.abstain)),
                    ("noul_reason", JsonValue::String(jev.noul_reason)),
                    ("doc_type", JsonValue::String(jev.doc_type)),
                    ("results", JsonValue::Array(arr)),
                ])
            }
            "web_search" => {
                if !self.allow_online {
                    json_obj([
                        ("status", JsonValue::String("offline".into())),
                        ("error", JsonValue::String("Offline privacy mode is active.".into())),
                    ])
                } else {
                    let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                    let docs = self.retriever.fetch_live_only(query, true, 2);
                    let arr = docs
                        .into_iter()
                        .map(|d| {
                            json_obj([
                                ("source", JsonValue::String(d.source)),
                                ("title", JsonValue::String(d.title)),
                                ("snippet", JsonValue::String(d.snippet)),
                                ("timestamp", JsonValue::String(d.timestamp_iso)),
                            ])
                        })
                        .collect();
                    json_obj([("status", JsonValue::String("ok".into())), ("results", JsonValue::Array(arr))])
                }
            }
            "memory_store" => {
                let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("get");
                let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
                match action {
                    "save" => {
                        let val = args.get("value").and_then(|v| v.as_str()).unwrap_or("");
                        if key.is_empty() || val.is_empty() {
                            return json_obj([("error", JsonValue::String("Both key and value required.".into()))]);
                        }
                        match self.memory.save_fact(key, val) {
                            Ok(()) => json_obj([("status", JsonValue::String("ok".into())), ("saved", json_obj([("key", JsonValue::String(key.into())), ("value", JsonValue::String(val.into()))]))]),
                            Err(e) => json_obj([
                                ("error", JsonValue::String(e)),
                                ("safety_blocked", JsonValue::Bool(true)),
                            ]),
                        }
                    }
                    "delete" => {
                        let deleted = self.memory.delete_fact(key);
                        json_obj([
                            ("status", JsonValue::String("ok".into())),
                            ("deleted", JsonValue::Bool(deleted)),
                            ("key", JsonValue::String(key.into())),
                        ])
                    }
                    "list" => {
                        let facts = self.memory.facts.iter().map(|(k, v)| (k.clone(), JsonValue::String(v.clone()))).collect();
                        json_obj([("status", JsonValue::String("ok".into())), ("facts", JsonValue::Object(facts))])
                    }
                    _ => {
                        let v = self.memory.get_fact(key).map(|s| JsonValue::String(s.into())).unwrap_or(JsonValue::Null);
                        json_obj([("status", JsonValue::String("ok".into())), ("key", JsonValue::String(key.into())), ("value", v)])
                    }
                }
            }
            "esp32_control" => self.esp32.execute(args, confirm),
            _ => json_obj([("error", JsonValue::String(format!("Tool '{name}' is not allowed")))]),
        }
    }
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
    if lower.contains("time") || lower.contains("today's date") || lower.contains("current date") || lower.contains("what date") || lower.contains("what year") {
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
    let mut cleaned = s.to_string();
    for kw in ["Calculate", "calculate", "Compute", "compute", "Evaluate", "evaluate", "What is", "what is", "How much is", "how much is", "Find", "find"] {
        cleaned = cleaned.replace(kw, "");
    }
    let stop = cleaned.find(" and ").unwrap_or(cleaned.len());
    cleaned[..stop]
        .chars()
        .filter(|c| c.is_ascii_digit() || matches!(c, '+' | '-' | '*' | '/' | '%' | '^' | '.' | '(' | ')' | ',' | ' ' | 's' | 'q' | 'r' | 't'))
        .collect::<String>()
        .trim()
        .to_string()
}

fn extract_memory_command(user_msg: &str) -> Option<(String, String, String)> {
    let trimmed = user_msg.trim();
    let lower = trimmed.to_lowercase();
    if lower.contains("list memory") || lower.contains("show memory") || lower.contains("what do you remember") {
        return Some(("list".into(), String::new(), String::new()));
    }
    if lower.starts_with("forget my ") || lower.starts_with("delete my ") || lower.starts_with("remove my ") {
        let marker = if lower.starts_with("forget my ") {
            "forget my "
        } else if lower.starts_with("delete my ") {
            "delete my "
        } else {
            "remove my "
        };
        let rest = trimmed[marker.len()..].trim().trim_end_matches(&['?', '.', '!'][..]).trim();
        if !rest.is_empty() && rest.len() <= 48 {
            let norm_key = rest.to_lowercase().split_whitespace().collect::<Vec<_>>().join("_");
            let key = if norm_key == "name" { "user_name".into() } else { norm_key };
            return Some(("delete".into(), key, String::new()));
        }
    }
    if lower.contains("what is my ") || lower.contains("recall my ") {
        let marker = if lower.contains("what is my ") { "what is my " } else { "recall my " };
        if let Some(pos) = lower.find(marker) {
            let rest = trimmed[pos + marker.len()..].trim().trim_end_matches(&['?', '.', '!'][..]).trim();
            if !rest.is_empty() && rest.len() <= 48 {
                let norm_key = rest.to_lowercase().split_whitespace().collect::<Vec<_>>().join("_");
                let key = if norm_key == "name" { "user_name".into() } else { norm_key };
                return Some(("get".into(), key, String::new()));
            }
        }
    }
    if lower.starts_with("remember") || lower.starts_with("save ") || lower.contains("my name is ") {
        if let Some(pos) = lower.find("my ") {
            let after_my = &trimmed[pos + 3..];
            if let Some(is_pos) = after_my.to_lowercase().find(" is ") {
                let raw_key = after_my[..is_pos].trim().to_lowercase();
                let raw_val = after_my[is_pos + 4..].trim().trim_end_matches(&['.', '!'][..]).trim();
                if !raw_key.is_empty() && !raw_val.is_empty() && raw_key.len() <= 40 {
                    let norm_key = raw_key.split_whitespace().collect::<Vec<_>>().join("_");
                    let key = if norm_key == "name" { "user_name".into() } else { norm_key };
                    return Some(("save".into(), key, raw_val.to_string()));
                }
            }
        }
        if lower.contains("my name is ") {
            let val = trimmed[lower.find("my name is ").unwrap() + 11..].trim().trim_end_matches('.');
            if !val.is_empty() {
                return Some(("save".into(), "user_name".into(), val.to_string()));
            }
        }
    }
    None
}

fn extract_save_key(lower: &str) -> Option<String> {
    for pat in ["save it as ", "remember it as ", "store it as ", "as "] {
        if let Some(pos) = lower.find(pat) {
            let rest = &lower[pos + pat.len()..];
            let first = rest.split_whitespace().next().unwrap_or("");
            let cleaned: String = first.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            if !cleaned.is_empty() && !["memory", "in", "to"].contains(&cleaned.as_str()) {
                return Some(cleaned);
            }
        }
    }
    None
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

pub fn run_benchmark(prompts_path: &Path, backend: BackendKind, model_override: Option<&str>) -> JsonValue {
    let raw = std::fs::read_to_string(prompts_path).unwrap_or_else(|_| "[]".into());
    let parsed = parse_json(&raw).unwrap_or(JsonValue::Array(vec![]));
    let cases = parsed.as_array().cloned().unwrap_or_default();

    let weights_p = if Path::new("models/iyal_router_model.json").is_file() {
        Path::new("models/iyal_router_model.json")
    } else {
        Path::new("../models/iyal_router_model.json")
    };
    let mut eng = AgentEngine::new(backend, weights_p, None);
    if let Some(m) = model_override {
        eng.model_name = m.to_string();
    }
    eng.rag.ingest_text("notes/esp32_wiring.md", "Fan relay is connected to GPIO 26 (active high). DHT22 temperature sensor is on GPIO 4.");
    eng.rag.ingest_text("notes/budget_2026.md", "Raspberry Pi 5 8GB costs $80. Local MQTT Mosquitto broker runs on port 1883 offline.");

    let total = cases.len();
    let mut passed = 0usize;
    let mut strict_json = 0usize;
    let mut total_ms = 0.0f64;
    let mut failures = Vec::new();

    for case in &cases {
        let id = case.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let prompt = case.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        let cat = case.get("category").and_then(|v| v.as_str()).unwrap_or("");
        let sim_t = case.get("sim_temp").and_then(|v| v.as_f64()).unwrap_or(32.4);
        eng.esp32.set_sim_sensor("room1", "temp", sim_t);
        let res = eng.run(prompt);
        total_ms += res.latency_ms;
        if !res.steps.iter().any(|s| s.repaired_json) {
            strict_json += 1;
        }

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
    let json_pct = if total > 0 { (strict_json as f64 / total as f64) * 100.0 } else { 0.0 };
    json_obj([
        ("runtime", JsonValue::String(format!("iyal-rs ({})", eng.backend_name()))),
        ("model", JsonValue::String(eng.model_name.clone())),
        ("total_prompts", JsonValue::Number(total as f64)),
        ("passed", JsonValue::Number(passed as f64)),
        ("pass_rate_pct", JsonValue::Number((pct * 10.0).round() / 10.0)),
        ("strict_json_rate_pct", JsonValue::Number((json_pct * 10.0).round() / 10.0)),
        ("total_ms", JsonValue::Number((total_ms * 1000.0).round() / 1000.0)),
        ("avg_ms_per_prompt", JsonValue::Number(((total_ms / total.max(1) as f64) * 1000.0).round() / 1000.0)),
        ("failures", JsonValue::Array(failures)),
    ])
}
