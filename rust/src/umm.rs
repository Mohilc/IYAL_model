//! Unified Memory Manager (UMM): autonomous pruning under low-RAM pressure and
//! on-demand un-pruning / rehydration for complex multi-step tasks.

use crate::agent::BackendKind;
use crate::hardware::probe_ram_bytes;
use crate::json::{json_obj, JsonValue};
use crate::memory::MemoryStore;
use crate::rag::LocalRagStore;
use crate::router::RouteKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressure {
    Normal,
    Tight,
    Critical,
    Emergency,
}

impl MemoryPressure {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryPressure::Normal => "normal",
            MemoryPressure::Tight => "tight",
            MemoryPressure::Critical => "critical",
            MemoryPressure::Emergency => "emergency",
        }
    }
}

#[derive(Debug, Clone)]
pub struct UmmTurnPlan {
    pub pressure: MemoryPressure,
    pub effective_budget_tokens: usize,
    pub jev_min_confidence: f64,
    pub compact_prompt: bool,
    pub pruned_now: usize,
    pub unpruned_now: usize,
    #[allow(dead_code)]
    pub weights_restored: bool,
    #[allow(dead_code)]
    pub weights_offloaded: bool,
}

pub struct UnifiedMemoryManager {
    pub pressure: MemoryPressure,
    pub last_avail_mb: f64,
    pub last_total_mb: f64,
    pub active_budget_tokens: usize,
    pub prune_events: usize,
    pub unprune_events: usize,
    pub pruned_rag_chunks: usize,
    pub rehydrated_rag_chunks: usize,
    pub archived_turns: usize,
    pub rehydrated_turns: usize,
    pub demoted_backend: Option<(BackendKind, String)>,
    pub simulated_avail_mb: Option<f64>,
}

impl UnifiedMemoryManager {
    pub fn new(base_budget_tokens: usize) -> Self {
        let mut mgr = Self {
            pressure: MemoryPressure::Normal,
            last_avail_mb: 0.0,
            last_total_mb: 0.0,
            active_budget_tokens: base_budget_tokens,
            prune_events: 0,
            unprune_events: 0,
            pruned_rag_chunks: 0,
            rehydrated_rag_chunks: 0,
            archived_turns: 0,
            rehydrated_turns: 0,
            demoted_backend: None,
            simulated_avail_mb: None,
        };
        mgr.probe_pressure();
        mgr
    }

    pub fn probe_pressure(&mut self) -> MemoryPressure {
        let (tot_b, avail_b) = probe_ram_bytes();
        let tot_mb = (tot_b as f64) / 1_048_576.0;
        let avail_mb = self.simulated_avail_mb.unwrap_or_else(|| (avail_b as f64) / 1_048_576.0);
        self.last_total_mb = (tot_mb * 10.0).round() / 10.0;
        self.last_avail_mb = (avail_mb * 10.0).round() / 10.0;

        let frac = if tot_mb > 0.0 { avail_mb / tot_mb } else { 1.0 };
        self.pressure = if avail_mb < 300.0 {
            MemoryPressure::Emergency
        } else if avail_mb < 800.0 || frac < 0.10 {
            MemoryPressure::Critical
        } else if avail_mb < 2000.0 || frac < 0.22 {
            MemoryPressure::Tight
        } else {
            MemoryPressure::Normal
        };
        self.pressure
    }

    /// Autonomous pre-turn memory governance: prune under pressure, un-prune selectively for COMPLEX tasks.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_turn(
        &mut self,
        query: &str,
        route: RouteKind,
        session_id: &str,
        base_budget_tokens: usize,
        backend: &mut BackendKind,
        model_name: &mut String,
        rag: &mut LocalRagStore,
        memory: &mut MemoryStore,
    ) -> UmmTurnPlan {
        let p = self.probe_pressure();
        let mut pruned_now = 0usize;
        let mut unpruned_now = 0usize;
        let mut weights_restored = false;
        let mut weights_offloaded = false;

        // 1) Autonomous pruning when system RAM enters Tight/Critical/Emergency zones
        match p {
            MemoryPressure::Normal => {
                self.active_budget_tokens = base_budget_tokens;
                if let Some((orig_b, orig_m)) = self.demoted_backend.take() {
                    *backend = orig_b;
                    *model_name = orig_m;
                    weights_restored = true;
                    self.unprune_events += 1;
                }
            }
            MemoryPressure::Tight => {
                self.active_budget_tokens = (base_budget_tokens / 2).max(512);
                let evicted_inactive = memory.prune_inactive_sessions(session_id);
                if evicted_inactive > 0 {
                    self.archived_turns += evicted_inactive;
                    pruned_now += evicted_inactive;
                    self.prune_events += 1;
                }
            }
            MemoryPressure::Critical | MemoryPressure::Emergency => {
                self.active_budget_tokens = if p == MemoryPressure::Emergency { 256 } else { 640 };
                let rag_evicted = rag.prune_to_low_ram();
                let turns_evicted = memory.archive_cold_turns(session_id, 2)
                    + memory.prune_inactive_sessions(session_id);
                if rag_evicted > 0 || turns_evicted > 0 {
                    self.pruned_rag_chunks += rag_evicted;
                    self.archived_turns += turns_evicted;
                    pruned_now += rag_evicted + turns_evicted;
                    self.prune_events += 1;
                }

                // Demote external server runtimes (Ollama/LlamaServer) to Symbolic FSM on non-complex turns (or Emergency); never silently override explicit Native engine calls
                if (route != RouteKind::Complex || p == MemoryPressure::Emergency)
                    && matches!(*backend, BackendKind::Ollama | BackendKind::LlamaServer)
                {
                    self.demoted_backend = Some((*backend, model_name.clone()));
                    *backend = BackendKind::Symbolic;
                    *model_name = "tiny-symbolic-fsm".into();
                    weights_offloaded = true;
                    self.prune_events += 1;
                }
            }
        }

        // 2) Intelligent on-demand un-pruning for COMPLEX multi-step tasks
        if route == RouteKind::Complex && p != MemoryPressure::Emergency {
            let rag_restored = rag.unprune_for_query(query, 3);
            let turns_restored = memory.rehydrate_turns_for_query(session_id, query, 512);
            if rag_restored > 0 || turns_restored > 0 {
                self.rehydrated_rag_chunks += rag_restored;
                self.rehydrated_turns += turns_restored;
                unpruned_now += rag_restored + turns_restored;
                self.unprune_events += 1;
            }
            if let Some((orig_b, orig_m)) = self.demoted_backend.take() {
                *backend = orig_b;
                *model_name = orig_m;
                weights_restored = true;
                self.unprune_events += 1;
            }
        }

        let (jev_min_confidence, compact_prompt) = match self.pressure {
            MemoryPressure::Normal => (0.56, false),
            MemoryPressure::Tight => (0.66, true),
            MemoryPressure::Critical | MemoryPressure::Emergency => (0.72, true),
        };

        UmmTurnPlan {
            pressure: self.pressure,
            effective_budget_tokens: self.active_budget_tokens,
            jev_min_confidence,
            compact_prompt,
            pruned_now,
            unpruned_now,
            weights_restored,
            weights_offloaded,
        }
    }

    /// Post-task reclamation: re-shed transient pages immediately if RAM remains constrained.
    pub fn reclaim_after_task(
        &mut self,
        session_id: &str,
        backend: &mut BackendKind,
        model_name: &mut String,
        rag: &mut LocalRagStore,
        memory: &mut MemoryStore,
    ) {
        let p = self.probe_pressure();
        if matches!(p, MemoryPressure::Critical | MemoryPressure::Emergency) {
            let rag_evicted = rag.prune_to_low_ram();
            let turns_evicted = memory.archive_cold_turns(session_id, 2);
            if rag_evicted > 0 || turns_evicted > 0 {
                self.pruned_rag_chunks += rag_evicted;
                self.archived_turns += turns_evicted;
                self.prune_events += 1;
            }
            if matches!(*backend, BackendKind::Ollama | BackendKind::LlamaServer) {
                self.demoted_backend = Some((*backend, model_name.clone()));
                *backend = BackendKind::Symbolic;
                *model_name = "tiny-symbolic-fsm".into();
                self.prune_events += 1;
            }
        }
    }

    pub fn status_json(&self, rag: &LocalRagStore) -> JsonValue {
        json_obj([
            ("pressure", JsonValue::String(self.pressure.as_str().into())),
            ("avail_ram_mb", JsonValue::Number(self.last_avail_mb)),
            ("total_ram_mb", JsonValue::Number(self.last_total_mb)),
            ("active_budget_tokens", JsonValue::Number(self.active_budget_tokens as f64)),
            ("pruned_rag_chunks", JsonValue::Number(rag.pruned_count() as f64)),
            ("prune_events", JsonValue::Number(self.prune_events as f64)),
            ("unprune_events", JsonValue::Number(self.unprune_events as f64)),
            ("rehydrated_rag_chunks", JsonValue::Number(self.rehydrated_rag_chunks as f64)),
            ("archived_turns", JsonValue::Number(self.archived_turns as f64)),
            ("rehydrated_turns", JsonValue::Number(self.rehydrated_turns as f64)),
            ("weights_offloaded", JsonValue::Bool(self.demoted_backend.is_some())),
        ])
    }
}

