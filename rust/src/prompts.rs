//! Prompt engineering pack for IYAL on-device SLMs and ESP32 hybrid agents.

use std::collections::BTreeMap;

use crate::math::{current_unix_secs, format_unix_datetime};
use crate::safety::sanitize_prompt_fragment;

pub const SINGLE_CONTEXT_MASTER_PROMPT: &str = r#"You are IYAL, a fast private edge assistant controlling tools and room1 ESP32 nodes. Output ONLY valid JSON:
- Tool: {"tool":"<name>","args":{...}}
- Final: {"final":"concise reply"}

Tools: calculator(expression), datetime_now(timezone), search_notes(query, top_k), web_search(query), esp32_control(action, node, target, value), memory_store(action, key, value).
Rules: Never guess math, sensor values, or time; call the matching tool. Ask confirmation before switching heaters/relays/locks. Keep final replies brief."#;

pub const DIRECT_CHAT_PROMPT: &str = r#"You are IYAL (not Qwen or Alibaba), a concise private edge assistant. Always write a non-empty 1-2 sentence reply inside JSON: {"final":"<answer>"}"#;

pub const COMPACT_AGENT_PROMPT: &str = r#"You are IYAL controlling tools and room1 ESP32 devices. Output ONLY valid JSON: {"tool":"<name>","args":{...}} OR {"final":"..."}.
Tools: calculator(expression) | datetime_now(timezone) | search_notes(query,top_k) | web_search(query) | esp32_control(action,node,target,value) | memory_store(action,key,value).
Rules: Call tools for math/sensors/memory instead of guessing. After TOOL_RESULT, call next needed tool or reply {"final":"..."}."#;

#[allow(dead_code)]
pub fn build_system_prompt(
    thinking_enabled: bool,
    allow_online: bool,
    memory_facts: &BTreeMap<String, String>,
    conversation_summary: Option<&str>,
    esp32_nodes: &[String],
) -> String {
    build_routed_system_prompt(false, thinking_enabled, allow_online, memory_facts, conversation_summary, esp32_nodes)
}

pub fn build_routed_system_prompt(
    direct_only: bool,
    thinking_enabled: bool,
    allow_online: bool,
    memory_facts: &BTreeMap<String, String>,
    conversation_summary: Option<&str>,
    esp32_nodes: &[String],
) -> String {
    let mut sections = vec![if direct_only {
        DIRECT_CHAT_PROMPT.to_string()
    } else {
        COMPACT_AGENT_PROMPT.to_string()
    }];
    if thinking_enabled {
        sections.push("REASONING: /think".into());
    }
    let (today_iso, _, _, _, _) = format_unix_datetime(current_unix_secs(), "UTC");
    sections.push(format!("TODAY_UTC: {today_iso}"));
    if !direct_only {
        sections.push(format!(
            "ONLINE_SEARCH: {}",
            if allow_online { "ENABLED" } else { "OFFLINE (refuse web_search)" }
        ));
        if !esp32_nodes.is_empty() {
            let safe_nodes: Vec<String> = esp32_nodes
                .iter()
                .map(|n| sanitize_prompt_fragment(n).replace(['\r', '\n'], " "))
                .collect();
            sections.push(format!("NODES: {}", safe_nodes.join(", ")));
        }
    }
    if !memory_facts.is_empty() {
        let facts: Vec<String> = memory_facts
            .iter()
            .take(12)
            .map(|(k, v)| {
                format!(
                    "{}={}",
                    sanitize_prompt_fragment(k).replace(['\r', '\n'], " "),
                    sanitize_prompt_fragment(v).replace(['\r', '\n'], " ")
                )
            })
            .collect();
        sections.push(format!("MEMORY: {}", facts.join("; ")));
    }
    if let Some(sum) = conversation_summary {
        if !sum.trim().is_empty() {
            let safe_sum = sanitize_prompt_fragment(sum).replace(['\r', '\n'], " ");
            sections.push(format!("SUMMARY: {safe_sum}"));
        }
    }
    sections.join("\n")
}
