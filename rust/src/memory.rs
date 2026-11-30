//! Persistent disk-backed user facts and token-budgeted conversation summarizer.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::json::{json_obj, parse_json, JsonValue};

#[derive(Debug, Clone)]
pub struct TurnEntry {
    pub role: String,
    pub content: String,
    pub tokens: usize,
}

pub fn estimate_tokens(text: &str) -> usize {
    (text.len() + 3) / 4.max(1)
}

pub struct MemoryStore {
    pub path: PathBuf,
    pub facts: BTreeMap<String, String>,
    pub summaries: BTreeMap<String, String>,
    pub turns: BTreeMap<String, Vec<TurnEntry>>,
}

impl MemoryStore {
    pub fn load(path: PathBuf) -> Self {
        let mut store = Self {
            path,
            facts: BTreeMap::new(),
            summaries: BTreeMap::new(),
            turns: BTreeMap::new(),
        };
        if let Ok(raw) = std::fs::read_to_string(&store.path) {
            if let Ok(v) = parse_json(&raw) {
                if let Some(obj) = v.get("facts").and_then(|x| x.as_object()) {
                    for (k, val) in obj {
                        if let Some(s) = val.as_str() {
                            store.facts.insert(k.clone(), s.to_string());
                        }
                    }
                }
                if let Some(obj) = v.get("summaries").and_then(|x| x.as_object()) {
                    for (k, val) in obj {
                        if let Some(s) = val.as_str() {
                            store.summaries.insert(k.clone(), s.to_string());
                        }
                    }
                }
                if let Some(obj) = v.get("turns").and_then(|x| x.as_object()) {
                    for (sess, arr_val) in obj {
                        if let Some(arr) = arr_val.as_array() {
                            let entries = arr
                                .iter()
                                .filter_map(|item| {
                                    let role = item.get("role")?.as_str()?.to_string();
                                    let content = item.get("content")?.as_str()?.to_string();
                                    let tokens = estimate_tokens(&content);
                                    Some(TurnEntry { role, content, tokens })
                                })
                                .collect();
                            store.turns.insert(sess.clone(), entries);
                        }
                    }
                }
            }
        }
        store
    }

    pub fn persist(&self) {
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let facts_j = JsonValue::Object(self.facts.iter().map(|(k, v)| (k.clone(), JsonValue::String(v.clone()))).collect());
        let sums_j = JsonValue::Object(self.summaries.iter().map(|(k, v)| (k.clone(), JsonValue::String(v.clone()))).collect());
        let turns_j = JsonValue::Object(
            self.turns
                .iter()
                .map(|(sess, entries)| {
                    let arr = entries
                        .iter()
                        .map(|t| {
                            json_obj([
                                ("role", JsonValue::String(t.role.clone())),
                                ("content", JsonValue::String(t.content.clone())),
                            ])
                        })
                        .collect();
                    (sess.clone(), JsonValue::Array(arr))
                })
                .collect(),
        );
        let root = json_obj([("facts", facts_j), ("summaries", sums_j), ("turns", turns_j)]);
        let tmp = Path::new(&format!("{}.tmp", self.path.display())).to_path_buf();
        if std::fs::write(&tmp, root.to_json_string()).is_ok() {
            let _ = std::fs::rename(&tmp, &self.path);
        }
    }

    pub fn save_fact(&mut self, key: &str, value: &str) {
        let clean_k: String = key.trim().to_lowercase().replace(' ', "_").chars().take(64).collect();
        self.facts.insert(clean_k, value.trim().to_string());
        self.persist();
    }

    pub fn get_fact(&self, key: &str) -> Option<&str> {
        let clean_k: String = key.trim().to_lowercase().replace(' ', "_").chars().take(64).collect();
        self.facts.get(&clean_k).map(String::as_str)
    }

    pub fn add_turn(&mut self, session_id: &str, role: &str, content: &str) {
        let entry = TurnEntry {
            role: role.to_string(),
            content: content.to_string(),
            tokens: estimate_tokens(content),
        };
        self.turns.entry(session_id.to_string()).or_default().push(entry);
    }

    pub fn get_summary(&self, session_id: &str) -> Option<&str> {
        self.summaries.get(session_id).map(String::as_str)
    }

    pub fn get_recent_turns(&self, session_id: &str, max_tokens: usize) -> Vec<(&str, &str)> {
        let Some(entries) = self.turns.get(session_id) else { return Vec::new() };
        let mut selected = Vec::new();
        let mut used = 0usize;
        for entry in entries.iter().rev() {
            if !selected.is_empty() && used + entry.tokens > max_tokens {
                break;
            }
            selected.push((entry.role.as_str(), entry.content.as_str()));
            used += entry.tokens;
        }
        selected.reverse();
        selected
    }

    pub fn maybe_summarize(&mut self, session_id: &str, trigger_tokens: usize, keep_recent: usize) {
        let Some(entries) = self.turns.get(session_id) else { return };
        let total_tok: usize = entries.iter().map(|t| t.tokens).sum();
        if total_tok <= trigger_tokens || entries.len() <= keep_recent {
            self.persist();
            return;
        }
        let split_idx = entries.len() - keep_recent;
        let lines: Vec<String> = entries[..split_idx]
            .iter()
            .rev()
            .take(4)
            .rev()
            .map(|t| format!("{}: {}", t.role.to_uppercase(), t.content))
            .collect();
        let snippet = lines.join(" | ");
        let words: Vec<&str> = snippet.split_whitespace().take(75).collect();
        self.summaries.insert(session_id.to_string(), words.join(" "));
        let kept = entries[split_idx..].to_vec();
        self.turns.insert(session_id.to_string(), kept);
        self.persist();
    }
}
