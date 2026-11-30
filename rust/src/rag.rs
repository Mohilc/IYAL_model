//! Persistent Pure-Rust local hybrid RAG (L2-normalized trigram/word vector + lexical overlap).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::json::{json_obj, parse_json, JsonValue};

const EMBED_DIM: usize = 256;

#[derive(Debug, Clone)]
pub struct RagChunk {
    pub source: String,
    pub content: String,
    pub embedding: Vec<f32>,
    pub tokens: HashSet<String>,
}

#[derive(Debug, Clone)]
pub struct RagHit {
    pub source: String,
    pub snippet: String,
    pub score: f64,
}

fn fnv1a_pair(s: &str) -> (u32, u32) {
    let mut h1: u32 = 0x811c_9dc5;
    let mut h2: u32 = 0x9e37_79b9;
    for &b in s.as_bytes() {
        h1 ^= b as u32;
        h1 = h1.wrapping_mul(0x0100_0193);
        h2 ^= (b as u32).wrapping_mul(31);
        h2 = h2.rotate_left(5).wrapping_mul(0x85eb_ca6b);
    }
    (h1, h2)
}

fn tokenize_content(text: &str) -> Vec<String> {
    let stopwords: HashSet<&str> = [
        "a", "an", "and", "are", "docs", "find", "for", "from", "how", "in", "is", "look",
        "my", "notes", "of", "on", "search", "the", "to", "up", "what",
    ]
    .into_iter()
    .collect();

    text.split(|c: char| !c.is_alphanumeric())
        .map(|t| t.to_lowercase())
        .filter(|t| t.len() >= 2 && !stopwords.contains(t.as_str()))
        .collect()
}

pub fn hash_trigram_embed(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0f32; EMBED_DIM];
    let norm = text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    if norm.is_empty() {
        return vec;
    }

    for tok in norm.split_whitespace() {
        let (b, s) = fnv1a_pair(tok);
        let idx = (b as usize) % EMBED_DIM;
        vec[idx] += if (s & 1) == 0 { 1.0 } else { -1.0 };
    }
    let padded = format!(" {norm} ");
    let chars: Vec<char> = padded.chars().collect();
    for win in chars.windows(3) {
        let tri: String = win.iter().collect();
        let (b, s) = fnv1a_pair(&tri);
        let idx = (b as usize) % EMBED_DIM;
        vec[idx] += if (s & 1) == 0 { 1.0 } else { -1.0 };
    }

    let mag = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if mag > 0.0 {
        for v in &mut vec {
            *v /= mag;
        }
    }
    vec
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum()
}

pub struct LocalRagStore {
    pub path: Option<PathBuf>,
    pub chunks: Vec<RagChunk>,
}

impl LocalRagStore {
    pub fn new() -> Self {
        Self { path: None, chunks: Vec::new() }
    }

    pub fn load(path: PathBuf) -> Self {
        let mut store = Self { path: Some(path.clone()), chunks: Vec::new() };
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(v) = parse_json(&raw) {
                if let Some(arr) = v.get("chunks").and_then(|x| x.as_array()) {
                    for item in arr {
                        let source = item.get("source").and_then(|x| x.as_str()).unwrap_or("");
                        let content = item.get("content").and_then(|x| x.as_str()).unwrap_or("");
                        if !content.is_empty() {
                            store.push_chunk(source, content);
                        }
                    }
                }
            }
        }
        store
    }

    fn persist(&self) {
        let Some(path) = &self.path else { return };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let arr: Vec<JsonValue> = self
            .chunks
            .iter()
            .map(|c| json_obj([("source", JsonValue::String(c.source.clone())), ("content", JsonValue::String(c.content.clone()))]))
            .collect();
        let root = json_obj([("chunks", JsonValue::Array(arr))]);
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        if std::fs::write(&tmp, root.to_json_string()).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    fn push_chunk(&mut self, source: &str, content: &str) {
        let embedding = hash_trigram_embed(content);
        let tokens: HashSet<String> = tokenize_content(content).into_iter().collect();
        self.chunks.push(RagChunk {
            source: source.to_string(),
            content: content.to_string(),
            embedding,
            tokens,
        });
    }

    pub fn ingest_text(&mut self, source: &str, content: &str) -> usize {
        self.chunks.retain(|c| c.source != source);
        let trimmed = content.trim();
        if trimmed.is_empty() {
            self.persist();
            return 0;
        }
        let mut added = 0;
        let chars: Vec<char> = trimmed.chars().collect();
        let mut start = 0;
        let chunk_len = 600usize;
        let step = 500usize;
        while start < chars.len() {
            let end = (start + chunk_len).min(chars.len());
            let slice: String = chars[start..end].iter().collect();
            let clean = slice.trim().to_string();
            if !clean.is_empty() {
                self.push_chunk(source, &clean);
                added += 1;
            }
            if end >= chars.len() {
                break;
            }
            start += step;
        }
        self.persist();
        added
    }

    pub fn ingest_path(&mut self, path: &Path) -> usize {
        let mut total = 0;
        if path.is_file() {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            if ["txt", "md", "markdown", "json", "csv", "py", "rs", "ino"].contains(&ext.as_str()) {
                if let Ok(txt) = std::fs::read_to_string(path) {
                    total += self.ingest_text(&path.to_string_lossy(), &txt);
                }
            }
        } else if path.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for ent in entries.flatten() {
                    total += self.ingest_path(&ent.path());
                }
            }
        }
        total
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<RagHit> {
        let q_tokens = tokenize_content(query);
        let eff_query = if q_tokens.is_empty() {
            query.to_string()
        } else {
            q_tokens.join(" ")
        };
        let q_vec = hash_trigram_embed(&eff_query);

        let mut scored: Vec<RagHit> = self
            .chunks
            .iter()
            .filter_map(|chunk| {
                let cos = cosine(&q_vec, &chunk.embedding);
                let lex_hits = q_tokens.iter().filter(|t| chunk.tokens.contains(*t)).count();
                let lex_bonus = if q_tokens.is_empty() {
                    0.0
                } else {
                    (lex_hits as f64) / (q_tokens.len() as f64)
                };
                let score = cos * 0.35 + lex_bonus * 0.65;
                if lex_hits > 0 || cos > 0.08 {
                    Some(RagHit {
                        source: chunk.source.clone(),
                        snippet: chunk.content.clone(),
                        score: (score * 10000.0).round() / 10000.0,
                    })
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k.max(1));
        scored
    }
}
