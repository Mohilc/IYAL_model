//! Persistent Pure-Rust OKF + Hybrid RAG + System-1 Jev-style Reranker & Sufficiency Gate.

#[cfg(feature = "rag-okf")]
mod inner {
use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::json::{json_obj, parse_json, JsonValue};

const EMBED_DIM: usize = 256;

#[derive(Debug, Clone, Default)]
pub struct OkfMeta {
    pub doc_type: String,
    pub title: String,
    pub tags: Vec<String>,
    pub trust: String,
}

#[derive(Debug, Clone)]
pub struct RagChunk {
    pub source: String,
    pub content: String,
    pub embedding: Vec<f32>,
    pub tokens: HashSet<String>,
    pub okf_type: String,
    pub title: String,
    pub tags: Vec<String>,
    pub trust: String,
    pub simhash: u64,
    pub page_slice: Option<(u64, usize)>,
    pub pruned: bool,
}

#[derive(Debug, Clone)]
pub struct RagHit {
    pub source: String,
    pub snippet: String,
    pub score: f64,
    pub okf_type: String,
    pub title: String,
}

#[derive(Debug, Clone)]
pub struct JevDecision {
    pub sufficient: bool,
    pub confidence: f64,
    pub coverage: f64,
    pub contradiction: bool,
    pub abstain: bool,
    pub noul_reason: String,
    pub doc_type: String,
    pub hits: Vec<RagHit>,
}

fn extract_fact_numbers(text: &str, query_tokens: &[String]) -> Vec<String> {
    let mut nums = Vec::new();
    let b = text.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_digit() {
            // Skip digits glued to letters like "room1" or "esp32" when already part of entity identifiers.
            let prev_alpha = i > 0 && b[i - 1].is_ascii_alphabetic();
            let start = i;
            while i < b.len() && (b[i].is_ascii_digit() || (b[i] == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit())) {
                i += 1;
            }
            if !prev_alpha {
                let s = text[start..i].to_string();
                if !query_tokens.iter().any(|qt| qt == &s) && !nums.contains(&s) {
                    nums.push(s);
                }
            }
        } else {
            i += 1;
        }
    }
    nums
}

fn detect_hit_contradiction(q_tokens: &[String], h1: &RagHit, h2: &RagHit) -> Option<String> {
    let t1_all = format!("{} {}", h1.title, h1.snippet);
    let t2_all = format!("{} {}", h2.title, h2.snippet);
    let tok1 = tokenize_content(&t1_all);
    let tok2 = tokenize_content(&t2_all);
    let shared_q = q_tokens
        .iter()
        .filter(|qt| tok1.contains(*qt) && tok2.contains(*qt))
        .count();
    if shared_q < 2 {
        return None;
    }

    let n1 = extract_fact_numbers(&h1.snippet, q_tokens);
    let n2 = extract_fact_numbers(&h2.snippet, q_tokens);
    if !n1.is_empty() && !n2.is_empty() && n1 != n2 {
        let overlap = n1.iter().filter(|x| n2.contains(x)).count();
        if overlap == 0 {
            return Some(format!(
                "Conflicting numeric facts ({:?} vs {:?}) across '{}' and '{}'",
                n1, n2, h1.title, h2.title
            ));
        }
    }

    const OPPOSITES: [(&str, &str); 5] = [
        ("enabled", "disabled"),
        ("active", "inactive"),
        ("allow", "deny"),
        ("open", "closed"),
        ("required", "optional"),
    ];
    for (a, b) in OPPOSITES {
        if (tok1.iter().any(|t| t == a) && tok2.iter().any(|t| t == b))
            || (tok1.iter().any(|t| t == b) && tok2.iter().any(|t| t == a))
        {
            return Some(format!(
                "Conflicting state ({a}/{b}) across '{}' and '{}'",
                h1.title, h2.title
            ));
        }
    }
    None
}

/// Parse optional OKF YAML frontmatter (`--- ... ---`) and return (OkfMeta, body_without_frontmatter).
pub fn parse_okf_document(source: &str, raw: &str) -> (OkfMeta, String) {
    let mut meta = OkfMeta {
        doc_type: "raw".to_string(),
        title: Path::new(source)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("note")
            .to_string(),
        tags: Vec::new(),
        trust: "standard".to_string(),
    };

    let normalized = raw.replace("\r\n", "\n");
    let trimmed = normalized.trim_start();
    let mut body = normalized.as_str();

    if let Some(after_open) = trimmed.strip_prefix("---\n") {
        if let Some(end_idx) = after_open.find("\n---") {
            let yaml_block = &after_open[..end_idx];
            let rest_start = end_idx + 4;
            body = after_open[rest_start..].trim_start_matches('\n');
            for line in yaml_block.lines() {
                let Some((k, v)) = line.split_once(':') else { continue };
                let key = k.trim().to_lowercase();
                let val = v.trim().trim_matches('"').trim_matches('\'');
                match key.as_str() {
                    "type" if !val.is_empty() => meta.doc_type = val.to_lowercase(),
                    "title" if !val.is_empty() => meta.title = val.to_string(),
                    "trust" if !val.is_empty() => meta.trust = val.to_lowercase(),
                    "tags" => {
                        let cleaned = val.trim_start_matches('[').trim_end_matches(']');
                        meta.tags = cleaned
                            .split(',')
                            .map(|t| t.trim().trim_matches('"').trim_matches('\'').to_lowercase())
                            .filter(|t| !t.is_empty())
                            .collect();
                    }
                    _ => {}
                }
            }
        }
    }

    for line in body.lines() {
        if let Some(h) = line.trim().strip_prefix("# ") {
            if meta.doc_type != "raw" || meta.title == Path::new(source).file_stem().and_then(|s| s.to_str()).unwrap_or("note") {
                let heading = h.trim();
                if !heading.is_empty() && meta.title == Path::new(source).file_stem().and_then(|s| s.to_str()).unwrap_or("note") {
                    meta.title = heading.to_string();
                }
            }
            break;
        }
    }

    (meta, body.trim().to_string())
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

fn simhash64(text: &str) -> u64 {
    let mut acc = [0i32; 64];
    for tok in tokenize_content(text) {
        let (h1, h2) = fnv1a_pair(&tok);
        let h = ((h1 as u64) << 32) | (h2 as u64);
        for bit in 0..64 {
            if ((h >> bit) & 1) == 1 {
                acc[bit] += 1;
            } else {
                acc[bit] -= 1;
            }
        }
    }
    let mut sig = 0u64;
    for bit in 0..64 {
        if acc[bit] >= 0 {
            sig |= 1u64 << bit;
        }
    }
    sig
}

fn simhash_similarity(a: u64, b: u64) -> f64 {
    let dist = (a ^ b).count_ones() as f64;
    1.0 - (dist / 64.0)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(&x, &y)| (x as f64) * (y as f64)).sum()
}

fn read_page(file: Option<&mut std::fs::File>, slice: Option<(u64, usize)>) -> Option<String> {
    let (f, (off, len)) = (file?, slice?);
    if f.seek(SeekFrom::Start(off)).is_err() {
        return None;
    }
    let mut buf = vec![0u8; len];
    if f.read_exact(&mut buf).is_err() {
        return None;
    }
    Some(String::from_utf8_lossy(&buf).to_string())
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
                            let meta = OkfMeta {
                                doc_type: item.get("okf_type").and_then(|x| x.as_str()).unwrap_or("raw").to_string(),
                                title: item.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                                tags: item
                                    .get("tags")
                                    .and_then(|x| x.as_array())
                                    .map(|a| a.iter().filter_map(|t| t.as_str().map(str::to_string)).collect())
                                    .unwrap_or_default(),
                                trust: item.get("trust").and_then(|x| x.as_str()).unwrap_or("standard").to_string(),
                            };
                            store.push_chunk(source, content, &meta);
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
        // Offloaded chunks have empty in-memory `content`; recover their text from the page file
        // so that persisting the index never discards notes that are currently paged out.
        let mut page_file = self
            .page_file_path()
            .and_then(|p| std::fs::File::open(p).ok());
        let arr: Vec<JsonValue> = self
            .chunks
            .iter()
            .map(|c| {
                let content = if c.content.is_empty() {
                    read_page(page_file.as_mut(), c.page_slice).unwrap_or_default()
                } else {
                    c.content.clone()
                };
                json_obj([
                    ("source", JsonValue::String(c.source.clone())),
                    ("content", JsonValue::String(content)),
                    ("okf_type", JsonValue::String(c.okf_type.clone())),
                    ("title", JsonValue::String(c.title.clone())),
                    ("trust", JsonValue::String(c.trust.clone())),
                    ("tags", JsonValue::Array(c.tags.iter().map(|t| JsonValue::String(t.clone())).collect())),
                ])
            })
            .collect();
        let root = json_obj([("chunks", JsonValue::Array(arr))]);
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        if std::fs::write(&tmp, root.to_json_string()).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    fn push_chunk(&mut self, source: &str, content: &str, meta: &OkfMeta) {
        let embedding = hash_trigram_embed(content);
        let tokens: HashSet<String> = tokenize_content(content).into_iter().collect();
        let simhash = simhash64(content);
        self.chunks.push(RagChunk {
            source: source.to_string(),
            content: content.to_string(),
            embedding,
            tokens,
            okf_type: meta.doc_type.clone(),
            title: meta.title.clone(),
            tags: meta.tags.clone(),
            trust: meta.trust.clone(),
            simhash,
            page_slice: None,
            pruned: false,
        });
    }

    fn page_file_path(&self) -> Option<PathBuf> {
        self.path.as_ref().map(|p| {
            let mut pb = p.clone();
            pb.set_file_name("iyal_rag_pages.bin");
            pb
        })
    }

    /// Unified-memory pruning: offload dense embeddings (and disk-backed chunk text) under low RAM.
    pub fn prune_to_low_ram(&mut self) -> usize {
        let page_path = self.page_file_path();
        // Append-only: existing page slices must stay valid across repeated prunes, so the
        // page file is never truncated here. Already-paged chunks are skipped below.
        let mut page_file = page_path.as_ref().and_then(|p| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .read(true)
                .open(p)
                .ok()
        });
        let mut pruned_count = 0usize;

        for chunk in &mut self.chunks {
            if !chunk.embedding.is_empty() {
                chunk.embedding.clear();
                chunk.embedding.shrink_to_fit();
            }
            if let Some(f) = page_file.as_mut() {
                if !chunk.content.is_empty() {
                    let bytes = chunk.content.as_bytes();
                    if let Ok(off) = f.seek(SeekFrom::End(0)) {
                        if f.write_all(bytes).is_ok() {
                            chunk.page_slice = Some((off, bytes.len()));
                            chunk.content.clear();
                            chunk.content.shrink_to_fit();
                        }
                    }
                }
            }
            if !chunk.pruned {
                chunk.pruned = true;
                pruned_count += 1;
            }
        }
        pruned_count
    }

    /// Unified-memory on-demand un-pruning: rehydrate only the top-K relevant chunks for a complex task.
    pub fn unprune_for_query(&mut self, query: &str, top_k: usize) -> usize {
        let q_tokens = tokenize_content(query);
        let q_sim = simhash64(query);
        let mut ranked: Vec<(usize, f64)> = self
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.pruned)
            .map(|(idx, c)| {
                let lex = q_tokens.iter().filter(|t| c.tokens.contains(*t)).count() as f64;
                let tag = q_tokens
                    .iter()
                    .filter(|t| c.tags.iter().any(|tg| tg == *t) || c.title.to_lowercase().contains(t.as_str()))
                    .count() as f64;
                let sim = simhash_similarity(q_sim, c.simhash);
                (idx, lex * 2.0 + tag * 1.5 + sim)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k.max(1));

        let page_path = self.page_file_path();
        let mut page_file = page_path
            .as_ref()
            .and_then(|p| std::fs::File::open(p).ok());
        let mut restored = 0usize;

        for (idx, _) in ranked {
            let chunk = &mut self.chunks[idx];
            if chunk.content.is_empty() {
                if let Some(restored_txt) = read_page(page_file.as_mut(), chunk.page_slice) {
                    chunk.content = restored_txt;
                }
            }
            if chunk.embedding.is_empty() && !chunk.content.is_empty() {
                chunk.embedding = hash_trigram_embed(&chunk.content);
            }
            if !chunk.content.is_empty() {
                chunk.pruned = false;
                restored += 1;
            }
        }
        restored
    }

    pub fn pruned_count(&self) -> usize {
        self.chunks.iter().filter(|c| c.pruned).count()
    }

    pub fn has_source_prefix(&self, prefix: &str) -> bool {
        let norm_prefix = prefix.replace('\\', "/");
        self.chunks.iter().any(|c| c.source.replace('\\', "/").contains(&norm_prefix))
    }

    pub fn ingest_text(&mut self, source: &str, content: &str) -> usize {
        self.chunks.retain(|c| c.source != source);
        let (meta, body) = parse_okf_document(source, content);
        let trimmed = body.trim();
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
                self.push_chunk(source, &clean, &meta);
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
        self.ingest_path_depth(path, 0)
    }

    fn ingest_path_depth(&mut self, path: &Path, depth: usize) -> usize {
        const MAX_INGEST_DEPTH: usize = 8;
        const MAX_INGEST_FILE_BYTES: u64 = 16 * 1024 * 1024;
        if depth > MAX_INGEST_DEPTH {
            return 0;
        }
        let mut total = 0;
        if path.is_file() {
            if path.metadata().map(|m| m.len()).unwrap_or(0) > MAX_INGEST_FILE_BYTES {
                return 0;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
            if ["txt", "md", "markdown", "json", "csv", "py", "rs", "ino"].contains(&ext.as_str()) {
                if let Ok(txt) = std::fs::read_to_string(path) {
                    total += self.ingest_text(&path.to_string_lossy(), &txt);
                }
            }
        } else if path.is_dir() {
            if let Ok(entries) = std::fs::read_dir(path) {
                for ent in entries.flatten() {
                    let p = ent.path();
                    if std::fs::symlink_metadata(&p).map(|m| m.file_type().is_symlink()).unwrap_or(false) {
                        continue;
                    }
                    total += self.ingest_path_depth(&p, depth + 1);
                }
            }
        }
        total
    }

    /// Jev-style System-1 retrieval: calibrated logistic reranker + sufficiency gate ("Noul").
    pub fn search_jev(&self, query: &str, top_k: usize, type_filter: Option<&str>) -> JevDecision {
        self.search_jev_with_threshold(query, top_k, type_filter, 0.56)
    }

    pub fn search_jev_with_threshold(
        &self,
        query: &str,
        top_k: usize,
        type_filter: Option<&str>,
        min_confidence: f64,
    ) -> JevDecision {
        let q_tokens = tokenize_content(query);
        let eff_query = if q_tokens.is_empty() {
            query.to_string()
        } else {
            q_tokens.join(" ")
        };
        let q_vec = hash_trigram_embed(&eff_query);
        let q_sim = simhash64(&eff_query);
        let type_req = type_filter.map(|t| t.trim().to_lowercase()).filter(|t| !t.is_empty());

        let mut candidates: Vec<(f64, &RagChunk)> = self
            .chunks
            .iter()
            .filter(|chunk| !chunk.content.is_empty() || (chunk.pruned && chunk.page_slice.is_some()))
            .filter(|chunk| match &type_req {
                Some(tf) => chunk.okf_type == *tf,
                None => true,
            })
            .filter_map(|chunk| {
                let cos = if chunk.embedding.is_empty() {
                    simhash_similarity(q_sim, chunk.simhash) * 0.65
                } else {
                    cosine(&q_vec, &chunk.embedding).max(0.0)
                };
                let lex_hits = q_tokens.iter().filter(|t| chunk.tokens.contains(*t)).count();
                let lex_recall = if q_tokens.is_empty() {
                    0.0
                } else {
                    (lex_hits as f64) / (q_tokens.len() as f64)
                };

                let title_low = chunk.title.to_lowercase();
                let meta_hits = q_tokens
                    .iter()
                    .filter(|t| {
                        chunk.tags.iter().any(|tg| tg == *t)
                            || title_low.contains(t.as_str())
                            || chunk.okf_type == **t
                    })
                    .count();
                let tag_match = if q_tokens.is_empty() {
                    0.0
                } else {
                    (meta_hits as f64) / (q_tokens.len() as f64)
                };
                let okf_prior = if chunk.trust == "canonical" {
                    1.0
                } else if chunk.okf_type != "raw" {
                    0.65
                } else {
                    0.25
                };

                // Calibrated System-1 logistic scoring: p in (0, 1)
                let z = -1.65 + 2.40 * lex_recall + 1.80 * cos + 1.15 * tag_match + 0.45 * okf_prior;
                let prob = 1.0 / (1.0 + (-z).exp());

                if (lex_hits > 0 || meta_hits > 0 || cos > 0.10) && prob >= 0.45 {
                    Some(((prob * 10000.0).round() / 10000.0, chunk))
                } else {
                    None
                }
            })
            .collect();

        candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(top_k.max(2).max(1));

        let needs_page_read = candidates
            .iter()
            .any(|(_, chunk)| chunk.content.is_empty() && chunk.page_slice.is_some());
        let mut page_file = if needs_page_read {
            self.page_file_path().and_then(|p| std::fs::File::open(p).ok())
        } else {
            None
        };

        let mut scored: Vec<RagHit> = candidates
            .into_iter()
            .map(|(score, chunk)| {
                let snippet = if chunk.content.is_empty() {
                    read_page(page_file.as_mut(), chunk.page_slice).unwrap_or_default()
                } else {
                    chunk.content.clone()
                };
                RagHit {
                    source: chunk.source.clone(),
                    snippet,
                    score,
                    okf_type: chunk.okf_type.clone(),
                    title: chunk.title.clone(),
                }
            })
            .collect();

        let confidence = scored.first().map(|h| h.score).unwrap_or(0.0);
        let coverage = if let Some(top) = scored.first() {
            let top_tokens = tokenize_content(&format!("{} {}", top.title, top.snippet));
            if q_tokens.is_empty() {
                1.0
            } else {
                let matched = q_tokens.iter().filter(|t| top_tokens.contains(*t)).count();
                ((matched as f64) / (q_tokens.len() as f64) * 10000.0).round() / 10000.0
            }
        } else {
            0.0
        };

        let mut conflict_reason: Option<String> = None;
        if let Some(first) = scored.first() {
            for other in scored.iter().skip(1) {
                if other.score < 0.45 {
                    continue;
                }
                if let Some(reason) = detect_hit_contradiction(&q_tokens, first, other) {
                    conflict_reason = Some(reason);
                    break;
                }
            }
        }
        scored.truncate(top_k.max(1));

        let contradiction = conflict_reason.is_some();
        let sufficient = !contradiction && confidence >= min_confidence && (coverage >= 0.25 || q_tokens.is_empty());
        let abstain = !sufficient;
        let noul_reason = if let Some(r) = conflict_reason {
            r
        } else if sufficient {
            "verified".to_string()
        } else {
            "insufficient_evidence".to_string()
        };
        let doc_type = scored
            .first()
            .map(|h| h.okf_type.clone())
            .unwrap_or_else(|| "general".to_string());

        JevDecision {
            sufficient,
            confidence,
            coverage,
            contradiction,
            abstain,
            noul_reason,
            doc_type,
            hits: scored,
        }
    }

    #[allow(dead_code)]
    pub fn search(&self, query: &str, top_k: usize) -> Vec<RagHit> {
        self.search_jev(query, top_k, None).hits
    }
}
}

#[cfg(feature = "rag-okf")]
pub use inner::*;

#[cfg(not(feature = "rag-okf"))]
#[derive(Debug, Clone)]
pub struct RagHit {
    pub source: String,
    pub snippet: String,
    pub score: f64,
    pub okf_type: String,
    pub title: String,
}

#[cfg(not(feature = "rag-okf"))]
#[derive(Debug, Clone)]
pub struct JevDecision {
    pub sufficient: bool,
    pub confidence: f64,
    pub coverage: f64,
    pub contradiction: bool,
    pub abstain: bool,
    pub noul_reason: String,
    pub doc_type: String,
    pub hits: Vec<RagHit>,
}

#[cfg(not(feature = "rag-okf"))]
#[derive(Debug, Clone)]
pub struct RagChunkStub;

#[cfg(not(feature = "rag-okf"))]
pub struct LocalRagStore {
    pub path: Option<std::path::PathBuf>,
    pub chunks: Vec<RagChunkStub>,
}

#[cfg(not(feature = "rag-okf"))]
impl LocalRagStore {
    pub fn new() -> Self { Self { path: None, chunks: Vec::new() } }
    pub fn load(path: std::path::PathBuf) -> Self { Self { path: Some(path), chunks: Vec::new() } }
    pub fn has_source_prefix(&self, _: &str) -> bool { false }
    pub fn ingest_text(&mut self, _: &str, _: &str) -> usize { 0 }
    pub fn ingest_path(&mut self, _: &std::path::Path) -> usize { 0 }
    pub fn prune_to_low_ram(&mut self) -> usize { 0 }
    pub fn unprune_for_query(&mut self, _: &str, _: usize) -> usize { 0 }
    pub fn pruned_count(&self) -> usize { 0 }
    pub fn search_jev(&self, _: &str, _: usize, _: Option<&str>) -> JevDecision {
        JevDecision {
            sufficient: false,
            confidence: 0.0,
            coverage: 0.0,
            contradiction: false,
            abstain: true,
            noul_reason: "rag_okf_disabled".into(),
            doc_type: "general".into(),
            hits: Vec::new(),
        }
    }
    pub fn search_jev_with_threshold(&self, _: &str, _: usize, _: Option<&str>, _: f64) -> JevDecision {
        self.search_jev("", 0, None)
    }
    #[allow(dead_code)]
    pub fn search(&self, _: &str, _: usize) -> Vec<RagHit> { Vec::new() }
}
