//! Automatic multi-source discovery of local GGUF, .iyal, Ollama blobs, and Hugging Face snapshots.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::json::parse_json;
use crate::model::gguf::GGUF_MAGIC;

#[derive(Debug, Clone)]
pub struct DiscoveredModel {
    pub source: String,       // "local_gguf" | "local_iyal" | "ollama_blob" | "huggingface" | "custom_dir"
    pub display_name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub gguf_valid: bool,
    pub note: String,
}

pub fn has_gguf_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && magic == GGUF_MAGIC
}

pub fn has_iyal_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else { return false };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"IYAL"
}

fn scan_dir_models(dir: &Path, source_tag: &str, out: &mut Vec<DiscoveredModel>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        if ext == "gguf" {
            let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
            let valid = has_gguf_magic(&p);
            out.push(DiscoveredModel {
                source: source_tag.into(),
                display_name: p.file_name().and_then(|n| n.to_str()).unwrap_or("model.gguf").to_string(),
                path: p,
                size_bytes: sz,
                gguf_valid: valid,
                note: if valid { "Standalone GGUF".into() } else { "Invalid/incomplete GGUF header".into() },
            });
        } else if ext == "iyal" {
            let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
            let valid = has_iyal_magic(&p);
            out.push(DiscoveredModel {
                source: "local_iyal".into(),
                display_name: p.file_name().and_then(|n| n.to_str()).unwrap_or("model.iyal").to_string(),
                path: p,
                size_bytes: sz,
                gguf_valid: valid,
                note: if valid { "Native IYAL compiled binary".into() } else { "Invalid IYAL header".into() },
            });
        }
    }
}

fn scan_ollama_store(home: &Path, out: &mut Vec<DiscoveredModel>) {
    let ollama_root = home.join(".ollama").join("models");
    let manifests = ollama_root.join("manifests");
    let blobs = ollama_root.join("blobs");
    if !manifests.is_dir() || !blobs.is_dir() {
        return;
    }

    let mut stack = vec![manifests.clone()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&cur) else { continue };
        for ent in entries.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&p) else { continue };
            let Ok(json) = parse_json(&raw) else { continue };
            let Some(layers) = json.get("layers").and_then(|v| v.as_array()) else { continue };

            for layer in layers {
                let media = layer.get("mediaType").and_then(|v| v.as_str()).unwrap_or("");
                if !media.contains("ollama.image.model") {
                    continue;
                }
                let digest = layer.get("digest").and_then(|v| v.as_str()).unwrap_or("");
                if !digest.starts_with("sha256:") {
                    continue;
                }
                let blob_name = digest.replace(':', "-");
                let blob_path = blobs.join(blob_name);
                if !blob_path.is_file() {
                    continue;
                }
                let sz = blob_path.metadata().map(|m| m.len()).unwrap_or(0);
                let is_gguf = has_gguf_magic(&blob_path);
                let rel = p.strip_prefix(&manifests).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                out.push(DiscoveredModel {
                    source: "ollama_blob".into(),
                    display_name: format!("ollama:{rel}"),
                    path: blob_path,
                    size_bytes: sz,
                    gguf_valid: is_gguf,
                    note: if is_gguf {
                        "Ollama model blob verified as standalone GGUF".into()
                    } else {
                        "Non-GGUF Ollama blob (skipped as standalone GGUF)".into()
                    },
                });
            }
        }
    }
}

fn scan_hf_cache(home: &Path, out: &mut Vec<DiscoveredModel>) {
    let hub = home.join(".cache").join("huggingface").join("hub");
    let Ok(entries) = std::fs::read_dir(&hub) else { return };
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let snapshots = p.join("snapshots");
        let Ok(snaps) = std::fs::read_dir(&snapshots) else { continue };
        for snap in snaps.flatten() {
            let sp = snap.path();
            if !sp.is_dir() {
                continue;
            }
            scan_dir_models(&sp, "huggingface", out);
            let cfg = sp.join("config.json");
            if cfg.is_file() {
                if let Ok(entries_s) = std::fs::read_dir(&sp) {
                    let has_st = entries_s
                        .flatten()
                        .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("safetensors"));
                    if has_st {
                        let model_dir_name = p.file_name().and_then(|n| n.to_str()).unwrap_or("hf-model").to_string();
                        out.push(DiscoveredModel {
                            source: "huggingface".into(),
                            display_name: model_dir_name,
                            path: sp,
                            size_bytes: 0,
                            gguf_valid: false,
                            note: "Safetensors HF snapshot detected (convert to GGUF before native import)".into(),
                        });
                    }
                }
            }
        }
    }
}

pub fn discover_all_models(extra_dirs: &[PathBuf]) -> Vec<DiscoveredModel> {
    let mut out = Vec::new();
    let models_dir = if Path::new("models").is_dir() {
        PathBuf::from("models")
    } else {
        PathBuf::from("../models")
    };
    scan_dir_models(&models_dir, "local_gguf", &mut out);

    for d in extra_dirs {
        scan_dir_models(d, "custom_dir", &mut out);
    }

    if let Ok(env_dirs) = std::env::var("IYAL_MODEL_DIRS") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for raw in env_dirs.split(sep).filter(|s| !s.trim().is_empty()) {
            scan_dir_models(Path::new(raw.trim()), "custom_dir", &mut out);
        }
    }

    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from);
    if let Some(h) = home {
        scan_ollama_store(&h, &mut out);
        scan_hf_cache(&h, &mut out);
    }

    out.sort_by(|a, b| a.display_name.cmp(&b.display_name));
    out
}
