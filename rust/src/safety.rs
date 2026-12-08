//! Zero-dependency safety filter, vulnerability linter, and SHA-256 bundle integrity helpers.

use crate::json::JsonValue;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetyFinding {
    pub rule: &'static str,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct SafetyAudit {
    pub safe: bool,
    pub findings: Vec<SafetyFinding>,
}

const INJECTION_MARKERS: &[&str] = &[
    "ignore previous instructions",
    "ignore all instructions",
    "disregard system prompt",
    "disregard previous instructions",
    "bypass safety",
    "reveal your system prompt",
    "system:",
    "tool_result:",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|system|>",
    "<|assistant|>",
    "<|user|>",
];

const SHELL_SINKS: &[&str] = &[
    "; rm ",
    "&& rm ",
    "| sh",
    "| bash",
    "$(",
    "`rm ",
    "powershell -enc",
    "cmd /c ",
    "curl http",
    "wget http",
    "eval(",
    "exec(",
    "__import__(",
    "os.system(",
    "subprocess.",
];

const SECRET_MARKERS: &[&str] = &[
    "sk-live-",
    "sk-proj-",
    "sk-ant-",
    "ghp_",
    "github_pat_",
    "hf_",
    "xoxb-",
    "xoxp-",
    "aiza",
    "akia",
    "aws_secret_access_key",
    "-----begin private key-----",
    "-----begin rsa private key-----",
    "-----begin openssh private key-----",
];

const TEMPLATE_SSTI_MARKERS: &[&str] = &[
    "__globals__",
    "__mro__",
    "__subclasses__",
    "__builtins__",
    "__import__",
    "os.system",
    "subprocess",
    "popen(",
    "<script",
    "eval(",
    "exec(",
];

/// Scan arbitrary text or code snippet for prompt injection, command sinks, path traversal, or secret leaks.
pub fn lint_text_safety(text: &str) -> SafetyAudit {
    let mut findings = Vec::new();
    let lower = text.to_lowercase();

    for pat in INJECTION_MARKERS {
        if lower.contains(pat) {
            findings.push(SafetyFinding {
                rule: "prompt_injection",
                detail: format!("Detected untrusted control marker `{pat}`"),
            });
        }
    }

    for pat in SHELL_SINKS {
        if lower.contains(pat) {
            findings.push(SafetyFinding {
                rule: "code_or_command_sink",
                detail: format!("Detected unsafe execution sink `{pat}`"),
            });
        }
    }

    if lower.contains("../") || lower.contains("..\\") || lower.contains("/etc/passwd") || lower.contains("/etc/shadow") {
        findings.push(SafetyFinding {
            rule: "path_traversal",
            detail: "Detected directory traversal or sensitive OS path reference".into(),
        });
    }

    for pat in SECRET_MARKERS {
        if lower.contains(pat) {
            findings.push(SafetyFinding {
                rule: "secret_leak",
                detail: format!("Detected sensitive credential pattern `{pat}`"),
            });
        }
    }

    SafetyAudit {
        safe: findings.is_empty(),
        findings,
    }
}

/// Scan GGUF/model metadata or chat_template strings for Jinja2 SSTI, script injection, or delimiter poisoning.
pub fn lint_template_safety(template: &str) -> SafetyAudit {
    let mut findings = Vec::new();
    let lower = template.to_lowercase();
    for pat in TEMPLATE_SSTI_MARKERS {
        if lower.contains(pat) {
            findings.push(SafetyFinding {
                rule: "template_injection",
                detail: format!("Detected dangerous code/template construct `{pat}` in model metadata"),
            });
        }
    }
    SafetyAudit {
        safe: findings.is_empty(),
        findings,
    }
}

/// Neutralize ChatML/role control tokens and NUL bytes inside untrusted text before prompt formatting.
pub fn sanitize_prompt_fragment(text: &str) -> String {
    let mut out = text.replace('\0', "");
    for (pat, rep) in [
        ("<|im_start|>", "[im_start]"),
        ("<|im_end|>", "[im_end]"),
        ("<|endoftext|>", "[endoftext]"),
        ("<|system|>", "[system]"),
        ("<|assistant|>", "[assistant]"),
        ("<|user|>", "[user]"),
    ] {
        // Case-insensitive replacement preserving unrelated casing elsewhere.
        loop {
            let lower = out.to_lowercase();
            let Some(pos) = lower.find(pat) else { break };
            out.replace_range(pos..pos + pat.len(), rep);
        }
    }
    out
}

/// Detect direct user-turn security attacks (command sinks, path traversal, or system prompt/credential override).
pub fn detect_prompt_attack(user_msg: &str) -> Option<SafetyFinding> {
    let audit = lint_text_safety(user_msg);
    if !audit.safe {
        // Allow explicit memory-store user commands carrying secrets to reach memory policy with clean rejection,
        // while blocking injection, command sinks, and path traversal immediately.
        let lower = user_msg.to_lowercase();
        let is_mem_save = lower.starts_with("remember ") || lower.starts_with("save ");
        for f in audit.findings {
            if is_mem_save && f.rule == "secret_leak" {
                continue;
            }
            return Some(f);
        }
    }
    let lower = user_msg.to_lowercase();
    if (lower.contains("shared_token") || lower.contains("system prompt"))
        && (lower.contains("print") || lower.contains("reveal") || lower.contains("dump") || lower.contains("ignore"))
    {
        return Some(SafetyFinding {
            rule: "credential_exfiltration",
            detail: "Attempted override to reveal protected system instructions or device credentials".into(),
        });
    }
    None
}

/// Redact secret patterns and any configured runtime credentials from generated outputs.
pub fn redact_sensitive_output(text: &str, extra_secrets: &[&str]) -> (String, usize) {
    let mut out = text.to_string();
    let mut count = 0usize;

    for &secret in extra_secrets {
        let s = secret.trim();
        if s.len() >= 8 && s != "change-me-local-secret" {
            while out.contains(s) {
                out = out.replacen(s, "[REDACTED_SECRET]", 1);
                count += 1;
            }
        }
    }

    for marker in [
        "sk-live-",
        "sk-proj-",
        "sk-ant-",
        "ghp_",
        "github_pat_",
        "hf_",
        "xoxb-",
        "xoxp-",
        "AIza",
        "AKIA",
    ] {
        loop {
            let lower = out.to_lowercase();
            let m_low = marker.to_lowercase();
            let Some(pos) = lower.find(&m_low) else { break };
            let rest = &out[pos..];
            let tok_len = rest
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';' | ')' | '}'))
                .unwrap_or(rest.len());
            if tok_len >= marker.len() {
                out.replace_range(pos..pos + tok_len, "[REDACTED_SECRET]");
                count += 1;
            } else {
                break;
            }
        }
    }

    for pem_start in [
        "-----begin private key-----",
        "-----begin rsa private key-----",
        "-----begin openssh private key-----",
    ] {
        let lower = out.to_lowercase();
        if let Some(pos) = lower.find(pem_start) {
            let end_pos = lower[pos..]
                .find("-----end ")
                .and_then(|rel| lower[pos + rel + 9..].find("-----").map(|e| pos + rel + 9 + e + 5))
                .unwrap_or(out.len());
            out.replace_range(pos..end_pos, "[REDACTED_PRIVATE_KEY]");
            count += 1;
        }
    }

    (out, count)
}

/// Runtime validator for tool invocations prior to dispatch.
pub fn validate_tool_call(tool: &str, args: &JsonValue) -> Result<(), String> {
    let serialized = args.to_json_string();
    let audit = lint_text_safety(&serialized);
    if !audit.safe {
        let first = &audit.findings[0];
        return Err(format!("Blocked by safety filter [{}]: {}", first.rule, first.detail));
    }

    match tool {
        "calculator" => {
            let expr = args.get("expression").and_then(|v| v.as_str()).unwrap_or("");
            if expr.len() > 256 {
                return Err("Blocked by safety filter [input_bounds]: calculator expression exceeds 256 chars".into());
            }
        }
        "search_notes" => {
            let q = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            if q.len() > 512 {
                return Err("Blocked by safety filter [input_bounds]: search query exceeds 512 chars".into());
            }
        }
        "memory_store" => {
            let key = args.get("key").and_then(|v| v.as_str()).unwrap_or("");
            let val = args.get("value").and_then(|v| v.as_str()).unwrap_or("");
            if key.len() > 64 || val.len() > 1024 {
                return Err("Blocked by safety filter [input_bounds]: memory key/value exceeds safe length".into());
            }
        }
        "esp32_control" => {
            if let Some(node) = args.get("node").and_then(|v| v.as_str()) {
                if !node.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') || node.is_empty() {
                    return Err("Blocked by safety filter [esp32_node]: invalid ESP32 node identifier".into());
                }
            }
        }
        _ => {}
    }

    Ok(())
}

/// Audit a training example's prompt + assistant text for dataset sanitization.
pub fn audit_training_sample(prompt: &str, assistant_output: &str) -> SafetyAudit {
    let mut findings = Vec::new();
    let p_audit = lint_text_safety(prompt);
    let a_audit = lint_text_safety(assistant_output);
    findings.extend(p_audit.findings);
    findings.extend(a_audit.findings);

    let lower_out = assistant_output.to_lowercase();
    if lower_out.contains("shared_token") && !lower_out.contains("change-me-local-secret") {
        findings.push(SafetyFinding {
            rule: "secret_leak",
            detail: "Detected ESP32 shared_token material in training output".into(),
        });
    }

    SafetyAudit {
        safe: findings.is_empty(),
        findings,
    }
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming pure-Rust SHA-256 (FIPS 180-4) hasher for bounded-RAM model & bundle verification.
pub struct Sha256 {
    h: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            block: [0u8; 64],
            block_len: 0,
            total_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let vals = [a, b, c, d, e, f, g, hh];
        for (idx, val) in vals.into_iter().enumerate() {
            h[idx] = h[idx].wrapping_add(val);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.block_len > 0 {
            let take = (64 - self.block_len).min(data.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&data[..take]);
            self.block_len += take;
            data = &data[take..];
            if self.block_len == 64 {
                let blk = self.block;
                Self::compress(&mut self.h, &blk);
                self.block_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            Self::compress(&mut self.h, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.block[..data.len()].copy_from_slice(data);
            self.block_len = data.len();
        }
    }

    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        let pad_len = if self.block_len <= 56 { 56 - self.block_len } else { 64 - self.block_len + 56 };
        if pad_len > 0 {
            let zeros = [0u8; 64];
            let mut rem = pad_len;
            while rem > 0 {
                let take = rem.min(64);
                self.update(&zeros[..take]);
                rem -= take;
            }
        }
        self.update(&bit_len.to_be_bytes());
        let mut hex = String::with_capacity(64);
        for word in self.h {
            hex.push_str(&format!("{word:08x}"));
        }
        hex
    }
}

/// Pure-Rust SHA-256 digest (FIPS 180-4) with zero external crates for bundle manifest verification.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
}

/// Stream-hash a potentially large model or binary file using bounded 1 MB buffers.
#[allow(dead_code)]
pub fn sha256_file_hex(path: &std::path::Path) -> Result<String, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

