//! Pure-Rust Byte-Level BPE Tokenizer & Streaming UTF-8 Detokenizer from GGUF metadata.

use std::collections::{BTreeMap, HashMap};

use crate::model::gguf::{GgufMetaValue, GgufModelInfo};

fn build_byte_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1u8..=0xACu8)
        .chain(0xAEu8..=0xFFu8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let byte = b as u8;
        if !bs.contains(&byte) {
            bs.push(byte);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap_or(' ');
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

#[derive(Debug, Clone)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::new() }
    }

    /// Push decoded raw bytes (may end mid-codepoint for Malayalam/emoji); emits valid UTF-8 chunks.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let up_to = e.valid_up_to();
                    if up_to > 0 {
                        if let Ok(valid) = std::str::from_utf8(&self.pending[..up_to]) {
                            out.push_str(valid);
                        }
                        self.pending.drain(..up_to);
                    }
                    match e.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len.min(self.pending.len()));
                        }
                        None => break, // Incomplete trailing UTF-8 sequence: wait for next token.
                    }
                }
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    pub model_kind: String,
    pub pre_type: String,
    pub vocab: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<String, usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub stop_ids: Vec<u32>,
    pub chat_template: Option<String>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
}

impl BpeTokenizer {
    pub fn from_gguf(gguf: &GgufModelInfo) -> Result<Self, String> {
        let vocab = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufMetaValue::StringArray(arr)) => arr.clone(),
            _ => return Err("GGUF missing tokenizer.ggml.tokens".into()),
        };
        let model_kind = gguf
            .meta_str("tokenizer.ggml.model")
            .unwrap_or("gpt2")
            .to_string();
        let pre_type = gguf
            .meta_str("tokenizer.ggml.pre")
            .unwrap_or("default")
            .to_string();

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();
        let token_types = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(GgufMetaValue::IntArray(arr)) => Some(arr),
            _ => None,
        };

        for (idx, tok) in vocab.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            let is_ctrl = token_types.and_then(|tt| tt.get(idx)).copied().unwrap_or(1) == 3;
            if is_ctrl || (tok.starts_with("<|") && tok.ends_with("|>")) {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::new();
        if let Some(GgufMetaValue::StringArray(m_arr)) = gguf.metadata.get("tokenizer.ggml.merges") {
            merges.reserve(m_arr.len());
            for (rank, m) in m_arr.iter().enumerate() {
                if let Some((a, b)) = m.split_once(' ') {
                    merges.insert(format!("{a}\0{b}"), rank);
                }
            }
        }

        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufMetaValue::as_u64)
            .map(|n| n as u32);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufMetaValue::as_u64)
            .map(|n| n as u32)
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .unwrap_or(0);

        let mut stop_ids = vec![eos_id];
        for st in ["<|im_end|>", "<|endoftext|>", "</s>"] {
            if let Some(&id) = token_to_id.get(st) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }
        let chat_template = gguf.meta_str("tokenizer.chat_template").map(str::to_string);
        let (b2u, u2b) = build_byte_to_unicode();

        Ok(Self {
            model_kind,
            pre_type,
            vocab,
            token_to_id,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            stop_ids,
            chat_template,
            b2u,
            u2b,
        })
    }

    pub fn from_vocab_and_merges(vocab: Vec<String>, merges_list: Vec<(String, String)>, bos_id: Option<u32>, eos_id: u32) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in vocab.iter().enumerate() {
            let id = idx as u32;
            token_to_id.insert(tok.clone(), id);
            if tok.starts_with("<|") && tok.ends_with("|>") {
                special_tokens.push((tok.clone(), id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut merges = HashMap::with_capacity(merges_list.len());
        for (rank, (a, b)) in merges_list.into_iter().enumerate() {
            merges.insert(format!("{a}\0{b}"), rank);
        }
        let (b2u, u2b) = build_byte_to_unicode();
        Self {
            model_kind: "gpt2".into(),
            pre_type: "default".into(),
            vocab,
            token_to_id,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            stop_ids: vec![eos_id],
            chat_template: None,
            b2u,
            u2b,
        }
    }

    #[allow(dead_code)]
    pub fn with_pre_type(mut self, pre: &str) -> Self {
        self.pre_type = pre.to_string();
        self
    }

    fn bpe_piece(&self, piece_bytes: &[u8]) -> Vec<String> {
        let mut word: Vec<String> = piece_bytes
            .iter()
            .map(|&b| self.b2u[b as usize].to_string())
            .collect();
        if word.len() <= 1 || self.merges.is_empty() {
            return word;
        }
        let mut pair_buf = String::with_capacity(64);
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..word.len() - 1 {
                pair_buf.clear();
                pair_buf.push_str(&word[i]);
                pair_buf.push('\0');
                pair_buf.push_str(&word[i + 1]);
                if let Some(&r) = self.merges.get(pair_buf.as_str()) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(i) = best_idx else { break };
            let second = word.remove(i + 1);
            word[i].push_str(&second);
            if word.len() == 1 {
                break;
            }
        }
        word
    }

    fn match_contraction(bytes: &[u8], i: usize) -> Option<usize> {
        if bytes.get(i).copied() != Some(b'\'') {
            return None;
        }
        let b1 = bytes.get(i + 1).copied()?.to_ascii_lowercase();
        let b2 = bytes.get(i + 2).copied().map(|c| c.to_ascii_lowercase());
        match (b1, b2) {
            (b'r', Some(b'e')) | (b'v', Some(b'e')) | (b'l', Some(b'l')) => Some(3),
            (b's', _) | (b't', _) | (b'm', _) | (b'd', _) => Some(2),
            _ => None,
        }
    }

    fn pretokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        // Hardware-light Unicode chunker matching GPT-2 / Qwen2 / Qwen3.5 contractions, words, digits, and whitespace.
        let single_digits = self.pre_type.starts_with("qwen") || self.pre_type.contains("llama3");
        let mut slices = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let start = i;
            if let Some(clen) = Self::match_contraction(bytes, i) {
                i += clen;
                slices.push(&text[start..i]);
                continue;
            }
            let ch = text[i..].chars().next().unwrap();
            if ch == ' ' {
                let next_i = i + ch.len_utf8();
                if next_i < text.len() {
                    let nch = text[next_i..].chars().next().unwrap();
                    if nch.is_alphabetic() {
                        i = next_i;
                        while i < text.len() && text[i..].chars().next().is_some_and(char::is_alphabetic) {
                            i += text[i..].chars().next().unwrap().len_utf8();
                        }
                        slices.push(&text[start..i]);
                        continue;
                    }
                    if !nch.is_whitespace() && !nch.is_ascii_digit() && Self::match_contraction(bytes, next_i).is_none() {
                        i = next_i + nch.len_utf8();
                        slices.push(&text[start..i]);
                        continue;
                    }
                }
                i = next_i;
                slices.push(&text[start..i]);
                continue;
            }
            if ch.is_alphabetic() {
                while i < text.len() && text[i..].chars().next().is_some_and(char::is_alphabetic) {
                    i += text[i..].chars().next().unwrap().len_utf8();
                }
                slices.push(&text[start..i]);
            } else if ch.is_ascii_digit() {
                if single_digits {
                    i += 1;
                } else {
                    while i < text.len() && text[i..].chars().next().is_some_and(|c| c.is_ascii_digit()) && (i - start) < 3 {
                        i += 1;
                    }
                }
                slices.push(&text[start..i]);
            } else if ch == '\n' || ch == '\r' || ch == '\t' {
                while i < text.len() && matches!(bytes[i], b'\n' | b'\r' | b'\t') {
                    i += 1;
                }
                slices.push(&text[start..i]);
            } else {
                i += ch.len_utf8();
                slices.push(&text[start..i]);
            }
        }
        slices
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }
        let mut pos = 0usize;
        while pos < text.len() {
            let mut matched_special = None;
            for (tok, id) in &self.special_tokens {
                if text[pos..].starts_with(tok) {
                    matched_special = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched_special {
                ids.push(id);
                pos += len;
                continue;
            }
            let next_sp = self
                .special_tokens
                .iter()
                .filter_map(|(tok, _)| text[pos..].find(tok).map(|off| pos + off))
                .min()
                .unwrap_or(text.len());
            let segment = &text[pos..next_sp];
            for chunk in self.pretokenize(segment) {
                for tok_str in self.bpe_piece(chunk.as_bytes()) {
                    if let Some(&id) = self.token_to_id.get(&tok_str) {
                        ids.push(id);
                    } else {
                        for &b in tok_str.as_bytes() {
                            let ch_s = self.b2u[b as usize].to_string();
                            if let Some(&bid) = self.token_to_id.get(&ch_s) {
                                ids.push(bid);
                            }
                        }
                    }
                }
            }
            pos = next_sp;
        }
        ids
    }

    pub fn token_to_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
            return tok.as_bytes().to_vec();
        }
        if self.model_kind == "llama" && tok.contains('\u{2581}') {
            return tok.replace('\u{2581}', " ").into_bytes();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.u2b.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                let s = ch.encode_utf8(&mut tmp);
                bytes.extend_from_slice(s.as_bytes());
            }
        }
        bytes
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut dec = Utf8StreamDecoder::new();
        let mut out = String::new();
        let sp_map: BTreeMap<u32, ()> = self.special_tokens.iter().map(|(_, id)| (*id, ())).collect();
        for &id in ids {
            if skip_special && sp_map.contains_key(&id) {
                continue;
            }
            out.push_str(&dec.push_bytes(&self.token_to_bytes(id)));
        }
        out.push_str(&dec.flush());
        out
    }

    pub fn format_chatml(&self, system_prompt: &str, user_prompt: &str) -> String {
        let sys = crate::safety::sanitize_prompt_fragment(system_prompt);
        let usr = crate::safety::sanitize_prompt_fragment(user_prompt);
        format!(
            "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{usr}<|im_end|>\n<|im_start|>assistant\n"
        )
    }
}
