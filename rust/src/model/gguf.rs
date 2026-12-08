//! Pure-Rust zero-dependency GGUF v2/v3 parser, validator, and metadata/tensor inspector.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const MAX_ARRAY_LEN: u64 = 1_000_000;
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
const MAX_TENSOR_COUNT: u64 = 100_000;
const MAX_KV_COUNT: u64 = 50_000;
const MAX_ALIGNMENT: u64 = 65_536;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Unknown = 255,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            _ => Self::Unknown,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Unknown => "UNKNOWN",
        }
    }

    /// Returns `(block_size_elements, block_bytes)`.
    pub fn block_layout(&self) -> Option<(u64, u64)> {
        match self {
            Self::F32 | Self::I32 => Some((1, 4)),
            Self::F16 | Self::Bf16 | Self::I16 => Some((1, 2)),
            Self::I8 => Some((1, 1)),
            Self::I64 | Self::F64 => Some((1, 8)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Iq4Nl => Some((32, 18)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            Self::Iq2Xxs => Some((256, 66)),
            Self::Iq2Xs => Some((256, 74)),
            Self::Iq3Xxs => Some((256, 98)),
            Self::Iq1S => Some((256, 50)),
            Self::Iq3S => Some((256, 110)),
            Self::Iq2S => Some((256, 82)),
            Self::Iq4Xs => Some((256, 136)),
            Self::Iq1M => Some((256, 56)),
            Self::Unknown => None,
        }
    }

    pub fn tensor_byte_size(&self, dims: &[u64]) -> Result<u64, String> {
        let mut elements: u64 = 1;
        for &d in dims {
            elements = elements.checked_mul(d).ok_or("Tensor element count overflow")?;
        }
        let (blk_elems, blk_bytes) = self.block_layout().ok_or_else(|| format!("Unsupported tensor type {}", self.name()))?;
        if elements % blk_elems != 0 && blk_elems > 1 {
            // Standard GGML rounds row inner dim up when non-multiple, or innermost dim divides blk_elems.
            let blocks = elements.div_ceil(blk_elems);
            return blocks.checked_mul(blk_bytes).ok_or_else(|| "Tensor byte size overflow".into());
        }
        (elements / blk_elems)
            .checked_mul(blk_bytes)
            .ok_or_else(|| "Tensor byte size overflow".into())
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum GgufMetaValue {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    StringArray(Vec<String>),
    FloatArray(Vec<f64>),
    IntArray(Vec<i64>),
    SkippedArray { elem_type: u32, len: u64 },
}

impl GgufMetaValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(n) => Some(*n),
            Self::Int(n) if *n >= 0 => Some(*n as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(f) => Some(*f),
            Self::Uint(n) => Some(*n as f64),
            Self::Int(n) => Some(*n as f64),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
    pub byte_size: u64,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct GgufModelInfo {
    pub version: u32,
    pub file_size: u64,
    pub alignment: u64,
    pub tensor_data_offset: u64,
    pub architecture: String,
    pub model_name: String,
    pub license: String,
    pub file_type: Option<u64>,
    pub metadata: BTreeMap<String, GgufMetaValue>,
    pub tensors: Vec<GgufTensorInfo>,
    pub type_histogram: BTreeMap<String, usize>,
    pub total_tensor_bytes: u64,
    pub total_params: u64,
}

impl GgufModelInfo {
    pub fn meta_u64(&self, suffix: &str) -> Option<u64> {
        self.metadata
            .get(&format!("{}.{suffix}", self.architecture))
            .or_else(|| self.metadata.get(suffix))
            .and_then(GgufMetaValue::as_u64)
    }

    pub fn meta_f64(&self, suffix: &str) -> Option<f64> {
        self.metadata
            .get(&format!("{}.{suffix}", self.architecture))
            .or_else(|| self.metadata.get(suffix))
            .and_then(GgufMetaValue::as_f64)
    }

    pub fn meta_i64_array(&self, suffix: &str) -> Option<&[i64]> {
        match self
            .metadata
            .get(&format!("{}.{suffix}", self.architecture))
            .or_else(|| self.metadata.get(suffix))
        {
            Some(GgufMetaValue::IntArray(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufMetaValue::as_str)
    }
}

fn read_exact_arr<const N: usize>(r: &mut BufReader<File>) -> Result<[u8; N], String> {
    let mut buf = [0u8; N];
    r.read_exact(&mut buf).map_err(|e| format!("Unexpected EOF / read error: {e}"))?;
    Ok(buf)
}

fn verify_min_remaining_bytes(r: &mut BufReader<File>, needed: u64, context: &str) -> Result<(), String> {
    let cur = r.stream_position().map_err(|e| e.to_string())?;
    let total = r.get_ref().metadata().map_err(|e| e.to_string())?.len();
    let rem = total.saturating_sub(cur);
    if needed > rem {
        return Err(format!("{context} requires at least {needed} bytes, only {rem} bytes remain"));
    }
    Ok(())
}

fn read_u32(r: &mut BufReader<File>) -> Result<u32, String> {
    Ok(u32::from_le_bytes(read_exact_arr::<4>(r)?))
}

fn read_u64(r: &mut BufReader<File>) -> Result<u64, String> {
    Ok(u64::from_le_bytes(read_exact_arr::<8>(r)?))
}

fn read_gguf_str(r: &mut BufReader<File>) -> Result<String, String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        return Err(format!("GGUF string length {len} exceeds limit"));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).map_err(|e| format!("Failed reading GGUF string: {e}"))?;
    String::from_utf8(buf).map_err(|e| format!("Invalid UTF-8 in GGUF string: {e}"))
}

fn scalar_byte_len(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn skip_meta_value(r: &mut BufReader<File>, vtype: u32, depth: usize) -> Result<(), String> {
    if depth > 8 {
        return Err("GGUF array nesting depth exceeded".into());
    }
    if let Some(sz) = scalar_byte_len(vtype) {
        r.seek(SeekFrom::Current(sz as i64)).map_err(|e| e.to_string())?;
        return Ok(());
    }
    match vtype {
        8 => {
            let len = read_u64(r)?;
            if len > MAX_STRING_LEN {
                return Err(format!("GGUF string length {len} exceeds limit"));
            }
            r.seek(SeekFrom::Current(len as i64)).map_err(|e| e.to_string())?;
            Ok(())
        }
        9 => {
            let et = read_u32(r)?;
            let len = read_u64(r)?;
            if len > MAX_ARRAY_LEN {
                return Err(format!("GGUF array length {len} exceeds limit"));
            }
            if let Some(sz) = scalar_byte_len(et) {
                let bytes = len.checked_mul(sz).ok_or("Array skip overflow")?;
                r.seek(SeekFrom::Current(bytes as i64)).map_err(|e| e.to_string())?;
            } else {
                for _ in 0..len {
                    skip_meta_value(r, et, depth + 1)?;
                }
            }
            Ok(())
        }
        other => Err(format!("Unsupported GGUF metadata type id {other}")),
    }
}

fn read_meta_value(r: &mut BufReader<File>, vtype: u32, key: &str, load_vocab_arrays: bool) -> Result<GgufMetaValue, String> {
    match vtype {
        0 => Ok(GgufMetaValue::Uint(read_exact_arr::<1>(r)?[0] as u64)),
        1 => Ok(GgufMetaValue::Int((read_exact_arr::<1>(r)?[0] as i8) as i64)),
        2 => Ok(GgufMetaValue::Uint(u16::from_le_bytes(read_exact_arr::<2>(r)?) as u64)),
        3 => Ok(GgufMetaValue::Int(i16::from_le_bytes(read_exact_arr::<2>(r)?) as i64)),
        4 => Ok(GgufMetaValue::Uint(read_u32(r)? as u64)),
        5 => Ok(GgufMetaValue::Int(i32::from_le_bytes(read_exact_arr::<4>(r)?) as i64)),
        6 => Ok(GgufMetaValue::Float(f32::from_le_bytes(read_exact_arr::<4>(r)?) as f64)),
        7 => Ok(GgufMetaValue::Bool(read_exact_arr::<1>(r)?[0] != 0)),
        8 => Ok(GgufMetaValue::Str(read_gguf_str(r)?)),
        10 => Ok(GgufMetaValue::Uint(read_u64(r)?)),
        11 => Ok(GgufMetaValue::Int(i64::from_le_bytes(read_exact_arr::<8>(r)?))),
        12 => Ok(GgufMetaValue::Float(f64::from_le_bytes(read_exact_arr::<8>(r)?))),
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            if len > MAX_ARRAY_LEN {
                return Err(format!("GGUF array length {len} exceeds limit for key '{key}'"));
            }
            let keep_full = load_vocab_arrays || len <= 1024;
            if !keep_full {
                if let Some(sz) = scalar_byte_len(elem_type) {
                    let bytes = len.checked_mul(sz).ok_or("Array skip overflow")?;
                    r.seek(SeekFrom::Current(bytes as i64)).map_err(|e| e.to_string())?;
                } else {
                    for _ in 0..len {
                        skip_meta_value(r, elem_type, 1)?;
                    }
                }
                return Ok(GgufMetaValue::SkippedArray { elem_type, len });
            }
            match elem_type {
                8 => {
                    verify_min_remaining_bytes(r, len.saturating_mul(8), "GGUF string array")?;
                    let mut arr = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        arr.push(read_gguf_str(r)?);
                    }
                    Ok(GgufMetaValue::StringArray(arr))
                }
                6 | 12 => {
                    let esz = if elem_type == 6 { 4 } else { 8 };
                    verify_min_remaining_bytes(r, len.saturating_mul(esz), "GGUF float array")?;
                    let mut arr = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        let v = if elem_type == 6 {
                            f32::from_le_bytes(read_exact_arr::<4>(r)?) as f64
                        } else {
                            f64::from_le_bytes(read_exact_arr::<8>(r)?)
                        };
                        arr.push(v);
                    }
                    Ok(GgufMetaValue::FloatArray(arr))
                }
                0..=5 | 7 | 10 | 11 => {
                    let esz = scalar_byte_len(elem_type).unwrap_or(1);
                    verify_min_remaining_bytes(r, len.saturating_mul(esz), "GGUF int array")?;
                    let mut arr = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        let mv = read_meta_value(r, elem_type, key, false)?;
                        match mv {
                            GgufMetaValue::Uint(u) => arr.push(u as i64),
                            GgufMetaValue::Int(i) => arr.push(i),
                            GgufMetaValue::Bool(b) => arr.push(if b { 1 } else { 0 }),
                            _ => {}
                        }
                    }
                    Ok(GgufMetaValue::IntArray(arr))
                }
                _ => {
                    for _ in 0..len {
                        skip_meta_value(r, elem_type, 1)?;
                    }
                    Ok(GgufMetaValue::SkippedArray { elem_type, len })
                }
            }
        }
        other => Err(format!("Unsupported GGUF metadata type id {other} at key '{key}'")),
    }
}

pub fn align_up(offset: u64, alignment: u64) -> Result<u64, String> {
    if alignment <= 1 {
        return Ok(offset);
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset.checked_add(alignment - rem).ok_or_else(|| "Alignment overflow".into())
    }
}

pub fn parse_gguf(path: &Path, load_vocab_arrays: bool) -> Result<GgufModelInfo, String> {
    let file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let file_size = file.metadata().map_err(|e| e.to_string())?.len();
    if file_size < 24 {
        return Err("File too small to be valid GGUF (< 24 bytes)".into());
    }
    let mut r = BufReader::with_capacity(128 * 1024, file);

    let magic = read_exact_arr::<4>(&mut r)?;
    if magic != GGUF_MAGIC {
        return Err(format!("Invalid magic bytes {:?}; expected 'GGUF'", magic));
    }
    let version = read_u32(&mut r)?;
    if version != 2 && version != 3 {
        return Err(format!("Unsupported GGUF version {version} (supported: 2, 3)"));
    }
    let tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(format!("Tensor count {tensor_count} exceeds safety cap"));
    }
    if kv_count > MAX_KV_COUNT {
        return Err(format!("Metadata KV count {kv_count} exceeds safety cap"));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = read_gguf_str(&mut r)?;
        let vtype = read_u32(&mut r)?;
        let val = read_meta_value(&mut r, vtype, &key, load_vocab_arrays)?;
        metadata.insert(key, val);
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(GgufMetaValue::as_u64)
        .filter(|&a| a >= 1 && a <= MAX_ALIGNMENT && a.is_power_of_two())
        .unwrap_or(32);

    let pre_tensor_pos = r.stream_position().map_err(|e| e.to_string())?;
    let rem_bytes = file_size.saturating_sub(pre_tensor_pos);
    // Minimum serialized tensor descriptor is ~18 bytes; reject header bombs before Vec preallocation.
    if tensor_count.saturating_mul(16) > rem_bytes {
        return Err(format!(
            "GGUF tensor count ({tensor_count}) exceeds remaining file bytes ({rem_bytes})"
        ));
    }
    let mut tensors = Vec::with_capacity(tensor_count as usize);
    let mut type_histogram: BTreeMap<String, usize> = BTreeMap::new();
    let mut total_tensor_bytes: u64 = 0;
    let mut total_params: u64 = 0;

    for _ in 0..tensor_count {
        let name = read_gguf_str(&mut r)?;
        if name.trim().is_empty() || name.contains('\0') {
            return Err("Invalid empty or NUL tensor name in GGUF".into());
        }
        let n_dims = read_u32(&mut r)?;
        if n_dims == 0 || n_dims > 8 {
            return Err(format!("Invalid n_dims={n_dims} for tensor '{name}'"));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        let mut elems: u64 = 1;
        for _ in 0..n_dims {
            let d = read_u64(&mut r)?;
            if d == 0 {
                return Err(format!("Zero dimension not allowed for tensor '{name}'"));
            }
            elems = elems.checked_mul(d).ok_or("Tensor dimension product overflow")?;
            dims.push(d);
        }
        let raw_type = read_u32(&mut r)?;
        let ggml_type = GgmlType::from_u32(raw_type);
        let offset = read_u64(&mut r)?;
        if offset % alignment != 0 && alignment > 1 {
            // Allow unaligned offsets only if explicitly within bounds, but disallow wrapped huge offsets.
            if offset > file_size {
                return Err(format!("Tensor '{name}' offset ({offset}) exceeds file size"));
            }
        }
        let byte_size = ggml_type.tensor_byte_size(&dims)?;
        *type_histogram.entry(ggml_type.name().to_string()).or_insert(0) += 1;
        total_tensor_bytes = total_tensor_bytes.checked_add(byte_size).ok_or("Total tensor bytes overflow")?;
        total_params = total_params.checked_add(elems).ok_or("Total parameter overflow")?;
        tensors.push(GgufTensorInfo {
            name,
            dims,
            ggml_type,
            offset,
            byte_size,
        });
    }

    let cur_pos = r.stream_position().map_err(|e| e.to_string())?;
    let tensor_data_offset = align_up(cur_pos, alignment)?;
    if tensor_data_offset > file_size {
        return Err(format!(
            "GGUF tensor data offset ({tensor_data_offset}) exceeds file size ({file_size})"
        ));
    }

    let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(tensors.len());
    for t in &tensors {
        let abs_start = tensor_data_offset.checked_add(t.offset).ok_or("Tensor start overflow")?;
        let abs_end = abs_start.checked_add(t.byte_size).ok_or("Tensor end overflow")?;
        if abs_end > file_size {
            return Err(format!(
                "Tensor '{}' bounds [{}..{}] exceed file size {}",
                t.name, abs_start, abs_end, file_size
            ));
        }
        spans.push((abs_start, abs_end, t.name.as_str()));
    }
    spans.sort_by_key(|&(s, e, _)| (s, e));
    for win in spans.windows(2) {
        let (s1, e1, n1) = win[0];
        let (s2, _, n2) = win[1];
        if s2 < e1 {
            return Err(format!(
                "Overlapping GGUF tensor regions detected between '{n1}' ([{s1}..{e1}]) and '{n2}' (starts at {s2})"
            ));
        }
    }

    let architecture = metadata
        .get("general.architecture")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or("unknown")
        .to_string();
    let model_name = metadata
        .get("general.name")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or_else(|| path.file_stem().and_then(|s| s.to_str()).unwrap_or("gguf-model"))
        .to_string();
    let license = metadata
        .get("general.license")
        .and_then(GgufMetaValue::as_str)
        .unwrap_or("unspecified")
        .to_string();
    let file_type = metadata.get("general.file_type").and_then(GgufMetaValue::as_u64);

    Ok(GgufModelInfo {
        version,
        file_size,
        alignment,
        tensor_data_offset,
        architecture,
        model_name,
        license,
        file_type,
        metadata,
        tensors,
        type_histogram,
        total_tensor_bytes,
        total_params,
    })
}
