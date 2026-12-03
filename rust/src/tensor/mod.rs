//! Pure-Rust Tensor Engine with runtime CPU ISA probing, scalar reference ops, and AVX2+FMA kernels.

use crate::model::gguf::GgmlType;
use crate::quantization::vec_dot_quant_f32;

#[derive(Debug, Clone, Copy)]
pub struct CpuFeatures {
    pub sse2: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub neon: bool,
}

impl CpuFeatures {
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            Self {
                sse2: std::is_x86_feature_detected!("sse2"),
                avx2: std::is_x86_feature_detected!("avx2"),
                fma: std::is_x86_feature_detected!("fma"),
                avx512f: std::is_x86_feature_detected!("avx512f"),
                neon: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                sse2: false,
                avx2: false,
                fma: false,
                avx512f: false,
                neon: std::arch::is_aarch64_feature_detected!("neon"),
            }
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self { sse2: false, avx2: false, fma: false, avx512f: false, neon: false }
        }
    }

    pub fn summary(&self) -> String {
        let mut list = Vec::new();
        if self.sse2 { list.push("SSE2"); }
        if self.avx2 { list.push("AVX2"); }
        if self.fma { list.push("FMA"); }
        if self.avx512f { list.push("AVX-512F"); }
        if self.neon { list.push("NEON"); }
        if list.is_empty() { "Scalar".into() } else { list.join(", ") }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelMode {
    Scalar,
    Avx2Fma,
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n = shape.iter().product();
        Self { shape, data: vec![0.0; n] }
    }

    pub fn from_vec(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, String> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(format!("Shape {shape:?} expects {n} elements, got {}", data.len()));
        }
        Ok(Self { shape, data })
    }

    pub fn matmul(&self, b: &Tensor) -> Result<Tensor, String> {
        if self.shape.len() != 2 || b.shape.len() != 2 {
            return Err("matmul requires 2D tensors".into());
        }
        let (m, k) = (self.shape[0], self.shape[1]);
        let (bk, n) = (b.shape[0], b.shape[1]);
        if k != bk {
            return Err(format!("matmul shape mismatch: ({m},{k}) x ({bk},{n})"));
        }
        let bt = b.transpose_2d()?;
        let mut out = vec![0.0f32; m * n];
        let use_avx2 = CpuFeatures::detect().avx2 && CpuFeatures::detect().fma;
        for row in 0..m {
            let a_row = &self.data[row * k..(row + 1) * k];
            for col in 0..n {
                let b_col = &bt.data[col * k..(col + 1) * k];
                out[row * n + col] = if use_avx2 {
                    dot_f32_dispatch(a_row, b_col, KernelMode::Avx2Fma)
                } else {
                    dot_f32_scalar(a_row, b_col)
                };
            }
        }
        Tensor::from_vec(vec![m, n], out)
    }

    pub fn transpose_2d(&self) -> Result<Tensor, String> {
        if self.shape.len() != 2 {
            return Err("transpose_2d requires a 2D tensor".into());
        }
        let (r, c) = (self.shape[0], self.shape[1]);
        let mut out = vec![0.0f32; r * c];
        for i in 0..r {
            for j in 0..c {
                out[j * r + i] = self.data[i * c + j];
            }
        }
        Tensor::from_vec(vec![c, r], out)
    }
}

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len().min(b.len());
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    let mut total = _mm_cvtss_f32(s1);
    while i < n {
        total += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    total
}

#[inline]
pub fn dot_f32_dispatch(a: &[f32], b: &[f32], mode: KernelMode) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if mode == KernelMode::Avx2Fma {
        let caps = CpuFeatures::detect();
        if caps.avx2 && caps.fma {
            // SAFETY: runtime guard verified AVX2 + FMA; slices bounded to min length.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
    }
    let _ = mode;
    dot_f32_scalar(a, b)
}

pub fn matvec_f32(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize, threads: usize, mode: KernelMode) {
    let t_count = threads.clamp(1, rows.max(1));
    if t_count == 1 || rows < 64 {
        for r in 0..rows {
            out[r] = dot_f32_dispatch(&w[r * cols..(r + 1) * cols], x, mode);
        }
        return;
    }
    let chunk = rows.div_ceil(t_count);
    std::thread::scope(|s| {
        for (ti, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let r_start = ti * chunk;
            let r_end = (r_start + out_chunk.len()).min(rows);
            let w_slice = &w[r_start * cols..r_end * cols];
            s.spawn(move || {
                for (lr, slot) in out_chunk.iter_mut().enumerate() {
                    *slot = dot_f32_dispatch(&w_slice[lr * cols..(lr + 1) * cols], x, mode);
                }
            });
        }
    });
}

pub fn matvec_quant(
    gtype: GgmlType,
    raw_weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<(), String> {
    let (blk_elems, blk_bytes) = gtype.block_layout().ok_or("Unsupported quant layout")?;
    let row_bytes = (cols as u64).div_ceil(blk_elems) * blk_bytes;
    let row_b = row_bytes as usize;
    if raw_weights.len() < rows * row_b {
        return Err("Insufficient quantized weight bytes".into());
    }
    let t_count = threads.clamp(1, rows.max(1));
    if t_count == 1 || rows < 64 {
        for r in 0..rows {
            out[r] = vec_dot_quant_f32(gtype, &raw_weights[r * row_b..(r + 1) * row_b], x)?;
        }
        return Ok(());
    }
    let chunk = rows.div_ceil(t_count);
    std::thread::scope(|s| -> Result<(), String> {
        let mut handles = Vec::new();
        for (ti, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let r_start = ti * chunk;
            let r_end = (r_start + out_chunk.len()).min(rows);
            let w_slice = &raw_weights[r_start * row_b..r_end * row_b];
            handles.push(s.spawn(move || -> Result<(), String> {
                for (lr, slot) in out_chunk.iter_mut().enumerate() {
                    *slot = vec_dot_quant_f32(gtype, &w_slice[lr * row_b..(lr + 1) * row_b], x)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| "Worker thread panicked".to_string())??;
        }
        Ok(())
    })
}

pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    for (x, &y) in a.iter_mut().zip(b.iter()) {
        *x += y;
    }
}

#[allow(dead_code)]
pub fn mul_inplace(a: &mut [f32], b: &[f32]) {
    for (x, &y) in a.iter_mut().zip(b.iter()) {
        *x *= y;
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().max(1);
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / ((ss / (n as f32)) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

#[allow(dead_code)]
pub fn layernorm(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len().max(1) as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..x.len() {
        let b = bias.map(|bs| bs[i]).unwrap_or(0.0);
        out[i] = (x[i] - mean) * inv * weight[i] + b;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[allow(dead_code)]
#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + ((0.797_884_6_f32) * (x + 0.044_715 * x * x * x)).tanh())
}

pub fn swiglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

/// Apply Rotary Positional Embeddings (`RoPE`) in-place across `n_heads` each of width `head_dim`.
pub fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = (pos as f32) * freq;
            let (s, c) = angle.sin_cos();
            let v0 = vec[base + i];
            let v1 = vec[base + i + half];
            vec[base + i] = v0 * c - v1 * s;
            vec[base + i + half] = v0 * s + v1 * c;
        }
    }
}
