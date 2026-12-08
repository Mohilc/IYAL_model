//! Pure-Rust Tensor Engine with runtime CPU ISA probing, scalar reference ops, and AVX2+FMA kernels.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

#[cfg(feature = "backend-native")]
use crate::model::gguf::GgmlType;

static CPU_FEATURES_CACHE: OnceLock<CpuFeatures> = OnceLock::new();
static MATVEC_POOL: OnceLock<MatvecPool> = OnceLock::new();

struct PoolJob {
    seq: u64,
    active_workers: usize,
    trampoline: fn(*const (), usize),
    ctx: usize,
}

struct PoolShared {
    seq: AtomicU64,
    done: AtomicUsize,
    work_mu: Mutex<PoolJob>,
    work_cv: Condvar,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

struct MatvecPool {
    dispatch_mu: Mutex<()>,
    shared: Arc<PoolShared>,
}

impl MatvecPool {
    fn global() -> &'static Self {
        MATVEC_POOL.get_or_init(|| Self::new(3))
    }

    fn new(max_workers: usize) -> Self {
        let shared = Arc::new(PoolShared {
            seq: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            work_mu: Mutex::new(PoolJob {
                seq: 0,
                active_workers: 0,
                trampoline: noop_trampoline,
                ctx: 0,
            }),
            work_cv: Condvar::new(),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        for worker_id in 0..max_workers {
            let st = Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("iyal-worker-{worker_id}"))
                .spawn(move || {
                    let mut seen_seq = 0u64;
                    loop {
                        // Brief adaptive spin reduces inter-layer wakeup latency during bursts, then parks cleanly.
                        let mut cur_seq = st.seq.load(Ordering::Acquire);
                        if cur_seq == seen_seq {
                            for _ in 0..3000 {
                                std::hint::spin_loop();
                                cur_seq = st.seq.load(Ordering::Acquire);
                                if cur_seq != seen_seq {
                                    break;
                                }
                            }
                        }
                        let job = {
                            let mut g = st.work_mu.lock().unwrap();
                            while g.seq == seen_seq {
                                g = st.work_cv.wait(g).unwrap();
                            }
                            seen_seq = g.seq;
                            (g.active_workers, g.trampoline, g.ctx)
                        };
                        if worker_id < job.0 {
                            (job.1)(job.2 as *const (), worker_id + 1);
                            if st.done.fetch_add(1, Ordering::AcqRel) + 1 >= job.0 {
                                let _dm = st.done_mu.lock().unwrap();
                                st.done_cv.notify_one();
                            }
                        }
                    }
                });
        }
        Self {
            dispatch_mu: Mutex::new(()),
            shared,
        }
    }

    fn parallel<F: Fn(usize) + Sync>(&self, n_threads: usize, f: &F) {
        let workers = n_threads.saturating_sub(1).min(3);
        if workers == 0 {
            f(0);
            return;
        }
        let Ok(_guard) = self.dispatch_mu.try_lock() else {
            // Concurrent test caller: run cleanly on caller thread without blocking.
            for tid in 0..n_threads {
                f(tid);
            }
            return;
        };

        fn call_fn<F: Fn(usize) + Sync>(ptr: *const (), tid: usize) {
            let func = unsafe { &*(ptr as *const F) };
            func(tid);
        }

        let st = &self.shared;
        let next_seq = st.seq.load(Ordering::Relaxed) + 1;
        st.done.store(0, Ordering::Release);
        {
            let mut g = st.work_mu.lock().unwrap();
            g.active_workers = workers;
            g.trampoline = call_fn::<F>;
            g.ctx = (f as *const F) as usize;
            g.seq = next_seq;
            st.seq.store(next_seq, Ordering::Release);
            st.work_cv.notify_all();
        }
        f(0);
        if st.done.load(Ordering::Acquire) < workers {
            for _ in 0..3000 {
                if st.done.load(Ordering::Acquire) >= workers {
                    break;
                }
                std::hint::spin_loop();
            }
            if st.done.load(Ordering::Acquire) < workers {
                let mut dm = st.done_mu.lock().unwrap();
                while st.done.load(Ordering::Acquire) < workers {
                    dm = st.done_cv.wait(dm).unwrap();
                }
            }
        }
    }
}

fn noop_trampoline(_: *const (), _: usize) {}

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
        *CPU_FEATURES_CACHE.get_or_init(|| {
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
        })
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

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

pub fn matvec_f32(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize, threads: usize, mode: KernelMode) {
    let t_count = threads.clamp(1, rows.min(4).max(1));
    if t_count == 1 || rows < 256 {
        for r in 0..rows {
            out[r] = dot_f32_dispatch(&w[r * cols..(r + 1) * cols], x, mode);
        }
        return;
    }
    let chunk = rows.div_ceil(t_count);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    MatvecPool::global().parallel(t_count, &|ti| {
        let p = out_ptr;
        let r_start = ti * chunk;
        let r_end = (r_start + chunk).min(rows);
        for r in r_start..r_end {
            let v = dot_f32_dispatch(&w[r * cols..(r + 1) * cols], x, mode);
            unsafe { *p.0.add(r) = v };
        }
    });
}

#[cfg(feature = "backend-native")]
pub fn matvec_quant_with_mode(
    gtype: GgmlType,
    raw_weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    threads: usize,
    mode: KernelMode,
) -> Result<(), String> {
    let (blk_elems, blk_bytes) = gtype.block_layout().ok_or("Unsupported quant layout")?;
    let row_bytes = (cols as u64).div_ceil(blk_elems) * blk_bytes;
    let row_b = row_bytes as usize;
    if raw_weights.len() < rows * row_b {
        return Err("Insufficient quantized weight bytes".into());
    }
    let t_count = threads.clamp(1, rows.min(4).max(1));
    if t_count == 1 || rows < 512 {
        for r in 0..rows {
            out[r] = crate::quantization::vec_dot_quant_f32_with_mode(
                gtype,
                &raw_weights[r * row_b..(r + 1) * row_b],
                x,
                mode,
            )?;
        }
        return Ok(());
    }
    let chunk = rows.div_ceil(t_count);
    let out_ptr = SyncMutPtr(out.as_mut_ptr());
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    MatvecPool::global().parallel(t_count, &|ti| {
        let p = out_ptr;
        let r_start = ti * chunk;
        let r_end = (r_start + chunk).min(rows);
        for r in r_start..r_end {
            match crate::quantization::vec_dot_quant_f32_with_mode(
                gtype,
                &raw_weights[r * row_b..(r + 1) * row_b],
                x,
                mode,
            ) {
                Ok(v) => unsafe { *p.0.add(r) = v },
                Err(e) => {
                    if let Ok(mut g) = first_err.lock() {
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                    break;
                }
            }
        }
    });
    if let Some(e) = first_err.into_inner().unwrap_or(None) {
        return Err(e);
    }
    Ok(())
}

#[cfg(feature = "backend-native")]
pub fn matvec_quant(
    gtype: GgmlType,
    raw_weights: &[u8],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    threads: usize,
) -> Result<(), String> {
    let caps = CpuFeatures::detect();
    let mode = if caps.avx2 && caps.fma {
        KernelMode::Avx2Fma
    } else {
        KernelMode::Scalar
    };
    matvec_quant_with_mode(gtype, raw_weights, x, out, rows, cols, threads, mode)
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

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn swiglu_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

/// Apply Rotary Positional Embeddings (`RoPE`) in-place across `n_heads` each of width `head_dim`.
pub fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    apply_rope_partial(vec, n_heads, head_dim, head_dim, pos, theta);
}

/// Partial NeoX half-split RoPE rotating dims `0..rot_dim` while leaving `rot_dim..head_dim` intact.
pub fn apply_rope_partial(vec: &mut [f32], n_heads: usize, head_dim: usize, rot_dim: usize, pos: usize, theta: f32) {
    let r_dim = rot_dim.min(head_dim);
    let half = r_dim / 2;
    if half == 0 {
        return;
    }
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f32 / (r_dim as f32));
        let angle = (pos as f32) * freq;
        let (s, c) = angle.sin_cos();
        for h in 0..n_heads {
            let base = h * head_dim;
            let v0 = vec[base + i];
            let v1 = vec[base + i + half];
            vec[base + i] = v0 * c - v1 * s;
            vec[base + i + half] = v0 * s + v1 * c;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn delta_net_head_step_avx2(
    state_h: &mut [f32],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    decay: f32,
    beta: f32,
    scale: f32,
    delta: &mut [f32],
    out_h: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s1 = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s1);
        let s2 = _mm_add_ps(s1, sh);
        let s3 = _mm_add_ss(s2, _mm_movehl_ps(sh, s2));
        _mm_cvtss_f32(s3)
    }

    let sv = v_h.len();
    let v_dec = _mm256_set1_ps(decay);
    let k_ptr = k_h.as_ptr();
    let q_ptr = q_h.as_ptr();

    for j in 0..sv {
        let r_ptr = state_h.as_mut_ptr().add(j * sv);
        let mut vsum = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= sv {
            let s0 = _mm256_mul_ps(_mm256_loadu_ps(r_ptr.add(i)), v_dec);
            _mm256_storeu_ps(r_ptr.add(i), s0);
            let kv = _mm256_loadu_ps(k_ptr.add(i));
            vsum = _mm256_fmadd_ps(s0, kv, vsum);
            i += 8;
        }
        delta[j] = (v_h[j] - hsum256(vsum)) * beta;
    }

    for j in 0..sv {
        let r_ptr = state_h.as_mut_ptr().add(j * sv);
        let v_del = _mm256_set1_ps(delta[j]);
        let mut vout = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= sv {
            let s0 = _mm256_loadu_ps(r_ptr.add(i));
            let kv = _mm256_loadu_ps(k_ptr.add(i));
            let s1 = _mm256_fmadd_ps(v_del, kv, s0);
            _mm256_storeu_ps(r_ptr.add(i), s1);
            let qv = _mm256_loadu_ps(q_ptr.add(i));
            vout = _mm256_fmadd_ps(s1, qv, vout);
            i += 8;
        }
        out_h[j] = hsum256(vout) * scale;
    }
}

/// Execute one Gated DeltaNet recurrent step for a single value head (`sv x sv` row-major state).
pub fn delta_net_head_step(
    state_h: &mut [f32],
    q_h: &[f32],
    k_h: &[f32],
    v_h: &[f32],
    decay: f32,
    beta: f32,
    scale: f32,
    delta: &mut [f32],
    out_h: &mut [f32],
) {
    let sv = v_h.len();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if sv >= 8 && sv % 8 == 0 {
            let caps = CpuFeatures::detect();
            if caps.avx2 && caps.fma {
                unsafe { delta_net_head_step_avx2(state_h, q_h, k_h, v_h, decay, beta, scale, delta, out_h) };
                return;
            }
        }
    }
    for j in 0..sv {
        let row = &mut state_h[j * sv..(j + 1) * sv];
        let mut sum = 0.0f32;
        for i in 0..sv {
            let s0 = row[i] * decay;
            row[i] = s0;
            sum += s0 * k_h[i];
        }
        delta[j] = (v_h[j] - sum) * beta;
    }
    for j in 0..sv {
        let d = delta[j];
        let row = &mut state_h[j * sv..(j + 1) * sv];
        let mut osum = 0.0f32;
        for i in 0..sv {
            let s1 = row[i] + d * k_h[i];
            row[i] = s1;
            osum += s1 * q_h[i];
        }
        out_h[j] = osum * scale;
    }
}
