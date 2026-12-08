//! Pure-Rust quantization & dequantization kernels matching GGML layouts (F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K).

use crate::model::gguf::GgmlType;
use crate::tensor::{dot_f32_dispatch, CpuFeatures, KernelMode};

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let frac = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal binary16 -> normalize for binary32
            let shift = frac.leading_zeros() - 21;
            let mant = (frac << (shift + 13)) & 0x007F_FFFF;
            let e = (127 - 14 - shift) << 23;
            sign | e | mant
        }
    } else if exp == 31 {
        let e = 0xFF << 23;
        let mant = if frac == 0 { 0 } else { (frac << 13) | 0x0040_0000 };
        sign | e | mant
    } else {
        let e = ((exp as u32) + (127 - 15)) << 23;
        let mant = frac << 13;
        sign | e | mant
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        if frac == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00;
    }
    let unb = exp - 127 + 15;
    if unb >= 31 {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let m = frac | 0x0080_0000;
        let shift = (14 - unb) as u32;
        return sign | ((m >> shift) as u16);
    }
    let round_bit = (frac >> 12) & 1;
    let h_frac = ((frac >> 13) + round_bit) as u16;
    let exp_bits = ((unb as u16) << 10).wrapping_add(if h_frac == 0x0400 { 0x0400 } else { 0 });
    sign | exp_bits | (h_frac & 0x03FF)
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn read_le_f16(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

pub fn quantize_q8_0_into(src: &[f32], out: &mut [u8]) {
    assert!(src.len() % 32 == 0, "Q8_0 input length must be multiple of 32");
    let nb = src.len() / 32;
    assert!(out.len() >= nb * 34, "Q8_0 output buffer too small");
    for b in 0..nb {
        let block = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in block {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dst_blk = &mut out[b * 34..(b + 1) * 34];
        dst_blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for (idx, &v) in block.iter().enumerate() {
            dst_blk[2 + idx] = ((v * id).round().clamp(-127.0, 127.0) as i8) as u8;
        }
    }
}

pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    assert!(src.len() % 32 == 0, "Q8_0 input length must be multiple of 32");
    let mut out = vec![0u8; (src.len() / 32) * 34];
    quantize_q8_0_into(src, &mut out);
    out
}

pub fn dequantize_q8_0(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % 32 != 0 {
        return Err("Q8_0 output len must be multiple of 32".into());
    }
    let nb = out.len() / 32;
    if raw.len() < nb * 34 {
        return Err("Insufficient bytes for Q8_0 block".into());
    }
    for b in 0..nb {
        let blk = &raw[b * 34..(b + 1) * 34];
        let d = read_le_f16(&blk[0..2]);
        for i in 0..32 {
            out[b * 32 + i] = d * ((blk[2 + i] as i8) as f32);
        }
    }
    Ok(())
}

pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
    assert!(src.len() % 32 == 0, "Q4_0 input length must be multiple of 32");
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 18);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max_val = v;
            }
        }
        let d = max_val / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..16 {
            let x0 = (blk[j] * id + 8.5).clamp(0.0, 15.0) as u8;
            let x1 = (blk[j + 16] * id + 8.5).clamp(0.0, 15.0) as u8;
            out.push((x0 & 0x0F) | ((x1 & 0x0F) << 4));
        }
    }
    out
}

pub fn dequantize_q4_0(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % 32 != 0 {
        return Err("Q4_0 output len must be multiple of 32".into());
    }
    let nb = out.len() / 32;
    if raw.len() < nb * 18 {
        return Err("Insufficient bytes for Q4_0 block".into());
    }
    for b in 0..nb {
        let blk = &raw[b * 18..(b + 1) * 18];
        let d = read_le_f16(&blk[0..2]);
        for j in 0..16 {
            let q = blk[2 + j];
            out[b * 32 + j] = ((q & 0x0F) as i32 - 8) as f32 * d;
            out[b * 32 + j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
        }
    }
    Ok(())
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn dequantize_q4_k(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % 256 != 0 {
        return Err("Q4_K output len must be multiple of 256".into());
    }
    let nb = out.len() / 256;
    if raw.len() < nb * 144 {
        return Err("Insufficient bytes for Q4_K block".into());
    }
    for b in 0..nb {
        let blk = &raw[b * 144..(b + 1) * 144];
        let d = read_le_f16(&blk[0..2]);
        let dmin = read_le_f16(&blk[2..4]);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        let mut y_off = b * 256;
        for chunk in 0..4 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            for l in 0..32 {
                out[y_off + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                out[y_off + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
            }
            is += 2;
            y_off += 64;
        }
    }
    Ok(())
}

pub fn dequantize_q6_k(raw: &[u8], out: &mut [f32]) -> Result<(), String> {
    if out.len() % 256 != 0 {
        return Err("Q6_K output len must be multiple of 256".into());
    }
    let nb = out.len() / 256;
    if raw.len() < nb * 210 {
        return Err("Insufficient bytes for Q6_K block".into());
    }
    for b in 0..nb {
        let blk = &raw[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = read_le_f16(&blk[208..210]);
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let y_base = b * 256 + half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
                out[y_base + l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
                out[y_base + l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
                out[y_base + l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
                out[y_base + l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
            }
        }
    }
    Ok(())
}

pub fn dequantize_row(gtype: GgmlType, raw: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; n];
    match gtype {
        GgmlType::F32 => {
            if raw.len() < n * 4 {
                return Err("Insufficient F32 bytes".into());
            }
            for i in 0..n {
                out[i] = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
            }
        }
        GgmlType::F16 => {
            if raw.len() < n * 2 {
                return Err("Insufficient F16 bytes".into());
            }
            for i in 0..n {
                out[i] = read_le_f16(&raw[i * 2..i * 2 + 2]);
            }
        }
        GgmlType::Bf16 => {
            if raw.len() < n * 2 {
                return Err("Insufficient BF16 bytes".into());
            }
            for i in 0..n {
                out[i] = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
        }
        GgmlType::Q8_0 => dequantize_q8_0(raw, &mut out)?,
        GgmlType::Q4_0 => dequantize_q4_0(raw, &mut out)?,
        GgmlType::Q4K => dequantize_q4_k(raw, &mut out)?,
        GgmlType::Q6K => dequantize_q6_k(raw, &mut out)?,
        other => return Err(format!("Unsupported dequantize type {}", other.name())),
    }
    Ok(out)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_ps_avx2(v: std::arch::x86_64::__m256) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    _mm_cvtss_f32(s1)
}

#[inline]
pub fn vec_dot_q8_0_scalar(raw: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 32;
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &raw[b * 34..(b + 1) * 34];
        let d = read_le_f16(&blk[0..2]);
        let xv = &x[b * 32..(b + 1) * 32];
        let mut s = 0.0f32;
        for i in 0..32 {
            s += ((blk[2 + i] as i8) as f32) * xv[i];
        }
        acc += d * s;
    }
    acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_dot_q8_0_avx2(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = x.len() / 32;
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &raw[b * 34..(b + 1) * 34];
        let d = read_le_f16(&blk[0..2]);
        let qptr = blk.as_ptr().add(2);
        let xptr = x.as_ptr().add(b * 32);
        let mut vacc = _mm256_setzero_ps();
        for k in 0..4 {
            let vq8 = _mm_loadl_epi64(qptr.add(k * 8) as *const __m128i);
            let vq32 = _mm256_cvtepi8_epi32(vq8);
            let vqf = _mm256_cvtepi32_ps(vq32);
            let vx = _mm256_loadu_ps(xptr.add(k * 8));
            vacc = _mm256_fmadd_ps(vqf, vx, vacc);
        }
        acc += d * hsum_ps_avx2(vacc);
    }
    acc
}

#[inline]
pub fn vec_dot_q8_0_f32(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let caps = CpuFeatures::detect();
        if caps.avx2 && caps.fma {
            // SAFETY: runtime guard verified AVX2 + FMA; block slice bounds verified by nb = x.len() / 32.
            if raw.len() >= (x.len() / 32) * 34 {
                return unsafe { vec_dot_q8_0_avx2(raw, x) };
            }
        }
    }
    vec_dot_q8_0_scalar(raw, x)
}

#[inline]
pub fn vec_dot_q4_0_scalar(raw: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 32;
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &raw[b * 18..(b + 1) * 18];
        let d = read_le_f16(&blk[0..2]);
        let xv = &x[b * 32..(b + 1) * 32];
        let mut s = 0.0f32;
        for j in 0..16 {
            let q = blk[2 + j];
            s += (((q & 0x0F) as i32 - 8) as f32) * xv[j];
            s += (((q >> 4) as i32 - 8) as f32) * xv[j + 16];
        }
        acc += d * s;
    }
    acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_dot_q4_0_avx2(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = x.len() / 32;
    let mask_lo = _mm_set1_epi8(0x0F);
    let eight = _mm256_set1_epi32(8);
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &raw[b * 18..(b + 1) * 18];
        let d = read_le_f16(&blk[0..2]);
        let q16 = _mm_loadu_si128(blk.as_ptr().add(2) as *const __m128i);
        let lo16 = _mm_and_si128(q16, mask_lo);
        let hi16 = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo);
        let xptr = x.as_ptr().add(b * 32);

        let mut vacc = _mm256_setzero_ps();
        // Low nibbles -> x[0..16]
        let l0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo16), eight));
        let l1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8)), eight));
        vacc = _mm256_fmadd_ps(l0, _mm256_loadu_ps(xptr), vacc);
        vacc = _mm256_fmadd_ps(l1, _mm256_loadu_ps(xptr.add(8)), vacc);
        // High nibbles -> x[16..32]
        let h0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi16), eight));
        let h1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8)), eight));
        vacc = _mm256_fmadd_ps(h0, _mm256_loadu_ps(xptr.add(16)), vacc);
        vacc = _mm256_fmadd_ps(h1, _mm256_loadu_ps(xptr.add(24)), vacc);

        acc += d * hsum_ps_avx2(vacc);
    }
    acc
}

#[inline]
pub fn vec_dot_q4_0_f32(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let caps = CpuFeatures::detect();
        if caps.avx2 && caps.fma && raw.len() >= (x.len() / 32) * 18 {
            return unsafe { vec_dot_q4_0_avx2(raw, x) };
        }
    }
    vec_dot_q4_0_scalar(raw, x)
}

#[inline]
pub fn vec_dot_q4_k_scalar(raw: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &raw[b * 144..(b + 1) * 144];
        let d = read_le_f16(&blk[0..2]);
        let dmin = read_le_f16(&blk[2..4]);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        let mut x_off = b * 256;
        for chunk in 0..4 {
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let mut s_q1 = 0.0f32;
            let mut s_x1 = 0.0f32;
            let mut s_q2 = 0.0f32;
            let mut s_x2 = 0.0f32;
            for l in 0..32 {
                let x1 = x[x_off + l];
                let x2 = x[x_off + 32 + l];
                s_q1 += ((q[l] & 0x0F) as f32) * x1;
                s_x1 += x1;
                s_q2 += ((q[l] >> 4) as f32) * x2;
                s_x2 += x2;
            }
            acc += d1 * s_q1 - min1 * s_x1 + d2 * s_q2 - min2 * s_x2;
            is += 2;
            x_off += 64;
        }
    }
    acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_dot_q4_k_avx2(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = x.len() / 256;
    let mask_lo = _mm_set1_epi8(0x0F);
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &raw[b * 144..(b + 1) * 144];
        let d = read_le_f16(&blk[0..2]);
        let dmin = read_le_f16(&blk[2..4]);
        let scales = &blk[4..16];
        let qs_ptr = blk.as_ptr().add(16);
        let mut is = 0usize;
        let mut x_off = b * 256;
        let mut block_v = _mm256_setzero_ps();
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);

            let qptr = qs_ptr.add(chunk * 32);
            let x1ptr = x.as_ptr().add(x_off);
            let x2ptr = x1ptr.add(32);

            let mut vq1 = _mm256_setzero_ps();
            let mut vx1 = _mm256_setzero_ps();
            let mut vq2 = _mm256_setzero_ps();
            let mut vx2 = _mm256_setzero_ps();

            for half in 0..2 {
                let q16 = _mm_loadu_si128(qptr.add(half * 16) as *const __m128i);
                let lo16 = _mm_and_si128(q16, mask_lo);
                let hi16 = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo);

                let f_lo0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo16));
                let f_lo1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo16, 8)));
                let f_hi0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi16));
                let f_hi1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi16, 8)));

                let x1_0 = _mm256_loadu_ps(x1ptr.add(half * 16));
                let x1_1 = _mm256_loadu_ps(x1ptr.add(half * 16 + 8));
                let x2_0 = _mm256_loadu_ps(x2ptr.add(half * 16));
                let x2_1 = _mm256_loadu_ps(x2ptr.add(half * 16 + 8));

                vq1 = _mm256_fmadd_ps(f_lo0, x1_0, vq1);
                vq1 = _mm256_fmadd_ps(f_lo1, x1_1, vq1);
                vx1 = _mm256_add_ps(vx1, _mm256_add_ps(x1_0, x1_1));

                vq2 = _mm256_fmadd_ps(f_hi0, x2_0, vq2);
                vq2 = _mm256_fmadd_ps(f_hi1, x2_1, vq2);
                vx2 = _mm256_add_ps(vx2, _mm256_add_ps(x2_0, x2_1));
            }
            block_v = _mm256_fmadd_ps(_mm256_set1_ps(d1), vq1, block_v);
            block_v = _mm256_fnmadd_ps(_mm256_set1_ps(min1), vx1, block_v);
            block_v = _mm256_fmadd_ps(_mm256_set1_ps(d2), vq2, block_v);
            block_v = _mm256_fnmadd_ps(_mm256_set1_ps(min2), vx2, block_v);
            is += 2;
            x_off += 64;
        }
        acc += hsum_ps_avx2(block_v);
    }
    acc
}

#[inline]
pub fn vec_dot_q4_k_f32(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let caps = CpuFeatures::detect();
        if caps.avx2 && caps.fma && raw.len() >= (x.len() / 256) * 144 {
            return unsafe { vec_dot_q4_k_avx2(raw, x) };
        }
    }
    vec_dot_q4_k_scalar(raw, x)
}

#[inline]
pub fn vec_dot_q6_k_scalar(raw: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &raw[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = read_le_f16(&blk[208..210]);
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let x_base = b * 256 + half * 128;
            let mut sum_h = 0.0f32;
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
                sum_h += ((sc_h[is] as i8) as f32) * (q1 as f32) * x[x_base + l];
                sum_h += ((sc_h[is + 2] as i8) as f32) * (q2 as f32) * x[x_base + l + 32];
                sum_h += ((sc_h[is + 4] as i8) as f32) * (q3 as f32) * x[x_base + l + 64];
                sum_h += ((sc_h[is + 6] as i8) as f32) * (q4 as f32) * x[x_base + l + 96];
            }
            acc += d * sum_h;
        }
    }
    acc
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_dot_q6_k_avx2(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = x.len() / 256;
    let m4 = _mm_set1_epi8(0x0F);
    let m2 = _mm_set1_epi8(0x03);
    let c32 = _mm256_set1_epi32(32);
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &raw[b * 210..(b + 1) * 210];
        let ql_base = blk.as_ptr();
        let qh_base = blk.as_ptr().add(128);
        let scales = &blk[192..208];
        let d = read_le_f16(&blk[208..210]);
        for half in 0..2 {
            let ql_h = ql_base.add(half * 64);
            let qh_h = qh_base.add(half * 32);
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let x_base = x.as_ptr().add(b * 256 + half * 128);
            let mut half_v = _mm256_setzero_ps();
            for is in 0..2 {
                let s1 = _mm256_set1_ps((sc_h[is] as i8) as f32);
                let s2 = _mm256_set1_ps((sc_h[is + 2] as i8) as f32);
                let s3 = _mm256_set1_ps((sc_h[is + 4] as i8) as f32);
                let s4 = _mm256_set1_ps((sc_h[is + 6] as i8) as f32);
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut a4 = _mm256_setzero_ps();
                for sub in 0..2 {
                    let l = is * 16 + sub * 8;
                    let ql_a = _mm_loadl_epi64(ql_h.add(l) as *const __m128i);
                    let ql_b = _mm_loadl_epi64(ql_h.add(l + 32) as *const __m128i);
                    let qh_a = _mm_loadl_epi64(qh_h.add(l) as *const __m128i);

                    let q1_b = _mm_or_si128(_mm_and_si128(ql_a, m4), _mm_slli_epi16(_mm_and_si128(qh_a, m2), 4));
                    let q2_b = _mm_or_si128(
                        _mm_and_si128(ql_b, m4),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_a, 2), m2), 4),
                    );
                    let q3_b = _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(ql_a, 4), m4),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_a, 4), m2), 4),
                    );
                    let q4_b = _mm_or_si128(
                        _mm_and_si128(_mm_srli_epi16(ql_b, 4), m4),
                        _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh_a, 6), m2), 4),
                    );

                    let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q1_b), c32));
                    let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q2_b), c32));
                    let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q3_b), c32));
                    let q4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q4_b), c32));

                    a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(x_base.add(l)), a1);
                    a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(x_base.add(l + 32)), a2);
                    a3 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(x_base.add(l + 64)), a3);
                    a4 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(x_base.add(l + 96)), a4);
                }
                half_v = _mm256_fmadd_ps(s4, a4, _mm256_fmadd_ps(s3, a3, _mm256_fmadd_ps(s2, a2, _mm256_fmadd_ps(s1, a1, half_v))));
            }
            acc += d * hsum_ps_avx2(half_v);
        }
    }
    acc
}

#[inline]
pub fn vec_dot_q6_k_f32(raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let caps = CpuFeatures::detect();
        if caps.avx2 && caps.fma && raw.len() >= (x.len() / 256) * 210 {
            return unsafe { vec_dot_q6_k_avx2(raw, x) };
        }
    }
    vec_dot_q6_k_scalar(raw, x)
}

pub fn vec_dot_quant_f32_with_mode(gtype: GgmlType, row_bytes: &[u8], x: &[f32], mode: KernelMode) -> Result<f32, String> {
    let n = x.len();
    match gtype {
        GgmlType::F32 => {
            let mut acc = 0.0f32;
            let use_avx = mode == KernelMode::Avx2Fma;
            if use_avx && n >= 8 && row_bytes.len() >= n * 4 {
                // SAFETY: row_bytes read into unaligned chunks only if aligned; simplest safe batch via stack 64-wide buffer + dot_f32_dispatch
                let mut tmp = [0.0f32; 64];
                let mut off = 0usize;
                while off < n {
                    let take = (n - off).min(64);
                    for j in 0..take {
                        let p = (off + j) * 4;
                        tmp[j] = f32::from_le_bytes([row_bytes[p], row_bytes[p + 1], row_bytes[p + 2], row_bytes[p + 3]]);
                    }
                    acc += dot_f32_dispatch(&tmp[..take], &x[off..off + take], mode);
                    off += take;
                }
            } else {
                for i in 0..n {
                    let w = f32::from_le_bytes([row_bytes[i * 4], row_bytes[i * 4 + 1], row_bytes[i * 4 + 2], row_bytes[i * 4 + 3]]);
                    acc += w * x[i];
                }
            }
            Ok(acc)
        }
        GgmlType::F16 => {
            let mut acc = 0.0f32;
            for i in 0..n {
                acc += read_le_f16(&row_bytes[i * 2..i * 2 + 2]) * x[i];
            }
            Ok(acc)
        }
        GgmlType::Bf16 => {
            let mut acc = 0.0f32;
            for i in 0..n {
                let w = bf16_to_f32(u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]));
                acc += w * x[i];
            }
            Ok(acc)
        }
        GgmlType::Q8_0 => Ok(if mode == KernelMode::Scalar { vec_dot_q8_0_scalar(row_bytes, x) } else { vec_dot_q8_0_f32(row_bytes, x) }),
        GgmlType::Q4_0 => Ok(if mode == KernelMode::Scalar { vec_dot_q4_0_scalar(row_bytes, x) } else { vec_dot_q4_0_f32(row_bytes, x) }),
        GgmlType::Q4K => Ok(if mode == KernelMode::Scalar { vec_dot_q4_k_scalar(row_bytes, x) } else { vec_dot_q4_k_f32(row_bytes, x) }),
        GgmlType::Q6K => Ok(if mode == KernelMode::Scalar { vec_dot_q6_k_scalar(row_bytes, x) } else { vec_dot_q6_k_f32(row_bytes, x) }),
        other => Err(format!("Unsupported quantized dot product type {}", other.name())),
    }
}

pub fn vec_dot_quant_f32(gtype: GgmlType, row_bytes: &[u8], x: &[f32]) -> Result<f32, String> {
    let caps = CpuFeatures::detect();
    let mode = if caps.avx2 && caps.fma { KernelMode::Avx2Fma } else { KernelMode::Scalar };
    vec_dot_quant_f32_with_mode(gtype, row_bytes, x, mode)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn accum_weighted_q8_0_avx2(alpha: f32, q8_raw: &[u8], dst: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let nb = dst.len() / 32;
    for b in 0..nb {
        let blk = &q8_raw[b * 34..(b + 1) * 34];
        let s = _mm256_set1_ps(alpha * read_le_f16(&blk[0..2]));
        let q_ptr = blk.as_ptr().add(2);
        let d_ptr = dst.as_mut_ptr().add(b * 32);
        for chunk in 0..4 {
            let qi8 = _mm_loadl_epi64(q_ptr.add(chunk * 8) as *const __m128i);
            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qi8));
            let dv = _mm256_loadu_ps(d_ptr.add(chunk * 8));
            let res = _mm256_fmadd_ps(s, qf, dv);
            _mm256_storeu_ps(d_ptr.add(chunk * 8), res);
        }
    }
}

/// Accumulates `dst += alpha * dequant(q8_raw)` across complete 32-element Q8_0 blocks.
pub fn accum_weighted_q8_0(alpha: f32, q8_raw: &[u8], dst: &mut [f32]) {
    if alpha == 0.0 || dst.is_empty() {
        return;
    }
    let nb = dst.len() / 32;
    if nb == 0 || q8_raw.len() < nb * 34 {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let caps = CpuFeatures::detect();
        if caps.avx2 && caps.fma {
            unsafe { accum_weighted_q8_0_avx2(alpha, q8_raw, dst) };
            return;
        }
    }
    for b in 0..nb {
        let blk = &q8_raw[b * 34..(b + 1) * 34];
        let s = alpha * read_le_f16(&blk[0..2]);
        let dst_b = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..32 {
            dst_b[j] += s * ((blk[2 + j] as i8) as f32);
        }
    }
}

pub fn measure_quant_error(a: &[f32], b: &[f32]) -> (f64, f64) {
    let n = a.len().min(b.len()).max(1);
    let mut sq = 0.0f64;
    let mut max_e = 0.0f64;
    for i in 0..n {
        let diff = (a[i] as f64 - b[i] as f64).abs();
        sq += diff * diff;
        if diff > max_e {
            max_e = diff;
        }
    }
    ((sq / (n as f64)).sqrt(), max_e)
}
