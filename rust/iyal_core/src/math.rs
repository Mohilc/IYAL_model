//! Pure `core` FP32/INT8 math primitives and FIPS 180-4 SHA-256 without `std` or `libm`.

#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    if x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    // Bit-level initial seed + 4 Newton-Raphson iterations reaches ~1 ULP accuracy for binary32.
    let mut y = f32::from_bits(0x1FBD_1DF5u32 + (x.to_bits() >> 1));
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

#[inline]
pub fn round_clamped_i8(v: f32) -> i8 {
    let c = v.clamp(-127.0, 127.0);
    let r = if c >= 0.0 { c + 0.5 } else { c - 0.5 };
    (r as i32).clamp(-127, 127) as i8
}

#[inline]
pub fn round_f32(v: f32) -> f32 {
    if v >= 2_147_483_500.0 || v <= -2_147_483_500.0 || !v.is_finite() {
        return v;
    }
    if v >= 0.0 {
        (v + 0.5) as i32 as f32
    } else {
        (v - 0.5) as i32 as f32
    }
}

#[inline]
pub fn exp_f32(x: f32) -> f32 {
    if x >= 88.0 {
        return f32::from_bits(((127 + 127) as u32) << 23); // ~1.7e38
    }
    if x <= -88.0 {
        return 0.0;
    }
    const LN2: f32 = 0.693_147_2;
    const INV_LN2: f32 = 1.442_695;
    let kf = round_f32(x * INV_LN2);
    let k = kf as i32;
    let r = x - kf * LN2;
    // Degree-6 Horner expansion for exp(r) on |r| <= 0.35
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_889)))));
    let exp_bits = (((k + 127).clamp(1, 254)) as u32) << 23;
    poly * f32::from_bits(exp_bits)
}

#[inline]
pub fn tanh_f32(x: f32) -> f32 {
    if x > 10.0 {
        return 1.0;
    }
    if x < -10.0 {
        return -1.0;
    }
    if x.abs() < 1e-3 {
        let x2 = x * x;
        return x * (1.0 - x2 * (1.0 / 3.0));
    }
    let e2 = exp_f32(2.0 * x);
    (e2 - 1.0) / (e2 + 1.0)
}

#[inline]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + tanh_f32(0.797_884_6 * (x + 0.044_715 * x * x * x)))
}

#[inline]
pub fn dot_f32_core(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s = 0.0f32;
    let mut i = 0;
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline]
pub fn dot_i8_i32_core(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut s = 0i32;
    let mut i = 0;
    while i < n {
        s += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    s
}

pub fn layernorm_core(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().max(1);
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum / (n as f32);
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv = 1.0 / sqrt_f32(var / (n as f32) + eps);
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

pub fn softmax_inplace_core(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = exp_f32(*v - mx);
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for v in x.iter_mut() {
            *v *= inv;
        }
    }
}

/// Zero-alloc FIPS 180-4 SHA-256 returning lowercase 64-byte ASCII hex digest.
pub fn sha256_hex_core(data: &[u8]) -> [u8; 64] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let compress = |st: &mut [u32; 8], blk: &[u8; 64]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([blk[j], blk[j + 1], blk[j + 2], blk[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *st;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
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
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
        st[4] = st[4].wrapping_add(e);
        st[5] = st[5].wrapping_add(f);
        st[6] = st[6].wrapping_add(g);
        st[7] = st[7].wrapping_add(hh);
    };

    let mut pos = 0usize;
    let mut blk = [0u8; 64];
    while pos + 64 <= data.len() {
        blk.copy_from_slice(&data[pos..pos + 64]);
        compress(&mut h, &blk);
        pos += 64;
    }

    let rem = data.len() - pos;
    blk.fill(0);
    blk[..rem].copy_from_slice(&data[pos..]);
    blk[rem] = 0x80;
    if rem >= 56 {
        compress(&mut h, &blk);
        blk.fill(0);
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    blk[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &blk);

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (wi, &word) in h.iter().enumerate() {
        for b in 0..4 {
            let byte = ((word >> (24 - b * 8)) & 0xFF) as u8;
            let idx = wi * 8 + b * 2;
            out[idx] = HEX[(byte >> 4) as usize];
            out[idx + 1] = HEX[(byte & 0x0F) as usize];
        }
    }
    out
}
