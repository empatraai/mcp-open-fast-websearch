//! CPU primitives for the native reranker forward pass (plain f32 buffers).
//!
//! Everything here is pure Rust + rayon and works on row-major `[rows, cols]`
//! slices, so there are no per-op tensor allocations like in a generic tensor
//! library — the whole encoder runs on flat buffers.

use rayon::prelude::*;

// ---------------------------------------------------------------------------
// LayerNorm
// ---------------------------------------------------------------------------

/// `out = LayerNorm(x) * weight (+ bias)` per row (`x` and `out`: `[rows, cols]`).
#[allow(clippy::too_many_arguments)]
pub fn layer_norm(
    x: &[f32],
    rows: usize,
    cols: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), rows * cols);
    debug_assert_eq!(out.len(), rows * cols);
    debug_assert_eq!(weight.len(), cols);
    x.par_chunks(cols)
        .zip(out.par_chunks_mut(cols))
        .enumerate()
        .for_each(|(r, (src, dst))| {
            debug_assert_eq!(src.len(), cols);
            let n = cols as f32;
            let mut sum = 0f32;
            for &v in src {
                sum += v;
            }
            let mean = sum / n;
            let mut var = 0f32;
            for &v in src {
                let d = v - mean;
                var += d * d;
            }
            let inv = 1.0 / (var / n + eps).sqrt();
            let _ = r;
            match bias {
                Some(b) => {
                    for j in 0..cols {
                        dst[j] = (src[j] - mean) * inv * weight[j] + b[j];
                    }
                }
                None => {
                    for j in 0..cols {
                        dst[j] = (src[j] - mean) * inv * weight[j];
                    }
                }
            }
        });
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    // Exact erf GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

pub fn gelu_inplace(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|chunk| {
        for v in chunk {
            *v = gelu(*v);
        }
    });
}

/// ModernBERT GeGLU: `up` is `[rows, 2*ffn]` (first half → GELU, second half →
/// gate), `out` is `[rows, ffn]`: `out = gelu(up[:, :ffn]) * up[:, ffn:]`.
pub fn gelu_gate(up: &[f32], rows: usize, ffn: usize, out: &mut [f32]) {
    debug_assert_eq!(up.len(), rows * 2 * ffn);
    debug_assert_eq!(out.len(), rows * ffn);
    up.par_chunks(2 * ffn)
        .zip(out.par_chunks_mut(ffn))
        .for_each(|(u, o)| {
            let (first, second) = u.split_at(ffn);
            for i in 0..ffn {
                o[i] = gelu(first[i]) * second[i];
            }
        });
}

// ---------------------------------------------------------------------------
// RoPE (modern-bert)
// ---------------------------------------------------------------------------

/// `cos`/`sin` tables `[t, head_dim/2]` for a given RoPE base θ.
pub fn rope_tables(t: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| 1.0 / theta.powf((2.0 * j as f64) / head_dim as f64))
        .collect();
    let mut cos = vec![0f32; t * half];
    let mut sin = vec![0f32; t * half];
    for pos in 0..t {
        for j in 0..half {
            let angle = pos as f64 * inv_freq[j];
            cos[pos * half + j] = angle.cos() as f32;
            sin[pos * half + j] = angle.sin() as f32;
        }
    }
    (cos, sin)
}

/// Rotate one head slice in place: pairs `(j, j + half)`.
#[inline]
pub fn rope_rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let d = x.len();
    let half = d / 2;
    for j in 0..half {
        let a = x[j];
        let b = x[j + half];
        let (c, s) = (cos[j], sin[j]);
        x[j] = a * c - b * s;
        x[j + half] = b * c + a * s;
    }
}

/// In-place RoPE on `q` and `k` inside a fused `[rows, 3*hidden]` QKV buffer.
/// Row `r` belongs to position `r % t` within its batch.
#[allow(clippy::too_many_arguments)]
pub fn rope_qkv_inplace(
    qkv: &mut [f32],
    rows: usize,
    t: usize,
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let hidden = heads * head_dim;
    let stride = 3 * hidden;
    let half = head_dim / 2;
    debug_assert_eq!(qkv.len(), rows * stride);
    qkv.par_chunks_mut(stride).enumerate().for_each(|(r, row)| {
        let pos = r % t;
        if pos == 0 {
            return; // cos = 1, sin = 0
        }
        let c = &cos[pos * half..pos * half + half];
        let s = &sin[pos * half..pos * half + half];
        for h in 0..heads {
            let base = h * head_dim;
            rope_rotate(&mut row[base..base + head_dim], c, s);
            rope_rotate(&mut row[hidden + base..hidden + base + head_dim], c, s);
        }
    });
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

/// Scaled dot-product attention for one (batch, head):
/// `q`, `k`, `v` point at token 0 with `stride` floats between consecutive
/// tokens; only the first `len` tokens are valid (padding rows of `out` are
/// left untouched). `scores` is scratch of at least `len` floats.
#[allow(clippy::too_many_arguments)]
unsafe fn head_attention(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    stride: usize,
    len: usize,
    head_dim: usize,
    window: Option<usize>,
    scale: f32,
    out: *mut f32,
    out_stride: usize,
    scores: &mut [f32],
) {
    debug_assert_eq!(head_dim % 4, 0);
    for i in 0..len {
        let qi = q.add(i * stride);
        let (j0, j1) = match window {
            Some(w) => (i.saturating_sub(w), (i + w + 1).min(len)),
            None => (0, len),
        };
        let n = j1 - j0;
        let sc = &mut scores[..n];
        let mut mx = f32::NEG_INFINITY;
        for (idx, j) in (j0..j1).enumerate() {
            let kj = k.add(j * stride);
            let mut acc = [0f32; 4];
            let mut d = 0;
            while d + 4 <= head_dim {
                acc[0] += *qi.add(d) * *kj.add(d);
                acc[1] += *qi.add(d + 1) * *kj.add(d + 1);
                acc[2] += *qi.add(d + 2) * *kj.add(d + 2);
                acc[3] += *qi.add(d + 3) * *kj.add(d + 3);
                d += 4;
            }
            let s = (acc[0] + acc[1] + acc[2] + acc[3]) * scale;
            sc[idx] = s;
            if s > mx {
                mx = s;
            }
        }
        // Softmax in place: exp(s - max) / Σ.
        let mut sum = 0f32;
        for s in sc.iter_mut() {
            let e = libm::expf(*s - mx);
            *s = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for s in sc.iter_mut() {
            *s *= inv;
        }
        // out_i = Σ_j p_j * v_j
        let oi = out.add(i * out_stride);
        for d in 0..head_dim {
            *oi.add(d) = 0.0;
        }
        for (idx, j) in (j0..j1).enumerate() {
            let p = sc[idx];
            let vj = v.add(j * stride);
            let mut d = 0;
            while d + 4 <= head_dim {
                *oi.add(d) += p * *vj.add(d);
                *oi.add(d + 1) += p * *vj.add(d + 1);
                *oi.add(d + 2) += p * *vj.add(d + 2);
                *oi.add(d + 3) += p * *vj.add(d + 3);
                d += 4;
            }
        }
    }
}

/// BERT / XLM-R attention over separate `q`, `k`, `v` buffers of shape
/// `[b*t, hidden]`; rows beyond `lens[bi]` in each batch are padding.
#[allow(clippy::too_many_arguments)]
pub fn bert_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    lens: &[usize],
    b: usize,
    t: usize,
    heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let hidden = heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    debug_assert_eq!(q.len(), b * t * hidden);
    debug_assert_eq!(out.len(), b * t * hidden);
    let qp = q.as_ptr() as usize;
    let kp = k.as_ptr() as usize;
    let vp = v.as_ptr() as usize;
    let op = out.as_mut_ptr() as usize;
    (0..b * heads).into_par_iter().for_each(|bh| {
        let bi = bh / heads;
        let h = bh % heads;
        let len = lens[bi];
        if len == 0 {
            return;
        }
        let base = bi * t * hidden + h * head_dim;
        let mut scores = vec![0f32; len];
        unsafe {
            head_attention(
                (qp as *const f32).add(base),
                (kp as *const f32).add(base),
                (vp as *const f32).add(base),
                hidden,
                len,
                head_dim,
                None,
                scale,
                (op as *mut f32).add(base),
                hidden,
                &mut scores,
            );
        }
    });
}

/// ModernBERT attention over a fused `[b*t, 3*hidden]` QKV buffer. `window`
/// limits attention to `|i - j| <= window` (sliding layers); `None` = global.
#[allow(clippy::too_many_arguments)]
pub fn modern_attention(
    qkv: &[f32],
    lens: &[usize],
    b: usize,
    t: usize,
    heads: usize,
    head_dim: usize,
    window: Option<usize>,
    out: &mut [f32],
) {
    let hidden = heads * head_dim;
    let stride = 3 * hidden;
    let scale = 1.0 / (head_dim as f32).sqrt();
    debug_assert_eq!(qkv.len(), b * t * stride);
    debug_assert_eq!(out.len(), b * t * hidden);
    let qp = qkv.as_ptr() as usize;
    let op = out.as_mut_ptr() as usize;
    (0..b * heads).into_par_iter().for_each(|bh| {
        let bi = bh / heads;
        let h = bh % heads;
        let len = lens[bi];
        if len == 0 {
            return;
        }
        let qkv_base = bi * t * stride + h * head_dim;
        let out_base = bi * t * hidden + h * head_dim;
        let mut scores = vec![0f32; len];
        unsafe {
            let q = (qp as *const f32).add(qkv_base);
            head_attention(
                q,
                q.add(hidden),
                q.add(2 * hidden),
                stride,
                len,
                head_dim,
                window,
                scale,
                (op as *mut f32).add(out_base),
                hidden,
                &mut scores,
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_rotates_half_split_pairs() {
        // head_dim = 4 → pairs (0,2) and (1,3).
        let mut x = [1f32, 0., 0., 0.];
        // pos angle = π/2: cos = 0, sin = 1 for pair 0; pair 1 unused here.
        rope_rotate(&mut x, &[0.0, 1.0], &[1.0, 0.0]);
        // x1' = x1*cos - x2*sin = 0; x2' = x2*cos + x1*sin = 1.
        assert!((x[0] - 0.0).abs() < 1e-6);
        assert!((x[2] - 1.0).abs() < 1e-6);
        assert!(x[1].abs() < 1e-6 && x[3].abs() < 1e-6);
    }

    #[test]
    fn rope_tables_match_reference_formula() {
        let (cos, sin) = rope_tables(2, 4, 10000.0);
        // pos 0: cos=1, sin=0.
        assert!((cos[0] - 1.0).abs() < 1e-6 && sin[0].abs() < 1e-6);
        // pos 1, pair j=0: angle 1.0; j=1: angle 10000^(-1/2) = 0.01.
        assert!((cos[2] - 1f64.cos() as f32).abs() < 1e-5);
        assert!((sin[2] - 1f64.sin() as f32).abs() < 1e-5);
        assert!((cos[3] - 0.01f64.cos() as f32).abs() < 1e-5);
        assert!((sin[3] - 0.01f64.sin() as f32).abs() < 1e-5);
    }

    #[test]
    fn attention_respects_padding_and_window() {
        // 1 batch, t=4, 1 head, head_dim=4, valid len=3.
        // q = 0 → scores 0 → uniform attention over allowed keys.
        let q = vec![0f32; 4 * 4];
        let k = vec![0f32; 4 * 4];
        let mut v = vec![0f32; 4 * 4];
        for tok in 0..4 {
            for d in 0..4 {
                v[tok * 4 + d] = (tok + 1) as f32; // token 3 is padding, value 4
            }
        }
        let mut out = vec![0f32; 4 * 4];
        bert_attention(&q, &k, &v, &[3], 1, 4, 1, 4, &mut out);
        // token 0: uniform over 0..3 → (1+2+3)/3 = 2.0 (padding token 3 excluded)
        assert!((out[0] - 2.0).abs() < 1e-5, "out[0] = {}", out[0]);
        // padding row stays zero
        assert_eq!(out[3 * 4], 0.0);

        // Sliding window 0 on the fused QKV buffer → each token attends only to itself.
        let hidden = 4usize;
        let mut qkv = vec![0f32; 3 * 3 * hidden];
        for tok in 0..3 {
            for d in 0..hidden {
                qkv[tok * 3 * hidden + 2 * hidden + d] = (tok + 1) as f32; // V
            }
        }
        let mut out2 = vec![0f32; 3 * hidden];
        modern_attention(&qkv, &[3], 1, 3, 1, hidden, Some(0), &mut out2);
        for tok in 0..3 {
            assert!((out2[tok * hidden] - (tok + 1) as f32).abs() < 1e-5);
        }
    }

    #[test]
    fn gelu_gate_uses_first_half_as_gelu_input() {
        let up = [0.0f32, 1.0, 2.0, 3.0]; // rows=1, ffn=2: first=[0,1], gate=[2,3]
        let mut out = [0f32; 2];
        gelu_gate(&up, 1, 2, &mut out);
        assert!((out[0] - 0.0).abs() < 1e-6);
        assert!((out[1] - gelu(1.0) * 3.0).abs() < 1e-6);
    }

    #[test]
    fn layer_norm_matches_formula() {
        let x = [1f32, 2.0, 3.0, 4.0];
        let mut out = [0f32; 4];
        layer_norm(&x, 1, 4, &[1.0, 1.0, 1.0, 1.0], None, 1e-5, &mut out);
        let mean = 2.5f32;
        let var = ((1.5f32).powi(2) + 0.25 + 0.25 + 2.25) / 4.0;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..4 {
            assert!((out[i] - (x[i] - mean) * inv).abs() < 1e-5);
        }
    }
}
