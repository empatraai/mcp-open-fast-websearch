//! Native quantized GEMM kernels for the reranker's linear layers.
//!
//! Weights stay in the GGUF layout as raw bytes copied from the `QTensor`:
//!
//!   * `Q8Mat`   — Q8_0 (34-byte blocks: f16 scale + 32 i8) with Q8_0
//!     activations (per-32 f32 scale);
//!   * `Q4KMat`  — Q4_K (144-byte super-blocks, 256 elements: f16 d/dmin,
//!     12 bytes of 6-bit scales/mins, 128 bytes of 4-bit quants);
//!   * `Q6KMat`  — Q6_K (210-byte super-blocks, 256 elements: 6-bit quants,
//!     16 i8 scales, f16 d);
//!   * `Q5_0Mat` — Q5_0 (22-byte blocks: f16 d, 4-byte high bits, 16 bytes of
//!     4-bit quants, 32 elements).
//!
//! The K-quant kernels and `Q5_0Mat` use Q8_K activations (256-element
//! super-blocks: f32 d, 256 i8, 16 i16 sums of 16, quantized with the same
//! `-128 / max` recipe as candle/llama.cpp); `Q8Mat` keeps its Q8_0
//! activations. aarch64 `sdot` (stable inline `asm!`) with 4×4 register
//! tiling and rayon over (token-tile × row-chunk) rectangles; other CPUs run
//! an equivalent scalar loop.
//!
//! Throughput on Apple M4 (10 cores), `[2304 × 768]` layer: ~260 GMAC/s at
//! m=780 for Q8_0 (~80 % of llama.cpp), ~12× faster than the candle
//! `QMatMul` CPU kernel used by `mistralrs-quant`'s `GgufMatMul`; cosine
//! similarity vs `QMatMul` > 0.9999 for every format.

use anyhow::{bail, Context, Result};
use candle_core::quantized::{GgmlDType, QTensor};
use rayon::prelude::*;

/// Resolve a 2-D `[rows, cols]` weight shape from a GGUF tensor; some
/// converters (e.g. `llama-quantize`) write 2-D tensors with 4 dims
/// `[1, 1, rows, cols]` or `[rows, cols, 1, 1]`.
fn mat_dims(qt: &QTensor) -> Result<(usize, usize)> {
    let dims = qt.shape().dims().to_vec();
    if dims.len() == 2 {
        return Ok((dims[0], dims[1]));
    }
    let real: Vec<usize> = dims.iter().copied().filter(|&d| d != 1).collect();
    match real.as_slice() {
        [r, c] => Ok((*r, *c)),
        _ => bail!("expected a 2-D weight, got {dims:?}"),
    }
}

/// A row-major `[rows, cols]` weight matrix stored as raw GGUF Q8_0 bytes.
pub struct Q8Mat {
    data: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    row_bytes: usize,
}

impl Q8Mat {
    /// Copy the raw Q8_0 payload of a 2-D `[rows, cols]` GGUF tensor.
    pub fn from_qtensor(qt: &QTensor) -> Result<Self> {
        if qt.dtype() != GgmlDType::Q8_0 {
            bail!("Q8Mat expects a Q8_0 tensor, got {:?}", qt.dtype());
        }
        let (rows, cols) = mat_dims(qt).context("Q8Mat")?;
        if rows == 0 || cols == 0 || cols % 32 != 0 {
            bail!("Q8Mat needs cols % 32 == 0, got [{rows}, {cols}]");
        }
        let data = qt.data()?.to_vec();
        let row_bytes = (cols / 32) * 34;
        if data.len() != rows * row_bytes {
            bail!(
                "Q8Mat data size {} does not match [{rows}, {cols}] ({row_bytes} B/row)",
                data.len()
            );
        }
        Ok(Self {
            data,
            rows,
            cols,
            row_bytes,
        })
    }

    /// `out[rows_out, self.rows] = x[rows_out, self.cols] * Wᵀ (+ bias)`.
    pub fn gemm(&self, x: &[f32], m: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let k = self.cols;
        let n = self.rows;
        debug_assert_eq!(x.len(), m * k);
        debug_assert_eq!(out.len(), m * n);
        if m == 0 || n == 0 {
            return;
        }
        if let Some(b) = bias {
            debug_assert_eq!(b.len(), n);
        }
        let kb = k / 32;
        // Activation rows are padded to a multiple of 4 (the kernel's token
        // tile): the padding rows quantize to zeros, so they contribute
        // nothing and the tile loop never reads out of bounds.
        let mpad = m.div_ceil(4) * 4;
        let mut xq = vec![0i8; mpad * k];
        let mut xd = vec![0f32; mpad * kb];
        quantize_activations(x, m, k, &mut xq, &mut xd);

        // Disjoint (token tile, row) rectangles are written by each task.
        struct Ptrs {
            w: *const u8,
            xq: *const i8,
            xd: *const f32,
            bias: *const f32,
            out: *mut f32,
        }
        unsafe impl Send for Ptrs {}
        unsafe impl Sync for Ptrs {}
        let ptrs = Ptrs {
            w: self.data.as_ptr(),
            xq: xq.as_ptr(),
            xd: xd.as_ptr(),
            bias: bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
            out: out.as_mut_ptr(),
        };
        let row_bytes = self.row_bytes;
        let ptrs = &ptrs;
        run_tiles(m, n, |t0, t1, r0, r1| {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: `dotprod` checked at runtime; pointers cover only
                    // the task's disjoint rectangle of `out` and read-only inputs.
                    unsafe {
                        neon_task(
                            ptrs.w, row_bytes, ptrs.xq, ptrs.xd, ptrs.bias, ptrs.out, n, k, m, t0,
                            t1, r0, r1,
                        );
                    }
                    return;
                }
            }
            // SAFETY: same disjoint-rectangle argument.
            unsafe {
                scalar_task(
                    ptrs.w, row_bytes, ptrs.xq, ptrs.xd, ptrs.bias, ptrs.out, n, k, t0, t1, r0, r1,
                    m,
                );
            }
        });
    }
}

/// Split `[0, m)` tokens × `[0, n)` output rows into 4-token × 4-row tiles
/// and run `f(t0, t1, r0, r1)` over the resulting disjoint rectangles.
fn run_tiles<F>(m: usize, n: usize, f: F)
where
    F: Fn(usize, usize, usize, usize) + Sync,
{
    let threads = rayon::current_num_threads().max(1);
    let token_tiles = m.div_ceil(4);
    let row_blocks = n.div_ceil(4);
    // Aim for ~4 tasks per thread so rayon can load-balance P/E cores.
    let target = threads * 4;
    let (t_chunks, r_chunks) = if token_tiles >= target {
        (target, 1)
    } else {
        let want = target.div_ceil(token_tiles.max(1)).max(1);
        (1, want.min(row_blocks))
    };
    let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
    for tc in 0..t_chunks {
        let t0 = tc * token_tiles / t_chunks;
        let t1 = (tc + 1) * token_tiles / t_chunks;
        if t0 >= t1 {
            continue;
        }
        for rc in 0..r_chunks {
            let r0 = (rc * row_blocks / r_chunks) * 4;
            let r1 = ((rc + 1) * row_blocks / r_chunks) * 4;
            if r0 >= r1 {
                continue;
            }
            tasks.push((t0, t1, r0, r1));
        }
    }
    if tasks.len() <= 1 {
        for &(t0, t1, r0, r1) in &tasks {
            f(t0, t1, r0, r1);
        }
    } else {
        tasks
            .par_iter()
            .for_each(|&(t0, t1, r0, r1)| f(t0, t1, r0, r1));
    }
}

/// Quantize `m` rows of `k` f32 values into Q8_0 blocks (f32 scale + 32 i8).
fn quantize_activations(x: &[f32], m: usize, k: usize, xq: &mut [i8], xd: &mut [f32]) {
    let kb = k / 32;
    let one_row = |row: usize, q: &mut [i8], d: &mut [f32]| {
        let src = &x[row * k..(row + 1) * k];
        for b in 0..kb {
            let blk = &src[b * 32..b * 32 + 32];
            let mut amax = 0f32;
            for &v in blk {
                amax = amax.max(v.abs());
            }
            let scale = amax / 127.0;
            let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
            d[b] = scale;
            let dst = &mut q[b * 32..b * 32 + 32];
            for (o, &v) in dst.iter_mut().zip(blk) {
                *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    };
    if m >= 16 {
        // Only the first `m` rows exist in `x`; any padding rows in `xq`/`xd`
        // stay zero (they contribute nothing to the GEMM).
        xq[..m * k]
            .par_chunks_mut(k)
            .zip(xd[..m * kb].par_chunks_mut(kb))
            .enumerate()
            .for_each(|(row, (q, d))| one_row(row, q, d));
    } else {
        for row in 0..m {
            one_row(
                row,
                &mut xq[row * k..(row + 1) * k],
                &mut xd[row * kb..(row + 1) * kb],
            );
        }
    }
}

#[inline(always)]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1f;
    let frac = bits & 0x3ff;
    let value = if exp == 0 {
        // Subnormal (and zero): frac * 2^-24 (2^-24 is exact in f32).
        (frac as f32) * 5.9604645e-8
    } else if exp == 31 {
        if frac == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        // Normal: rebuild the f32 exponent/mantissa by bit shifts (no powi call).
        f32::from_bits((((exp + 112) as u32) << 23) | ((frac as u32) << 13))
    };
    if sign == 1 {
        -value
    } else {
        value
    }
}

/// Scalar fallback (portable): same math, no SIMD.
#[allow(clippy::too_many_arguments)]
unsafe fn scalar_task(
    w: *const u8,
    row_bytes: usize,
    xq: *const i8,
    xd: *const f32,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    k: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
    m: usize,
) {
    let kb = k / 32;
    for tt in t0..t1 {
        let tcur = tt * 4;
        let tcount = (m - tcur).min(4);
        for r in r0..r1.min(n) {
            for t in 0..tcount {
                let xr = xq.add((tcur + t) * k);
                let xdr = xd.add((tcur + t) * kb);
                let wr = w.add(r * row_bytes);
                let mut acc = 0f32;
                for b in 0..kb {
                    let p = wr.add(b * 34);
                    let dw = f16_to_f32(u16::from_le_bytes([*p, *p.add(1)]));
                    let wq = p.add(2) as *const i8;
                    let xq_b = xr.add(b * 32);
                    let mut sum = 0i32;
                    for j in 0..32 {
                        sum += (*wq.add(j) as i32) * (*xq_b.add(j) as i32);
                    }
                    acc += sum as f32 * (dw * *xdr.add(b));
                }
                if !bias.is_null() {
                    acc += *bias.add(r);
                }
                *out.add((tcur + t) * n + r) = acc;
            }
        }
    }
}

/// NEON `sdot` kernel (aarch64 with dotprod): 4 tokens × 4 output rows per
/// pass, full tiles fully unrolled so accumulators stay in registers; weight
/// rows stream once per 4-token tile.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_task(
    w: *const u8,
    row_bytes: usize,
    xq: *const i8,
    xd: *const f32,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    k: usize,
    m: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut out = acc;
        asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        out
    }

    let kb = k / 32;
    let zero = vdupq_n_s32(0);
    let r_end = r1.min(n);
    for tt in t0..t1 {
        let tcur = tt * 4;
        let tvalid = m.saturating_sub(tcur).min(4);
        if tvalid == 0 {
            break;
        }
        // Token pointers for all 4 lanes (padded rows are zero-filled, so
        // reading them is safe and contributes nothing).
        let xp = [
            xq.add(tcur * k),
            xq.add((tcur + 1) * k),
            xq.add((tcur + 2) * k),
            xq.add((tcur + 3) * k),
        ];
        let dp = [
            xd.add(tcur * kb),
            xd.add((tcur + 1) * kb),
            xd.add((tcur + 2) * kb),
            xd.add((tcur + 3) * kb),
        ];

        // ---- full 4-row tiles (unrolled) ----
        let mut r = r0;
        while r + 4 <= r_end {
            let wr = [
                w.add(r * row_bytes),
                w.add((r + 1) * row_bytes),
                w.add((r + 2) * row_bytes),
                w.add((r + 3) * row_bytes),
            ];
            let mut acc = [[0f32; 4]; 4];
            for b in 0..kb {
                let mut wd = [0f32; 4];
                let mut wv = [(vdupq_n_s8(0), vdupq_n_s8(0)); 4];
                for i in 0..4 {
                    let p = wr[i].add(b * 34);
                    wd[i] = f16_to_f32(u16::from_le_bytes([*p, *p.add(1)]));
                    let q = p.add(2) as *const i8;
                    wv[i] = (vld1q_s8(q), vld1q_s8(q.add(16)));
                }
                for t in 0..4 {
                    let x0 = vld1q_s8(xp[t].add(b * 32));
                    let x1 = vld1q_s8(xp[t].add(b * 32 + 16));
                    let dx = *dp[t].add(b);
                    for i in 0..4 {
                        let s = sdot(zero, x0, wv[i].0);
                        let s = sdot(s, x1, wv[i].1);
                        acc[t][i] += vaddvq_s32(s) as f32 * (dx * wd[i]);
                    }
                }
            }
            for (t, row) in acc.iter().enumerate().take(tvalid) {
                for (i, &v0) in row.iter().enumerate() {
                    let mut v = v0;
                    if !bias.is_null() {
                        v += *bias.add(r + i);
                    }
                    *out.add((tcur + t) * n + r + i) = v;
                }
            }
            r += 4;
        }

        // ---- tail rows (< 4) ----
        while r < r_end {
            let rows_here = (r_end - r).min(4);
            let mut wr = [std::ptr::null::<u8>(); 4];
            let mut wd = [0f32; 4];
            for (i, slot) in wr.iter_mut().enumerate().take(rows_here) {
                *slot = w.add((r + i) * row_bytes);
            }
            let mut acc = [[0f32; 4]; 4];
            for b in 0..kb {
                let mut wv = [(vdupq_n_s8(0), vdupq_n_s8(0)); 4];
                for i in 0..rows_here {
                    let p = wr[i].add(b * 34);
                    wd[i] = f16_to_f32(u16::from_le_bytes([*p, *p.add(1)]));
                    let q = p.add(2) as *const i8;
                    wv[i] = (vld1q_s8(q), vld1q_s8(q.add(16)));
                }
                for t in 0..4 {
                    let x0 = vld1q_s8(xp[t].add(b * 32));
                    let x1 = vld1q_s8(xp[t].add(b * 32 + 16));
                    let dx = *dp[t].add(b);
                    for i in 0..rows_here {
                        let s = sdot(zero, x0, wv[i].0);
                        let s = sdot(s, x1, wv[i].1);
                        acc[t][i] += vaddvq_s32(s) as f32 * (dx * wd[i]);
                    }
                }
            }
            for (t, row) in acc.iter().enumerate().take(tvalid) {
                for (i, &v0) in row.iter().enumerate().take(rows_here) {
                    let mut v = v0;
                    if !bias.is_null() {
                        v += *bias.add(r + i);
                    }
                    *out.add((tcur + t) * n + r + i) = v;
                }
            }
            r += 4;
        }
    }
}

// ---------------------------------------------------------------------------
// K-quant / Q5_0 kernels (Q8_K activations)
// ---------------------------------------------------------------------------

/// Q8_K super-block (256 elements): `d` (f32), 256 int8 quants and 16 sums of
/// 16 quants each. Same layout/quantization as candle's `BlockQ8K`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Q8KBlock {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

impl Q8KBlock {
    const ZERO: Q8KBlock = Q8KBlock {
        d: 0.0,
        qs: [0; 256],
        bsums: [0; 16],
    };
}

/// Quantize `m` rows of `k` f32 values into Q8_K super-blocks (`k % 256 == 0`).
fn quantize_q8k(x: &[f32], m: usize, k: usize, out: &mut [Q8KBlock]) {
    let bpr = k / 256;
    let one_row = |row: usize, dst: &mut [Q8KBlock]| {
        let src = &x[row * k..(row + 1) * k];
        for b in 0..bpr {
            let blk = &src[b * 256..b * 256 + 256];
            let mut max = 0f32;
            let mut amax = 0f32;
            for &v in blk {
                let a = v.abs();
                if a > amax {
                    amax = a;
                    max = v;
                }
            }
            let y = &mut dst[b];
            if amax == 0.0 {
                y.d = 0.0;
                y.qs.fill(0);
                y.bsums.fill(0);
                continue;
            }
            // `-128 / max` (signed max): d carries the opposite sign, so the
            // quants fill −128…127 (identical to candle/llama.cpp).
            let iscale = -128.0 / max;
            for (j, cell) in y.qs.iter_mut().enumerate() {
                *cell = (iscale * blk[j]).round().min(127.0) as i8;
            }
            for j in 0..16 {
                let mut sum = 0i32;
                for ii in 0..16 {
                    sum += y.qs[j * 16 + ii] as i32;
                }
                y.bsums[j] = sum as i16;
            }
            y.d = 1.0 / iscale;
        }
    };
    if m >= 16 {
        out[..m * bpr]
            .par_chunks_mut(bpr)
            .enumerate()
            .for_each(|(row, dst)| one_row(row, dst));
    } else {
        for row in 0..m {
            one_row(row, &mut out[row * bpr..(row + 1) * bpr]);
        }
    }
}

/// Unpack the 12 scale bytes of a Q4_K block into 8 scales and 8 mins
/// (`get_scale_min_k4` from llama.cpp).
#[inline(always)]
fn unpack_q4k_scales(s: &[u8]) -> ([i32; 8], [i16; 8]) {
    let mut sc = [0i32; 8];
    let mut mn = [0i16; 8];
    for j in 0..4 {
        sc[j] = (s[j] & 63) as i32;
        mn[j] = (s[j + 4] & 63) as i16;
    }
    for j in 0..4 {
        sc[j + 4] = ((s[j + 8] & 0xF) | ((s[j] >> 6) << 4)) as i32;
        mn[j + 4] = ((s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4)) as i16;
    }
    (sc, mn)
}

/// Scalar Q4_K block × Q8_K block dot product.
#[inline(always)]
fn q4k_block_dot_scalar(w: &[u8], y: &Q8KBlock) -> f32 {
    let dw = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([w[2], w[3]]));
    let (sc, mn) = unpack_q4k_scales(&w[4..16]);
    let qs = &w[16..144];
    let mut sumi = 0i32;
    for j in 0..4 {
        let q = &qs[j * 32..j * 32 + 32];
        let mut lo = 0i32;
        let mut hi = 0i32;
        let ylo = &y.qs[j * 64..j * 64 + 32];
        let yhi = &y.qs[j * 64 + 32..j * 64 + 64];
        for ((&ql, &yl), &yh) in q.iter().zip(ylo.iter()).zip(yhi.iter()) {
            lo += (ql & 0xF) as i32 * yl as i32;
            hi += (ql >> 4) as i32 * yh as i32;
        }
        sumi += sc[2 * j] * lo + sc[2 * j + 1] * hi;
    }
    let mut minsum = 0i32;
    for j in 0..16 {
        minsum += y.bsums[j] as i32 * mn[j / 2] as i32;
    }
    y.d * (dw * sumi as f32 - dmin * minsum as f32)
}

/// Scalar Q6_K block × Q8_K block dot product.
#[inline(always)]
fn q6k_block_dot_scalar(w: &[u8], y: &Q8KBlock) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([w[208], w[209]]));
    let ql = &w[0..128];
    let qh = &w[128..192];
    let scales = &w[192..208];
    let mut sumi = 0i32;
    let mut minsum = 0i32;
    for half in 0..2 {
        let qlp = &ql[half * 64..half * 64 + 64];
        let qhp = &qh[half * 32..half * 32 + 32];
        let mut q6 = [0i8; 128];
        for l in 0..32 {
            q6[l] = ((qlp[l] & 0xF) | ((qhp[l] & 3) << 4)) as i8;
            q6[l + 32] = ((qlp[l + 32] & 0xF) | (((qhp[l] >> 2) & 3) << 4)) as i8;
            q6[l + 64] = ((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) as i8;
            q6[l + 96] = ((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) as i8;
        }
        for k in 0..8 {
            let off = half * 128 + k * 16;
            let mut s = 0i32;
            for l in 0..16 {
                s += q6[k * 16 + l] as i32 * y.qs[off + l] as i32;
            }
            let sc = scales[half * 8 + k] as i8 as i32;
            sumi += s * sc;
            minsum += y.bsums[half * 8 + k] as i32 * sc;
        }
    }
    y.d * d * (sumi - 32 * minsum) as f32
}

/// Scalar Q5_0 block (22 bytes: f16 d, 4-byte high bits, 16 bytes quants)
/// against 32 int8 activations with scale `dy`.
#[inline(always)]
fn q5_0_block_dot_scalar(w: &[u8], act: &[i8], dy: f32) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
    let qh = u32::from_le_bytes([w[2], w[3], w[4], w[5]]);
    let qs = &w[6..22];
    let mut sum = 0i32;
    for j in 0..16 {
        let x0 = ((qs[j] & 0xF) as i32 | (((qh >> j) & 1) << 4) as i32) - 16;
        let x1 = ((qs[j] >> 4) as i32 | (((qh >> (j + 16)) & 1) << 4) as i32) - 16;
        sum += x0 * act[j] as i32 + x1 * act[j + 16] as i32;
    }
    sum as f32 * (d * dy)
}

/// A row-major `[rows, cols]` weight matrix stored as raw GGUF Q4_K bytes.
pub struct Q4KMat {
    data: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    blocks_per_row: usize,
}

impl Q4KMat {
    const BLOCK_BYTES: usize = 144;
    const BLOCK_ELEMS: usize = 256;

    pub fn from_qtensor(qt: &QTensor) -> Result<Self> {
        if qt.dtype() != GgmlDType::Q4K {
            bail!("Q4KMat expects a Q4_K tensor, got {:?}", qt.dtype());
        }
        let (rows, cols) = mat_dims(qt).context("Q4KMat")?;
        if rows == 0 || cols == 0 || cols % Self::BLOCK_ELEMS != 0 {
            bail!("Q4KMat needs cols % 256 == 0, got [{rows}, {cols}]");
        }
        let data = qt.data()?.to_vec();
        let bpr = cols / Self::BLOCK_ELEMS;
        if data.len() != rows * bpr * Self::BLOCK_BYTES {
            bail!(
                "Q4KMat data size {} does not match [{rows}, {cols}]",
                data.len()
            );
        }
        Ok(Self {
            data,
            rows,
            cols,
            blocks_per_row: bpr,
        })
    }

    pub fn gemm(&self, x: &[f32], m: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let (k, n, bpr) = (self.cols, self.rows, self.blocks_per_row);
        debug_assert_eq!(x.len(), m * k);
        debug_assert_eq!(out.len(), m * n);
        if m == 0 || n == 0 {
            return;
        }
        let mpad = m.div_ceil(4) * 4;
        let mut xq = vec![Q8KBlock::ZERO; mpad * bpr];
        quantize_q8k(x, m, k, &mut xq);
        struct Ptrs {
            w: *const u8,
            xq: *const Q8KBlock,
            bias: *const f32,
            out: *mut f32,
        }
        unsafe impl Send for Ptrs {}
        unsafe impl Sync for Ptrs {}
        let ptrs = Ptrs {
            w: self.data.as_ptr(),
            xq: xq.as_ptr(),
            bias: bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
            out: out.as_mut_ptr(),
        };
        let ptrs = &ptrs;
        run_tiles(m, n, |t0, t1, r0, r1| {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: disjoint rectangles of `out`, read-only inputs.
                    unsafe {
                        neon_task_q4k(
                            ptrs.w, bpr, ptrs.xq, ptrs.bias, ptrs.out, n, m, t0, t1, r0, r1,
                        );
                    }
                    return;
                }
            }
            unsafe {
                scalar_task_q4k(
                    ptrs.w, bpr, ptrs.xq, ptrs.bias, ptrs.out, n, m, t0, t1, r0, r1,
                );
            }
        });
    }
}

/// A row-major `[rows, cols]` weight matrix stored as raw GGUF Q6_K bytes.
pub struct Q6KMat {
    data: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    blocks_per_row: usize,
}

impl Q6KMat {
    const BLOCK_BYTES: usize = 210;
    const BLOCK_ELEMS: usize = 256;

    pub fn from_qtensor(qt: &QTensor) -> Result<Self> {
        if qt.dtype() != GgmlDType::Q6K {
            bail!("Q6KMat expects a Q6_K tensor, got {:?}", qt.dtype());
        }
        let (rows, cols) = mat_dims(qt).context("Q6KMat")?;
        if rows == 0 || cols == 0 || cols % Self::BLOCK_ELEMS != 0 {
            bail!("Q6KMat needs cols % 256 == 0, got [{rows}, {cols}]");
        }
        let data = qt.data()?.to_vec();
        let bpr = cols / Self::BLOCK_ELEMS;
        if data.len() != rows * bpr * Self::BLOCK_BYTES {
            bail!(
                "Q6KMat data size {} does not match [{rows}, {cols}]",
                data.len()
            );
        }
        Ok(Self {
            data,
            rows,
            cols,
            blocks_per_row: bpr,
        })
    }

    pub fn gemm(&self, x: &[f32], m: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let (k, n, bpr) = (self.cols, self.rows, self.blocks_per_row);
        debug_assert_eq!(x.len(), m * k);
        debug_assert_eq!(out.len(), m * n);
        if m == 0 || n == 0 {
            return;
        }
        let mpad = m.div_ceil(4) * 4;
        let mut xq = vec![Q8KBlock::ZERO; mpad * bpr];
        quantize_q8k(x, m, k, &mut xq);
        struct Ptrs {
            w: *const u8,
            xq: *const Q8KBlock,
            bias: *const f32,
            out: *mut f32,
        }
        unsafe impl Send for Ptrs {}
        unsafe impl Sync for Ptrs {}
        let ptrs = Ptrs {
            w: self.data.as_ptr(),
            xq: xq.as_ptr(),
            bias: bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
            out: out.as_mut_ptr(),
        };
        let ptrs = &ptrs;
        run_tiles(m, n, |t0, t1, r0, r1| {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    unsafe {
                        neon_task_q6k(
                            ptrs.w, bpr, ptrs.xq, ptrs.bias, ptrs.out, n, m, t0, t1, r0, r1,
                        );
                    }
                    return;
                }
            }
            unsafe {
                scalar_task_q6k(
                    ptrs.w, bpr, ptrs.xq, ptrs.bias, ptrs.out, n, m, t0, t1, r0, r1,
                );
            }
        });
    }
}

/// A row-major `[rows, cols]` weight matrix stored as raw GGUF Q5_0 bytes.
pub struct Q5_0Mat {
    data: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    row_bytes: usize,
}

impl Q5_0Mat {
    pub fn from_qtensor(qt: &QTensor) -> Result<Self> {
        if qt.dtype() != GgmlDType::Q5_0 {
            bail!("Q5_0Mat expects a Q5_0 tensor, got {:?}", qt.dtype());
        }
        let (rows, cols) = mat_dims(qt).context("Q5_0Mat")?;
        if rows == 0 || cols == 0 || cols % 32 != 0 {
            bail!("Q5_0Mat needs cols % 32 == 0, got [{rows}, {cols}]");
        }
        let data = qt.data()?.to_vec();
        let row_bytes = (cols / 32) * 22;
        if data.len() != rows * row_bytes {
            bail!(
                "Q5_0Mat data size {} does not match [{rows}, {cols}]",
                data.len()
            );
        }
        Ok(Self {
            data,
            rows,
            cols,
            row_bytes,
        })
    }

    pub fn gemm(&self, x: &[f32], m: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let (k, n) = (self.cols, self.rows);
        debug_assert_eq!(x.len(), m * k);
        debug_assert_eq!(out.len(), m * n);
        if m == 0 || n == 0 {
            return;
        }
        let kb = k / 32;
        let mpad = m.div_ceil(4) * 4;
        let mut xq = vec![0i8; mpad * k];
        let mut xd = vec![0f32; mpad * kb];
        quantize_activations(x, m, k, &mut xq, &mut xd);
        struct Ptrs {
            w: *const u8,
            xq: *const i8,
            xd: *const f32,
            bias: *const f32,
            out: *mut f32,
        }
        unsafe impl Send for Ptrs {}
        unsafe impl Sync for Ptrs {}
        let ptrs = Ptrs {
            w: self.data.as_ptr(),
            xq: xq.as_ptr(),
            xd: xd.as_ptr(),
            bias: bias.map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
            out: out.as_mut_ptr(),
        };
        let row_bytes = self.row_bytes;
        let ptrs = &ptrs;
        run_tiles(m, n, |t0, t1, r0, r1| {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    unsafe {
                        neon_task_q5_0(
                            ptrs.w, row_bytes, ptrs.xq, ptrs.xd, ptrs.bias, ptrs.out, n, k, m, t0,
                            t1, r0, r1,
                        );
                    }
                    return;
                }
            }
            unsafe {
                scalar_task_q5_0(
                    ptrs.w, row_bytes, ptrs.xq, ptrs.xd, ptrs.bias, ptrs.out, n, k, m, t0, t1, r0,
                    r1,
                );
            }
        });
    }
}

/// Scalar Q4_K task (portable fallback).
#[allow(clippy::too_many_arguments)]
unsafe fn scalar_task_q4k(
    w: *const u8,
    bpr: usize,
    xq: *const Q8KBlock,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    m: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    let row_bytes = bpr * 144;
    for tt in t0..t1 {
        let tcur = tt * 4;
        let tvalid = m.saturating_sub(tcur).min(4);
        for r in r0..r1.min(n) {
            let mut acc = [0f32; 4];
            for b in 0..bpr {
                let wb = std::slice::from_raw_parts(w.add(r * row_bytes + b * 144), 144);
                for (t, acc_t) in acc.iter_mut().enumerate().take(tvalid) {
                    let y = &*xq.add((tcur + t) * bpr + b);
                    *acc_t += q4k_block_dot_scalar(wb, y);
                }
            }
            for (t, &v0) in acc.iter().enumerate().take(tvalid) {
                let mut v = v0;
                if !bias.is_null() {
                    v += *bias.add(r);
                }
                *out.add((tcur + t) * n + r) = v;
            }
        }
    }
}

/// Scalar Q6_K task (portable fallback).
#[allow(clippy::too_many_arguments)]
unsafe fn scalar_task_q6k(
    w: *const u8,
    bpr: usize,
    xq: *const Q8KBlock,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    m: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    let row_bytes = bpr * 210;
    for tt in t0..t1 {
        let tcur = tt * 4;
        let tvalid = m.saturating_sub(tcur).min(4);
        for r in r0..r1.min(n) {
            let mut acc = [0f32; 4];
            for b in 0..bpr {
                let wb = std::slice::from_raw_parts(w.add(r * row_bytes + b * 210), 210);
                for (t, acc_t) in acc.iter_mut().enumerate().take(tvalid) {
                    let y = &*xq.add((tcur + t) * bpr + b);
                    *acc_t += q6k_block_dot_scalar(wb, y);
                }
            }
            for (t, &v0) in acc.iter().enumerate().take(tvalid) {
                let mut v = v0;
                if !bias.is_null() {
                    v += *bias.add(r);
                }
                *out.add((tcur + t) * n + r) = v;
            }
        }
    }
}

/// Scalar Q5_0 task (portable fallback).
#[allow(clippy::too_many_arguments)]
unsafe fn scalar_task_q5_0(
    w: *const u8,
    row_bytes: usize,
    xq: *const i8,
    xd: *const f32,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    k: usize,
    m: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    let kb = k / 32;
    for tt in t0..t1 {
        let tcur = tt * 4;
        let tvalid = m.saturating_sub(tcur).min(4);
        for r in r0..r1.min(n) {
            let wr = w.add(r * row_bytes);
            let mut acc = [0f32; 4];
            for b in 0..kb {
                let wb = std::slice::from_raw_parts(wr.add(b * 22), 22);
                for (t, acc_t) in acc.iter_mut().enumerate().take(tvalid) {
                    let act = std::slice::from_raw_parts(xq.add((tcur + t) * k + b * 32), 32);
                    let dx = *xd.add((tcur + t) * kb + b);
                    *acc_t += q5_0_block_dot_scalar(wb, act, dx);
                }
            }
            for (t, &v0) in acc.iter().enumerate().take(tvalid) {
                let mut v = v0;
                if !bias.is_null() {
                    v += *bias.add(r);
                }
                *out.add((tcur + t) * n + r) = v;
            }
        }
    }
}

/// NEON `sdot` Q4_K kernel: 4 tokens × 4 output rows, Q8_K activations.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_task_q4k(
    w: *const u8,
    bpr: usize,
    xq: *const Q8KBlock,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    m: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut out = acc;
        asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        out
    }

    #[inline(always)]
    unsafe fn unpack_scales(s: *const u8) -> ([i32; 8], [i16; 8]) {
        let mut sc = [0i32; 8];
        let mut mn = [0i16; 8];
        for j in 0..4 {
            sc[j] = (*s.add(j) & 63) as i32;
            mn[j] = (*s.add(j + 4) & 63) as i16;
        }
        for j in 0..4 {
            let lo = *s.add(j);
            let mid = *s.add(j + 4);
            let hi = *s.add(j + 8);
            sc[j + 4] = ((hi & 0xF) | ((lo >> 6) << 4)) as i32;
            mn[j + 4] = ((hi >> 4) | ((mid >> 6) << 4)) as i16;
        }
        (sc, mn)
    }

    /// One Q4_K block (256 weights) × Q8_K block: scaled dot vector + min term.
    #[inline(always)]
    unsafe fn block_dot(
        wq: *const u8,
        sc: &[i32; 8],
        mnv: int16x8_t,
        y: *const Q8KBlock,
    ) -> (int32x4_t, i32) {
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        let mut acc = zero;
        let yq = (*y).qs.as_ptr();
        for j in 0..4usize {
            let p = wq.add(j * 32);
            let q4a = vld1q_u8(p);
            let q4b = vld1q_u8(p.add(16));
            let lo_a = vreinterpretq_s8_u8(vandq_u8(q4a, m0f));
            let lo_b = vreinterpretq_s8_u8(vandq_u8(q4b, m0f));
            let hi_a = vreinterpretq_s8_u8(vshrq_n_u8(q4a, 4));
            let hi_b = vreinterpretq_s8_u8(vshrq_n_u8(q4b, 4));
            let ya0 = vld1q_s8(yq.add(j * 64));
            let ya1 = vld1q_s8(yq.add(j * 64 + 16));
            let yb0 = vld1q_s8(yq.add(j * 64 + 32));
            let yb1 = vld1q_s8(yq.add(j * 64 + 48));
            let s_lo = sdot(sdot(zero, lo_a, ya0), lo_b, ya1);
            let s_hi = sdot(sdot(zero, hi_a, yb0), hi_b, yb1);
            acc = vmlaq_n_s32(acc, s_lo, sc[2 * j]);
            acc = vmlaq_n_s32(acc, s_hi, sc[2 * j + 1]);
        }
        let bs0 = vld1q_s16((*y).bsums.as_ptr());
        let bs1 = vld1q_s16((*y).bsums.as_ptr().add(8));
        let sums8 = vpaddq_s16(bs0, bs1);
        let prod = vaddq_s32(
            vmull_s16(vget_low_s16(sums8), vget_low_s16(mnv)),
            vmull_s16(vget_high_s16(sums8), vget_high_s16(mnv)),
        );
        (acc, vaddvq_s32(prod))
    }

    let row_bytes = bpr * 144;
    let r_end = r1.min(n);
    for tt in t0..t1 {
        let tcur = tt * 4;
        let tvalid = m.saturating_sub(tcur).min(4);
        if tvalid == 0 {
            break;
        }
        let yp = [
            xq.add(tcur * bpr),
            xq.add((tcur + 1) * bpr),
            xq.add((tcur + 2) * bpr),
            xq.add((tcur + 3) * bpr),
        ];
        let mut r = r0;
        while r < r_end {
            let rows_here = (r_end - r).min(4);
            let mut acc = [[0f32; 4]; 4];
            for b in 0..bpr {
                let mut wq = [std::ptr::null::<u8>(); 4];
                let mut dw = [0f32; 4];
                let mut dmin = [0f32; 4];
                let mut scs = [[0i32; 8]; 4];
                let mut mnvs = [vdupq_n_s16(0); 4];
                for i in 0..rows_here {
                    let p = w.add((r + i) * row_bytes + b * 144);
                    dw[i] = f16_to_f32(u16::from_le_bytes([*p, *p.add(1)]));
                    dmin[i] = f16_to_f32(u16::from_le_bytes([*p.add(2), *p.add(3)]));
                    let (sc, mn) = unpack_scales(p.add(4));
                    scs[i] = sc;
                    mnvs[i] = vld1q_s16(mn.as_ptr());
                    wq[i] = p.add(16);
                }
                for t in 0..4 {
                    let y = yp[t].add(b);
                    let dy = (*y).d;
                    for i in 0..rows_here {
                        let (av, min_sum) = block_dot(wq[i], &scs[i], mnvs[i], y);
                        let sumi = vaddvq_s32(av);
                        acc[t][i] += dy * (dw[i] * sumi as f32 - dmin[i] * min_sum as f32);
                    }
                }
            }
            for (t, row) in acc.iter().enumerate().take(tvalid) {
                for (i, &v0) in row.iter().enumerate().take(rows_here) {
                    let mut v = v0;
                    if !bias.is_null() {
                        v += *bias.add(r + i);
                    }
                    *out.add((tcur + t) * n + r + i) = v;
                }
            }
            r += 4;
        }
    }
}

/// NEON `sdot` Q6_K kernel: 4 tokens × 4 output rows, Q8_K activations.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_task_q6k(
    w: *const u8,
    bpr: usize,
    xq: *const Q8KBlock,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    m: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut out = acc;
        asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        out
    }

    /// One Q6_K block (256 weights) × Q8_K block: scaled dot vector + min term.
    #[inline(always)]
    unsafe fn block_dot(w: *const u8, y: *const Q8KBlock) -> (int32x4_t, i32) {
        let zero = vdupq_n_s32(0);
        let m4b = vdupq_n_u8(0x0F);
        let m3 = vdupq_n_u8(3);
        let mut acc = zero;
        let ql = w;
        let qh = w.add(128);
        let scales = w.add(192) as *const i8;
        let mut q8p = (*y).qs.as_ptr();
        for half in 0..2usize {
            let qha = vld1q_u8(qh.add(half * 32));
            let qhb = vld1q_u8(qh.add(half * 32 + 16));
            let qla = vld1q_u8(ql.add(half * 64));
            let qlb = vld1q_u8(ql.add(half * 64 + 16));
            let qlc = vld1q_u8(ql.add(half * 64 + 32));
            let qld = vld1q_u8(ql.add(half * 64 + 48));
            let sbase = scales.add(half * 8);
            // Elements 0..64: low nibbles of ql, high bits from qh (bits 0..4).
            let q6_0 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(qla, m4b),
                vshlq_n_u8(vandq_u8(m3, qha), 4),
            ));
            let q6_1 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(qlb, m4b),
                vshlq_n_u8(vandq_u8(m3, qhb), 4),
            ));
            let q6_2 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(qlc, m4b),
                vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qha, 2)), 4),
            ));
            let q6_3 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(qld, m4b),
                vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qhb, 2)), 4),
            ));
            acc = vmlaq_n_s32(acc, sdot(zero, q6_0, vld1q_s8(q8p)), *sbase as i32);
            acc = vmlaq_n_s32(
                acc,
                sdot(zero, q6_1, vld1q_s8(q8p.add(16))),
                *sbase.add(1) as i32,
            );
            acc = vmlaq_n_s32(
                acc,
                sdot(zero, q6_2, vld1q_s8(q8p.add(32))),
                *sbase.add(2) as i32,
            );
            acc = vmlaq_n_s32(
                acc,
                sdot(zero, q6_3, vld1q_s8(q8p.add(48))),
                *sbase.add(3) as i32,
            );
            q8p = q8p.add(64);
            // Elements 64..128: high nibbles of ql, high bits from qh (bits 4..8).
            let q6_0 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(qla, 4),
                vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qha, 4)), 4),
            ));
            let q6_1 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(qlb, 4),
                vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qhb, 4)), 4),
            ));
            let q6_2 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(qlc, 4),
                vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qha, 6)), 4),
            ));
            let q6_3 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(qld, 4),
                vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qhb, 6)), 4),
            ));
            acc = vmlaq_n_s32(acc, sdot(zero, q6_0, vld1q_s8(q8p)), *sbase.add(4) as i32);
            acc = vmlaq_n_s32(
                acc,
                sdot(zero, q6_1, vld1q_s8(q8p.add(16))),
                *sbase.add(5) as i32,
            );
            acc = vmlaq_n_s32(
                acc,
                sdot(zero, q6_2, vld1q_s8(q8p.add(32))),
                *sbase.add(6) as i32,
            );
            acc = vmlaq_n_s32(
                acc,
                sdot(zero, q6_3, vld1q_s8(q8p.add(48))),
                *sbase.add(7) as i32,
            );
            q8p = q8p.add(64);
        }
        // Min term: Σ_k bsums[k] * scales[k].
        let bs = vld1q_s16_x2((*y).bsums.as_ptr());
        let scv = vld1q_s8(scales);
        let sc_lo = vmovl_s8(vget_low_s8(scv));
        let sc_hi = vmovl_s8(vget_high_s8(scv));
        let prod = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(bs.0), vget_low_s16(sc_lo)),
                vmull_s16(vget_high_s16(bs.0), vget_high_s16(sc_lo)),
            ),
            vaddq_s32(
                vmull_s16(vget_low_s16(bs.1), vget_low_s16(sc_hi)),
                vmull_s16(vget_high_s16(bs.1), vget_high_s16(sc_hi)),
            ),
        );
        (acc, vaddvq_s32(prod))
    }

    let row_bytes = bpr * 210;
    let r_end = r1.min(n);
    for tt in t0..t1 {
        let tcur = tt * 4;
        let tvalid = m.saturating_sub(tcur).min(4);
        if tvalid == 0 {
            break;
        }
        let yp = [
            xq.add(tcur * bpr),
            xq.add((tcur + 1) * bpr),
            xq.add((tcur + 2) * bpr),
            xq.add((tcur + 3) * bpr),
        ];
        let mut r = r0;
        while r < r_end {
            let rows_here = (r_end - r).min(4);
            let mut acc = [[0f32; 4]; 4];
            for b in 0..bpr {
                let mut wp = [std::ptr::null::<u8>(); 4];
                let mut dw = [0f32; 4];
                for i in 0..rows_here {
                    let p = w.add((r + i) * row_bytes + b * 210);
                    dw[i] = f16_to_f32(u16::from_le_bytes([*p.add(208), *p.add(209)]));
                    wp[i] = p;
                }
                for t in 0..4 {
                    let y = yp[t].add(b);
                    let dy = (*y).d;
                    for i in 0..rows_here {
                        let (av, min_term) = block_dot(wp[i], y);
                        let sumi = vaddvq_s32(av);
                        acc[t][i] += dy * dw[i] * (sumi - 32 * min_term) as f32;
                    }
                }
            }
            for (t, row) in acc.iter().enumerate().take(tvalid) {
                for (i, &v0) in row.iter().enumerate().take(rows_here) {
                    let mut v = v0;
                    if !bias.is_null() {
                        v += *bias.add(r + i);
                    }
                    *out.add((tcur + t) * n + r + i) = v;
                }
            }
            r += 4;
        }
    }
}

/// NEON `sdot` Q5_0 kernel: 4 tokens × 4 output rows, Q8_0 activations.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_task_q5_0(
    w: *const u8,
    row_bytes: usize,
    xq: *const i8,
    xd: *const f32,
    bias: *const f32,
    out: *mut f32,
    n: usize,
    k: usize,
    m: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    use std::arch::aarch64::*;
    use std::arch::asm;

    #[inline(always)]
    unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut out = acc;
        asm!(
            "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
            out = inout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        out
    }

    let kb = k / 32;
    let zero = vdupq_n_s32(0);
    let m0f = vdupq_n_u8(0x0F);
    let m10 = vdupq_n_u8(0x10);
    let bits = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
    let c16 = vdupq_n_u8(16);
    let r_end = r1.min(n);
    for tt in t0..t1 {
        let tcur = tt * 4;
        let tvalid = m.saturating_sub(tcur).min(4);
        if tvalid == 0 {
            break;
        }
        let xp = [
            xq.add(tcur * k),
            xq.add((tcur + 1) * k),
            xq.add((tcur + 2) * k),
            xq.add((tcur + 3) * k),
        ];
        let dp = [
            xd.add(tcur * kb),
            xd.add((tcur + 1) * kb),
            xd.add((tcur + 2) * kb),
            xd.add((tcur + 3) * kb),
        ];
        let mut r = r0;
        while r < r_end {
            let rows_here = (r_end - r).min(4);
            let mut acc = [[0f32; 4]; 4];
            for b in 0..kb {
                let mut wv = [(vdupq_n_s8(0), vdupq_n_s8(0)); 4];
                let mut dw = [0f32; 4];
                for i in 0..rows_here {
                    let p = w.add((r + i) * row_bytes + b * 22);
                    dw[i] = f16_to_f32(u16::from_le_bytes([*p, *p.add(1)]));
                    let qh = (*p.add(2) as u32)
                        | ((*p.add(3) as u32) << 8)
                        | ((*p.add(4) as u32) << 16)
                        | ((*p.add(5) as u32) << 24);
                    let b0 = vandq_u8(vtstq_u8(vdupq_n_u8(qh as u8), bits), m10);
                    let b1 = vandq_u8(vtstq_u8(vdupq_n_u8((qh >> 8) as u8), bits), m10);
                    let hb_lo = vextq_u8(b0, b1, 8);
                    let b2 = vandq_u8(vtstq_u8(vdupq_n_u8((qh >> 16) as u8), bits), m10);
                    let b3 = vandq_u8(vtstq_u8(vdupq_n_u8((qh >> 24) as u8), bits), m10);
                    let hb_hi = vextq_u8(b2, b3, 8);
                    let qsv = vld1q_u8(p.add(6));
                    let qlo =
                        vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(vandq_u8(qsv, m0f), hb_lo), c16));
                    let qhi =
                        vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(vshrq_n_u8(qsv, 4), hb_hi), c16));
                    wv[i] = (qlo, qhi);
                }
                for t in 0..4 {
                    let x0 = vld1q_s8(xp[t].add(b * 32));
                    let x1 = vld1q_s8(xp[t].add(b * 32 + 16));
                    let dx = *dp[t].add(b);
                    for i in 0..rows_here {
                        let s = sdot(zero, wv[i].0, x0);
                        let s = sdot(s, wv[i].1, x1);
                        acc[t][i] += vaddvq_s32(s) as f32 * (dx * dw[i]);
                    }
                }
            }
            for (t, row) in acc.iter().enumerate().take(tvalid) {
                for (i, &v0) in row.iter().enumerate().take(rows_here) {
                    let mut v = v0;
                    if !bias.is_null() {
                        v += *bias.add(r + i);
                    }
                    *out.add((tcur + t) * n + r + i) = v;
                }
            }
            r += 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    /// Q8_0 quantization in this module matches candle's own `QTensor::quantize`
    /// closely enough that GEMM outputs correlate ~1.0 with `QMatMul`.
    #[test]
    fn q8_gemm_matches_candle_qmatmul() {
        use candle_core::quantized::QMatMul;
        use candle_core::Module;

        let (n, k, m) = (64usize, 96usize, 8usize);
        let mut s = 7u32;
        let mut rnd = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / 16777216.0 - 0.5
        };
        let w: Vec<f32> = (0..n * k).map(|_| rnd() * 0.04).collect();
        let x: Vec<f32> = (0..m * k).map(|_| rnd() * 2.0).collect();
        let bias: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let wt = Tensor::from_vec(w.clone(), (n, k), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&wt, GgmlDType::Q8_0).unwrap();
        let mat = Q8Mat::from_qtensor(&qt).unwrap();
        let mut out = vec![0f32; m * n];
        mat.gemm(&x, m, Some(&bias), &mut out);
        let qmm = QMatMul::from_arc(std::sync::Arc::new(qt)).unwrap();
        let xt = Tensor::from_vec(x.clone(), (m, k), &Device::Cpu).unwrap();
        let reference = qmm.forward(&xt).unwrap().to_vec2::<f32>().unwrap();
        let mut dot = 0f64;
        let mut na = 0f64;
        let mut nb = 0f64;
        for t in 0..m {
            for j in 0..n {
                let a = out[t * n + j] as f64;
                let b = reference[t][j] as f64 + bias[j] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.9999, "cosine similarity {cos} too low");
    }

    fn cosine_vs_qmatmul(
        qt: QTensor,
        bias: &[f32],
        x: &[f32],
        m: usize,
        k: usize,
        n: usize,
        out: &[f32],
    ) -> f64 {
        use candle_core::quantized::QMatMul;
        use candle_core::Module;
        let qmm = QMatMul::from_arc(std::sync::Arc::new(qt)).unwrap();
        let xt = Tensor::from_vec(x.to_vec(), (m, k), &Device::Cpu).unwrap();
        let reference = qmm.forward(&xt).unwrap().to_vec2::<f32>().unwrap();
        let mut dot = 0f64;
        let mut na = 0f64;
        let mut nb = 0f64;
        for t in 0..m {
            for j in 0..n {
                let a = out[t * n + j] as f64;
                let b = reference[t][j] as f64 + bias[j] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn rnd_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut rnd = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / 16777216.0 - 0.5
        };
        (0..len).map(|_| rnd() * scale).collect()
    }

    #[test]
    fn q4k_gemm_matches_candle_qmatmul() {
        let (n, k, m) = (64usize, 256usize, 8usize);
        let w = rnd_vec(n * k, 7, 0.04);
        let x = rnd_vec(m * k, 11, 2.0);
        let bias = rnd_vec(n, 13, 1.0);
        let wt = Tensor::from_vec(w, (n, k), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&wt, GgmlDType::Q4K).unwrap();
        let mat = Q4KMat::from_qtensor(&qt).unwrap();
        let mut out = vec![0f32; m * n];
        mat.gemm(&x, m, Some(&bias), &mut out);
        let cos = cosine_vs_qmatmul(qt, &bias, &x, m, k, n, &out);
        assert!(cos > 0.9999, "Q4_K cosine similarity {cos} too low");
        // Multi-block rows (k = 512) and a token count that is not a multiple of 4.
        let (n2, k2, m2) = (24usize, 512usize, 5usize);
        let w2 = rnd_vec(n2 * k2, 17, 0.04);
        let x2 = rnd_vec(m2 * k2, 19, 2.0);
        let bias2 = rnd_vec(n2, 23, 1.0);
        let wt2 = Tensor::from_vec(w2, (n2, k2), &Device::Cpu).unwrap();
        let qt2 = QTensor::quantize(&wt2, GgmlDType::Q4K).unwrap();
        let mat2 = Q4KMat::from_qtensor(&qt2).unwrap();
        let mut out2 = vec![0f32; m2 * n2];
        mat2.gemm(&x2, m2, Some(&bias2), &mut out2);
        let cos2 = cosine_vs_qmatmul(qt2, &bias2, &x2, m2, k2, n2, &out2);
        assert!(
            cos2 > 0.9999,
            "Q4_K (2 blocks, 5 tokens) cosine similarity {cos2} too low"
        );
    }

    #[test]
    fn q6k_gemm_matches_candle_qmatmul() {
        let (n, k, m) = (32usize, 512usize, 9usize);
        let w = rnd_vec(n * k, 31, 0.04);
        let x = rnd_vec(m * k, 37, 2.0);
        let bias = rnd_vec(n, 41, 1.0);
        let wt = Tensor::from_vec(w, (n, k), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&wt, GgmlDType::Q6K).unwrap();
        let mat = Q6KMat::from_qtensor(&qt).unwrap();
        let mut out = vec![0f32; m * n];
        mat.gemm(&x, m, Some(&bias), &mut out);
        let cos = cosine_vs_qmatmul(qt, &bias, &x, m, k, n, &out);
        assert!(cos > 0.9999, "Q6_K cosine similarity {cos} too low");
    }

    /// `dotprod` is an aarch64-only CPU feature; keep bench output portable.
    fn dotprod_supported() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("dotprod")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    }

    #[test]
    fn q5_0_gemm_matches_candle_qmatmul() {
        let (n, k, m) = (48usize, 128usize, 7usize);
        let w = rnd_vec(n * k, 43, 0.04);
        let x = rnd_vec(m * k, 47, 2.0);
        let bias = rnd_vec(n, 53, 1.0);
        let wt = Tensor::from_vec(w, (n, k), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&wt, GgmlDType::Q5_0).unwrap();
        let mat = Q5_0Mat::from_qtensor(&qt).unwrap();
        let mut out = vec![0f32; m * n];
        mat.gemm(&x, m, Some(&bias), &mut out);
        let cos = cosine_vs_qmatmul(qt, &bias, &x, m, k, n, &out);
        assert!(cos > 0.9999, "Q5_0 cosine similarity {cos} too low");
    }

    /// Per-format throughput on a real model tensor. `FASTSEARCH_BENCH_GGUF`
    /// overrides the model file (default: edge model in the cache).
    /// `cargo test --release --features rerank -- --ignored --nocapture bench_quant_layers`
    #[test]
    #[ignore]
    fn bench_quant_layers() {
        use candle_core::quantized::gguf_file;
        let path = std::env::var("FASTSEARCH_BENCH_GGUF")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| {
                crate::rerank::models_dir().join("ru-reranker-edge-150m/model.gguf")
            });
        let mut reader = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let content = gguf_file::Content::read(&mut reader).unwrap();
        println!("{} dotprod={}", path.display(), dotprod_supported());
        for name in [
            "blk.5.attn_qkv.weight",
            "blk.5.attn_output.weight",
            "blk.5.ffn_up.weight",
            "blk.5.ffn_down.weight",
        ] {
            let qt = content.tensor(&mut reader, name, &Device::Cpu).unwrap();
            let dtype = qt.dtype();
            let (rows, cols) = {
                let d = qt.shape().dims().to_vec();
                (d[0], d[1])
            };
            println!("{name} [{rows} x {cols}] {dtype:?}");
            macro_rules! bench {
                ($mat:expr) => {{
                    let mat = $mat;
                    for m in [4usize, 64, 780, 1643] {
                        let x: Vec<f32> = (0..m * mat.cols)
                            .map(|i| ((i % 97) as f32 - 48.0) * 0.02)
                            .collect();
                        let mut out = vec![0f32; m * mat.rows];
                        mat.gemm(&x, m, None, &mut out);
                        let mut best = f64::MAX;
                        for _ in 0..5 {
                            let t0 = std::time::Instant::now();
                            mat.gemm(&x, m, None, &mut out);
                            best = best.min(t0.elapsed().as_secs_f64());
                        }
                        let gmac = (m * mat.rows * mat.cols) as f64 / best / 1e9;
                        println!("  m={m:5} {:.2} ms {:.1} GMAC/s", best * 1e3, gmac);
                    }
                }};
            }
            match dtype {
                GgmlDType::Q8_0 => bench!(Q8Mat::from_qtensor(&qt).unwrap()),
                GgmlDType::Q4K => bench!(Q4KMat::from_qtensor(&qt).unwrap()),
                GgmlDType::Q6K => bench!(Q6KMat::from_qtensor(&qt).unwrap()),
                GgmlDType::Q5_0 => bench!(Q5_0Mat::from_qtensor(&qt).unwrap()),
                other => println!("  (no native kernel for {other:?})"),
            }
        }
    }

    /// Manual benchmark against a real model tensor:
    /// `cargo test --release --features rerank -- --ignored --nocapture bench_real_layer`
    #[test]
    #[ignore]
    fn bench_real_layer() {
        use candle_core::quantized::gguf_file;
        let path = crate::rerank::models_dir().join("ru-reranker-edge-150m/model.gguf");
        let mut reader = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let content = gguf_file::Content::read(&mut reader).unwrap();
        let qt = content
            .tensor(&mut reader, "blk.5.attn_qkv.weight", &Device::Cpu)
            .unwrap();
        let mat = Q8Mat::from_qtensor(&qt).unwrap();
        println!(
            "shape [{} x {}] fast={}",
            mat.rows,
            mat.cols,
            dotprod_supported()
        );
        for m in [4usize, 64, 780, 1643] {
            let x: Vec<f32> = (0..m * mat.cols)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.02)
                .collect();
            let mut out = vec![0f32; m * mat.rows];
            mat.gemm(&x, m, None, &mut out);
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                mat.gemm(&x, m, None, &mut out);
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let gmac = (m * mat.rows * mat.cols) as f64 / best / 1e9;
            println!("m={m:5} {:.2} ms {:.1} GMAC/s", best * 1e3, gmac);
        }
    }

    #[test]
    fn f16_roundtrip_known_values() {
        for (bits, want) in [
            (0x3c00u16, 1.0f32),
            (0xc000, -2.0),
            (0x0000, 0.0),
            (0x3800, 0.5),
            (0x7bff, 65504.0),
        ] {
            assert!(
                (f16_to_f32(bits) - want).abs() < 1e-6,
                "bits {bits:#x} → {}",
                f16_to_f32(bits)
            );
        }
        // subnormal: smallest positive half = 2^-24
        assert!((f16_to_f32(0x0001) - 5.9604645e-8).abs() < 1e-12);
    }
}
