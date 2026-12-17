//! Prototype: native Q8_0 GEMM (NEON sdot, 4x4 tiling) vs candle QMatMul.
//!
//! `cargo run --release --example q8mm`

use std::arch::aarch64::*;
use std::arch::asm;
use std::sync::Arc;
use std::time::Instant;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};
use rayon::prelude::*;

#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let f = if exp == 0 {
        if frac == 0 {
            0.0f32
        } else {
            // subnormal
            let mut m = frac as f32;
            let mut e = -14i32;
            while m < 1024.0 && m != 0.0 {
                m *= 2.0;
                e -= 1;
            }
            (m / 1024.0) * 2f32.powi(e + 1)
        }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
    };
    f
}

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

pub struct Q8Weights {
    data: Vec<u8>, // n rows × k/32 Q8_0 blocks (34 bytes each)
    n: usize,
    k: usize,
}

impl Q8Weights {
    fn from_f32(w: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(k % 32, 0);
        let mut data = Vec::with_capacity(n * (k / 32) * 34);
        for row in 0..n {
            let src = &w[row * k..(row + 1) * k];
            for b in 0..k / 32 {
                let blk = &src[b * 32..b * 32 + 32];
                let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
                let d = amax / 127.0;
                let id = if d == 0.0 { 0.0 } else { 1.0 / d };
                data.extend_from_slice(&half_from_f32(d).to_le_bytes());
                for &v in blk {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    data.push(q as u8);
                }
            }
        }
        Self { data, n, k }
    }

    fn gemm(&self, x: &[f32], m: usize, y: &mut [f32]) {
        let k = self.k;
        let n = self.n;
        let kb = k / 32;
        // Quantize activations: xq [m, k] i8, xd [m, kb] f32
        let mut xq = vec![0i8; m * k];
        let mut xd = vec![0f32; m * kb];
        for t in 0..m {
            for b in 0..kb {
                let blk = &x[t * k + b * 32..t * k + b * 32 + 32];
                let amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
                let d = amax / 127.0;
                let id = if d == 0.0 { 0.0 } else { 1.0 / d };
                xd[t * kb + b] = d;
                for j in 0..32 {
                    xq[t * k + b * 32 + j] = (blk[j] * id).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let row_bytes = kb * 34;
        let threads = rayon::current_num_threads().max(1);
        let token_tiles = m.div_ceil(4);
        let row_blocks = n.div_ceil(4);
        // Choose split so that there are enough tasks for all threads.
        let (t_chunks, r_chunks) = if token_tiles >= threads * 2 {
            (threads, 1)
        } else {
            let r = (threads * 2 / token_tiles.max(1)).max(1).min(row_blocks);
            (1, r)
        };
        let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
        for tc in 0..t_chunks {
            let t0 = tc * token_tiles / t_chunks;
            let t1 = (tc + 1) * token_tiles / t_chunks;
            if t0 >= t1 {
                continue;
            }
            for rc in 0..r_chunks {
                let r0 = rc * row_blocks / r_chunks;
                let r1 = (rc + 1) * row_blocks / r_chunks;
                if r0 >= r1 {
                    continue;
                }
                tasks.push((t0, t1, r0, r1));
            }
        }
        let yp = y.as_mut_ptr() as usize;
        let xqp = xq.as_ptr() as usize;
        let xdp = xd.as_ptr() as usize;
        let wp = self.data.as_ptr() as usize;
        unsafe {
            tasks.into_par_iter().for_each(|(t0, t1, r0, r1)| {
                gemm_task(wp, row_bytes, xqp, xdp, yp, n, k, kb, t0, t1, r0, r1);
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_task(
    wp: usize,
    row_bytes: usize,
    xqp: usize,
    xdp: usize,
    yp: usize,
    n: usize,
    k: usize,
    kb: usize,
    t0: usize,
    t1: usize,
    r0: usize,
    r1: usize,
) {
    let w = wp as *const u8;
    let xq = xqp as *const i8;
    let xd = xdp as *const f32;
    let y = yp as *mut f32;
    let zero = vdupq_n_s32(0);

    for tt in t0..t1 {
        let tm = (tt * 4).min(usize::MAX); // tile start token
        let tcount = 4.min(1_000_000); // placeholder, computed below
        let _ = tcount;
        // number of tokens in this tile: caller guarantees tiles of 4 except the last
        let tcur = tm; // first token index
                       // We compute 4 tokens; tokens beyond m are clamped to the last valid token (their output is discarded/duplicated).
                       // m is not passed; we detect via y bounds in caller by allocating y for padded rows.
        let mut r = r0;
        while r < r1 {
            let rows = (r1 - r).min(4);
            // 4 weight row pointers
            let mut wr = [std::ptr::null::<u8>(); 4];
            let mut dw = [0f32; 4];
            for i in 0..rows {
                wr[i] = w.add((r + i) * row_bytes);
            }
            // 16 scalar accumulators: acc[token][row]
            let mut acc = [[0f32; 4]; 4];
            // token pointers
            let mut xp = [std::ptr::null::<i8>(); 4];
            let mut dp = [std::ptr::null::<f32>(); 4];
            for i in 0..4 {
                let ti = tcur + i;
                xp[i] = xq.add(ti * k);
                dp[i] = xd.add(ti * kb);
            }
            for b in 0..kb {
                // load weights for `rows` rows
                let mut wv = [(vdupq_n_s8(0), vdupq_n_s8(0)); 4];
                for i in 0..rows {
                    let p = wr[i].add(b * 34);
                    dw[i] = f16_to_f32(u16::from_le_bytes([*p, *p.add(1)]));
                    let q = p.add(2) as *const i8;
                    wv[i] = (vld1q_s8(q), vld1q_s8(q.add(16)));
                }
                for t in 0..4 {
                    let x0 = vld1q_s8(xp[t].add(b * 32));
                    let x1 = vld1q_s8(xp[t].add(b * 32 + 16));
                    let dx = *dp[t].add(b);
                    for i in 0..rows {
                        let s = sdot(zero, x0, wv[i].0);
                        let s = sdot(s, x1, wv[i].1);
                        let sum = vaddvq_s32(s);
                        acc[t][i] += sum as f32 * (dx * dw[i]);
                    }
                }
            }
            for t in 0..4 {
                let ti = tcur + t;
                for i in 0..rows {
                    *y.add(ti * n + r + i) = acc[t][i];
                }
            }
            r += 4;
        }
    }
}

fn half_from_f32(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0 {
        return sign;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = frac | 0x80_0000;
        let shift = (-e + 13) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((e as u16) << 10) | ((frac >> 13) as u16)
}

fn main() -> anyhow::Result<()> {
    let dev = Device::Cpu;
    let (n_out, n_in) = (2304usize, 768usize);
    let mut w = vec![0f32; n_in * n_out];
    let mut s = 12345u32;
    for v in w.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = ((s >> 8) as f32 / 16777216.0 - 0.5) * 0.02;
    }
    let w_t = Tensor::from_vec(w.clone(), (n_out, n_in), &dev)?;
    let qt = QTensor::quantize(&w_t, GgmlDType::Q8_0)?;
    // sanity: Q8Weights::from_f32 vs candle Q8 data
    let cand = QMatMul::from_arc(Arc::new(qt))?;
    let qw = Q8Weights::from_f32(&w, n_out, n_in);

    for m in [1usize, 8, 64, 128, 780] {
        // pad m to multiple of 4 for the prototype
        let mpad = m.div_ceil(4) * 4;
        let mut x = vec![0f32; mpad * n_in];
        let mut s = 777u32;
        for v in x.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((s >> 8) as f32 / 16777216.0 - 0.5) * 2.0;
        }
        let mut y = vec![0f32; mpad * n_out];
        qw.gemm(&x, mpad, &mut y);
        // reference from candle
        let xt = Tensor::from_vec(x[..m * n_in].to_vec(), (m, n_in), &dev)?;
        let yc = cand.forward(&xt)?.to_vec2::<f32>()?;
        let mut max_diff = 0f32;
        let mut dot_ref = 0f64;
        let mut dot_our = 0f64;
        let mut norm_ref = 0f64;
        for t in 0..m.min(4) {
            for j in 0..n_out.min(64) {
                let a = yc[t][j];
                let b = y[t * n_out + j];
                max_diff = max_diff.max((a - b).abs());
                dot_ref += (a as f64) * (a as f64);
                dot_our += (b as f64) * (b as f64);
                norm_ref += (a as f64) * (b as f64);
            }
        }
        let cos = norm_ref / (dot_ref.sqrt() * dot_our.sqrt() + 1e-12);
        // timing
        let reps = if m >= 128 { 5 } else { 40 };
        let mut best = f64::MAX;
        let mut best_c = f64::MAX;
        for _ in 0..reps {
            let t0 = Instant::now();
            qw.gemm(&x, mpad, &mut y);
            best = best.min(t0.elapsed().as_secs_f64());
        }
        let xt = Tensor::from_vec(x[..m * n_in].to_vec(), (m, n_in), &dev)?;
        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = cand.forward(&xt)?;
            best_c = best_c.min(t0.elapsed().as_secs_f64());
        }
        let macs = (m * n_in * n_out) as f64;
        println!(
            "m={m:4}  ours {:.2} ms ({:.1} GMAC/s)  candle {:.2} ms ({:.1} GMAC/s)  maxdiff {:.4} cos {:.6}",
            best * 1e3,
            macs / best / 1e9,
            best_c * 1e3,
            macs / best_c / 1e9,
            max_diff,
            cos
        );
    }
    Ok(())
}
