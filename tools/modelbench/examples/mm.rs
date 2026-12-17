//! Microbenchmark: candle/mistralrs-quant GGUF linear layer throughput.
//!
//! `cargo run --release --example mm`

use std::sync::Arc;
use std::time::Instant;

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};

fn main() -> anyhow::Result<()> {
    let dev = Device::Cpu;
    let (n_in, n_out) = (768usize, 2304usize);
    // Deterministic pseudo-random weights.
    let mut w = vec![0f32; n_in * n_out];
    let mut s = 12345u32;
    for v in w.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = ((s >> 8) as f32 / 16777216.0 - 0.5) * 0.02;
    }
    let w_t = Tensor::from_vec(w, (n_out, n_in), &dev)?;

    for dtype in [GgmlDType::Q8_0, GgmlDType::Q4K, GgmlDType::F32] {
        let layer = if dtype == GgmlDType::F32 {
            QMatMul::Tensor(w_t.clone())
        } else {
            let qt = QTensor::quantize(&w_t, dtype)?;
            QMatMul::from_arc(Arc::new(qt))?
        };
        for m in [1usize, 8, 64, 491] {
            let x = Tensor::from_vec(vec![0.01f32; m * n_in], (m, n_in), &dev)?;
            let _ = layer.forward(&x)?;
            let mut best = f64::MAX;
            let reps = if m == 491 { 5 } else { 30 };
            for _ in 0..reps {
                let t0 = Instant::now();
                let y = layer.forward(&x)?;
                std::hint::black_box(y);
                best = best.min(t0.elapsed().as_secs_f64());
            }
            let macs = (m * n_in * n_out) as f64;
            let gmacs = macs / best / 1e9;
            println!(
                "{dtype:?} m={m:4}  {:.2} ms  {gmacs:.2} GMAC/s ({:.1} GFLOPS)",
                best * 1e3,
                gmacs * 2.0
            );
        }
    }
    Ok(())
}
