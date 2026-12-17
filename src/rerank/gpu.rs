//! Universal GPU inference backend for the ModernBERT cross-encoder family
//! (Cargo feature `vulkan`).
//!
//! One wgpu compute codebase runs everywhere:
//!
//!   * **Vulkan** — Linux, Windows, Android, and macOS when MoltenVK is
//!     installed;
//!   * **Metal** — macOS natively (Apple Silicon / AMD);
//!   * **DX12** — Windows fallback.
//!
//! Adapter preference is Vulkan → Metal → DX12 (hardware devices only); if no
//! GPU is available, or the model needs something the device lacks, `new`
//! returns `Err` and the caller keeps the CPU path. Weights are dequantized
//! from the same GGUF Q8_0 file the CPU engine uses and uploaded once as f32
//! storage buffers; every forward pass is a single command-buffer submission
//! of ~250 small compute dispatches (parameter blocks live in 256-byte slots
//! of one buffer, addressed with dynamic offsets).
//!
//! Numerics mirror the CPU kernels (`ops.rs` / `ModernModel::forward`):
//! two-pass LayerNorm, rotate-half RoPE, non-causal attention with the same
//! sliding-window mask, erf-GELU (A&S 7.1.26 approximation, |ε| ≤ 1.5e-7).

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::gguf_file;
use candle_core::Device;

const SHADER: &str = include_str!("shaders/modern.wgsl");

/// Rows (batch × padded length) a single submission can carry; the caller
/// chunks longer documents into multiple submissions.
pub const CAP_ROWS: usize = 2048;
/// Maximum padded sequence length (the engine truncates pairs to 512).
pub const CAP_T: usize = 512;
/// Parameter slots per submission (2 + 11 per layer + 6 head); 512 is ample.
const PARAM_SLOTS: usize = 512;
const SLOT_U32: usize = 64; // 256 bytes per slot
const SLOT_BYTES: u64 = (SLOT_U32 * 4) as u64;
const WINDOW_GLOBAL: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// GGUF reader (local copy of the engine's, dequantizing to f32)
// ---------------------------------------------------------------------------

struct GgufRead {
    content: gguf_file::Content,
    reader: BufReader<File>,
}

impl GgufRead {
    fn open(path: &Path) -> Result<Self> {
        let mut reader =
            BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
        let content = gguf_file::Content::read(&mut reader).context("parse GGUF")?;
        Ok(Self { content, reader })
    }

    fn has(&self, name: &str) -> bool {
        self.content.tensor_infos.contains_key(name)
    }

    fn f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let qt = self
            .content
            .tensor(&mut self.reader, name, &Device::Cpu)
            .with_context(|| format!("tensor {name}"))?;
        let t = qt.dequantize(&Device::Cpu).context("dequantize")?;
        Ok(t.flatten_all()?.to_vec1::<f32>()?)
    }
}

// ---------------------------------------------------------------------------
// Parameter slot packer
// ---------------------------------------------------------------------------

struct ParamPacker {
    buf: Vec<u32>,
    next: usize,
}

impl ParamPacker {
    fn new() -> Self {
        Self {
            buf: vec![0u32; PARAM_SLOTS * SLOT_U32],
            next: 0,
        }
    }

    /// Store one 4×u32 parameter block; returns its byte offset for the
    /// dynamic bind-group offset.
    fn push(&mut self, v: [u32; 4]) -> u32 {
        let slot = self.next;
        assert!(slot < PARAM_SLOTS, "param slot overflow");
        self.next += 1;
        let base = slot * SLOT_U32;
        self.buf[base..base + 4].copy_from_slice(&v);
        (slot * SLOT_U32 * 4) as u32
    }

    fn push8(&mut self, v: [u32; 8]) -> u32 {
        let slot = self.next;
        assert!(slot + 1 < PARAM_SLOTS, "param slot overflow");
        self.next += 2;
        let base = slot * SLOT_U32;
        self.buf[base..base + 8].copy_from_slice(&v);
        (slot * SLOT_U32 * 4) as u32
    }
}

// ---------------------------------------------------------------------------
// RoPE tables (identical to ops::rope_tables)
// ---------------------------------------------------------------------------

fn rope_tables(t: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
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

// ---------------------------------------------------------------------------
// Bind-group structures
// ---------------------------------------------------------------------------

struct LayerBgs {
    /// `None` on layer 0 when the checkpoint has no pre-attention norm.
    ln_attn: Option<wgpu::BindGroup>,
    gemm_qkv: wgpu::BindGroup,
    gemm_o: wgpu::BindGroup,
    add_o: wgpu::BindGroup,
    ln_ffn: wgpu::BindGroup,
    gemm_up: wgpu::BindGroup,
    gemm_down: wgpu::BindGroup,
    add_d: wgpu::BindGroup,
}

struct Bgs {
    embed: wgpu::BindGroup,
    ln_emb: wgpu::BindGroup,
    rope_g: wgpu::BindGroup,
    rope_l: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    geglu: wgpu::BindGroup,
    ln_out: wgpu::BindGroup,
    pool: wgpu::BindGroup,
    gemm_dense: wgpu::BindGroup,
    gelu: wgpu::BindGroup,
    ln_cls: wgpu::BindGroup,
    linear: wgpu::BindGroup,
    layers: Vec<LayerBgs>,
}

struct Pipes {
    embed: wgpu::ComputePipeline,
    ln: wgpu::ComputePipeline,
    gemm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    attn: wgpu::ComputePipeline,
    geglu: wgpu::ComputePipeline,
    gelu: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    pool: wgpu::ComputePipeline,
    linear: wgpu::ComputePipeline,
}

// ---------------------------------------------------------------------------
// GpuEngine
// ---------------------------------------------------------------------------

/// Loaded GPU cross-encoder (ModernBERT family only).
///
/// The weight and activation buffers are owned here although Rust code never
/// reads most of them again: wgpu 31 bind groups track buffers by id and do
/// not keep the bound buffers alive.
#[allow(dead_code)]
pub struct GpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: String,
    // Model geometry
    hidden: usize,
    heads: usize,
    head_dim: usize,
    ffn: usize,
    n_layers: usize,
    window: usize,
    eps: f32,
    theta_global: f64,
    theta_local: f64,
    pooling_mean: bool,
    global: Vec<bool>,
    // Weights: 2-D matrices are int4 (packed nibbles + per-32 scales), 1-D
    // norms/biases/head vector stay f32.
    w_emb: Q4Weight,
    w_emb_norm: wgpu::Buffer,
    w_out_norm: wgpu::Buffer,
    w_cls_dense: Q4Weight,
    w_cls_norm: wgpu::Buffer,
    w_cls_out: wgpu::Buffer,
    w_cls_out_b: wgpu::Buffer,
    w_layers: Vec<LayerWeights>,
    // Activations / I/O
    a_ids: wgpu::Buffer,
    a_lens: wgpu::Buffer,
    a_x: wgpu::Buffer,
    a_emb: wgpu::Buffer,
    a_pre: wgpu::Buffer,
    a_pre2: wgpu::Buffer,
    a_qkv: wgpu::Buffer,
    a_attn_o: wgpu::Buffer,
    a_o: wgpu::Buffer,
    a_up: wgpu::Buffer,
    a_gated: wgpu::Buffer,
    a_d: wgpu::Buffer,
    a_pooled: wgpu::Buffer,
    a_dense: wgpu::Buffer,
    a_normed: wgpu::Buffer,
    a_logits: wgpu::Buffer,
    a_staging: wgpu::Buffer,
    a_cos_g: wgpu::Buffer,
    a_sin_g: wgpu::Buffer,
    a_cos_l: wgpu::Buffer,
    a_sin_l: wgpu::Buffer,
    a_params: wgpu::Buffer,
    pipes: Pipes,
    bgs: Bgs,
    /// Cleared on the first failed submission: the caller then stays on CPU.
    active: AtomicBool,
}

/// One int4 weight matrix on the GPU: `q` holds 8 packed signed nibbles
/// (q + 8, so 0..15) per `u32` in row-major order, `s` one f32 scale per
/// 32 consecutive weights of a row (`w = (nibble - 8) * s`). Equivalent to a
/// 5-bit weight: 6× smaller than the f32 copy and ~5× less memory traffic in
/// the GEMM load phase.
struct Q4Weight {
    q: wgpu::Buffer,
    s: wgpu::Buffer,
}

struct LayerWeights {
    an: Option<wgpu::Buffer>,
    qkv: Q4Weight,
    o: Q4Weight,
    ffn_norm: wgpu::Buffer,
    up: Q4Weight,
    down: Q4Weight,
}

impl GpuEngine {
    /// Backend description for logs/tool output.
    pub fn info(&self) -> &str {
        &self.info
    }

    /// Load weights from the model's GGUF, initialise the GPU and build all
    /// pipelines/bind groups. Errors when no suitable GPU exists — the caller
    /// then keeps the CPU path.
    pub fn new(gguf_path: &Path, cfg: &serde_json::Value) -> Result<Self> {
        let hidden = cfg["hidden_size"].as_u64().context("hidden_size")? as usize;
        let n_layers = cfg["num_hidden_layers"]
            .as_u64()
            .context("num_hidden_layers")? as usize;
        let heads = cfg["num_attention_heads"]
            .as_u64()
            .context("num_attention_heads")? as usize;
        let ffn = cfg["intermediate_size"]
            .as_u64()
            .context("intermediate_size")? as usize;
        let eps = cfg["norm_eps"].as_f64().unwrap_or(1e-5) as f32;
        let local_attention = cfg["local_attention"].as_u64().unwrap_or(256) as usize;
        let global_every = cfg["global_attn_every_n_layers"].as_u64().unwrap_or(3) as usize;
        let layer_types: Vec<String> = cfg["layer_types"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let theta_global = cfg["global_rope_theta"]
            .as_f64()
            .or_else(|| cfg["rope_parameters"]["full_attention"]["rope_theta"].as_f64())
            .unwrap_or(160000.0);
        let theta_local = cfg["local_rope_theta"]
            .as_f64()
            .or_else(|| cfg["rope_parameters"]["sliding_attention"]["rope_theta"].as_f64())
            .unwrap_or(10000.0);
        let pooling = cfg["classifier_pooling"].as_str().unwrap_or("cls");
        let pooling_mean = match pooling {
            "cls" => false,
            "mean" => true,
            other => bail!("unsupported classifier_pooling {other:?} on GPU"),
        };
        if !hidden.is_multiple_of(heads) {
            bail!("hidden_size {hidden} not divisible by heads {heads}");
        }
        let head_dim = hidden / heads;
        if head_dim > 64 {
            bail!("GPU attention kernel supports head_dim <= 64, got {head_dim}");
        }
        let window = (local_attention / 2).max(1);
        let global: Vec<bool> = (0..n_layers)
            .map(|i| match layer_types.get(i) {
                Some(t) => t == "full_attention",
                None => global_every > 0 && i % global_every == 0,
            })
            .collect();

        // ---- device ----
        let (device, queue, info) = init_device()?;

        // ---- weights: GGUF Q8_0 → f32 → int4 (packed nibbles + per-32 scales) ----
        let mut g = GgufRead::open(gguf_path)?;
        let emb = g.f32("token_embd.weight")?;
        if emb.len() % hidden != 0 {
            bail!(
                "token_embd has {} values, not a multiple of hidden_size {hidden}",
                emb.len()
            );
        }
        let vocab = emb.len() / hidden;
        let w_emb = upload_int4(&device, &emb, vocab, hidden, "w.token_embd")?;
        drop(emb);
        let w_emb_norm = upload_f32(&device, &g.f32("token_embd_norm.weight")?, "w.emb_norm");
        let w_out_norm = upload_f32(&device, &g.f32("output_norm.weight")?, "w.out_norm");
        let w_cls_dense = upload_int4(
            &device,
            &g.f32("cls.weight")?,
            hidden,
            hidden,
            "w.cls_dense",
        )?;
        let w_cls_norm = upload_f32(&device, &g.f32("cls.norm.weight")?, "w.cls_norm");
        let w_cls_out = upload_f32(&device, &g.f32("cls.output.weight")?, "w.cls_out");
        let w_cls_out_b = upload_f32(&device, &g.f32("cls.output.bias")?, "w.cls_out_b");
        let mut w_layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{i}");
            let lab = |s: &str| format!("w{i}.{s}");
            let an = if g.has(&format!("{p}.attn_norm.weight")) {
                Some(upload_f32(
                    &device,
                    &g.f32(&format!("{p}.attn_norm.weight"))?,
                    &lab("attn_norm"),
                ))
            } else {
                None
            };
            let qkv = upload_int4(
                &device,
                &g.f32(&format!("{p}.attn_qkv.weight"))?,
                3 * hidden,
                hidden,
                &lab("qkv"),
            )?;
            let o = upload_int4(
                &device,
                &g.f32(&format!("{p}.attn_output.weight"))?,
                hidden,
                hidden,
                &lab("o"),
            )?;
            let ffn_norm = upload_f32(
                &device,
                &g.f32(&format!("{p}.ffn_norm.weight"))?,
                &lab("ffn_norm"),
            );
            let up = upload_int4(
                &device,
                &g.f32(&format!("{p}.ffn_up.weight"))?,
                2 * ffn,
                hidden,
                &lab("ffn_up"),
            )?;
            let down = upload_int4(
                &device,
                &g.f32(&format!("{p}.ffn_down.weight"))?,
                hidden,
                ffn,
                &lab("ffn_down"),
            )?;
            w_layers.push(LayerWeights {
                an,
                qkv,
                o,
                ffn_norm,
                up,
                down,
            });
        }
        drop(g);

        // ---- activation buffers (zero-filled) ----
        let rows = CAP_ROWS;
        let a_x = zero_f32(&device, rows * hidden, "a.x");
        let a_emb = zero_f32(&device, rows * hidden, "a.emb");
        let a_pre = zero_f32(&device, rows * hidden, "a.pre");
        let a_pre2 = zero_f32(&device, rows * hidden, "a.pre2");
        let a_qkv = zero_f32(&device, rows * 3 * hidden, "a.qkv");
        let a_attn_o = zero_f32(&device, rows * hidden, "a.attn_o");
        let a_o = zero_f32(&device, rows * hidden, "a.o");
        let a_up = zero_f32(&device, rows * 2 * ffn, "a.up");
        let a_gated = zero_f32(&device, rows * ffn, "a.gated");
        let a_d = zero_f32(&device, rows * hidden, "a.d");
        let a_pooled = zero_f32(&device, rows * hidden, "a.pooled");
        let a_dense = zero_f32(&device, rows * hidden, "a.dense");
        let a_normed = zero_f32(&device, rows * hidden, "a.normed");
        let a_logits = zero_f32_rw_copy_src(&device, rows, "a.logits");
        let a_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("a.staging"),
            size: (rows * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let rope_len = CAP_T * (head_dim / 2);
        let mk_table = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (rope_len * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            })
        };
        let a_cos_g = mk_table("a.cos_g");
        let a_sin_g = mk_table("a.sin_g");
        let a_cos_l = mk_table("a.cos_l");
        let a_sin_l = mk_table("a.sin_l");
        unmap_all(&[&a_cos_g, &a_sin_g, &a_cos_l, &a_sin_l]);
        let a_ids = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("a.ids"),
            size: (rows * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let a_lens = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("a.lens"),
            size: (rows * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let a_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("a.params"),
            size: (PARAM_SLOTS * SLOT_U32 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // ---- pipelines ----
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("modern.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipes = Pipes {
            embed: make_pipeline(&device, &module, "embed", gemm_layout(&device)),
            ln: make_pipeline(&device, &module, "layernorm", ln_layout(&device)),
            gemm: make_pipeline(&device, &module, "gemm", gemm_layout(&device)),
            rope: make_pipeline(&device, &module, "rope", rope_layout(&device)),
            attn: make_pipeline(&device, &module, "attn", attn_layout(&device)),
            geglu: make_pipeline(&device, &module, "geglu", geglu_layout(&device)),
            gelu: make_pipeline(&device, &module, "gelu_kernel", gelu_layout(&device)),
            add: make_pipeline(&device, &module, "add_kernel", add_layout(&device)),
            pool: make_pipeline(&device, &module, "pool", pool_layout(&device)),
            linear: make_pipeline(&device, &module, "linear", linear_layout(&device)),
        };

        // ---- bind groups ----
        let lay = |p: &wgpu::ComputePipeline| p.get_bind_group_layout(0);
        let mut layers = Vec::with_capacity(n_layers);
        for lw in &w_layers {
            let ln_attn = lw.an.as_ref().map(|an| {
                make_bg(
                    &device,
                    &lay(&pipes.ln),
                    &[
                        (&a_x, 0, true),
                        (an, 1, true),
                        (&a_pre, 2, true),
                        (&a_params, 3, true),
                    ],
                )
            });
            // Layer 0 without a pre-attention norm reads `x` directly.
            let qkv_src: &wgpu::Buffer = match &ln_attn {
                Some(_) => &a_pre,
                None => &a_x,
            };
            let gemm_qkv = make_bg(
                &device,
                &lay(&pipes.gemm),
                &[
                    (qkv_src, 0, true),
                    (&lw.qkv.q, 1, true),
                    (&a_qkv, 2, false),
                    (&a_params, 3, true),
                    (&lw.qkv.s, 4, true),
                ],
            );
            let gemm_o = make_bg(
                &device,
                &lay(&pipes.gemm),
                &[
                    (&a_attn_o, 0, true),
                    (&lw.o.q, 1, true),
                    (&a_o, 2, false),
                    (&a_params, 3, true),
                    (&lw.o.s, 4, true),
                ],
            );
            let add_o = make_bg(
                &device,
                &lay(&pipes.add),
                &[(&a_x, 0, false), (&a_o, 1, true), (&a_params, 3, true)],
            );
            let ln_ffn = make_bg(
                &device,
                &lay(&pipes.ln),
                &[
                    (&a_x, 0, true),
                    (&lw.ffn_norm, 1, true),
                    (&a_pre2, 2, true),
                    (&a_params, 3, true),
                ],
            );
            let gemm_up = make_bg(
                &device,
                &lay(&pipes.gemm),
                &[
                    (&a_pre2, 0, true),
                    (&lw.up.q, 1, true),
                    (&a_up, 2, false),
                    (&a_params, 3, true),
                    (&lw.up.s, 4, true),
                ],
            );
            let gemm_down = make_bg(
                &device,
                &lay(&pipes.gemm),
                &[
                    (&a_gated, 0, true),
                    (&lw.down.q, 1, true),
                    (&a_d, 2, false),
                    (&a_params, 3, true),
                    (&lw.down.s, 4, true),
                ],
            );
            let add_d = make_bg(
                &device,
                &lay(&pipes.add),
                &[(&a_x, 0, false), (&a_d, 1, true), (&a_params, 3, true)],
            );
            layers.push(LayerBgs {
                ln_attn,
                gemm_qkv,
                gemm_o,
                add_o,
                ln_ffn,
                gemm_up,
                gemm_down,
                add_d,
            });
        }
        let bgs = Bgs {
            embed: make_bg(
                &device,
                &lay(&pipes.embed),
                &[
                    (&a_ids, 0, true),
                    (&w_emb.q, 1, true),
                    (&a_emb, 2, false),
                    (&a_params, 3, true),
                    (&w_emb.s, 4, true),
                ],
            ),
            // No in-place LayerNorm: wgpu forbids one buffer as read-only and
            // read-write in the same dispatch, so every LN writes a scratch
            // buffer (`a_x` is the residual stream from here on).
            ln_emb: make_bg(
                &device,
                &lay(&pipes.ln),
                &[
                    (&a_emb, 0, true),
                    (&w_emb_norm, 1, true),
                    (&a_x, 2, false),
                    (&a_params, 3, true),
                ],
            ),
            rope_g: make_bg(
                &device,
                &lay(&pipes.rope),
                &[
                    (&a_qkv, 0, false),
                    (&a_cos_g, 1, true),
                    (&a_sin_g, 2, true),
                    (&a_params, 3, true),
                ],
            ),
            rope_l: make_bg(
                &device,
                &lay(&pipes.rope),
                &[
                    (&a_qkv, 0, false),
                    (&a_cos_l, 1, true),
                    (&a_sin_l, 2, true),
                    (&a_params, 3, true),
                ],
            ),
            attn: make_bg(
                &device,
                &lay(&pipes.attn),
                &[
                    (&a_qkv, 0, true),
                    (&a_lens, 1, true),
                    (&a_attn_o, 2, false),
                    (&a_params, 3, true),
                ],
            ),
            geglu: make_bg(
                &device,
                &lay(&pipes.geglu),
                &[(&a_up, 0, true), (&a_gated, 1, false), (&a_params, 3, true)],
            ),
            ln_out: make_bg(
                &device,
                &lay(&pipes.ln),
                &[
                    (&a_x, 0, true),
                    (&w_out_norm, 1, true),
                    (&a_pre, 2, false),
                    (&a_params, 3, true),
                ],
            ),
            pool: make_bg(
                &device,
                &lay(&pipes.pool),
                &[
                    (&a_pre, 0, true),
                    (&a_lens, 1, true),
                    (&a_pooled, 2, false),
                    (&a_params, 3, true),
                ],
            ),
            gemm_dense: make_bg(
                &device,
                &lay(&pipes.gemm),
                &[
                    (&a_pooled, 0, true),
                    (&w_cls_dense.q, 1, true),
                    (&a_dense, 2, false),
                    (&a_params, 3, true),
                    (&w_cls_dense.s, 4, true),
                ],
            ),
            gelu: make_bg(
                &device,
                &lay(&pipes.gelu),
                &[(&a_dense, 0, false), (&a_params, 3, true)],
            ),
            ln_cls: make_bg(
                &device,
                &lay(&pipes.ln),
                &[
                    (&a_dense, 0, true),
                    (&w_cls_norm, 1, true),
                    (&a_normed, 2, true),
                    (&a_params, 3, true),
                ],
            ),
            linear: make_bg(
                &device,
                &lay(&pipes.linear),
                &[
                    (&a_normed, 0, true),
                    (&w_cls_out, 1, true),
                    (&w_cls_out_b, 2, true),
                    (&a_logits, 4, false),
                    (&a_params, 3, true),
                ],
            ),
            layers,
        };

        Ok(Self {
            device,
            queue,
            info,
            hidden,
            heads,
            head_dim,
            ffn,
            n_layers,
            window,
            eps,
            theta_global,
            theta_local,
            pooling_mean,
            global,
            w_emb,
            w_emb_norm,
            w_out_norm,
            w_cls_dense,
            w_cls_norm,
            w_cls_out,
            w_cls_out_b,
            w_layers,
            a_ids,
            a_lens,
            a_x,
            a_emb,
            a_pre,
            a_pre2,
            a_qkv,
            a_attn_o,
            a_o,
            a_up,
            a_gated,
            a_d,
            a_pooled,
            a_dense,
            a_normed,
            a_logits,
            a_staging,
            a_cos_g,
            a_sin_g,
            a_cos_l,
            a_sin_l,
            a_params,
            pipes,
            bgs,
            active: AtomicBool::new(true),
        })
    }

    /// False once a submission failed; the caller then keeps the CPU path.
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Score a batch of any size, splitting it into submissions that fit the
    /// GPU activation buffers (`CAP_ROWS` rows each).
    pub fn score_chunked(
        &self,
        ids: &[u32],
        lens: &[usize],
        b: usize,
        t: usize,
    ) -> Result<Vec<f32>> {
        if t > CAP_T {
            bail!("sequence length {t} exceeds GPU capacity {CAP_T}");
        }
        let max_b = (CAP_ROWS / t.max(1)).max(1);
        let mut out = Vec::with_capacity(b);
        let mut k0 = 0;
        while k0 < b {
            let sb = (b - k0).min(max_b);
            let v = self.score_batch(&ids[k0 * t..(k0 + sb) * t], &lens[k0..k0 + sb], sb, t)?;
            out.extend_from_slice(&v);
            k0 += sb;
        }
        Ok(out)
    }

    /// One padded batch: `ids` is `[b*t]` (pad-filled), `lens[bi]` the real
    /// lengths. Returns one logit per document. Any error deactivates the
    /// engine so subsequent calls go straight to CPU.
    pub fn score_batch(&self, ids: &[u32], lens: &[usize], b: usize, t: usize) -> Result<Vec<f32>> {
        let r = self.score_batch_inner(ids, lens, b, t);
        if r.is_err() {
            self.active.store(false, Ordering::Release);
        }
        r
    }

    fn score_batch_inner(
        &self,
        ids: &[u32],
        lens: &[usize],
        b: usize,
        t: usize,
    ) -> Result<Vec<f32>> {
        let rows = b * t;
        if rows > CAP_ROWS || b > CAP_ROWS || t > CAP_T {
            bail!("batch {b}×{t} exceeds GPU capacity {CAP_ROWS} rows / {CAP_T} length");
        }
        let hidden = self.hidden;
        let heads = self.heads;
        let hd = self.head_dim;
        let half = hd / 2;
        let ffn = self.ffn;
        let eps_bits = self.eps.to_bits();
        let scale_bits = (1.0f32 / (hd as f32).sqrt()).to_bits();
        let mode = if self.pooling_mean { 1 } else { 0 };

        // RoPE tables for both theta bases.
        let (cos_g, sin_g) = rope_tables(t, hd, self.theta_global);
        let (cos_l, sin_l) = rope_tables(t, hd, self.theta_local);

        // Parameter slots, in exact dispatch order.
        let mut pp = ParamPacker::new();
        let s_embed = pp.push([rows as u32, hidden as u32, 0, 0]);
        let s_ln_emb = pp.push([rows as u32, hidden as u32, eps_bits, 0]);
        let mut ls: Vec<Vec<u32>> = Vec::with_capacity(self.n_layers);
        for i in 0..self.n_layers {
            let has_ln = self.bgs.layers[i].ln_attn.is_some();
            let s_ln = if has_ln {
                pp.push([rows as u32, hidden as u32, eps_bits, 0])
            } else {
                0
            };
            let s_qkv = pp.push([rows as u32, hidden as u32, (3 * hidden) as u32, 0]);
            let s_rope = pp.push([rows as u32, t as u32, heads as u32, hd as u32]);
            let window = if self.global[i] {
                WINDOW_GLOBAL
            } else {
                self.window as u32
            };
            let s_attn = pp.push8([
                b as u32,
                t as u32,
                heads as u32,
                hd as u32,
                window,
                scale_bits,
                0,
                0,
            ]);
            let s_o = pp.push([rows as u32, hidden as u32, hidden as u32, 0]);
            let s_add = pp.push([(rows * hidden) as u32, 0, 0, 0]);
            let s_ln_f = pp.push([rows as u32, hidden as u32, eps_bits, 0]);
            let s_up = pp.push([rows as u32, hidden as u32, (2 * ffn) as u32, 0]);
            let s_geglu = pp.push([(rows * ffn) as u32, ffn as u32, 0, 0]);
            let s_down = pp.push([rows as u32, ffn as u32, hidden as u32, 0]);
            let s_add_d = pp.push([(rows * hidden) as u32, 0, 0, 0]);
            ls.push(vec![
                s_ln, s_qkv, s_rope, s_attn, s_o, s_add, s_ln_f, s_up, s_geglu, s_down, s_add_d,
            ]);
        }
        let s_ln_out = pp.push([rows as u32, hidden as u32, eps_bits, 0]);
        let s_pool = pp.push([b as u32, t as u32, hidden as u32, mode]);
        let s_dense = pp.push([b as u32, hidden as u32, hidden as u32, 0]);
        let s_gelu = pp.push([(b * hidden) as u32, 0, 0, 0]);
        let s_ln_cls = pp.push([b as u32, hidden as u32, eps_bits, 0]);
        let s_lin = pp.push([b as u32, hidden as u32, 0, 0]);

        // Optional stage timing (`FASTSEARCH_GPU_TRACE=1`).
        let gpu_trace = std::env::var_os("FASTSEARCH_GPU_TRACE").is_some();
        let t_start = std::time::Instant::now();

        // Upload inputs.
        let ids_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.queue.write_buffer(&self.a_ids, 0, &ids_bytes);
        let lens_bytes: Vec<u8> = lens
            .iter()
            .flat_map(|v| (*v as u32).to_le_bytes())
            .collect();
        self.queue.write_buffer(&self.a_lens, 0, &lens_bytes);
        let params_bytes: Vec<u8> = pp.buf.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.queue.write_buffer(&self.a_params, 0, &params_bytes);
        let table_bytes =
            |tab: &Vec<f32>| -> Vec<u8> { tab.iter().flat_map(|v| v.to_le_bytes()).collect() };
        self.queue
            .write_buffer(&self.a_cos_g, 0, &table_bytes(&cos_g));
        self.queue
            .write_buffer(&self.a_sin_g, 0, &table_bytes(&sin_g));
        self.queue
            .write_buffer(&self.a_cos_l, 0, &table_bytes(&cos_l));
        self.queue
            .write_buffer(&self.a_sin_l, 0, &table_bytes(&sin_l));
        let t_upload = t_start.elapsed();

        // One command buffer for the whole forward pass.
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("fwd") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fwd"),
                timestamp_writes: None,
            });
            macro_rules! dispatch {
                ($pass:expr, $pipe:expr, $bg:expr, $slot:expr, $wx:expr, $wy:expr) => {{
                    $pass.set_pipeline($pipe);
                    $pass.set_bind_group(0, $bg, &[$slot]);
                    $pass.dispatch_workgroups($wx, $wy, 1);
                }};
                ($pass:expr, $pipe:expr, $bg:expr, $slot:expr, $wx:expr, $wy:expr, $wz:expr) => {{
                    $pass.set_pipeline($pipe);
                    $pass.set_bind_group(0, $bg, &[$slot]);
                    $pass.dispatch_workgroups($wx, $wy, $wz);
                }};
            }
            let cw = |n: usize, per: usize| (n as u32).div_ceil(per as u32);

            dispatch!(
                &mut pass,
                &self.pipes.embed,
                &self.bgs.embed,
                s_embed,
                cw(rows * hidden, 256),
                1
            );
            dispatch!(
                &mut pass,
                &self.pipes.ln,
                &self.bgs.ln_emb,
                s_ln_emb,
                rows as u32,
                1
            );

            for (i, s) in ls.iter().enumerate() {
                let lb = &self.bgs.layers[i];
                if let Some(bg) = &lb.ln_attn {
                    dispatch!(&mut pass, &self.pipes.ln, bg, s[0], rows as u32, 1);
                }
                dispatch!(
                    &mut pass,
                    &self.pipes.gemm,
                    &lb.gemm_qkv,
                    s[1],
                    cw(rows, 128),
                    cw(3 * hidden, 128)
                );
                let rope_bg = if self.global[i] {
                    &self.bgs.rope_g
                } else {
                    &self.bgs.rope_l
                };
                dispatch!(
                    &mut pass,
                    &self.pipes.rope,
                    rope_bg,
                    s[2],
                    cw(rows * heads * half, 256),
                    1
                );
                // 3-D: (batch, head, query tile of 16)
                dispatch!(
                    &mut pass,
                    &self.pipes.attn,
                    &self.bgs.attn,
                    s[3],
                    b as u32,
                    heads as u32,
                    cw(t, 16)
                );
                dispatch!(
                    &mut pass,
                    &self.pipes.gemm,
                    &lb.gemm_o,
                    s[4],
                    cw(rows, 128),
                    cw(hidden, 128)
                );
                dispatch!(
                    &mut pass,
                    &self.pipes.add,
                    &lb.add_o,
                    s[5],
                    cw(rows * hidden, 256),
                    1
                );
                dispatch!(&mut pass, &self.pipes.ln, &lb.ln_ffn, s[6], rows as u32, 1);
                dispatch!(
                    &mut pass,
                    &self.pipes.gemm,
                    &lb.gemm_up,
                    s[7],
                    cw(rows, 128),
                    cw(2 * ffn, 128)
                );
                dispatch!(
                    &mut pass,
                    &self.pipes.geglu,
                    &self.bgs.geglu,
                    s[8],
                    cw(rows * ffn, 256),
                    1
                );
                dispatch!(
                    &mut pass,
                    &self.pipes.gemm,
                    &lb.gemm_down,
                    s[9],
                    cw(rows, 128),
                    cw(hidden, 128)
                );
                dispatch!(
                    &mut pass,
                    &self.pipes.add,
                    &lb.add_d,
                    s[10],
                    cw(rows * hidden, 256),
                    1
                );
            }

            dispatch!(
                &mut pass,
                &self.pipes.ln,
                &self.bgs.ln_out,
                s_ln_out,
                rows as u32,
                1
            );
            dispatch!(
                &mut pass,
                &self.pipes.pool,
                &self.bgs.pool,
                s_pool,
                b as u32,
                1
            );
            dispatch!(
                &mut pass,
                &self.pipes.gemm,
                &self.bgs.gemm_dense,
                s_dense,
                cw(b, 128),
                cw(hidden, 128)
            );
            dispatch!(
                &mut pass,
                &self.pipes.gelu,
                &self.bgs.gelu,
                s_gelu,
                cw(b * hidden, 256),
                1
            );
            dispatch!(
                &mut pass,
                &self.pipes.ln,
                &self.bgs.ln_cls,
                s_ln_cls,
                b as u32,
                1
            );
            dispatch!(
                &mut pass,
                &self.pipes.linear,
                &self.bgs.linear,
                s_lin,
                b as u32,
                1
            );
        } // dropping the pass ends it (wgpu 31)
        encoder.copy_buffer_to_buffer(&self.a_logits, 0, &self.a_staging, 0, (b * 4) as u64);
        let t_encode = t_start.elapsed();
        self.queue.submit([encoder.finish()]);
        let t_submit = t_start.elapsed();

        // Read the logits back. The callback result is surfaced by the second
        // step: if mapping failed, `get_mapped_range` returns an error.
        self.a_staging.map_async(wgpu::MapMode::Read, .., |res| {
            if let Err(e) = res {
                eprintln!("[fastsearch] gpu map_async: {e}");
            }
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("gpu poll")?;
        let t_poll = t_start.elapsed();
        let view = self
            .a_staging
            .get_mapped_range(..)
            .map_err(|e| anyhow!("gpu mapped range: {e}"))?;
        let mut out = vec![0f32; b];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = f32::from_le_bytes(view[i * 4..i * 4 + 4].try_into().unwrap());
        }
        drop(view);
        self.a_staging.unmap();
        if gpu_trace {
            eprintln!(
                "[gpu trace] {b}×{t}: upload {:.1} ms, encode {:.1} ms, submit {:.1} ms, poll {:.1} ms, total {:.1} ms",
                t_upload.as_secs_f64() * 1e3,
                (t_encode - t_upload).as_secs_f64() * 1e3,
                (t_submit - t_encode).as_secs_f64() * 1e3,
                (t_poll - t_submit).as_secs_f64() * 1e3,
                t_start.elapsed().as_secs_f64() * 1e3,
            );
        }
        Ok(out)
    }
}

/// Create a zero-filled STORAGE buffer.
fn zero_f32(device: &wgpu::Device, n: usize, label: &str) -> wgpu::Buffer {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (n * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    {
        let mut m = buf.get_mapped_range_mut(..).expect("map new buffer");
        m.slice(..).fill(0u8);
    }
    buf.unmap();
    buf
}

/// Logits buffer: compute writes it, the readback copies from it.
fn zero_f32_rw_copy_src(device: &wgpu::Device, n: usize, label: &str) -> wgpu::Buffer {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (n * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    {
        let mut m = buf.get_mapped_range_mut(..).expect("map new buffer");
        m.slice(..).fill(0u8);
    }
    buf.unmap();
    buf
}

fn unmap_all(bufs: &[&wgpu::Buffer]) {
    for b in bufs {
        b.unmap();
    }
}

fn upload_f32(device: &wgpu::Device, data: &[f32], label: &str) -> wgpu::Buffer {
    let bytes = data.len() * 4;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    {
        let mut m = buf.get_mapped_range_mut(..).expect("map upload buffer");
        // SAFETY: the f32 slice is fully initialised, so its bytes form a valid
        // `&[u8]` of length `bytes` (f32 has no padding bits).
        let src = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
        m.copy_from_slice(src);
    }
    buf.unmap();
    buf
}

/// Quantize a row-major `[rows, cols]` matrix to symmetric int4 with one f32
/// scale per 32 consecutive weights (`cols` must be a multiple of 32).
/// Returns `(packed, scales)`: 8 nibbles per `u32` (nibble = q + 8, where
/// `q = round(w / scale).clamp(-7, 7)` and `scale = max|w| / 7`), one scale
/// per 32 weights of a row. 5 bits per weight: 6× smaller than f32.
fn int4_pack(data: &[f32], rows: usize, cols: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    if !cols.is_multiple_of(32) || data.len() != rows * cols {
        bail!(
            "int4 pack: bad shape [{rows}, {cols}] for {} values",
            data.len()
        );
    }
    let groups = cols / 32;
    let words_per_row = cols / 8;
    let mut q = vec![0u32; rows * words_per_row];
    let mut s = vec![1f32; rows * groups];
    for r in 0..rows {
        for g in 0..groups {
            let base = r * cols + g * 32;
            let mut amax = 0f32;
            for &v in &data[base..base + 32] {
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 { amax / 7.0 } else { 1.0 };
            let inv = 1.0 / scale;
            s[r * groups + g] = scale;
            for j in 0..32 {
                let k = g * 32 + j;
                let nib = ((data[base + j] * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u32 & 0xF;
                q[r * words_per_row + k / 8] |= nib << ((k % 8) * 4);
            }
        }
    }
    Ok((q, s))
}

fn upload_u32(device: &wgpu::Device, data: &[u32], label: &str) -> wgpu::Buffer {
    let bytes = data.len() * 4;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: true,
    });
    {
        let mut m = buf.get_mapped_range_mut(..).expect("map upload buffer");
        // SAFETY: u32 slice is fully initialised and has no padding bits.
        let src = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes) };
        m.copy_from_slice(src);
    }
    buf.unmap();
    buf
}

/// Quantize and upload a weight matrix as int4 (packed nibbles + scales).
fn upload_int4(
    device: &wgpu::Device,
    data: &[f32],
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<Q4Weight> {
    let (q, s) = int4_pack(data, rows, cols).with_context(|| format!("int4 pack {label}"))?;
    Ok(Q4Weight {
        q: upload_u32(device, &q, &format!("{label}.q4")),
        s: upload_f32(device, &s, &format!("{label}.s")),
    })
}

// ---------------------------------------------------------------------------
// wgpu device init (Vulkan → Metal → DX12, hardware adapters only)
// ---------------------------------------------------------------------------

fn init_device() -> Result<(wgpu::Device, wgpu::Queue, String)> {
    let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = futures::executor::block_on(instance.enumerate_adapters(backends))
        .into_iter()
        .filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
        .collect::<Vec<_>>();
    if adapters.is_empty() {
        bail!("no hardware GPU adapter found");
    }
    let pick = |want: wgpu::Backend| {
        adapters
            .iter()
            .find(|a| a.get_info().backend == want)
            .cloned()
    };
    let adapter = pick(wgpu::Backend::Vulkan)
        .or_else(|| pick(wgpu::Backend::Metal))
        .or_else(|| pick(wgpu::Backend::Dx12))
        .ok_or_else(|| anyhow!("no Vulkan/Metal/DX12 adapter"))?;
    let info = adapter.get_info();
    let label = format!(
        "{} {:?} ({:?})",
        info.name.trim(),
        info.backend,
        info.device_type
    );
    let limits = adapter.limits();
    let (device, queue) =
        futures::executor::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("fastsearch-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            ..Default::default()
        }))
        .context("request_device")?;
    Ok((device, queue, label))
}

// ---------------------------------------------------------------------------
// Pipeline + layout helpers
// ---------------------------------------------------------------------------

fn buf_entry(binding: u32, read_only: bool, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

fn embed_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_layout(
        device,
        "embed",
        &[
            buf_entry(0, true, false),
            buf_entry(1, true, false),
            buf_entry(2, false, false),
            buf_entry(3, true, true),
        ],
    )
}

fn ln_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    embed_layout(device)
}

/// `gemm` and `embed` pipelines: activation in (0), int4 weights (1) + scales
/// (4), output (2), dynamic parameter slot (3).
fn gemm_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_layout(
        device,
        "gemm",
        &[
            buf_entry(0, true, false),
            buf_entry(1, true, false),
            buf_entry(2, false, false),
            buf_entry(3, true, true),
            buf_entry(4, true, false),
        ],
    )
}

fn rope_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_layout(
        device,
        "rope",
        &[
            buf_entry(0, false, false),
            buf_entry(1, true, false),
            buf_entry(2, true, false),
            buf_entry(3, true, true),
        ],
    )
}

fn attn_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    embed_layout(device)
}

fn geglu_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_layout(
        device,
        "geglu",
        &[
            buf_entry(0, true, false),
            buf_entry(1, false, false),
            buf_entry(3, true, true),
        ],
    )
}

fn gelu_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_layout(
        device,
        "gelu",
        &[buf_entry(0, false, false), buf_entry(3, true, true)],
    )
}

fn add_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_layout(
        device,
        "add",
        &[
            buf_entry(0, false, false),
            buf_entry(1, true, false),
            buf_entry(3, true, true),
        ],
    )
}

fn pool_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    embed_layout(device)
}

fn linear_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_layout(
        device,
        "linear",
        &[
            buf_entry(0, true, false),
            buf_entry(1, true, false),
            buf_entry(2, true, false),
            buf_entry(3, true, true),
            buf_entry(4, false, false),
        ],
    )
}

fn make_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    layout: wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&pl),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// One bind group from `(buffer, binding, read_only_marker)` triples.
///
/// Binding 3 is the parameter-slot buffer in every layout and is the only one
/// with a dynamic offset: its binding covers exactly one 256-byte slot so the
/// slot index can be added as a dynamic offset (wgpu validates
/// `dynamic_offset + binding_range.end <= buffer size`).
fn make_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    entries: &[(&wgpu::Buffer, u32, bool)],
) -> wgpu::BindGroup {
    let bg_entries: Vec<wgpu::BindGroupEntry> = entries
        .iter()
        .map(|(buf, binding, _)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buf,
                offset: 0,
                size: (*binding == 3)
                    .then(|| wgpu::BufferSize::new(SLOT_BYTES).expect("slot size")),
            }),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &bg_entries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_tables_match_cpu_formula() {
        // t = 4 positions, head_dim = 8 → half = 4 pairs; table is [t][half].
        let (cos, sin) = rope_tables(4, 8, 10000.0);
        // pos = 1, j = 0: inv_freq = 1 → angle = 1
        assert!((cos[4] - 1f64.cos() as f32).abs() < 1e-6);
        assert!((sin[4] - 1f64.sin() as f32).abs() < 1e-6);
        // pos = 1, j = 1: inv_freq = 10000^(-2/8)
        let inv = 1.0 / 10000f64.powf(2.0 / 8.0);
        assert!((cos[5] - inv.cos() as f32).abs() < 1e-6);
        assert!((sin[5] - inv.sin() as f32).abs() < 1e-6);
        // pos = 0 is the identity.
        assert_eq!(cos[0], 1.0);
        assert_eq!(sin[0], 0.0);
        assert_eq!(cos.len(), 4 * 4);
        assert_eq!(sin.len(), 4 * 4);
    }

    #[test]
    fn param_packer_slots_are_256_aligned() {
        let mut pp = ParamPacker::new();
        let o0 = pp.push([1, 2, 3, 4]);
        let o1 = pp.push([5, 6, 7, 8]);
        assert_eq!(o0, 0);
        assert_eq!(o1, 256);
        assert_eq!(pp.buf[0], 1);
        assert_eq!(pp.buf[64], 5);
    }

    #[test]
    fn int4_pack_round_trip() {
        let (rows, cols) = (2usize, 64usize);
        let mut data = vec![0f32; rows * cols];
        for (i, v) in data.iter_mut().enumerate() {
            *v = ((i * 37) % 101) as f32 / 50.0 - 1.0;
        }
        let (q, s) = int4_pack(&data, rows, cols).unwrap();
        assert_eq!(q.len(), rows * cols / 8);
        assert_eq!(s.len(), rows * cols / 32);
        for r in 0..rows {
            let amax = data[r * cols..(r + 1) * cols]
                .iter()
                .fold(0f32, |m, v| m.max(v.abs()));
            let step = amax / 7.0;
            for c in 0..cols {
                let word = q[r * (cols / 8) + c / 8];
                let nib = (word >> ((c % 8) * 4)) & 0xF;
                assert!((1..=15).contains(&nib), "nibble {nib} out of range");
                let w = (nib as f32 - 8.0) * s[r * (cols / 32) + c / 32];
                let orig = data[r * cols + c];
                assert!((w - orig).abs() <= step * 0.5 + 1e-5, "w={w} orig={orig}");
            }
        }
        // All-zero groups dequantize back to zero: nibble 8 (q = 0), scale 1.
        let (q0, s0) = int4_pack(&[0f32; 32], 1, 32).unwrap();
        assert_eq!(q0[0], 0x8888_8888);
        assert_eq!(s0[0], 1.0);
        // Bad shapes are rejected.
        assert!(int4_pack(&[0f32; 30], 1, 30).is_err());
        assert!(int4_pack(&[0f32; 33], 1, 32).is_err());
    }

    /// Raw submit → map → poll roundtrip cost of this wgpu/Metal build (no
    /// compute): `cargo test --release --features vulkan --lib -- --ignored --nocapture gpu_raw_roundtrip`
    #[test]
    #[ignore]
    fn gpu_raw_roundtrip() {
        let (device, queue, info) = init_device().expect("device");
        println!("adapter: {info}");
        let src = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("src"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let data: [u8; 16] = [1f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        queue.write_buffer(&src, 0, &data);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for iter in 0..4 {
            let t0 = std::time::Instant::now();
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            enc.copy_buffer_to_buffer(&src, 0, &staging, 0, 16);
            let cb = enc.finish();
            let t_encode = t0.elapsed();
            queue.submit([cb]);
            let t_submit = t0.elapsed();
            staging.map_async(wgpu::MapMode::Read, .., |_| {});
            let t_map = t0.elapsed();
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let t_poll = t0.elapsed();
            {
                let _v = staging.get_mapped_range(..).unwrap();
            }
            staging.unmap();
            println!(
                "iter {iter}: encode {:.2} ms, submit {:.2} ms, map_async {:.2} ms, poll {:.2} ms, total {:.2} ms",
                t_encode.as_secs_f64() * 1e3,
                (t_submit - t_encode).as_secs_f64() * 1e3,
                (t_map - t_submit).as_secs_f64() * 1e3,
                (t_poll - t_map).as_secs_f64() * 1e3,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        // Busy-poll variant: submit then poll(Poll) in a loop until mapped.
        for iter in 0..4 {
            let t0 = std::time::Instant::now();
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            enc.copy_buffer_to_buffer(&src, 0, &staging, 0, 16);
            queue.submit([enc.finish()]);
            staging.map_async(wgpu::MapMode::Read, .., |_| {});
            let mut spins = 0u32;
            loop {
                let s = device.poll(wgpu::PollType::Poll).unwrap();
                spins += 1;
                if s.is_queue_empty() && spins > 1 {
                    break;
                }
            }
            println!(
                "busy-poll iter {iter}: {:.2} ms ({spins} polls)",
                t0.elapsed().as_secs_f64() * 1e3
            );
            {
                let _v = staging.get_mapped_range(..).unwrap();
            }
            staging.unmap();
        }
    }
}
