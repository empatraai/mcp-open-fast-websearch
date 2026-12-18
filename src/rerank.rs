//! Native in-process cross-encoder reranking (Cargo feature `rerank`, off by default).
//!
//! Two model families are supported, each with a hand-written CPU forward pass
//! over flat `f32` buffers:
//!
//!   * **modern-bert** — `ru-reranker-edge-150m` (RU): LayerNorm, RoPE (base
//!     160000 on global layers, 10000 on sliding layers), alternating global /
//!     local (`|i-j| <= local_attention/2`) attention, GeGLU FFN, CLS pooling,
//!     head = dense → GELU(erf) → LayerNorm → linear.
//!   * **bert** (XLM-R) — `mmarco-mMiniLMv2-L12` (multilingual): absolute
//!     positions, token-type embedding, post-LN encoder layers, GELU(erf) FFN,
//!     CLS pooling, head = dense → tanh → linear.
//!
//! Weights are GGUF Q8_0 files: every big matrix goes through the native Q8
//! GEMM ([`gemm`] — NEON `sdot` 4×4 tiling + rayon, ~700 GMAC/s on M4), and
//! any non-Q8_0 linear layer falls back to **mistral.rs**' quantized layer
//! stack (`mistralrs-quant`: `GgufMatMul` / `QuantMethod`, built on
//! `candle-core` tensors). The full `mistralrs` engine has no loaders for
//! BERT/XLM-R/ModernBERT cross-encoders (only LLMs and two embedders), so the
//! model graph lives here while the quantized layer abstraction comes from
//! mistral.rs.
//!
//! Attention, LayerNorm, GELU and RoPE are plain-Rust CPU kernels ([`ops`]).
//! Tokenization uses HF `tokenizer.json` (`tokenizers`). Documents are scored
//! in length buckets so padding waste stays low on heterogeneous inputs.
//!
//! Model files live in `FASTSEARCH_MODEL_DIR` (default
//! `~/.cache/fastsearch/models/<name>/`): `model.gguf`, `tokenizer.json`,
//! `config.json`, `tokenizer_config.json`. [`ensure_model`] downloads only the
//! missing files from Hugging Face (or a mirror from `FASTSEARCH_HF_HOSTS`).

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::{gguf_file, k_quants, GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use mistralrs_quant::{GgufMatMul, QuantMethod, QuantMethodConfig};
use tokenizers::{EncodeOptions, Tokenizer, TruncationParams};

use crate::types::SearchResult;

mod gemm;
#[cfg(feature = "vulkan")]
mod gpu;
mod ops;
mod safetensors;
mod tok;

use gemm::{Q4KMat, Q5_0Mat, Q6KMat, Q8Mat};
use tok::FastTokenizer;

// ---------------------------------------------------------------------------
// Optional stage timing (`FASTSEARCH_RERANK_TRACE=1`)
// ---------------------------------------------------------------------------

mod trace {
    use std::cell::RefCell;
    use std::sync::OnceLock;
    use std::time::Instant;

    pub const EMBED: usize = 0;
    pub const LINEAR: usize = 1;
    pub const ATTN: usize = 2;
    pub const NORM: usize = 3;
    pub const ROPE: usize = 4;
    pub const ACT: usize = 5;
    pub const HEAD: usize = 6;
    pub const TOK: usize = 7;
    pub const NAMES: [&str; 8] = [
        "embed", "linear", "attn", "norm", "rope", "act", "head", "tok",
    ];
    const SLOTS: usize = 8;

    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var("FASTSEARCH_RERANK_TRACE")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false)
        })
    }

    thread_local! {
        static ACC: RefCell<[u128; SLOTS]> = const { RefCell::new([0; SLOTS]) };
    }

    pub fn reset() {
        if enabled() {
            ACC.with(|a| *a.borrow_mut() = [0; SLOTS]);
        }
    }

    pub fn add(slot: usize, dt: std::time::Duration) {
        if enabled() {
            ACC.with(|a| a.borrow_mut()[slot] += dt.as_nanos());
        }
    }

    pub fn timed<R>(slot: usize, f: impl FnOnce() -> R) -> R {
        if !enabled() {
            return f();
        }
        let t0 = Instant::now();
        let r = f();
        add(slot, t0.elapsed());
        r
    }

    pub fn dump(label: &str, total_ms: f64, tokens: usize) {
        if !enabled() {
            return;
        }
        ACC.with(|a| {
            let acc = *a.borrow();
            let sum: u128 = acc.iter().sum();
            let parts: Vec<String> = NAMES
                .iter()
                .zip(acc.iter())
                .filter(|(_, v)| **v > 0)
                .map(|(n, v)| format!("{n} {:.1} ms", *v as f64 / 1e6))
                .collect();
            let other = total_ms - sum as f64 / 1e6;
            eprintln!(
                "[rerank-trace] {label} tokens={tokens} total {total_ms:.0} ms | {} | other {other:.0} ms",
                parts.join(" | ")
            );
        });
    }
}

// ---------------------------------------------------------------------------
// Model catalogue
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelKind {
    /// `sshalimov04/ru-reranker-edge-150m` (Apache-2.0) — ModernBERT cross-encoder, RU.
    RuEdge,
    /// `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (Apache-2.0) — XLM-R cross-encoder, multilingual.
    MMARCO,
    /// `syntriq/lupe-multilingual-reranker-small` (Apache-2.0) — ModernBERT
    /// cross-encoder, 36 languages incl. RU+EN, mean pooling. Single model for
    /// every query language; converted from safetensors to GGUF Q8_0 on first use.
    Lupe,
}

/// Where the quantized weights come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightSource {
    /// A ready-made GGUF file on the Hub.
    Gguf,
    /// An fp32 `model.safetensors` on the Hub, converted to GGUF Q8_0 locally.
    Safetensors,
}

struct ModelSpec {
    dir: &'static str,
    label: &'static str,
    weight_repo: &'static str,
    weight_file: &'static str,
    weight_source: WeightSource,
    tokenizer_repo: &'static str,
    /// Approximate download size, shown once before the first download.
    size_mb: u32,
}

const SPEC_RU_EDGE: ModelSpec = ModelSpec {
    dir: "ru-reranker-edge-150m",
    label: "ru-reranker-edge-150m (ModernBERT, GGUF Q8_0)",
    weight_repo: "p4ulbr4dl3y/ru-reranker-edge-150m-GGUF",
    weight_file: "edge150m-Q8_0.gguf",
    weight_source: WeightSource::Gguf,
    tokenizer_repo: "sshalimov04/ru-reranker-edge-150m",
    size_mb: 162,
};

const SPEC_MMARCO: ModelSpec = ModelSpec {
    dir: "mmarco-mMiniLMv2-L12",
    label: "mmarco-mMiniLMv2-L12 (XLM-R, GGUF Q8_0)",
    weight_repo: "keisuke-miyako/mmarco-mMiniLMv2-L12-H384-v1-gguf-q8_0",
    weight_file: "mmarco-mMiniLMv2-L12-H384-v1-Q8_0.gguf",
    weight_source: WeightSource::Gguf,
    tokenizer_repo: "keisuke-miyako/mmarco-mMiniLMv2-L12-H384-v1-onnx-int8",
    size_mb: 132,
};

const SPEC_LUPE: ModelSpec = ModelSpec {
    dir: "lupe-multilingual-reranker-small",
    label: "lupe-multilingual-reranker-small (ModernBERT 36 lang, GGUF Q8_0)",
    weight_repo: "syntriq/lupe-multilingual-reranker-small",
    weight_file: "model.safetensors",
    weight_source: WeightSource::Safetensors,
    tokenizer_repo: "syntriq/lupe-multilingual-reranker-small",
    size_mb: 283,
};

const TOKENIZER_FILES: [&str; 4] = [
    "tokenizer.json",
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
];

impl ModelKind {
    fn spec(self) -> &'static ModelSpec {
        match self {
            ModelKind::RuEdge => &SPEC_RU_EDGE,
            ModelKind::MMARCO => &SPEC_MMARCO,
            ModelKind::Lupe => &SPEC_LUPE,
        }
    }

    pub fn label(self) -> &'static str {
        self.spec().label
    }

    pub fn dir_name(self) -> &'static str {
        self.spec().dir
    }

    /// Parse an explicit model name (`edge`, `mmarco`, `lupe`, ...). `"auto"`
    /// resolves by the query language (see [`ModelKind::for_lang`]).
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "edge" | "ru" | "ru-edge" | "ru-reranker-edge-150m" | "ru-reranker" => {
                Some(ModelKind::RuEdge)
            }
            "mmarco" | "mmarco-mminilmv2" | "mmarco-mminilmv2-l12" | "en" => {
                Some(ModelKind::MMARCO)
            }
            "lupe"
            | "lupe-small"
            | "lupe-multilingual"
            | "lupe-multilingual-reranker-small"
            | "multi"
            | "multilingual" => Some(ModelKind::Lupe),
            _ => None,
        }
    }

    /// Default model for `FASTSEARCH_RERANK=auto`.
    ///
    /// One multilingual model for every query language: `ru-reranker-edge-150m`
    /// (a distillation of the multilingual `BAAI/bge-reranker-v2-m3`). On the
    /// 150-query benchmarks it is the best single model for both languages —
    /// RuBQ (RU) top-1 0.820 / MRR 0.892 and MS MARCO (EN) top-1 0.473 /
    /// MRR 0.653 — beating the dedicated multilingual candidates
    /// (`mmarco-mMiniLMv2` 0.727/0.460, `lupe-small` 0.727/0.447) and nearly
    /// matching `gte-multilingual-reranker-base` (0.773/0.493) at half the
    /// size. Language-specific overrides stay available via explicit names.
    pub fn for_lang(_lang: &str) -> Self {
        ModelKind::RuEdge
    }
}

// ---------------------------------------------------------------------------
// Model files: cache dir + download from Hugging Face (no Python, no CLI)
// ---------------------------------------------------------------------------

pub fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("FASTSEARCH_MODEL_DIR") {
        let dir = dir.trim();
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".cache")
        .join("fastsearch")
        .join("models")
}

fn hf_hosts() -> Vec<String> {
    let raw = std::env::var("FASTSEARCH_HF_HOSTS")
        .unwrap_or_else(|_| "huggingface.co,hf-mirror.com".to_string());
    raw.split(',')
        .map(|h| h.trim().trim_end_matches('/').to_string())
        .filter(|h| !h.is_empty())
        .collect()
}

fn file_ready(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

async fn download_file(
    client: &reqwest::Client,
    repo: &str,
    remote: &str,
    dest: &Path,
) -> Result<()> {
    if file_ready(dest) {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension("download");
    let mut last_error = String::new();
    for host in hf_hosts() {
        let base = if host.starts_with("http://") || host.starts_with("https://") {
            host.clone()
        } else {
            format!("https://{host}")
        };
        let url = format!("{base}/{repo}/resolve/main/{remote}");
        match client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                let bytes = match resp.bytes().await {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        last_error = format!("{url}: {err}");
                        continue;
                    }
                };
                if bytes.is_empty() {
                    last_error = format!("{url}: empty body");
                    continue;
                }
                std::fs::write(&tmp, &bytes)?;
                std::fs::rename(&tmp, dest)?;
                return Ok(());
            }
            Ok(resp) => last_error = format!("{url}: HTTP {}", resp.status()),
            Err(err) => last_error = format!("{url}: {err}"),
        }
    }
    bail!("failed to download {repo}/{remote}: {last_error}");
}

/// Map a HF `config.json` `architectures[0]` to the GGUF `general.architecture`
/// value the engine dispatches on.
fn gguf_arch_from_config(dir: &Path) -> Result<String> {
    let cfg: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.join("config.json")).context("read config.json")?,
    )
    .context("parse config.json")?;
    let arch = cfg["architectures"][0]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    Ok(if arch.contains("modernbert") {
        "modern-bert".to_string()
    } else if arch.contains("xlm-roberta") || arch.contains("xlmroberta") {
        "xlm-roberta".to_string()
    } else if arch.contains("roberta") {
        "roberta".to_string()
    } else if arch.contains("bert") {
        "bert".to_string()
    } else {
        bail!("cannot map HF architecture {arch:?} to a GGUF architecture");
    })
}

/// Download any missing model files into [`models_dir`] and return the model dir.
///
/// Safetensors-sourced models are converted to GGUF Q8_0 on first use (one
/// time, cached as `model.gguf`); GGUF-sourced models are downloaded directly.
pub async fn ensure_model(client: &reqwest::Client, kind: ModelKind) -> Result<PathBuf> {
    let spec = kind.spec();
    let dir = models_dir().join(spec.dir);
    std::fs::create_dir_all(&dir)?;
    // config.json first: the safetensors conversion needs its architecture.
    download_file(
        client,
        spec.tokenizer_repo,
        "config.json",
        &dir.join("config.json"),
    )
    .await
    .with_context(|| format!("config.json for {}", spec.label))?;
    let gguf = dir.join("model.gguf");
    match spec.weight_source {
        WeightSource::Gguf => {
            if !file_ready(&gguf) {
                eprintln!(
                    "[fastsearch] downloading {} weights (~{} MB) ...",
                    spec.label, spec.size_mb
                );
                download_file(client, spec.weight_repo, spec.weight_file, &gguf)
                    .await
                    .with_context(|| format!("model weights for {}", spec.label))?;
            }
        }
        WeightSource::Safetensors => {
            if !file_ready(&gguf) {
                let st = dir.join("model.safetensors");
                if !file_ready(&st) {
                    eprintln!(
                        "[fastsearch] downloading {} weights (~{} MB) ...",
                        spec.label, spec.size_mb
                    );
                    download_file(client, spec.weight_repo, spec.weight_file, &st)
                        .await
                        .with_context(|| format!("model weights for {}", spec.label))?;
                }
                let arch = gguf_arch_from_config(&dir)?;
                let metadata: Vec<(&str, gguf_file::Value)> = vec![
                    (
                        "general.architecture",
                        gguf_file::Value::String(arch.clone()),
                    ),
                    (
                        "general.name",
                        gguf_file::Value::String(kind.label().to_string()),
                    ),
                    (
                        "general.type",
                        gguf_file::Value::String("model".to_string()),
                    ),
                    ("general.alignment", gguf_file::Value::U32(32)),
                ];
                eprintln!(
                    "[fastsearch] converting {} → GGUF Q8_0 (one time) ...",
                    spec.label
                );
                let started = Instant::now();
                safetensors::convert(&st, &gguf, metadata)
                    .with_context(|| format!("convert {}", st.display()))?;
                eprintln!(
                    "[fastsearch] converted in {:.1} s → {}",
                    started.elapsed().as_secs_f64(),
                    gguf.display()
                );
            }
        }
    }
    for file in TOKENIZER_FILES {
        let dest = dir.join(file);
        if file == "special_tokens_map.json" {
            // Optional: some repos omit it; the tokenizer load tolerates a missing file.
            let _ = download_file(client, spec.tokenizer_repo, file, &dest).await;
        } else {
            download_file(client, spec.tokenizer_repo, file, &dest)
                .await
                .with_context(|| format!("{file} for {}", spec.label))?;
        }
    }
    Ok(dir)
}

// ---------------------------------------------------------------------------
// GGUF tensors
// ---------------------------------------------------------------------------

/// Ask the system allocator to return free pages to the OS after a load.
///
/// Loading copies tensors (and the 17 MB XLM-R `tokenizer.json` expands into
/// a much larger in-memory structure that is later trimmed); macOS malloc keeps
/// those freed pages in its own pools, which inflates RSS for the lifetime of
/// the process. A pressure-relief call releases them.
fn release_free_pages() {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

/// Reader over a GGUF file: tensor infos in memory, data read on demand.
struct Gguf {
    content: gguf_file::Content,
    reader: BufReader<File>,
    device: Device,
}

impl Gguf {
    fn open(path: &Path) -> Result<Self> {
        let mut reader =
            BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
        let content = gguf_file::Content::read(&mut reader)
            .with_context(|| format!("parse GGUF {}", path.display()))?;
        Ok(Self {
            content,
            reader,
            device: Device::Cpu,
        })
    }

    fn has(&self, name: &str) -> bool {
        self.content.tensor_infos.contains_key(name)
    }

    fn qtensor(&mut self, name: &str) -> Result<QTensor> {
        self.content
            .tensor(&mut self.reader, name, &self.device)
            .with_context(|| format!("tensor {name}"))
    }

    fn tensor(&mut self, name: &str) -> Result<Tensor> {
        Ok(self.qtensor(name)?.dequantize(&self.device)?)
    }

    /// A tensor as a flat little-endian `f32` vector (norms, biases, positional
    /// tables, the 1-D classifier projection).
    fn vec(&mut self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        Ok(t.flatten_all()?.to_vec1::<f32>()?)
    }

    fn opt_vec(&mut self, name: &str) -> Result<Option<Vec<f32>>> {
        if self.has(name) {
            Ok(Some(self.vec(name)?))
        } else {
            Ok(None)
        }
    }
}

/// Quantized token-embedding table: only the rows referenced by the batch are
/// dequantized (a full f32 lookup table would cost 150–380 MB).
struct QuantEmbedding {
    data: Vec<u8>,
    rows: usize,
    hidden: usize,
    dtype: GgmlDType,
    row_bytes: usize,
}

impl QuantEmbedding {
    fn new(qt: &QTensor) -> Result<Self> {
        let dims = qt.shape().dims().to_vec();
        let (rows, hidden) = match dims.as_slice() {
            [rows, hidden] => (*rows, *hidden),
            other => bail!("embedding tensor must be 2-D, got {other:?}"),
        };
        // Optional int4 re-quantization of a Q8_0 table, in row chunks: the
        // f32 staging buffer stays a few MB instead of `rows * hidden * 4`
        // (384 MB for XLM-R's 250k × 384 table).
        if qt.dtype() == GgmlDType::Q8_0 && int4_mode() == Int4Mode::All {
            if let Some(target) = int4_target(hidden) {
                let src = qt.data()?;
                let src_row = (hidden / 32) * 34;
                let dst_row = match target {
                    GgmlDType::Q4K => (hidden / 256) * 144,
                    GgmlDType::Q5_0 => (hidden / 32) * 22,
                    _ => 0,
                };
                if src_row > 0 && dst_row > 0 && src.len() == rows * src_row {
                    const CHUNK_ROWS: usize = 2048;
                    let mut data: Vec<u8> = Vec::with_capacity(rows * dst_row);
                    let chunk = CHUNK_ROWS.min(rows);
                    let mut fbuf = vec![0f32; chunk * hidden];
                    let mut r = 0;
                    while r < rows {
                        let n = (rows - r).min(CHUNK_ROWS);
                        for i in 0..n {
                            let row = &src[(r + i) * src_row..(r + i + 1) * src_row];
                            dequant_row_into(
                                GgmlDType::Q8_0,
                                row,
                                &mut fbuf[i * hidden..(i + 1) * hidden],
                            )?;
                        }
                        let t = Tensor::from_vec(
                            fbuf[..n * hidden].to_vec(),
                            (n, hidden),
                            &Device::Cpu,
                        )?;
                        let q = QTensor::quantize(&t, target).with_context(|| {
                            format!("requantize token_embd rows {r}..{}", r + n)
                        })?;
                        data.extend_from_slice(&q.data()?);
                        r += n;
                    }
                    let row_bytes = data.len() / rows;
                    return Ok(Self {
                        data,
                        rows,
                        hidden,
                        dtype: target,
                        row_bytes,
                    });
                }
            }
        }
        let data = qt.data()?.to_vec();
        if rows == 0 || data.len() % rows != 0 {
            bail!(
                "embedding data size {} does not divide into {rows} rows",
                data.len()
            );
        }
        let dtype = qt.dtype();
        let row_bytes = data.len() / rows;
        Ok(Self {
            data,
            rows,
            hidden,
            dtype,
            row_bytes,
        })
    }

    /// Dequantize the requested rows into a flat `[ids.len(), hidden]` buffer.
    fn lookup(&self, ids: &[u32]) -> Result<Vec<f32>> {
        trace::timed(trace::EMBED, || {
            let mut out = vec![0f32; ids.len() * self.hidden];
            for (i, &id) in ids.iter().enumerate() {
                let row = id as usize;
                if row >= self.rows {
                    bail!("token id {row} out of range (vocab {})", self.rows);
                }
                let start = row * self.row_bytes;
                let src = &self.data[start..start + self.row_bytes];
                dequant_row_into(
                    self.dtype,
                    src,
                    &mut out[i * self.hidden..(i + 1) * self.hidden],
                )?;
            }
            Ok(out)
        })
    }
}

fn dequant_row_into(dtype: GgmlDType, row: &[u8], out: &mut [f32]) -> Result<()> {
    fn blocks<B: k_quants::GgmlType>(row: &[u8], out: &mut [f32]) -> Result<()> {
        let block_bytes = std::mem::size_of::<B>();
        if !row.len().is_multiple_of(block_bytes) || !out.len().is_multiple_of(B::BLCK_SIZE) {
            bail!(
                "quantized row shape mismatch: {} bytes, {} outputs",
                row.len(),
                out.len()
            );
        }
        let n_blocks = row.len() / block_bytes;
        let mut parsed: Vec<B> = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            // Blocks are `#[repr(C)]`; GGUF data is byte-aligned, so read unaligned.
            let block =
                unsafe { std::ptr::read_unaligned(row.as_ptr().add(i * block_bytes) as *const B) };
            parsed.push(block);
        }
        B::to_float(&parsed, out);
        Ok(())
    }
    let bytes = out.len() * 4;
    match dtype {
        GgmlDType::F32 => {
            if row.len() < bytes {
                bail!("f32 row too short");
            }
            for (dst, chunk) in out.iter_mut().zip(row.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(*chunk);
            }
            Ok(())
        }
        GgmlDType::F16 => {
            if row.len() < out.len() * 2 {
                bail!("f16 row too short");
            }
            for (dst, chunk) in out.iter_mut().zip(row.as_chunks::<2>().0) {
                *dst = gemm::f16_to_f32(u16::from_le_bytes(*chunk));
            }
            Ok(())
        }
        GgmlDType::Q8_0 => blocks::<k_quants::BlockQ8_0>(row, out),
        GgmlDType::Q4_0 => blocks::<k_quants::BlockQ4_0>(row, out),
        GgmlDType::Q4_1 => blocks::<k_quants::BlockQ4_1>(row, out),
        GgmlDType::Q5_0 => blocks::<k_quants::BlockQ5_0>(row, out),
        GgmlDType::Q5_1 => blocks::<k_quants::BlockQ5_1>(row, out),
        GgmlDType::Q4K => blocks::<k_quants::BlockQ4K>(row, out),
        GgmlDType::Q5K => blocks::<k_quants::BlockQ5K>(row, out),
        GgmlDType::Q6K => blocks::<k_quants::BlockQ6K>(row, out),
        other => bail!("unsupported embedding quant type {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Load-time int4 weight quantization
// ---------------------------------------------------------------------------

/// How Q8_0 weights are treated at load time (`FASTSEARCH_RERANK_INT4`):
/// `all` (default) — big linear matrices and the token embedding are
/// re-quantized to Q4_K / Q5_0; `weights` — only linear matrices; `off` — keep
/// Q8_0 as shipped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Int4Mode {
    Off,
    Weights,
    All,
}

pub fn int4_mode() -> Int4Mode {
    static MODE: OnceLock<Int4Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("FASTSEARCH_RERANK_INT4")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "off" | "0" | "false" | "no" | "q8" => Int4Mode::Off,
            "weights" | "w" => Int4Mode::Weights,
            _ => Int4Mode::All,
        }
    })
}

/// Matrices smaller than this stay Q8_0 (tiny memory, best accuracy).
const INT4_MIN_ELEMS: usize = 256 * 1024;

/// Pick the int4 format for a `[rows, cols]` matrix: Q4_K when the input
/// dimension is a multiple of 256 (K-quant super-block), Q5_0 otherwise
/// (32-element blocks), `None` if neither divides.
fn int4_target(cols: usize) -> Option<GgmlDType> {
    if cols.is_multiple_of(256) {
        Some(GgmlDType::Q4K)
    } else if cols.is_multiple_of(32) {
        Some(GgmlDType::Q5_0)
    } else {
        None
    }
}

/// Re-quantize a Q8_0 weight tensor to Q4_K / Q5_0 at load time. The result is
/// consumed directly by the native kernels (`gemm`), so no extra file format
/// is involved: the GGUF download stays Q8_0 (available for every model) and
/// the process keeps the smaller int4 copy in RAM.
fn requant_weights(qt: QTensor, name: &str) -> Result<QTensor> {
    if qt.dtype() != GgmlDType::Q8_0 || int4_mode() == Int4Mode::Off {
        return Ok(qt);
    }
    let dims = qt.shape().dims().to_vec();
    let (rows, cols) = match dims.as_slice() {
        [r, c] => (*r, *c),
        _ => {
            let real: Vec<usize> = dims.iter().copied().filter(|&d| d != 1).collect();
            match real.as_slice() {
                [r, c] => (*r, *c),
                _ => return Ok(qt),
            }
        }
    };
    if rows * cols < INT4_MIN_ELEMS {
        return Ok(qt);
    }
    let Some(target) = int4_target(cols) else {
        return Ok(qt);
    };
    let f = qt
        .dequantize(&Device::Cpu)
        .with_context(|| format!("dequantize {name}"))?;
    let q = QTensor::quantize(&f, target)
        .with_context(|| format!("requantize {name} to {target:?}"))?;
    Ok(q)
}

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

/// Linear layer `y = x Wᵀ (+ b)` on flat `[rows, in]` f32 buffers.
///
/// Q8_0, Q4_K, Q6_K and Q5_0 weights run through the native GEMM kernels in
/// [`gemm`]; any other quant type goes through **mistral.rs**' `GgufMatMul`
/// (candle `QMatMul` backend) as a fallback.
enum Linear {
    Q8 {
        mat: Q8Mat,
        bias: Option<Vec<f32>>,
    },
    Q4K {
        mat: Q4KMat,
        bias: Option<Vec<f32>>,
    },
    Q6K {
        mat: Q6KMat,
        bias: Option<Vec<f32>>,
    },
    Q5_0 {
        mat: Q5_0Mat,
        bias: Option<Vec<f32>>,
    },
    Mistral(Box<GgufMatMul>),
}

impl Linear {
    fn load(g: &mut Gguf, w_name: &str, b_name: Option<&str>) -> Result<Self> {
        let qt = g.qtensor(w_name)?;
        let bias = match b_name {
            Some(name) => g.opt_vec(name)?,
            None => None,
        };
        let qt = requant_weights(qt, w_name)?;
        match qt.dtype() {
            GgmlDType::Q8_0 => {
                let mat =
                    Q8Mat::from_qtensor(&qt).with_context(|| format!("Q8_0 weights {w_name}"))?;
                return Ok(Linear::Q8 { mat, bias });
            }
            GgmlDType::Q4K => {
                let mat =
                    Q4KMat::from_qtensor(&qt).with_context(|| format!("Q4_K weights {w_name}"))?;
                return Ok(Linear::Q4K { mat, bias });
            }
            GgmlDType::Q6K => {
                let mat =
                    Q6KMat::from_qtensor(&qt).with_context(|| format!("Q6_K weights {w_name}"))?;
                return Ok(Linear::Q6K { mat, bias });
            }
            GgmlDType::Q5_0 => {
                let mat =
                    Q5_0Mat::from_qtensor(&qt).with_context(|| format!("Q5_0 weights {w_name}"))?;
                return Ok(Linear::Q5_0 { mat, bias });
            }
            _ => {}
        }
        // Other quant types: keep the mistralrs-quant layer (bias folded inside).
        let b_tensor = match &bias {
            Some(v) => Some(Tensor::from_vec(v.clone(), v.len(), &Device::Cpu)?),
            None => None,
        };
        let layer = GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight: Arc::new(qt),
            b: b_tensor,
        })
        .with_context(|| format!("mistralrs-quant layer {w_name}"))?;
        Ok(Linear::Mistral(Box::new(layer)))
    }

    fn forward(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        trace::timed(trace::LINEAR, || match self {
            Linear::Q8 { mat, bias } => {
                let mut out = vec![0f32; rows * mat.rows];
                mat.gemm(x, rows, bias.as_deref(), &mut out);
                Ok(out)
            }
            Linear::Q4K { mat, bias } => {
                let mut out = vec![0f32; rows * mat.rows];
                mat.gemm(x, rows, bias.as_deref(), &mut out);
                Ok(out)
            }
            Linear::Q6K { mat, bias } => {
                let mut out = vec![0f32; rows * mat.rows];
                mat.gemm(x, rows, bias.as_deref(), &mut out);
                Ok(out)
            }
            Linear::Q5_0 { mat, bias } => {
                let mut out = vec![0f32; rows * mat.rows];
                mat.gemm(x, rows, bias.as_deref(), &mut out);
                Ok(out)
            }
            Linear::Mistral(layer) => {
                let k = x.len() / rows.max(1);
                let xt = Tensor::from_vec(x.to_vec(), (rows, k), &Device::Cpu)?;
                let y = layer.forward(&xt)?;
                Ok(y.flatten_all()?.to_vec1::<f32>()?)
            }
        })
    }
}

/// LayerNorm with f32 weight (and optional bias).
struct LayerNorm {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    eps: f32,
}

impl LayerNorm {
    fn load(g: &mut Gguf, w_name: &str, b_name: Option<&str>, eps: f32) -> Result<Self> {
        let weight = g.vec(w_name).with_context(|| format!("tensor {w_name}"))?;
        let bias = match b_name {
            Some(name) => g.opt_vec(name)?,
            None => None,
        };
        Ok(Self { weight, bias, eps })
    }

    fn forward(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        let cols = self.weight.len();
        ops::layer_norm(
            x,
            rows,
            cols,
            &self.weight,
            self.bias.as_deref(),
            self.eps,
            out,
        );
    }
}

// ---------------------------------------------------------------------------
// XLM-R / BERT cross-encoder (mmarco-mMiniLMv2-L12)
// ---------------------------------------------------------------------------

struct BertLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    /// LayerNorm after the attention residual (`attn_output_norm`).
    attn_norm: LayerNorm,
    ffn_up: Linear,
    ffn_down: Linear,
    /// LayerNorm after the FFN residual (`layer_output_norm`).
    ffn_norm: LayerNorm,
}

struct BertModel {
    token_embd: QuantEmbedding,
    position_embd: Vec<f32>,
    token_type_embd: Vec<f32>,
    emb_norm: LayerNorm,
    layers: Vec<BertLayer>,
    cls: Linear,
    cls_out_w: Vec<f32>,
    cls_out_b: f32,
    heads: usize,
    head_dim: usize,
    hidden: usize,
}

impl BertModel {
    fn load(g: &mut Gguf, cfg: &serde_json::Value) -> Result<Self> {
        let hidden = cfg["hidden_size"].as_u64().unwrap_or(384) as usize;
        let layers_n = cfg["num_hidden_layers"].as_u64().unwrap_or(12) as usize;
        let heads = cfg["num_attention_heads"].as_u64().unwrap_or(12) as usize;
        let eps = cfg["layer_norm_eps"].as_f64().unwrap_or(1e-5) as f32;
        if !hidden.is_multiple_of(heads) {
            bail!("hidden_size {hidden} is not divisible by num_attention_heads {heads}");
        }
        let token_embd = QuantEmbedding::new(&g.qtensor("token_embd.weight")?)?;
        let position_embd = g.vec("position_embd.weight")?;
        let token_type_embd = g.vec("token_types.weight")?;
        let emb_norm = LayerNorm::load(
            g,
            "token_embd_norm.weight",
            Some("token_embd_norm.bias"),
            eps,
        )?;
        let mut layers = Vec::with_capacity(layers_n);
        for i in 0..layers_n {
            let p = format!("blk.{i}");
            layers.push(BertLayer {
                q: Linear::load(
                    g,
                    &format!("{p}.attn_q.weight"),
                    Some(&format!("{p}.attn_q.bias")),
                )?,
                k: Linear::load(
                    g,
                    &format!("{p}.attn_k.weight"),
                    Some(&format!("{p}.attn_k.bias")),
                )?,
                v: Linear::load(
                    g,
                    &format!("{p}.attn_v.weight"),
                    Some(&format!("{p}.attn_v.bias")),
                )?,
                out: Linear::load(
                    g,
                    &format!("{p}.attn_output.weight"),
                    Some(&format!("{p}.attn_output.bias")),
                )?,
                attn_norm: LayerNorm::load(
                    g,
                    &format!("{p}.attn_output_norm.weight"),
                    Some(&format!("{p}.attn_output_norm.bias")),
                    eps,
                )?,
                ffn_up: Linear::load(
                    g,
                    &format!("{p}.ffn_up.weight"),
                    Some(&format!("{p}.ffn_up.bias")),
                )?,
                ffn_down: Linear::load(
                    g,
                    &format!("{p}.ffn_down.weight"),
                    Some(&format!("{p}.ffn_down.bias")),
                )?,
                ffn_norm: LayerNorm::load(
                    g,
                    &format!("{p}.layer_output_norm.weight"),
                    Some(&format!("{p}.layer_output_norm.bias")),
                    eps,
                )?,
            });
        }
        let cls = Linear::load(g, "cls.weight", Some("cls.bias"))?;
        let cls_out_w = g.vec("cls.output.weight")?;
        let cls_out_b = g.vec("cls.output.bias")?[0];
        Ok(Self {
            token_embd,
            position_embd,
            token_type_embd,
            emb_norm,
            layers,
            cls,
            cls_out_w,
            cls_out_b,
            heads,
            head_dim: hidden / heads,
            hidden,
        })
    }

    fn forward(&self, ids: &[u32], lens: &[usize], b: usize, t: usize) -> Result<Vec<f32>> {
        let rows = b * t;
        let hidden = self.hidden;
        let mut x = self.token_embd.lookup(ids)?; // [rows, hidden]
        for r in 0..rows {
            let pos = r % t;
            let pe = &self.position_embd[pos * hidden..(pos + 1) * hidden];
            let row = &mut x[r * hidden..(r + 1) * hidden];
            for j in 0..hidden {
                row[j] += pe[j] + self.token_type_embd[j];
            }
        }
        let mut normed = vec![0f32; rows * hidden];
        trace::timed(trace::NORM, || self.emb_norm.forward(&x, rows, &mut normed));
        let mut x = normed;

        for layer in &self.layers {
            let q = layer.q.forward(&x, rows)?;
            let k = layer.k.forward(&x, rows)?;
            let v = layer.v.forward(&x, rows)?;
            let mut ctx = vec![0f32; rows * hidden];
            trace::timed(trace::ATTN, || {
                ops::bert_attention(&q, &k, &v, lens, b, t, self.heads, self.head_dim, &mut ctx)
            });
            let o = layer.out.forward(&ctx, rows)?;
            // Post-LN: x = LN(x + o)
            let mut res = x;
            for (a, b_) in res.iter_mut().zip(&o) {
                *a += *b_;
            }
            let mut after_norm = vec![0f32; rows * hidden];
            trace::timed(trace::NORM, || {
                layer.attn_norm.forward(&res, rows, &mut after_norm)
            });
            let mut up = layer.ffn_up.forward(&after_norm, rows)?;
            trace::timed(trace::ACT, || ops::gelu_inplace(&mut up));
            let down = layer.ffn_down.forward(&up, rows)?;
            for (a, b_) in after_norm.iter_mut().zip(&down) {
                *a += *b_;
            }
            let mut out = vec![0f32; rows * hidden];
            trace::timed(trace::NORM, || {
                layer.ffn_norm.forward(&after_norm, rows, &mut out)
            });
            x = out;
        }

        // Classification head: CLS token → dense → tanh → linear.
        let mut cls_in = vec![0f32; b * hidden];
        for bi in 0..b {
            let row = bi * t;
            cls_in[bi * hidden..(bi + 1) * hidden]
                .copy_from_slice(&x[row * hidden..(row + 1) * hidden]);
        }
        let mut dense = trace::timed(trace::HEAD, || self.cls.forward(&cls_in, b))?;
        for v in dense.iter_mut() {
            *v = v.tanh();
        }
        let mut logits = vec![0f32; b];
        for (bi, logit) in logits.iter_mut().enumerate() {
            let row = &dense[bi * hidden..(bi + 1) * hidden];
            *logit = row
                .iter()
                .zip(&self.cls_out_w)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                + self.cls_out_b;
        }
        Ok(logits)
    }
}

// ---------------------------------------------------------------------------
// ModernBERT cross-encoder (ru-reranker-edge-150m)
// ---------------------------------------------------------------------------

struct ModernLayer {
    /// `None` on layer 0 when `skip_first_prenorm` is set (GGUF omits `blk.0.attn_norm`).
    attn_norm: Option<LayerNorm>,
    wqkv: Linear,
    wo: Linear,
    ffn_norm: LayerNorm,
    /// Fused `[gate | up]` projection (first half goes through GELU, second is the gate).
    ffn_up: Linear,
    ffn_down: Linear,
    global: bool,
}

struct ModernModel {
    token_embd: QuantEmbedding,
    emb_norm: LayerNorm,
    layers: Vec<ModernLayer>,
    output_norm: LayerNorm,
    cls_dense: Linear,
    cls_norm: LayerNorm,
    cls_out_w: Vec<f32>,
    cls_out_b: f32,
    heads: usize,
    head_dim: usize,
    hidden: usize,
    ffn: usize,
    window: usize,
    theta_global: f64,
    theta_local: f64,
    /// `classifier_pooling: "mean"` (lupe) instead of CLS (edge).
    pooling_mean: bool,
}

impl ModernModel {
    fn load(g: &mut Gguf, cfg: &serde_json::Value) -> Result<Self> {
        let hidden = cfg["hidden_size"].as_u64().unwrap_or(768) as usize;
        let layers_n = cfg["num_hidden_layers"].as_u64().unwrap_or(22) as usize;
        let heads = cfg["num_attention_heads"].as_u64().unwrap_or(12) as usize;
        let ffn = cfg["intermediate_size"].as_u64().unwrap_or(1152) as usize;
        let eps = cfg["norm_eps"].as_f64().unwrap_or(1e-5) as f32;
        let local_attention = cfg["local_attention"].as_u64().unwrap_or(256) as usize;
        let global_every = cfg["global_attn_every_n_layers"].as_u64().unwrap_or(3) as usize;
        // HF checkpoints spell out which layers are global (`layer_types[i] ==
        // "full_attention"`, i.e. layer 0, 3, 6, ...); fall back to the period.
        let layer_types: Vec<String> = cfg["layer_types"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        if !hidden.is_multiple_of(heads) {
            bail!("hidden_size {hidden} is not divisible by num_attention_heads {heads}");
        }
        let pooling = cfg["classifier_pooling"].as_str().unwrap_or("cls");
        let pooling_mean = match pooling {
            "cls" => false,
            "mean" => true,
            other => bail!("unsupported classifier_pooling {other:?} (CLS or mean)"),
        };
        let theta_global = cfg["global_rope_theta"]
            .as_f64()
            .or_else(|| cfg["rope_parameters"]["full_attention"]["rope_theta"].as_f64())
            .or_else(|| cfg["rotary_emb_base"].as_f64())
            .unwrap_or(160000.0);
        let theta_local = cfg["local_rope_theta"]
            .as_f64()
            .or_else(|| cfg["rope_parameters"]["sliding_attention"]["rope_theta"].as_f64())
            .or_else(|| cfg["local_attn_rotary_emb_base"].as_f64())
            .unwrap_or(10000.0);

        let token_embd = QuantEmbedding::new(&g.qtensor("token_embd.weight")?)?;
        let emb_norm = LayerNorm::load(
            g,
            "token_embd_norm.weight",
            Some("token_embd_norm.bias"),
            eps,
        )?;
        // Layer 0 has no pre-attention LayerNorm (`attn_norm` = identity) when
        // the checkpoint sets `skip_first_prenorm`.
        let skip_first = !g.has("blk.0.attn_norm.weight");
        let mut layers = Vec::with_capacity(layers_n);
        for i in 0..layers_n {
            let p = format!("blk.{i}");
            let attn_norm = if i == 0 && skip_first {
                None
            } else {
                Some(LayerNorm::load(
                    g,
                    &format!("{p}.attn_norm.weight"),
                    Some(&format!("{p}.attn_norm.bias")),
                    eps,
                )?)
            };
            let wqkv = Linear::load(g, &format!("{p}.attn_qkv.weight"), None)?;
            let wo = Linear::load(g, &format!("{p}.attn_output.weight"), None)?;
            let ffn_norm = LayerNorm::load(
                g,
                &format!("{p}.ffn_norm.weight"),
                Some(&format!("{p}.ffn_norm.bias")),
                eps,
            )?;
            let ffn_up = Linear::load(g, &format!("{p}.ffn_up.weight"), None)?;
            let ffn_down = Linear::load(g, &format!("{p}.ffn_down.weight"), None)?;
            let global = match layer_types.get(i) {
                Some(t) => t == "full_attention",
                None => global_every > 0 && i % global_every == 0,
            };
            layers.push(ModernLayer {
                attn_norm,
                wqkv,
                wo,
                ffn_norm,
                ffn_up,
                ffn_down,
                global,
            });
        }
        let output_norm = LayerNorm::load(g, "output_norm.weight", Some("output_norm.bias"), eps)?;
        let cls_dense = Linear::load(g, "cls.weight", None)?;
        let cls_norm = LayerNorm::load(g, "cls.norm.weight", None, eps)?;
        let cls_out_w = g.vec("cls.output.weight")?;
        let cls_out_b = g.vec("cls.output.bias")?[0];
        if cls_out_w.len() != hidden {
            bail!(
                "cls.output.weight has {} values, expected {hidden}",
                cls_out_w.len()
            );
        }
        Ok(Self {
            token_embd,
            emb_norm,
            layers,
            output_norm,
            cls_dense,
            cls_norm,
            cls_out_w,
            cls_out_b,
            heads,
            head_dim: hidden / heads,
            hidden,
            ffn,
            // HF masks `|q - k| <= sliding_window` with sliding_window = local_attention / 2.
            window: (local_attention / 2).max(1),
            theta_global,
            theta_local,
            pooling_mean,
        })
    }

    fn forward(&self, ids: &[u32], lens: &[usize], b: usize, t: usize) -> Result<Vec<f32>> {
        let rows = b * t;
        let hidden = self.hidden;
        let tok = self.token_embd.lookup(ids)?;
        let mut x = vec![0f32; rows * hidden];
        trace::timed(trace::NORM, || self.emb_norm.forward(&tok, rows, &mut x));

        let (cos_g, sin_g) = ops::rope_tables(t, self.head_dim, self.theta_global);
        let (cos_l, sin_l) = ops::rope_tables(t, self.head_dim, self.theta_local);

        for layer in &self.layers {
            let mut pre = vec![0f32; rows * hidden];
            let h: &[f32] = match &layer.attn_norm {
                Some(norm) => {
                    trace::timed(trace::NORM, || norm.forward(&x, rows, &mut pre));
                    &pre
                }
                None => &x,
            };
            let mut qkv = layer.wqkv.forward(h, rows)?; // [rows, 3*hidden]
            let (cos, sin) = if layer.global {
                (&cos_g, &sin_g)
            } else {
                (&cos_l, &sin_l)
            };
            trace::timed(trace::ROPE, || {
                ops::rope_qkv_inplace(&mut qkv, rows, t, self.heads, self.head_dim, cos, sin)
            });
            let mut ctx = vec![0f32; rows * hidden];
            let window = if layer.global {
                None
            } else {
                Some(self.window)
            };
            trace::timed(trace::ATTN, || {
                ops::modern_attention(
                    &qkv,
                    lens,
                    b,
                    t,
                    self.heads,
                    self.head_dim,
                    window,
                    &mut ctx,
                )
            });
            let o = layer.wo.forward(&ctx, rows)?;
            for (a, b_) in x.iter_mut().zip(&o) {
                *a += *b_;
            }
            // MLP: pre-norm → fused up (GELU on first half × second half) → down.
            let mut h2 = vec![0f32; rows * hidden];
            trace::timed(trace::NORM, || layer.ffn_norm.forward(&x, rows, &mut h2));
            let up = layer.ffn_up.forward(&h2, rows)?; // [rows, 2*ffn]
            let mut gated = vec![0f32; rows * self.ffn];
            trace::timed(trace::ACT, || {
                ops::gelu_gate(&up, rows, self.ffn, &mut gated)
            });
            let down = layer.ffn_down.forward(&gated, rows)?;
            for (a, b_) in x.iter_mut().zip(&down) {
                *a += *b_;
            }
        }
        let mut final_x = vec![0f32; rows * hidden];
        trace::timed(trace::NORM, || {
            self.output_norm.forward(&x, rows, &mut final_x)
        });

        // Classification head: pooled representation → dense → GELU → LayerNorm → linear.
        // CLS pooling takes token 0; mean pooling averages the real (non-padding)
        // tokens of each pair, matching HF's `classifier_pooling: "mean"`.
        let mut cls_in = vec![0f32; b * hidden];
        for bi in 0..b {
            let dst = &mut cls_in[bi * hidden..(bi + 1) * hidden];
            if self.pooling_mean {
                let len = lens[bi].clamp(1, t);
                let base = bi * t;
                for j in 0..hidden {
                    let mut sum = 0f32;
                    for k in 0..len {
                        sum += final_x[(base + k) * hidden + j];
                    }
                    dst[j] = sum / len as f32;
                }
            } else {
                let row = bi * t;
                dst.copy_from_slice(&final_x[row * hidden..(row + 1) * hidden]);
            }
        }
        let mut dense = trace::timed(trace::HEAD, || self.cls_dense.forward(&cls_in, b))?;
        trace::timed(trace::ACT, || ops::gelu_inplace(&mut dense));
        let mut normed = vec![0f32; b * hidden];
        trace::timed(trace::NORM, || {
            self.cls_norm.forward(&dense, b, &mut normed)
        });
        let mut logits = vec![0f32; b];
        for (bi, logit) in logits.iter_mut().enumerate() {
            let row = &normed[bi * hidden..(bi + 1) * hidden];
            *logit = row
                .iter()
                .zip(&self.cls_out_w)
                .map(|(a, b)| a * b)
                .sum::<f32>()
                + self.cls_out_b;
        }
        Ok(logits)
    }
}

// ---------------------------------------------------------------------------
// Reranker facade
// ---------------------------------------------------------------------------

enum Arch {
    Bert(BertModel),
    Modern(ModernModel),
}

/// Tokenizer front end: the compact Unigram encoder for XLM-R vocabularies
/// (mmarco), or the HF `tokenizers` pipeline (BPE models such as edge, and
/// any file the compact parser does not recognise).
enum Encoder {
    /// Boxed: `FastTokenizer` is ~248 bytes, `Tokenizer` is a pointer —
    /// boxing keeps the enum small (clippy::large_enum_variant).
    Fast(Box<FastTokenizer>),
    Slow(Tokenizer),
}

/// Loaded cross-encoder: tokenizer + quantized weights.
pub struct Reranker {
    kind: ModelKind,
    encoder: Encoder,
    pad_id: u32,
    max_length: usize,
    arch: Arch,
    /// Universal GPU backend (feature `vulkan`); `None` → CPU path.
    #[cfg(feature = "vulkan")]
    gpu: Option<gpu::GpuEngine>,
}

/// `FASTSEARCH_RERANK_GPU`: `off|0|false|no|cpu` disables the GPU backend;
/// anything else (including the default) tries it and falls back to CPU.
#[cfg(feature = "vulkan")]
fn gpu_enabled() -> bool {
    !matches!(
        std::env::var("FASTSEARCH_RERANK_GPU")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "off" | "0" | "false" | "no" | "cpu"
    )
}

impl Reranker {
    /// Load a model from [`models_dir`]/<kind> (all files must already exist).
    pub fn load(kind: ModelKind) -> Result<Self> {
        let dir = models_dir().join(kind.dir_name());
        let gguf_path = dir.join("model.gguf");
        let tok_path = dir.join("tokenizer.json");
        if !file_ready(&gguf_path) || !file_ready(&tok_path) {
            bail!(
                "model {} is not downloaded: missing files in {} (run ensure_model / first server request downloads it)",
                kind.label(),
                dir.display()
            );
        }
        let cfg: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.join("config.json")).context("read config.json")?,
        )
        .context("parse config.json")?;
        let pad_id = cfg["pad_token_id"].as_u64().unwrap_or(0) as u32;
        // XLM-R Unigram vocabularies (250k tokens) are parsed into a flat
        // byte trie; `tokenizers` builds an AHashMap trie that costs ~250 MB.
        // Anything the compact parser does not recognise uses `tokenizers`.
        let encoder = match kind {
            ModelKind::MMARCO => match FastTokenizer::from_file(&tok_path) {
                Ok(ft) => Encoder::Fast(Box::new(ft)),
                Err(_) => Encoder::Slow(
                    tokenizers::from_file(&tok_path).map_err(|e| anyhow!("tokenizer load: {e}"))?,
                ),
            },
            _ => Encoder::Slow(
                tokenizers::from_file(&tok_path).map_err(|e| anyhow!("tokenizer load: {e}"))?,
            ),
        };
        let mut g = Gguf::open(&gguf_path)?;
        let arch_name = g
            .content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_default();
        let arch = match arch_name.as_str() {
            "modern-bert" => Arch::Modern(ModernModel::load(&mut g, &cfg)?),
            "bert" | "xlm-roberta" | "roberta" => Arch::Bert(BertModel::load(&mut g, &cfg)?),
            other => bail!(
                "unsupported GGUF architecture {other:?} in {}",
                gguf_path.display()
            ),
        };
        // Optional GPU backend (`--features vulkan`): strictly an acceleration
        // layer — any failure (no adapter, unsupported model, limits) leaves
        // the CPU engine in place. Its weights are int4 like the default CPU
        // path, so `FASTSEARCH_RERANK_INT4=off` (Q8_0) keeps the CPU engine.
        #[cfg(feature = "vulkan")]
        let gpu = if !gpu_enabled() {
            None
        } else if int4_mode() == Int4Mode::Off {
            eprintln!("[fastsearch] rerank GPU backend uses int4 weights; FASTSEARCH_RERANK_INT4=off keeps the CPU Q8 path");
            None
        } else if matches!(arch, Arch::Modern(_)) {
            match gpu::GpuEngine::new(&gguf_path, &cfg) {
                Ok(engine) => {
                    eprintln!("[fastsearch] rerank GPU backend: {}", engine.info());
                    Some(engine)
                }
                Err(err) => {
                    eprintln!("[fastsearch] rerank GPU unavailable ({err:#}); using CPU");
                    None
                }
            }
        } else {
            eprintln!(
                "[fastsearch] rerank GPU backend supports ModernBERT only; {} runs on CPU",
                kind.label()
            );
            None
        };
        release_free_pages();
        Ok(Self {
            kind,
            encoder,
            pad_id,
            max_length: 512,
            arch,
            #[cfg(feature = "vulkan")]
            gpu,
        })
    }

    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// Label for tool output: base label plus the actual in-memory weight format
    /// (or the GPU backend, when the forward pass runs on the GPU).
    pub fn report_label(&self) -> String {
        #[cfg(feature = "vulkan")]
        if let Some(g) = &self.gpu {
            if g.is_active() {
                return format!("{} [GPU: {} · int4 weights]", self.kind.label(), g.info());
            }
        }
        let fmt = match int4_mode() {
            Int4Mode::Off => "GGUF Q8_0",
            Int4Mode::Weights => "int4 Q4_K/Q5_0 weights, Q8_0 embedding",
            Int4Mode::All => "int4 Q4_K/Q5_0 weights + embedding",
        };
        format!("{} [{fmt}]", self.kind.label())
    }

    /// Tokenize `(query, doc)` pairs, truncate to `max_length`; returns flat
    /// ids padded with `pad_id` to `[b, t]` plus the real length of each pair.
    fn encode(&self, query: &str, docs: &[String]) -> Result<(Vec<u32>, Vec<usize>, usize, usize)> {
        if let Encoder::Fast(ft) = &self.encoder {
            let b = docs.len();
            let mut flat: Vec<u32> = Vec::new();
            let mut spans: Vec<(usize, usize)> = Vec::with_capacity(b);
            let mut lens: Vec<usize> = Vec::with_capacity(b);
            let mut t = 1usize;
            for doc in docs {
                let ids = ft.encode_pair(query, doc, self.max_length);
                let len = ids.len().min(self.max_length);
                spans.push((flat.len(), len));
                flat.extend_from_slice(&ids[..len]);
                lens.push(len);
                t = t.max(len);
            }
            let mut ids = vec![self.pad_id; b * t];
            for (bi, &(off, len)) in spans.iter().enumerate() {
                ids[bi * t..bi * t + len].copy_from_slice(&flat[off..off + len]);
            }
            return Ok((ids, lens, b, t));
        }
        let Encoder::Slow(tokenizer) = &self.encoder else {
            unreachable!()
        };
        let mut pairs: Vec<(String, String)> = Vec::with_capacity(docs.len());
        for doc in docs {
            pairs.push((query.to_string(), doc.clone()));
        }
        let options = EncodeOptions::default()
            .without_padding()
            .with_truncation(TruncationParams::new(self.max_length));
        let encodings = tokenizer
            .encode(pairs, &options)
            .wait()
            .map_err(|e| anyhow!("tokenize: {e}"))?;
        let b = encodings.len();
        let lens: Vec<usize> = encodings
            .iter()
            .map(|e| e.ids().len().min(self.max_length))
            .collect();
        let t = lens.iter().copied().max().unwrap_or(0).max(1);
        let mut ids = vec![self.pad_id; b * t];
        for (bi, enc) in encodings.iter().enumerate() {
            let len = lens[bi];
            ids[bi * t..bi * t + len].copy_from_slice(&enc.ids()[..len]);
        }
        Ok((ids, lens, b, t))
    }

    /// Score every document against the query (higher = more relevant).
    ///
    /// Documents are grouped into length buckets (longest first, 0.6× cut-off)
    /// and each bucket runs as one padded batch, so a long passage does not
    /// inflate the sequence length of short snippets.
    pub fn score(&self, query: &str, docs: &[String]) -> Result<Vec<f32>> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        trace::reset();
        let started = Instant::now();
        let (ids, lens, b, t) = trace::timed(trace::TOK, || self.encode(query, docs))?;
        let mut order: Vec<usize> = (0..b).collect();
        order.sort_by(|&a, &c| lens[c].cmp(&lens[a]).then(a.cmp(&c)));
        let mut scores = vec![0f32; b];
        let mut total_tokens = 0usize;
        let mut i = 0;
        while i < b {
            let group_max = lens[order[i]].max(1);
            let threshold = ((group_max as f32) * 0.6).ceil() as usize;
            let mut end = i + 1;
            while end < b && lens[order[end]] >= threshold {
                end += 1;
            }
            let gb = end - i;
            let gt = order[i..end]
                .iter()
                .map(|&d| lens[d])
                .max()
                .unwrap_or(1)
                .max(1);
            let mut gids = vec![self.pad_id; gb * gt];
            let mut glens = Vec::with_capacity(gb);
            for (k, &doc_idx) in order[i..end].iter().enumerate() {
                let len = lens[doc_idx];
                gids[k * gt..k * gt + len].copy_from_slice(&ids[doc_idx * t..doc_idx * t + len]);
                glens.push(len);
            }
            // GPU path (feature `vulkan`): accelerate the bucket, falling back
            // to the CPU forward pass if the device is unavailable or errors.
            #[cfg(feature = "vulkan")]
            let gpu_out: Option<Vec<f32>> = match (&self.gpu, &self.arch) {
                (Some(g), Arch::Modern(_)) if g.is_active() => {
                    match g.score_chunked(&gids, &glens, gb, gt) {
                        Ok(v) => Some(v),
                        Err(err) => {
                            eprintln!("[fastsearch] rerank GPU batch failed ({err:#}); falling back to CPU");
                            None
                        }
                    }
                }
                _ => None,
            };
            #[cfg(not(feature = "vulkan"))]
            let gpu_out: Option<Vec<f32>> = None;
            let logits = match gpu_out {
                Some(v) => v,
                None => match &self.arch {
                    Arch::Bert(m) => m.forward(&gids, &glens, gb, gt),
                    Arch::Modern(m) => m.forward(&gids, &glens, gb, gt),
                }
                .context("forward pass")?,
            };
            for (k, &doc_idx) in order[i..end].iter().enumerate() {
                scores[doc_idx] = logits[k];
            }
            total_tokens += gb * gt;
            i = end;
        }
        trace::dump(
            self.kind.label(),
            started.elapsed().as_secs_f64() * 1000.0,
            total_tokens,
        );
        Ok(scores)
    }
}

// ---------------------------------------------------------------------------
// Server-side policy: env switch, lazy load, per-engine lock, timeout
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RerankMode {
    Off,
    Auto,
    Fixed(ModelKind),
}

/// Parse the `FASTSEARCH_RERANK` value: `off|0|false|no` (default),
/// `auto|on|1|true` (one multilingual model for every query language), or an
/// explicit model name (`edge`, `mmarco`, `lupe`, ...).
pub fn parse_mode(raw: &str) -> RerankMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "off" | "0" | "false" | "no" => RerankMode::Off,
        "auto" | "on" | "1" | "true" => RerankMode::Auto,
        other => match ModelKind::parse(other) {
            Some(kind) => RerankMode::Fixed(kind),
            None => RerankMode::Off,
        },
    }
}

pub fn mode_from_env() -> RerankMode {
    parse_mode(&std::env::var("FASTSEARCH_RERANK").unwrap_or_default())
}

/// Pure policy: env mode + per-request flag → effective stage on/off.
/// `Some(true/false)` overrides the env; `None` follows it.
pub fn rerank_enabled(mode: RerankMode, flag: Option<bool>) -> bool {
    match flag {
        Some(v) => v,
        None => mode != RerankMode::Off,
    }
}

/// Per-request switch: `Some(true)` forces the stage on (`auto` model unless
/// `FASTSEARCH_RERANK` names a specific one), `Some(false)` disables it for
/// this request, `None` follows the `FASTSEARCH_RERANK` env policy.
pub fn rerank_requested(flag: Option<bool>) -> bool {
    rerank_enabled(mode_from_env(), flag)
}

fn rerank_top_from_env() -> usize {
    std::env::var("FASTSEARCH_RERANK_TOP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(2, 30))
        .unwrap_or(12)
}

fn rerank_timeout_from_env() -> Duration {
    let ms = std::env::var("FASTSEARCH_RERANK_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|v| *v >= 20)
        .unwrap_or(800);
    Duration::from_millis(ms)
}

/// How long a request waits for a busy model slot before giving up and
/// keeping the engine order (`FASTSEARCH_RERANK_WAIT_MS`, default 250 ms;
/// 0 = skip immediately when the model is busy).
fn rerank_wait_from_env() -> Duration {
    let ms = std::env::var("FASTSEARCH_RERANK_WAIT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(250);
    Duration::from_millis(ms.min(5_000))
}

/// Outcome of a rerank pass, reported in the tool output.
#[derive(Clone, Debug)]
pub struct RerankReport {
    pub model: String,
    pub scored: usize,
    pub ms: u64,
}

struct EngineSlot {
    loaded: Mutex<Option<Arc<Reranker>>>,
    busy: AtomicBool,
    /// Serializes cold loads (startup prewarm vs. the first request) so the
    /// model is parsed and the GPU initialized only once.
    load_lock: tokio::sync::Mutex<()>,
}

/// Releases the per-model busy flag on drop, so a cancelled request future
/// (client disconnect, outer timeout) cannot leave the model stuck busy.
struct BusyGuard(&'static EngineSlot);

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.0.busy.store(false, Ordering::Release);
    }
}

fn slot(kind: ModelKind) -> &'static EngineSlot {
    static SLOTS: OnceLock<Mutex<HashMap<ModelKind, &'static EngineSlot>>> = OnceLock::new();
    let map = SLOTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.entry(kind).or_insert_with(|| {
        Box::leak(Box::new(EngineSlot {
            loaded: Mutex::new(None),
            busy: AtomicBool::new(false),
            load_lock: tokio::sync::Mutex::const_new(()),
        }))
    })
}

/// Release a loaded model (next use reloads it). Returns true if it was loaded.
pub fn unload(kind: ModelKind) -> bool {
    let s = slot(kind);
    let mut guard = s.loaded.lock().unwrap_or_else(|e| e.into_inner());
    guard.take().is_some()
}

async fn loaded_engine(client: &reqwest::Client, kind: ModelKind) -> Result<Arc<Reranker>> {
    let s = slot(kind);
    {
        let guard = s.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(engine) = guard.as_ref() {
            return Ok(engine.clone());
        }
    }
    // A startup prewarm and the first request can race here; serialize cold
    // loads so the weights are parsed and the GPU initialized only once.
    let _loading = s.load_lock.lock().await;
    {
        let guard = s.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(engine) = guard.as_ref() {
            return Ok(engine.clone());
        }
    }
    ensure_model(client, kind).await?;
    let engine = tokio::task::spawn_blocking(move || Reranker::load(kind))
        .await
        .map_err(|e| anyhow!("rerank load task: {e}"))??;
    let engine = Arc::new(engine);
    let mut guard = s.loaded.lock().unwrap_or_else(|e| e.into_inner());
    Ok(guard.get_or_insert_with(|| engine.clone()).clone())
}

/// Start loading the rerank model (and, with the `vulkan` feature, the GPU
/// backend) in the background at server startup so the first search does not
/// pay the cold-load cost (~1.5–2 s on Apple M4). Enabled whenever
/// `FASTSEARCH_RERANK` is not `off`; set `FASTSEARCH_RERANK_PREWARM=0|off|
/// false|no` to disable.
pub fn maybe_prewarm() {
    let mode = mode_from_env();
    if mode == RerankMode::Off {
        return;
    }
    let disabled = matches!(
        std::env::var("FASTSEARCH_RERANK_PREWARM")
            .ok()
            .as_deref()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false" | "no")
    );
    if disabled {
        return;
    }
    tokio::spawn(async move {
        let kind = match mode_from_env() {
            RerankMode::Auto => ModelKind::for_lang("ru"),
            RerankMode::Fixed(kind) => kind,
            RerankMode::Off => return,
        };
        let started = Instant::now();
        match loaded_engine(crate::http::client("en"), kind).await {
            Ok(engine) => eprintln!(
                "[fastsearch] rerank prewarmed in {} ms: {}",
                started.elapsed().as_millis(),
                engine.report_label()
            ),
            Err(err) => eprintln!("[fastsearch] rerank prewarm failed: {err:#}"),
        }
    });
}

/// Text of a search result as seen by the reranker (title + short snippet).
fn result_text(result: &SearchResult) -> String {
    let snippet: String = result.snippet.chars().take(300).collect();
    if snippet.is_empty() {
        result.title.clone()
    } else {
        format!("{}. {}", result.title.trim(), snippet.trim())
    }
}

/// Rerank the top of `results` in place (best first). Returns `None` when
/// reranking is off, the model is busy, or the stage timed out / failed — in
/// all those cases the original engine order is kept unchanged.
///
/// `flag` is the per-request switch: `Some(true)` enables reranking even when
/// `FASTSEARCH_RERANK` is off (`auto` model unless the env names a model),
/// `Some(false)` disables it for this request, `None` follows the env policy.
pub async fn maybe_rerank(
    client: &reqwest::Client,
    query: &str,
    lang: &str,
    results: &mut [SearchResult],
    flag: Option<bool>,
) -> Option<RerankReport> {
    if flag == Some(false) {
        return None;
    }
    let mut mode = mode_from_env();
    if mode == RerankMode::Off && flag == Some(true) {
        mode = RerankMode::Auto;
    }
    let kind = match mode {
        RerankMode::Off => return None,
        RerankMode::Auto => ModelKind::for_lang(lang),
        RerankMode::Fixed(kind) => kind,
    };
    let top = rerank_top_from_env();
    if results.len() <= 1 {
        return None;
    }
    let s = slot(kind);
    // One inference at a time per model: a single score() already saturates
    // all cores via rayon (or uses the single GPU device). If another request
    // holds the model, wait briefly (`FASTSEARCH_RERANK_WAIT_MS`, default
    // 250 ms; 0 = skip immediately) instead of failing the stage outright;
    // when the wait expires the engine order is kept.
    let wait_until = Instant::now() + rerank_wait_from_env();
    loop {
        if !s.busy.swap(true, Ordering::AcqRel) {
            break;
        }
        if Instant::now() >= wait_until {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let _busy = BusyGuard(s);
    let started = Instant::now();
    let engine = match loaded_engine(client, kind).await {
        Ok(engine) => engine,
        Err(err) => {
            eprintln!("[fastsearch] rerank load failed: {err:#}");
            return None;
        }
    };
    let n = results.len().min(top);
    let report_model = engine.report_label();
    let docs: Vec<String> = results.iter().take(n).map(result_text).collect();
    let q = query.to_string();
    let timeout = rerank_timeout_from_env();
    let work = tokio::task::spawn_blocking(move || engine.score(&q, &docs));
    let outcome = tokio::time::timeout(timeout, work).await;
    match outcome {
        Ok(Ok(Ok(scores))) => {
            if scores.len() != n {
                eprintln!("[fastsearch] rerank returned {} scores for {n} documents (keeping engine order)", scores.len());
                return None;
            }
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let head: Vec<SearchResult> = order.iter().map(|&i| results[i].clone()).collect();
            results[..n].clone_from_slice(&head);
            let ms = started.elapsed().as_millis() as u64;
            Some(RerankReport {
                model: report_model,
                scored: n,
                ms,
            })
        }
        Ok(Ok(Err(err))) => {
            eprintln!("[fastsearch] rerank failed (keeping engine order): {err:#}");
            None
        }
        Ok(Err(err)) => {
            eprintln!("[fastsearch] rerank task error (keeping engine order): {err}");
            None
        }
        Err(_) => {
            eprintln!(
                "[fastsearch] rerank timed out after {} ms (keeping engine order)",
                timeout.as_millis()
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_model_names_and_lang_defaults() {
        assert_eq!(ModelKind::parse("edge"), Some(ModelKind::RuEdge));
        assert_eq!(ModelKind::parse("RU"), Some(ModelKind::RuEdge));
        assert_eq!(ModelKind::parse("mmarco"), Some(ModelKind::MMARCO));
        assert_eq!(ModelKind::parse("lupe"), Some(ModelKind::Lupe));
        assert_eq!(ModelKind::parse("multi"), Some(ModelKind::Lupe));
        assert_eq!(ModelKind::parse("nope"), None);
        // auto → one multilingual model for every language
        assert_eq!(ModelKind::for_lang("ru"), ModelKind::RuEdge);
        assert_eq!(ModelKind::for_lang("en"), ModelKind::RuEdge);
        assert_eq!(ModelKind::for_lang("de"), ModelKind::RuEdge);
    }

    #[test]
    fn parses_rerank_mode_env_values() {
        use RerankMode::*;
        assert_eq!(parse_mode(""), Off);
        assert_eq!(parse_mode("off"), Off);
        assert_eq!(parse_mode("0"), Off);
        assert_eq!(parse_mode("false"), Off);
        assert_eq!(parse_mode("auto"), Auto);
        assert_eq!(parse_mode(" ON "), Auto);
        assert_eq!(parse_mode("edge"), Fixed(ModelKind::RuEdge));
        assert_eq!(parse_mode("RU"), Fixed(ModelKind::RuEdge));
        assert_eq!(parse_mode("mmarco"), Fixed(ModelKind::MMARCO));
        assert_eq!(parse_mode("something-else"), Off);
    }

    /// With reranking off the stage is a pure no-op: no network, no model load,
    /// original order and list untouched.
    #[tokio::test]
    async fn maybe_rerank_is_noop_when_off() {
        std::env::set_var("FASTSEARCH_RERANK", "off");
        let client = reqwest::Client::new();
        let mut results = vec![
            SearchResult::new("Second title", "https://example.com/b", "test"),
            SearchResult::new("First title", "https://example.com/a", "test"),
        ];
        let report = maybe_rerank(&client, "some query", "ru", &mut results, None).await;
        assert!(report.is_none());
        assert_eq!(results[0].url, "https://example.com/b");
        assert_eq!(results[1].url, "https://example.com/a");
        // Explicit `false` is a no-op even when the env would enable the stage.
        let report = maybe_rerank(&client, "some query", "ru", &mut results, Some(false)).await;
        assert!(report.is_none());
        assert_eq!(results[0].url, "https://example.com/b");

        // Policy: request flag overrides the env mode in both directions.
        use RerankMode::*;
        assert!(!rerank_enabled(Off, None));
        assert!(rerank_enabled(Off, Some(true)));
        assert!(rerank_enabled(Auto, None));
        assert!(rerank_enabled(Fixed(ModelKind::MMARCO), None));
        assert!(!rerank_enabled(Auto, Some(false)));
        assert!(!rerank_enabled(Fixed(ModelKind::MMARCO), Some(false)));
        assert!(rerank_enabled(Auto, Some(true)));
        assert!(!rerank_requested(None));
        assert!(rerank_requested(Some(true)));
    }

    fn rss_mb() -> f64 {
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .unwrap();
        let kb: f64 = String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .unwrap_or(0.0);
        kb / 1024.0
    }

    /// Manual memory breakdown: `cargo test --release --features rerank -- --ignored --nocapture mem_profile`
    #[test]
    #[ignore]
    fn mem_profile() {
        for kind in [ModelKind::RuEdge, ModelKind::MMARCO] {
            println!("--- {} ---", kind.label());
            println!("start RSS: {:.1} MB", rss_mb());
            let dir = models_dir().join(kind.dir_name());
            let t0 = Instant::now();
            let tok = tokenizers::from_file(dir.join("tokenizer.json")).unwrap();
            println!("tokenizer load: {:.0} ms", t0.elapsed().as_millis());
            println!("after tokenizer load: {:.1} MB", rss_mb());
            drop(tok);
            release_free_pages();
            println!("after tokenizer drop + pressure_relief: {:.1} MB", rss_mb());
            let mut g = Gguf::open(&dir.join("model.gguf")).unwrap();
            let emb = QuantEmbedding::new(&g.qtensor("token_embd.weight").unwrap()).unwrap();
            println!(
                "after embedding ({} MB raw): {:.1} MB",
                emb.data.len() / (1024 * 1024),
                rss_mb()
            );
            drop(emb);
            let cfg: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
            let arch = match g
                .content
                .metadata
                .get("general.architecture")
                .and_then(|v| v.to_string().ok())
                .cloned()
                .unwrap_or_default()
                .as_str()
            {
                "modern-bert" => Arch::Modern(ModernModel::load(&mut g, &cfg).unwrap()),
                _ => Arch::Bert(BertModel::load(&mut g, &cfg).unwrap()),
            };
            println!("after model load: {:.1} MB", rss_mb());
            let encoder = match FastTokenizer::from_file(&dir.join("tokenizer.json")) {
                Ok(ft) => Encoder::Fast(Box::new(ft)),
                Err(_) => Encoder::Slow(tokenizers::from_file(dir.join("tokenizer.json")).unwrap()),
            };
            let model = Reranker {
                kind,
                encoder,
                pad_id: cfg["pad_token_id"].as_u64().unwrap_or(1) as u32,
                max_length: 512,
                arch,
                #[cfg(feature = "vulkan")]
                gpu: None,
            };
            println!("after reranker (tokenizer+model): {:.1} MB", rss_mb());
            let docs = vec![
                "Тестовый документ про асинхронность и tokio".to_string();
                8
            ];
            let t0 = Instant::now();
            let scores = model.score("что такое tokio", &docs).unwrap();
            println!(
                "score(8 docs): {:.0} ms, scores[0]={:.3}, RSS after score: {:.1} MB",
                t0.elapsed().as_millis(),
                scores[0],
                rss_mb()
            );
            drop(model);
            release_free_pages();
            println!("after drop model + pressure_relief: {:.1} MB", rss_mb());
        }
    }

    #[test]
    #[ignore]
    fn probe_requant_memory() {
        let dir = models_dir().join("ru-reranker-edge-150m");
        let mut g = Gguf::open(&dir.join("model.gguf")).unwrap();
        let qt = g.qtensor("blk.5.attn_qkv.weight").unwrap();
        println!("loaded: dtype {:?}, rss {:.1} MB", qt.dtype(), rss_mb());
        let q2 = requant_weights(qt, "test").unwrap();
        println!(
            "after requant: dtype {:?}, rss {:.1} MB",
            q2.dtype(),
            rss_mb()
        );
        let mat = Q4KMat::from_qtensor(&q2).unwrap();
        println!(
            "after mat copy [{}x{}]: rss {:.1} MB",
            mat.rows,
            mat.cols,
            rss_mb()
        );
        drop(q2);
        drop(mat);
        release_free_pages();
        println!("after drop+relief: rss {:.1} MB", rss_mb());
    }

    /// Manual end-to-end check of the safetensors → GGUF → native-engine path
    /// for the multilingual lupe model (mean pooling):
    /// `cargo test --release --features rerank --lib -- --ignored --nocapture lupe_convert_and_score`
    #[test]
    #[ignore]
    fn lupe_convert_and_score() {
        let dir = models_dir().join(ModelKind::Lupe.dir_name());
        let gguf = dir.join("model.gguf");
        if !file_ready(&gguf) {
            let metadata: Vec<(&str, gguf_file::Value)> = vec![
                (
                    "general.architecture",
                    gguf_file::Value::String("modern-bert".to_string()),
                ),
                (
                    "general.name",
                    gguf_file::Value::String("lupe-multilingual-reranker-small".to_string()),
                ),
                (
                    "general.type",
                    gguf_file::Value::String("model".to_string()),
                ),
                ("general.alignment", gguf_file::Value::U32(32)),
            ];
            let t0 = Instant::now();
            safetensors::convert(&dir.join("model.safetensors"), &gguf, metadata).unwrap();
            println!(
                "convert: {:.1} s → {} ({} MB)",
                t0.elapsed().as_secs_f64(),
                gguf.display(),
                std::fs::metadata(&gguf).unwrap().len() / 1_048_576
            );
        }
        let t0 = Instant::now();
        let engine = Reranker::load(ModelKind::Lupe).unwrap();
        println!(
            "load: {:.0} ms, rss {:.0} MB",
            t0.elapsed().as_millis(),
            rss_mb()
        );
        let docs_en: Vec<String> = vec![
            "Tokio. An asynchronous runtime for Rust. It provides mainstrates for building asynchronous and scalable network applications.".to_string(),
            "Async Rust book. Chapter on futures and async/await in the Rust programming language.".to_string(),
            "The Rust Programming Language. A language empowering everyone to build reliable and efficient software.".to_string(),
        ];
        let docs_ru: Vec<String> = vec![
            "Tokio — асинхронный рантайм для Rust: планировщик задач, таймеры, ввод-вывод и сетевые примитивы.".to_string(),
            "Книга о асинхронном программировании на Rust: футуры, async/await, потоки и каналы.".to_string(),
            "Язык программирования Rust: гарантии безопасности памяти и производительность без сборщика мусора.".to_string(),
        ];
        for (lang, q, docs) in [
            ("en", "rust tokio async runtime", &docs_en),
            ("ru", "что такое рантайм токио", &docs_ru),
        ] {
            let t0 = Instant::now();
            let scores = engine.score(q, docs).unwrap();
            let ms = t0.elapsed().as_millis();
            println!(
                "[{lang}] score({}): {ms} ms scores={scores:.3?} (top index={})",
                docs.len(),
                scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap()
            );
        }
    }

    /// GPU ↔ CPU parity + latency for the ModernBERT engine (feature `vulkan`):
    /// `cargo test --release --features vulkan --lib -- --ignored --nocapture gpu_parity`
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore]
    fn gpu_parity_and_latency() {
        // Both engines run int4 (CPU: Q4_K/Q5_0 requantized at load, default;
        // GPU: symmetric int4 packed nibbles), so the comparison is like for
        // like. Must happen before the first load: `int4_mode()` is cached.
        std::env::remove_var("FASTSEARCH_RERANK_INT4");
        // CPU-only reranker for the reference pass; the GPU engine is built directly.
        std::env::set_var("FASTSEARCH_RERANK_GPU", "off");
        let dir = models_dir().join(ModelKind::RuEdge.dir_name());
        let gguf = dir.join("model.gguf");
        if !file_ready(&gguf) {
            eprintln!("skip: {} is not cached", gguf.display());
            return;
        }
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let cpu = Reranker::load(ModelKind::RuEdge).unwrap();
        let t0 = Instant::now();
        let gpu = gpu::GpuEngine::new(&gguf, &cfg).expect("create GPU engine");
        println!(
            "GPU init: {:.0} ms — {}",
            t0.elapsed().as_millis(),
            gpu.info()
        );

        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap()
        };
        let cases: [(&str, &str, &[&str]); 2] = [
            (
                "ru",
                "что такое асинхронный рантайм tokio",
                &[
                    "Tokio — асинхронный рантайм для Rust: планировщик задач, таймеры, ввод-вывод и сетевые примитивы.",
                    "Книга об асинхронном программировании на Rust: футуры, async/await, потоки и каналы.",
                    "Язык программирования Rust: гарантии безопасности памяти и производительность без сборщика мусора.",
                    "Рецепты для питона: pandas, numpy и jupyter notebooks для анализа данных.",
                    "Планировщик задач cron в Linux: синтаксис crontab и примеры расписаний.",
                    "Что такое Docker и контейнеризация приложений: образы, слои и тома.",
                    "Асинхронность в JavaScript: event loop, промисы и async/await в Node.js.",
                    "Токио — столица Японии: история города, район Сибуя и метро.",
                    "Rust async book: futures, executors and the poll model.",
                    "Установка Rust через rustup: тулчейны, компоненты и цели компиляции.",
                ],
            ),
            (
                "en",
                "rust tokio async runtime",
                &[
                    "Tokio is an asynchronous runtime for Rust: a multi-threaded scheduler, timers, I/O and networking primitives.",
                    "The Async Rust book: futures, async/await, tasks and channels explained.",
                    "The Rust Programming Language: a language empowering everyone to build reliable and efficient software.",
                    "Python data analysis recipes with pandas, numpy and Jupyter notebooks.",
                    "The cron scheduler on Linux: crontab syntax and schedule examples.",
                    "What is Docker: containers, images, layers and volumes in application packaging.",
                    "Asynchronous JavaScript: the event loop, promises and async/await in Node.js.",
                    "Tokyo, the capital of Japan: history of the city, Shibuya and the metro.",
                    "Installing Rust with rustup: toolchains, components and compilation targets.",
                    "Redis in-memory data store: caching patterns and pub/sub.",
                ],
            ),
        ];
        for (lang, query, docs) in cases {
            let docs: Vec<String> = docs.iter().map(|s| s.to_string()).collect();
            let (ids, lens, b, t) = cpu.encode(query, &docs).unwrap();
            let m = match &cpu.arch {
                Arch::Modern(m) => m,
                _ => unreachable!(),
            };
            let cpu_logits = m.forward(&ids, &lens, b, t).unwrap();
            let gpu_logits = gpu.score_chunked(&ids, &lens, b, t).unwrap();
            let max_diff = cpu_logits
                .iter()
                .zip(&gpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let (top_cpu, top_gpu) = (argmax(&cpu_logits), argmax(&gpu_logits));
            println!(
                "[{lang}] batch {b}×{t}: max|CPU-GPU| = {max_diff:.2e}, top-1 CPU={top_cpu} ({:.3}) GPU={top_gpu} ({:.3})",
                cpu_logits[top_cpu], gpu_logits[top_gpu]
            );
            println!("      CPU {cpu_logits:.3?}\n      GPU {gpu_logits:.3?}");

            // Latency: one warm-up + 3 timed runs each, best of 3.
            let _ = m.forward(&ids, &lens, b, t).unwrap();
            let mut best_cpu = f64::INFINITY;
            for _ in 0..3 {
                let t0 = Instant::now();
                std::hint::black_box(m.forward(&ids, &lens, b, t).unwrap());
                best_cpu = best_cpu.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let _ = gpu.score_batch(&ids, &lens, b, t).unwrap();
            let mut best_gpu = f64::INFINITY;
            for _ in 0..3 {
                let t0 = Instant::now();
                std::hint::black_box(gpu.score_batch(&ids, &lens, b, t).unwrap());
                best_gpu = best_gpu.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            println!("[{lang}] latency ({b} docs, {t} tok): CPU {best_cpu:.0} ms → GPU {best_gpu:.0} ms ({:.2}×)", best_cpu / best_gpu);

            // Both engines run int4 but with different quantizers (CPU: Q4_K /
            // Q5_0 affine sub-blocks + int8 activations; GPU: symmetric per-32
            // nibbles + f32 activations), so logits differ by ~1 — the best
            // document must still match, and the engines must not diverge wildly.
            assert!(
                max_diff < 2.0,
                "[{lang}] GPU/CPU logits diverge: {max_diff}"
            );
            assert_eq!(
                top_cpu, top_gpu,
                "[{lang}] top-1 differs between CPU and GPU"
            );
        }

        // Long document: length bucketing means it runs alone at t≈300.
        let long = "async runtime scheduler timers io networking primitives ".repeat(24);
        let docs: Vec<String> = vec![
            long,
            "Tokio is an asynchronous runtime for Rust.".to_string(),
        ];
        let (ids, lens, b, t) = cpu.encode("rust tokio async runtime", &docs).unwrap();
        let m = match &cpu.arch {
            Arch::Modern(m) => m,
            _ => unreachable!(),
        };
        let cpu_logits = m.forward(&ids, &lens, b, t).unwrap();
        let gpu_logits = gpu.score_chunked(&ids, &lens, b, t).unwrap();
        let max_diff = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        println!("[long] batch {b}×{t}: max|CPU-GPU| = {max_diff:.2e}");
        assert!(max_diff < 2.0, "[long] GPU/CPU logits diverge: {max_diff}");

        // Mean-pooling variant (lupe) if its converted GGUF is cached.
        let lupe_dir = models_dir().join(ModelKind::Lupe.dir_name());
        let lupe_gguf = lupe_dir.join("model.gguf");
        if file_ready(&lupe_gguf) {
            let cfg: serde_json::Value =
                serde_json::from_slice(&std::fs::read(lupe_dir.join("config.json")).unwrap())
                    .unwrap();
            let lupe = Reranker::load(ModelKind::Lupe).unwrap();
            let g = gpu::GpuEngine::new(&lupe_gguf, &cfg).expect("lupe GPU engine");
            let docs: Vec<String> = vec![
                "Tokio is an asynchronous runtime for Rust, providing a scheduler, timers and networking.".to_string(),
                "The Rust Programming Language book.".to_string(),
                "Python pandas recipes for data analysis.".to_string(),
            ];
            let (ids, lens, b, t) = lupe.encode("rust tokio async runtime", &docs).unwrap();
            let m = match &lupe.arch {
                Arch::Modern(m) => m,
                _ => unreachable!(),
            };
            let cpu_logits = m.forward(&ids, &lens, b, t).unwrap();
            let gpu_logits = g.score_chunked(&ids, &lens, b, t).unwrap();
            let max_diff = cpu_logits
                .iter()
                .zip(&gpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            println!("[lupe mean-pool] batch {b}×{t}: max|CPU-GPU| = {max_diff:.2e} cpu={cpu_logits:.3?} gpu={gpu_logits:.3?}");
            // Wider bound than edge: the CPU keeps lupe's small matrices (o,
            // cls at 384²) in Q8_0 and uses Q5_0 for 384-col layers, while the
            // GPU quantizes every 2-D matrix to symmetric int4.
            assert!(max_diff < 3.0, "[lupe] GPU/CPU logits diverge: {max_diff}");
        }
    }

    /// End-to-end quality of the int4 engines on the cached RuBQ (RU) and
    /// MS MARCO (EN) web-reranking sets — the same 150-query cases as
    /// `tools/modelbench web-cand` (1 positive + 8 negatives, truncated to
    /// 1200 chars):
    /// `cargo test --release --features vulkan --lib -- --ignored --nocapture bench_web_quality`
    /// Env: `FASTSEARCH_BENCH_N` (default 150), `FASTSEARCH_BENCH_LANG=ru|en|both`,
    /// `FASTSEARCH_BENCH_DIR` (default `~/.cache/fastsearch-modelbench`).
    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore]
    fn bench_web_quality() {
        #[derive(serde::Deserialize)]
        struct RubqRow {
            query: String,
            positive: Vec<String>,
            negative: Vec<String>,
        }
        #[derive(serde::Deserialize)]
        struct EnCase {
            query: String,
            candidates: Vec<String>,
            labels: Vec<u8>,
        }
        let dir = std::env::var_os("FASTSEARCH_BENCH_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join(".cache/fastsearch-modelbench")
            });
        let n: usize = std::env::var("FASTSEARCH_BENCH_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(150);
        let lang = std::env::var("FASTSEARCH_BENCH_LANG").unwrap_or_else(|_| "both".to_string());

        type Case = (String, Vec<String>, Vec<u8>);
        let mut sets: Vec<(&str, Vec<Case>)> = Vec::new();
        if lang != "en" {
            if let Some(rows) = std::fs::read(dir.join("rubq-reranking.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<Vec<RubqRow>>(&b).ok())
            {
                let cases = rows
                    .into_iter()
                    .take(n)
                    .map(|row| {
                        let mut docs: Vec<String> = Vec::new();
                        let mut labels: Vec<u8> = Vec::new();
                        for p in &row.positive {
                            docs.push(p.chars().take(1200).collect());
                            labels.push(1);
                        }
                        for neg in row.negative.iter().take(8) {
                            docs.push(neg.chars().take(1200).collect());
                            labels.push(0);
                        }
                        (row.query, docs, labels)
                    })
                    .collect();
                sets.push(("ru", cases));
            } else {
                eprintln!(
                    "skip ru: {} not cached",
                    dir.join("rubq-reranking.json").display()
                );
            }
        }
        if lang != "ru" {
            if let Some(rows) = std::fs::read(dir.join("msmarco-cases.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<Vec<EnCase>>(&b).ok())
            {
                let cases = rows
                    .into_iter()
                    .take(n)
                    .map(|c| {
                        let docs: Vec<String> = c
                            .candidates
                            .iter()
                            .map(|d| d.chars().take(1200).collect())
                            .collect();
                        (c.query, docs, c.labels)
                    })
                    .collect();
                sets.push(("en", cases));
            } else {
                eprintln!(
                    "skip en: {} not cached",
                    dir.join("msmarco-cases.json").display()
                );
            }
        }
        if sets.is_empty() {
            return;
        }

        // Both engines int4: CPU (Q4_K/Q5_0) and GPU (symmetric per-32 nibbles).
        std::env::remove_var("FASTSEARCH_RERANK_INT4");
        std::env::set_var("FASTSEARCH_RERANK_GPU", "off");
        let cpu = Reranker::load(ModelKind::RuEdge).unwrap();
        std::env::remove_var("FASTSEARCH_RERANK_GPU");
        let gpu = Reranker::load(ModelKind::RuEdge).unwrap();
        assert!(
            gpu.gpu.is_some(),
            "GPU engine expected with --features vulkan"
        );
        println!("CPU: {}\nGPU: {}", cpu.report_label(), gpu.report_label());

        let eval = |rankings: &[Vec<usize>], cases: &[Case]| -> (f64, f64, f64, f64) {
            let (mut top1, mut mrr, mut ndcg, mut pair) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (case, ranking) in cases.iter().zip(rankings) {
                let labels = &case.2;
                let first_pos = ranking.iter().position(|&i| labels[i] == 1);
                if first_pos == Some(0) {
                    top1 += 1.0;
                }
                if let Some(p) = first_pos {
                    mrr += 1.0 / (p as f64 + 1.0);
                }
                let n_pos = labels.iter().filter(|&&l| l == 1).count();
                let k = ranking.len().min(5);
                let dcg: f64 = (0..k)
                    .filter(|&r| labels[ranking[r]] == 1)
                    .map(|r| 1.0 / ((r as f64 + 1.0) + 1.0).log2())
                    .sum();
                let idcg: f64 = (0..n_pos.min(5))
                    .map(|r| 1.0 / ((r as f64 + 1.0) + 1.0).log2())
                    .sum();
                if idcg > 0.0 {
                    ndcg += dcg / idcg;
                }
                let mut good = 0.0;
                let mut total = 0.0;
                for i in 0..ranking.len() {
                    for j in 0..ranking.len() {
                        if labels[ranking[i]] == 1 && labels[ranking[j]] == 0 {
                            total += 1.0;
                            if i < j {
                                good += 1.0;
                            }
                        }
                    }
                }
                if total > 0.0 {
                    pair += good / total;
                }
            }
            let n = cases.len().max(1) as f64;
            (top1 / n, mrr / n, ndcg / n, pair / n)
        };

        for (tag, cases) in &sets {
            for (name, r) in [("CPU int4", &cpu), ("GPU int4", &gpu)] {
                let mut rankings: Vec<Vec<usize>> = Vec::with_capacity(cases.len());
                let mut lat: Vec<f64> = Vec::with_capacity(cases.len());
                for (query, docs, _) in cases {
                    let t0 = Instant::now();
                    let scores = r.score(query, docs).unwrap();
                    lat.push(t0.elapsed().as_secs_f64() * 1000.0);
                    let mut order: Vec<usize> = (0..docs.len()).collect();
                    order.sort_by(|&a, &b| {
                        scores[b]
                            .partial_cmp(&scores[a])
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then(a.cmp(&b))
                    });
                    rankings.push(order);
                }
                lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let (t1, mrr, ndcg, pair) = eval(&rankings, cases);
                println!(
                    "[{tag}] {name}: top-1 {t1:.3}  MRR {mrr:.3}  nDCG@5 {ndcg:.3}  pairwise {pair:.3}  median {:.0} ms/query ({} queries)",
                    lat[lat.len() / 2],
                    cases.len()
                );
            }
        }
    }

    #[test]
    fn model_labels_are_q8_gguf() {
        for kind in [ModelKind::RuEdge, ModelKind::MMARCO, ModelKind::Lupe] {
            assert!(kind.label().contains("Q8_0"), "{}", kind.label());
        }
        // GGUF-sourced models download ready-made Q8_0 weights; lupe converts
        // its safetensors checkpoint to Q8_0 locally on first use.
        assert!(ModelKind::RuEdge.spec().weight_file.contains("Q8_0"));
        assert!(ModelKind::MMARCO.spec().weight_file.contains("Q8_0"));
        assert_eq!(
            ModelKind::Lupe.spec().weight_source,
            WeightSource::Safetensors
        );
        assert_eq!(ModelKind::RuEdge.spec().weight_source, WeightSource::Gguf);
    }
}
