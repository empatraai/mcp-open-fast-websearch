//! safetensors → GGUF (Q8_0) conversion, pure Rust, no Python.
//!
//! Some reranker checkpoints (e.g. `syntriq/lupe-multilingual-reranker-small`)
//! ship only `model.safetensors` (fp32). The native engine reads GGUF, so the
//! first use converts the checkpoint in place:
//!
//!   * 1-D tensors (norms, biases, the classifier projection) stay `F32`;
//!   * 2-D weight matrices are quantized to `Q8_0` through candle's own
//!     `QTensor::quantize`, so dequantization matches the engine kernels
//!     exactly (round-trip identical to a llama.cpp-converted Q8_0 file);
//!   * the file is written with `candle_core::quantized::gguf_file::write`
//!     (GGUF v2, 32-byte aligned tensor data).
//!
//! The conversion runs once and is cached next to the model dir as
//! `model.gguf`; afterwards only the GGUF is read.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::quantized::gguf_file::{self, Value};
use candle_core::{Device, Tensor};

/// One tensor entry from the safetensors JSON header.
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

fn read_u64_le(reader: &mut File) -> Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

/// Map new-style ModernBERT safetensors names to the engine's GGUF names
/// (`blk.N.attn_qkv.weight`, `cls.weight`, `cls.output.weight`, ...). Names
/// that do not match pass through unchanged, so the converter also works for
/// checkpoints already using engine-style names.
pub fn map_name(name: &str) -> String {
    match name {
        "model.embeddings.tok_embeddings.weight" => "token_embd.weight".to_string(),
        "model.embeddings.norm.weight" => "token_embd_norm.weight".to_string(),
        "model.embeddings.norm.bias" => "token_embd_norm.bias".to_string(),
        "model.final_norm.weight" => "output_norm.weight".to_string(),
        "model.final_norm.bias" => "output_norm.bias".to_string(),
        "head.dense.weight" => "cls.weight".to_string(),
        "head.dense.bias" => "cls.bias".to_string(),
        "head.norm.weight" => "cls.norm.weight".to_string(),
        "head.norm.bias" => "cls.norm.bias".to_string(),
        "classifier.weight" => "cls.output.weight".to_string(),
        "classifier.bias" => "cls.output.bias".to_string(),
        _ => {
            if let Some(rest) = name.strip_prefix("model.layers.") {
                if let Some((idx, tail)) = rest.split_once('.') {
                    if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) {
                        let mapped = match tail {
                            "attn.Wqkv.weight" => "attn_qkv.weight",
                            "attn.Wqkv.bias" => "attn_qkv.bias",
                            "attn.Wo.weight" => "attn_output.weight",
                            "attn.Wo.bias" => "attn_output.bias",
                            "mlp.Wi.weight" => "ffn_up.weight",
                            "mlp.Wi.bias" => "ffn_up.bias",
                            "mlp.Wo.weight" => "ffn_down.weight",
                            "mlp.Wo.bias" => "ffn_down.bias",
                            "mlp_norm.weight" => "ffn_norm.weight",
                            "mlp_norm.bias" => "ffn_norm.bias",
                            "attn_norm.weight" => "attn_norm.weight",
                            "attn_norm.bias" => "attn_norm.bias",
                            other => {
                                // Unknown suffix: keep it under the block prefix.
                                return format!("blk.{idx}.{other}");
                            }
                        };
                        return format!("blk.{idx}.{mapped}");
                    }
                }
            }
            name.to_string()
        }
    }
}

/// Convert a safetensors checkpoint to a GGUF file.
///
/// `metadata` carries the GGUF key/value pairs (architecture, names, sizes);
/// tensor names are mapped through [`map_name`].
pub fn convert(src: &Path, dst: &Path, metadata: Vec<(&str, Value)>) -> Result<()> {
    let mut file = File::open(src).with_context(|| format!("open {}", src.display()))?;
    let header_len = read_u64_le(&mut file)?;
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        bail!("bad safetensors header length {header_len}");
    }
    let mut header_json = vec![0u8; header_len as usize];
    file.read_exact(&mut header_json)?;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header_json).context("parse safetensors header")?;
    let data_start = 8 + header_len;

    // Collect entries (skip the `__metadata__` pseudo-tensor).
    let mut entries: Vec<(String, StEntry)> = Vec::new();
    for (name, value) in &header {
        if name == "__metadata__" {
            continue;
        }
        let obj = value
            .as_object()
            .with_context(|| format!("tensor entry {name}"))?;
        let dtype = obj["dtype"].as_str().unwrap_or_default().to_string();
        let shape: Vec<usize> = obj["shape"]
            .as_array()
            .context("tensor shape")?
            .iter()
            .map(|v| v.as_u64().context("tensor shape dim").map(|n| n as usize))
            .collect::<Result<_>>()?;
        let offsets = obj["data_offsets"]
            .as_array()
            .context("tensor data_offsets")?;
        let begin = offsets[0].as_u64().context("data_offsets begin")? as usize;
        let end = offsets[1].as_u64().context("data_offsets end")? as usize;
        entries.push((
            name.clone(),
            StEntry {
                dtype,
                shape,
                begin,
                end,
            },
        ));
    }
    if entries.is_empty() {
        bail!("no tensors in {}", src.display());
    }

    // Read every tensor's raw bytes, then build candle tensors.
    let total: usize = entries.iter().map(|(_, e)| e.end - e.begin).sum();
    let mut blob = vec![0u8; total];
    for (_, entry) in &entries {
        file.seek(SeekFrom::Start(data_start + entry.begin as u64))?;
        file.read_exact(&mut blob[entry.begin..entry.end])?;
    }

    let meta_refs: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (*k, v)).collect();
    let mut out_tensors: Vec<(String, candle_core::quantized::QTensor)> =
        Vec::with_capacity(entries.len());

    for (name, entry) in &entries {
        let mapped = map_name(name);
        let raw = &blob[entry.begin..entry.end];
        // The 1-D classifier projection stays exact f32 even when stored 2-D
        // (`classifier.weight` is `[1, hidden]`); everything else follows the
        // rank rule: 1-D → F32, 2-D matrices → Q8_0.
        let force_f32 = mapped == "cls.output.weight" || mapped == "cls.output.bias";
        let vals: Vec<f32> = match entry.dtype.as_str() {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            other => bail!("tensor {name}: unsupported dtype {other}"),
        };
        let expected = entry.shape.iter().product::<usize>();
        if vals.len() != expected {
            bail!(
                "tensor {name}: {} values do not match shape {:?}",
                vals.len(),
                entry.shape
            );
        }
        let (shape, dtype) = if force_f32 || entry.shape.len() == 1 {
            (vec![vals.len()], candle_core::quantized::GgmlDType::F32)
        } else {
            (entry.shape.clone(), candle_core::quantized::GgmlDType::Q8_0)
        };
        let t = Tensor::from_vec(vals, shape, &Device::Cpu)?;
        let q = candle_core::quantized::QTensor::quantize(&t, dtype)
            .with_context(|| format!("quantize {name}"))?;
        out_tensors.push((mapped, q));
    }

    let tmp = dst.with_extension("gguf.tmp");
    {
        let mut out = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let refs: Vec<(&str, &candle_core::quantized::QTensor)> =
            out_tensors.iter().map(|(n, q)| (n.as_str(), q)).collect();
        gguf_file::write(&mut out, &meta_refs, &refs)
            .with_context(|| format!("write GGUF {}", tmp.display()))?;
        out.flush()?;
    }
    std::fs::rename(&tmp, dst).with_context(|| format!("rename to {}", dst.display()))?;
    Ok(())
}

/// IEEE-754 binary16 → f32 (no `half` crate dependency).
fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as u32;
    let f32_bits = match exp {
        0 => {
            if mant == 0 {
                sign << 31
            } else {
                // Subnormal half → normalize.
                let mut m = mant;
                let mut e = -1i32;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                (sign << 31) | (((127 + e + 15) as u32) << 23) | ((m & 0x3ff) << 13)
            }
        }
        0x1f => (sign << 31) | 0x7f80_0000 | (mant << 13),
        _ => (sign << 31) | (((exp + 127 - 15) as u32) << 23) | (mant << 13),
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a tiny safetensors file: `(name, dtype, shape, values)`.
    fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut blob: Vec<u8> = Vec::new();
        for (name, dtype, shape, values) in tensors {
            let bytes: Vec<u8> = match *dtype {
                "F32" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                _ => values
                    .iter()
                    .flat_map(|v| half_to_f32(*v as u16).to_le_bytes())
                    .collect(),
            };
            assert_eq!(
                bytes.len(),
                shape.iter().product::<usize>() * if *dtype == "F32" { 4 } else { 2 }
            );
            let begin = blob.len();
            blob.extend_from_slice(&bytes);
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [begin, blob.len()],
                }),
            );
        }
        let header_json = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_json);
        out.extend_from_slice(&blob);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn half_conversion() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xbc00), -1.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x7bff), 65504.0); // max normal
        assert_eq!(half_to_f32(0x7b00), 57344.0);
        assert!(half_to_f32(0x7c00).is_infinite());
        assert_eq!(half_to_f32(0x0400), 2f32.powi(-14)); // smallest subnormal
    }

    #[test]
    fn map_name_covers_modernbert_styles() {
        assert_eq!(
            map_name("model.embeddings.tok_embeddings.weight"),
            "token_embd.weight"
        );
        assert_eq!(
            map_name("model.embeddings.norm.weight"),
            "token_embd_norm.weight"
        );
        assert_eq!(
            map_name("model.layers.7.attn.Wqkv.weight"),
            "blk.7.attn_qkv.weight"
        );
        assert_eq!(
            map_name("model.layers.7.attn.Wo.weight"),
            "blk.7.attn_output.weight"
        );
        assert_eq!(
            map_name("model.layers.7.mlp.Wi.weight"),
            "blk.7.ffn_up.weight"
        );
        assert_eq!(
            map_name("model.layers.7.mlp.Wo.weight"),
            "blk.7.ffn_down.weight"
        );
        assert_eq!(
            map_name("model.layers.7.attn_norm.weight"),
            "blk.7.attn_norm.weight"
        );
        assert_eq!(
            map_name("model.layers.7.mlp_norm.weight"),
            "blk.7.ffn_norm.weight"
        );
        assert_eq!(map_name("model.final_norm.weight"), "output_norm.weight");
        assert_eq!(map_name("head.dense.weight"), "cls.weight");
        assert_eq!(map_name("head.norm.weight"), "cls.norm.weight");
        assert_eq!(map_name("classifier.weight"), "cls.output.weight");
        assert_eq!(map_name("classifier.bias"), "cls.output.bias");
        // engine-style names pass through
        assert_eq!(map_name("blk.3.attn_qkv.weight"), "blk.3.attn_qkv.weight");
        assert_eq!(map_name("token_embd.weight"), "token_embd.weight");
    }

    /// Round trip: safetensors → GGUF → candle reader → values match within
    /// Q8 tolerance; names are mapped; 1-D tensors stay exact f32.
    #[test]
    fn safetensors_to_gguf_round_trip() {
        let dir = std::env::temp_dir().join("fastsearch-st-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("model.safetensors");
        let dst = dir.join("model.gguf");
        // 2-D matrix (last dim 32 = one Q8_0 block) and 1-D vector, new-style names.
        let mat: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.137).sin() * 2.0).collect();
        let vec: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
        write_st(
            &src,
            &[
                (
                    "model.layers.2.attn.Wqkv.weight",
                    "F32",
                    vec![8, 32],
                    mat.clone(),
                ),
                ("model.embeddings.norm.weight", "F32", vec![8], vec.clone()),
                ("classifier.weight", "F32", vec![1, 8], vec.clone()),
                ("classifier.bias", "F32", vec![1], vec![0.25]),
            ],
        );
        let metadata = vec![(
            "general.architecture",
            candle_core::quantized::gguf_file::Value::String("modern-bert".to_string()),
        )];
        convert(&src, &dst, metadata).unwrap();

        // Read back with the same parser the engine uses.
        let mut reader = std::io::BufReader::new(std::fs::File::open(&dst).unwrap());
        let content = candle_core::quantized::gguf_file::Content::read(&mut reader).unwrap();
        assert_eq!(
            content
                .metadata
                .get("general.architecture")
                .unwrap()
                .to_string()
                .unwrap(),
            "modern-bert"
        );
        let mut get = |name: &str| -> Vec<f32> {
            let qt = content
                .tensor(&mut reader, name, &candle_core::Device::Cpu)
                .unwrap();
            qt.dequantize(&candle_core::Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        // Mapped names present.
        let back = get("blk.2.attn_qkv.weight");
        assert_eq!(back.len(), 256);
        // Q8 round-trip error is bounded by half a step of the block scale.
        let max_abs = mat.iter().cloned().fold(0f32, f32::max);
        let err = back
            .iter()
            .zip(&mat)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err <= max_abs / 127.0 + 1e-6, "Q8 error {err} too large");
        // 1-D tensors stay exact.
        let norm = get("token_embd_norm.weight");
        assert_eq!(norm, vec);
        let out_w = get("cls.output.weight");
        assert_eq!(out_w, vec);
        let out_b = get("cls.output.bias");
        assert_eq!(out_b, vec![0.25]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
