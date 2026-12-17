//! modelbench — CPU benchmark for lightweight Russian embeddings & rerankers.
//!
//! Usage:
//!   cargo run --release -- prepare   # download FastAPI docs corpus + model files
//!   cargo run --release -- run       # docs corpus eval: BM25 / rerankers / embeddings / hybrids
//!   cargo run --release -- web       # RuBQ web-reranking eval (RU queries, real web passages)
//!                                    # + SERP latency (title+snippet) + live Bing rerank demo
//!
//! Everything runs locally on CPU via ONNX Runtime (`fastembed` 8 / `ort` 2).
//! Models:
//!   rerankers: sshalimov04/ru-reranker-edge-150m (int8, Apache-2.0, Nov 2026)
//!              keisuke-miyako/mmarco-mMiniLMv2-L12-H384-v1-onnx-int8 (multilingual)
//!   embedders: KvaytG/rubert-tiny2-onnx (MIT base cointegrated/rubert-tiny2)
//!              Xenova/multilingual-e5-small (int8, MIT base intfloat/multilingual-e5-small)

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use fastembed::{
    AutoDevicePolicy, InitOptionsUserDefined, OnnxSource, Pooling, RerankInitOptionsUserDefined,
    TextEmbedding, TextRerank, TokenizerFiles, UserDefinedEmbeddingModel,
    UserDefinedRerankingModel,
};
use fastsearch_rs::rank::{self, Doc};
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};

const SITEMAP_URL: &str = "https://fastapi.tiangolo.com/sitemap.xml";
const HF: &str = "https://huggingface.co";

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CorpusDoc {
    url: String,
    title: String,
    body: String,
}

impl CorpusDoc {
    fn as_rank_doc(&self) -> Doc {
        Doc {
            url: self.url.clone(),
            title: self.title.clone(),
            body: self.body.clone(),
            lastmod: None,
        }
    }
}

struct RerankerSpec {
    name: &'static str,
    repo: &'static str,
    onnx: &'static str,
}

struct EmbedderSpec {
    name: &'static str,
    repo: &'static str,
    onnx: &'static str,
    query_prefix: &'static str,
    doc_prefix: &'static str,
}

const RERANKERS: &[RerankerSpec] = &[
    RerankerSpec {
        name: "ru-reranker-edge-150m-int8",
        repo: "sshalimov04/ru-reranker-edge-150m",
        onnx: "onnx/model_quantized.onnx",
    },
    RerankerSpec {
        name: "mmarco-mMiniLMv2-L12-int8",
        repo: "keisuke-miyako/mmarco-mMiniLMv2-L12-H384-v1-onnx-int8",
        onnx: "model_quantized.onnx",
    },
];

/// Extra ONNX reranker candidates for the `web-cand` mode (model selection for RU + EN).
const CANDIDATES: &[RerankerSpec] = &[
    RerankerSpec {
        name: "ru-reranker-edge-150m-int8",
        repo: "sshalimov04/ru-reranker-edge-150m",
        onnx: "onnx/model_quantized.onnx",
    },
    RerankerSpec {
        name: "mmarco-mMiniLMv2-L12-int8",
        repo: "keisuke-miyako/mmarco-mMiniLMv2-L12-H384-v1-onnx-int8",
        onnx: "model_quantized.onnx",
    },
    RerankerSpec {
        name: "ettin-reranker-68m-int8",
        repo: "cross-encoder/ettin-reranker-68m-v1",
        onnx: "onnx/model_qint8_arm64.onnx",
    },
    RerankerSpec {
        name: "ettin-reranker-150m-int8",
        repo: "cross-encoder/ettin-reranker-150m-v1",
        onnx: "onnx/model_qint8_arm64.onnx",
    },
    RerankerSpec {
        name: "gte-multilingual-reranker-base-int8",
        repo: "onnx-community/gte-multilingual-reranker-base",
        onnx: "onnx/model_quantized.onnx",
    },
    RerankerSpec {
        name: "lupe-multilingual-reranker-small-int8",
        repo: "syntriq/lupe-multilingual-reranker-small",
        onnx: "onnx/model_qint8_avx512_vnni.onnx",
    },
    RerankerSpec {
        name: "ms-marco-MiniLM-L-6-v2-int8",
        repo: "Xenova/ms-marco-MiniLM-L-6-v2",
        onnx: "onnx/model_quantized.onnx",
    },
];

const EMBEDDERS: &[EmbedderSpec] = &[
    EmbedderSpec {
        name: "rubert-tiny2-onnx",
        repo: "KvaytG/rubert-tiny2-onnx",
        onnx: "model.onnx",
        query_prefix: "",
        doc_prefix: "",
    },
    EmbedderSpec {
        name: "multilingual-e5-small-int8",
        repo: "Xenova/multilingual-e5-small",
        onnx: "onnx/model_quantized.onnx",
        query_prefix: "query: ",
        doc_prefix: "passage: ",
    },
];

/// (query, expected URL path suffix)
const QUERIES: &[(&str, &str)] = &[
    ("dependency injection", "/tutorial/dependencies"),
    ("background tasks", "/tutorial/background-tasks"),
    ("CORS middleware", "/tutorial/cors"),
    ("SQL databases", "/tutorial/sql-databases"),
    ("WebSockets", "/advanced/websockets"),
    ("settings and environment variables", "/advanced/settings"),
    ("внедрение зависимостей", "/tutorial/dependencies"),
    ("фоновые задачи", "/tutorial/background-tasks"),
    ("загрузка файлов", "/tutorial/request-files"),
    ("обработка ошибок", "/tutorial/handling-errors"),
    ("тестирование приложения", "/tutorial/testing"),
    ("авторизация OAuth2 и JWT", "/tutorial/security/oauth2-jwt"),
    ("переменные окружения и настройки", "/advanced/settings"),
    ("вебсокеты", "/advanced/websockets"),
    (
        "зависимости с yield",
        "/tutorial/dependencies/dependencies-with-yield",
    ),
    ("CORS", "/tutorial/cors"),
];

fn bench_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MODELBENCH_DIR") {
        return PathBuf::from(dir);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".cache")
        .join("fastsearch-modelbench")
}

fn intra_threads() -> Option<usize> {
    std::env::var("MODELBENCH_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
}

async fn download(client: &reqwest::Client, url: &str, dest: &Path) -> Result<()> {
    if dest.exists()
        && std::fs::metadata(dest)
            .map(|m| m.len() > 0)
            .unwrap_or(false)
    {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let resp = client
        .get(url)
        .timeout(Duration::from_secs(600))
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("HTTP {} for {url}", resp.status());
    }
    let bytes = resp.bytes().await?;
    let tmp = dest.with_extension("part");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

async fn prepare_corpus(client: &reqwest::Client, dir: &Path) -> Result<Vec<CorpusDoc>> {
    let sitemap = client
        .get(SITEMAP_URL)
        .timeout(Duration::from_secs(30))
        .send()
        .await?
        .text()
        .await?;
    let urls: Vec<String> = fastsearch_rs::docs_deep::parse_urlset(&sitemap)
        .into_iter()
        .map(|(u, _)| u)
        .collect();
    println!("sitemap URLs: {}", urls.len());
    let docs: Vec<Option<CorpusDoc>> = stream::iter(urls.into_iter().map(|url| {
        let client = client.clone();
        async move {
            let resp = client
                .get(&url)
                .timeout(Duration::from_secs(20))
                .send()
                .await
                .ok()?;
            if !resp.status().is_success() {
                return None;
            }
            let html = resp.text().await.ok()?;
            let title = fastsearch_rs::extract::page_title(&html);
            let content = fastsearch_rs::extract::extract_content(&html, &url);
            if content.trim().is_empty() {
                return None;
            }
            Some(CorpusDoc {
                url,
                title,
                body: content.chars().take(8000).collect(),
            })
        }
    }))
    .buffer_unordered(8)
    .collect()
    .await;
    let docs: Vec<CorpusDoc> = docs.into_iter().flatten().collect();
    println!("corpus pages: {}", docs.len());
    std::fs::write(dir.join("corpus.json"), serde_json::to_vec(&docs)?)?;
    Ok(docs)
}

async fn ensure_files(
    client: &reqwest::Client,
    dir: &Path,
    name: &str,
    repo: &str,
    onnx: &str,
) -> Result<TokenizerFiles> {
    let mdir = dir.join("models").join(name);
    let onnx_dest = mdir.join("model.onnx");
    if !onnx_dest.exists() {
        println!("downloading {name} ONNX from {repo} ...");
    }
    download(
        client,
        &format!("{HF}/{repo}/resolve/main/{onnx}"),
        &onnx_dest,
    )
    .await?;
    for file in ["tokenizer.json", "config.json", "tokenizer_config.json"] {
        download(
            client,
            &format!("{HF}/{repo}/resolve/main/{file}"),
            &mdir.join(file),
        )
        .await
        .with_context(|| format!("{name}: {file}"))?;
    }
    let special_path = mdir.join("special_tokens_map.json");
    if !special_path.exists() {
        let url = format!("{HF}/{repo}/resolve/main/special_tokens_map.json");
        match client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                std::fs::write(&special_path, resp.bytes().await?)?;
            }
            _ => {
                // Some repos omit it; an empty JSON object is accepted.
                std::fs::write(&special_path, b"{}")?;
            }
        }
    }
    Ok(TokenizerFiles {
        tokenizer_file: std::fs::read(mdir.join("tokenizer.json"))?,
        config_file: std::fs::read(mdir.join("config.json"))?,
        special_tokens_map_file: std::fs::read(&special_path)?,
        tokenizer_config_file: std::fs::read(mdir.join("tokenizer_config.json"))?,
    })
}

fn load_reranker(
    dir: &Path,
    spec: &RerankerSpec,
    files: TokenizerFiles,
    max_length: usize,
) -> Result<TextRerank> {
    let onnx = dir.join("models").join(spec.name).join("model.onnx");
    let model = UserDefinedRerankingModel::new(OnnxSource::File(onnx), files);
    let mut opts = RerankInitOptionsUserDefined::new()
        .with_max_length(max_length)
        .with_auto_device(AutoDevicePolicy::PreferCPU);
    if let Some(threads) = intra_threads() {
        opts = opts.with_intra_threads(threads);
    }
    TextRerank::try_new_from_user_defined(model, opts)
        .map_err(|e| anyhow::anyhow!("reranker load: {e}"))
}

fn load_embedder(
    dir: &Path,
    spec: &EmbedderSpec,
    files: TokenizerFiles,
    max_length: usize,
) -> Result<TextEmbedding> {
    let onnx = dir.join("models").join(spec.name).join("model.onnx");
    let bytes = std::fs::read(&onnx)?;
    let model = UserDefinedEmbeddingModel::new(bytes, files).with_pooling(Pooling::Mean);
    let mut opts = InitOptionsUserDefined::new()
        .with_max_length(max_length)
        .with_auto_device(AutoDevicePolicy::PreferCPU);
    if let Some(threads) = intra_threads() {
        opts = opts.with_intra_threads(threads);
    }
    TextEmbedding::try_new_from_user_defined(model, opts)
        .map_err(|e| anyhow::anyhow!("embedder load: {e}"))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

#[derive(Default)]
struct Metrics {
    r1: f64,
    r3: f64,
    r5: f64,
    mrr: f64,
    ndcg5: f64,
    avg_ms: f64,
}

fn score_ranking(
    ranking: &[usize],
    docs: &[CorpusDoc],
    target_suffix: &str,
) -> (f64, f64, f64, f64, f64) {
    let target = target_suffix.trim_end_matches('/');
    let pos = ranking
        .iter()
        .position(|&idx| docs[idx].url.trim_end_matches('/').ends_with(target));
    match pos {
        None => (0.0, 0.0, 0.0, 0.0, 0.0),
        Some(p) => {
            let rank = p + 1;
            let r1 = if rank <= 1 { 1.0 } else { 0.0 };
            let r3 = if rank <= 3 { 1.0 } else { 0.0 };
            let r5 = if rank <= 5 { 1.0 } else { 0.0 };
            let mrr = 1.0 / rank as f64;
            let ndcg5 = if rank <= 5 {
                1.0 / (rank as f64 + 1.0).log2()
            } else {
                0.0
            };
            (r1, r3, r5, mrr, ndcg5)
        }
    }
}

fn summarize(name: &str, rankings: &[Vec<usize>], docs: &[CorpusDoc], latencies_ms: &[f64]) {
    let mut m = Metrics::default();
    for (i, (query, target)) in QUERIES.iter().enumerate() {
        let _ = query;
        let (r1, r3, r5, mrr, ndcg5) = score_ranking(&rankings[i], docs, target);
        m.r1 += r1;
        m.r3 += r3;
        m.r5 += r5;
        m.mrr += mrr;
        m.ndcg5 += ndcg5;
    }
    let n = QUERIES.len() as f64;
    m.r1 /= n;
    m.r3 /= n;
    m.r5 /= n;
    m.mrr /= n;
    m.ndcg5 /= n;
    m.avg_ms = latencies_ms.iter().sum::<f64>() / n;
    println!(
        "{:<36} R@1 {:.2}  R@3 {:.2}  R@5 {:.2}  MRR {:.3}  nDCG@5 {:.3}  avg {:.1} ms",
        name, m.r1, m.r3, m.r5, m.mrr, m.ndcg5, m.avg_ms
    );
}

fn rrf_fuse(rankings: &[&[usize]], k: f64, limit: usize) -> Vec<usize> {
    let mut scores: HashMap<usize, f64> = HashMap::new();
    for ranking in rankings {
        for (pos, &idx) in ranking.iter().enumerate() {
            *scores.entry(idx).or_insert(0.0) += 1.0 / (k + (pos + 1) as f64);
        }
    }
    let mut fused: Vec<(usize, f64)> = scores.into_iter().collect();
    fused.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    fused.into_iter().take(limit).map(|(idx, _)| idx).collect()
}

fn rerank_text(doc: &CorpusDoc, query: &str) -> String {
    let snippet = rank::snippet_for(&doc.body, query, 1400);
    let snippet = snippet.trim_start_matches('…');
    format!("{}\n{}", doc.title, snippet)
}

fn rerank_top(
    reranker: &mut TextRerank,
    docs: &[CorpusDoc],
    candidates: &[usize],
    query: &str,
) -> Result<Vec<usize>> {
    let texts: Vec<String> = candidates
        .iter()
        .map(|&idx| rerank_text(&docs[idx], query))
        .collect();
    // TextRerank::rerank uses one generic S for the query and documents, so the
    // document texts are passed as &str slices.
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let results = reranker
        .rerank(query, &refs, false, Some(16))
        .map_err(|e| anyhow::anyhow!("rerank failed: {e}"))?;
    Ok(results.into_iter().map(|r| candidates[r.index]).collect())
}

fn embed_docs(
    embedder: &mut TextEmbedding,
    docs: &[CorpusDoc],
    prefix: &str,
) -> Result<Vec<Vec<f32>>> {
    let texts: Vec<String> = docs
        .iter()
        .map(|d| {
            format!(
                "{prefix}{}\n{}",
                d.title,
                d.body.chars().take(1200).collect::<String>()
            )
        })
        .collect();
    let mut vectors = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(16) {
        let mut embs = embedder
            .embed(chunk, Some(16))
            .map_err(|e| anyhow::anyhow!("embed docs failed: {e}"))?;
        vectors.append(&mut embs);
    }
    Ok(vectors)
}

// ===========================================================================
// Web-search mode: RuBQ reranking (RU queries, positive/negative passages)
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RubqRow {
    query: String,
    positive: Vec<String>,
    negative: Vec<String>,
}

async fn ensure_rubq(client: &reqwest::Client, dir: &Path) -> Result<Vec<RubqRow>> {
    let path = dir.join("rubq-reranking.json");
    if path.exists() {
        return Ok(serde_json::from_slice(&std::fs::read(&path)?)?);
    }
    let mut rows: Vec<RubqRow> = Vec::new();
    let mut offset = 0usize;
    loop {
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset=ai-forever/rubq-reranking&config=default&split=test&offset={offset}&length=100"
        );
        let value: serde_json::Value = client
            .get(&url)
            .timeout(Duration::from_secs(60))
            .send()
            .await?
            .json()
            .await?;
        let batch = value["rows"].as_array().cloned().unwrap_or_default();
        if batch.is_empty() {
            break;
        }
        for item in &batch {
            let row = &item["row"];
            let strings = |key: &str| -> Vec<String> {
                row[key]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .map(|x| x.as_str().unwrap_or("").to_string())
                            .collect()
                    })
                    .unwrap_or_default()
            };
            rows.push(RubqRow {
                query: row["query"].as_str().unwrap_or("").to_string(),
                positive: strings("positive"),
                negative: strings("negative"),
            });
        }
        offset += batch.len();
        let total = value["num_rows_total"].as_u64().unwrap_or(0) as usize;
        if batch.len() < 100 || (total > 0 && offset >= total) {
            break;
        }
    }
    std::fs::write(&path, serde_json::to_vec(&rows)?)?;
    Ok(rows)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WebCase {
    query: String,
    candidates: Vec<String>,
    labels: Vec<u8>,
}

/// MS MARCO v1.1 validation sample (candidates = the row's passages, label = is_selected)
/// used as the English web-reranking eval set.
async fn ensure_msmarco(client: &reqwest::Client, dir: &Path, want: usize) -> Result<Vec<WebCase>> {
    let path = dir.join("msmarco-cases.json");
    if let Ok(bytes) = std::fs::read(&path) {
        let cases: Vec<WebCase> = serde_json::from_slice(&bytes)?;
        if cases.len() >= want {
            return Ok(cases);
        }
    }
    let mut cases: Vec<WebCase> = Vec::new();
    let mut offset = 0usize;
    while cases.len() < want && offset < 3000 {
        let url = format!(
            "https://datasets-server.huggingface.co/rows?dataset=microsoft%2Fms_marco&config=v1.1&split=validation&offset={offset}&length=100"
        );
        let value: serde_json::Value = client
            .get(&url)
            .timeout(Duration::from_secs(90))
            .send()
            .await?
            .json()
            .await?;
        let batch = value["rows"].as_array().cloned().unwrap_or_default();
        if batch.is_empty() {
            break;
        }
        for item in &batch {
            let row = &item["row"];
            let query = row["query"].as_str().unwrap_or("").trim().to_string();
            let passages = &row["passages"];
            let texts: Vec<String> = passages["passage_text"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|x| x.as_str().unwrap_or("").trim().to_string())
                        .collect()
                })
                .unwrap_or_default();
            let flags: Vec<u8> = passages["is_selected"]
                .as_array()
                .map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u8).collect())
                .unwrap_or_default();
            if query.is_empty() || texts.len() != flags.len() || texts.len() < 4 {
                continue;
            }
            let n_pos = flags.iter().filter(|&&f| f == 1).count();
            if n_pos == 0 || n_pos == flags.len() {
                continue;
            }
            // Skip near-duplicate passages inside one query.
            let mut seen = std::collections::HashSet::new();
            let mut candidates = Vec::new();
            let mut labels = Vec::new();
            for (t, f) in texts.into_iter().zip(flags) {
                let key: String = t.chars().take(120).collect();
                if !seen.insert(key) {
                    continue;
                }
                candidates.push(t.chars().take(1500).collect::<String>());
                labels.push(f);
            }
            if labels.iter().filter(|&&f| f == 1).count() == 0 || candidates.len() < 4 {
                continue;
            }
            cases.push(WebCase {
                query,
                candidates,
                labels,
            });
        }
        offset += batch.len();
        if batch.len() < 100 {
            break;
        }
    }
    std::fs::write(&path, serde_json::to_vec(&cases)?)?;
    Ok(cases)
}

/// ONNX candidate rerankers on RuBQ (RU) and MS MARCO (EN): `web-cand`.
async fn web_cand_bench(client: &reqwest::Client, dir: &Path) -> Result<()> {
    let n_queries: usize = std::env::var("MODELBENCH_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let max_neg: usize = std::env::var("MODELBENCH_NEG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let n_en: usize = std::env::var("MODELBENCH_EN_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let rows = ensure_rubq(client, dir).await?;
    let ru_cases = build_web_cases(&rows, n_queries, max_neg);
    let en_cases = ensure_msmarco(client, dir, n_en).await?;
    let en_cases: Vec<WebCase> = en_cases.into_iter().take(n_en).collect();
    println!(
        "candidates: RuBQ {} queries (avg {:.1} cand), MS MARCO EN {} queries (avg {:.1} cand), threads={:?}",
        ru_cases.len(),
        ru_cases.iter().map(|c| c.candidates.len() as f64).sum::<f64>() / ru_cases.len().max(1) as f64,
        en_cases.len(),
        en_cases.iter().map(|c| c.candidates.len() as f64).sum::<f64>() / en_cases.len().max(1) as f64,
        intra_threads()
    );
    let bm = eval_web(&ru_cases, &web_bm25(&ru_cases));
    print_web_row("BM25 RU (RuBQ)", &bm, "");
    let bm_en = eval_web(&en_cases, &web_bm25(&en_cases));
    print_web_row("BM25 EN (MS MARCO)", &bm_en, "");

    let filter: Option<Vec<String>> = std::env::var("MODELBENCH_ONNX").ok().map(|v| {
        v.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });
    for spec in CANDIDATES {
        if let Some(f) = &filter {
            if !f.iter().any(|x| x == spec.name) {
                continue;
            }
        }
        let files = match ensure_files(client, dir, spec.name, spec.repo, spec.onnx).await {
            Ok(f) => f,
            Err(e) => {
                println!("{:<48} download failed: {e:#}", spec.name);
                continue;
            }
        };
        let max_length = 512;
        let load_started = Instant::now();
        let mut reranker = match load_reranker(dir, spec, files, max_length) {
            Ok(r) => r,
            Err(e) => {
                println!("{:<48} load failed: {e:#}", spec.name);
                continue;
            }
        };
        let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
        for (tag, cases) in [("ru", &ru_cases), ("en", &en_cases)] {
            let mut rankings: Vec<Vec<usize>> = Vec::new();
            let mut latencies: Vec<f64> = Vec::new();
            let mut failed = None;
            for case in cases {
                let refs: Vec<String> = case
                    .candidates
                    .iter()
                    .map(|c| c.chars().take(1200).collect())
                    .collect();
                let refs: Vec<&str> = refs.iter().map(String::as_str).collect();
                let started = Instant::now();
                match reranker.rerank(case.query.as_str(), &refs, false, Some(refs.len())) {
                    Ok(results) => {
                        latencies.push(started.elapsed().as_secs_f64() * 1000.0);
                        rankings.push(results.into_iter().map(|r| r.index).collect());
                    }
                    Err(e) => {
                        failed = Some(format!("{e:#}"));
                        break;
                    }
                }
            }
            if let Some(err) = failed {
                println!("{:<48} [{tag}] failed: {err}", spec.name);
                continue;
            }
            let metrics = eval_web(cases, &rankings);
            latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = latencies[latencies.len() / 2];
            print_web_row(
                &format!("{tag}:{}", spec.name),
                &metrics,
                &format!("median {:.0} ms/query (load {:.0} ms)", med, load_ms),
            );
        }
    }
    Ok(())
}

fn build_web_cases(rows: &[RubqRow], n_queries: usize, max_neg: usize) -> Vec<WebCase> {
    rows.iter()
        .take(n_queries)
        .map(|row| {
            let mut candidates = Vec::new();
            let mut labels = Vec::new();
            for p in &row.positive {
                candidates.push(p.clone());
                labels.push(1u8);
            }
            for n in row.negative.iter().take(max_neg) {
                candidates.push(n.clone());
                labels.push(0u8);
            }
            WebCase {
                query: row.query.clone(),
                candidates,
                labels,
            }
        })
        .collect()
}

#[derive(Default, Clone, Copy)]
struct WebMetrics {
    top1: f64,
    mrr: f64,
    ndcg5: f64,
    pairwise: f64,
}

fn eval_web(cases: &[WebCase], rankings: &[Vec<usize>]) -> WebMetrics {
    let mut m = WebMetrics::default();
    for (case, ranking) in cases.iter().zip(rankings.iter()) {
        let n = case.candidates.len();
        // Complete the ranking with any candidates the scorer left out.
        let mut full: Vec<usize> = ranking.clone();
        for i in 0..n {
            if !full.contains(&i) {
                full.push(i);
            }
        }
        let first_pos = full.iter().position(|&i| case.labels[i] == 1);
        if first_pos == Some(0) {
            m.top1 += 1.0;
        }
        if let Some(p) = first_pos {
            m.mrr += 1.0 / (p as f64 + 1.0);
        }
        let n_pos = case.labels.iter().filter(|&&l| l == 1).count();
        let k = full.len().min(5);
        let dcg: f64 = (0..k)
            .filter(|&r| case.labels[full[r]] == 1)
            .map(|r| 1.0 / ((r as f64 + 1.0) + 1.0).log2())
            .sum();
        let idcg: f64 = (0..n_pos.min(5))
            .map(|r| 1.0 / ((r as f64 + 1.0) + 1.0).log2())
            .sum();
        if idcg > 0.0 {
            m.ndcg5 += dcg / idcg;
        }
        let pos_ranks: Vec<usize> = (0..n)
            .filter(|&i| case.labels[i] == 1)
            .map(|i| full.iter().position(|&x| x == i).unwrap_or(usize::MAX))
            .collect();
        let neg_ranks: Vec<usize> = (0..n)
            .filter(|&i| case.labels[i] == 0)
            .map(|i| full.iter().position(|&x| x == i).unwrap_or(usize::MAX))
            .collect();
        let mut good = 0.0;
        let mut total = 0.0;
        for pr in &pos_ranks {
            for nr in &neg_ranks {
                total += 1.0;
                if pr < nr {
                    good += 1.0;
                }
            }
        }
        if total > 0.0 {
            m.pairwise += good / total;
        }
    }
    let n = cases.len().max(1) as f64;
    m.top1 /= n;
    m.mrr /= n;
    m.ndcg5 /= n;
    m.pairwise /= n;
    m
}

fn print_web_row(name: &str, m: &WebMetrics, latency: &str) {
    println!(
        "{:<40} top1 {:.3}  MRR {:.3}  nDCG@5 {:.3}  pairwise {:.3}  {}",
        name, m.top1, m.mrr, m.ndcg5, m.pairwise, latency
    );
}

fn web_bm25(cases: &[WebCase]) -> Vec<Vec<usize>> {
    cases
        .iter()
        .map(|case| {
            let docs: Vec<Doc> = case
                .candidates
                .iter()
                .map(|text| Doc {
                    url: String::new(),
                    title: String::new(),
                    body: text.clone(),
                    lastmod: None,
                })
                .collect();
            let ranked: Vec<usize> = rank::bm25_rank(&docs, &case.query, docs.len())
                .into_iter()
                .map(|r| r.index)
                .collect();
            let mut full = ranked.clone();
            for i in 0..docs.len() {
                if !full.contains(&i) {
                    full.push(i);
                }
            }
            full
        })
        .collect()
}

fn top_k_prefix(order: &[usize], k: usize) -> Vec<usize> {
    order.iter().take(k).copied().collect()
}

fn complete_ranking(prefix: &[usize], total: usize) -> Vec<usize> {
    let mut out = prefix.to_vec();
    for i in 0..total {
        if !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

async fn web_bench(client: &reqwest::Client, dir: &Path) -> Result<()> {
    let rows = ensure_rubq(client, dir).await?;
    let n_queries: usize = std::env::var("MODELBENCH_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let max_neg: usize = std::env::var("MODELBENCH_NEG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let cases = build_web_cases(&rows, n_queries, max_neg);
    let avg_cands: f64 =
        cases.iter().map(|c| c.candidates.len() as f64).sum::<f64>() / cases.len().max(1) as f64;
    println!(
        "RuBQ reranking: {} rows total; evaluating {} queries, avg candidates {:.1} (all positives + {} negatives), threads={:?}",
        rows.len(),
        cases.len(),
        avg_cands,
        max_neg,
        intra_threads()
    );
    println!("{:<40} metrics + latency", "approach");
    println!("{}", "-".repeat(110));

    // --- BM25 ---------------------------------------------------------------
    let started = Instant::now();
    let bm25_rankings = web_bm25(&cases);
    let bm25_ms = started.elapsed().as_secs_f64() * 1000.0;
    let bm25_metrics = eval_web(&cases, &bm25_rankings);
    print_web_row(
        "BM25 (rank::bm25_rank)",
        &bm25_metrics,
        &format!(
            "total {:.0} ms ({:.2} ms/query)",
            bm25_ms,
            bm25_ms / cases.len() as f64
        ),
    );

    // --- Embeddings -----------------------------------------------------------
    for spec in EMBEDDERS {
        let files = ensure_files(client, dir, spec.name, spec.repo, spec.onnx).await?;
        let load_started = Instant::now();
        let mut embedder = load_embedder(dir, spec, files, 512)?;
        let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;

        let mut rankings: Vec<Vec<usize>> = Vec::new();
        let mut latencies: Vec<f64> = Vec::new();
        let mut passage_ms_total = 0.0f64;
        let mut passage_count = 0usize;
        for case in &cases {
            let started = Instant::now();
            let texts: Vec<String> = case
                .candidates
                .iter()
                .map(|c| format!("{}{}", spec.doc_prefix, c))
                .collect();
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let doc_vectors = embedder
                .embed(&refs, Some(16))
                .map_err(|e| anyhow::anyhow!("embed passages: {e}"))?;
            passage_ms_total += started.elapsed().as_secs_f64() * 1000.0;
            passage_count += texts.len();
            let query_text = format!("{}{}", spec.query_prefix, case.query);
            let qv = embedder
                .embed([query_text.as_str()], Some(1))
                .map_err(|e| anyhow::anyhow!("embed query: {e}"))?
                .pop()
                .expect("query embedding");
            let mut scored: Vec<(f32, usize)> = doc_vectors
                .iter()
                .enumerate()
                .map(|(i, dv)| (cosine(&qv, dv), i))
                .collect();
            scored.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            });
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
            rankings.push(scored.into_iter().map(|(_, i)| i).collect());
        }
        let metrics = eval_web(&cases, &rankings);
        let mut sorted = latencies.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted[sorted.len() / 2];
        print_web_row(
            &format!("emb:{}", spec.name),
            &metrics,
            &format!(
                "query+{} passages: median {:.1} ms/query (passages {:.1} ms each, load {:.0} ms)",
                avg_cands.round() as usize,
                med,
                passage_ms_total / passage_count.max(1) as f64,
                load_ms
            ),
        );
    }

    // --- Rerankers ------------------------------------------------------------
    for spec in RERANKERS {
        let files = ensure_files(client, dir, spec.name, spec.repo, spec.onnx).await?;
        let load_started = Instant::now();
        let mut reranker = load_reranker(dir, spec, files, 512)?;
        let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;

        let mut rankings: Vec<Vec<usize>> = Vec::new();
        let mut latencies: Vec<f64> = Vec::new();
        for case in &cases {
            let refs: Vec<&str> = case.candidates.iter().map(String::as_str).collect();
            let started = Instant::now();
            let results = reranker
                .rerank(case.query.as_str(), &refs, false, Some(refs.len()))
                .map_err(|e| anyhow::anyhow!("rerank: {e}"))?;
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
            rankings.push(results.into_iter().map(|r| r.index).collect());
        }
        let metrics = eval_web(&cases, &rankings);
        let mut sorted = latencies.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted[sorted.len() / 2];

        // SERP-sized latency: 10 short texts (title + snippet ~ 240 chars).
        let short_texts: Vec<String> = cases
            .iter()
            .flat_map(|c| c.candidates.iter())
            .take(10)
            .map(|t| t.chars().take(240).collect::<String>())
            .collect();
        let short_refs: Vec<&str> = short_texts.iter().map(String::as_str).collect();
        let mut short_lat = Vec::new();
        for i in 0..5 {
            let q = cases[i % cases.len()].query.to_string();
            let started = Instant::now();
            let _ = reranker
                .rerank(q.as_str(), &short_refs, false, Some(10))
                .map_err(|e| anyhow::anyhow!("rerank short: {e}"))?;
            short_lat.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        short_lat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        print_web_row(
            &format!("rerank:{}", spec.name),
            &metrics,
            &format!(
                "median {:.0} ms/query for {} passages (load {:.0} ms); 10 short SERP snippets: {:.0} ms",
                med,
                case_len(&cases, 0),
                load_ms,
                short_lat[short_lat.len() / 2]
            ),
        );

        // Cheaper pipeline: rerank only BM25 top-6 candidates.
        let mut cheap_rankings: Vec<Vec<usize>> = Vec::new();
        let mut cheap_lat: Vec<f64> = Vec::new();
        for (case, bm25) in cases.iter().zip(bm25_rankings.iter()) {
            let pool = top_k_prefix(bm25, 6.min(case.candidates.len()));
            let refs: Vec<&str> = pool.iter().map(|&i| case.candidates[i].as_str()).collect();
            let started = Instant::now();
            let results = reranker
                .rerank(case.query.as_str(), &refs, false, Some(refs.len()))
                .map_err(|e| anyhow::anyhow!("rerank: {e}"))?;
            cheap_lat.push(started.elapsed().as_secs_f64() * 1000.0);
            let prefix: Vec<usize> = results.into_iter().map(|r| pool[r.index]).collect();
            cheap_rankings.push(complete_ranking(&prefix, case.candidates.len()));
        }
        cheap_lat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let cheap_metrics = eval_web(&cases, &cheap_rankings);
        print_web_row(
            &format!("bm25 top-6 → rerank:{}", spec.name),
            &cheap_metrics,
            &format!("median {:.0} ms/query", cheap_lat[cheap_lat.len() / 2]),
        );
    }

    // --- Live Bing SERP rerank demo -------------------------------------------
    println!("\nlive Bing SERP rerank (title + snippet, top 10):");
    let serp_queries: [&str; 3] = [
        "rust tokio асинхронность",
        "как работает внедрение зависимостей fastapi",
        "ошибка python модуль не найден pip",
    ];
    for (name, spec) in RERANKERS.iter().enumerate() {
        let files = ensure_files(client, dir, spec.name, spec.repo, spec.onnx).await?;
        let mut reranker = load_reranker(dir, spec, files, 256)?;
        let _ = name;
        for query in serp_queries {
            let lang: &'static str = if query.chars().any(|c| ('а'..='я').contains(&c) || c == 'ё')
            {
                "ru"
            } else {
                "en"
            };
            let opts = fastsearch_rs::engines::EngineOpts::new(lang, 10, 0, None);
            let results = match fastsearch_rs::engines::bing::search(client, query, &opts).await {
                Ok(r) => r,
                Err(e) => {
                    println!("  [{query}] bing error: {e}");
                    continue;
                }
            };
            if results.is_empty() {
                println!("  [{query}] no bing results");
                continue;
            }
            let texts: Vec<String> = results
                .iter()
                .map(|r| {
                    format!(
                        "{}. {}",
                        r.title,
                        r.snippet.chars().take(220).collect::<String>()
                    )
                })
                .collect();
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let started = Instant::now();
            let reranked = reranker
                .rerank(query, &refs, false, Some(refs.len()))
                .map_err(|e| anyhow::anyhow!("rerank serp: {e}"))?;
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  [{}] {} · {} results · rerank {:.0} ms",
                spec.name,
                query,
                results.len(),
                ms
            );
            println!("    bing #1: {}", results[0].title);
            let top3: Vec<String> = reranked
                .iter()
                .take(3)
                .map(|r| results[r.index].title.clone())
                .collect();
            println!("    rerank top-3: {}", top3.join(" | "));
        }
    }
    Ok(())
}

fn case_len(cases: &[WebCase], idx: usize) -> usize {
    cases.get(idx).map(|c| c.candidates.len()).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// External llama.cpp rerank server (GGUF Q4_K_M / Q8_0 experiments)
// ---------------------------------------------------------------------------

async fn llama_rerank(
    client: &reqwest::Client,
    base: &str,
    query: &str,
    docs: &[String],
) -> Result<Vec<usize>> {
    let url = format!("{}/v1/rerank", base.trim_end_matches('/'));
    let body = serde_json::json!({ "query": query, "documents": docs });
    let resp = client
        .post(&url)
        .json(&body)
        .timeout(Duration::from_secs(60))
        .send()
        .await?
        .error_for_status()?;
    let value: serde_json::Value = resp.json().await?;
    let mut scored: Vec<(f64, usize)> = value["results"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|r| {
                    Some((
                        r["relevance_score"].as_f64()?,
                        r["index"].as_u64()? as usize,
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let mut order: Vec<usize> = scored.into_iter().map(|(_, i)| i).collect();
    for i in 0..docs.len() {
        if !order.contains(&i) {
            order.push(i);
        }
    }
    Ok(order)
}

async fn web_llama_bench(client: &reqwest::Client, dir: &Path) -> Result<()> {
    let base = std::env::var("MODELBENCH_LLAMA_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8081".to_string());
    let label =
        std::env::var("MODELBENCH_LLAMA_NAME").unwrap_or_else(|_| "llama.cpp GGUF".to_string());
    let rows = ensure_rubq(client, dir).await?;
    let n_queries: usize = std::env::var("MODELBENCH_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let max_neg: usize = std::env::var("MODELBENCH_NEG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let cases = build_web_cases(&rows, n_queries, max_neg);
    // BERT-style GGUF rerankers have a 512-token trained context; fastembed's
    // ONNX run truncates at 512 tokens too, so long passages are capped here
    // (char budget ≈ 512 tokens for RU/EN) to keep the comparison fair.
    let max_chars: usize = std::env::var("MODELBENCH_LLAMA_MAXCHARS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000);
    println!("RuBQ via llama.cpp rerank server {base}: {} queries, avg candidates {:.1}, doc cap {} chars", cases.len(), cases.iter().map(|c| c.candidates.len() as f64).sum::<f64>() / cases.len().max(1) as f64, max_chars);
    let truncate = |texts: &[String]| -> Vec<String> {
        texts
            .iter()
            .map(|t| t.chars().take(max_chars).collect::<String>())
            .collect()
    };

    // Warm-up (model load / graph alloc).
    let _ = llama_rerank(
        client,
        &base,
        &cases[0].query,
        &truncate(&cases[0].candidates),
    )
    .await?;

    let mut rankings: Vec<Vec<usize>> = Vec::new();
    let mut latencies: Vec<f64> = Vec::new();
    for case in &cases {
        let docs = truncate(&case.candidates);
        let started = Instant::now();
        let order = llama_rerank(client, &base, &case.query, &docs).await?;
        latencies.push(started.elapsed().as_secs_f64() * 1000.0);
        rankings.push(order);
    }
    let metrics = eval_web(&cases, &rankings);
    let mut sorted = latencies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = sorted[sorted.len() / 2];

    // SERP-sized latency: 10 short texts (~240 chars), same probe as the ONNX run.
    let short_texts: Vec<String> = cases
        .iter()
        .flat_map(|c| c.candidates.iter())
        .take(10)
        .map(|t| t.chars().take(240).collect::<String>())
        .collect();
    let mut short_lat = Vec::new();
    for i in 0..5 {
        let q = cases[i % cases.len()].query.clone();
        let started = Instant::now();
        let _ = llama_rerank(client, &base, &q, &short_texts).await?;
        short_lat.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    short_lat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    print_web_row(
        &format!("llama:{label}"),
        &metrics,
        &format!(
            "median {:.0} ms/query for {} passages; 10 short SERP snippets: {:.0} ms",
            med,
            case_len(&cases, 0),
            short_lat[short_lat.len() / 2]
        ),
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Native in-process engine (fastsearch-rs `rerank` feature: mistralrs-quant GGUF layers)
// ---------------------------------------------------------------------------

async fn web_native_bench(client: &reqwest::Client, dir: &Path) -> Result<()> {
    use fastsearch_rs::rerank::{ModelKind, Reranker};
    let rows = ensure_rubq(client, dir).await?;
    let n_queries: usize = std::env::var("MODELBENCH_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    let max_neg: usize = std::env::var("MODELBENCH_NEG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let cases = build_web_cases(&rows, n_queries, max_neg);
    println!("RuBQ via native rerank engine (mistralrs-quant GGUF layers): {} queries, avg candidates {:.1}", cases.len(), cases.iter().map(|c| c.candidates.len() as f64).sum::<f64>() / cases.len().max(1) as f64);
    for kind in [ModelKind::RuEdge, ModelKind::MMARCO] {
        let load_started = Instant::now();
        let reranker = Reranker::load(kind).with_context(|| format!("load {}", kind.label()))?;
        let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
        // Warm-up.
        let _ = reranker.score(&cases[0].query, &cases[0].candidates[..1])?;
        let mut rankings: Vec<Vec<usize>> = Vec::new();
        let mut latencies: Vec<f64> = Vec::new();
        for case in &cases {
            let started = Instant::now();
            let scores = reranker
                .score(&case.query, &case.candidates)
                .with_context(|| format!("score: {}", case.query))?;
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
            let mut order: Vec<usize> = (0..case.candidates.len()).collect();
            order.sort_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            rankings.push(order);
        }
        let metrics = eval_web(&cases, &rankings);
        latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = latencies[latencies.len() / 2];
        // SERP-sized latency: 10 short texts (~240 chars), same probe as the ONNX run.
        let short_texts: Vec<String> = cases
            .iter()
            .flat_map(|c| c.candidates.iter())
            .take(10)
            .map(|t| t.chars().take(240).collect::<String>())
            .collect();
        let mut short_lat = Vec::new();
        for i in 0..5 {
            let q = cases[i % cases.len()].query.clone();
            let started = Instant::now();
            let _ = reranker.score(&q, &short_texts)?;
            short_lat.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        short_lat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        print_web_row(
            &format!("native:{}", kind.label()),
            &metrics,
            &format!(
                "median {:.0} ms/query for {} passages (load {:.0} ms); 10 short SERP snippets: {:.0} ms",
                med,
                case_len(&cases, 0),
                load_ms,
                short_lat[short_lat.len() / 2]
            ),
        );
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "run".to_string());
    let dir = bench_dir();
    std::fs::create_dir_all(&dir)?;
    let client = reqwest::Client::builder()
        .user_agent("fastsearch-modelbench/0.1")
        .build()?;

    if mode == "web" {
        return web_bench(&client, &dir).await;
    }

    if mode == "web-llama" {
        return web_llama_bench(&client, &dir).await;
    }

    if mode == "web-native" {
        return web_native_bench(&client, &dir).await;
    }

    if mode == "web-cand" {
        return web_cand_bench(&client, &dir).await;
    }

    if mode == "prepare" {
        let corpus_path = dir.join("corpus.json");
        if !corpus_path.exists() {
            prepare_corpus(&client, &dir).await?;
        } else {
            println!("corpus already present: {}", corpus_path.display());
        }
        for spec in RERANKERS {
            ensure_files(&client, &dir, spec.name, spec.repo, spec.onnx).await?;
            println!("ready: {}", spec.name);
        }
        for spec in EMBEDDERS {
            ensure_files(&client, &dir, spec.name, spec.repo, spec.onnx).await?;
            println!("ready: {}", spec.name);
        }
        return Ok(());
    }

    let corpus_path = dir.join("corpus.json");
    if !corpus_path.exists() {
        bail!(
            "no corpus at {} — run `prepare` first",
            corpus_path.display()
        );
    }
    let docs: Vec<CorpusDoc> = serde_json::from_slice(&std::fs::read(&corpus_path)?)?;
    let rank_docs: Vec<Doc> = docs.iter().map(CorpusDoc::as_rank_doc).collect();
    println!(
        "corpus: {} pages, {} queries; threads={:?}",
        docs.len(),
        QUERIES.len(),
        intra_threads()
    );
    println!("{:<36} R@1  R@3  R@5  MRR  nDCG@5  latency", "approach");
    println!("{}", "-".repeat(100));

    // --- BM25 baseline -----------------------------------------------------
    let mut bm25_rankings: Vec<Vec<usize>> = Vec::new();
    let mut bm25_ms: Vec<f64> = Vec::new();
    let mut bm25_top12: Vec<Vec<usize>> = Vec::new();
    for (query, _) in QUERIES {
        let started = Instant::now();
        let ranked = rank::bm25_rank(&rank_docs, query, 12);
        bm25_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        let indices: Vec<usize> = ranked.into_iter().map(|r| r.index).collect();
        bm25_top12.push(indices.clone());
        bm25_rankings.push(indices.into_iter().take(10).collect());
    }
    summarize("BM25 (fastsearch-rs)", &bm25_rankings, &docs, &bm25_ms);

    // --- Embedders ---------------------------------------------------------
    let mut embed_rankings: HashMap<&'static str, Vec<Vec<usize>>> = HashMap::new();
    let mut embed_ms: HashMap<&'static str, Vec<f64>> = HashMap::new();
    for spec in EMBEDDERS {
        let files = ensure_files(&client, &dir, spec.name, spec.repo, spec.onnx).await?;
        let load_started = Instant::now();
        let mut embedder = load_embedder(&dir, spec, files, 512)?;
        let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
        let doc_started = Instant::now();
        let doc_vectors = embed_docs(&mut embedder, &docs, spec.doc_prefix)?;
        let doc_ms = doc_started.elapsed().as_secs_f64() * 1000.0;

        let mut rankings: Vec<Vec<usize>> = Vec::new();
        let mut latencies: Vec<f64> = Vec::new();
        for (query, _) in QUERIES {
            let started = Instant::now();
            let text = format!("{}{query}", spec.query_prefix);
            let mut embs = embedder
                .embed(&[text], Some(1))
                .map_err(|e| anyhow::anyhow!("embed query failed: {e}"))?;
            let qv = embs.pop().expect("query embedding");
            let mut scored: Vec<(f32, usize)> = doc_vectors
                .iter()
                .enumerate()
                .map(|(i, dv)| (cosine(&qv, dv), i))
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
            rankings.push(scored.into_iter().take(10).map(|(_, i)| i).collect());
        }
        println!(
            "# {} load {load_ms:.0} ms, embed {} docs {doc_ms:.0} ms (2-stage: doc vectors precomputed)",
            spec.name,
            docs.len()
        );
        summarize(
            &format!("embed:{}", spec.name),
            &rankings,
            &docs,
            &latencies,
        );
        embed_rankings.insert(spec.name, rankings);
        embed_ms.insert(spec.name, latencies);
    }

    // --- Rerankers (on BM25 top-12) -----------------------------------------
    let mut rerankers: Vec<(TextRerank, &'static str)> = Vec::new();
    for spec in RERANKERS {
        let files = ensure_files(&client, &dir, spec.name, spec.repo, spec.onnx).await?;
        let load_started = Instant::now();
        let reranker = load_reranker(&dir, spec, files, 512)?;
        println!(
            "# {} load {:.0} ms",
            spec.name,
            load_started.elapsed().as_secs_f64() * 1000.0
        );
        rerankers.push((reranker, spec.name));
    }

    for (reranker, name) in rerankers.iter_mut() {
        let mut rankings: Vec<Vec<usize>> = Vec::new();
        let mut latencies: Vec<f64> = Vec::new();
        for (i, (query, _)) in QUERIES.iter().enumerate() {
            let started = Instant::now();
            let order = rerank_top(reranker, &docs, &bm25_top12[i], query)?;
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
            rankings.push(order.into_iter().take(10).collect());
        }
        summarize(&format!("bm25→rerank:{name}"), &rankings, &docs, &latencies);
    }

    // --- Hybrid: BM25 + embeddings (RRF) ------------------------------------
    for spec in EMBEDDERS {
        let Some(embed_ranking) = embed_rankings.get(spec.name) else {
            continue;
        };
        let mut rankings: Vec<Vec<usize>> = Vec::new();
        let mut latencies: Vec<f64> = Vec::new();
        for (i, _) in QUERIES.iter().enumerate() {
            let started = Instant::now();
            let bm25_top20: Vec<usize> = bm25_rankings[i].iter().take(10).copied().collect();
            let em_top20: Vec<usize> = embed_ranking[i].iter().take(10).copied().collect();
            let fused = rrf_fuse(&[&bm25_top20, &em_top20], 60.0, 10);
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
            rankings.push(fused);
        }
        summarize(
            &format!("rrf:bm25+{}", spec.name),
            &rankings,
            &docs,
            &latencies,
        );
    }

    // --- Hybrid → rerank (RRF of BM25 + rubert-tiny2 → ru-reranker-edge) ----
    if let (Some(reranker), Some(embed_ranking)) = (
        rerankers.first_mut(),
        embed_rankings.get("rubert-tiny2-onnx"),
    ) {
        let mut rankings: Vec<Vec<usize>> = Vec::new();
        let mut latencies: Vec<f64> = Vec::new();
        for (i, (query, _)) in QUERIES.iter().enumerate() {
            let started = Instant::now();
            let fused = rrf_fuse(&[&bm25_rankings[i], &embed_ranking[i]], 60.0, 12);
            let order = rerank_top(&mut reranker.0, &docs, &fused, query)?;
            latencies.push(started.elapsed().as_secs_f64() * 1000.0);
            rankings.push(order.into_iter().take(10).collect());
        }
        summarize(
            "rrf(bm25+rubert-tiny2)→rerank:edge",
            &rankings,
            &docs,
            &latencies,
        );
    }

    Ok(())
}
