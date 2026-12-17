//! SearXNG engine: private instance via FASTSEARCH_SEARXNG_URL (JSON API),
//! plus a last-resort public-instance fallback.

use serde_json::Value;

use crate::http::{accept_language, gate};
use crate::lang::profile_for;
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

pub const PUBLIC_INSTANCES: [&str; 2] = ["https://paulgo.io", "https://priv.au"];

pub fn instance_url() -> Option<String> {
    std::env::var("FASTSEARCH_SEARXNG_URL")
        .ok()
        .map(|v| v.trim().trim_end_matches('/').to_string())
        .filter(|v| !v.is_empty())
}

pub fn parse_payload(payload: &Value) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let Some(items) = payload.get("results").and_then(Value::as_array) else {
        return out;
    };
    for item in items {
        let url = item.get("url").and_then(Value::as_str).unwrap_or("");
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if url.is_empty() || title.is_empty() {
            continue;
        }
        let engine = item
            .get("engine")
            .and_then(Value::as_str)
            .unwrap_or("searxng");
        let snippet = item
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        out.push(SearchResult {
            title,
            url: url.to_string(),
            snippet,
            engine: format!("searxng:{engine}"),
            published: None,
            source: None,
            stats: None,
        });
    }
    out
}

async fn query_instance(
    client: &reqwest::Client,
    base: &str,
    query: &str,
    opts: &EngineOpts,
) -> Result<Vec<SearchResult>, EngineError> {
    let prof = profile_for(opts.lang);
    let mut params: Vec<(&str, String)> = vec![
        ("q", query.to_string()),
        ("format", "json".to_string()),
        ("categories", "general".to_string()),
        ("language", prof.searx_lang.to_string()),
    ];
    if let Some(tf) = opts.time_filter {
        if matches!(tf, "day" | "week" | "month") {
            params.push(("time_filter", tf.to_string()));
        }
    }
    if opts.offset > 0 {
        params.push(("pagenum", (opts.offset / 10 + 1).to_string()));
    }
    let resp = client
        .get(format!("{base}/search"))
        .query(&params)
        .header("accept-language", accept_language(opts.lang))
        .send()
        .await
        .map_err(|e| EngineError::new("searxng", e.to_string()))?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        return Err(crate::http::response_error("searxng", &resp));
    }
    let payload: Value = resp
        .json()
        .await
        .map_err(|_| EngineError::new("searxng", "JSON format disabled on this instance"))?;
    let mut results = parse_payload(&payload);
    results.truncate(opts.count as usize);
    Ok(results)
}

pub async fn search(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    let Some(base) = instance_url() else {
        return Ok(Vec::new());
    };
    gate().wait("searxng").await;
    query_instance(client, &base, query, opts).await
}

/// Last-resort search via public SearXNG instances (one retry on 429).
pub async fn public_fallback(
    client: &reqwest::Client,
    query: &str,
    opts: &EngineOpts,
) -> Vec<SearchResult> {
    for instance in PUBLIC_INSTANCES {
        let mut attempt = 0u8;
        loop {
            match query_instance(client, instance, query, opts).await {
                Ok(mut results) => {
                    for result in &mut results {
                        result.engine = "searxng-public".to_string();
                    }
                    if !results.is_empty() {
                        return results;
                    }
                    break;
                }
                Err(err) => {
                    if err.message.starts_with("HTTP 429") && attempt == 0 {
                        attempt += 1;
                        tokio::time::sleep(std::time::Duration::from_millis(1200)).await;
                        continue;
                    }
                    break;
                }
            }
        }
    }
    Vec::new()
}
