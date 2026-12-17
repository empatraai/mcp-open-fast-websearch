//! Hugging Face Hub search — official public API, no key required.
//! Provider fallback: primary host, then mirror (hf-mirror.com).
//! Configurable via FASTSEARCH_HF_HOSTS (comma-separated).

use serde_json::Value;

use crate::http::{accept_language, gate};
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

const KIND_PATH: [(&str, &str, &str); 3] = [
    ("models", "models", ""),
    ("datasets", "datasets", "datasets/"),
    ("spaces", "spaces", "spaces/"),
];

fn hosts() -> Vec<String> {
    let raw = std::env::var("FASTSEARCH_HF_HOSTS")
        .unwrap_or_else(|_| "huggingface.co,hf-mirror.com".to_string());
    let hosts: Vec<String> = raw
        .split(',')
        .map(|h| h.trim().to_string())
        .filter(|h| !h.is_empty())
        .collect();
    if hosts.is_empty() {
        vec!["huggingface.co".to_string()]
    } else {
        hosts
    }
}

async fn fetch_items(
    client: &reqwest::Client,
    path: &str,
    params: &[(&str, String)],
    lang: &str,
) -> (Vec<Value>, Option<String>) {
    let mut last_error: Option<String> = None;
    for host in hosts() {
        let url = format!("https://{host}/api/{path}");
        match client
            .get(&url)
            .query(params)
            .header("accept-language", accept_language(lang))
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                if status != reqwest::StatusCode::OK {
                    last_error = Some(format!("{host}: HTTP {status}"));
                    continue;
                }
                match resp.json::<Value>().await {
                    Ok(Value::Array(items)) => return (items, None),
                    Ok(_) => {
                        last_error = Some(format!("{host}: unexpected payload"));
                        continue;
                    }
                    Err(e) => {
                        last_error = Some(format!("{host}: {e}"));
                        continue;
                    }
                }
            }
            Err(e) => {
                last_error = Some(format!("{host}: {e}"));
                continue;
            }
        }
    }
    (Vec::new(), last_error)
}

fn str_field<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(Value::as_str)
}

pub async fn search(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    gate().wait("hf").await;
    let kind = opts
        .kind
        .ok_or_else(|| EngineError::new("hf", "missing kind"))?;
    let (path, url_prefix) = KIND_PATH
        .iter()
        .find(|(name, _, _)| *name == kind)
        .map(|(_, p, prefix)| (*p, *prefix))
        .ok_or_else(|| EngineError::new("hf", "unknown kind"))?;
    let limit = opts.count.clamp(1, 50).to_string();
    let mut params: Vec<(&str, String)> =
        vec![("search", query.to_string()), ("limit", limit.clone())];
    if path == "models" {
        params.push(("sort", "downloads".to_string()));
    }
    let (items, error) = fetch_items(client, path, &params, opts.lang).await;
    if items.is_empty() {
        return Err(EngineError::new(
            "hf",
            error.unwrap_or_else(|| "no items".into()),
        ));
    }
    let mut out = Vec::new();
    for item in items.into_iter().take(opts.count as usize) {
        let ident = str_field(&item, "id")
            .or_else(|| str_field(&item, "modelId"))
            .unwrap_or("")
            .to_string();
        if ident.is_empty() {
            continue;
        }
        let description: String = str_field(&item, "description")
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let description = description.chars().take(300).collect::<String>();
        let published = str_field(&item, "lastModified")
            .or_else(|| str_field(&item, "createdAt"))
            .map(|v| v.chars().take(10).collect::<String>())
            .filter(|v| !v.is_empty());
        let mut stats_parts: Vec<String> = Vec::new();
        if let Some(downloads) = item.get("downloads").and_then(Value::as_i64) {
            stats_parts.push(format!("downloads: {downloads}"));
        }
        if let Some(likes) = item.get("likes").and_then(Value::as_i64) {
            stats_parts.push(format!("likes: {likes}"));
        }
        if let Some(pipeline) = str_field(&item, "pipeline_tag") {
            stats_parts.push(format!("pipeline: {pipeline}"));
        }
        out.push(SearchResult {
            title: ident.clone(),
            url: format!("https://huggingface.co/{url_prefix}{ident}"),
            snippet: description,
            engine: format!("hf:{path}"),
            published,
            source: None,
            stats: if stats_parts.is_empty() {
                None
            } else {
                Some(stats_parts.join(", "))
            },
        });
    }
    Ok(out)
}
