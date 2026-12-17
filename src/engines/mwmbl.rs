//! Mwmbl — independent, open-source (AGPL-3.0), non-profit web search engine
//! with a free, key-free HTTP API: `https://api.mwmbl.org/api/v2/search/?q=…`.
//!
//! Opt-in (`FASTSEARCH_MWMBL=1|on|true|auto`) and **not** part of the default
//! Bing → Brave chain, for two reasons:
//!
//! * the anonymous tier is limited to **1 req/s and 1,000 requests/month per
//!   IP** (a free registered API key — 2,000 req/month, 5 req/s — can be
//!   passed via `FASTSEARCH_MWMBL_KEY`, sent as `api_key`);
//! * results are derived from public web content and community data under
//!   **CC BY-NC-SA 4.0** (https://developer.mwmbl.org/terms/), so a
//!   deployment that needs commercial licensing should leave it off or get a
//!   commercial plan.
//!
//! The index is small (dozens of results per query) and community-crawled,
//! but it is a genuinely independent index (not a Bing/Google reseller) and
//! covers Russian pages too.

use serde_json::Value;

use crate::http::gate;
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

const MWMBL_URL: &str = "https://api.mwmbl.org/api/v2/search/";

/// Pure env-value parser for `FASTSEARCH_MWMBL`.
pub fn parse_enabled(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true" | "yes" | "auto"
    )
}

pub fn enabled() -> bool {
    parse_enabled(&std::env::var("FASTSEARCH_MWMBL").unwrap_or_default())
}

fn api_key() -> Option<String> {
    std::env::var("FASTSEARCH_MWMBL_KEY")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Parse the `api/v2/search/` JSON payload into search results.
pub fn parse_payload(payload: &Value) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let Some(items) = payload.get("results").and_then(Value::as_array) else {
        return out;
    };
    for item in items {
        let url = item.get("url").and_then(Value::as_str).unwrap_or("").trim();
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if url.is_empty() || title.is_empty() || !url.starts_with("http") {
            continue;
        }
        let snippet = item
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        out.push(SearchResult {
            title: title.to_string(),
            url: url.to_string(),
            snippet,
            engine: "mwmbl".to_string(),
            published: None,
            source: None,
            stats: None,
        });
    }
    out
}

pub async fn search(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    gate().wait("mwmbl").await;
    let mut params: Vec<(&str, String)> = vec![("q", query.to_string())];
    if opts.offset > 0 {
        // The API pages with a 1-based page index; the result list is small,
        // so approximate the page the same way the SearXNG engine does.
        params.push(("page", (opts.offset / 10 + 1).to_string()));
    }
    if let Some(key) = api_key() {
        params.push(("api_key", key));
    }
    let resp = client
        .get(MWMBL_URL)
        .query(&params)
        .header("accept", "application/json")
        .send()
        .await
        .map_err(|e| EngineError::new("mwmbl", e.to_string()))?;
    let status = resp.status();
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        return Err(crate::http::response_error("mwmbl", &resp).with_message(
            "HTTP 429 (rate/quota limit: 1 req/s, 1000 req/month anonymous; FASTSEARCH_MWMBL_KEY raises it)",
        ));
    }
    if status != reqwest::StatusCode::OK {
        return Err(crate::http::response_error("mwmbl", &resp));
    }
    let payload: Value = resp
        .json()
        .await
        .map_err(|_| EngineError::new("mwmbl", "invalid JSON"))?;
    let mut results = parse_payload(&payload);
    results.truncate(opts.count as usize);
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mwmbl_payload() {
        let payload: Value = serde_json::from_str(
            r#"{
                "query": "fastapi dependency injection",
                "number_of_results": 27,
                "results": [
                    {
                        "url": "https://www.freshports.org/devel/py-fast-depends/",
                        "title": "FastAPI dependency injection system extracted",
                        "content": "FastDepends is a library that provides\nFastAPI's dependency injection system",
                        "engine": "mwmbl",
                        "score": 1.0
                    },
                    {"url": "not-a-url", "title": "Drop me", "content": "x"},
                    {"url": "https://example.org/empty-title", "title": "   ", "content": "x"},
                    {"title": "No URL", "content": "x"}
                ]
            }"#,
        )
        .unwrap();
        let results = parse_payload(&payload);
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].title,
            "FastAPI dependency injection system extracted"
        );
        assert_eq!(
            results[0].url,
            "https://www.freshports.org/devel/py-fast-depends/"
        );
        assert_eq!(
            results[0].snippet,
            "FastDepends is a library that provides FastAPI's dependency injection system"
        );
        assert_eq!(results[0].engine, "mwmbl");
        // Missing / non-array "results" → empty, never a panic.
        assert!(parse_payload(&serde_json::json!({"error": "quota"})).is_empty());
    }

    #[test]
    fn parses_mwmbl_switch() {
        for on in ["1", "on", "ON", " true ", "yes", "auto"] {
            assert!(parse_enabled(on), "{on:?} must enable mwmbl");
        }
        for off in ["", "0", "off", "false", "no", "nope"] {
            assert!(!parse_enabled(off), "{off:?} must keep mwmbl off");
        }
    }
}
