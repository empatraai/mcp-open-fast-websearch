//! Wikipedia engine — official MediaWiki Action API, no key, CC BY-SA content.

use serde_json::Value;

use crate::http::{accept_language, gate};
use crate::lang::profile_for;
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

fn strip_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.trim().to_string()
}

pub fn parse(payload: &Value, lang: &str) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let Some(items) = payload
        .get("query")
        .and_then(|q| q.get("search"))
        .and_then(Value::as_array)
    else {
        return out;
    };
    for item in items {
        let title = item.get("title").and_then(Value::as_str).unwrap_or("");
        if title.is_empty() {
            continue;
        }
        let snippet = strip_tags(item.get("snippet").and_then(Value::as_str).unwrap_or(""));
        let url = crate::clean::clean_url(&format!(
            "https://{lang}.wikipedia.org/wiki/{}",
            title.replace(' ', "_")
        ));
        out.push(SearchResult {
            title: title.to_string(),
            url,
            snippet,
            engine: "wikipedia".to_string(),
            published: None,
            source: None,
            stats: None,
        });
    }
    out
}

pub async fn search(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    gate().wait("wikipedia").await;
    let wiki = profile_for(opts.lang).wiki;
    let limit = opts.count.clamp(1, 20).to_string();
    let params = [
        ("action", "query"),
        ("format", "json"),
        ("list", "search"),
        ("srsearch", query),
        ("srlimit", &limit),
        ("srprop", "snippet"),
    ];
    let resp = client
        .get(format!("https://{wiki}.wikipedia.org/w/api.php"))
        .query(&params)
        .header("accept-language", accept_language(opts.lang))
        .send()
        .await
        .map_err(|e| EngineError::new("wikipedia", e.to_string()))?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        return Err(crate::http::response_error("wikipedia", &resp));
    }
    let payload: Value = resp
        .json()
        .await
        .map_err(|_| EngineError::new("wikipedia", "invalid JSON"))?;
    let mut results = parse(&payload, wiki);
    results.truncate(opts.count as usize);
    Ok(results)
}
