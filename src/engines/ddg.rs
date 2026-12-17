//! DuckDuckGo HTML-endpoint engine (no key, no JS), via browser-impersonating
//! primp client (TLS/HTTP2 fingerprints) because DDG answers anomaly
//! challenges (HTTP 202) to non-browser fingerprints.

use form_urlencoded::Serializer;
use scraper::{Html, Selector};

use crate::http::{ddg_client, gate};
use crate::lang::profile_for;
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

const DDG_URL: &str = "https://html.duckduckgo.com/html/";

fn time_filter_ddg(tf: &str) -> Option<&'static str> {
    match tf {
        "day" => Some("d"),
        "week" => Some("w"),
        "month" => Some("m"),
        _ => None,
    }
}

/// Extract the real target URL from DDG's /l/?uddg=<encoded> wrapper.
pub fn decode_uddg(href: &str) -> String {
    let Some(pos) = href.find("uddg=") else {
        return if href.starts_with("http") {
            href.to_string()
        } else {
            String::new()
        };
    };
    let rest = &href[pos + 5..];
    let encoded = rest.split('&').next().unwrap_or("");
    form_urlencoded::parse(encoded.as_bytes())
        .next()
        .map(|(_, v)| v.into_owned())
        .unwrap_or_default()
}

pub fn parse(html: &str) -> Vec<SearchResult> {
    let document = Html::parse_document(html);
    let Ok(body_sel) = Selector::parse("div.result__body") else {
        return Vec::new();
    };
    let Ok(link_sel) = Selector::parse("a.result__a") else {
        return Vec::new();
    };
    let Ok(snippet_sel) = Selector::parse(".result__snippet") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for body in document.select(&body_sel) {
        let Some(link) = body.select(&link_sel).next() else {
            continue;
        };
        let title: String = link.text().collect();
        let title = title.trim().to_string();
        let href = link.value().attr("href").unwrap_or("");
        let url = decode_uddg(href);
        if title.is_empty() || url.is_empty() {
            continue;
        }
        let snippet: String = body
            .select(&snippet_sel)
            .next()
            .map(|node| node.text().collect())
            .unwrap_or_default();
        out.push(SearchResult {
            title,
            url,
            snippet: snippet.trim().to_string(),
            engine: "ddg".to_string(),
            published: None,
            source: None,
            stats: None,
        });
    }
    out
}

pub async fn search(_client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    gate().wait("ddg").await;
    let prof = profile_for(opts.lang);
    let url = {
        let mut serializer = Serializer::new(String::new());
        serializer.append_pair("q", query);
        serializer.append_pair("kl", prof.ddg_kl);
        if let Some(df) = opts.time_filter.and_then(time_filter_ddg) {
            serializer.append_pair("df", df);
        }
        if opts.offset > 0 {
            serializer.append_pair("s", &opts.offset.to_string());
        }
        format!("{DDG_URL}?{}", serializer.finish())
    };
    let resp = ddg_client()
        .get(url)
        .send()
        .await
        .map_err(|e| EngineError::new("ddg", e.to_string()))?;
    let status: u16 = resp.status().into();
    if status == 202 {
        return Err(EngineError::new("ddg", "anomaly challenge (HTTP 202)").with_status(202));
    }
    if status != 200 {
        return Err(EngineError::new("ddg", format!("HTTP {status}")).with_status(status));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| EngineError::new("ddg", e.to_string()))?;
    let mut results = parse(&body);
    results.truncate(opts.count as usize);
    Ok(results)
}
