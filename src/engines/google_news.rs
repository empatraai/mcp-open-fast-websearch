//! News engines via RSS: Google News (primary) and Bing News (fallback).

use rss::Channel;

use crate::dates::parse_pubdate;
use crate::http::{accept_language, gate};
use crate::lang::profile_for;
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

const GOOGLE_NEWS_URL: &str = "https://news.google.com/rss/search";
const BING_NEWS_URL: &str = "https://www.bing.com/news/search";

fn iso_or_raw(pub_date: Option<&str>) -> Option<String> {
    pub_date.and_then(|raw| parse_pubdate(raw).map(|d| d.format("%Y-%m-%d").to_string()))
}

fn channel_to_results(channel: Channel, engine: &str) -> Vec<SearchResult> {
    channel
        .items()
        .iter()
        .filter_map(|item| {
            let title = item.title().unwrap_or("").trim().to_string();
            let link = item.link().unwrap_or("").trim().to_string();
            if title.is_empty() || link.is_empty() {
                return None;
            }
            Some(SearchResult {
                title,
                url: link,
                snippet: String::new(),
                engine: engine.to_string(),
                published: iso_or_raw(item.pub_date()),
                source: item.source().and_then(|s| {
                    s.title().map(str::to_string).or_else(|| {
                        let url = s.url();
                        (!url.is_empty()).then(|| url.to_string())
                    })
                }),
                stats: None,
            })
        })
        .collect()
}

async fn fetch_rss(
    client: &reqwest::Client,
    url: &str,
    params: &[(&str, &str)],
    lang: &str,
    engine: &str,
    count: u32,
) -> EngineResult {
    let resp = client
        .get(url)
        .query(params)
        .header("accept-language", accept_language(lang))
        .send()
        .await
        .map_err(|e| EngineError::new(engine, e.to_string()))?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        return Err(crate::http::response_error(engine, &resp));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| EngineError::new(engine, e.to_string()))?;
    let channel = Channel::read_from(body.as_bytes())
        .map_err(|e| EngineError::new(engine, format!("RSS parse error: {e}")))?;
    let mut results = channel_to_results(channel, engine);
    results.truncate(count as usize);
    Ok(results)
}

/// Google News RSS (primary news provider).
pub async fn google_news(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    gate().wait("gnews").await;
    let prof = profile_for(opts.lang);
    let params = [
        ("q", query),
        ("hl", prof.news_hl),
        ("gl", prof.news_gl),
        ("ceid", prof.news_ceid),
    ];
    fetch_rss(
        client,
        GOOGLE_NEWS_URL,
        &params,
        opts.lang,
        "gnews",
        opts.count,
    )
    .await
}

/// Bing News RSS (fallback news provider).
pub async fn bing_news(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    gate().wait("bing_news").await;
    let prof = profile_for(opts.lang);
    let params = [
        ("q", query),
        ("format", "rss"),
        ("mkt", prof.bing_mkt),
        ("setlang", prof.bing_setlang),
    ];
    fetch_rss(
        client,
        BING_NEWS_URL,
        &params,
        opts.lang,
        "bing_news",
        opts.count,
    )
    .await
}
