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
            let title = crate::clean::clean_text(item.title().unwrap_or("").trim());
            let link = item.link().unwrap_or("").trim().to_string();
            if title.is_empty() || link.is_empty() {
                return None;
            }
            let source = item
                .source()
                .and_then(|s| {
                    s.title().map(str::to_string).or_else(|| {
                        let url = s.url();
                        (!url.is_empty()).then(|| url.to_string())
                    })
                })
                .map(|s| crate::clean::clean_text(&s))
                .filter(|s| !s.is_empty());
            // Google News prefixes the publisher into the headline
            // ("Headline - Publisher"); the publisher is already in `source`.
            let title = crate::clean::strip_source_suffix(&title, source.as_deref());
            Some(SearchResult {
                title,
                url: crate::clean::clean_url(&link),
                snippet: String::new(),
                engine: engine.to_string(),
                published: iso_or_raw(item.pub_date()),
                source,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_publisher_suffix_and_cleans_title() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel><title>News</title><link>https://news.google.com/</link><description>d</description>
          <item>
            <title>Rust &amp; Tokio release - Example News</title>
            <link>https://news.google.com/rss/articles/ABC123?oc=5</link>
            <pubDate>Thu, 17 Dec 2026 10:00:00 GMT</pubDate>
            <source url="https://example.news">Example News</source>
          </item>
        </channel></rss>"#;
        let channel = Channel::read_from(xml.as_bytes()).expect("rss");
        let results = channel_to_results(channel, "gnews");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Rust & Tokio release");
        assert_eq!(results[0].source.as_deref(), Some("Example News"));
        assert_eq!(results[0].published.as_deref(), Some("2026-12-17"));
    }
}
