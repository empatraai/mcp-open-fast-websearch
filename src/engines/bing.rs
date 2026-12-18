//! Bing SERP scraping engine (primary web engine).
//!
//! Bing returns a full server-rendered SERP to a plain HTTP GET. Result URLs
//! are wrapped in `bing.com/ck/a?!...&u=a1<base64>` redirects; we decode them.

use base64::engine::general_purpose::URL_SAFE;
use base64::Engine;
use scraper::{Html, Selector};

use crate::http::{accept_language, gate, health};
use crate::lang::profile_for;
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

const BING_URL: &str = "https://www.bing.com/search";

fn time_filter_bing(tf: &str) -> Option<&'static str> {
    match tf {
        "day" => Some("ex1:\"ez1\""),
        "week" => Some("ex1:\"ez2\""),
        "month" => Some("ex1:\"ez3\""),
        _ => None,
    }
}

/// Decode Bing's /ck/a click-redirect wrapper into the target URL.
pub fn decode_href(href: &str) -> String {
    if !href.contains("bing.com/ck/a") {
        return href.to_string();
    }
    let Ok(parsed) = url::Url::parse(href) else {
        return href.to_string();
    };
    for (key, value) in parsed.query_pairs() {
        if key != "u" {
            continue;
        }
        let Some(value) = value.strip_prefix("a1") else {
            return href.to_string();
        };
        let pad = (4 - value.len() % 4) % 4;
        let mut padded = value.to_string();
        for _ in 0..pad {
            padded.push('=');
        }
        if let Ok(decoded) = URL_SAFE.decode(&padded) {
            if let Ok(text) = String::from_utf8(decoded) {
                return text;
            }
        }
    }
    href.to_string()
}

pub fn parse(html: &str) -> Vec<SearchResult> {
    let document = Html::parse_document(html);
    let Ok(item_sel) = Selector::parse("li.b_algo") else {
        return Vec::new();
    };
    let Ok(title_sel) = Selector::parse("h2 a") else {
        return Vec::new();
    };
    let Ok(any_link_sel) = Selector::parse("a[href]") else {
        return Vec::new();
    };
    let Ok(snippet_sel) = Selector::parse(".b_caption p, p.b_lineClamp2, .b_lineClamp2") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in document.select(&item_sel) {
        let link = item
            .select(&title_sel)
            .next()
            .or_else(|| item.select(&any_link_sel).next());
        let Some(link) = link else { continue };
        let title: String = link.text().collect();
        let title = title.trim().to_string();
        let href = link.value().attr("href").unwrap_or("");
        let url = decode_href(href);
        if title.is_empty() || !url.starts_with("http") {
            continue;
        }
        let snippet: String = item
            .select(&snippet_sel)
            .next()
            .map(|node| node.text().collect())
            .unwrap_or_default();
        out.push(SearchResult {
            title,
            url,
            snippet: snippet.trim().to_string(),
            engine: "bing".to_string(),
            published: None,
            source: None,
            stats: None,
        });
    }
    out
}

/// Why an empty Bing response is a block rather than "no matches".
///
/// Bing sometimes answers with a captcha or an anti-bot/JS shell that has no
/// SERP markup at all (`b_results`, `b_algo`). Reporting that as an engine
/// failure makes it visible in `engines_failed` and lets failover show up in
/// the diagnostics instead of a silent empty result set.
fn challenged_reason(body: &str) -> Option<&'static str> {
    let lower = body.to_lowercase();
    if lower.contains("captcha") {
        return Some("captcha challenge");
    }
    // No result cards (`b_algo`) in a 200 response: either an explicit
    // "There are no results" page (`b_no`, often a soft block from a
    // datacenter/foreign IP — seen on ordinary queries) or a bare anti-bot
    // shell without any SERP markup.
    if !lower.contains("b_algo") {
        if lower.contains("b_no") {
            return Some("empty SERP (no result cards; possible soft block)");
        }
        if !lower.contains("b_results") {
            return Some("unexpected SERP markup (anti-bot challenge)");
        }
    }
    None
}

pub async fn search(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    gate().wait("bing").await;
    let prof = profile_for(opts.lang);
    let mut results: Vec<SearchResult> = Vec::new();
    let needed = opts.offset.saturating_add(opts.count);
    let pages = needed.div_ceil(10).clamp(1, 3);
    for page in 0..pages {
        let first = opts.offset + page * 10 + 1;
        let mut params: Vec<(&str, String)> = vec![
            ("q", query.to_string()),
            ("mkt", prof.bing_mkt.to_string()),
            ("setlang", prof.bing_setlang.to_string()),
            ("first", first.to_string()),
            ("form", "SERP".to_string()),
        ];
        if let Some(tf) = opts.time_filter.and_then(time_filter_bing) {
            params.push(("filters", tf.to_string()));
        }
        let resp = client
            .get(BING_URL)
            .query(&params)
            .header("accept-language", accept_language(opts.lang))
            .send()
            .await
            .map_err(|e| EngineError::new("bing", e.to_string()))?;
        let status = resp.status();
        if status != reqwest::StatusCode::OK {
            return Err(crate::http::response_error("bing", &resp));
        }
        let body = resp
            .text()
            .await
            .map_err(|e| EngineError::new("bing", e.to_string()))?;
        let page_results = parse(&body);
        if page_results.is_empty() {
            if page == 0 {
                if let Some(reason) = challenged_reason(&body) {
                    return Err(EngineError::new("bing", reason));
                }
            }
            break;
        }
        let page_len = page_results.len();
        results.extend(page_results);
        if page_len < 10 {
            break;
        }
    }
    health().mark_ok("bing");
    // `first=` already applies the offset server-side; no extra slicing.
    Ok(results.into_iter().take(opts.count as usize).collect())
}

/// Convenience: use the shared client for the given language.
pub async fn search_shared(query: &str, opts: &EngineOpts) -> EngineResult {
    search(crate::http::client(opts.lang), query, opts).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_antibot_shell_and_captcha_as_failures() {
        assert_eq!(
            challenged_reason("<html><body><script>challenge()</script></body></html>"),
            Some("unexpected SERP markup (anti-bot challenge)")
        );
        assert_eq!(
            challenged_reason("<html><body>please solve the CAPTCHA</body></html>"),
            Some("captcha challenge")
        );
        assert_eq!(
            challenged_reason(
                r#"<html><body><ol id="b_results"><li class="b_no"><h1>There are no results for x</h1></li></ol></body></html>"#
            ),
            Some("empty SERP (no result cards; possible soft block)")
        );
        let serp = r#"<html><body><ol id="b_results"><li class="b_algo"><h2><a href="https://example.org">E</a></h2></li></ol></body></html>"#;
        assert_eq!(challenged_reason(serp), None);
    }
}
