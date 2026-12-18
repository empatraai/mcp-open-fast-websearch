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
    // `form_urlencoded::parse` expects `key=value`; the encoded target URL
    // contains no literal `=`, so give it a dummy key instead of passing the
    // URL as a bare key (which used to decode to an empty string).
    let keyed = format!("u={encoded}");
    form_urlencoded::parse(keyed.as_bytes())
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
        // DuckDuckGo ads are wrapped as `duckduckgo.com/y.js?ad_domain=...`;
        // they are sponsored placements, not organic results.
        if url.contains("duckduckgo.com/y.js") || url.contains("ad_domain=") {
            continue;
        }
        let snippet: String = body
            .select(&snippet_sel)
            .next()
            .map(|node| node.text().collect())
            .unwrap_or_default();
        out.push(SearchResult {
            title: crate::clean::clean_text(&title),
            url: crate::clean::clean_url(&url),
            snippet: crate::clean::clean_text(&snippet),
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

#[cfg(test)]
mod tests {
    use super::*;

    const MIXED: &str = r#"
      <div class="results">
        <div class="result result--ad">
          <div class="result__body">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fduckduckgo.com%2Fy.js%3Fad_domain%3Dudemy.com%26ad_provider%3Dbingv7aa">Rust course ad</a>
            <a class="result__snippet">Sponsored</a>
          </div>
        </div>
        <div class="result">
          <div class="result__body">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2Flearn%2F&amp;rut=abc">Learn Rust &amp; more</a>
            <a class="result__snippet">The Rust book &amp; examples</a>
          </div>
        </div>
      </div>"#;

    #[test]
    fn decodes_uddg_and_skips_ad_results() {
        let results = parse(MIXED);
        assert_eq!(results.len(), 1, "ad card must be filtered out");
        assert_eq!(results[0].title, "Learn Rust & more");
        assert_eq!(results[0].url, "https://rust-lang.org/learn/");
        assert_eq!(results[0].snippet, "The Rust book & examples");
        assert_eq!(
            decode_uddg("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2F&rut=x"),
            "https://example.com/"
        );
        assert_eq!(
            decode_uddg("https://example.org/a"),
            "https://example.org/a"
        );
    }
}
