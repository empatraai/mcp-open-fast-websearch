//! Brave Search SERP engine (key-free, primary fallback for Bing).
//!
//! Brave server-renders its SERP to a plain HTTP GET: web results are
//! `div.snippet[data-type="web"]` cards with a `<cite class="snippet-url">`
//! breadcrumb and an optional `<span class="t-secondary">` age label. Result
//! links are cloaked behind `/go/v1/<token>`; sending the search page URL as
//! `Referer` makes the cloak answer `302 Location: <target>` in ~0.5s, so the
//! selected results are resolved concurrently with a bounded budget. A token
//! that does not resolve is NOT replaced by a URL rebuilt from the semantic
//! `<cite>` breadcrumb (that fabricated non-existent paths) — such a card is
//! dropped, while translated results still expose `a.show-original` directly.
//!
//! Freshness filters (`tf=`): `pd` day, `pw` week, `pm` month, `py` year.
//! Paging: `offset=` is the 0-based page index (20 web cards per page).

use std::time::Duration;

use futures::stream::{self, StreamExt};
use scraper::{Html, Selector};

use crate::dates;
use crate::http::{accept_language, gate, health};
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

const BRAVE_URL: &str = "https://search.brave.com/search";
const BRAVE_ORIGIN: &str = "https://search.brave.com";
const PAGE_SIZE: usize = 20;
/// Per-token resolve timeout; late tokens fall back to the breadcrumb URL.
const TOKEN_TIMEOUT: Duration = Duration::from_millis(2500);
/// Overall budget for resolving all cloaked links of one SERP.
const RESOLVE_BUDGET: Duration = Duration::from_millis(2800);
const RESOLVE_CONCURRENCY: usize = 8;

fn time_filter_brave(tf: &str) -> Option<&'static str> {
    match tf {
        "day" => Some("pd"),
        "week" => Some("pw"),
        "month" => Some("pm"),
        "year" => Some("py"),
        _ => None,
    }
}

/// One parsed SERP card. `url` is set when Brave exposes the target directly
/// (`a.show-original` / a plain link); otherwise the link is cloaked and only
/// `token` is known until [`resolve_tokens`] turns it into a real URL.
#[derive(Clone, Debug, Default)]
pub struct Card {
    pub title: String,
    pub url: String,
    pub token: Option<String>,
    pub snippet: String,
    /// Human age label from the snippet ("15 декабря 2024 г.", "3 недели назад").
    pub age_hint: Option<String>,
    /// URL rebuilt from the `<cite>` breadcrumb; used only if resolution fails.
    pub fallback_url: String,
}

fn normalize_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_brave_host(url: &str) -> bool {
    url::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
        .map(|h| h == "brave.com" || h.ends_with(".brave.com") || h.ends_with(".brave.app"))
        .unwrap_or(false)
}

/// A breadcrumb segment that looks like a real URL path chunk.
fn is_slug(segment: &str) -> bool {
    !segment.is_empty()
        && segment
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~' | '/' | '%'))
}

/// Rebuild a URL from an old-style Brave `<cite>` breadcrumb, e.g.
/// `https://fastapi.tiangolo.com › ru  › tutorial  › dependencies`
/// → `https://fastapi.tiangolo.com/ru/tutorial/dependencies`.
///
/// Brave also renders *semantic* breadcrumbs ("site › section › page title")
/// when the path is long or the query is translated. Rebuilding a URL from
/// those invents paths that do not exist (`reddit.com/r/rust` for a post,
/// `udemy.com/development` for a course), so a breadcrumb containing any
/// non-slug segment is rejected: the caller drops the card instead of
/// returning a fabricated link.
pub fn url_from_breadcrumb(text: &str) -> String {
    let cleaned = normalize_ws(text);
    let mut parts = cleaned.split('›');
    let Some(head) = parts.next() else {
        return String::new();
    };
    let head = head.trim();
    if !head.starts_with("http") {
        return String::new();
    }
    let base = head.trim_end_matches('/');
    let mut path: Vec<String> = Vec::new();
    for segment in parts {
        let segment = segment.trim().trim_matches('/');
        if segment.is_empty() {
            continue;
        }
        let lower = segment.to_ascii_lowercase();
        if matches!(lower.as_str(), "home" | "index" | "homepage") {
            continue;
        }
        if !is_slug(segment) {
            return String::new();
        }
        path.push(segment.to_string());
    }
    if path.is_empty() {
        format!("{base}/")
    } else {
        format!("{base}/{}", path.join("/"))
    }
}

/// Extract the destination from the "Check this link" interstitial page that
/// `/go/v1/<token>` serves without a search Referer.
fn parse_destination(html: &str) -> Option<String> {
    let doc = Html::parse_document(html);
    let selector = Selector::parse("a.destination[href]").ok()?;
    let href = doc
        .select(&selector)
        .next()?
        .value()
        .attr("href")?
        .to_string();
    href.starts_with("http").then_some(href)
}

/// Parse web-result cards out of a Brave SERP page.
pub fn parse_cards(html: &str) -> Vec<Card> {
    let doc = Html::parse_document(html);
    let (Ok(card_sel), Ok(anchor_sel), Ok(original_sel)) = (
        Selector::parse(r#"div[data-type="web"]"#),
        Selector::parse("a[href]"),
        Selector::parse("a.show-original[href]"),
    ) else {
        return Vec::new();
    };
    let Ok(specific_title_sel) = Selector::parse("div.search-snippet-title") else {
        return Vec::new();
    };
    let Ok(title_sel) = Selector::parse("div.title") else {
        return Vec::new();
    };
    let Ok(generic_content_sel) = Selector::parse("div.generic-snippet div.content") else {
        return Vec::new();
    };
    let Ok(content_sel) = Selector::parse("div.content") else {
        return Vec::new();
    };
    let Ok(age_sel) = Selector::parse("span.t-secondary") else {
        return Vec::new();
    };
    let Ok(cite_sel) = Selector::parse("cite.snippet-url") else {
        return Vec::new();
    };

    let mut cards = Vec::new();
    for card in doc.select(&card_sel) {
        let title_el = card
            .select(&specific_title_sel)
            .next()
            .or_else(|| card.select(&title_sel).next());
        let title = title_el
            .map(|el| {
                el.value()
                    .attr("title")
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| normalize_ws(&el.text().collect::<String>()))
            })
            .unwrap_or_default();

        let original = card
            .select(&original_sel)
            .next()
            .and_then(|a| a.value().attr("href"))
            .filter(|h| h.starts_with("http"))
            .map(|h| h.to_string());

        let mut token: Option<String> = None;
        let mut direct: Option<String> = None;
        for anchor in card.select(&anchor_sel) {
            let href = anchor.value().attr("href").unwrap_or("");
            if href.starts_with("/go/v1/") || href.starts_with("https://search.brave.com/go/v1/") {
                if token.is_none() {
                    token = Some(href.to_string());
                }
            } else if href.starts_with("http") && direct.is_none() && !is_brave_host(href) {
                direct = Some(href.to_string());
            }
        }
        let url = original.or(direct).unwrap_or_default();

        let content = card
            .select(&generic_content_sel)
            .next()
            .or_else(|| card.select(&content_sel).next());
        let (snippet, age_hint) = match content {
            Some(node) => {
                let age = node
                    .select(&age_sel)
                    .next()
                    .map(|el| normalize_ws(&el.text().collect::<String>()))
                    .filter(|s| !s.is_empty());
                let full = normalize_ws(&node.text().collect::<String>());
                let text = match &age {
                    Some(label) => full
                        .strip_prefix(label.as_str())
                        .unwrap_or(&full)
                        .trim_start_matches([' ', '-', '–', '—', '·', ':', ','])
                        .trim()
                        .to_string(),
                    None => full,
                };
                let hint = age
                    .map(|label| {
                        label
                            .trim_end_matches([' ', '-', '–', '—', '·'])
                            .trim()
                            .to_string()
                    })
                    .filter(|s| !s.is_empty());
                (text, hint)
            }
            None => (String::new(), None),
        };

        let fallback_url = card
            .select(&cite_sel)
            .next()
            .map(|cite| url_from_breadcrumb(&cite.text().collect::<String>()))
            .unwrap_or_default();

        if title.is_empty() && url.is_empty() && token.is_none() {
            continue;
        }
        cards.push(Card {
            title,
            url,
            token,
            snippet,
            age_hint,
            fallback_url,
        });
    }
    cards
}

/// Resolve `/go/v1/<token>` cloak paths to real URLs concurrently.
///
/// Returns a `Vec` aligned with `paths`; `None` means the token did not
/// resolve within the per-token timeout / overall budget.
async fn resolve_tokens(
    paths: Vec<String>,
    referer: &str,
    lang: &'static str,
) -> Vec<Option<String>> {
    if paths.is_empty() {
        return Vec::new();
    }
    let client = crate::http::client_no_redirect();
    let accept_lang = accept_language(lang);
    let mut out: Vec<Option<String>> = vec![None; paths.len()];
    let mut stream = stream::iter(paths.into_iter().enumerate().map(|(index, path)| {
        let referer = referer.to_string();
        async move {
            let url = if path.starts_with("http") {
                path
            } else {
                format!("{BRAVE_ORIGIN}{path}")
            };
            let request = client
                .get(&url)
                .header("referer", referer)
                .header(
                    "accept",
                    "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                )
                .header("accept-language", accept_lang);
            let found = match tokio::time::timeout(TOKEN_TIMEOUT, request.send()).await {
                Ok(Ok(resp)) => {
                    let status = resp.status();
                    if status.is_redirection() {
                        resp.headers()
                            .get("location")
                            .and_then(|v| v.to_str().ok())
                            .map(|s| s.to_string())
                    } else if status == reqwest::StatusCode::OK {
                        resp.text()
                            .await
                            .ok()
                            .and_then(|body| parse_destination(&body))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            (index, found.filter(|u| u.starts_with("http")))
        }
    }))
    .buffer_unordered(RESOLVE_CONCURRENCY);

    let _ = tokio::time::timeout(RESOLVE_BUDGET, async {
        while let Some((index, found)) = stream.next().await {
            out[index] = found;
        }
    })
    .await;
    out
}

pub async fn search(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    gate().wait("brave").await;
    let offset = opts.offset as usize;
    let count = opts.count as usize;
    let start_page = offset / PAGE_SIZE;
    let skip_within = offset % PAGE_SIZE;
    let pages = (skip_within + count).div_ceil(PAGE_SIZE).clamp(1, 2);

    let mut cards: Vec<Card> = Vec::new();
    let mut referer = String::new();
    for page in 0..pages {
        let page_index = start_page + page;
        let mut params: Vec<(&str, String)> =
            vec![("q", query.to_string()), ("source", "web".to_string())];
        if page_index > 0 {
            params.push(("offset", page_index.to_string()));
        }
        if let Some(tf) = opts.time_filter.and_then(time_filter_brave) {
            params.push(("tf", tf.to_string()));
        }
        let mut url =
            url::Url::parse(BRAVE_URL).map_err(|e| EngineError::new("brave", e.to_string()))?;
        {
            let mut qp = url.query_pairs_mut();
            for (key, value) in &params {
                qp.append_pair(key, value);
            }
        }
        let page_url = url.to_string();
        let resp = client
            .get(url)
            .header("accept-language", accept_language(opts.lang))
            .header(
                "accept",
                "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            )
            .send()
            .await
            .map_err(|e| EngineError::new("brave", e.to_string()))?;
        let status = resp.status();
        if status != reqwest::StatusCode::OK {
            return Err(crate::http::response_error("brave", &resp));
        }
        let body = resp
            .text()
            .await
            .map_err(|e| EngineError::new("brave", e.to_string()))?;
        let page_cards = parse_cards(&body);
        if page_cards.is_empty() {
            if page == 0 {
                let lower = body.to_ascii_lowercase();
                if lower.contains("captcha") || lower.contains("unusual traffic") {
                    return Err(EngineError::new("brave", "captcha challenge"));
                }
            }
            break;
        }
        let got = page_cards.len();
        cards.extend(page_cards);
        referer = page_url;
        if got < PAGE_SIZE {
            break;
        }
    }

    let selected: Vec<Card> = cards.into_iter().skip(skip_within).take(count).collect();
    if selected.is_empty() {
        return Ok(Vec::new());
    }

    // Only cloaked cards without a direct URL need a token round-trip.
    let mut token_index: Vec<Option<usize>> = Vec::with_capacity(selected.len());
    let mut token_paths: Vec<String> = Vec::new();
    for card in &selected {
        if card.url.is_empty() {
            if let Some(path) = &card.token {
                token_index.push(Some(token_paths.len()));
                token_paths.push(path.clone());
                continue;
            }
        }
        token_index.push(None);
    }
    let resolved = resolve_tokens(token_paths, &referer, opts.lang).await;

    let mut results: Vec<SearchResult> = Vec::with_capacity(selected.len());
    for (i, card) in selected.into_iter().enumerate() {
        if card.title.is_empty() {
            continue;
        }
        let url = if !card.url.is_empty() {
            card.url.clone()
        } else if let Some(idx) = token_index[i] {
            match resolved.get(idx).and_then(|v| v.clone()) {
                Some(target) => target,
                None => card.fallback_url.clone(),
            }
        } else {
            card.fallback_url.clone()
        };
        if !url.starts_with("http") || is_brave_host(&url) {
            continue;
        }
        let mut result = SearchResult::new(card.title, url, "brave");
        result.snippet = card.snippet;
        if let Some(age) = card.age_hint.as_deref() {
            if let Some(parsed) = dates::parse_date_from_text(age, None) {
                result.published = Some(parsed.format("%Y-%m-%d").to_string());
            }
        }
        results.push(result);
    }
    health().mark_ok("brave");
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebuilds_urls_from_breadcrumbs() {
        assert_eq!(
            url_from_breadcrumb("https://fastapi.tiangolo.com › ru  › tutorial  › dependencies"),
            "https://fastapi.tiangolo.com/ru/tutorial/dependencies"
        );
        assert_eq!(url_from_breadcrumb("https://tokio.rs"), "https://tokio.rs/");
        assert_eq!(
            url_from_breadcrumb("https://github.com › tokio-rs › tokio"),
            "https://github.com/tokio-rs/tokio"
        );
        // Semantic breadcrumbs (localized labels / page titles) are rejected:
        // rebuilding them would fabricate non-existent URLs.
        assert_eq!(
            url_from_breadcrumb(
                "https://blog.jetbrains.com › home › rustrover › how to learn rust in 2026: a complete beginner’s guide"
            ),
            ""
        );
        assert_eq!(
            url_from_breadcrumb(
                "https://reddit.com › r/rust › what do you think is the best way to learn rust?"
            ),
            ""
        );
        assert_eq!(
            url_from_breadcrumb(
                "https://purpleschool.ru › база знаний › python › функции в python"
            ),
            ""
        );
        assert_eq!(url_from_breadcrumb("no link here"), "");
    }

    #[test]
    fn parses_ru_serp_fixture() {
        let html = include_str!("../../tests/fixtures/brave_ru.html");
        let cards = parse_cards(html);
        assert!(cards.len() >= 15, "cards: {}", cards.len());

        let first = &cards[0];
        assert_eq!(first.title, "Зависимости - FastAPI");
        assert!(first
            .token
            .as_deref()
            .is_some_and(|t| t.starts_with("/go/v1/")));
        assert!(
            first.url.is_empty(),
            "cloaked card must not invent a direct URL"
        );
        assert_eq!(
            first.fallback_url,
            "https://fastapi.tiangolo.com/ru/tutorial/dependencies"
        );
        assert!(
            first.snippet.contains("FastAPI"),
            "snippet: {:?}",
            first.snippet
        );
        assert!(
            !first.snippet.contains("2024"),
            "age label must be stripped from the snippet"
        );
        assert!(first.age_hint.is_none());

        // Translated reddit card: Brave exposes the original link directly.
        let reddit = cards
            .iter()
            .find(|c| c.url.contains("reddit.com/r/FastAPI/"))
            .expect("show-original link parsed");
        assert_eq!(reddit.age_hint.as_deref(), Some("15 декабря 2024 г."));
        assert!(!reddit.title.is_empty());

        // Age label "1 неделю назад" is parsed by the date layer.
        let relative = cards
            .iter()
            .find(|c| c.age_hint.as_deref() == Some("1 неделю назад"))
            .expect("relative age parsed");
        assert!(dates::parse_date_from_text(relative.age_hint.as_deref().unwrap(), None).is_some());
    }

    #[test]
    fn parses_en_serp_fixture() {
        let html = include_str!("../../tests/fixtures/brave_en.html");
        let cards = parse_cards(html);
        assert!(cards.len() >= 15, "cards: {}", cards.len());
        let first = &cards[0];
        assert_eq!(first.title, "Tokio - An asynchronous Rust runtime");
        assert!(first
            .token
            .as_deref()
            .is_some_and(|t| t.starts_with("/go/v1/")));
        assert_eq!(first.fallback_url, "https://tokio.rs/");

        let github = cards
            .iter()
            .find(|c| c.fallback_url == "https://github.com/tokio-rs/tokio")
            .expect("breadcrumb URL");
        assert_eq!(github.age_hint.as_deref(), Some("1 week ago"));
    }

    #[test]
    fn parses_interstitial_destination() {
        let html = r#"<html><body><a class="destination svelte-1" href="https://tokio.rs/">Continue</a></body></html>"#;
        assert_eq!(
            parse_destination(html).as_deref(),
            Some("https://tokio.rs/")
        );
        assert_eq!(parse_destination("<html><body>nope</body></html>"), None);
    }
}
