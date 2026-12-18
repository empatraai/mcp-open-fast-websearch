//! Telegram search via keyless public search services.
//!
//! * **Lyzem** (`https://lyzem.com`) — independent search engine over public
//!   Telegram content: channels, groups, bots, telegra.ph pages and channel
//!   posts/messages (`f=all|channels|groups|bots|telegraph|messages`).
//!   Plain server-rendered HTML, no API key, `robots.txt` has no restrictions.
//! * **TgramSearch** (`https://tgramsearch.com`) — Russian Telegram channel
//!   directory with subscriber counts and descriptions; used as a fallback
//!   for channel queries when Lyzem is unavailable or empty (`robots.txt`
//!   allows `/search`).
//!
//! The official Telegram Bot API cannot search public channels/messages and
//! `t.me/s/<channel>` only covers one channel's web preview (and is
//! unreachable from some networks), so third-party public search engines are
//! the practical key-free option. Both sources are rate-gated (1 req/s).

use std::collections::{BTreeMap, HashSet};

use scraper::{Html, Selector};

use crate::http::{accept_language, gate};
use crate::types::{EngineError, EngineResult, SearchResult};

const LYZEM_URL: &str = "https://lyzem.com/search";
const TGRAM_URL: &str = "https://tgramsearch.com/search";
const LYZEM_PAGE_SIZE: u32 = 25;
/// Per-request budget for a Telegram source. Both sites normally answer in
/// well under a second; when one is unreachable from the current network the
/// shared 15 s client timeout made `telegram_search` wait twice as long
/// (Lyzem, then TgramSearch). Sources now run in parallel with this cap.
const SOURCE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(8);

fn clean(text: &str) -> String {
    crate::clean::clean_text(text)
}

/// `FASTSEARCH_DISABLE_ENGINES=lyzem,tgramsearch` skips a Telegram source
/// (diagnostics / failover testing, same env as the web engines).
fn source_disabled(name: &str) -> bool {
    std::env::var("FASTSEARCH_DISABLE_ENGINES")
        .ok()
        .map(|raw| {
            raw.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case(name))
        })
        .unwrap_or(false)
}

/// Normalise the requested Telegram kind. Returns `None` for unknown values.
pub fn normalize_kind(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "all" => Some("all"),
        "channels" | "channel" => Some("channels"),
        "groups" | "group" => Some("groups"),
        "messages" | "message" | "posts" | "post" => Some("messages"),
        "bots" | "bot" => Some("bots"),
        "telegraph" => Some("telegraph"),
        _ => None,
    }
}

/// Extract `@channel` from a public post URL such as
/// `https://t.me/python_3/1234` (private `/c/…` links yield `None`).
fn channel_from_tme_url(url: &str) -> Option<String> {
    let parsed = url::Url::parse(url).ok()?;
    let host = parsed.host_str()?.to_ascii_lowercase();
    if host != "t.me" && host != "telegram.me" && host != "www.t.me" {
        return None;
    }
    let first = parsed.path_segments()?.find(|s| !s.is_empty())?;
    if first.eq_ignore_ascii_case("s") || first.eq_ignore_ascii_case("c") {
        return None;
    }
    Some(first.trim_start_matches('@').to_string())
}

/// Parse a Lyzem search-results page into results.
///
/// Result cards are `li.search-result`; the type is in
/// `.search-result-type-wrapper[title]`, the link/title in
/// `.search-result-title a` and the description/snippet in
/// `.search-result-descr`. Post results have an empty title and a
/// `https://t.me/<channel>/<id>` link, so the channel name becomes the title.
pub fn parse_lyzem_html(html: &str, source: &str) -> Vec<SearchResult> {
    let document = Html::parse_document(html);
    let Ok(item_sel) = Selector::parse("li.search-result") else {
        return Vec::new();
    };
    let type_sel = Selector::parse(".search-result-type-wrapper").expect("static selector");
    let title_sel = Selector::parse(".search-result-title a").expect("static selector");
    let desc_sel = Selector::parse(".search-result-descr").expect("static selector");
    let desc_link_sel = Selector::parse(".search-result-descr a").expect("static selector");
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in document.select(&item_sel) {
        let kind = item
            .select(&type_sel)
            .next()
            .and_then(|node| node.value().attr("title"))
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let title_node = item.select(&title_sel).next();
        let mut title = title_node
            .map(|a| clean(&a.text().collect::<String>()))
            .unwrap_or_default();
        let mut url = title_node
            .and_then(|a| a.value().attr("href"))
            .unwrap_or("")
            .trim()
            .to_string();
        if !url.starts_with("http") {
            url = item
                .select(&desc_link_sel)
                .next()
                .and_then(|a| a.value().attr("href"))
                .unwrap_or("")
                .trim()
                .to_string();
        }
        if !url.starts_with("http") || !seen.insert(url.clone()) {
            continue;
        }
        let description = item
            .select(&desc_sel)
            .next()
            .map(|node| clean(&node.text().collect::<String>()))
            .unwrap_or_default();
        if crate::clean::looks_like_spam(&title) || crate::clean::looks_like_spam(&description) {
            continue;
        }
        // Channel descriptions often end with an ad block ("Купить рекламу
        // https://telega.in/...", "Реклама/сотрудничество ... ?direct").
        let mut snippet =
            crate::clean::truncate_chars(&crate::clean::strip_promo(&description), 280);
        let mut result_source = None;
        let is_post = kind == "post" || kind == "message";
        if is_post {
            if let Some(channel) = channel_from_tme_url(&url) {
                if title.is_empty() {
                    title = format!("@{channel}");
                }
                result_source = Some(format!("@{channel}"));
            }
            if title.is_empty() {
                title = "Telegram post".to_string();
            }
        } else if title.is_empty() {
            title = url
                .trim_end_matches('/')
                .rsplit('/')
                .next()
                .unwrap_or(&url)
                .to_string();
        }
        if snippet.is_empty() && kind == "channel" {
            snippet = "Telegram channel".to_string();
        }
        if crate::clean::looks_like_junk_title(&title) {
            continue;
        }
        out.push(SearchResult {
            title,
            url,
            snippet,
            engine: format!("telegram:{source}"),
            published: None,
            source: result_source,
            stats: (!kind.is_empty()).then_some(kind),
        });
    }
    out
}

/// Parse a TgramSearch results page (`div.tg-channel` cards).
pub fn parse_tgram_html(html: &str) -> Vec<SearchResult> {
    let document = Html::parse_document(html);
    let Ok(item_sel) = Selector::parse("div.tg-channel") else {
        return Vec::new();
    };
    let link_sel = Selector::parse(".tg-channel__link a").expect("static selector");
    let count_sel = Selector::parse(".tg-stat__user-count").expect("static selector");
    let desc_sel = Selector::parse(".tg-channel__description").expect("static selector");
    let cat_sel = Selector::parse(".tg-channel__categories").expect("static selector");
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in document.select(&item_sel) {
        let Some(link) = item.select(&link_sel).next() else {
            continue;
        };
        let name = clean(&link.text().collect::<String>());
        let href = link.value().attr("href").unwrap_or("").trim();
        if name.is_empty() || !href.starts_with("/join/") || !seen.insert(href.to_string()) {
            continue;
        }
        let subscribers = item
            .select(&count_sel)
            .next()
            .map(|node| clean(&node.text().collect::<String>()))
            .unwrap_or_default();
        let description = item
            .select(&desc_sel)
            .next()
            .map(|node| clean(&node.text().collect::<String>()))
            .unwrap_or_default();
        if crate::clean::looks_like_spam(&name)
            || crate::clean::looks_like_spam(&description)
            || crate::clean::looks_like_junk_title(&name)
        {
            continue;
        }
        let categories = item
            .select(&cat_sel)
            .next()
            .map(|node| clean(&node.text().collect::<String>()))
            .unwrap_or_default();
        let mut snippet = crate::clean::strip_promo(&description);
        if !categories.is_empty() {
            if !snippet.is_empty() {
                snippet.push_str(" · ");
            }
            snippet.push_str(&categories);
        }
        snippet = crate::clean::truncate_chars(&snippet, 280);
        out.push(SearchResult {
            title: name,
            url: format!("https://tgramsearch.com{href}"),
            snippet,
            engine: "telegram:tgramsearch".to_string(),
            published: None,
            source: None,
            stats: (!subscribers.is_empty()).then(|| format!("{subscribers} subscribers")),
        });
    }
    out
}

/// Search Lyzem. `kind` is one of `all|channels|groups|messages|bots|telegraph`
/// (already normalised via [`normalize_kind`]).
pub async fn lyzem_search(
    client: &reqwest::Client,
    query: &str,
    lang: &str,
    kind: &'static str,
    count: u32,
    offset: u32,
) -> EngineResult {
    gate().wait("lyzem").await;
    let skip = (offset % LYZEM_PAGE_SIZE) as usize;
    let start_page = offset / LYZEM_PAGE_SIZE + 1;
    let pages = ((skip as u32 + count).div_ceil(LYZEM_PAGE_SIZE)).clamp(1, 3);
    let mut results: Vec<SearchResult> = Vec::new();
    for page in 0..pages {
        let page_no = (start_page + page).to_string();
        let per_page = LYZEM_PAGE_SIZE.to_string();
        let resp = client
            .get(LYZEM_URL)
            .query(&[
                ("q", query),
                ("f", kind),
                ("per-page", per_page.as_str()),
                ("p", page_no.as_str()),
            ])
            .header("accept-language", accept_language(lang))
            .timeout(SOURCE_TIMEOUT)
            .send()
            .await
            .map_err(|e| EngineError::new("lyzem", e.to_string()))?;
        let status = resp.status();
        if status != reqwest::StatusCode::OK {
            return Err(crate::http::response_error("lyzem", &resp));
        }
        let body = resp
            .text()
            .await
            .map_err(|e| EngineError::new("lyzem", e.to_string()))?;
        let page_results = parse_lyzem_html(&body, "lyzem");
        if page_results.is_empty() {
            break;
        }
        results.extend(page_results);
        if results.len() >= skip + count as usize {
            break;
        }
    }
    Ok(results
        .into_iter()
        .skip(skip)
        .take(count as usize)
        .collect())
}

/// Search TgramSearch channel directory (Russian channels, subscriber counts).
pub async fn tgram_search(
    client: &reqwest::Client,
    query: &str,
    count: u32,
    offset: u32,
) -> EngineResult {
    gate().wait("tgramsearch").await;
    let page = (offset / 25 + 1).to_string();
    let resp = client
        .get(TGRAM_URL)
        .query(&[("query", query), ("page", page.as_str())])
        .header("accept-language", accept_language("ru"))
        .timeout(SOURCE_TIMEOUT)
        .send()
        .await
        .map_err(|e| EngineError::new("tgramsearch", e.to_string()))?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        return Err(crate::http::response_error("tgramsearch", &resp));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| EngineError::new("tgramsearch", e.to_string()))?;
    let mut results = parse_tgram_html(&body);
    let skip = (offset % 25) as usize;
    results = results
        .into_iter()
        .skip(skip)
        .take(count as usize)
        .collect();
    Ok(results)
}

/// Orchestrate Telegram sources: Lyzem is primary for every kind; TgramSearch
/// is the channel fallback when Lyzem fails or is empty. For channel kinds the
/// two are queried concurrently (both are capped by `SOURCE_TIMEOUT`), so an
/// unreachable source does not add a second sequential timeout; Lyzem still
/// wins when both answer. Returns `(results, sources_used, sources_failed)`.
pub async fn search(
    client: &reqwest::Client,
    query: &str,
    lang: &str,
    kind: &'static str,
    count: u32,
    offset: u32,
) -> (Vec<SearchResult>, Vec<String>, BTreeMap<String, String>) {
    let use_lyzem = !source_disabled("lyzem");
    let use_tgram = matches!(kind, "channels" | "all") && !source_disabled("tgramsearch");
    let mut used = Vec::new();
    let mut failed = BTreeMap::new();

    let (lyzem_out, tgram_out) = match (use_lyzem, use_tgram) {
        (true, true) => {
            let (lyzem, tgram) = tokio::join!(
                lyzem_search(client, query, lang, kind, count, offset),
                tgram_search(client, query, count, offset),
            );
            (Some(lyzem), Some(tgram))
        }
        (true, false) => (
            Some(lyzem_search(client, query, lang, kind, count, offset).await),
            None,
        ),
        (false, true) => (None, Some(tgram_search(client, query, count, offset).await)),
        (false, false) => (None, None),
    };

    let mut take = |results: EngineResult,
                    source: &str,
                    used: &mut Vec<String>|
     -> Option<Vec<SearchResult>> {
        match results {
            Ok(list) if !list.is_empty() => {
                used.push(source.to_string());
                Some(list)
            }
            Ok(_) => {
                failed.insert(source.to_string(), "empty result list".to_string());
                None
            }
            Err(err) => {
                failed.insert(source.to_string(), err.to_string());
                None
            }
        }
    };

    if let Some(results) = lyzem_out.and_then(|r| take(r, "lyzem", &mut used)) {
        return (results, used, failed);
    }
    if let Some(results) = tgram_out.and_then(|r| take(r, "tgramsearch", &mut used)) {
        return (results, used, failed);
    }
    (Vec::new(), used, failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LYZEM_CHANNEL: &str = r#"
      <ul class="search-results">
        <li class="search-result">
          <div class="search-result-type-wrapper" title="channel"><span>channel</span></div>
          <div class="search-result-info">
            <p class="search-result-title"><a href="https://t.me/python_3"> Python </a></p>
            <p class="search-result-descr"><a href="https://t.me/python_3">Python изучаем самостоятельно</a></p>
          </div>
        </li>
        <li class="search-result">
          <div class="search-result-type-wrapper" title="post"><span>post</span></div>
          <div class="search-result-info">
            <p class="search-result-title"><a href="https://t.me/pyHints/773"> </a></p>
            <p class="search-result-descr"><a href="https://t.me/pyHints/773">FastAPI <em>guide</em> for beginners</a></p>
          </div>
        </li>
        <li class="search-result">
          <div class="search-result-type-wrapper" title="telegraph"><span>telegraph</span></div>
          <div class="search-result-info">
            <p class="search-result-title"><a href="https://telegra.ph/Python-11-12">Python</a></p>
            <p class="search-result-descr"><a href="https://telegra.ph/Python-11-12">Статья о Python</a></p>
          </div>
        </li>
      </ul>"#;

    #[test]
    fn parses_lyzem_channels_and_posts() {
        let results = parse_lyzem_html(LYZEM_CHANNEL, "lyzem");
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].title, "Python");
        assert_eq!(results[0].url, "https://t.me/python_3");
        assert_eq!(results[0].snippet, "Python изучаем самостоятельно");
        assert_eq!(results[0].stats.as_deref(), Some("channel"));
        assert_eq!(results[0].engine, "telegram:lyzem");

        let post = &results[1];
        assert_eq!(post.title, "@pyHints");
        assert_eq!(post.url, "https://t.me/pyHints/773");
        assert_eq!(post.snippet, "FastAPI guide for beginners");
        assert_eq!(post.source.as_deref(), Some("@pyHints"));
        assert_eq!(post.stats.as_deref(), Some("post"));

        assert_eq!(results[2].title, "Python");
        assert_eq!(results[2].url, "https://telegra.ph/Python-11-12");
        assert_eq!(results[2].stats.as_deref(), Some("telegraph"));
    }

    #[test]
    fn parses_tgramsearch_channel_cards() {
        let html = r#"
        <div class="tg-channels">
          <div class="tg-channel">
            <div class="tg-channel__content">
              <div class="tg-channel__info">
                <div class="tg-channel__link"><a href="/join/5028490002">Простой Python | Программирование</a></div>
                <div class="tg-channel__stats"><span class="tg-stat__user-count">123323</span><span>−2904</span></div>
                <div class="tg-channel__description">Лучший образовательный канал по Python.</div>
              </div>
            </div>
            <div class="tg-channel__categories"><a href="/categories/it">Наука и технологии</a></div>
          </div>
          <div class="tg-channel">
            <div class="tg-channel__content">
              <div class="tg-channel__info">
                <div class="tg-channel__link"><a href="/join/5028490002">Дубль</a></div>
                <div class="tg-channel__stats"><span class="tg-stat__user-count">1</span></div>
              </div>
            </div>
          </div>
        </div>"#;
        let results = parse_tgram_html(html);
        assert_eq!(results.len(), 1, "duplicate card must be skipped");
        assert_eq!(results[0].title, "Простой Python | Программирование");
        assert_eq!(results[0].url, "https://tgramsearch.com/join/5028490002");
        assert_eq!(
            results[0].snippet,
            "Лучший образовательный канал по Python. · Наука и технологии"
        );
        assert_eq!(results[0].stats.as_deref(), Some("123323 subscribers"));
        assert_eq!(results[0].engine, "telegram:tgramsearch");
    }

    #[test]
    fn cleans_promo_spam_and_junk_titles() {
        let html = r#"
          <ul class="search-results">
            <li class="search-result">
              <div class="search-result-type-wrapper" title="channel"><span>channel</span></div>
              <div class="search-result-info">
                <p class="search-result-title"><a href="https://t.me/kiber_potok">КиберПоток</a></p>
                <p class="search-result-descr">Полезные нейросети. Реклама/сотрудничество https://t.me/kiber_potok?direct Купить рекламу https://telega.in/c/kiber #ИИ</p>
              </div>
            </li>
            <li class="search-result">
              <div class="search-result-type-wrapper" title="channel"><span>channel</span></div>
              <div class="search-result-info">
                <p class="search-result-title"><a href="https://t.me/spam_shop">Спам-канал</a></p>
                <p class="search-result-descr">Купить закладки амфетамин в Москве, доставка</p>
              </div>
            </li>
            <li class="search-result">
              <div class="search-result-type-wrapper" title="channel"><span>channel</span></div>
              <div class="search-result-info">
                <p class="search-result-title"><a href="https://t.me/hexchan">656e74726f7079</a></p>
                <p class="search-result-descr">Описание</p>
              </div>
            </li>
          </ul>"#;
        let results = parse_lyzem_html(html, "lyzem");
        assert_eq!(results.len(), 1, "spam and hex-title cards are dropped");
        assert_eq!(results[0].title, "КиберПоток");
        assert_eq!(results[0].snippet, "Полезные нейросети.");
    }

    #[test]
    fn normalizes_telegram_kinds() {
        assert_eq!(normalize_kind(""), Some("all"));
        assert_eq!(normalize_kind("Channels"), Some("channels"));
        assert_eq!(normalize_kind("posts"), Some("messages"));
        assert_eq!(normalize_kind("telegraph"), Some("telegraph"));
        assert_eq!(normalize_kind("nope"), None);
        assert_eq!(
            channel_from_tme_url("https://t.me/pyHints/773").as_deref(),
            Some("pyHints")
        );
        assert!(channel_from_tme_url("https://t.me/c/123/45").is_none());
    }
}
