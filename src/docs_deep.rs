//! Deep in-site documentation search.
//!
//! Used by `docs_platforms::detect_and_search` when a site exposes no native
//! full-text index (or as an extra pass). Instead of only ranking URL paths,
//! it builds a query-focused corpus from the site's own structured sources
//! and searches *inside* the pages:
//!
//! 1. `/llms-full.txt` — the whole documentation in one markdown file, split
//!    into heading sections and ranked directly (BM25).
//! 2. `/llms.txt` — curated markdown link index (titles + descriptions).
//! 3. Sitemaps — `robots.txt` `Sitemap:` directives plus `/sitemap.xml`,
//!    `/sitemap_index.xml`, `/wp-sitemap.xml`, `/sitemap-index.xml`. A sitemap
//!    index is followed one level; children are ranked by query relevance.
//!    URLs are pre-ranked lexically, the top candidates are fetched, main
//!    content is extracted (readability) and ranked with BM25 over the page
//!    text — so the result snippet comes from the page itself.
//! 4. Feeds — `/feed`, `/rss.xml`, `/feed.xml`, `/atom.xml`, `/index.xml`
//!    (RSS 2.0 / Atom): titles, links, descriptions, dates.
//! 5. Recursive crawl — bounded BFS from the homepage (depth 2): links are
//!    scored by anchor text + URL against the query, the best pages are
//!    fetched and ranked by content.
//!
//! Every stage is bounded (URLs, pages, concurrency, timeouts) and falls
//! through to the next one on failure — the final fallback in the caller is a
//! `site:`-scoped search-engine query.

use std::collections::HashSet;
use std::sync::OnceLock;
use std::time::Duration;

use futures::stream::{self, StreamExt};
use regex::Regex;
use scraper::{Html, Selector};

use crate::dates::parse_pubdate;
use crate::docs_platforms::rank_sitemap;
use crate::extract;
use crate::rank::{self, Doc};
use crate::types::SearchResult;

const FETCH_TIMEOUT: Duration = Duration::from_secs(6);
/// `/llms-full.txt` can be a multi-megabyte markdown file (Prisma: ~10 MB,
/// 7000+ sections); a 6 s cap is too tight on a slow origin, so allow more
/// while still obeying the overall `docs_deep` deadline.
const LLMS_FULL_TIMEOUT: Duration = Duration::from_secs(12);
const MAX_RAW_BYTES: usize = 10_000_000;
const MAX_SITEMAP_URLS: usize = 5_000;
const MAX_SITEMAP_CHILDREN: usize = 6;
const MAX_SITEMAP_CANDIDATES: usize = 10;
const CONTENT_FETCH_LIMIT: usize = 8;
const CRAWL_LINK_LIMIT: usize = 18;
const CRAWL_DEPTH2_LIMIT: usize = 8;
/// Page/sitemap/feed fetches per wave. `CONTENT_FETCH_LIMIT` and
/// `MAX_SITEMAP_CHILDREN` fit in a single wave at this width.
const FETCH_CONCURRENCY: usize = 8;
const MAX_FEED_DOCS: usize = 200;
/// Default soft time budget for the whole deep in-site search.
const DEFAULT_DOCS_BUDGET: Duration = Duration::from_secs(12);

/// Soft deadline for one deep-search call. Every fetch timeout is capped by
/// the remaining budget and stages stop starting new work once it expires, so
/// the stacked per-stage timeouts can no longer add up to a long tail.
#[derive(Clone, Copy)]
pub(crate) struct Deadline {
    at: Option<std::time::Instant>,
}

impl Deadline {
    /// Start a deadline for the whole docs stage (platform probes + deep
    /// search) from `FASTSEARCH_DOCS_BUDGET_MS`.
    pub(crate) fn stage() -> Self {
        match docs_budget() {
            Some(budget) => Self::after(budget),
            None => Self::none(),
        }
    }

    pub(crate) fn none() -> Self {
        Self { at: None }
    }

    pub(crate) fn after(budget: Duration) -> Self {
        Self {
            at: Some(std::time::Instant::now() + budget),
        }
    }

    pub(crate) fn remaining(&self) -> Option<Duration> {
        self.at
            .map(|at| at.saturating_duration_since(std::time::Instant::now()))
    }

    pub(crate) fn expired(&self) -> bool {
        self.remaining().is_some_and(|left| left.is_zero())
    }

    /// Per-request timeout capped by what is left of the budget.
    pub(crate) fn cap(&self, per_request: Duration) -> Option<Duration> {
        match self.remaining() {
            None => Some(per_request),
            Some(left) if left.is_zero() => None,
            Some(left) => Some(per_request.min(left)),
        }
    }
}

/// Time budget for the whole docs stage from `FASTSEARCH_DOCS_BUDGET_MS`
/// (`off`/`0` disables the deadline; default 12000 ms). The stage covers
/// platform probes *and* the deep in-site search, so the budget is the wall
/// clock of `docs_search` rather than of its last sub-step.
pub fn docs_budget() -> Option<Duration> {
    parse_docs_budget_ms(&std::env::var("FASTSEARCH_DOCS_BUDGET_MS").unwrap_or_default())
        .map(Duration::from_millis)
}

/// Pure budget parser shared with tests: `FASTSEARCH_DOCS_BUDGET_MS` value →
/// milliseconds, `None` = no deadline.
fn parse_docs_budget_ms(raw: &str) -> Option<u64> {
    let raw = raw.trim().to_ascii_lowercase();
    if raw.is_empty() || raw == "off" || raw == "0" || raw == "false" || raw == "no" {
        return None;
    }
    match raw.parse::<u64>() {
        Ok(ms) if ms >= 1000 => Some(ms),
        _ => Some(DEFAULT_DOCS_BUDGET.as_millis() as u64),
    }
}

#[derive(Clone, Debug)]
pub struct DeepHit {
    /// Source that produced the results: llms-full|llms|sitemap+content|sitemap|crawl
    pub source: String,
    pub results: Vec<SearchResult>,
    pub note: Option<String>,
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

struct Fetched {
    status: u16,
    content_type: String,
    body: String,
}

fn truncate_chars(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    text.chars().take(limit).collect()
}

async fn fetch(client: &reqwest::Client, url: &str, deadline: Deadline) -> Option<Fetched> {
    fetch_with_cap(client, url, deadline, FETCH_TIMEOUT).await
}

async fn fetch_with_cap(
    client: &reqwest::Client,
    url: &str,
    deadline: Deadline,
    cap: Duration,
) -> Option<Fetched> {
    let timeout = deadline.cap(cap)?;
    let resp = client
        .get(url)
        .timeout(timeout)
        .header("accept-language", crate::http::accept_language("en"))
        .send()
        .await
        .ok()?;
    let status = resp.status().as_u16();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if resp.content_length().unwrap_or(0) as usize > MAX_RAW_BYTES * 2 {
        return Some(Fetched {
            status,
            content_type,
            body: String::new(),
        });
    }
    let body = resp.text().await.ok()?;
    Some(Fetched {
        status,
        content_type,
        body: truncate_chars(&body, MAX_RAW_BYTES),
    })
}

/// Fetch a plain-text/markdown document (llms.txt, llms-full.txt). HTML
/// responses are rejected: some sites redirect `/llms.txt` to their docs
/// homepage, which must not be mistaken for a markdown index.
async fn fetch_ok_text(client: &reqwest::Client, url: &str, deadline: Deadline) -> Option<String> {
    fetch_ok_text_with_cap(client, url, deadline, FETCH_TIMEOUT).await
}

async fn fetch_ok_text_with_cap(
    client: &reqwest::Client,
    url: &str,
    deadline: Deadline,
    cap: Duration,
) -> Option<String> {
    let fetched = fetch_with_cap(client, url, deadline, cap).await?;
    if fetched.status != 200 || fetched.body.is_empty() {
        return None;
    }
    if fetched.content_type.to_lowercase().contains("html") {
        return None;
    }
    let head: String = fetched
        .body
        .trim_start()
        .chars()
        .take(200)
        .collect::<String>()
        .to_lowercase();
    if head.starts_with("<!doctype") || head.starts_with("<html") {
        return None;
    }
    Some(fetched.body)
}

fn looks_html(content_type: &str, body: &str) -> bool {
    if !content_type.is_empty() {
        let ct = content_type.to_lowercase();
        if ct.contains("html")
            || ct.contains("xhtml")
            || ct.contains("text/plain")
            || ct.contains("xml")
        {
            return true;
        }
        if ct.starts_with("text/") {
            return true;
        }
        return false;
    }
    let head = body
        .trim_start()
        .chars()
        .take(200)
        .collect::<String>()
        .to_lowercase();
    head.starts_with("<!doctype html") || head.starts_with("<html") || head.contains("<body")
}

// ---------------------------------------------------------------------------
// 1) /llms-full.txt — whole docs in one markdown file
// ---------------------------------------------------------------------------

fn md_link_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\]\((https?://[^)\s]+)\)").expect("md link regex"))
}

fn any_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"https?://[^\s)>\]]+").expect("url regex"))
}

fn first_url(text: &str) -> Option<String> {
    md_link_re()
        .captures(text)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .or_else(|| any_url_re().find(text).map(|m| m.as_str().to_string()))
}

/// Resolve a heading-embedded link (`# Title (/docs/path)` or a full URL)
/// against the docs site origin. Returns `None` when there is no such link.
fn absolute_url(target: &str, base_url: &str) -> Option<String> {
    if target.starts_with("http://") || target.starts_with("https://") {
        return Some(target.to_string());
    }
    if !target.starts_with('/') {
        return None;
    }
    let base = if base_url.starts_with("http") {
        base_url.to_string()
    } else {
        format!("https://{base_url}")
    };
    let mut origin = url::Url::parse(&base).ok()?;
    origin.set_path("");
    origin.set_query(None);
    origin.set_fragment(None);
    Some(format!(
        "{}{}",
        origin.to_string().trim_end_matches('/'),
        target
    ))
}

/// `llms-full.txt` sections often carry their canonical path right in the
/// heading — `# Start a TypeScript app (/docs/full-stack-tutorial)` (Prisma) —
/// or a full URL. Split that out so the result links to the page, not to the
/// first markdown link found in the body.
fn split_heading_url(heading: &str, base_url: &str) -> (String, Option<String>) {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"^(.*?)\s+\(((?:https?://|/)[^)\s]*)\)\s*$").expect("heading url regex")
    });
    if let Some(caps) = re.captures(heading) {
        let title = caps[1].trim();
        let target = caps[2].trim();
        if let Some(url) = absolute_url(target, base_url) {
            return (title.to_string(), Some(url));
        }
    }
    (heading.trim().to_string(), None)
}

/// Drop a trailing markdown anchor label: `Prerequisites [#prerequisites]` → `Prerequisites`.
fn strip_heading_anchor(title: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"\s*\[#[^\]]*\]\s*$").expect("heading anchor regex"));
    re.replace(title.trim(), "").trim().to_string()
}

/// Split `llms-full.txt` into heading sections (`#`/`##` headings).
///
/// A `#` heading with an embedded path sets the page URL for its whole
/// section; `##`/`###` subsections inherit it (their results must still link
/// to the page), unless they carry their own link.
pub fn parse_llms_full(text: &str, base_url: &str) -> Vec<Doc> {
    let mut docs: Vec<Doc> = Vec::new();
    let mut title = String::new();
    let mut body = String::new();
    let mut url: Option<String> = None;
    let mut section_url: Option<String> = None;

    let flush = |docs: &mut Vec<Doc>, title: &str, body: &str, url: &Option<String>| {
        let body_trimmed = body.trim();
        if title.is_empty() && body_trimmed.is_empty() {
            return;
        }
        let resolved = url
            .clone()
            .or_else(|| first_url(body_trimmed))
            .unwrap_or_else(|| format!("{base_url}/"));
        let doc_title = if title.is_empty() {
            body_trimmed
                .lines()
                .next()
                .unwrap_or(base_url)
                .chars()
                .take(120)
                .collect()
        } else {
            title.to_string()
        };
        docs.push(Doc {
            url: resolved,
            title: doc_title,
            body: truncate_chars(body_trimmed, 20_000),
            lastmod: None,
        });
    };

    for line in text.lines() {
        let level_one = line.strip_prefix("# ");
        let heading = level_one
            .or_else(|| line.strip_prefix("## "))
            .or_else(|| line.strip_prefix("### "));
        if let Some(heading) = heading {
            flush(&mut docs, &title, &body, &url);
            let (clean_title, heading_url) = split_heading_url(heading, base_url);
            title = strip_heading_anchor(&clean_title);
            body.clear();
            if level_one.is_some() {
                section_url = heading_url.clone();
                url = heading_url;
            } else {
                url = heading_url.or_else(|| section_url.clone());
            }
            continue;
        }
        if url.is_none() {
            if let Some(found) = md_link_re().captures(line).and_then(|c| c.get(1)) {
                url = Some(found.as_str().to_string());
            }
        }
        body.push_str(line);
        body.push('\n');
    }
    flush(&mut docs, &title, &body, &url);
    docs.retain(|d| !d.body.trim().is_empty());
    docs
}

// ---------------------------------------------------------------------------
// 2) /llms.txt — curated link index
// ---------------------------------------------------------------------------

fn llms_link_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\[([^\]]+)\]\((https?://[^)\s]+)\)(?::\s*(.*))?").expect("llms link regex")
    })
}

pub fn parse_llms_index(text: &str, base_url: &str) -> Vec<Doc> {
    let mut docs: Vec<Doc> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for caps in llms_link_re().captures_iter(text) {
        let title = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let url = caps.get(2).map(|m| m.as_str().trim()).unwrap_or("");
        let description = caps.get(3).map(|m| m.as_str().trim()).unwrap_or("");
        if title.is_empty() || url.is_empty() {
            continue;
        }
        if !seen.insert(url.to_string()) {
            continue;
        }
        docs.push(Doc {
            url: url.to_string(),
            title: title.to_string(),
            body: description.to_string(),
            lastmod: None,
        });
    }
    if docs.is_empty() {
        // Not a markdown index — fall back to bare URLs.
        for found in any_url_re().find_iter(text) {
            let url = found.as_str().trim_end_matches('.').to_string();
            if seen.insert(url.clone()) {
                docs.push(Doc {
                    url,
                    title: String::new(),
                    body: String::new(),
                    lastmod: None,
                });
            }
        }
    }
    let _ = base_url;
    docs
}

// ---------------------------------------------------------------------------
// 3) sitemaps + feeds
// ---------------------------------------------------------------------------

fn url_block_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<url[^>]*>(.*?)</url>").expect("url block regex"))
}

fn loc_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<loc>\s*([^<\s]+)\s*</loc>").expect("loc regex"))
}

fn lastmod_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<lastmod>\s*([^<\s]+)\s*</lastmod>").expect("lastmod regex")
    })
}

fn clean_date(raw: &str) -> Option<String> {
    let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() >= 8 {
        Some(format!(
            "{}-{}-{}",
            &digits[0..4],
            &digits[4..6],
            &digits[6..8]
        ))
    } else {
        None
    }
}

/// Parse a `<urlset>` sitemap into `(loc, lastmod)` pairs.
pub fn parse_urlset(xml: &str) -> Vec<(String, Option<String>)> {
    let mut out = Vec::new();
    for block in url_block_re().captures_iter(xml) {
        let inner = block.get(1).map(|m| m.as_str()).unwrap_or("");
        let Some(loc) = loc_re().captures(inner).and_then(|c| c.get(1)) else {
            continue;
        };
        let loc = loc.as_str().trim().to_string();
        if !loc.starts_with("http") {
            continue;
        }
        let lastmod = lastmod_re()
            .captures(inner)
            .and_then(|c| c.get(1))
            .and_then(|m| clean_date(m.as_str()));
        out.push((loc, lastmod));
    }
    out
}

fn strip_tags_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<[^>]+>").expect("tag regex"))
}

fn clean_text(raw: &str, limit: usize) -> String {
    let text = strip_tags_re().replace_all(raw.trim(), " ");
    let unescaped = crate::docs_platforms::html_unescape(&text);
    truncate_chars(
        &unescaped.split_whitespace().collect::<Vec<_>>().join(" "),
        limit,
    )
}

fn cdata_strip(raw: &str) -> &str {
    let t = raw.trim();
    let t = t.strip_prefix("<![CDATA[").unwrap_or(t);
    t.strip_suffix("]]>").unwrap_or(t)
}

fn rss_item_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<item[^>]*>(.*?)</item>").expect("rss item regex"))
}

fn atom_entry_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<entry[^>]*>(.*?)</entry>").expect("atom entry regex"))
}

fn tag_re(name: &str) -> Regex {
    Regex::new(&format!(r"(?is)<{name}[^>]*>(.*?)</{name}>")).expect("tag regex")
}

fn atom_link_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)<link[^>]*href=["']([^"']+)["']"#).expect("atom link regex")
    })
}

/// Parse RSS 2.0 or Atom feed text into documents (title, link, description, date).
pub fn parse_feed(text: &str, base_url: &str) -> Vec<Doc> {
    let base = url::Url::parse(base_url).ok();
    let resolve = |href: &str| -> String {
        let href = href.trim();
        if href.starts_with("http") {
            return href.to_string();
        }
        match base.as_ref().and_then(|b| b.join(href).ok()) {
            Some(u) => u.to_string(),
            None => href.to_string(),
        }
    };
    let mut docs: Vec<Doc> = Vec::new();
    let lower = text.to_lowercase();

    if lower.contains("<item") {
        let title_re = tag_re("title");
        let link_re = tag_re("link");
        let desc_re = tag_re("description");
        let date_re = tag_re("pubdate");
        for item in rss_item_re().captures_iter(text) {
            let inner = item.get(1).map(|m| m.as_str()).unwrap_or("");
            let title = title_re
                .captures(inner)
                .and_then(|c| c.get(1))
                .map(|m| clean_text(cdata_strip(m.as_str()), 160))
                .unwrap_or_default();
            let link = link_re
                .captures(inner)
                .and_then(|c| c.get(1))
                .map(|m| resolve(cdata_strip(m.as_str())))
                .or_else(|| {
                    atom_link_re()
                        .captures(inner)
                        .and_then(|c| c.get(1))
                        .map(|m| resolve(m.as_str()))
                })
                .unwrap_or_default();
            if link.is_empty() || !link.starts_with("http") {
                continue;
            }
            let body = desc_re
                .captures(inner)
                .and_then(|c| c.get(1))
                .map(|m| clean_text(cdata_strip(m.as_str()), 1200))
                .unwrap_or_default();
            let lastmod = date_re
                .captures(inner)
                .and_then(|c| c.get(1))
                .and_then(|m| parse_pubdate(cdata_strip(m.as_str())))
                .map(|d| d.format("%Y-%m-%d").to_string());
            docs.push(Doc {
                url: link,
                title: title.clone(),
                body: if title.is_empty() {
                    body
                } else {
                    format!("{title}. {body}")
                },
                lastmod,
            });
        }
    }

    if docs.is_empty() && lower.contains("<entry") {
        let title_re = tag_re("title");
        let summary_re = tag_re("summary");
        let content_re = tag_re("content");
        let updated_re = tag_re("updated");
        for entry in atom_entry_re().captures_iter(text) {
            let inner = entry.get(1).map(|m| m.as_str()).unwrap_or("");
            let title = title_re
                .captures(inner)
                .and_then(|c| c.get(1))
                .map(|m| clean_text(cdata_strip(m.as_str()), 160))
                .unwrap_or_default();
            let Some(link) = atom_link_re()
                .captures(inner)
                .and_then(|c| c.get(1))
                .map(|m| resolve(m.as_str()))
            else {
                continue;
            };
            let body = summary_re
                .captures(inner)
                .or_else(|| content_re.captures(inner))
                .and_then(|c| c.get(1))
                .map(|m| clean_text(cdata_strip(m.as_str()), 1200))
                .unwrap_or_default();
            let lastmod = updated_re
                .captures(inner)
                .and_then(|c| c.get(1))
                .map(|m| clean_date(cdata_strip(m.as_str())))
                .unwrap_or(None);
            docs.push(Doc {
                url: link,
                title: title.clone(),
                body: if title.is_empty() {
                    body
                } else {
                    format!("{title}. {body}")
                },
                lastmod,
            });
        }
    }
    docs
}

struct Corpus {
    sitemap_urls: Vec<(String, Option<String>)>,
    feed_docs: Vec<Doc>,
    sitemaps_read: usize,
}

const CDX_TIMEOUT: Duration = Duration::from_secs(5);
const CDX_LIMIT: usize = 300;

/// Parse a Wayback CDX JSON response (`[["original"], ["https://…"], …]`).
/// The header row and malformed rows are skipped; URLs are de-duplicated.
pub fn parse_cdx_json(body: &str) -> Vec<(String, Option<String>)> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
        return Vec::new();
    };
    let Some(rows) = value.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for row in rows {
        let url = match row {
            serde_json::Value::Array(cols) => cols.first().and_then(|v| v.as_str()),
            serde_json::Value::String(s) => Some(s.as_str()),
            _ => None,
        };
        let Some(url) = url.map(str::trim).filter(|u| u.starts_with("http")) else {
            continue;
        };
        if seen.insert(url.to_string()) {
            out.push((url.to_string(), None));
        }
    }
    out
}

/// Best-effort URL discovery when a site exposes no usable sitemap: ask the
/// Wayback Machine's CDX index for archived HTML URLs under the host. The
/// archive is frequently slow or offline, so a short timeout and any failure
/// simply yield an empty list (the caller still has feeds + the crawl
/// fallback).
async fn wayback_cdx_urls(
    client: &reqwest::Client,
    base: &str,
    deadline: Deadline,
) -> Vec<(String, Option<String>)> {
    let Some(timeout) = deadline.cap(CDX_TIMEOUT) else {
        return Vec::new();
    };
    let Ok(parsed) = url::Url::parse(base) else {
        return Vec::new();
    };
    let Some(host) = parsed.host_str() else {
        return Vec::new();
    };
    let cdx = format!(
        "https://web.archive.org/cdx/search/cdx?url={host}/*&output=json&fl=original&collapse=urlkey&filter=statuscode:200&filter=mimetype:text/html&limit={CDX_LIMIT}"
    );
    let Ok(resp) = client
        .get(&cdx)
        .timeout(timeout)
        .header("accept", "application/json")
        .send()
        .await
    else {
        return Vec::new();
    };
    if resp.status() != 200 {
        return Vec::new();
    }
    let Ok(body) = resp.text().await else {
        return Vec::new();
    };
    parse_cdx_json(&truncate_chars(&body, MAX_RAW_BYTES))
}

/// Fetch a batch of sitemap candidates in parallel and expand them (one level
/// of `<sitemapindex>` children, also fetched in parallel) into URL entries.
/// Returns the entries in candidate order plus the number of XML documents
/// actually read.
async fn fetch_sitemap_candidates(
    client: &reqwest::Client,
    candidates: &[String],
    query: &str,
    deadline: Deadline,
) -> (Vec<(String, Option<String>)>, usize) {
    let fetched: Vec<Option<(usize, String)>> = stream::iter(
        candidates
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, url)| async move {
                let f = fetch(client, &url, deadline).await?;
                (f.status == 200
                    && !f.body.is_empty()
                    && (f.body.contains("<urlset") || f.body.contains("<sitemapindex")))
                .then_some((index, f.body))
            }),
    )
    .buffer_unordered(FETCH_CONCURRENCY)
    .collect()
    .await;
    let mut fetched: Vec<(usize, String)> = fetched.into_iter().flatten().collect();
    fetched.sort_by_key(|(index, _)| *index);

    let mut entries: Vec<(String, Option<String>)> = Vec::new();
    let mut documents_read = 0usize;
    for (_, body) in fetched {
        if body.contains("<sitemapindex") {
            documents_read += 1;
            let mut children: Vec<(f64, usize, String)> = loc_re()
                .captures_iter(&body)
                .filter_map(|c| c.get(1))
                .map(|m| m.as_str().to_string())
                .filter(|u| u.starts_with("http"))
                .enumerate()
                .map(|(i, url)| {
                    (
                        rank::score_text(query, &url.replace(['/', '-', '_', '.'], " ")),
                        i,
                        url,
                    )
                })
                .collect();
            children.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            });
            let child_urls: Vec<String> = children
                .into_iter()
                .take(MAX_SITEMAP_CHILDREN)
                .map(|(_, _, u)| u)
                .collect();
            let bodies: Vec<Option<String>> =
                stream::iter(child_urls.into_iter().map(|child| async move {
                    let f = fetch(client, &child, deadline).await?;
                    (f.status == 200).then_some(f.body)
                }))
                .buffer_unordered(FETCH_CONCURRENCY)
                .collect()
                .await;
            for child_body in bodies.into_iter().flatten() {
                documents_read += 1;
                entries.extend(parse_urlset(&child_body));
            }
        } else {
            documents_read += 1;
            entries.extend(parse_urlset(&body));
        }
        if entries.len() >= MAX_SITEMAP_URLS {
            break;
        }
    }
    (entries, documents_read)
}

async fn collect_corpus(
    client: &reqwest::Client,
    base: &str,
    query: &str,
    deadline: Deadline,
) -> Corpus {
    // robots.txt first (one RTT): its `Sitemap:` lines are the site's
    // canonical sitemap locations. The well-known default paths are fetched
    // in the same parallel wave (deduplicated against robots' URLs), so a
    // site whose robots.txt lists only a blog sitemap still gets its docs
    // sitemap. The whole discovery used to be up to five sequential requests.
    let mut robots_sitemaps: Vec<String> = Vec::new();
    if !deadline.expired() {
        if let Some(robots) = fetch_ok_text(client, &format!("{base}/robots.txt"), deadline).await {
            for line in robots.lines() {
                if let Some((key, value)) = line.split_once(':') {
                    if key.trim().eq_ignore_ascii_case("sitemap") {
                        let url = value.trim().to_string();
                        if url.starts_with("http") && !robots_sitemaps.contains(&url) {
                            robots_sitemaps.push(url);
                        }
                    }
                }
            }
        }
    }
    robots_sitemaps.truncate(MAX_SITEMAP_CANDIDATES);

    let mut candidates = robots_sitemaps;
    for path in [
        "/sitemap.xml",
        "/sitemap_index.xml",
        "/wp-sitemap.xml",
        "/sitemap-index.xml",
    ] {
        let url = format!("{base}{path}");
        if !candidates.contains(&url) {
            candidates.push(url);
        }
    }
    candidates.truncate(MAX_SITEMAP_CANDIDATES);

    let mut sitemaps_read = 0usize;
    let mut entries: Vec<(String, Option<String>)> = Vec::new();
    let mut seen_locs: HashSet<String> = HashSet::new();

    if !deadline.expired() {
        let (found, read) = fetch_sitemap_candidates(client, &candidates, query, deadline).await;
        sitemaps_read += read;
        for (loc, lastmod) in found {
            if seen_locs.insert(loc.clone()) {
                entries.push((loc, lastmod));
            }
            if entries.len() >= MAX_SITEMAP_URLS {
                break;
            }
        }
    }
    entries.truncate(MAX_SITEMAP_URLS);

    // No sitemap at all: fall back to the Wayback CDX index for URL discovery.
    if entries.is_empty() && !deadline.expired() {
        for (url, lastmod) in wayback_cdx_urls(client, base, deadline).await {
            if seen_locs.insert(url.clone()) {
                entries.push((url, lastmod));
            }
            if entries.len() >= CDX_LIMIT {
                break;
            }
        }
    }

    // Feeds: RSS/Atom is also a site-provided XML index with titles + text.
    let feed_paths = ["/feed", "/rss.xml", "/feed.xml", "/atom.xml", "/index.xml"];
    let feed_futures: Vec<_> = if deadline.expired() {
        Vec::new()
    } else {
        feed_paths
            .iter()
            .map(|path| format!("{base}{path}"))
            .map(|url| async move {
                let f = fetch(client, &url, deadline).await?;
                (f.status == 200
                    && (f.body.contains("<rss")
                        || f.body.contains("<feed")
                        || f.body.contains("<rdf:RDF")))
                .then_some(f.body)
            })
            .collect()
    };
    let feed_bodies: Vec<Option<String>> = stream::iter(feed_futures)
        .buffer_unordered(3)
        .collect()
        .await;
    let mut feed_docs: Vec<Doc> = Vec::new();
    let mut seen_feed: HashSet<String> = HashSet::new();
    for body in feed_bodies.into_iter().flatten() {
        for doc in parse_feed(&body, base) {
            if seen_feed.insert(doc.url.clone()) {
                feed_docs.push(doc);
            }
            if feed_docs.len() >= MAX_FEED_DOCS {
                break;
            }
        }
    }

    Corpus {
        sitemap_urls: entries,
        feed_docs,
        sitemaps_read,
    }
}

// ---------------------------------------------------------------------------
// Ranking helpers
// ---------------------------------------------------------------------------

/// Stems of the site's own host name ("fastapi.tiangolo.com" → fastapi,
/// tiangolo, com). Query terms equal to these are non-discriminative inside
/// the site and are excluded from URL pre-ranking.
fn host_stems(base_url: &str) -> HashSet<String> {
    let Ok(parsed) = url::Url::parse(base_url) else {
        return HashSet::new();
    };
    let host = parsed.host_str().unwrap_or("").to_lowercase();
    let cleaned = host.replace(['.', '-'], " ");
    rank::stem_set(&cleaned)
}

fn url_stem_set(url: &str) -> HashSet<String> {
    let Ok(parsed) = url::Url::parse(url) else {
        return HashSet::new();
    };
    let cleaned = format!("{} {}", parsed.path(), parsed.query().unwrap_or(""))
        .replace(['/', '-', '_', '.', '=', '&', '?'], " ");
    rank::stem_set(&cleaned)
}

/// Rank sitemap URLs for a query using IDF-weighted term matches: a query
/// term that appears in almost every URL (e.g. the site's own name) counts
/// far less than a rare, specific term ("dependency", "websockets").
/// Returns `(score, url_index)` sorted by descending score.
pub fn rank_urls_by_idf(qstems: &[String], urls: &[String]) -> Vec<(f64, usize)> {
    if qstems.is_empty() || urls.is_empty() {
        return Vec::new();
    }
    let n = urls.len() as f64;
    let stem_sets: Vec<HashSet<String>> = urls.iter().map(|u| url_stem_set(u)).collect();
    let matches = |stems: &HashSet<String>, q: &str| -> bool {
        stems.contains(q) || (q.chars().count() >= 4 && stems.iter().any(|t| t.starts_with(q)))
    };
    let mut df: Vec<f64> = vec![0.0; qstems.len()];
    for (qi, q) in qstems.iter().enumerate() {
        df[qi] = stem_sets.iter().filter(|stems| matches(stems, q)).count() as f64;
    }
    let mut scored: Vec<(f64, usize)> = Vec::new();
    for (i, stems) in stem_sets.iter().enumerate() {
        let mut score = 0.0;
        for (qi, q) in qstems.iter().enumerate() {
            if df[qi] <= 0.0 || !matches(stems, q) {
                continue;
            }
            let idf = ((n + 1.0) / (df[qi] + 1.0)).ln() + 1.0;
            score += idf;
        }
        if score > 0.0 {
            scored.push((score, i));
        }
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    scored
}

fn doc_to_result(doc: &Doc, query: &str, engine: &str) -> SearchResult {
    let snippet = if doc.body.is_empty() {
        String::new()
    } else {
        rank::snippet_for(&doc.body, query, 220)
    };
    let title = if doc.title.is_empty() {
        doc.url
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or(&doc.url)
            .to_string()
    } else {
        doc.title.clone()
    };
    SearchResult {
        title,
        url: doc.url.clone(),
        snippet,
        engine: engine.to_string(),
        published: doc.lastmod.clone(),
        source: None,
        stats: None,
    }
}

fn rank_docs(docs: &[Doc], query: &str, count: usize, engine: &str) -> Vec<SearchResult> {
    rank::bm25_rank(docs, query, count)
        .into_iter()
        .map(|ranked| doc_to_result(&docs[ranked.index], query, engine))
        .collect()
}

/// Per-query render budget shared by concurrent page fetches in `docs_deep`.
type RenderBudget = std::sync::Arc<std::sync::atomic::AtomicUsize>;

fn take_render_slot(budget: &RenderBudget) -> bool {
    use std::sync::atomic::Ordering;
    // `try_update` is the current name of the former `fetch_update` (renamed in
    // recent Rust); the emulated closure form keeps older toolchains working.
    #[allow(deprecated)]
    budget
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |left| {
            (left > 0).then(|| left - 1)
        })
        .is_ok()
}

/// Optionally render a JS-shell/empty page with the headless browser
/// (`--features browser`). Returns `(html, title, content)` only when the
/// rendered extraction is richer than the static one.
async fn maybe_render_page(
    url: &str,
    static_html: &str,
    static_content: &str,
    deadline: Deadline,
    renders: &RenderBudget,
) -> Option<(String, String, String)> {
    if !crate::browser::docs_enabled() {
        return None;
    }
    let short = static_content.chars().count() < 250;
    if !(short || extract::looks_like_js_shell(static_html, static_content)) {
        return None;
    }
    let remaining = deadline.remaining();
    // A render that starts with only a sliver of budget left cannot hydrate and
    // still holds the caller for the rest of the browser timeout, so the
    // deep-search budget would overshoot. Reserve a floor for it.
    if remaining.is_some_and(|left| left < Duration::from_secs(4)) {
        return None;
    }
    if !take_render_slot(renders) {
        return None;
    }
    let budget = remaining.map_or_else(crate::browser::timeout, |left| {
        left.min(crate::browser::timeout())
    });
    let rendered = crate::browser::render(url, budget).await.ok()?;
    let (title, content) = extract::extract_rendered(&rendered, url);
    (content.chars().count() > static_content.chars().count()).then_some((
        rendered.html,
        title,
        content,
    ))
}

async fn fetch_doc_page(
    client: &reqwest::Client,
    url: &str,
    lastmod: Option<String>,
    deadline: Deadline,
    renders: &RenderBudget,
) -> Option<Doc> {
    let fetched = fetch(client, url, deadline).await?;
    if fetched.status != 200
        || fetched.body.is_empty()
        || !looks_html(&fetched.content_type, &fetched.body)
    {
        return None;
    }
    let mut title = extract::page_title(&fetched.body);
    let mut content = extract::extract_content(&fetched.body, url);
    if let Some((_, rendered_title, rendered)) =
        maybe_render_page(url, &fetched.body, &content, deadline, renders).await
    {
        title = rendered_title;
        content = rendered;
    }
    if content.trim().is_empty() {
        return None;
    }
    Some(Doc {
        url: url.to_string(),
        title,
        body: content,
        lastmod,
    })
}

// ---------------------------------------------------------------------------
// 5) recursive crawl (bounded BFS, depth 2)
// ---------------------------------------------------------------------------

fn canon_url(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    trimmed.split('#').next().unwrap_or(trimmed).to_string()
}

fn is_asset_url(url: &str) -> bool {
    let Ok(parsed) = url::Url::parse(url) else {
        return true;
    };
    let path = parsed.path().to_lowercase();
    const EXTENSIONS: &[&str] = &[
        ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".bmp", ".avif", ".css", ".js",
        ".mjs", ".json", ".xml", ".pdf", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".rar", ".7z",
        ".woff", ".woff2", ".ttf", ".eot", ".otf", ".mp4", ".mp3", ".webm", ".mov", ".avi", ".wav",
        ".ogg", ".webp", ".map",
    ];
    if EXTENSIONS.iter().any(|ext| path.ends_with(ext)) {
        return true;
    }
    path.contains("/search")
        || path.contains("/login")
        || path.contains("/signin")
        || path.contains("/logout")
}

/// Extract same-host links `(absolute_url, anchor_text)` from an HTML page.
pub fn extract_links(html: &str, base: &url::Url) -> Vec<(String, String)> {
    let document = Html::parse_document(html);
    let Ok(selector) = Selector::parse("a[href]") else {
        return Vec::new();
    };
    let base_host = base.host_str().unwrap_or("").to_lowercase();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for link in document.select(&selector) {
        let href = link.value().attr("href").unwrap_or("").trim();
        if href.is_empty()
            || href.starts_with('#')
            || href.starts_with("mailto:")
            || href.starts_with("tel:")
            || href.starts_with("javascript:")
            || href.starts_with("data:")
        {
            continue;
        }
        let Ok(mut joined) = base.join(href) else {
            continue;
        };
        if joined.scheme() != "http" && joined.scheme() != "https" {
            continue;
        }
        if joined.host_str().unwrap_or("").to_lowercase() != base_host {
            continue;
        }
        joined.set_fragment(None);
        let url = joined.to_string();
        if is_asset_url(&url) {
            continue;
        }
        let anchor = link.text().collect::<Vec<_>>().join(" ");
        let anchor = anchor.split_whitespace().collect::<Vec<_>>().join(" ");
        let key = canon_url(&url);
        if seen.insert(key) {
            out.push((url, anchor));
        }
    }
    out
}

fn score_link(qstems: &[String], anchor: &str, url: &str) -> f64 {
    let anchor_stems = rank::stem_set(anchor);
    let cleaned = url.replace(['/', '-', '_', '.', '=', '&', '?', '#', ':'], " ");
    let url_stems = rank::stem_set(&cleaned);
    let mut score = 0.0;
    for q in qstems {
        if anchor_stems.contains(q) {
            score += 3.0;
        } else if q.chars().count() >= 4 && anchor_stems.iter().any(|t| t.starts_with(q.as_str())) {
            score += 2.5;
        } else if url_stems.contains(q) {
            score += 1.5;
        } else if q.chars().count() >= 4 && url_stems.iter().any(|t| t.starts_with(q.as_str())) {
            score += 1.0;
        }
    }
    score
}

fn pick_links(
    links: Vec<(String, String)>,
    qstems: &[String],
    limit: usize,
    visited: &mut HashSet<String>,
) -> Vec<String> {
    let mut scored: Vec<(f64, usize, String)> = Vec::new();
    for (idx, (url, anchor)) in links.into_iter().enumerate() {
        let key = canon_url(&url);
        if visited.contains(&key) {
            continue;
        }
        let score = score_link(qstems, &anchor, &url);
        if score > 0.0 {
            scored.push((score, idx, url));
        }
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let mut picked = Vec::new();
    for (_, _, url) in scored {
        if picked.len() >= limit {
            break;
        }
        if visited.insert(canon_url(&url)) {
            picked.push(url);
        }
    }
    picked
}

struct CrawlStep {
    docs: Vec<Doc>,
    links: Vec<(String, String)>,
}

async fn crawl_fetch_pages(
    client: &reqwest::Client,
    urls: Vec<String>,
    base: &url::Url,
    deadline: Deadline,
    renders: &RenderBudget,
) -> CrawlStep {
    let results: Vec<(String, Option<Fetched>)> =
        stream::iter(urls.into_iter().map(|url| async move {
            let fetched = fetch(client, &url, deadline).await;
            (url, fetched)
        }))
        .buffer_unordered(FETCH_CONCURRENCY)
        .collect()
        .await;
    let mut docs = Vec::new();
    let mut links = Vec::new();
    for (url, fetched) in results {
        let Some(fetched) = fetched else { continue };
        if fetched.status != 200
            || fetched.body.is_empty()
            || !looks_html(&fetched.content_type, &fetched.body)
        {
            continue;
        }
        let mut body = fetched.body;
        let mut title = extract::page_title(&body);
        let mut content = extract::extract_content(&body, &url);
        if let Some((rendered_html, rendered_title, rendered_content)) =
            maybe_render_page(&url, &body, &content, deadline, renders).await
        {
            body = rendered_html;
            title = rendered_title;
            content = rendered_content;
        }
        if content.trim().is_empty() {
            continue;
        }
        links.extend(extract_links(&body, base));
        docs.push(Doc {
            url,
            title,
            body: content,
            lastmod: None,
        });
    }
    CrawlStep { docs, links }
}

async fn crawl_search(
    client: &reqwest::Client,
    base: &str,
    query: &str,
    count: usize,
    deadline: Deadline,
    renders: &RenderBudget,
) -> Option<DeepHit> {
    let base_url = url::Url::parse(base).ok()?;
    let home = fetch(client, base, deadline).await?;
    if home.status != 200 || !looks_html(&home.content_type, &home.body) {
        return None;
    }
    let mut home_body = home.body;
    let home_content = extract::extract_content(&home_body, base);
    if let Some((rendered_html, _, _)) =
        maybe_render_page(base, &home_body, &home_content, deadline, renders).await
    {
        home_body = rendered_html;
    }
    let qstems = rank::query_stems(query);
    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(canon_url(base));
    let mut docs: Vec<Doc> = Vec::new();

    // Depth 1: links from the homepage.
    let links1 = extract_links(&home_body, &base_url);
    let picked1 = pick_links(links1, &qstems, CRAWL_LINK_LIMIT, &mut visited);
    let step1 = crawl_fetch_pages(client, picked1, &base_url, deadline, renders).await;
    docs.extend(step1.docs);

    // Depth 2: query-relevant links discovered on the depth-1 pages.
    if !deadline.expired() {
        let picked2 = pick_links(step1.links, &qstems, CRAWL_DEPTH2_LIMIT, &mut visited);
        let step2 = crawl_fetch_pages(client, picked2, &base_url, deadline, renders).await;
        docs.extend(step2.docs);
    }

    if docs.is_empty() {
        return None;
    }
    let results = rank_docs(&docs, query, count, "docs:crawl");
    if results.is_empty() {
        return None;
    }
    let note = format!("{} pages crawled from the homepage (depth 2)", docs.len());
    Some(DeepHit {
        source: "crawl".to_string(),
        results,
        note: Some(note),
    })
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Deep in-site search across the site's own structured sources.
/// The whole call is bounded by a soft time budget (`FASTSEARCH_DOCS_BUDGET_MS`,
/// default 12000 ms; `off`/`0` disables): individual fetches are capped by the
/// remaining budget and later stages are skipped once it expires, so partial
/// results found so far are still ranked and returned.
pub async fn deep_search(
    client: &reqwest::Client,
    base_url: &str,
    query: &str,
    count: usize,
) -> Option<DeepHit> {
    let base = base_url.trim().trim_end_matches('/');
    if base.is_empty() || count == 0 {
        return None;
    }
    let deadline = Deadline::stage();
    deep_search_inner(client, base, query, count, deadline).await
}

/// Deep in-site search sharing an already-running stage deadline, so the
/// platform probes that ran before it count against the same budget.
pub(crate) async fn deep_search_with(
    client: &reqwest::Client,
    base_url: &str,
    query: &str,
    count: usize,
    deadline: Deadline,
) -> Option<DeepHit> {
    let base = base_url.trim().trim_end_matches('/');
    if base.is_empty() || count == 0 || deadline.expired() {
        return None;
    }
    deep_search_inner(client, base, query, count, deadline).await
}

async fn deep_search_inner(
    client: &reqwest::Client,
    base: &str,
    query: &str,
    count: usize,
    deadline: Deadline,
) -> Option<DeepHit> {
    // 1) /llms-full.txt — full documentation text in one file.
    if !deadline.expired() {
        if let Some(text) = fetch_ok_text_with_cap(
            client,
            &format!("{base}/llms-full.txt"),
            deadline,
            LLMS_FULL_TIMEOUT,
        )
        .await
        {
            let docs = parse_llms_full(&text, base);
            if !docs.is_empty() {
                let results = rank_docs(&docs, query, count, "docs:llms-full");
                if !results.is_empty() {
                    let note = format!("{} sections from llms-full.txt", docs.len());
                    return Some(DeepHit {
                        source: "llms-full".to_string(),
                        results,
                        note: Some(note),
                    });
                }
            }
        }
    }

    // 2) /llms.txt — curated markdown link index.
    if !deadline.expired() {
        if let Some(text) = fetch_ok_text(client, &format!("{base}/llms.txt"), deadline).await {
            let docs = parse_llms_index(&text, base);
            if !docs.is_empty() {
                let mut results = rank_docs(&docs, query, count, "docs:llms");
                if results.is_empty() {
                    results = docs
                        .iter()
                        .take(count)
                        .map(|d| doc_to_result(d, query, "docs:llms"))
                        .collect();
                }
                if !results.is_empty() {
                    let note = format!("{} links from llms.txt", docs.len());
                    return Some(DeepHit {
                        source: "llms".to_string(),
                        results,
                        note: Some(note),
                    });
                }
            }
        }
    }

    // 3) Sitemaps + feeds → fetch top URL candidates → BM25 over page content.
    let renders: RenderBudget = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(
        crate::browser::max_docs_renders(),
    ));
    let corpus = if deadline.expired() {
        Corpus {
            sitemap_urls: Vec::new(),
            feed_docs: Vec::new(),
            sitemaps_read: 0,
        }
    } else {
        collect_corpus(client, base, query, deadline).await
    };
    let mut docs: Vec<Doc> = corpus.feed_docs.clone();
    let mut seen_urls: HashSet<String> = docs.iter().map(|d| canon_url(&d.url)).collect();
    let mut pages_fetched = 0usize;

    if !corpus.sitemap_urls.is_empty() && !deadline.expired() {
        let all_stems = rank::query_stems(query);
        let site_stems = host_stems(base);
        let mut qstems: Vec<String> = all_stems
            .iter()
            .filter(|q| !site_stems.contains(*q))
            .cloned()
            .collect();
        if qstems.is_empty() {
            qstems = all_stems;
        }
        let urls: Vec<String> = corpus.sitemap_urls.iter().map(|(u, _)| u.clone()).collect();
        let candidates: Vec<(String, Option<String>)> = rank_urls_by_idf(&qstems, &urls)
            .into_iter()
            .take(CONTENT_FETCH_LIMIT)
            .map(|(_, i)| corpus.sitemap_urls[i].clone())
            .collect();
        let renders_for_pages = renders.clone();
        let fetched: Vec<Option<Doc>> =
            stream::iter(candidates.into_iter().map(move |(url, lastmod)| {
                let renders = renders_for_pages.clone();
                async move { fetch_doc_page(client, &url, lastmod, deadline, &renders).await }
            }))
            .buffer_unordered(FETCH_CONCURRENCY)
            .collect()
            .await;
        for doc in fetched.into_iter().flatten() {
            if seen_urls.insert(canon_url(&doc.url)) {
                pages_fetched += 1;
                docs.push(doc);
            }
        }
    }

    if !docs.is_empty() {
        let results = rank_docs(&docs, query, count, "docs:sitemap+content");
        if !results.is_empty() {
            let note = format!(
                "{} sitemap URLs, {} feed items, {} pages read",
                corpus.sitemap_urls.len(),
                corpus.feed_docs.len(),
                pages_fetched
            );
            return Some(DeepHit {
                source: "sitemap+content".to_string(),
                results,
                note: Some(note),
            });
        }
        // No content-level hit: fall back to URL-only ranking of the sitemap.
        if !corpus.sitemap_urls.is_empty() {
            let urls: Vec<String> = corpus.sitemap_urls.iter().map(|(u, _)| u.clone()).collect();
            let results = rank_sitemap(&urls, query, count);
            if !results.is_empty() {
                let note = format!("{} sitemap URLs scanned", urls.len());
                return Some(DeepHit {
                    source: "sitemap".to_string(),
                    results,
                    note: Some(note),
                });
            }
        }
    }

    // 4) Recursive crawl fallback (bounded BFS, depth 2).
    if !deadline.expired() {
        if let Some(hit) = crawl_search(client, base, query, count, deadline, &renders).await {
            return Some(hit);
        }
    }

    let _ = corpus.sitemaps_read;
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llms_full_sections() {
        let text = "# FastAPI\n\nIntro text.\n\n## Dependencies\n\nSee [Dependencies](https://fastapi.tiangolo.com/tutorial/dependencies/) for details.\nDependency injection is built on Depends.\n\n## Security\n\nOAuth2 and API keys.\n";
        let docs = parse_llms_full(text, "https://fastapi.tiangolo.com");
        assert!(docs.len() >= 2, "sections: {}", docs.len());
        let deps = docs
            .iter()
            .find(|d| d.title == "Dependencies")
            .expect("deps section");
        assert_eq!(
            deps.url,
            "https://fastapi.tiangolo.com/tutorial/dependencies/"
        );
        assert!(deps.body.contains("Dependency injection"));
    }

    #[test]
    fn parses_llms_full_heading_urls() {
        // Prisma-style: path in the heading, and an unrelated markdown link in
        // the body that must not win over it.
        let text = "# Start a TypeScript app with Postgres (/docs/full-stack-tutorial)\n\n> See [llms.txt](https://www.prisma.io/docs/llms.txt) for the index.\n\nLocation: Start a TypeScript app\n\nStep by step guide.\n\n## Prerequisites [#prerequisites]\n\nNode.js 24.\n";
        let docs = parse_llms_full(text, "https://www.prisma.io/docs");
        let tutorial = docs
            .iter()
            .find(|d| d.title == "Start a TypeScript app with Postgres")
            .expect("heading path parsed");
        assert_eq!(
            tutorial.url,
            "https://www.prisma.io/docs/full-stack-tutorial"
        );
        assert!(tutorial.body.contains("Step by step"));
        let prereq = docs
            .iter()
            .find(|d| d.title == "Prerequisites")
            .expect("anchor suffix stripped, subsection inherits the page URL");
        assert_eq!(prereq.url, "https://www.prisma.io/docs/full-stack-tutorial");
    }

    #[test]
    fn parses_llms_index_links() {
        let text = "# Docs\n\n## Tutorials\n- [Dependency Injection](https://fastapi.tiangolo.com/tutorial/dependencies/): declare dependencies with Depends\n- [Security](https://fastapi.tiangolo.com/tutorial/security/): OAuth2\n";
        let docs = parse_llms_index(text, "https://fastapi.tiangolo.com");
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].title, "Dependency Injection");
        assert!(docs[0].body.contains("Depends"));
    }

    #[test]
    fn parses_sitemap_urlset_with_lastmod() {
        let xml = r#"<?xml version="1.0"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
            <url><loc>https://example.dev/docs/a</loc><lastmod>2026-11-02T10:00:00Z</lastmod></url>
            <url><loc>https://example.dev/docs/b</loc></url>
        </urlset>"#;
        let entries = parse_urlset(xml);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].0, "https://example.dev/docs/a");
        assert_eq!(entries[0].1.as_deref(), Some("2026-11-02"));
        assert_eq!(entries[1].1, None);
    }

    #[test]
    fn parses_rss_and_atom_feeds() {
        let rss = r#"<rss version="2.0"><channel><title>Blog</title>
            <item><title>Release 1.0</title><link>https://example.dev/blog/release-1</link>
            <description><![CDATA[<p>New features and fixes.</p>]]></description>
            <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate></item>
        </channel></rss>"#;
        let docs = parse_feed(rss, "https://example.dev");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].title, "Release 1.0");
        assert_eq!(docs[0].url, "https://example.dev/blog/release-1");
        assert_eq!(docs[0].lastmod.as_deref(), Some("2026-12-01"));
        assert!(docs[0].body.contains("New features"));

        let atom = r#"<feed xmlns="http://www.w3.org/2005/Atom">
            <entry><title>Atom Post</title><link rel="alternate" href="https://example.dev/atom-post"/>
            <summary>Atom summary text</summary><updated>2026-12-02T08:00:00Z</updated></entry>
        </feed>"#;
        let docs = parse_feed(atom, "https://example.dev");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].url, "https://example.dev/atom-post");
        assert_eq!(docs[0].lastmod.as_deref(), Some("2026-12-02"));
    }

    #[test]
    fn extracts_same_host_links_and_scores_them() {
        let base = url::Url::parse("https://example.dev/docs/").expect("url");
        let html = r##"<html><body>
            <a href="/docs/dependency-injection">Dependency Injection guide</a>
            <a href="https://other.dev/docs/x">external</a>
            <a href="#section">anchor</a>
            <a href="/docs/logo.png">image</a>
            <a href="installation.html">Installation</a>
        </body></html>"##;
        let links = extract_links(html, &base);
        let urls: Vec<&str> = links.iter().map(|(u, _)| u.as_str()).collect();
        assert!(urls.contains(&"https://example.dev/docs/dependency-injection"));
        assert!(urls.contains(&"https://example.dev/docs/installation.html"));
        assert!(!urls.iter().any(|u| u.contains("other.dev")));
        assert!(!urls.iter().any(|u| u.ends_with(".png")));

        let qstems = rank::query_stems("dependency injection");
        let mut visited = HashSet::new();
        let picked = pick_links(links, &qstems, 5, &mut visited);
        assert_eq!(
            picked.first().map(String::as_str),
            Some("https://example.dev/docs/dependency-injection")
        );
    }

    #[test]
    fn idf_url_ranking_ignores_ubiquitous_site_name() {
        // "fastapi" is in almost every URL; "dependency" is in one → it must win.
        let mut urls: Vec<String> = (0..20)
            .map(|i| format!("https://fastapi.tiangolo.com/fastapi-page-{i}/"))
            .collect();
        urls.push("https://fastapi.tiangolo.com/tutorial/dependencies/".to_string());
        urls.push("https://fastapi.tiangolo.com/tutorial/background-tasks/".to_string());
        let q = rank::query_stems("fastapi dependency injection");
        let ranked = rank_urls_by_idf(&q, &urls);
        assert!(!ranked.is_empty());
        assert_eq!(
            urls[ranked[0].1], "https://fastapi.tiangolo.com/tutorial/dependencies/",
            "top candidate must be the dependencies page"
        );
        assert!(ranked[0].0 > 1.5);
    }

    #[test]
    fn parses_wayback_cdx_json_urls() {
        let body = r#"[["original"],
["https://example.dev/docs/guide"],
["https://example.dev/docs/guide"],
["not-a-url"],
["https://example.dev/docs/api"],
["https://example.dev/docs/api"]]"#;
        let urls = parse_cdx_json(body);
        assert_eq!(
            urls,
            vec![
                ("https://example.dev/docs/guide".to_string(), None),
                ("https://example.dev/docs/api".to_string(), None),
            ]
        );
        // Malformed / empty / non-array payloads never panic.
        assert!(parse_cdx_json("").is_empty());
        assert!(parse_cdx_json("<html>Error</html>").is_empty());
        assert!(parse_cdx_json(r#"{"error":"timeout"}"#).is_empty());
    }

    #[test]
    fn deadline_caps_fetches_and_parses_budget() {
        let deadline = Deadline::after(Duration::from_secs(5));
        let capped = deadline.cap(Duration::from_secs(6)).expect("budget left");
        assert!(capped <= Duration::from_secs(5) && capped > Duration::from_secs(1));
        assert!(!deadline.expired());

        let unlimited = Deadline::none();
        assert_eq!(
            unlimited.cap(Duration::from_secs(6)),
            Some(Duration::from_secs(6))
        );
        assert!(!unlimited.expired());

        let expired = Deadline {
            at: Some(std::time::Instant::now()),
        };
        assert!(expired.expired());
        assert_eq!(
            expired.cap(Duration::from_secs(6)),
            None,
            "no new fetch after the budget is spent"
        );

        assert_eq!(parse_docs_budget_ms(""), None);
        assert_eq!(parse_docs_budget_ms("off"), None);
        assert_eq!(parse_docs_budget_ms("0"), None);
        assert_eq!(parse_docs_budget_ms("2500"), Some(2500));
        assert_eq!(
            parse_docs_budget_ms("500"),
            Some(12_000),
            "below 1s → default"
        );
        assert_eq!(parse_docs_budget_ms("bogus"), Some(12_000));
    }
}
