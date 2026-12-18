//! mcp-open-fast-websearch MCP server (rmcp 3.x, MCP spec 2026-07-28).
//!
//! Tools:
//!   web_search  — hedged multi-engine web search (Bing SERP → Brave Search →
//!                 optional SearXNG → DuckDuckGo HTML) with de-duplication,
//!                 date awareness and automatic freshness filtering for
//!                 time-sensitive queries.
//!   news        — Google News RSS (official, key-free) → Bing News fallback.
//!   wiki        — Wikipedia/MediaWiki API lookup.
//!   docs_search — recursive docs search: resolve the official documentation
//!                 site (curated registry → search-engine discovery), detect
//!                 the docs platform (MkDocs/Sphinx/mdBook/WordPress/MediaWiki/
//!                 sitemap) and search its native index; else `site:` search.
//!   hf_search   — Hugging Face Hub (models/datasets/spaces) + arXiv papers.
//!   arxiv       — arXiv preprint search via the official Atom API.
//!   telegram_search — public Telegram search via keyless search engines
//!                 (Lyzem + TgramSearch channel fallback).
//!   wayback     — Internet Archive snapshots for a URL (closest + list).
//!   read_page   — fetch a URL and extract clean content (robots.txt honoured,
//!                 fallback chain direct → Wayback → Jina Reader).

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ContentBlock};
use rmcp::{tool, tool_handler, tool_router, ErrorData as McpError, ServerHandler};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cache::TtlCache;
use crate::dates;
use crate::docs_deep;
use crate::docs_platforms;
use crate::docs_registry;
use crate::engines::arxiv as arxiv_engine;
use crate::engines::arxiv::ArxivQuery;
use crate::engines::searxng;
use crate::engines::{
    bing, brave, ddg, google_news, huggingface, mwmbl, telegram, wayback as wayback_engine,
    wikipedia,
};
use crate::engines::{EngineOpts, Snapshot};
use crate::extract::{read_page_resilient, Page};
use crate::http;
use crate::lang::{detect_lang, normalize_lang, resolve_lang};
use crate::render::{self, ChatRender};
#[cfg(feature = "rerank")]
use crate::rerank;
use crate::schema::PlainU32;
use crate::types::{EngineResult, SearchResult};

/// Native reranker details attached to search outputs when the `rerank`
/// build feature is enabled and the stage runs (`rerank` request flag or
/// `FASTSEARCH_RERANK`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RerankModelInfo {
    /// Model that reordered the results
    pub model: String,
    /// Number of top results that were scored
    #[schemars(with = "PlainU32")]
    pub scored: u32,
    /// Time spent on reranking, ms
    #[schemars(with = "PlainU32")]
    pub ms: u32,
}

#[cfg(feature = "rerank")]
async fn rerank_results(
    client: &reqwest::Client,
    query: &str,
    lang: &str,
    results: &mut [SearchResult],
    flag: Option<bool>,
) -> Option<RerankModelInfo> {
    let report = rerank::maybe_rerank(client, query, lang, results, flag).await?;
    Some(RerankModelInfo {
        model: report.model,
        scored: report.scored.min(u32::MAX as usize) as u32,
        ms: report.ms.min(u32::MAX as u64) as u32,
    })
}

// ---------------------------------------------------------------------------
// Output models (these become the MCP output schemas)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SearchResultModel {
    /// Page or article title
    pub title: String,
    /// Target URL
    pub url: String,
    /// Search-result snippet/description
    #[serde(default)]
    pub snippet: String,
    /// Engine that produced the result
    #[serde(default)]
    pub engine: String,
    /// Publication date (ISO), when detectable
    #[serde(default)]
    pub published: Option<String>,
    /// Source/author name
    #[serde(default)]
    pub source: Option<String>,
    /// Extra stats (downloads, likes, ...)
    #[serde(default)]
    pub stats: Option<String>,
}

impl From<SearchResult> for SearchResultModel {
    fn from(mut result: SearchResult) -> Self {
        result.sanitize();
        Self {
            title: result.title,
            url: result.url,
            snippet: result.snippet,
            engine: result.engine,
            published: result.published,
            source: result.source,
            stats: result.stats,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SearchOutput {
    /// The query that was searched (trimmed)
    pub query: String,
    /// Resolved language (ru|en)
    pub lang: String,
    /// Total server-side time, ms
    #[schemars(with = "PlainU32")]
    pub elapsed_ms: u32,
    /// True when served from the TTL cache
    #[serde(default)]
    pub cached: bool,
    /// Freshness filter actually applied, if any
    #[serde(default)]
    pub freshness_applied: Option<String>,
    /// Result ordering: relevance|date
    #[serde(default)]
    pub sort: String,
    /// Engines that contributed results
    #[serde(default)]
    pub engines_used: Vec<String>,
    /// Engines that failed or were skipped, with reasons
    #[serde(default)]
    pub engines_failed: BTreeMap<String, String>,
    /// Ranked results (title, url, snippet, engine, published, source, stats)
    #[serde(default)]
    pub results: Vec<SearchResultModel>,
    /// Local cross-encoder rerank info (present when the `rerank` feature is
    /// on and the stage is enabled by the `rerank` request flag or
    /// `FASTSEARCH_RERANK`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank: Option<RerankModelInfo>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct NewsOutput {
    /// The query that was searched
    pub query: String,
    /// Resolved language (ru|en)
    pub lang: String,
    /// Total server-side time, ms
    #[schemars(with = "PlainU32")]
    pub elapsed_ms: u32,
    /// True when served from the TTL cache
    #[serde(default)]
    pub cached: bool,
    /// News provider that served the results (gnews|bing_news)
    #[serde(default)]
    pub engine: Option<String>,
    /// Error from the news provider, if any
    #[serde(default)]
    pub error: Option<String>,
    /// News items, newest first (with publish dates when available)
    #[serde(default)]
    pub results: Vec<SearchResultModel>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WikiOutput {
    /// The query that was searched
    pub query: String,
    /// Wiki language used (ru|en|...)
    pub lang: String,
    /// Total server-side time, ms
    #[schemars(with = "PlainU32")]
    pub elapsed_ms: u32,
    /// True when served from the TTL cache
    #[serde(default)]
    pub cached: bool,
    /// Error from the Wikipedia API, if any
    #[serde(default)]
    pub error: Option<String>,
    /// Matching articles with snippets and URLs
    #[serde(default)]
    pub results: Vec<SearchResultModel>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DocsOutput {
    /// The documentation question that was searched
    pub query: String,
    /// Resolved language (ru|en)
    pub lang: String,
    /// Official docs domain used
    #[serde(default)]
    pub domain: Option<String>,
    /// How the domain was chosen: explicit|registry|discovered|none
    #[serde(default)]
    pub domain_source: String,
    /// Registry alias that matched, if any
    #[serde(default)]
    pub matched_alias: Option<String>,
    /// Detected docs platform: mkdocs|sphinx|mdbook|wordpress|mediawiki|sitemap|llms-full|llms|crawl|<engine>
    #[serde(default)]
    pub platform: Option<String>,
    /// Human-readable details about the stage that served the results
    #[serde(default)]
    pub note: Option<String>,
    /// Total server-side time, ms
    #[schemars(with = "PlainU32")]
    pub elapsed_ms: u32,
    /// True when served from the TTL cache
    #[serde(default)]
    pub cached: bool,
    /// Sources/paths that contributed results (e.g. docs:sitemap+content)
    #[serde(default)]
    pub engines_used: Vec<String>,
    /// Sources/paths that failed or were skipped, with reasons
    #[serde(default)]
    pub engines_failed: BTreeMap<String, String>,
    /// Ranked documentation pages/sections
    #[serde(default)]
    pub results: Vec<SearchResultModel>,
    /// Local cross-encoder rerank info (present when the `rerank` feature is
    /// on and the stage is enabled by the `rerank` request flag or
    /// `FASTSEARCH_RERANK`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank: Option<RerankModelInfo>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HfItem {
    /// Repository id (e.g. org/model) or arXiv id for papers
    pub id: String,
    /// Item type: models|datasets|spaces|papers
    pub kind: String,
    /// Page URL on Hugging Face / arXiv
    pub url: String,
    /// Creation or publication date (ISO), when available
    #[serde(default)]
    pub published: Option<String>,
    /// Extra stats (downloads, likes, stars, ...)
    #[serde(default)]
    pub stats: Option<String>,
    /// Short description or abstract
    #[serde(default)]
    pub summary: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct HfOutput {
    /// The query that was searched
    pub query: String,
    /// Kinds that were requested (models|datasets|spaces|papers)
    pub kinds: Vec<String>,
    /// Total server-side time, ms
    #[schemars(with = "PlainU32")]
    pub elapsed_ms: u32,
    /// True when served from the TTL cache
    #[serde(default)]
    pub cached: bool,
    /// Sources that failed, with reasons
    #[serde(default)]
    pub engines_failed: BTreeMap<String, String>,
    /// Matching models, datasets, spaces and papers
    #[serde(default)]
    pub results: Vec<HfItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ArxivPaperModel {
    /// arXiv identifier, e.g. 2201.00978v1
    pub arxiv_id: String,
    /// Paper title
    pub title: String,
    /// Author names in publication order
    #[serde(default)]
    pub authors: Vec<String>,
    /// Initial submission date (ISO)
    #[serde(default)]
    pub published: Option<String>,
    /// Latest revision date (ISO)
    #[serde(default)]
    pub updated: Option<String>,
    /// Primary arXiv category (e.g. cs.CL)
    #[serde(default)]
    pub primary_category: Option<String>,
    /// All arXiv categories assigned to the paper
    #[serde(default)]
    pub categories: Vec<String>,
    /// arXiv abstract page URL
    pub abs_url: String,
    /// PDF link
    #[serde(default)]
    pub pdf_url: Option<String>,
    #[serde(default)]
    pub comment: Option<String>,
    #[serde(default)]
    pub journal_ref: Option<String>,
    #[serde(default)]
    pub doi: Option<String>,
    /// Abstract
    #[serde(default)]
    pub summary: String,
}

impl From<arxiv_engine::ArxivPaper> for ArxivPaperModel {
    fn from(paper: arxiv_engine::ArxivPaper) -> Self {
        let clean = crate::clean::clean_text;
        Self {
            arxiv_id: clean(&paper.arxiv_id),
            title: clean(&paper.title),
            authors: paper.authors.iter().map(|a| clean(a)).collect(),
            published: paper.published,
            updated: paper.updated,
            primary_category: paper.primary_category,
            categories: paper.categories,
            abs_url: crate::clean::clean_url(&paper.abs_url),
            pdf_url: paper.pdf_url.as_deref().map(crate::clean::clean_url),
            comment: paper
                .comment
                .as_deref()
                .map(clean)
                .filter(|s| !s.is_empty()),
            journal_ref: paper
                .journal_ref
                .as_deref()
                .map(clean)
                .filter(|s| !s.is_empty()),
            doi: paper.doi,
            summary: clean(&paper.summary),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ArxivOutput {
    /// The query that was searched
    pub query: String,
    /// The arXiv search_query string actually sent
    pub search_query: String,
    /// Total matches reported by arXiv
    #[serde(default)]
    #[schemars(with = "Option<PlainU32>")]
    pub total_results: Option<u32>,
    /// Total server-side time, ms
    #[schemars(with = "PlainU32")]
    pub elapsed_ms: u32,
    /// True when served from the TTL cache
    #[serde(default)]
    pub cached: bool,
    /// Error from the arXiv API, if any
    #[serde(default)]
    pub error: Option<String>,
    /// Matching papers
    #[serde(default)]
    pub results: Vec<ArxivPaperModel>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WaybackOutput {
    /// The URL that was looked up
    pub url: String,
    /// Target date for the closest snapshot, if requested (YYYY-MM-DD)
    #[serde(default)]
    pub as_of: Option<String>,
    /// Closest available snapshot
    #[serde(default)]
    pub closest: Option<Snapshot>,
    /// Recent snapshots, newest first
    #[serde(default)]
    pub snapshots: Vec<Snapshot>,
    /// Error from the Internet Archive API, if any
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct TelegramOutput {
    /// The query that was searched
    pub query: String,
    /// Requested kind: all|channels|groups|messages|bots|telegraph
    pub kind: String,
    /// Total server-side time, ms
    #[schemars(with = "PlainU32")]
    pub elapsed_ms: u32,
    /// True when served from the TTL cache
    #[serde(default)]
    pub cached: bool,
    /// Sources that produced results: lyzem|tgramsearch
    #[serde(default)]
    pub sources_used: Vec<String>,
    /// Sources that failed, with reasons
    #[serde(default)]
    pub sources_failed: BTreeMap<String, String>,
    /// Matching channels, groups, bots, pages or posts
    #[serde(default)]
    pub results: Vec<SearchResultModel>,
}

// ---------------------------------------------------------------------------
// Tool argument structs
// ---------------------------------------------------------------------------

fn d10() -> u32 {
    10
}
fn d8() -> u32 {
    8
}
fn d5() -> u32 {
    5
}
fn d15000() -> usize {
    15_000
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct WebSearchArgs {
    /// Search query in Russian or English
    pub query: String,
    /// How many results to return (1-30)
    #[serde(default = "d10")]
    #[schemars(with = "PlainU32")]
    pub count: u32,
    /// Force language: 'ru' or 'en'. Auto-detected when omitted.
    #[serde(default)]
    pub lang: Option<String>,
    /// Freshness filter: auto|off|day|week|month. 'auto' (default) applies week/day/month filters for time-sensitive queries; 'off' disables.
    #[serde(default)]
    pub freshness: Option<String>,
    /// Order results: relevance|date. Defaults to 'date' when a freshness filter is applied, otherwise 'relevance' (an explicit rerank: true switches the default to 'relevance': the freshness filter still limits candidates).
    #[serde(default)]
    pub sort: Option<String>,
    /// Skip this many results (pagination)
    #[serde(default)]
    #[schemars(with = "PlainU32")]
    pub offset: u32,
    /// Reorder the top results with the local cross-encoder reranker (requires the `rerank` build feature). true = force on (and relevance ordering unless sort is explicitly 'date'), false = off for this request, omit = follow the FASTSEARCH_RERANK env policy.
    #[serde(default)]
    pub rerank: Option<bool>,
    /// Wait for every enabled engine and fuse all of their result lists with Reciprocal Rank Fusion instead of returning as soon as the top engines fill the window. Slower, but broader recall and stronger cross-engine agreement ranking.
    #[serde(default)]
    pub thorough: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct NewsArgs {
    /// News query
    pub query: String,
    /// How many news items to return (1-30)
    #[serde(default = "d10")]
    #[schemars(with = "PlainU32")]
    pub count: u32,
    /// Force 'ru' or 'en'; auto-detected when omitted
    #[serde(default)]
    pub lang: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct WikiArgs {
    /// Topic to look up
    pub query: String,
    /// How many articles to return (1-20)
    #[serde(default = "d5")]
    #[schemars(with = "PlainU32")]
    pub count: u32,
    /// Wiki language, e.g. 'ru', 'en', 'de'. Auto-detected when omitted.
    #[serde(default)]
    pub lang: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DocsArgs {
    /// Docs question, e.g. 'fastapi dependency injection'
    pub query: String,
    /// How many results to return (1-20)
    #[serde(default = "d8")]
    #[schemars(with = "PlainU32")]
    pub count: u32,
    /// Force 'ru' or 'en'; auto-detected when omitted
    #[serde(default)]
    pub lang: Option<String>,
    /// Force a docs domain, e.g. 'docs.python.org'
    #[serde(default)]
    pub site: Option<String>,
    /// Reorder the top results with the local cross-encoder reranker (requires the `rerank` build feature). true = force on, false = off for this request, omit = follow the FASTSEARCH_RERANK env policy.
    #[serde(default)]
    pub rerank: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct HfArgs {
    /// Search term, e.g. 'qwen3', 'speech recognition'
    pub query: String,
    /// What to search: models|datasets|spaces|papers|all. 'all' = models+datasets+spaces+papers.
    #[serde(default)]
    pub kind: Option<String>,
    /// How many results per kind (1-25)
    #[serde(default = "d8")]
    #[schemars(with = "PlainU32")]
    pub count: u32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ArxivArgs {
    /// Search terms, e.g. 'mixture of experts'
    pub query: String,
    /// Which index field to search: all|title|author|abstract|category (all = title+abstract+authors)
    #[serde(default)]
    pub field: Option<String>,
    /// arXiv category filter, e.g. 'cs.CL', 'cs.LG', 'stat.ML'
    #[serde(default)]
    pub category: Option<String>,
    /// Earliest submission date, YYYY-MM-DD
    #[serde(default)]
    pub from_date: Option<String>,
    /// Latest submission date, YYYY-MM-DD
    #[serde(default)]
    pub to_date: Option<String>,
    /// Order results: relevance|date
    #[serde(default)]
    pub sort: Option<String>,
    /// How many papers to return (1-100)
    #[serde(default = "d10")]
    #[schemars(with = "PlainU32")]
    pub count: u32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct WaybackArgs {
    /// URL to look up in the archive; scheme optional (defaults to https)
    pub url: String,
    /// Snapshot date, YYYY-MM-DD (closest to it)
    #[serde(default)]
    pub as_of: Option<String>,
    /// How many recent snapshots to list (1-100)
    #[serde(default = "d10")]
    #[schemars(with = "PlainU32")]
    pub limit: u32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct TelegramArgs {
    /// Search query in Russian or English
    pub query: String,
    /// What to search: all|channels|groups|messages|bots|telegraph (default all)
    #[serde(default)]
    pub kind: Option<String>,
    /// How many results to return (1-50)
    #[serde(default = "d10")]
    #[schemars(with = "PlainU32")]
    pub count: u32,
    /// Skip this many results (pagination in steps of 25)
    #[serde(default)]
    #[schemars(with = "PlainU32")]
    pub offset: u32,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ReadPageArgs {
    /// Absolute http(s) URL to read
    pub url: String,
    /// Maximum characters of extracted content (500-100000)
    #[serde(default = "d15000")]
    #[schemars(with = "PlainU32")]
    pub max_chars: usize,
    /// Render the page in headless Chrome/Chromium (requires the `browser` build feature). true = force browser rendering, false = disable for this request, omit = follow FASTSEARCH_BROWSER (auto: render only when static HTML looks like a JS-only shell; on: always; off: never). On browser errors/timeouts the normal fallback chain is used.
    #[serde(default)]
    pub render: Option<bool>,
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct FastSearchServer {
    cache: Arc<TtlCache>,
}

impl FastSearchServer {
    pub fn new() -> Self {
        let ttl = std::env::var("FASTSEARCH_CACHE_TTL")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(900);
        Self {
            cache: Arc::new(TtlCache::new(ttl)),
        }
    }
}

impl Default for FastSearchServer {
    fn default() -> Self {
        Self::new()
    }
}

fn engine_timeout() -> Duration {
    std::env::var("FASTSEARCH_ENGINE_TIMEOUT")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| *v > 0.0)
        .map(Duration::from_secs_f64)
        .unwrap_or(Duration::from_secs(6))
}

async fn cache_get<T: DeserializeOwned + Serialize>(cache: &TtlCache, key: &str) -> Option<T> {
    let value = cache.get(key).await?;
    let mut parsed: T = serde_json::from_value(value).ok()?;
    // All cached outputs carry a `cached` flag; flip it when present.
    let mut as_value = serde_json::to_value(&parsed).ok()?;
    if let Some(obj) = as_value.as_object_mut() {
        if obj.contains_key("cached") {
            obj.insert("cached".to_string(), Value::Bool(true));
            parsed = serde_json::from_value(as_value).ok()?;
        }
    }
    Some(parsed)
}

/// Effective result ordering for `web_search`:
/// * explicit `sort: date|relevance` always wins;
/// * otherwise a freshness filter defaults to `date` (fresh-first);
/// * unless the request explicitly asks for `rerank: true` — relevance
///   ordering is then used (the freshness filter still limits the candidates)
///   so the cross-encoder can reorder them.
fn effective_sort(
    sort: Option<&str>,
    applied_freshness: Option<&str>,
    rerank_explicit: bool,
) -> &'static str {
    match sort {
        Some("date") => "date",
        Some("relevance") => "relevance",
        _ => {
            if applied_freshness.is_some() && !rerank_explicit {
                "date"
            } else {
                "relevance"
            }
        }
    }
}

/// Effective rerank switch for a request: the per-request flag overrides the
/// env policy (`None` → env), and the stage is always off in builds without
/// the `rerank` feature.
fn rerank_switch(flag: Option<bool>) -> bool {
    #[cfg(feature = "rerank")]
    {
        rerank::rerank_requested(flag)
    }
    #[cfg(not(feature = "rerank"))]
    {
        let _ = flag;
        false
    }
}

async fn cache_set<T: Serialize>(cache: &TtlCache, key: &str, value: &T) {
    if let Ok(v) = serde_json::to_value(value) {
        cache.set(key, v).await;
    }
}

// ---------------------------------------------------------------------------
// Search fan-out
// ---------------------------------------------------------------------------

struct FanoutOutcome {
    results: Vec<SearchResult>,
    engines_used: Vec<String>,
    engines_failed: BTreeMap<String, String>,
    elapsed_ms: u64,
}

type EngineFuture = Pin<Box<dyn Future<Output = EngineResult> + Send>>;
/// A fresh attempt for one engine. `run_engine` calls it again after a
/// retryable failure (429/5xx/transient network error/empty soft-block).
type EngineFactory = Arc<dyn Fn() -> EngineFuture + Send + Sync>;

fn retry_trace_enabled() -> bool {
    matches!(
        std::env::var("FASTSEARCH_RETRY_TRACE").ok().as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

async fn run_engine(
    name: &str,
    factory: &EngineFactory,
) -> (String, Option<Vec<SearchResult>>, Option<String>) {
    if !http::health().is_healthy(name) {
        return (
            name.to_string(),
            None,
            Some("circuit-breaker cooldown".to_string()),
        );
    }
    let limit = engine_timeout_for(name);
    let started = Instant::now();
    let mut attempt = 0u32;
    loop {
        let remaining = limit.saturating_sub(started.elapsed());
        if remaining.is_zero() {
            http::health().mark_failed(name);
            return (
                name.to_string(),
                None,
                Some(format!("timeout after {}s", limit.as_secs_f64())),
            );
        }
        let outcome = tokio::time::timeout(remaining, factory()).await;
        let delay = match &outcome {
            Ok(Ok(results)) if results.is_empty() => http::retry_after_empty(name, attempt),
            Ok(Err(err)) => http::retry_delay(name, err, attempt),
            _ => None,
        };
        if let Some(delay) = delay {
            // Only retry when the pause and another attempt fit in the engine budget.
            if started.elapsed() + delay < limit {
                if retry_trace_enabled() {
                    let reason = match &outcome {
                        Ok(Err(err)) => err.to_string(),
                        _ => "empty result list".to_string(),
                    };
                    eprintln!(
                        "[fastsearch] retry {name} #{} in {} ms after {}",
                        attempt + 1,
                        delay.as_millis(),
                        reason
                    );
                }
                tokio::time::sleep(delay).await;
                attempt += 1;
                continue;
            }
        }
        return match outcome {
            Ok(Ok(results)) => {
                http::health().mark_ok(name);
                (name.to_string(), Some(results), None)
            }
            Ok(Err(err)) => {
                http::health().mark_failed(name);
                let message = if attempt > 0 {
                    format!("{err} (after {attempt} retries)")
                } else {
                    err.to_string()
                };
                (name.to_string(), None, Some(message))
            }
            Err(_) => {
                http::health().mark_failed(name);
                (
                    name.to_string(),
                    None,
                    Some(format!("timeout after {}s", limit.as_secs_f64())),
                )
            }
        };
    }
}

/// Brave answers its SERP in ~4s and then resolves cloaked result links, so
/// it gets extra budget on top of `FASTSEARCH_ENGINE_TIMEOUT`.
fn engine_timeout_for(name: &str) -> Duration {
    let base = engine_timeout();
    if name == "brave" {
        base + Duration::from_secs(3)
    } else {
        base
    }
}

/// Delay before a lower-priority engine is actually started ("hedged
/// request"): if the primary engine fills the window first, the slower ones
/// are aborted before they ever touch the network.
fn hedge_delay(name: &str) -> Duration {
    match name {
        "bing" => Duration::ZERO,
        _ => Duration::from_millis(500),
    }
}

/// Comma-separated engine names to skip, e.g. `FASTSEARCH_DISABLE_ENGINES=bing`
/// (diagnostics / failover testing).
fn engine_disabled(name: &str) -> bool {
    std::env::var("FASTSEARCH_DISABLE_ENGINES")
        .ok()
        .map(|raw| {
            raw.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case(name))
        })
        .unwrap_or(false)
}

/// Engines are queried concurrently but awaited in priority order. As soon as
/// the higher-priority engines fill the requested window, the remaining
/// (slower) engines are aborted, so a healthy Bing means a Bing-speed answer
/// while a broken Bing transparently falls through to Brave → SearXNG → DDG.
/// An opt-in Mwmbl (independent index, `FASTSEARCH_MWMBL=1`) is queried last.
/// With `thorough = true` every enabled engine is awaited and all of their
/// lists are fused by RRF (no early abort, no per-engine cap) — slower, but
/// the cross-engine agreement signal and recall are better.
async fn fanout_search(
    query: &str,
    lang: &'static str,
    count: u32,
    offset: u32,
    time_filter: Option<&'static str>,
    thorough: bool,
) -> FanoutOutcome {
    let started = Instant::now();
    let mut engines: Vec<(&'static str, EngineFactory)> = Vec::new();
    if !engine_disabled("bing") {
        let q = query.to_string();
        let opts = EngineOpts::new(lang, count, offset, time_filter);
        engines.push((
            "bing",
            Arc::new(move || {
                let q = q.clone();
                let opts = opts.clone();
                Box::pin(async move { bing::search(http::client(lang), &q, &opts).await })
            }),
        ));
    }
    if !engine_disabled("brave") {
        let q = query.to_string();
        let opts = EngineOpts::new(lang, count, offset, time_filter);
        engines.push((
            "brave",
            Arc::new(move || {
                let q = q.clone();
                let opts = opts.clone();
                Box::pin(async move { brave::search(http::client(lang), &q, &opts).await })
            }),
        ));
    }
    if searxng::instance_url().is_some() && !engine_disabled("searxng") {
        let q = query.to_string();
        let opts = EngineOpts::new(lang, count, offset, time_filter);
        engines.push((
            "searxng",
            Arc::new(move || {
                let q = q.clone();
                let opts = opts.clone();
                Box::pin(async move { searxng::search(http::client(lang), &q, &opts).await })
            }),
        ));
    }
    if !engine_disabled("ddg") {
        let q = query.to_string();
        let opts = EngineOpts::new(lang, count, offset, time_filter);
        engines.push((
            "ddg",
            Arc::new(move || {
                let q = q.clone();
                let opts = opts.clone();
                Box::pin(async move { ddg::search(http::client(lang), &q, &opts).await })
            }),
        ));
    }
    if mwmbl::enabled() && !engine_disabled("mwmbl") {
        let q = query.to_string();
        let opts = EngineOpts::new(lang, count, offset, time_filter);
        engines.push((
            "mwmbl",
            Arc::new(move || {
                let q = q.clone();
                let opts = opts.clone();
                Box::pin(async move { mwmbl::search(http::client(lang), &q, &opts).await })
            }),
        ));
    }

    type EngineHandle =
        tokio::task::JoinHandle<(String, Option<Vec<SearchResult>>, Option<String>)>;
    let mut handles: Vec<(&'static str, EngineHandle)> = Vec::with_capacity(engines.len());
    for (name, factory) in engines {
        let delay = if thorough {
            Duration::ZERO
        } else {
            hedge_delay(name)
        };
        handles.push((
            name,
            tokio::spawn(async move {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                run_engine(name, &factory).await
            }),
        ));
    }

    let target = (count + offset) as usize;
    let merge_cap = if thorough { usize::MAX } else { target };
    let mut merge = RrfMerge::new();
    let mut engines_used: Vec<String> = Vec::new();
    let mut engines_failed: BTreeMap<String, String> = BTreeMap::new();

    for name in ["bing", "brave", "searxng", "ddg", "mwmbl"] {
        let Some(position) = handles.iter().position(|(engine, _)| *engine == name) else {
            continue;
        };
        let (_, handle) = handles.remove(position);
        let (_, results, err) = match handle.await {
            Ok(outcome) => outcome,
            Err(err) => (
                name.to_string(),
                None,
                Some(format!("task join error: {err}")),
            ),
        };
        if let Some(err) = err {
            engines_failed.insert(name.to_string(), err);
        } else if merge.add_engine(results.unwrap_or_default(), merge_cap) {
            engines_used.push(name.to_string());
        }
        if should_stop_early(merge.len(), target, thorough) {
            for (_, handle) in handles.drain(..) {
                handle.abort();
            }
            break;
        }
    }

    FanoutOutcome {
        results: merge.finish(),
        engines_used,
        engines_failed,
        elapsed_ms: started.elapsed().as_millis() as u64,
    }
}

/// Whether the fan-out loop may abort the remaining engines once `merged`
/// results are collected. In `thorough` mode every enabled engine is awaited
/// so all of their lists participate in the RRF fusion.
fn should_stop_early(merged: usize, target: usize, thorough: bool) -> bool {
    !thorough && merged >= target
}

/// Reciprocal-rank-fusion merge across engines: a URL found by several
/// engines is boosted, and when the primary engine returned fewer results
/// than requested, the next engine's best hits are interleaved by rank
/// instead of being appended wholesale. Duplicates keep the higher-priority
/// engine's entry and fill in fields it lacked (snippet, date, source, stats).
struct RrfMerge {
    pos: std::collections::HashMap<String, usize>,
    scores: Vec<f64>,
    merged: Vec<SearchResult>,
}

impl RrfMerge {
    const K: f64 = 60.0;

    fn new() -> Self {
        Self {
            pos: std::collections::HashMap::new(),
            scores: Vec::new(),
            merged: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.merged.len()
    }

    /// Add one engine's ranked list. Returns true when at least one new URL
    /// was added (a list of only-duplicates does not count as used).
    fn add_engine(&mut self, results: Vec<SearchResult>, target: usize) -> bool {
        let mut used = false;
        for (rank, mut result) in results.into_iter().enumerate() {
            result.sanitize();
            if result.title.is_empty() || !result.url.starts_with("http") {
                continue;
            }
            let key = http::normalize_url(&result.url);
            let rrf = 1.0 / (Self::K + rank as f64 + 1.0);
            if let Some(&idx) = self.pos.get(&key) {
                self.scores[idx] += rrf;
                let existing = &mut self.merged[idx];
                if existing.snippet.trim().is_empty() && !result.snippet.trim().is_empty() {
                    existing.snippet = std::mem::take(&mut result.snippet);
                }
                if existing.published.is_none() {
                    dates::enrich_published(&mut result);
                    existing.published = result.published.take();
                }
                if existing.source.is_none() {
                    existing.source = result.source.take();
                }
                if existing.stats.is_none() {
                    existing.stats = result.stats.take();
                }
                continue;
            }
            dates::enrich_published(&mut result);
            self.pos.insert(key, self.merged.len());
            self.scores.push(rrf);
            self.merged.push(result);
            used = true;
            if self.merged.len() >= target {
                break;
            }
        }
        used
    }

    /// Final order: highest RRF score first; ties keep priority-engine order
    /// (the order in which results were merged).
    fn finish(self) -> Vec<SearchResult> {
        let mut order: Vec<usize> = (0..self.merged.len()).collect();
        order.sort_by(|&a, &b| {
            self.scores[b]
                .partial_cmp(&self.scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let mut slots: Vec<Option<SearchResult>> = self.merged.into_iter().map(Some).collect();
        order.into_iter().filter_map(|i| slots[i].take()).collect()
    }
}

/// Find the official docs domain via search engines when the registry misses.
/// Uses the full hedged fan-out (Bing → Brave → SearXNG → DDG), so a single
/// unavailable provider does not disable domain discovery.
async fn discover_docs_domain(query: &str, lang: &'static str) -> Option<String> {
    let mut scored: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    for query_text in [
        format!("{query} official documentation"),
        format!("{query} документация официальный сайт"),
    ] {
        let outcome = fanout_search(&query_text, lang, 10, 0, None, false).await;
        if let Some((host, score)) = docs_platforms::score_docs_domains(&outcome.results, query) {
            *scored.entry(host).or_insert(0.0) += score;
        }
        if !scored.is_empty() {
            break;
        }
    }
    scored
        .into_iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(host, _)| host)
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

/// Build the MCP tool result for one output document.
///
/// `structuredContent` carries the typed JSON that matches the tool's
/// `outputSchema` (programmatic callers, PTC mode, schema validation); the
/// `text` content block carries a compact Markdown rendering of the same
/// data — what the model reads and the chat UI shows. `FASTSEARCH_OUTPUT=json`
/// puts the raw JSON document into the text block instead (legacy clients).
fn tool_result<T: Serialize + ChatRender>(value: &T) -> Result<CallToolResult, McpError> {
    let structured = serde_json::to_value(value)
        .map_err(|e| McpError::internal_error(format!("serialize output: {e}"), None))?;
    let text = match render::text_format() {
        render::TextFormat::Json => structured.to_string(),
        render::TextFormat::Markdown => value.to_markdown(),
    };
    let mut result = CallToolResult::structured(structured);
    result.content = vec![ContentBlock::text(text)];
    Ok(result)
}

#[tool_router]
impl FastSearchServer {
    #[tool(
        name = "web_search",
        title = "Web search",
        output_schema = rmcp::handler::server::tool::schema_for_output::<SearchOutput>(),
        description = "Search the web (RU/EN first). Aggregates free engines in parallel (Bing SERP, Brave Search, DuckDuckGo HTML, optional SearXNG, opt-in Mwmbl via FASTSEARCH_MWMBL=1) with hedged failover, Reciprocal Rank Fusion of cross-engine agreement, de-duplication, date extraction and automatic freshness filtering for time-sensitive queries. No API keys. `thorough: true` waits for every enabled engine and fuses all lists (slower, higher recall). Optional local neural rerank (build feature `rerank`): `rerank: true` reorders the top results with a local cross-encoder (CPU, or GPU with the `vulkan` feature); omit to follow FASTSEARCH_RERANK, false disables it for this request; no external service.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn web_search(
        &self,
        Parameters(args): Parameters<WebSearchArgs>,
    ) -> Result<CallToolResult, McpError> {
        let query = args.query.trim().to_string();
        if query.is_empty() {
            return Err(McpError::invalid_params("query must be non-empty", None));
        }
        let count = args.count.clamp(1, 30);
        let offset = args.offset.min(100);
        let lang = resolve_lang(&query, args.lang.as_deref());
        let freshness = args
            .freshness
            .as_deref()
            .unwrap_or("auto")
            .to_ascii_lowercase();
        let applied_freshness: Option<&'static str> = match freshness.as_str() {
            "day" => Some("day"),
            "week" => Some("week"),
            "month" => Some("month"),
            "auto" => dates::time_sensitive(&query),
            _ => None,
        };
        let effective_sort = effective_sort(
            args.sort.as_deref(),
            applied_freshness,
            args.rerank == Some(true),
        );
        let rerank_on = rerank_switch(args.rerank);
        let thorough = args.thorough == Some(true);
        let key = TtlCache::make_key(&[
            "search",
            &query,
            lang,
            &count.to_string(),
            applied_freshness.unwrap_or("-"),
            effective_sort,
            &offset.to_string(),
            if searxng::instance_url().is_some() {
                "1"
            } else {
                "0"
            },
            if rerank_on { "r1" } else { "r0" },
            if thorough { "t1" } else { "t0" },
        ]);
        if let Some(hit) = cache_get::<SearchOutput>(&self.cache, &key).await {
            return tool_result(&hit);
        }

        let mut fanout =
            fanout_search(&query, lang, count, offset, applied_freshness, thorough).await;
        let elapsed_ms = fanout.elapsed_ms.min(u32::MAX as u64) as u32;
        let mut results = std::mem::take(&mut fanout.results);
        if results.is_empty() {
            // Last resort when every engine failed: public SearXNG instances.
            let opts = EngineOpts::new(lang, count + offset, 0, None);
            let public = searxng::public_fallback(http::client(lang), &query, &opts).await;
            if !public.is_empty() {
                results = public.into_iter().skip(offset as usize).collect();
                fanout.engines_used.push("searxng-public".to_string());
            }
        }
        if effective_sort == "date" {
            dates::sort_by_freshness(&mut results);
        }
        results.truncate((count + offset) as usize);
        // Optional neural rerank: relevance order only — a date-sorted answer
        // keeps its freshness ordering.
        #[cfg(feature = "rerank")]
        let rerank_info: Option<RerankModelInfo> = if effective_sort != "date" && rerank_on {
            rerank_results(http::client(lang), &query, lang, &mut results, args.rerank).await
        } else {
            None
        };
        #[cfg(not(feature = "rerank"))]
        let rerank_info: Option<RerankModelInfo> = {
            let _ = rerank_on;
            None
        };

        let out = SearchOutput {
            query: query.clone(),
            lang: lang.to_string(),
            elapsed_ms,
            cached: false,
            freshness_applied: applied_freshness.map(|s| s.to_string()),
            sort: effective_sort.to_string(),
            engines_used: fanout.engines_used,
            engines_failed: fanout.engines_failed,
            results: results.into_iter().map(SearchResultModel::from).collect(),
            rerank: rerank_info,
        };
        // Empty results usually mean every upstream failed (rate limit,
        // outage, circuit breaker); caching them would keep the failure for
        // the whole TTL. Only successful, non-empty answers are cached.
        if !out.results.is_empty() {
            cache_set(&self.cache, &key, &out).await;
        }
        tool_result(&out)
    }

    #[tool(
        name = "news",
        title = "News search",
        output_schema = rmcp::handler::server::tool::schema_for_output::<NewsOutput>(),
        description = "Search recent news via official RSS feeds (RU/EN). Primary: Google News RSS; automatic fallback: Bing News RSS when Google is unavailable. Key-free, clean ToS, newest-first with publish dates.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn news(
        &self,
        Parameters(args): Parameters<NewsArgs>,
    ) -> Result<CallToolResult, McpError> {
        let query = args.query.trim().to_string();
        if query.is_empty() {
            return Err(McpError::invalid_params("query must be non-empty", None));
        }
        let count = args.count.clamp(1, 30);
        let lang = resolve_lang(&query, args.lang.as_deref());
        let key = TtlCache::make_key(&["news", &query, lang, &count.to_string()]);
        if let Some(hit) = cache_get::<NewsOutput>(&self.cache, &key).await {
            return tool_result(&hit);
        }
        let started = Instant::now();
        let opts = EngineOpts::new(lang, count, 0, None);
        let mut results: Vec<SearchResult> = Vec::new();
        let mut engine_used: Option<String> = None;
        let mut errors: BTreeMap<String, String> = BTreeMap::new();
        for (name, is_google) in [("gnews", true), ("bing_news", false)] {
            let q = query.clone();
            let o = opts.clone();
            let factory: EngineFactory = Arc::new(move || {
                let q = q.clone();
                let o = o.clone();
                Box::pin(async move {
                    if is_google {
                        google_news::google_news(http::client(lang), &q, &o).await
                    } else {
                        google_news::bing_news(http::client(lang), &q, &o).await
                    }
                })
            });
            let (name_ret, fetched, err) = run_engine(name, &factory).await;
            if let Some(err) = err {
                errors.insert(name_ret, err);
                continue;
            }
            match fetched {
                Some(items) if !items.is_empty() => {
                    results = items;
                    engine_used = Some(name.to_string());
                    break;
                }
                _ => {
                    errors.insert(name.to_string(), "empty response".to_string());
                }
            }
        }
        if !results.is_empty() {
            for result in &mut results {
                dates::enrich_published(result);
            }
            dates::sort_by_freshness(&mut results);
            results.truncate(count as usize);
        }
        let error = if errors.is_empty() {
            None
        } else {
            Some(
                errors
                    .iter()
                    .map(|(k, v)| format!("{k}: {v}"))
                    .collect::<Vec<_>>()
                    .join("; "),
            )
        };
        let out = NewsOutput {
            query: query.clone(),
            lang: lang.to_string(),
            elapsed_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            cached: false,
            engine: engine_used,
            error,
            results: results.into_iter().map(SearchResultModel::from).collect(),
        };
        if out.error.is_none() && !out.results.is_empty() {
            cache_set(&self.cache, &key, &out).await;
        }
        tool_result(&out)
    }

    #[tool(
        name = "wiki",
        title = "Wikipedia lookup",
        output_schema = rmcp::handler::server::tool::schema_for_output::<WikiOutput>(),
        description = "Encyclopedic lookup via the official Wikipedia/MediaWiki API (ru.wikipedia.org, en.wikipedia.org or any language wiki). Key-free.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn wiki(
        &self,
        Parameters(args): Parameters<WikiArgs>,
    ) -> Result<CallToolResult, McpError> {
        let query = args.query.trim().to_string();
        if query.is_empty() {
            return Err(McpError::invalid_params("query must be non-empty", None));
        }
        let count = args.count.clamp(1, 20);
        let lang = normalize_lang(args.lang.as_deref());
        let lang = if lang.is_empty() {
            detect_lang(&query)
        } else {
            lang
        };
        let key = TtlCache::make_key(&["wiki", &query, lang, &count.to_string()]);
        if let Some(hit) = cache_get::<WikiOutput>(&self.cache, &key).await {
            return tool_result(&hit);
        }
        let started = Instant::now();
        let opts = EngineOpts::new(lang, count, 0, None);
        let q = query.clone();
        let o = opts.clone();
        let factory: EngineFactory = Arc::new(move || {
            let q = q.clone();
            let o = o.clone();
            Box::pin(async move { wikipedia::search(http::client(lang), &q, &o).await })
        });
        let (_, fetched, err) = run_engine("wikipedia", &factory).await;
        let results = fetched.unwrap_or_default();
        let out = WikiOutput {
            query: query.clone(),
            lang: lang.to_string(),
            elapsed_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            cached: false,
            error: err,
            results: results.into_iter().map(SearchResultModel::from).collect(),
        };
        if out.error.is_none() && !out.results.is_empty() {
            cache_set(&self.cache, &key, &out).await;
        }
        tool_result(&out)
    }

    #[tool(
        name = "telegram_search",
        title = "Telegram search",
        output_schema = rmcp::handler::server::tool::schema_for_output::<TelegramOutput>(),
        description = "Search public Telegram content via keyless search engines: channels, groups, bots, telegra.ph pages and channel posts/messages (RU/EN). Primary: Lyzem; fallback for channel queries: TgramSearch directory (with subscriber counts). No API keys, no Telegram account required; results link to t.me / telegra.ph / tgramsearch.com.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn telegram_search(
        &self,
        Parameters(args): Parameters<TelegramArgs>,
    ) -> Result<CallToolResult, McpError> {
        let query = args.query.trim().to_string();
        if query.is_empty() {
            return Err(McpError::invalid_params("query must be non-empty", None));
        }
        let raw_kind = args.kind.as_deref().unwrap_or("all");
        let Some(kind) = telegram::normalize_kind(raw_kind) else {
            return Err(McpError::invalid_params(
                format!("unknown kind '{raw_kind}': expected all|channels|groups|messages|bots|telegraph"),
                None,
            ));
        };
        let count = args.count.clamp(1, 50);
        let offset = args.offset.min(200);
        let lang = resolve_lang(&query, None);
        let key = TtlCache::make_key(&[
            "telegram",
            &query,
            kind,
            &count.to_string(),
            &offset.to_string(),
        ]);
        if let Some(hit) = cache_get::<TelegramOutput>(&self.cache, &key).await {
            return tool_result(&hit);
        }
        let started = Instant::now();
        let (mut results, sources_used, sources_failed) =
            telegram::search(http::client(lang), &query, lang, kind, count, offset).await;
        results.truncate(count as usize);
        let out = TelegramOutput {
            query: query.clone(),
            kind: kind.to_string(),
            elapsed_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            cached: false,
            sources_used,
            sources_failed,
            results: results.into_iter().map(SearchResultModel::from).collect(),
        };
        if !out.results.is_empty() {
            cache_set(&self.cache, &key, &out).await;
        }
        tool_result(&out)
    }

    #[tool(
        name = "docs_search",
        title = "Documentation search",
        output_schema = rmcp::handler::server::tool::schema_for_output::<DocsOutput>(),
        description = "Recursive documentation search: resolves the OFFICIAL docs site (curated registry → search-engine discovery), detects the documentation platform (MkDocs/Material, Sphinx/ReadTheDocs, mdBook, WordPress, MediaWiki) and searches inside its native index; otherwise deep in-site search via /llms-full.txt, /llms.txt, sitemaps (incl. sitemap index + robots.txt Sitemap:), RSS/Atom feeds → fetch top pages and rank page content with BM25, then a bounded depth-2 crawl; finally falls back to site:-scoped and unscoped engine search. Use for framework/library/API questions. Optional local neural rerank (build feature `rerank`): `rerank: true` reorders the top results with a local cross-encoder; omit to follow FASTSEARCH_RERANK, false disables it for this request.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn docs_search(
        &self,
        Parameters(args): Parameters<DocsArgs>,
    ) -> Result<CallToolResult, McpError> {
        let query = args.query.trim().to_string();
        if query.is_empty() {
            return Err(McpError::invalid_params("query must be non-empty", None));
        }
        let count = args.count.clamp(1, 20);
        let lang = resolve_lang(&query, args.lang.as_deref());
        let site = args.site.as_deref().unwrap_or("").trim().to_lowercase();
        let rerank_on = rerank_switch(args.rerank);
        let key = TtlCache::make_key(&[
            "docs",
            &query,
            lang,
            &count.to_string(),
            &site,
            if rerank_on { "r1" } else { "r0" },
        ]);
        if let Some(hit) = cache_get::<DocsOutput>(&self.cache, &key).await {
            return tool_result(&hit);
        }

        let started = Instant::now();
        let mut domain = site.clone();
        let mut domain_source = if domain.is_empty() {
            "none"
        } else {
            "explicit"
        };
        let mut matched_alias: Option<String> = None;
        if domain.is_empty() {
            if let Some((_canonical, found_domain, alias)) = docs_registry::lookup(&query) {
                domain = found_domain.to_string();
                domain_source = "registry";
                matched_alias = Some(alias);
            }
        }
        let mut platform: Option<String> = None;
        let mut note: Option<String> = None;
        let mut results: Vec<SearchResult> = Vec::new();
        let mut engines_used: Vec<String> = Vec::new();
        let mut engines_failed: BTreeMap<String, String> = BTreeMap::new();

        if domain.is_empty() {
            if let Some(discovered) = discover_docs_domain(&query, lang).await {
                domain = discovered;
                domain_source = "discovered";
            }
        }
        // One deadline covers the platform probes and the deep in-site search,
        // so `FASTSEARCH_DOCS_BUDGET_MS` bounds the whole docs stage.
        let docs_deadline = docs_deep::Deadline::stage();
        if !domain.is_empty() {
            // 1) native in-site search via the detected documentation platform
            if let Some(hit) = docs_platforms::detect_and_search_within(
                http::client(lang),
                &domain,
                &query,
                count as usize,
                docs_deadline,
            )
            .await
            {
                platform = Some(hit.platform.clone());
                note = hit.note;
                results = hit.results;
                if !results.is_empty() {
                    engines_used = vec![format!("docs:{}", hit.platform)];
                }
            }
            // 2) site:-scoped search-engine search
            if results.is_empty() {
                let scoped = fanout_search(
                    &format!("site:{domain} {query}"),
                    lang,
                    count,
                    0,
                    None,
                    false,
                )
                .await;
                results = scoped.results;
                engines_used = scoped.engines_used;
                engines_failed = scoped.engines_failed;
                // 3) unscoped fallback
                if results.is_empty() {
                    let fallback = fanout_search(&query, lang, count, 0, None, false).await;
                    results = fallback.results;
                    if engines_used.is_empty() {
                        engines_used = fallback.engines_used;
                    }
                    if engines_failed.is_empty() {
                        engines_failed = fallback.engines_failed;
                    }
                }
            }
        } else {
            let fanout = fanout_search(&query, lang, count, 0, None, false).await;
            results = fanout.results;
            engines_used = fanout.engines_used;
            engines_failed = fanout.engines_failed;
        }
        // Optional neural rerank of the top results with the local cross-encoder.
        #[cfg(feature = "rerank")]
        let rerank_info: Option<RerankModelInfo> = if rerank_on {
            rerank_results(http::client(lang), &query, lang, &mut results, args.rerank).await
        } else {
            None
        };
        #[cfg(not(feature = "rerank"))]
        let rerank_info: Option<RerankModelInfo> = {
            let _ = rerank_on;
            None
        };
        results.truncate(count as usize);

        let out = DocsOutput {
            query: query.clone(),
            lang: lang.to_string(),
            domain: if domain.is_empty() {
                None
            } else {
                Some(domain)
            },
            domain_source: domain_source.to_string(),
            matched_alias,
            platform,
            note,
            elapsed_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            cached: false,
            engines_used,
            engines_failed,
            results: results.into_iter().map(SearchResultModel::from).collect(),
            rerank: rerank_info,
        };
        if !out.results.is_empty() {
            cache_set(&self.cache, &key, &out).await;
        }
        tool_result(&out)
    }

    #[tool(
        name = "hf_search",
        title = "Hugging Face & arXiv search",
        output_schema = rmcp::handler::server::tool::schema_for_output::<HfOutput>(),
        description = "Search the Hugging Face Hub (models, datasets, spaces — official public API, sorted by downloads) and arXiv papers (sorted by submission date). Free, no keys. Use for model/dataset/paper discovery.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn hf_search(
        &self,
        Parameters(args): Parameters<HfArgs>,
    ) -> Result<CallToolResult, McpError> {
        let query = args.query.trim().to_string();
        if query.is_empty() {
            return Err(McpError::invalid_params("query must be non-empty", None));
        }
        let count = args.count.clamp(1, 25);
        let kind = args.kind.as_deref().unwrap_or("all").to_ascii_lowercase();
        let kinds: Vec<String> = match kind.as_str() {
            "all" => vec!["models", "datasets", "spaces", "papers"]
                .into_iter()
                .map(String::from)
                .collect(),
            "models" | "datasets" | "spaces" | "papers" => vec![kind.clone()],
            other => {
                return Err(McpError::invalid_params(
                    format!("unknown kind '{other}': expected models|datasets|spaces|papers|all"),
                    None,
                ))
            }
        };
        let key = TtlCache::make_key(&["hf", &query, &kind, &count.to_string()]);
        if let Some(hit) = cache_get::<HfOutput>(&self.cache, &key).await {
            return tool_result(&hit);
        }
        let started = Instant::now();
        let mut tasks: Vec<(&'static str, EngineFactory)> = Vec::new();
        for hub_kind in ["models", "datasets", "spaces"] {
            if kinds.iter().any(|k| k == hub_kind) {
                let opts = EngineOpts::new("en", count, 0, None).with_kind(hub_kind);
                let q = query.clone();
                tasks.push((
                    hub_kind,
                    Arc::new(move || {
                        let q = q.clone();
                        let opts = opts.clone();
                        Box::pin(
                            async move { huggingface::search(http::client("en"), &q, &opts).await },
                        )
                    }),
                ));
            }
        }
        if kinds.iter().any(|k| k == "papers") {
            let opts = EngineOpts::new("en", count, 0, None);
            let q = query.clone();
            tasks.push((
                "papers",
                Arc::new(move || {
                    let q = q.clone();
                    let opts = opts.clone();
                    Box::pin(
                        async move { arxiv_engine::search(http::client("en"), &q, &opts).await },
                    )
                }),
            ));
        }
        let outcomes = futures::future::join_all(
            tasks
                .into_iter()
                .map(|(n, f)| async move { run_engine(n, &f).await }),
        )
        .await;
        let mut items: Vec<SearchResult> = Vec::new();
        let mut engines_failed: BTreeMap<String, String> = BTreeMap::new();
        for (name, results, err) in outcomes {
            if let Some(err) = err {
                engines_failed.insert(name, err);
            } else if let Some(results) = results {
                items.extend(results);
            }
        }
        let limit = (count as usize) * kinds.len();
        let out = HfOutput {
            query: query.clone(),
            kinds: kinds.clone(),
            elapsed_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            cached: false,
            engines_failed,
            results: items
                .into_iter()
                .take(limit)
                .map(|result| {
                    let kind = if let Some(rest) = result.engine.strip_prefix("hf:") {
                        rest.to_string()
                    } else {
                        "papers".to_string()
                    };
                    HfItem {
                        id: crate::clean::clean_text(&result.title),
                        kind,
                        url: crate::clean::clean_url(&result.url),
                        published: result.published,
                        stats: result.stats.map(|s| crate::clean::clean_text(&s)),
                        summary: crate::clean::clean_text(&result.snippet),
                    }
                })
                .collect(),
        };
        if !out.results.is_empty() {
            cache_set(&self.cache, &key, &out).await;
        }
        tool_result(&out)
    }

    #[tool(
        name = "arxiv",
        title = "arXiv search",
        output_schema = rmcp::handler::server::tool::schema_for_output::<ArxivOutput>(),
        description = "Search arXiv preprints via the official public API (free, no key). Field-scoped queries (all/title/author/abstract/category), arXiv category filters (e.g. 'cs.CL', 'cs.LG', 'stat.ML'), submittedDate ranges (from_date/to_date as YYYY-MM-DD) and relevance/date ordering. Returns authors, categories, PDF links, comments, journal refs and DOIs.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn arxiv(
        &self,
        Parameters(args): Parameters<ArxivArgs>,
    ) -> Result<CallToolResult, McpError> {
        let query = args.query.trim().to_string();
        if query.is_empty() {
            return Err(McpError::invalid_params("query must be non-empty", None));
        }
        let field = args.field.as_deref().unwrap_or("all").to_ascii_lowercase();
        if !matches!(
            field.as_str(),
            "all" | "title" | "author" | "abstract" | "category"
        ) {
            return Err(McpError::invalid_params(
                format!("unknown field '{field}': expected all|title|author|abstract|category"),
                None,
            ));
        }
        let sort = args
            .sort
            .as_deref()
            .unwrap_or("relevance")
            .to_ascii_lowercase();
        if !matches!(sort.as_str(), "relevance" | "date") {
            return Err(McpError::invalid_params(
                format!("unknown sort '{sort}': expected relevance|date"),
                None,
            ));
        }
        let count = args.count.clamp(1, 100);
        let category = args
            .category
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(String::from);
        let from_date = args
            .from_date
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(String::from);
        let to_date = args
            .to_date
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(String::from);
        let search_query = arxiv_engine::build_query(
            &field,
            &query,
            category.as_deref(),
            from_date.as_deref(),
            to_date.as_deref(),
        );
        let key = TtlCache::make_key(&[
            "arxiv",
            &query,
            &field,
            category.as_deref().unwrap_or(""),
            from_date.as_deref().unwrap_or(""),
            to_date.as_deref().unwrap_or(""),
            &sort,
            &count.to_string(),
        ]);
        if let Some(hit) = cache_get::<ArxivOutput>(&self.cache, &key).await {
            return tool_result(&hit);
        }

        let started = Instant::now();
        let q = ArxivQuery {
            field,
            category,
            from_date,
            to_date,
            sort,
        };
        let call = arxiv_engine::search_papers(http::client("en"), &query, &q, count);
        let (papers, total, error) = match tokio::time::timeout(Duration::from_secs(30), call).await
        {
            Ok(Ok((papers, total))) => (papers, total, None),
            Ok(Err(err)) => (Vec::new(), None, Some(err.to_string())),
            Err(_) => (Vec::new(), None, Some("timeout".to_string())),
        };
        let out = ArxivOutput {
            query: query.clone(),
            search_query,
            total_results: total.map(|v| v.min(u32::MAX as u64) as u32),
            elapsed_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            cached: false,
            error: error.clone(),
            results: papers.into_iter().map(ArxivPaperModel::from).collect(),
        };
        if error.is_none() && !out.results.is_empty() {
            cache_set(&self.cache, &key, &out).await;
        }
        tool_result(&out)
    }

    #[tool(
        name = "wayback",
        title = "Wayback Machine",
        output_schema = rmcp::handler::server::tool::schema_for_output::<WaybackOutput>(),
        description = "Internet Archive snapshots for a URL: the closest snapshot (optionally to a given date via as_of=YYYY-MM-DD) and the most recent snapshot list. Use to see how a page looked at an earlier time. Free, no keys.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn wayback(
        &self,
        Parameters(args): Parameters<WaybackArgs>,
    ) -> Result<CallToolResult, McpError> {
        let raw_url = args.url.trim().to_string();
        if raw_url.is_empty() {
            return tool_result(&WaybackOutput {
                url: raw_url,
                as_of: args.as_of,
                closest: None,
                snapshots: Vec::new(),
                error: Some("empty url".to_string()),
            });
        }
        let url = wayback_engine::normalize_input_url(&raw_url);
        let timestamp = args.as_of.as_deref().and_then(wayback_engine::parse_as_of);
        let limit = args.limit.clamp(1, 100);
        let http_client = http::client("en");

        let closest_fut = wayback_engine::closest(http_client, &url, timestamp.as_deref());
        let closest = match tokio::time::timeout(Duration::from_secs(15), closest_fut).await {
            Ok(Ok(value)) => value,
            Ok(Err(err)) => {
                return tool_result(&WaybackOutput {
                    url,
                    as_of: args.as_of,
                    closest: None,
                    snapshots: Vec::new(),
                    error: Some(err.to_string()),
                })
            }
            Err(_) => {
                return tool_result(&WaybackOutput {
                    url,
                    as_of: args.as_of,
                    closest: None,
                    snapshots: Vec::new(),
                    error: Some("timeout".to_string()),
                })
            }
        };
        let snapshots_fut = wayback_engine::snapshots(http_client, &url, limit);
        let (snapshots, error) =
            match tokio::time::timeout(Duration::from_secs(20), snapshots_fut).await {
                Ok(Ok(list)) => (list, None),
                Ok(Err(err)) => (Vec::new(), Some(err.to_string())),
                Err(_) => (Vec::new(), Some("snapshots timeout".to_string())),
            };
        tool_result(&WaybackOutput {
            url,
            as_of: args.as_of,
            closest,
            snapshots,
            error,
        })
    }

    #[tool(
        name = "read_page",
        title = "Read page",
        output_schema = rmcp::handler::server::tool::schema_for_output::<Page>(),
        description = "Fetch a URL and return its main content as clean text/markdown (robots.txt honoured, readability extraction with JSON-LD/meta fallbacks). Resilient fallback chain: direct fetch → optional headless-browser JS render (`browser` build feature; `render: bool` per request) → Wayback Machine snapshot → free Jina Reader; the 'via' field reports direct|browser|wayback|jina. Use after web_search or docs_search to read the most relevant result.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            idempotent_hint = true,
            open_world_hint = true
        )
    )]
    async fn read_page(
        &self,
        Parameters(args): Parameters<ReadPageArgs>,
    ) -> Result<CallToolResult, McpError> {
        let url = args.url.trim().to_string();
        if url.is_empty() {
            return Err(McpError::invalid_params("url must be non-empty", None));
        }
        let max_chars = args.max_chars.clamp(500, 100_000);
        let render_requested = args.render == Some(true);
        let key = TtlCache::make_key(&[
            "page",
            &url,
            &max_chars.to_string(),
            if render_requested { "b1" } else { "b0" },
        ]);
        if let Some(hit) = cache_get::<Page>(&self.cache, &key).await {
            return tool_result(&hit);
        }
        let page = read_page_resilient(&url, max_chars, args.render).await;
        if page.allowed && !page.content.is_empty() {
            cache_set(&self.cache, &key, &page).await;
        }
        tool_result(&page)
    }
}

#[tool_handler(
    name = "mcp-open-fast-websearch",
    instructions = "Open, key-free web search over RU/EN and global sources. No API keys.\n\nChoosing a tool:\n- web_search: general facts, products, current events, people — start here. Fans out to free engines in parallel, fuses results with Reciprocal Rank Fusion, extracts dates and applies freshness filters automatically for time-sensitive queries. Args: count (1-30), offset (pagination), lang (auto|ru|en), freshness (auto|off|day|week|month), sort (relevance|date), thorough: true (wait for all enabled engines, higher recall).\n- news: recent headlines with dates. wiki: encyclopedic topics. arxiv: preprints (field-scoped queries, category filters, from_date/to_date, sort=relevance|date). hf_search: Hugging Face models/datasets/spaces plus arXiv papers.\n- docs_search: framework/library/API questions — resolves the OFFICIAL docs site and searches inside it (native MkDocs/Sphinx/mdBook/MediaWiki/WordPress indexes, llms-full.txt/llms.txt, sitemaps, feeds, bounded crawl, then site: fallback). Pass site when the docs domain is known.\n- telegram_search: public Telegram channels, groups, bots, telegra.ph pages and posts (kind: all|channels|groups|messages|bots|telegraph; offset pagination).\n- wayback: archived versions of a URL (as_of date). read_page: read a result as clean markdown (robots.txt honoured; fallback chain direct → Wayback → Jina Reader); use it after web_search/docs_search to read the most relevant result.\n\nBuild features: with `rerank`, web_search and docs_search accept rerank: true|false (local cross-encoder; omit = FASTSEARCH_RERANK policy, off by default; int4 model, GPU when built with `vulkan`, CPU fallback always). With `browser`, read_page accepts render: true|false (headless Chrome; omit = FASTSEARCH_BROWSER=auto|on|off, auto renders JS-only shells) and docs_search renders up to FASTSEARCH_BROWSER_MAX_RENDERS JS-shell pages per query. Partial failures are reported in engines_failed/sources_failed; the returned results remain usable.\n\nOutput: every tool returns a compact Markdown answer in the text content block (numbered results as [title](url) with domain · date · engine on one line and a short snippet under it) plus the same document as structuredContent for programmatic use. Outputs served from the TTL cache are marked \"cached\"; failed engines/sources are listed after the results."
)]
impl ServerHandler for FastSearchServer {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_sort_prefers_freshness_unless_relevance_is_requested() {
        assert_eq!(effective_sort(None, None, false), "relevance");
        assert_eq!(effective_sort(None, Some("week"), false), "date");
        // Explicit rerank asks for relevance ordering; the freshness filter
        // still applies to the candidates.
        assert_eq!(effective_sort(None, Some("week"), true), "relevance");
        // An explicit sort always wins.
        assert_eq!(effective_sort(Some("date"), None, true), "date");
        assert_eq!(
            effective_sort(Some("relevance"), Some("day"), false),
            "relevance"
        );
        assert_eq!(effective_sort(Some("date"), Some("day"), false), "date");
    }

    #[test]
    fn rerank_switch_honours_request_flag_and_build_feature() {
        std::env::remove_var("FASTSEARCH_RERANK");
        assert!(!rerank_switch(None), "env unset → off");
        assert_eq!(rerank_switch(Some(true)), cfg!(feature = "rerank"));
        assert!(!rerank_switch(Some(false)));
    }

    fn res(title: &str, url: &str, engine: &str) -> SearchResult {
        SearchResult::new(title, url, engine)
    }

    #[test]
    fn rrf_merge_boosts_agreement_and_interleaves_engines() {
        let mut m = RrfMerge::new();
        assert!(m.add_engine(
            vec![
                res("A", "https://a.example/", "bing"),
                res("B", "https://b.example/", "bing"),
                res("C", "https://c.example/", "bing"),
            ],
            5
        ));
        // Engine 2 agrees on B (rank 1) and adds D, E.
        assert!(m.add_engine(
            vec![
                res("B", "https://www.b.example", "brave"),
                res("D", "https://d.example/", "brave"),
                res("E", "https://e.example/", "brave"),
            ],
            5
        ));
        assert_eq!(m.len(), 5, "duplicate URL must not add an entry");
        let merged = m.finish();
        let urls: Vec<&str> = merged.iter().map(|r| r.url.as_str()).collect();
        // B is confirmed by both engines → first; ties (A vs D, C vs E) keep
        // priority-engine order.
        assert_eq!(
            urls,
            vec![
                "https://b.example/",
                "https://a.example/",
                "https://d.example/",
                "https://c.example/",
                "https://e.example/",
            ]
        );
        assert_eq!(
            merged[0].engine, "bing",
            "duplicate keeps the higher-priority entry"
        );
        // A list of only duplicates does not count as a used engine.
        let mut m = RrfMerge::new();
        m.add_engine(vec![res("A", "https://a.example/", "bing")], 5);
        assert!(!m.add_engine(vec![res("A", "https://a.example/", "brave")], 5));
    }

    #[test]
    fn rrf_merge_fills_missing_metadata_from_duplicates() {
        let mut m = RrfMerge::new();
        // Bing's entry has no snippet and no date.
        m.add_engine(vec![res("Guide", "https://example.dev/guide", "bing")], 5);
        let mut other = res("Guide", "https://example.dev/guide/", "brave");
        other.snippet = "A useful guide".to_string();
        other.published = Some("2026-12-01".to_string());
        other.source = Some("Example".to_string());
        m.add_engine(vec![other], 5);
        let merged = m.finish();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].snippet, "A useful guide");
        assert_eq!(merged[0].published.as_deref(), Some("2026-12-01"));
        assert_eq!(merged[0].source.as_deref(), Some("Example"));
        assert_eq!(merged[0].engine, "bing");
    }

    #[test]
    fn thorough_mode_never_stops_the_fanout_early() {
        assert!(should_stop_early(10, 10, false));
        assert!(!should_stop_early(9, 10, false));
        assert!(!should_stop_early(10, 10, true));
        assert!(!should_stop_early(100, 10, true));
    }

    #[test]
    fn rrf_merge_stops_at_target() {
        let mut m = RrfMerge::new();
        let list: Vec<SearchResult> = (0..10)
            .map(|i| res(&format!("T{i}"), &format!("https://e{i}.example/"), "bing"))
            .collect();
        m.add_engine(list, 3);
        assert_eq!(m.len(), 3);
    }

    #[tokio::test]
    async fn run_engine_retries_429_then_succeeds() {
        use crate::types::EngineError;
        use std::sync::atomic::{AtomicU32, Ordering};
        let calls = Arc::new(AtomicU32::new(0));
        let calls_in_factory = calls.clone();
        let factory: EngineFactory = Arc::new(move || {
            let calls = calls_in_factory.clone();
            Box::pin(async move {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Err(EngineError::http("test_retry", 429)
                        .with_retry_after(Some(Duration::from_millis(20))))
                } else {
                    Ok(vec![res("ok", "https://example.org/", "test_retry")])
                }
            })
        });
        let (name, results, err) = run_engine("test_retry", &factory).await;
        assert_eq!(name, "test_retry");
        assert!(err.is_none(), "unexpected error: {err:?}");
        assert_eq!(results.map(|r| r.len()), Some(1));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "engine must be retried exactly once"
        );
    }

    #[test]
    fn tool_result_carries_markdown_text_and_structured_json() {
        let out = SearchOutput {
            query: "rust async".to_string(),
            lang: "en".to_string(),
            elapsed_ms: 1200,
            cached: false,
            freshness_applied: None,
            sort: "relevance".to_string(),
            engines_used: vec!["brave".to_string()],
            engines_failed: BTreeMap::new(),
            results: vec![SearchResultModel {
                title: "Tokio".to_string(),
                url: "https://tokio.rs/".to_string(),
                snippet: "An asynchronous runtime.".to_string(),
                engine: "brave".to_string(),
                published: None,
                source: None,
                stats: None,
            }],
            rerank: None,
        };
        let result = tool_result(&out).expect("tool result");
        let structured = result
            .structured_content
            .clone()
            .expect("structuredContent");
        assert_eq!(structured["query"], "rust async");
        assert_eq!(structured["results"][0]["url"], "https://tokio.rs/");
        assert_eq!(result.content.len(), 1);
        let text = result.content[0]
            .as_text()
            .map(|t| t.text.clone())
            .unwrap_or_default();
        assert!(
            text.starts_with("**web_search** «rust async» — 1 results · 1.2 s"),
            "{text}"
        );
        assert!(text.contains("1. [Tokio](https://tokio.rs/)"), "{text}");

        // Legacy text-block mode: FASTSEARCH_OUTPUT=json returns the raw JSON.
        std::env::set_var("FASTSEARCH_OUTPUT", "json");
        let json_result = tool_result(&out).expect("json tool result");
        let json_text = json_result.content[0]
            .as_text()
            .map(|t| t.text.clone())
            .unwrap_or_default();
        let parsed: Value = serde_json::from_str(&json_text).expect("json text block");
        assert_eq!(parsed["query"], "rust async");
        std::env::remove_var("FASTSEARCH_OUTPUT");
    }

    #[tokio::test]
    async fn run_engine_does_not_retry_non_retryable_403() {
        use crate::types::EngineError;
        use std::sync::atomic::{AtomicU32, Ordering};
        let calls = Arc::new(AtomicU32::new(0));
        let calls_in_factory = calls.clone();
        let factory: EngineFactory = Arc::new(move || {
            let calls = calls_in_factory.clone();
            Box::pin(async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Err(EngineError::http("test_no_retry", 403))
            })
        });
        let (_, results, err) = run_engine("test_no_retry", &factory).await;
        assert!(results.is_none());
        assert!(err.is_some());
        assert_eq!(calls.load(Ordering::SeqCst), 1, "403 must not be retried");
    }
}
