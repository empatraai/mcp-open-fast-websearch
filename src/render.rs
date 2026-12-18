//! Chat-facing rendering of tool results.
//!
//! Every tool answers with a [`CallToolResult`] that carries two views of the
//! same answer:
//!
//! * `structuredContent` — the typed JSON document that matches the tool's
//!   `outputSchema`: for programmatic callers, PTC mode and schema validation;
//! * one `text` content block — a compact Markdown rendering of that document,
//!   which is what the model reads and the chat UI shows to the user.
//!
//! Markdown is meaningfully smaller than the JSON for the same results (no
//! repeated keys or quoting), puts the clickable link on the title instead of
//! a bare `url` field, and keeps each result's metadata on one scannable line.
//! `FASTSEARCH_OUTPUT=json` switches the text block back to the raw JSON
//! document for clients that parse it.

use std::collections::BTreeMap;

use crate::engines::Snapshot;
use crate::extract::Page;
use crate::server::{
    ArxivOutput, DocsOutput, HfOutput, NewsOutput, RerankModelInfo, SearchOutput,
    SearchResultModel, TelegramOutput, WaybackOutput, WikiOutput,
};

/// Format of the `text` content block returned to the MCP client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextFormat {
    /// Compact Markdown (default): readable in chat, cheap in tokens.
    Markdown,
    /// Raw JSON of the structured result (legacy text-block behaviour).
    Json,
}

/// Text-block format from `FASTSEARCH_OUTPUT` (`markdown` default, `json`).
pub fn text_format() -> TextFormat {
    match std::env::var("FASTSEARCH_OUTPUT") {
        Ok(value) if value.trim().eq_ignore_ascii_case("json") => TextFormat::Json,
        _ => TextFormat::Markdown,
    }
}

/// Markdown view of a tool output (the text content block).
pub trait ChatRender {
    fn to_markdown(&self) -> String;
}

// ---------------------------------------------------------------------------
// Small formatting helpers
// ---------------------------------------------------------------------------

/// Collapse whitespace and clip to `max` characters, adding an ellipsis.
fn clip(text: &str, max: usize) -> String {
    let squeezed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if squeezed.chars().count() <= max {
        return squeezed;
    }
    let cut: String = squeezed.chars().take(max.saturating_sub(1)).collect();
    format!("{}…", cut.trim_end())
}

/// Escape characters that would break a Markdown link label.
fn escape_label(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for ch in text.chars() {
        if matches!(ch, '[' | ']' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Safe Markdown link destination: percent-encode characters that would end or
/// split the destination (spaces, unbalanced parentheses).
fn link_destination(url: &str) -> String {
    url.trim()
        .replace(' ', "%20")
        .replace('(', "%28")
        .replace(')', "%29")
}

/// `[title](url)` with a clipped, escaped label and a safe destination.
fn md_link(title: &str, url: &str) -> String {
    let label = clip(title, 180);
    let label = if label.is_empty() {
        clip(url, 100)
    } else {
        label
    };
    format!("[{}]({})", escape_label(&label), link_destination(url))
}

fn domain_of(url: &str) -> String {
    url::Url::parse(url.trim())
        .ok()
        .and_then(|u| {
            u.host_str()
                .map(|h| h.trim_start_matches("www.").to_ascii_lowercase())
        })
        .unwrap_or_default()
}

/// Human duration: `842 ms` under a second, `2.4 s` above it.
fn secs(ms: u32) -> String {
    if ms < 1000 {
        format!("{ms} ms")
    } else {
        format!("{:.1} s", ms as f64 / 1000.0)
    }
}

fn meta_line(parts: &[String]) -> String {
    parts
        .iter()
        .filter(|p| !p.trim().is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" · ")
}

/// First line: `**tool** «query» — N results · 2.4 s`.
fn header(tool: &str, query: &str, tail: &str) -> String {
    let mut line = format!("**{tool}** «{}»", clip(query, 160));
    if !tail.is_empty() {
        line.push_str(" — ");
        line.push_str(tail);
    }
    line
}

fn rerank_bit(rerank: &Option<RerankModelInfo>) -> Option<String> {
    let info = rerank.as_ref()?;
    Some(format!(
        "rerank: {} ({} scored, {})",
        info.model,
        info.scored,
        secs(info.ms)
    ))
}

/// Trailing line for partial failures: `Engines failed: ddg (HTTP 202); ...`.
fn failed_line(label: &str, failed: &BTreeMap<String, String>) -> Option<String> {
    if failed.is_empty() {
        return None;
    }
    let items = failed
        .iter()
        .map(|(engine, reason)| {
            // Engine errors already carry their name ("ddg: HTTP 202 ...").
            let prefix = format!("{engine}: ");
            let reason = reason.trim().strip_prefix(&prefix).unwrap_or(reason.trim());
            format!("{engine}: {reason}")
        })
        .collect::<Vec<_>>()
        .join("; ");
    Some(format!("{label}: {items}"))
}

/// One numbered search result; the snippet is an indented continuation line.
fn result_item(index: usize, result: &SearchResultModel) -> String {
    let mut bits: Vec<String> = Vec::new();
    let domain = domain_of(&result.url);
    if !domain.is_empty() {
        bits.push(domain);
    }
    if let Some(source) = result
        .source
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if !source.eq_ignore_ascii_case(bits.first().map(String::as_str).unwrap_or("")) {
            bits.push(source.to_string());
        }
    }
    if let Some(date) = result
        .published
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        bits.push(date.to_string());
    }
    if !result.engine.trim().is_empty() {
        bits.push(result.engine.trim().to_string());
    }
    if let Some(stats) = result
        .stats
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        bits.push(stats.to_string());
    }
    let mut out = format!("{}. {}", index + 1, md_link(&result.title, &result.url));
    if !bits.is_empty() {
        out.push_str(" — ");
        out.push_str(&bits.join(" · "));
    }
    let snippet = clip(&result.snippet, 240);
    if !snippet.is_empty() {
        out.push_str("\n   ");
        out.push_str(&snippet);
    }
    out
}

fn items_block(out: &mut String, results: &[SearchResultModel]) {
    for (index, result) in results.iter().enumerate() {
        out.push_str("\n\n");
        out.push_str(&result_item(index, result));
    }
}

/// `16670150` → `16.7M`, `1100` → `1.1k`.
fn compact_number(raw: &str) -> String {
    let Ok(value) = raw.trim().parse::<u64>() else {
        return raw.trim().to_string();
    };
    if value >= 1_000_000_000 {
        format!("{:.1}B", value as f64 / 1e9)
    } else if value >= 1_000_000 {
        format!("{:.1}M", value as f64 / 1e6)
    } else if value >= 1_000 {
        format!("{:.1}k", value as f64 / 1e3)
    } else {
        value.to_string()
    }
}

/// `downloads: 16670150, likes: 1100, pipeline: text-generation` →
/// `16.7M downloads · 1.1k likes · text-generation`.
fn hf_stats(stats: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    for piece in stats.split(',') {
        let Some((key, value)) = piece.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        match key {
            "downloads" => parts.push(format!("{} downloads", compact_number(value))),
            "likes" => parts.push(format!("{} likes", compact_number(value))),
            "pipeline" => parts.push(value.to_string()),
            other => parts.push(format!("{other}: {value}")),
        }
    }
    parts.join(" · ")
}

/// `20261218020454` → `2026-12-18 02:04:54` (unparseable input is kept).
fn wayback_time(timestamp: &str) -> String {
    let t = timestamp.trim();
    if t.len() >= 14 && t.bytes().all(|b| b.is_ascii_digit()) {
        format!(
            "{}-{}-{} {}:{}:{}",
            &t[0..4],
            &t[4..6],
            &t[6..8],
            &t[8..10],
            &t[10..12],
            &t[12..14]
        )
    } else {
        t.to_string()
    }
}

// ---------------------------------------------------------------------------
// Per-tool renderers
// ---------------------------------------------------------------------------

impl ChatRender for SearchOutput {
    fn to_markdown(&self) -> String {
        let count = self.results.len();
        let tail = if count == 0 {
            format!("no results · {}", secs(self.elapsed_ms))
        } else {
            format!("{count} results · {}", secs(self.elapsed_ms))
        };
        let mut out = header("web_search", &self.query, &tail);
        let mut bits: Vec<String> = Vec::new();
        if !self.lang.is_empty() {
            bits.push(format!("lang: {}", self.lang));
        }
        if let Some(freshness) = &self.freshness_applied {
            bits.push(format!("freshness: {freshness}"));
        }
        if !self.sort.is_empty() && self.sort != "relevance" {
            bits.push(format!("sort: {}", self.sort));
        }
        if !self.engines_used.is_empty() {
            bits.push(format!("engines: {}", self.engines_used.join(", ")));
        }
        if let Some(bit) = rerank_bit(&self.rerank) {
            bits.push(bit);
        }
        if self.cached {
            bits.push("cached".to_string());
        }
        out.push('\n');
        out.push_str(&meta_line(&bits));
        if count == 0 {
            out.push_str("\n\nNo results.");
        }
        items_block(&mut out, &self.results);
        if let Some(line) = failed_line("Engines failed", &self.engines_failed) {
            out.push_str("\n\n");
            out.push_str(&line);
        }
        out
    }
}

impl ChatRender for NewsOutput {
    fn to_markdown(&self) -> String {
        let count = self.results.len();
        let tail = if count == 0 {
            format!("no items · {}", secs(self.elapsed_ms))
        } else {
            format!("{count} items · {}", secs(self.elapsed_ms))
        };
        let mut out = header("news", &self.query, &tail);
        let mut bits: Vec<String> = Vec::new();
        if !self.lang.is_empty() {
            bits.push(format!("lang: {}", self.lang));
        }
        if let Some(engine) = self.engine.as_deref().filter(|e| !e.is_empty()) {
            bits.push(format!("source: {engine}"));
        }
        if self.cached {
            bits.push("cached".to_string());
        }
        out.push('\n');
        out.push_str(&meta_line(&bits));
        if let Some(error) = self.error.as_deref().filter(|e| !e.is_empty()) {
            out.push_str("\n\nError: ");
            out.push_str(error);
        }
        if count == 0 && self.error.is_none() {
            out.push_str("\n\nNo news items.");
        }
        items_block(&mut out, &self.results);
        out
    }
}

impl ChatRender for WikiOutput {
    fn to_markdown(&self) -> String {
        let count = self.results.len();
        let tail = if count == 0 {
            format!("no articles · {}", secs(self.elapsed_ms))
        } else {
            format!("{count} results · {}", secs(self.elapsed_ms))
        };
        let mut out = header("wiki", &self.query, &tail);
        let mut bits: Vec<String> = Vec::new();
        if !self.lang.is_empty() {
            bits.push(format!("lang: {}", self.lang));
        }
        if self.cached {
            bits.push("cached".to_string());
        }
        out.push('\n');
        out.push_str(&meta_line(&bits));
        if let Some(error) = self.error.as_deref().filter(|e| !e.is_empty()) {
            out.push_str("\n\nError: ");
            out.push_str(error);
        }
        if count == 0 && self.error.is_none() {
            out.push_str("\n\nNo articles.");
        }
        items_block(&mut out, &self.results);
        out
    }
}

impl ChatRender for DocsOutput {
    fn to_markdown(&self) -> String {
        let count = self.results.len();
        let tail = if count == 0 {
            format!("no results · {}", secs(self.elapsed_ms))
        } else {
            format!("{count} results · {}", secs(self.elapsed_ms))
        };
        let mut out = header("docs_search", &self.query, &tail);
        let mut bits: Vec<String> = Vec::new();
        if !self.lang.is_empty() {
            bits.push(format!("lang: {}", self.lang));
        }
        match self.domain.as_deref().filter(|d| !d.is_empty()) {
            Some(domain) => {
                let source = self.domain_source.trim();
                if source.is_empty() || source == "none" {
                    bits.push(format!("domain: {domain}"));
                } else {
                    bits.push(format!("domain: {domain} ({source})"));
                }
            }
            None => bits.push("domain: none".to_string()),
        }
        if let Some(platform) = self.platform.as_deref().filter(|p| !p.is_empty()) {
            bits.push(format!("platform: {platform}"));
        }
        if let Some(bit) = rerank_bit(&self.rerank) {
            bits.push(bit);
        }
        if self.cached {
            bits.push("cached".to_string());
        }
        out.push('\n');
        out.push_str(&meta_line(&bits));
        if let Some(note) = self.note.as_deref().filter(|n| !n.is_empty()) {
            out.push('\n');
            out.push_str(note);
        }
        if count == 0 {
            out.push_str("\n\nNo documentation pages matched.");
        }
        items_block(&mut out, &self.results);
        if let Some(line) = failed_line("Sources failed", &self.engines_failed) {
            out.push_str("\n\n");
            out.push_str(&line);
        }
        out
    }
}

impl ChatRender for HfOutput {
    fn to_markdown(&self) -> String {
        let count = self.results.len();
        let tail = if count == 0 {
            format!("no results · {}", secs(self.elapsed_ms))
        } else {
            format!("{count} results · {}", secs(self.elapsed_ms))
        };
        let mut out = header("hf_search", &self.query, &tail);
        let mut bits: Vec<String> = Vec::new();
        if !self.kinds.is_empty() {
            bits.push(format!("kinds: {}", self.kinds.join(", ")));
        }
        if self.cached {
            bits.push("cached".to_string());
        }
        out.push('\n');
        out.push_str(&meta_line(&bits));
        if count == 0 {
            out.push_str("\n\nNo matching models, datasets or spaces.");
        }
        for (index, item) in self.results.iter().enumerate() {
            out.push_str("\n\n");
            out.push_str(&format!("{}. {}", index + 1, md_link(&item.id, &item.url)));
            let mut item_bits: Vec<String> = Vec::new();
            if !item.kind.is_empty() {
                item_bits.push(item.kind.clone());
            }
            if let Some(stats) = item.stats.as_deref().filter(|s| !s.is_empty()) {
                let rendered = hf_stats(stats);
                if !rendered.is_empty() {
                    item_bits.push(rendered);
                }
            }
            if let Some(date) = item.published.as_deref().filter(|d| !d.is_empty()) {
                item_bits.push(date.to_string());
            }
            if !item_bits.is_empty() {
                out.push_str(" — ");
                out.push_str(&item_bits.join(" · "));
            }
            let summary = clip(&item.summary, 240);
            if !summary.is_empty() {
                out.push_str("\n   ");
                out.push_str(&summary);
            }
        }
        if let Some(line) = failed_line("Sources failed", &self.engines_failed) {
            out.push_str("\n\n");
            out.push_str(&line);
        }
        out
    }
}

impl ChatRender for ArxivOutput {
    fn to_markdown(&self) -> String {
        let count = self.results.len();
        let matches = match self.total_results {
            Some(total) => format!(" of {total} matches"),
            None => String::new(),
        };
        let tail = if count == 0 {
            format!("no papers{matches} · {}", secs(self.elapsed_ms))
        } else {
            format!("{count} papers{matches} · {}", secs(self.elapsed_ms))
        };
        let mut out = header("arxiv", &self.query, &tail);
        let mut bits: Vec<String> = Vec::new();
        if !self.search_query.is_empty() {
            bits.push(format!("query: {}", clip(&self.search_query, 240)));
        }
        if self.cached {
            bits.push("cached".to_string());
        }
        out.push('\n');
        out.push_str(&meta_line(&bits));
        if let Some(error) = self.error.as_deref().filter(|e| !e.is_empty()) {
            out.push_str("\n\nError: ");
            out.push_str(error);
        }
        if count == 0 && self.error.is_none() {
            out.push_str("\n\nNo papers matched.");
        }
        for (index, paper) in self.results.iter().enumerate() {
            out.push_str("\n\n");
            let mut line = format!("{}. {}", index + 1, md_link(&paper.title, &paper.abs_url));
            if let Some(pdf) = paper.pdf_url.as_deref().filter(|p| !p.is_empty()) {
                line.push_str(" · [PDF](");
                line.push_str(&link_destination(pdf));
                line.push(')');
            }
            out.push_str(&line);
            let mut meta: Vec<String> = Vec::new();
            if !paper.authors.is_empty() {
                let shown: Vec<&str> = paper.authors.iter().take(4).map(String::as_str).collect();
                let mut authors = shown.join(", ");
                if paper.authors.len() > 4 {
                    authors.push_str(&format!(" +{}", paper.authors.len() - 4));
                }
                meta.push(authors);
            }
            if let Some(date) = paper.published.as_deref().filter(|d| !d.is_empty()) {
                meta.push(date.to_string());
            }
            if !paper.categories.is_empty() {
                meta.push(paper.categories.join(", "));
            } else if let Some(cat) = paper.primary_category.as_deref() {
                meta.push(cat.to_string());
            }
            if let Some(comment) = paper.comment.as_deref().filter(|c| !c.is_empty()) {
                meta.push(clip(comment, 80));
            }
            if !meta.is_empty() {
                out.push_str("\n   ");
                out.push_str(&meta.join(" · "));
            }
            let summary = clip(&paper.summary, 320);
            if !summary.is_empty() {
                out.push_str("\n   ");
                out.push_str(&summary);
            }
        }
        out
    }
}

fn snapshot_items(snapshots: &[Snapshot]) -> Vec<&Snapshot> {
    let mut list: Vec<&Snapshot> = snapshots.iter().collect();
    // Newest first regardless of the order the CDX API returned.
    list.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
    list
}

impl ChatRender for WaybackOutput {
    fn to_markdown(&self) -> String {
        let tail = if self.snapshots.is_empty() {
            "no snapshots".to_string()
        } else {
            format!("{} snapshots", self.snapshots.len())
        };
        let mut out = format!("**wayback** {} — {tail}", self.url);
        if let Some(as_of) = self.as_of.as_deref().filter(|a| !a.is_empty()) {
            out.push_str(&format!("\nas_of: {as_of}"));
        }
        if let Some(error) = self.error.as_deref().filter(|e| !e.is_empty()) {
            out.push_str("\n\nError: ");
            out.push_str(error);
        }
        if let Some(closest) = &self.closest {
            out.push_str("\n\nClosest: ");
            out.push_str(&format!(
                "[{}]({})",
                wayback_time(&closest.timestamp),
                link_destination(&closest.url)
            ));
        }
        let ordered = snapshot_items(&self.snapshots);
        if !ordered.is_empty() {
            out.push_str("\n\n");
            let lines: Vec<String> = ordered
                .iter()
                .map(|snapshot| {
                    format!(
                        "- [{}]({})",
                        wayback_time(&snapshot.timestamp),
                        link_destination(&snapshot.url)
                    )
                })
                .collect();
            out.push_str(&lines.join("\n"));
        }
        out
    }
}

impl ChatRender for TelegramOutput {
    fn to_markdown(&self) -> String {
        let count = self.results.len();
        let tail = if count == 0 {
            format!("no results · {}", secs(self.elapsed_ms))
        } else {
            format!("{count} results · {}", secs(self.elapsed_ms))
        };
        let mut out = header("telegram_search", &self.query, &tail);
        let mut bits: Vec<String> = Vec::new();
        if !self.kind.is_empty() {
            bits.push(format!("kind: {}", self.kind));
        }
        if !self.sources_used.is_empty() {
            bits.push(format!("sources: {}", self.sources_used.join(", ")));
        }
        if self.cached {
            bits.push("cached".to_string());
        }
        out.push('\n');
        out.push_str(&meta_line(&bits));
        if count == 0 {
            out.push_str("\n\nNo Telegram results.");
        }
        items_block(&mut out, &self.results);
        if let Some(line) = failed_line("Sources failed", &self.sources_failed) {
            out.push_str("\n\n");
            out.push_str(&line);
        }
        out
    }
}

impl ChatRender for Page {
    fn to_markdown(&self) -> String {
        let mut out = String::new();
        let title = self.title.trim();
        if !title.is_empty() {
            out.push_str("# ");
            out.push_str(title);
            out.push_str("\n\n");
        }
        out.push_str(&self.url);
        let mut bits: Vec<String> = Vec::new();
        if !self.via.is_empty() {
            bits.push(format!("via: {}", self.via));
        }
        if !self.content_type.is_empty() {
            bits.push(self.content_type.clone());
        }
        let chars = self.content.chars().count();
        if chars > 0 {
            bits.push(format!(
                "{chars} chars{}",
                if self.truncated { " (truncated)" } else { "" }
            ));
        }
        if self.snapshot_url.as_deref().is_some_and(|s| !s.is_empty()) && self.via == "wayback" {
            if let Some(snapshot) = &self.snapshot_url {
                bits.push(format!("snapshot: {snapshot}"));
            }
        }
        if !bits.is_empty() {
            out.push_str(" · ");
            out.push_str(&bits.join(" · "));
        }
        if let Some(error) = self.error.as_deref().filter(|e| !e.is_empty()) {
            out.push_str("\n\nError: ");
            out.push_str(error);
            if !self.allowed {
                out.push_str(" (blocked by robots.txt)");
            }
            return out;
        }
        if self.content.trim().is_empty() {
            out.push_str("\n\nNo readable content.");
            return out;
        }
        out.push_str("\n\n");
        out.push_str(self.content.trim());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::{ArxivPaperModel, HfItem, RerankModelInfo, SearchResultModel};

    fn sample_result(title: &str, url: &str) -> SearchResultModel {
        SearchResultModel {
            title: title.to_string(),
            url: url.to_string(),
            snippet: "A useful snippet with enough words to describe the page.".to_string(),
            engine: "brave".to_string(),
            published: Some("2026-12-17".to_string()),
            source: None,
            stats: None,
        }
    }

    fn sample_search() -> SearchOutput {
        SearchOutput {
            query: "rust async runtime".to_string(),
            lang: "en".to_string(),
            elapsed_ms: 2410,
            cached: false,
            freshness_applied: Some("month".to_string()),
            sort: "date".to_string(),
            engines_used: vec!["brave".to_string()],
            engines_failed: BTreeMap::new(),
            results: vec![
                sample_result(
                    "The Async Ecosystem - Asynchronous Programming in Rust",
                    "https://rust-lang.github.io/async-book/08_ecosystem/00_chapter.html",
                ),
                sample_result(
                    "Rust (programming language)",
                    "https://en.wikipedia.org/wiki/Rust_(programming_language)",
                ),
            ],
            rerank: Some(RerankModelInfo {
                model: "ru-reranker-edge-150m".to_string(),
                scored: 2,
                ms: 310,
            }),
        }
    }

    #[test]
    fn search_markdown_is_scannable_and_links_are_safe() {
        let md = sample_search().to_markdown();
        assert!(md.starts_with("**web_search** «rust async runtime» — 2 results · 2.4 s"));
        assert!(md.contains("lang: en · freshness: month · sort: date · engines: brave"));
        assert!(md.contains("rerank: ru-reranker-edge-150m (2 scored, 310 ms)"));
        assert!(md.contains(
            "1. [The Async Ecosystem - Asynchronous Programming in Rust](https://rust-lang.github.io/async-book/08_ecosystem/00_chapter.html) — rust-lang.github.io · 2026-12-17 · brave"
        ));
        // Wikipedia-style parentheses in the URL must not break the link.
        assert!(md.contains("https://en.wikipedia.org/wiki/Rust_%28programming_language%29"));
        assert!(md.contains("\n   A useful snippet"));
        // No raw JSON braces in the chat text.
        assert!(!md.contains("{\""));
    }

    #[test]
    fn search_markdown_reports_empty_and_failed_engines() {
        let mut out = sample_search();
        out.results.clear();
        out.engines_used.clear();
        out.engines_failed.insert(
            "ddg".to_string(),
            "anomaly challenge (HTTP 202)".to_string(),
        );
        let md = out.to_markdown();
        assert!(md.contains("no results · 2.4 s"));
        assert!(md.contains("No results."));
        assert!(md.contains("Engines failed: ddg: anomaly challenge (HTTP 202)"));
        // A reason that already carries the engine prefix is not doubled.
        let mut dup = sample_search();
        dup.results.clear();
        dup.engines_failed.insert(
            "bing".to_string(),
            "bing: empty SERP (no result cards; possible soft block)".to_string(),
        );
        assert!(dup
            .to_markdown()
            .contains("Engines failed: bing: empty SERP (no result cards; possible soft block)"));
        assert!(!dup.to_markdown().contains("bing: bing:"));
    }

    #[test]
    fn news_and_wiki_render_source_dates_and_errors() {
        let news = NewsOutput {
            query: "искусственный интеллект".to_string(),
            lang: "ru".to_string(),
            elapsed_ms: 1262,
            cached: false,
            engine: Some("gnews".to_string()),
            error: None,
            results: vec![SearchResultModel {
                title: "Заголовок".to_string(),
                url: "https://news.google.com/rss/articles/abc".to_string(),
                snippet: "Описание новости".to_string(),
                engine: "gnews".to_string(),
                published: Some("2026-12-18".to_string()),
                source: Some("Хабр".to_string()),
                stats: None,
            }],
        };
        let md = news.to_markdown();
        assert!(md.contains("1. [Заголовок](https://news.google.com/rss/articles/abc) — news.google.com · Хабр · 2026-12-18 · gnews"));
        assert!(md.contains("source: gnews"));

        let wiki = WikiOutput {
            query: "Rust".to_string(),
            lang: "en".to_string(),
            elapsed_ms: 899,
            cached: true,
            error: Some("timeout".to_string()),
            results: Vec::new(),
        };
        let md = wiki.to_markdown();
        assert!(md.contains("Error: timeout"));
        assert!(md.contains("cached"));
    }

    #[test]
    fn docs_markdown_shows_domain_platform_and_note() {
        let docs = DocsOutput {
            query: "tokio select macro".to_string(),
            lang: "en".to_string(),
            domain: Some("tokio.rs".to_string()),
            domain_source: "registry".to_string(),
            matched_alias: Some("tokio".to_string()),
            platform: Some("crawl".to_string()),
            note: Some("10 pages crawled from the homepage (depth 2)".to_string()),
            elapsed_ms: 12905,
            cached: false,
            engines_used: vec!["docs:crawl".to_string()],
            engines_failed: BTreeMap::new(),
            results: vec![sample_result(
                "Select | Tokio",
                "https://tokio.rs/tokio/tutorial/select",
            )],
            rerank: None,
        };
        let md = docs.to_markdown();
        assert!(md.contains("**docs_search** «tokio select macro» — 1 results · 12.9 s"));
        assert!(md.contains("domain: tokio.rs (registry) · platform: crawl"));
        assert!(md.contains("10 pages crawled from the homepage (depth 2)"));
        assert!(md.contains("1. [Select | Tokio](https://tokio.rs/tokio/tutorial/select) — tokio.rs · 2026-12-17 · brave"));
    }

    #[test]
    fn hf_markdown_compacts_stats_and_keeps_kind() {
        let hf = HfOutput {
            query: "qwen3".to_string(),
            kinds: vec!["models".to_string()],
            elapsed_ms: 736,
            cached: false,
            engines_failed: BTreeMap::new(),
            results: vec![HfItem {
                id: "Qwen/Qwen3-4B-Instruct-2507".to_string(),
                kind: "models".to_string(),
                url: "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507".to_string(),
                published: Some("2025-08-05".to_string()),
                stats: Some(
                    "downloads: 16670150, likes: 1100, pipeline: text-generation".to_string(),
                ),
                summary: "A small model.".to_string(),
            }],
        };
        let md = hf.to_markdown();
        assert!(md.contains("1. [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) — models · 16.7M downloads · 1.1k likes · text-generation · 2025-08-05"));
        assert!(md.contains("kinds: models"));
        assert!(md.contains("A small model."));
    }

    #[test]
    fn arxiv_markdown_has_pdf_link_authors_categories_and_abstract() {
        let arxiv = ArxivOutput {
            query: "rag reranking".to_string(),
            search_query: "all:rag AND all:reranking AND cat:cs.IR".to_string(),
            total_results: Some(41),
            elapsed_ms: 1169,
            cached: false,
            error: None,
            results: vec![ArxivPaperModel {
                arxiv_id: "2612.28510".to_string(),
                title: "QMMR: Quantum-Inspired Redundancy Control".to_string(),
                authors: vec!["A One".to_string(), "B Two".to_string()],
                published: Some("2026-12-17".to_string()),
                updated: Some("2026-12-17".to_string()),
                primary_category: Some("cs.IR".to_string()),
                categories: vec!["cs.IR".to_string(), "cs.CL".to_string()],
                abs_url: "https://arxiv.org/abs/2612.28510v1".to_string(),
                pdf_url: Some("https://arxiv.org/pdf/2612.28510v1".to_string()),
                comment: Some("EACL 2027".to_string()),
                journal_ref: None,
                doi: None,
                summary: "An abstract about retrieval.".to_string(),
            }],
        };
        let md = arxiv.to_markdown();
        assert!(md.contains("**arxiv** «rag reranking» — 1 papers of 41 matches · 1.2 s"));
        assert!(md.contains("query: all:rag AND all:reranking AND cat:cs.IR"));
        assert!(md.contains("1. [QMMR: Quantum-Inspired Redundancy Control](https://arxiv.org/abs/2612.28510v1) · [PDF](https://arxiv.org/pdf/2612.28510v1)"));
        assert!(md.contains("A One, B Two · 2026-12-17 · cs.IR, cs.CL · EACL 2027"));
        assert!(md.contains("An abstract about retrieval."));
    }

    #[test]
    fn wayback_markdown_formats_timestamps_and_sorts_newest_first() {
        let wayback = WaybackOutput {
            url: "https://example.com".to_string(),
            as_of: Some("2026-12-01".to_string()),
            closest: Some(Snapshot {
                timestamp: "20261218020454".to_string(),
                url: "http://web.archive.org/web/20261218020454/https://example.com/".to_string(),
            }),
            snapshots: vec![
                Snapshot {
                    timestamp: "20020120142510".to_string(),
                    url: "https://web.archive.org/web/20020120142510/https://example.com"
                        .to_string(),
                },
                Snapshot {
                    timestamp: "20261218020454".to_string(),
                    url: "http://web.archive.org/web/20261218020454/https://example.com/"
                        .to_string(),
                },
            ],
            error: None,
        };
        let md = wayback.to_markdown();
        assert!(md.contains("**wayback** https://example.com — 2 snapshots"));
        assert!(md.contains("as_of: 2026-12-01"));
        assert!(md.contains("Closest: [2026-12-18 02:04:54](http://web.archive.org/web/20261218020454/https://example.com/)"));
        let newer = md.find("2026-12-18 02:04:54").unwrap();
        let older = md.find("2002-01-20 14:25:10").unwrap();
        assert!(newer < older, "newest snapshot must come first:\n{md}");
    }

    #[test]
    fn telegram_and_page_markdown() {
        let tg = TelegramOutput {
            query: "нейросети".to_string(),
            kind: "channels".to_string(),
            elapsed_ms: 1588,
            cached: false,
            sources_used: vec!["lyzem".to_string()],
            sources_failed: BTreeMap::new(),
            results: vec![SearchResultModel {
                title: "DeepFake Нейросети".to_string(),
                url: "https://t.me/deepfaker".to_string(),
                snippet: "Канал про нейросети".to_string(),
                engine: "telegram:lyzem".to_string(),
                published: None,
                source: None,
                stats: Some("channel".to_string()),
            }],
        };
        let md = tg.to_markdown();
        assert!(md.contains("kind: channels · sources: lyzem"));
        assert!(md.contains(
            "1. [DeepFake Нейросети](https://t.me/deepfaker) — t.me · telegram:lyzem · channel"
        ));

        let page = Page {
            url: "https://example.org/doc".to_string(),
            allowed: true,
            title: "Doc title".to_string(),
            content: "First paragraph of the page.".to_string(),
            content_type: "text/html".to_string(),
            truncated: false,
            error: None,
            via: "direct".to_string(),
            snapshot_url: None,
        };
        let md = page.to_markdown();
        assert!(md.starts_with("# Doc title\n\nhttps://example.org/doc · via: direct · text/html · 28 chars\n\nFirst paragraph"));

        let blocked = Page {
            url: "https://example.org/private".to_string(),
            allowed: false,
            error: Some("disallowed by robots.txt".to_string()),
            via: "none".to_string(),
            ..Default::default()
        };
        let md = blocked.to_markdown();
        assert!(md.contains("Error: disallowed by robots.txt (blocked by robots.txt)"));
    }
}
