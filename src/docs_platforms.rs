//! Typical documentation-platform detection + native in-site search.
//!
//! Instead of only pointing at official docs domains, `docs_search` detects
//! which documentation *engine* a site runs on and searches through its native
//! index. Verified live (December 2026) against real docs sites:
//!
//! | platform  | native search source                                    | mode          |
//! |-----------|---------------------------------------------------------|---------------|
//! | mkdocs    | `/search/search_index.json` (MkDocs & Material)         | client-side   |
//! | sphinx    | `/searchindex.js` (Sphinx / ReadTheDocs)                | client-side   |
//! | mdbook    | `/searchindex-<hash>.js` (hash scraped from homepage)   | client-side   |
//! | wordpress | `/wp-json/wp/v2/search`                                 | server-side   |
//! | mediawiki | `/api.php` (or `/w/api.php`) list=search                | server-side   |
//! | sitemap   | `/sitemap.xml` ranking (Docusaurus, VitePress, GitBook, | client-side   |
//! |           | Antora, any site with a sitemap)                        |               |
//!
//! Anything without a native index falls through to [`crate::docs_deep`], which
//! searches the site's own structured sources (`/llms-full.txt`, `/llms.txt`,
//! sitemaps from robots.txt + standard paths, RSS/Atom feeds, bounded crawl)
//! and ranks page *content* with BM25. When even that finds nothing, the
//! caller degrades to `site:`-scoped engine search and finally unscoped search.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;
use std::time::Duration;

use regex::Regex;
use serde_json::Value;

use crate::http::client as http_client;
use crate::types::SearchResult;

pub const PROBE_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_INDEX_BYTES: usize = 8_000_000;

#[derive(Clone, Debug)]
pub struct PlatformHit {
    pub platform: String,
    pub results: Vec<SearchResult>,
    pub note: Option<String>,
}

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[0-9a-zA-Zа-яА-ЯёЁ]+").expect("token regex"))
}

pub fn tokens(text: &str) -> Vec<String> {
    token_re()
        .find_iter(&text.to_lowercase())
        .map(|m| m.as_str().to_string())
        .filter(|t| t.chars().count() >= 2)
        .collect()
}

/// Rank `(url, title, body)` documents against the query using BM25 over
/// the document text with a title boost; snippets are centered on matches.
pub fn rank_documents(
    documents: &[(String, String, String)],
    query_tokens: &[String],
    count: usize,
) -> Vec<SearchResult> {
    if documents.is_empty() || count == 0 {
        return Vec::new();
    }
    let query = query_tokens.join(" ");
    let docs: Vec<crate::rank::Doc> = documents
        .iter()
        .map(|(url, title, body)| crate::rank::Doc {
            url: url.clone(),
            title: title.clone(),
            body: body.clone(),
            lastmod: None,
        })
        .collect();
    crate::rank::bm25_rank(&docs, &query, count)
        .into_iter()
        .map(|ranked| {
            let (url, title, body) = &documents[ranked.index];
            SearchResult {
                title: title.clone(),
                url: url.clone(),
                snippet: crate::rank::snippet_for(body, &query, 160),
                engine: "docs".to_string(),
                published: None,
                source: None,
                stats: None,
            }
        })
        .collect()
}

fn origin_and_base(domain: &str) -> (String, String) {
    match domain.split_once('/') {
        Some((origin, rest)) => {
            let trimmed = rest.trim_matches('/');
            (format!("https://{origin}"), format!("/{trimmed}"))
        }
        None => (format!("https://{domain}"), String::new()),
    }
}

fn join(base_url: &str, path: &str) -> String {
    format!("{}{}", base_url.trim_end_matches('/'), path)
}

async fn fetch_text(
    client: &reqwest::Client,
    url: &str,
    params: &[(&str, &str)],
    deadline: crate::docs_deep::Deadline,
) -> Option<(u16, String)> {
    let timeout = deadline.cap(PROBE_TIMEOUT)?;
    let mut request = client.get(url).timeout(timeout);
    if !params.is_empty() {
        request = request.query(params);
    }
    let resp = request.send().await.ok()?;
    let status = resp.status().as_u16();
    let body = resp.text().await.ok()?;
    Some((status, body))
}

fn truncate_chars(body: &str, limit: usize) -> &str {
    if body.len() <= limit {
        return body;
    }
    let mut end = limit;
    while end > 0 && !body.is_char_boundary(end) {
        end -= 1;
    }
    &body[..end]
}

// ---------------------------------------------------------------------------
// mkdocs / mkdocs material: /search/search_index.json
// ---------------------------------------------------------------------------

pub fn parse_mkdocs(
    payload: &Value,
    origin: &str,
    base_path: &str,
) -> Vec<(String, String, String)> {
    let mut documents = Vec::new();
    let Some(docs) = payload.get("docs").and_then(Value::as_array) else {
        return documents;
    };
    for doc in docs {
        let location = doc
            .get("location")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim_start_matches('/');
        let title =
            crate::clean::clean_text(doc.get("title").and_then(Value::as_str).unwrap_or(""));
        // MkDocs / Material stores page text with HTML markup (`<p>`,
        // `<code>`, ...). Left in, tags pollute both BM25 tokens and snippets;
        // strip them before indexing.
        let raw_body = doc.get("text").and_then(Value::as_str).unwrap_or("");
        let body = crate::clean::clean_text(&strip_tags_re().replace_all(raw_body, " "));
        if title.is_empty() {
            continue;
        }
        let base = format!("{origin}{base_path}");
        let url = if location.is_empty() {
            format!("{base}/")
        } else {
            join(&base, &format!("/{location}"))
        };
        documents.push((url, title, body));
    }
    documents
}

// ---------------------------------------------------------------------------
// sphinx / readthedocs: /searchindex.js
// ---------------------------------------------------------------------------

pub struct SphinxIndex {
    pub docnames: Vec<String>,
    pub titles: Vec<String>,
    pub terms: BTreeMap<String, Vec<usize>>,
}

pub fn parse_sphinx(raw: &str) -> Option<SphinxIndex> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?s)Search\.setIndex\((\{.*\})\)\s*;?\s*$").expect("sphinx regex")
    });
    let caps = re.captures(raw)?;
    let data: Value = serde_json::from_str(caps.get(1)?.as_str()).ok()?;
    let docnames: Vec<String> = data
        .get("docnames")?
        .as_array()?
        .iter()
        .map(|v| v.as_str().unwrap_or("").to_string())
        .collect();
    if docnames.is_empty() && data.get("docnames").is_none() {
        return None;
    }
    let titles: Vec<String> = data
        .get("titles")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect()
        })
        .unwrap_or_default();
    let mut terms: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    if let Some(map) = data.get("terms").and_then(Value::as_object) {
        for (term, postings) in map {
            // Sphinx stores a term's postings as either a single doc index
            // (number) or a list of doc indices.
            let indices: Vec<usize> = match postings {
                Value::Array(arr) => arr
                    .iter()
                    .filter_map(Value::as_u64)
                    .map(|n| n as usize)
                    .collect(),
                Value::Number(n) => n.as_u64().map(|v| vec![v as usize]).unwrap_or_default(),
                _ => Vec::new(),
            };
            if !indices.is_empty() {
                terms.insert(term.clone(), indices);
            }
        }
    }
    Some(SphinxIndex {
        docnames,
        titles,
        terms,
    })
}

pub fn search_sphinx(
    index: &SphinxIndex,
    query: &str,
    origin: &str,
    base_path: &str,
    count: usize,
) -> Vec<SearchResult> {
    let mut q_tokens: Vec<String> = tokens(query)
        .into_iter()
        .filter(|t| t.chars().count() >= 3)
        .collect();
    if q_tokens.is_empty() {
        q_tokens = tokens(query);
    }
    let q_stems: Vec<String> = q_tokens.iter().map(|t| crate::rank::stem(t)).collect();
    let n = index.docnames.len() as f64;

    // 1) Postings score: Sphinx stores stemmed terms → doc index lists
    //    (a single number for one doc, an array for several).
    let mut postings_scores: HashMap<usize, f64> = HashMap::new();
    for token in &q_tokens {
        let mut lookup = vec![token.clone()];
        let stemmed = crate::rank::stem(token);
        if stemmed != *token {
            lookup.push(stemmed);
        }
        let postings = lookup.iter().find_map(|c| index.terms.get(c));
        let Some(postings) = postings else { continue };
        let df = postings.len() as f64;
        let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
        for &doc_index in postings.iter().take(300) {
            *postings_scores.entry(doc_index).or_insert(0.0) += idf;
        }
    }

    // 2) Title + docname matching over all docs: Sphinx's term index does not
    //    reliably contain title words or API names (argparse, subcommands),
    //    so title/path hits are scored directly and can surface a doc even
    //    without a postings match.
    let stems_match = |stems: &HashSet<String>, qs: &str| -> bool {
        stems.contains(qs) || (qs.chars().count() >= 4 && stems.iter().any(|t| t.starts_with(qs)))
    };
    let mut candidates: Vec<(f64, usize, String, String)> = Vec::new();
    for doc_index in 0..index.docnames.len() {
        let docname = &index.docnames[doc_index];
        let title = index
            .titles
            .get(doc_index)
            .cloned()
            .unwrap_or_else(|| docname.clone());
        let base = postings_scores.get(&doc_index).copied().unwrap_or(0.0);
        let title_stems = crate::rank::stem_set(&title);
        let title_hits = q_stems
            .iter()
            .filter(|qs| stems_match(&title_stems, qs))
            .count();
        let docname_clean = docname.replace(['/', '_', '-', '.'], " ");
        let docname_stems = crate::rank::stem_set(&docname_clean);
        let docname_hits = q_stems
            .iter()
            .filter(|qs| stems_match(&docname_stems, qs))
            .count();
        if base <= 0.0 && title_hits == 0 && docname_hits == 0 {
            continue;
        }
        let mut score = base + 2.0 * title_hits as f64 + 1.5 * docname_hits as f64;
        if title_hits == q_stems.len() && !q_stems.is_empty() {
            score += 4.0;
        }
        if docname_hits == q_stems.len() && !q_stems.is_empty() {
            score += 2.0;
        }
        candidates.push((score, doc_index, title, docname.replace(' ', "_")));
    }
    candidates.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    let base_url = format!("{origin}{base_path}");
    candidates
        .into_iter()
        .take(count)
        .map(|(_, _, title, docname)| SearchResult {
            title,
            url: join(&base_url, &format!("/{docname}.html")),
            snippet: String::new(),
            engine: "docs:sphinx".to_string(),
            published: None,
            source: None,
            stats: None,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// mdbook: /searchindex-<hash>.js (hash scraped from the homepage)
// ---------------------------------------------------------------------------

pub fn mdbook_index_hash(homepage_html: &str) -> Option<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re =
        RE.get_or_init(|| Regex::new(r"searchindex-[0-9a-f]{6,}\.js").expect("mdbook hash regex"));
    re.find(homepage_html).map(|m| m.as_str().to_string())
}

pub fn mdbook_json(raw: &str) -> Option<Value> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?s)JSON\.parse\('(\{.*\})'\)").expect("mdbook regex"));
    let caps = re.captures(raw)?;
    let inner = caps.get(1)?.as_str();
    // Unescape JS single-quoted string: \\ → \ (protected), \' → '.
    let inner = inner
        .replace("\\\\", "\u{0}")
        .replace("\\'", "'")
        .replace('\u{0}', "\\");
    serde_json::from_str(&inner).ok()
}

fn trie_docs(trie_root: &Value, token: &str) -> HashMap<String, f64> {
    let mut found: HashMap<String, f64> = HashMap::new();
    let mut node = trie_root.get("root").unwrap_or(trie_root);
    for ch in token.chars() {
        let key = ch.to_string();
        let Some(child) = node.get(&key) else {
            return found;
        };
        if !child.is_object() {
            return found;
        }
        node = child;
    }
    if let Some(docs) = node.get("docs").and_then(Value::as_object) {
        for (reference, info) in docs {
            let tf = info.get("tf").and_then(Value::as_f64).unwrap_or(1.0);
            *found.entry(reference.clone()).or_insert(0.0) += tf;
        }
    }
    if let Some(children) = node.as_object() {
        for (key, child) in children {
            if key == "docs" || key == "df" || !child.is_object() {
                continue;
            }
            if let Some(docs) = child.get("docs").and_then(Value::as_object) {
                for (reference, info) in docs {
                    let tf = info.get("tf").and_then(Value::as_f64).unwrap_or(1.0);
                    *found.entry(reference.clone()).or_insert(0.0) += tf * 0.5;
                }
            }
        }
    }
    found
}

pub fn search_mdbook(
    data: &Value,
    origin: &str,
    base_path: &str,
    query: &str,
    count: usize,
) -> Vec<SearchResult> {
    let index = data.get("index").and_then(|i| i.get("index"));
    let Some(field_index) = index.and_then(Value::as_object) else {
        return Vec::new();
    };
    let boosts = data
        .get("search_options")
        .and_then(|o| o.get("fields"))
        .and_then(Value::as_object);
    let doc_urls: Vec<String> = data
        .get("doc_urls")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect()
        })
        .unwrap_or_default();
    let store_docs = data
        .get("documentStore")
        .and_then(|s| s.get("docs"))
        .and_then(Value::as_object);
    let q_tokens = tokens(query);
    if q_tokens.is_empty() {
        return Vec::new();
    }
    let mut scores: HashMap<String, f64> = HashMap::new();
    for (field_name, trie) in field_index {
        if !trie.is_object() {
            continue;
        }
        let boost = boosts
            .and_then(|b| b.get(field_name))
            .and_then(|f| f.get("boost"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        for token in &q_tokens {
            for (reference, tf) in trie_docs(trie, token) {
                *scores.entry(reference).or_insert(0.0) += tf * boost;
            }
        }
    }
    let mut ordered: Vec<(String, f64)> = scores.into_iter().collect();
    ordered.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let base = format!("{origin}{base_path}");
    let mut out = Vec::new();
    for (reference, _score) in ordered {
        let Ok(idx) = reference.parse::<usize>() else {
            continue;
        };
        if idx >= doc_urls.len() {
            continue;
        }
        let relative = &doc_urls[idx];
        let mut title = store_docs
            .and_then(|d| d.get(&reference))
            .and_then(|stored| stored.get("title"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if title.is_empty() {
            let last = relative.rsplit('/').next().unwrap_or(relative);
            title = last
                .replace('-', " ")
                .replace(".html", "")
                .replace('#', " #");
        }
        out.push(SearchResult {
            title,
            url: join(&base, &format!("/{}", relative.trim_start_matches('/'))),
            snippet: String::new(),
            engine: "docs:mdbook".to_string(),
            published: None,
            source: None,
            stats: None,
        });
        if out.len() >= count {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// wordpress: /wp-json/wp/v2/search
// ---------------------------------------------------------------------------

pub fn parse_wordpress(items: &Value) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let Some(items) = items.as_array() else {
        return out;
    };
    for item in items {
        let title = html_unescape(item.get("title").and_then(Value::as_str).unwrap_or(""))
            .trim()
            .to_string();
        let url = item
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if title.is_empty() || !url.starts_with("http") {
            continue;
        }
        let kind = item
            .get("subtype")
            .and_then(Value::as_str)
            .or_else(|| item.get("type").and_then(Value::as_str))
            .unwrap_or("");
        let engine = if kind.is_empty() {
            "docs:wordpress".to_string()
        } else {
            format!("docs:wordpress/{kind}")
        };
        out.push(SearchResult {
            title,
            url,
            snippet: String::new(),
            engine,
            published: None,
            source: None,
            stats: None,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// mediawiki: api.php list=search
// ---------------------------------------------------------------------------

fn strip_tags_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<[^>]+>").expect("tag regex"))
}

pub fn parse_mediawiki(
    payload: &Value,
    origin: &str,
    base_path: &str,
    wiki_path: &str,
) -> Vec<SearchResult> {
    let mut out = Vec::new();
    let Some(items) = payload
        .get("query")
        .and_then(|q| q.get("search"))
        .and_then(Value::as_array)
    else {
        return out;
    };
    let base = format!("{origin}{base_path}");
    for item in items {
        let title = item.get("title").and_then(Value::as_str).unwrap_or("");
        if title.is_empty() {
            continue;
        }
        let raw_snippet = item.get("snippet").and_then(Value::as_str).unwrap_or("");
        let snippet = html_unescape(&strip_tags_re().replace_all(raw_snippet, ""))
            .trim()
            .to_string();
        let url = join(
            &base,
            &format!(
                "{}/{}",
                wiki_path,
                percent_encode_path(&title.replace(' ', "_"))
            ),
        );
        out.push(SearchResult {
            title: title.to_string(),
            url,
            snippet,
            engine: "docs:mediawiki".to_string(),
            published: None,
            source: None,
            stats: None,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// sitemap fallback (docusaurus, vitepress, gitbook, antora, ...)
// ---------------------------------------------------------------------------

pub fn extract_locs(xml_text: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"<loc>\s*([^<\s]+)\s*</loc>").expect("loc regex"));
    re.captures_iter(xml_text)
        .filter_map(|caps| caps.get(1).map(|m| m.as_str().to_string()))
        .collect()
}

pub async fn sitemap_urls(client: &reqwest::Client, base_url: &str) -> Vec<String> {
    sitemap_urls_within(client, base_url, crate::docs_deep::Deadline::none()).await
}

/// `sitemap_urls` bounded by a caller's deadline.
pub(crate) async fn sitemap_urls_within(
    client: &reqwest::Client,
    base_url: &str,
    deadline: crate::docs_deep::Deadline,
) -> Vec<String> {
    let mut urls = Vec::new();
    for path in ["/sitemap.xml", "/sitemap_index.xml"] {
        let Some((status, text)) = fetch_text(client, &join(base_url, path), &[], deadline).await
        else {
            continue;
        };
        if status != 200 {
            continue;
        }
        let text = truncate_chars(&text, MAX_INDEX_BYTES);
        if text.contains("<sitemapindex") {
            let children: Vec<String> = extract_locs(text)
                .into_iter()
                .filter(|loc| loc.starts_with("http"))
                .take(6)
                .collect();
            for child in children {
                if let Some((child_status, child_text)) =
                    fetch_text(client, &child, &[], deadline).await
                {
                    if child_status == 200 {
                        urls.extend(extract_locs(truncate_chars(&child_text, MAX_INDEX_BYTES)));
                    }
                }
            }
        } else {
            urls.extend(extract_locs(text));
        }
        if !urls.is_empty() {
            break;
        }
    }
    urls
}

/// Rank sitemap URLs by their path: stems match query stems exactly or by
/// prefix (`dependencies` ↔ `dependency`, 4+ char stems, lower weight), and
/// adjacent query stems found in path order get a phrase bonus (e.g.
/// `dependency-injection`). Shorter paths win ties (the section landing page
/// beats a deep sub-page).
pub fn rank_sitemap(urls: &[String], query: &str, count: usize) -> Vec<SearchResult> {
    let qstems = crate::rank::query_stems(query);
    if qstems.is_empty() || count == 0 {
        return Vec::new();
    }
    let qlens: Vec<usize> = qstems.iter().map(|q| q.chars().count()).collect();
    let mut scored: Vec<(f64, usize)> = Vec::new();
    for (ui, url) in urls.iter().enumerate() {
        let Ok(parsed) = url::Url::parse(url) else {
            continue;
        };
        let path_tokens: Vec<String> = tokens(parsed.path())
            .into_iter()
            .map(|t| crate::rank::stem(&t))
            .collect();
        if path_tokens.is_empty() {
            continue;
        }
        let mut score = 0.0;
        let mut masks: Vec<u64> = Vec::with_capacity(path_tokens.len());
        for tok in &path_tokens {
            let mut mask = 0u64;
            for (j, q) in qstems.iter().enumerate() {
                if tok == q {
                    score += 2.0;
                    if j < 64 {
                        mask |= 1 << j;
                    }
                } else if qlens[j] >= 4 && tok.starts_with(q.as_str()) {
                    score += 1.2;
                    if j < 64 {
                        mask |= 1 << j;
                    }
                }
            }
            masks.push(mask);
        }
        if score == 0.0 {
            continue;
        }
        // Ordered adjacent query-stem pairs inside the path.
        let mut pairs = 0u64;
        for w in masks.windows(2) {
            pairs |= w[0] & (w[1] >> 1);
        }
        score += 3.0 * pairs.count_ones() as f64;
        // Prefer shallower pages slightly when scores tie.
        score -= 0.05 * path_tokens.len() as f64;
        scored.push((score, ui));
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    scored
        .into_iter()
        .take(count)
        .map(|(_score, ui)| {
            let url = &urls[ui];
            let parsed = url::Url::parse(url).ok();
            let path = parsed
                .as_ref()
                .map(|u| u.path().trim_end_matches('/'))
                .unwrap_or("");
            let last = path.rsplit('/').next().unwrap_or("");
            let fallback = parsed
                .as_ref()
                .and_then(|u| u.host_str())
                .unwrap_or("")
                .to_string();
            let title = last.replace(['-', '_'], " ").trim().to_string();
            let title = if title.is_empty() { fallback } else { title };
            SearchResult {
                title,
                url: url.clone(),
                snippet: String::new(),
                engine: "docs:sitemap".to_string(),
                published: None,
                source: None,
                stats: None,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// small text helpers
// ---------------------------------------------------------------------------

pub fn html_unescape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let Some(end) = after.find(';').filter(|end| *end <= 12) else {
            out.push('&');
            rest = &after[1..];
            continue;
        };
        let entity = &after[1..end];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" => Some(' '),
            other if other.starts_with("#x") || other.starts_with("#X") => {
                u32::from_str_radix(&other[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
            }
            other if other.starts_with('#') => {
                other[1..].parse::<u32>().ok().and_then(char::from_u32)
            }
            _ => None,
        };
        match decoded {
            Some(ch) => {
                out.push(ch);
                rest = &after[end + 1..];
            }
            None => {
                out.push('&');
                rest = &after[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Minimal percent-encoding for URL path segments (keeps unreserved + non-ASCII letters).
fn percent_encode_path(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.as_bytes() {
        let ch = *byte as char;
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '~') || *byte >= 0x80 {
            out.push(ch);
        } else {
            out.push_str(&format!("%{:02X}", byte));
        }
    }
    // Non-ASCII bytes were pushed as raw char above; rebuild them safely.
    if input.is_ascii() {
        return out;
    }
    let mut encoded = String::with_capacity(input.len() * 2);
    for byte in input.as_bytes() {
        let ch = *byte as char;
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '~') {
            encoded.push(ch);
        } else {
            encoded.push_str(&format!("%{:02X}", byte));
        }
    }
    encoded
}

// ---------------------------------------------------------------------------
// Detection + search
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
async fn probe_mdbook(
    client: &reqwest::Client,
    base_url: &str,
    origin: &str,
    base_path: &str,
    homepage: &str,
    query: &str,
    count: usize,
    deadline: crate::docs_deep::Deadline,
) -> Option<PlatformHit> {
    let hash = mdbook_index_hash(homepage)?;
    let (status, body) =
        fetch_text(client, &join(base_url, &format!("/{hash}")), &[], deadline).await?;
    if status != 200 {
        return None;
    }
    let data = mdbook_json(truncate_chars(&body, MAX_INDEX_BYTES))?;
    let results = search_mdbook(&data, origin, base_path, query, count);
    if results.is_empty() {
        return None;
    }
    Some(PlatformHit {
        platform: "mdbook".to_string(),
        results,
        note: None,
    })
}

#[allow(clippy::too_many_arguments)]
async fn probe_mediawiki(
    client: &reqwest::Client,
    base_url: &str,
    origin: &str,
    base_path: &str,
    probes: &[(Option<(u16, String)>, &str)],
    query: &str,
    count: usize,
    deadline: crate::docs_deep::Deadline,
) -> Option<PlatformHit> {
    for (probe, wiki_path) in probes {
        let Some((status, body)) = probe else {
            continue;
        };
        if *status != 200 || !body.to_lowercase().contains("mediawiki") {
            continue;
        }
        let api = if wiki_path.is_empty() {
            "/api.php"
        } else {
            "/w/api.php"
        };
        let limit = count.clamp(1, 20).to_string();
        let params = [
            ("action", "query"),
            ("list", "search"),
            ("srsearch", query),
            ("srlimit", limit.as_str()),
            ("format", "json"),
            ("srprop", "snippet"),
        ];
        let Some((search_status, search_body)) =
            fetch_text(client, &join(base_url, api), &params, deadline).await
        else {
            break;
        };
        if search_status != 200 {
            continue;
        }
        let Ok(payload) = serde_json::from_str::<Value>(&search_body) else {
            continue;
        };
        let actual_wiki_path = if wiki_path.is_empty() {
            "/wiki"
        } else {
            "/w/wiki"
        };
        let results = parse_mediawiki(&payload, origin, base_path, actual_wiki_path);
        if !results.is_empty() {
            return Some(PlatformHit {
                platform: "mediawiki".to_string(),
                results,
                note: None,
            });
        }
        break;
    }
    None
}

async fn probe_wordpress(
    client: &reqwest::Client,
    base_url: &str,
    probe: Option<(u16, String)>,
    query: &str,
    count: usize,
    deadline: crate::docs_deep::Deadline,
) -> Option<PlatformHit> {
    let (status, body) = probe?;
    if status != 200
        || serde_json::from_str::<Value>(&body)
            .ok()?
            .as_array()
            .is_none()
    {
        return None;
    }
    let limit = count.clamp(1, 20).to_string();
    let params = [("search", query), ("per_page", limit.as_str())];
    let (search_status, search_body) = fetch_text(
        client,
        &join(base_url, "/wp-json/wp/v2/search"),
        &params,
        deadline,
    )
    .await?;
    if search_status != 200 {
        return None;
    }
    let payload: Value = serde_json::from_str(&search_body).ok()?;
    let results = parse_wordpress(&payload);
    if results.is_empty() {
        return None;
    }
    Some(PlatformHit {
        platform: "wordpress".to_string(),
        results,
        note: None,
    })
}

/// Detect the docs platform of `domain` and search inside it.
pub async fn detect_and_search(
    client: &reqwest::Client,
    domain: &str,
    query: &str,
    count: usize,
) -> Option<PlatformHit> {
    detect_and_search_within(
        client,
        domain,
        query,
        count,
        crate::docs_deep::Deadline::stage(),
    )
    .await
}

/// `detect_and_search` sharing an already-running docs-stage deadline.
pub(crate) async fn detect_and_search_within(
    client: &reqwest::Client,
    domain: &str,
    query: &str,
    count: usize,
    deadline: crate::docs_deep::Deadline,
) -> Option<PlatformHit> {
    let domain = domain
        .trim()
        .to_lowercase()
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_end_matches('/')
        .to_string();
    if domain.is_empty() {
        return None;
    }
    let (origin, base_path) = origin_and_base(&domain);
    let base_url = format!("{origin}{base_path}");

    // Parallel probes for native indexes + homepage (mdBook hash).
    let mkdocs_url = join(&base_url, "/search/search_index.json");
    let sphinx_url = join(&base_url, "/searchindex.js");
    let wp_url = join(&base_url, "/wp-json/wp/v2/search");
    let mw_url = join(&base_url, "/api.php");
    let mw_w_url = join(&base_url, "/w/api.php");
    let home_url = join(&base_url, "/");
    let wp_params = [("search", "the"), ("per_page", "1")];
    let siteinfo_params = [
        ("action", "query"),
        ("meta", "siteinfo"),
        ("format", "json"),
    ];
    let (mkdocs_resp, sphinx_resp, wp_probe, mw_probe, mw_w_probe, homepage) = tokio::join!(
        fetch_text(client, &mkdocs_url, &[], deadline),
        fetch_text(client, &sphinx_url, &[], deadline),
        fetch_text(client, &wp_url, &wp_params, deadline),
        fetch_text(client, &mw_url, &siteinfo_params, deadline),
        fetch_text(client, &mw_w_url, &siteinfo_params, deadline),
        fetch_text(client, &home_url, &[], deadline),
    );

    // 1) mkdocs / material
    if let Some((status, body)) = mkdocs_resp {
        if status == 200 {
            if let Ok(payload) =
                serde_json::from_str::<Value>(truncate_chars(&body, MAX_INDEX_BYTES))
            {
                if payload.get("docs").and_then(Value::as_array).is_some() {
                    let documents = parse_mkdocs(&payload, &origin, &base_path);
                    let mut results = rank_documents(&documents, &tokens(query), count);
                    for result in &mut results {
                        result.engine = "docs:mkdocs".to_string();
                    }
                    if !results.is_empty() {
                        return Some(PlatformHit {
                            platform: "mkdocs".to_string(),
                            results,
                            note: None,
                        });
                    }
                }
            }
        }
    }

    // 2) sphinx / readthedocs
    if let Some((status, body)) = sphinx_resp {
        if status == 200 {
            if let Some(index) = parse_sphinx(truncate_chars(&body, MAX_INDEX_BYTES)) {
                let results = search_sphinx(&index, query, &origin, &base_path, count);
                if !results.is_empty() {
                    return Some(PlatformHit {
                        platform: "sphinx".to_string(),
                        results,
                        note: None,
                    });
                }
            }
        }
    }

    // 3) mdbook (hash scraped from homepage)
    let homepage_text = homepage
        .as_ref()
        .filter(|(s, _)| *s == 200)
        .map(|(_, b)| b.as_str())
        .unwrap_or("");
    if let Some(hit) = probe_mdbook(
        client,
        &base_url,
        &origin,
        &base_path,
        homepage_text,
        query,
        count,
        deadline,
    )
    .await
    {
        return Some(hit);
    }

    // 4) mediawiki (/api.php or /w/api.php)
    let mw_probes = [(mw_probe, ""), (mw_w_probe, "/w")];
    if let Some(hit) = probe_mediawiki(
        client, &base_url, &origin, &base_path, &mw_probes, query, count, deadline,
    )
    .await
    {
        return Some(hit);
    }

    // 5) wordpress
    if let Some(hit) = probe_wordpress(client, &base_url, wp_probe, query, count, deadline).await {
        return Some(hit);
    }

    // 6) deep in-site search: llms-full.txt → llms.txt → sitemaps/feeds +
    //    page-content BM25 → bounded recursive crawl.
    if let Some(hit) =
        crate::docs_deep::deep_search_with(client, &base_url, query, count, deadline).await
    {
        return Some(PlatformHit {
            platform: hit.source,
            results: hit.results,
            note: hit.note,
        });
    }

    None
}

/// Discover the official docs domain via a search-engine query when the
/// registry misses. Scores candidate hosts and returns the best one.
pub fn score_docs_domains(results: &[SearchResult], query: &str) -> Option<(String, f64)> {
    let q_tokens: Vec<String> = tokens(query)
        .into_iter()
        .filter(|t| t.chars().count() >= 3)
        .collect();
    let mut scored: HashMap<String, f64> = HashMap::new();
    for result in results {
        let Ok(parsed) = url::Url::parse(&result.url) else {
            continue;
        };
        let Some(host_raw) = parsed.host_str() else {
            continue;
        };
        let host = host_raw.to_lowercase();
        let host = host.strip_prefix("www.").unwrap_or(&host).to_string();
        if host.is_empty()
            || ["stackoverflow", "reddit", "quora", "wikipedia", "youtube"]
                .iter()
                .any(|agg| host.contains(agg))
        {
            continue;
        }
        let mut score = 1.0;
        let segments: Vec<&str> = host.split('.').collect();
        if q_tokens
            .iter()
            .any(|t| segments.iter().any(|seg| seg.contains(t.as_str())))
        {
            score += 3.0;
        }
        if host.starts_with("docs") || segments.contains(&"docs") {
            score += 1.5;
        }
        if host.ends_with(".dev")
            || host.ends_with(".io")
            || host.ends_with(".org")
            || host.contains("docs.")
        {
            score += 0.5;
        }
        *scored.entry(host).or_insert(0.0) += score;
    }
    scored
        .into_iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
}

/// `BASE_URL` probe helper for callers that already hold a client per lang.
pub fn shared_client(lang: &str) -> &'static reqwest::Client {
    http_client(lang)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_mkdocs_and_ranks() {
        let payload: Value = serde_json::json!({
            "docs": [
                {"location": "install/", "title": "Installation", "text": "How to install fastapi and uvicorn"},
                {"location": "tutorial/deps.md", "title": "Dependencies", "text": "dependency injection with Depends"},
                {"location": "unrelated/", "title": "Changelog", "text": "history of releases"}
            ]
        });
        let docs = parse_mkdocs(&payload, "https://example.dev", "");
        let results = rank_documents(&docs, &tokens("dependency injection"), 5);
        assert_eq!(results[0].url, "https://example.dev/tutorial/deps.md");
        assert!(results[0].snippet.contains("injection"));
    }

    #[test]
    fn parses_sphinx_and_searches() {
        let raw = r#"Search.setIndex({"docnames":["index","usage/quickstart"],"titles":["Home","Quickstart"],"terms":{"quickstart":[1],"install":[1],"index":[0]}})"#;
        let index = parse_sphinx(raw).expect("sphinx index");
        let results = search_sphinx(
            &index,
            "quickstart install",
            "https://docs.example.org",
            "/en/latest",
            5,
        );
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].url,
            "https://docs.example.org/en/latest/usage/quickstart.html"
        );
        assert_eq!(results[0].engine, "docs:sphinx");
    }

    #[test]
    fn parses_mdbook_index() {
        let js = r#"window.search = Object.assign(window.search, JSON.parse('{"doc_urls":["intro.html","guide/start.html"],"index":{"index":{"title":{"root":{"g":{"u":{"i":{"d":{"e":{"docs":{"1":{"tf":1.5}}}}}}}}}}},"search_options":{"fields":{"title":{"boost":2}}},"documentStore":{"docs":{"1":{"title":"Getting Started"}}}}'));"#;
        let data = mdbook_json(js).expect("mdbook json");
        let results = search_mdbook(&data, "https://book.example.org", "", "guide", 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Getting Started");
        assert_eq!(results[0].url, "https://book.example.org/guide/start.html");
    }

    #[test]
    fn ranks_sitemap_urls() {
        let urls = vec![
            "https://docusaurus.io/docs/getting-started".to_string(),
            "https://docusaurus.io/docs/api/plugins".to_string(),
            "https://docusaurus.io/blog/2026/release".to_string(),
        ];
        let results = rank_sitemap(&urls, "plugins api", 5);
        assert_eq!(results[0].url, "https://docusaurus.io/docs/api/plugins");
        assert_eq!(results[0].engine, "docs:sitemap");
    }

    #[test]
    fn ranks_sitemap_urls_by_stems_prefix_and_phrase() {
        let urls = vec![
            "https://docs.example.org/guide/installation".to_string(),
            "https://docs.example.org/guide/configuring".to_string(),
            "https://docs.example.org/api/dependency-injection".to_string(),
            "https://docs.example.org/api/dependency-injection/nested".to_string(),
        ];
        // "configure" must prefix-match the "configuring" path segment.
        let results = rank_sitemap(&urls, "configure", 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].url, "https://docs.example.org/guide/configuring");
        // Adjacent query terms in path order earn a phrase bonus; the shallower
        // canonical page wins over its nested sub-page.
        let results = rank_sitemap(&urls, "dependency injection", 5);
        assert_eq!(results.len(), 2);
        assert_eq!(
            results[0].url,
            "https://docs.example.org/api/dependency-injection"
        );
        assert_eq!(
            results[1].url,
            "https://docs.example.org/api/dependency-injection/nested"
        );
    }

    #[test]
    fn parses_wordpress_and_mediawiki() {
        let items = serde_json::json!([
            {"title": "Hello &amp; World", "url": "https://blog.example.org/hello/", "subtype": "post"},
            {"title": "No URL"}
        ]);
        let results = parse_wordpress(&items);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Hello & World");
        assert_eq!(results[0].engine, "docs:wordpress/post");

        let payload = serde_json::json!({
            "query": {"search": [{"title": "Dependency injection", "snippet": "<span>dependency</span> injection"}]}
        });
        let results = parse_mediawiki(&payload, "https://en.wikipedia.org", "", "/w");
        assert_eq!(results[0].title, "Dependency injection");
        assert_eq!(results[0].snippet, "dependency injection");
        assert!(results[0]
            .url
            .starts_with("https://en.wikipedia.org/w/Dependency_injection"));
    }

    #[test]
    fn scores_docs_domains() {
        let results = vec![
            SearchResult::new(
                "django docs",
                "https://docs.djangoproject.com/en/stable/",
                "bing",
            ),
            SearchResult::new(
                "stackoverflow",
                "https://stackoverflow.com/questions/1/django",
                "bing",
            ),
        ];
        let (host, _score) = score_docs_domains(&results, "django").expect("domain");
        assert_eq!(host, "docs.djangoproject.com");
    }

    #[test]
    fn unescapes_html_entities() {
        assert_eq!(html_unescape("a &amp; b &#39;c&#x27;"), "a & b 'c'");
    }
}
