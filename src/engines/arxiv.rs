//! arXiv search — official public Atom API (export.arxiv.org), free, no key.
//!
//! Supports field-scoped queries (`all:` / `ti:` / `au:` / `abs:` / `cat:`),
//! category filters, `submittedDate` ranges and relevance/date ordering.
//! The API asks for ~3 seconds between requests; the shared rate gate honours
//! that (`crate::http::min_interval("arxiv")`).

use quick_xml::events::{BytesRef, Event};
use quick_xml::Reader;
use regex::Regex;
use std::sync::OnceLock;

use crate::http::gate;
use crate::types::{EngineError, EngineResult, SearchResult};

use super::EngineOpts;

pub const ARXIV_API: &str = "https://export.arxiv.org/api/query";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArxivPaper {
    pub arxiv_id: String,
    pub title: String,
    pub authors: Vec<String>,
    pub published: Option<String>,
    pub updated: Option<String>,
    pub primary_category: Option<String>,
    pub categories: Vec<String>,
    pub abs_url: String,
    pub pdf_url: Option<String>,
    pub comment: Option<String>,
    pub journal_ref: Option<String>,
    pub doi: Option<String>,
    pub summary: String,
}

fn whitespace_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s+").expect("whitespace regex"))
}

fn arxiv_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"arxiv\.org/abs/(.+?)(?:v\d+)?$").expect("arxiv id regex"))
}

/// Collapse whitespace (and optionally limit length, 0 = unlimited).
fn normalize(value: &str, limit: usize) -> String {
    let text = whitespace_re().replace_all(value.trim(), " ");
    if limit == 0 {
        text.into_owned()
    } else {
        text.chars().take(limit).collect()
    }
}

/// Convert `YYYY` / `YYYY-MM` / `YYYY-MM-DD` (or full datetime) to arXiv's
/// `YYYYMMDDHHMM` submittedDate format.
pub fn to_arxiv_date(value: Option<&str>, default: &str) -> String {
    let Some(value) = value else {
        return default.to_string();
    };
    let digits: String = value.chars().filter(|c| c.is_ascii_digit()).collect();
    match digits.len() {
        0 => default.to_string(),
        1..=3 => default.to_string(),
        4 => format!("{digits}01010000"),
        5 => default.to_string(),
        6 => format!("{digits}010000"),
        7 => default.to_string(),
        8 => format!("{digits}0000"),
        9..=11 => default.to_string(),
        _ => digits.chars().take(12).collect(),
    }
}

/// Join type for the free-text terms of one query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermOp {
    And,
    Or,
}

/// Free-text terms of an arXiv query, split on whitespace.
///
/// arXiv parses only the first word of an unquoted value and drops the rest of
/// the string — including any following `AND cat:...` filter. A bare
/// `all:mixture of experts AND cat:cs.CL` therefore searched *every* category.
/// Multi-word input is expanded into one clause per word
/// (`all:mixture AND all:of AND all:experts`), so the filters stay in force.
/// A quoted phrase is kept whole (`"retrieval augmented"` →
/// `all:"retrieval augmented"`), and a raw expression (`au:lecun`,
/// `cat:cs.CL OR cat:cs.LG`) passes through unchanged.
fn term_clauses(field_prefix: &str, query: &str, op: TermOp) -> Vec<String> {
    let joiner = match op {
        TermOp::And => " AND ",
        TermOp::Or => " OR ",
    };
    let query = query.trim();
    if query.is_empty() {
        return Vec::new();
    }
    if query.contains(':') {
        return vec![query.to_string()];
    }
    if let Some(phrase) = query
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        return vec![format!("{field_prefix}:\"{phrase}\"")];
    }
    let words: Vec<&str> = query
        .split_whitespace()
        // Boolean operators are syntax, not search terms.
        .filter(|w| !matches!(w.to_ascii_uppercase().as_str(), "AND" | "OR" | "ANDNOT"))
        .collect();
    match words.as_slice() {
        [] => Vec::new(),
        [single] => vec![format!("{field_prefix}:{single}")],
        many => vec![many
            .iter()
            .map(|w| format!("{field_prefix}:{w}"))
            .collect::<Vec<_>>()
            .join(joiner)],
    }
}

/// Build an arXiv `search_query` string from structured parameters.
///
/// If `query` already contains a field operator (`:`), it is treated as a raw
/// arXiv query and passed through unchanged (still combined with category and
/// date filters via `AND`). Otherwise every word becomes its own field-scoped
/// term (see [`term_clauses`]) so the trailing filters actually apply.
pub fn build_query(
    field: &str,
    query: &str,
    category: Option<&str>,
    from_date: Option<&str>,
    to_date: Option<&str>,
) -> String {
    build_query_with(field, query, TermOp::And, category, from_date, to_date)
}

fn build_query_with(
    field: &str,
    query: &str,
    op: TermOp,
    category: Option<&str>,
    from_date: Option<&str>,
    to_date: Option<&str>,
) -> String {
    let prefix = match field {
        "title" => "ti",
        "author" => "au",
        "abstract" => "abs",
        "category" => "cat",
        _ => "all",
    };
    let mut parts: Vec<String> = term_clauses(prefix, query, op);
    if let Some(cat) = category.map(str::trim).filter(|c| !c.is_empty()) {
        parts.push(format!("cat:{cat}"));
    }
    if from_date.map(str::trim).is_some_and(|v| !v.is_empty())
        || to_date.map(str::trim).is_some_and(|v| !v.is_empty())
    {
        let start = to_arxiv_date(from_date, "190001010000");
        let end = to_arxiv_date(to_date, "299912312359");
        parts.push(format!("submittedDate:[{start} TO {end}]"));
    }
    parts.join(" AND ")
}

fn local_name(raw: &str) -> String {
    match raw.rsplit_once(':') {
        Some((_, local)) => local.to_string(),
        None => raw.to_string(),
    }
}

fn attr_value(attr: &quick_xml::events::attributes::Attribute<'_>) -> String {
    attr.normalized_value(quick_xml::XmlVersion::default())
        .map(|v| v.into_owned())
        .unwrap_or_default()
}

fn resolve_ref(reference: &BytesRef<'_>) -> String {
    if let Ok(Some(ch)) = reference.resolve_char_ref() {
        return ch.to_string();
    }
    let name = reference.xml_content(quick_xml::XmlVersion::default());
    match name.as_ref() {
        "amp" => "&".to_string(),
        "lt" => "<".to_string(),
        "gt" => ">".to_string(),
        "quot" => "\"".to_string(),
        "apos" => "'".to_string(),
        other => format!("&{other};"),
    }
}

#[derive(Default)]
struct Builder {
    id_url: String,
    abs_url: Option<String>,
    pdf_url: Option<String>,
    title: String,
    summary: String,
    published: Option<String>,
    updated: Option<String>,
    authors: Vec<String>,
    categories: Vec<String>,
    primary_category: Option<String>,
    comment: Option<String>,
    journal_ref: Option<String>,
    doi: Option<String>,
}

impl Builder {
    fn finish(self) -> Option<ArxivPaper> {
        let abs_url = self.abs_url.unwrap_or_else(|| self.id_url.clone());
        let id_source = if abs_url.is_empty() {
            &self.id_url
        } else {
            &abs_url
        };
        let id_match = arxiv_id_re().captures(id_source);
        let arxiv_id = id_match
            .and_then(|caps| caps.get(1))
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        if arxiv_id.is_empty() {
            return None;
        }
        let non_empty = |v: String| {
            let trimmed = v.trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        };
        Some(ArxivPaper {
            arxiv_id,
            title: normalize(&self.title, 0),
            authors: self.authors,
            published: self.published,
            updated: self.updated,
            primary_category: self.primary_category,
            categories: self.categories,
            abs_url: if abs_url.is_empty() {
                self.id_url
            } else {
                abs_url
            },
            pdf_url: self.pdf_url,
            comment: non_empty(normalize(&self.comment.unwrap_or_default(), 0)),
            journal_ref: non_empty(normalize(&self.journal_ref.unwrap_or_default(), 0)),
            doi: non_empty(normalize(&self.doi.unwrap_or_default(), 0)),
            summary: normalize(&self.summary, 500),
        })
    }
}

/// Parse an arXiv Atom response into papers + `opensearch:totalResults`.
pub fn parse_atom(xml: &str) -> Result<(Vec<ArxivPaper>, Option<u64>), EngineError> {
    let mut reader = Reader::from_str(xml);
    let mut papers: Vec<ArxivPaper> = Vec::new();
    let mut total: Option<u64> = None;
    let mut builder: Option<Builder> = None;
    let mut field: Option<String> = None;
    let mut text = String::new();

    loop {
        let event = reader
            .read_event()
            .map_err(|e| EngineError::new("arxiv", format!("Atom parse error: {e}")))?;
        match event {
            Event::Start(e) => {
                let name = local_name(e.name().as_ref());
                match name.as_str() {
                    "entry" => {
                        builder = Some(Builder::default());
                        field = None;
                    }
                    "title" | "summary" | "published" | "updated" | "name" | "comment"
                    | "journal_ref" | "doi" | "id" => {
                        if builder.is_some() {
                            field = Some(name);
                            text.clear();
                        } else if name == "id" {
                            // feed-level id: ignored
                            field = None;
                        }
                    }
                    "link" => apply_link(&e, &mut builder),
                    "category" => apply_category(&e, &mut builder),
                    "primary_category" => apply_primary(&e, &mut builder),
                    "totalResults" if builder.is_none() => {
                        field = Some("totalResults".to_string());
                        text.clear();
                    }
                    _ => {}
                }
            }
            Event::Empty(e) => {
                if builder.is_none() {
                    continue;
                }
                match local_name(e.name().as_ref()).as_str() {
                    "link" => apply_link(&e, &mut builder),
                    "category" => apply_category(&e, &mut builder),
                    "primary_category" => apply_primary(&e, &mut builder),
                    _ => {}
                }
            }
            Event::Text(t) => {
                if field.is_some() {
                    text.push_str(&t.xml_content(quick_xml::XmlVersion::default()));
                }
            }
            Event::CData(t) => {
                if field.is_some() {
                    text.push_str(&t.xml_content(quick_xml::XmlVersion::default()));
                }
            }
            Event::GeneralRef(r) => {
                if field.is_some() {
                    text.push_str(&resolve_ref(&r));
                }
            }
            Event::End(e) => {
                let name = local_name(e.name().as_ref());
                if name == "entry" {
                    if let Some(done) = builder.take() {
                        if let Some(paper) = done.finish() {
                            papers.push(paper);
                        }
                    }
                    field = None;
                    continue;
                }
                let Some(active) = field.as_deref() else {
                    continue;
                };
                if active != name {
                    continue;
                }
                let value = std::mem::take(&mut text);
                field = None;
                if name == "totalResults" && builder.is_none() {
                    total = value.trim().parse::<u64>().ok();
                    continue;
                }
                let Some(b) = builder.as_mut() else { continue };
                match name.as_str() {
                    "id" => b.id_url = value.trim().to_string(),
                    "title" => b.title = value,
                    "summary" => b.summary = value,
                    "published" => {
                        b.published = Some(value.trim().chars().take(10).collect::<String>())
                            .filter(|v| !v.is_empty());
                    }
                    "updated" => {
                        b.updated = Some(value.trim().chars().take(10).collect::<String>())
                            .filter(|v| !v.is_empty());
                    }
                    "name" => {
                        let author = normalize(&value, 0);
                        if !author.is_empty() {
                            b.authors.push(author);
                        }
                    }
                    "comment" => b.comment = Some(value),
                    "journal_ref" => b.journal_ref = Some(value),
                    "doi" => b.doi = Some(value),
                    _ => {}
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    Ok((papers, total))
}

fn apply_link(e: &quick_xml::events::BytesStart<'_>, builder: &mut Option<Builder>) {
    let Some(b) = builder.as_mut() else { return };
    let mut rel = String::new();
    let mut href = String::new();
    let mut title = String::new();
    for attr in e.attributes().flatten() {
        match local_name(attr.key.as_ref()).as_str() {
            "rel" => rel = attr_value(&attr),
            "href" => href = attr_value(&attr),
            "title" => title = attr_value(&attr),
            _ => {}
        }
    }
    if href.is_empty() {
        return;
    }
    if rel == "alternate" {
        b.abs_url = Some(href);
    } else if title == "pdf" {
        b.pdf_url = Some(href);
    }
}

fn apply_category(e: &quick_xml::events::BytesStart<'_>, builder: &mut Option<Builder>) {
    let Some(b) = builder.as_mut() else { return };
    for attr in e.attributes().flatten() {
        if local_name(attr.key.as_ref()) == "term" {
            let term = attr_value(&attr);
            if !term.is_empty() {
                b.categories.push(term);
            }
            break;
        }
    }
}

fn apply_primary(e: &quick_xml::events::BytesStart<'_>, builder: &mut Option<Builder>) {
    let Some(b) = builder.as_mut() else { return };
    for attr in e.attributes().flatten() {
        if local_name(attr.key.as_ref()) == "term" {
            let term = attr_value(&attr);
            if !term.is_empty() {
                b.primary_category = Some(term);
            }
            break;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ArxivQuery {
    pub field: String,
    pub category: Option<String>,
    pub from_date: Option<String>,
    pub to_date: Option<String>,
    pub sort: String,
}

/// Query the arXiv API and return papers plus the reported total count.
///
/// A strict multi-word `AND` query is retried once with `OR` terms when it
/// comes back empty: over-constrained searches (a long query plus a category
/// and date filter) otherwise return nothing at all, which is worse than a
/// wider result set for the same filters.
pub async fn search_papers(
    client: &reqwest::Client,
    query: &str,
    q: &ArxivQuery,
    count: u32,
) -> Result<(Vec<ArxivPaper>, Option<u64>), EngineError> {
    let strict = build_query_with(
        &q.field,
        query,
        TermOp::And,
        q.category.as_deref(),
        q.from_date.as_deref(),
        q.to_date.as_deref(),
    );
    let (papers, total) = fetch_query(client, &strict, q, count).await?;
    if !papers.is_empty() {
        return Ok((papers, total));
    }
    let wider = build_query_with(
        &q.field,
        query,
        TermOp::Or,
        q.category.as_deref(),
        q.from_date.as_deref(),
        q.to_date.as_deref(),
    );
    if wider == strict {
        return Ok((papers, total));
    }
    gate().wait("arxiv").await;
    match fetch_query(client, &wider, q, count).await {
        Ok((retry, retry_total)) if !retry.is_empty() => Ok((retry, retry_total.or(total))),
        // The strict answer (empty but well-formed) wins over a retry error.
        _ => Ok((papers, total)),
    }
}

async fn fetch_query(
    client: &reqwest::Client,
    search_query: &str,
    q: &ArxivQuery,
    count: u32,
) -> Result<(Vec<ArxivPaper>, Option<u64>), EngineError> {
    let by_date = q.sort == "date";
    let params = [
        ("search_query", search_query.to_string()),
        ("start", "0".to_string()),
        ("max_results", count.clamp(1, 100).to_string()),
        (
            "sortBy",
            if by_date {
                "submittedDate"
            } else {
                "relevance"
            }
            .to_string(),
        ),
        (
            "sortOrder",
            if by_date { "descending" } else { "ascending" }.to_string(),
        ),
    ];
    let resp = client
        .get(ARXIV_API)
        .query(&params)
        .header("accept-language", crate::http::accept_language("en"))
        .send()
        .await
        .map_err(|e| EngineError::new("arxiv", e.to_string()))?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        return Err(crate::http::response_error("arxiv", &resp));
    }
    let body = resp
        .text()
        .await
        .map_err(|e| EngineError::new("arxiv", e.to_string()))?;
    let (mut papers, total) = parse_atom(&body)?;
    papers.truncate(count as usize);
    Ok((papers, total))
}

/// Compatibility wrapper returning plain `SearchResult` rows (used by `hf_search`).
pub async fn search(client: &reqwest::Client, query: &str, opts: &EngineOpts) -> EngineResult {
    let q = ArxivQuery {
        field: "all".to_string(),
        sort: "date".to_string(),
        ..Default::default()
    };
    let (papers, _total) = search_papers(client, query, &q, opts.count).await?;
    Ok(papers
        .into_iter()
        .map(|paper| {
            let authors = if paper.authors.is_empty() {
                None
            } else {
                Some(
                    paper
                        .authors
                        .iter()
                        .take(3)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", "),
                )
            };
            SearchResult {
                title: paper.title,
                url: paper.abs_url,
                snippet: paper.summary,
                engine: "arxiv".to_string(),
                published: paper.published,
                source: authors,
                stats: paper.primary_category.map(|c| format!("cat:{c}")),
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../../tests/fixtures/arxiv_atom.xml");
    const CAT_FIXTURE: &str = include_str!("../../tests/fixtures/arxiv_cat.xml");

    #[test]
    fn builds_field_scoped_query() {
        // Multi-word input becomes one clause per word so the category and date
        // filters that follow stay effective (arXiv drops the remainder of an
        // unquoted value).
        assert_eq!(
            build_query("title", "mixture of experts", None, None, None),
            "ti:mixture AND ti:of AND ti:experts"
        );
        assert_eq!(
            build_query("all", "transformers", None, None, None),
            "all:transformers"
        );
        assert_eq!(
            build_query(
                "all",
                "transformers",
                Some("cs.CL"),
                Some("2026-01-01"),
                Some("2026-12-17")
            ),
            "all:transformers AND cat:cs.CL AND submittedDate:[202601010000 TO 202612170000]"
        );
        assert_eq!(to_arxiv_date(Some("2026"), "x"), "202601010000");
        assert_eq!(to_arxiv_date(Some("2026-05"), "x"), "202605010000");
        assert_eq!(to_arxiv_date(None, "190001010000"), "190001010000");
    }

    #[test]
    fn multiword_terms_keep_category_filter_in_force() {
        // Regression: arXiv reads only the first word of an unquoted value and
        // dropped `AND cat:...` with it, so category-scoped search returned
        // every category.
        let q = build_query(
            "all",
            "retrieval augmented generation",
            Some("cs.IR"),
            None,
            None,
        );
        assert_eq!(
            q,
            "all:retrieval AND all:augmented AND all:generation AND cat:cs.IR"
        );
        let wider = build_query_with(
            "all",
            "retrieval augmented",
            TermOp::Or,
            Some("cs.IR"),
            None,
            None,
        );
        assert_eq!(wider, "all:retrieval OR all:augmented AND cat:cs.IR");
    }

    #[test]
    fn quoted_phrase_and_raw_expression_pass_through() {
        assert_eq!(
            build_query(
                "all",
                "\"retrieval augmented generation\"",
                Some("cs.IR"),
                None,
                None
            ),
            "all:\"retrieval augmented generation\" AND cat:cs.IR"
        );
        assert_eq!(build_query("all", "au:lecun", None, None, None), "au:lecun");
        // Boolean operators typed by the user are syntax, not terms.
        assert_eq!(
            build_query("all", "rust AND async", None, None, None),
            "all:rust AND all:async"
        );
        assert_eq!(build_query("all", "   ", None, None, None), "");
    }

    #[test]
    fn parses_atom_entries() {
        let (papers, total) = parse_atom(FIXTURE).expect("parse fixture");
        assert!(!papers.is_empty(), "expected entries in fixture");
        assert!(total.is_some(), "expected opensearch:totalResults");
        let first = &papers[0];
        assert!(!first.arxiv_id.is_empty());
        assert!(!first.title.is_empty());
        assert!(first.abs_url.starts_with("http"));
        assert!(!first.authors.is_empty());
        assert!(first.published.as_deref().is_some_and(|d| d.len() == 10));
        assert!(!first.categories.is_empty());
        assert!(first
            .pdf_url
            .as_deref()
            .is_some_and(|u| u.contains("/pdf/")));
    }

    #[test]
    fn parses_category_fixture() {
        let (papers, total) = parse_atom(CAT_FIXTURE).expect("parse fixture");
        assert!(!papers.is_empty());
        assert!(total.is_some());
        for paper in &papers {
            assert!(paper.categories.iter().any(|c| c.starts_with("cs.")));
        }
    }
}
