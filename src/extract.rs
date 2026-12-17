//! Page reader: fetch a URL, honour robots.txt, extract clean main content.
//!
//! Extraction uses `readability` (Apache-2.0) + `html2md` (MIT), with
//! JSON-LD (`application/ld+json`) and `<meta name="description">` fallbacks
//! when readability finds almost nothing. robots.txt is fetched once per
//! origin and cached for an hour; on robots-fetch errors we fail open
//! (documented). Set `FASTSEARCH_IGNORE_ROBOTS=1` to skip robots.
//!
//! Resilient chain: direct fetch → optional headless-Chrome JS render
//! (`--features browser`) → Wayback Machine snapshot → free Jina Reader.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use regex::Regex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::engines::wayback;
use crate::http::{client, USER_AGENT};

const MAX_BYTES: usize = 3_000_000;
const ROBOTS_TTL: Duration = Duration::from_secs(3600);

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct Page {
    /// URL that was read
    pub url: String,
    /// False when robots.txt disallows fetching the page
    pub allowed: bool,
    /// Page title (from <title>), if any
    pub title: String,
    /// Extracted clean text/markdown content
    pub content: String,
    /// Response content type (media type only)
    pub content_type: String,
    /// True when content was cut at max_chars
    pub truncated: bool,
    /// Error description, if the read failed
    pub error: Option<String>,
    /// Which path served the content: direct|browser|wayback|jina|none
    pub via: String,
    /// Wayback snapshot URL when via = wayback
    pub snapshot_url: Option<String>,
}

// ---------------------------------------------------------------------------
// robots.txt (minimal, fail-open)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct RobotsRules {
    /// (pattern, allow) — longest matching pattern wins; default allow.
    rules: Vec<(String, bool)>,
}

impl RobotsRules {
    fn parse(body: &str) -> Self {
        let mut rules = Vec::new();
        let mut current_agents: Vec<String> = Vec::new();
        let mut group_star = false;
        let mut group_started = false;
        for raw_line in body.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let key_low = key.trim().to_ascii_lowercase();
            let value = value.trim();
            match key_low.as_str() {
                "user-agent" => {
                    if group_started {
                        // A User-agent line after rules starts a new group.
                        current_agents.clear();
                        group_started = false;
                    }
                    current_agents.push(value.to_ascii_lowercase());
                    group_star = current_agents.iter().any(|a| a == "*");
                }
                "allow" | "disallow" => {
                    if current_agents.is_empty() {
                        continue;
                    }
                    group_started = true;
                    // Empty Disallow means "allow everything" for this group.
                    if group_star && !value.is_empty() {
                        rules.push((value.to_string(), key_low == "allow"));
                    }
                }
                _ => {}
            }
        }
        RobotsRules { rules }
    }

    fn path_allowed(&self, path_and_query: &str) -> bool {
        let mut best: Option<(usize, bool)> = None;
        for (pattern, allow) in &self.rules {
            if pattern_matches(pattern, path_and_query) {
                let len = pattern.len();
                if best.map(|(b, _)| len > b).unwrap_or(true) {
                    best = Some((len, *allow));
                }
            }
        }
        best.map(|(_, allow)| allow).unwrap_or(true)
    }
}

fn pattern_matches(pattern: &str, path: &str) -> bool {
    let (core, anchored) = match pattern.strip_suffix('$') {
        Some(stripped) => (stripped, true),
        None => (pattern, false),
    };
    if !core.contains('*') {
        return if anchored {
            path == core
        } else {
            path.starts_with(core)
        };
    }
    // Wildcard match: split on '*' and match segments in order.
    let parts: Vec<&str> = core.split('*').collect();
    let mut rest = path;
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 {
            if !rest.starts_with(part) {
                return false;
            }
            rest = &rest[part.len()..];
        } else {
            match rest.find(part) {
                Some(pos) => rest = &rest[pos + part.len()..],
                None => return false,
            }
        }
    }
    if anchored {
        let last = parts.last().copied().unwrap_or("");
        if last.is_empty() {
            return rest.is_empty() || core.ends_with('*');
        }
        return path.ends_with(last);
    }
    true
}

static ROBOTS_CACHE: OnceLock<Mutex<HashMap<String, (Instant, RobotsRules)>>> = OnceLock::new();

fn robots_cache() -> &'static Mutex<HashMap<String, (Instant, RobotsRules)>> {
    ROBOTS_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

async fn robots_allowed(client: &reqwest::Client, url: &str) -> bool {
    let Ok(parsed) = url::Url::parse(url) else {
        return true;
    };
    let Some(host) = parsed.host_str() else {
        return true;
    };
    let origin = format!("{}://{}", parsed.scheme(), host);
    let now = Instant::now();
    {
        let cache = robots_cache().lock().await;
        if let Some((fetched, rules)) = cache.get(&origin) {
            if now.duration_since(*fetched) < ROBOTS_TTL {
                return rules.path_allowed(&format!(
                    "{}?{}",
                    parsed.path(),
                    parsed.query().unwrap_or("")
                ));
            }
        }
    }
    let rules = match client
        .get(format!("{origin}/robots.txt"))
        .timeout(Duration::from_secs(5))
        .header("accept-language", crate::http::accept_language("en"))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            let ctype = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            if ctype.is_empty() || ctype.contains("text") {
                RobotsRules::parse(&resp.text().await.unwrap_or_default())
            } else {
                RobotsRules::default()
            }
        }
        // 404/403/network errors: fail open.
        _ => RobotsRules::default(),
    };
    let allowed = rules.path_allowed(&format!(
        "{}?{}",
        parsed.path(),
        parsed.query().unwrap_or("")
    ));
    robots_cache().lock().await.insert(origin, (now, rules));
    allowed
}

// ---------------------------------------------------------------------------
// Extraction
// ---------------------------------------------------------------------------

fn title_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<title[^>]*>(.*?)</title>").expect("title regex"))
}

pub fn page_title(html_text: &str) -> String {
    title_re()
        .captures(html_text)
        .and_then(|caps| caps.get(1))
        .map(|m| crate::docs_platforms::html_unescape(m.as_str()))
        .map(|t| t.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

/// Extract main content as clean markdown/text: readability → full-page
/// html2md → JSON-LD (`articleBody`/`description`/`text`) → meta description.
pub fn extract_content(html_text: &str, url: &str) -> String {
    let parsed_url = url::Url::parse(url).ok();
    let mut markdown = String::new();
    if let Some(parsed_url) = parsed_url.as_ref() {
        let mut bytes = html_text.as_bytes();
        if let Ok(product) = readability::extractor::extract(&mut bytes, parsed_url) {
            let html = if product.content.trim().is_empty() {
                html_text.to_string()
            } else {
                product.content
            };
            markdown = html2md::parse_html(&html).trim().to_string();
        }
    }
    if markdown.chars().count() < 40 {
        markdown = html2md::parse_html(html_text).trim().to_string();
    }
    // Static SSR payloads (JSON-LD) and meta descriptions often carry the
    // real text when readability only finds a JS shell or short boilerplate.
    if markdown.chars().count() < 200 {
        if let Some(ld) = json_ld_text(html_text) {
            if ld.chars().count() > markdown.chars().count() {
                markdown = ld;
            }
        }
    }
    if markdown.chars().count() < 80 {
        if let Some(desc) = meta_description(html_text) {
            if desc.chars().count() > markdown.chars().count() {
                markdown = desc;
            }
        }
    }
    normalize_blank_lines(&markdown)
}

fn json_ld_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?is)<script[^>]+type\s*=\s*["']application/ld\+json["'][^>]*>(.*?)</script>"#,
        )
        .expect("json-ld regex")
    })
}

fn meta_desc_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)<meta[^>]+(?:name|property)\s*=\s*["'](?:description|og:description|twitter:description)["'][^>]*content\s*=\s*["']([^"']+)["']"#)
            .expect("meta description regex")
    })
}

fn meta_desc_reversed_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)<meta[^>]+content\s*=\s*["']([^"']+)["'][^>]+(?:name|property)\s*=\s*["'](?:description|og:description|twitter:description)["']"#)
            .expect("meta description reversed regex")
    })
}

fn collect_ld_text(value: &serde_json::Value, out: &mut Vec<String>) {
    match value {
        serde_json::Value::Object(map) => {
            for key in ["articleBody", "description", "text"] {
                if let Some(text) = map.get(key).and_then(|v| v.as_str()) {
                    let text = text.trim();
                    if text.chars().count() >= 40 && !out.iter().any(|existing| existing == text) {
                        out.push(text.to_string());
                    }
                }
            }
            for (key, nested) in map {
                if !matches!(key.as_str(), "articleBody" | "description" | "text") {
                    collect_ld_text(nested, out);
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_ld_text(item, out);
            }
        }
        _ => {}
    }
}

/// Extract textual fields from `application/ld+json` blocks (Article,
/// BreadcrumbList, Organization, ...). Returns `None` when nothing useful is
/// found.
pub fn json_ld_text(html: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for caps in json_ld_re().captures_iter(html) {
        let raw = caps.get(1).map(|m| m.as_str()).unwrap_or("").trim();
        if raw.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) {
            collect_ld_text(&value, &mut parts);
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn meta_description(html: &str) -> Option<String> {
    let cap = meta_desc_re()
        .captures(html)
        .or_else(|| meta_desc_reversed_re().captures(html))?;
    let text = cap.get(1)?.as_str();
    let text = crate::docs_platforms::html_unescape(text);
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (text.chars().count() >= 40).then_some(text)
}

/// Heuristic: does the static HTML look like a client-rendered (JS) shell
/// whose meaningful content only appears after hydration? Used to decide
/// whether to fall back to the optional headless-browser renderer.
pub fn looks_like_js_shell(html: &str, extracted: &str) -> bool {
    let text_chars = extracted.chars().count();
    if text_chars >= 600 {
        return false;
    }
    let lower = html.to_ascii_lowercase();
    let markers = [
        "id=\"root\"",
        "id='root'",
        "id=\"app\"",
        "id='app'",
        "id=\"__next\"",
        "id='__next'",
        "id=\"__nuxt\"",
        "id='__nuxt'",
        "__next_data__",
        "ng-version",
        "data-reactroot",
        "window.__initial_state__",
        "enable javascript",
        "включите javascript",
    ];
    let marker_hit = markers.iter().any(|m| lower.contains(m));
    let scripts = lower.matches("<script").count();
    (text_chars < 250 && (marker_hit || scripts >= 3)) || (text_chars < 60 && html.len() > 1500)
}

fn normalize_blank_lines(text: &str) -> String {
    static RE3: OnceLock<Regex> = OnceLock::new();
    let re3 = RE3.get_or_init(|| Regex::new(r"\n{3,}").expect("newlines regex"));
    re3.replace_all(text, "\n\n").trim().to_string()
}

fn take_chars(text: &str, max_chars: usize) -> (String, bool) {
    let count = text.chars().count();
    if count <= max_chars {
        (text.to_string(), false)
    } else {
        let cut: String = text.chars().take(max_chars).collect();
        (cut, true)
    }
}

/// Fetch `url` directly and extract content (robots.txt honoured).
pub async fn read_page(url: &str, max_chars: usize) -> Page {
    let trimmed = url.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Page {
            url: trimmed.to_string(),
            allowed: true,
            error: Some("url must start with http:// or https://".to_string()),
            via: "none".to_string(),
            ..Default::default()
        };
    }
    let Ok(parsed) = url::Url::parse(trimmed) else {
        return Page {
            url: trimmed.to_string(),
            allowed: true,
            error: Some("invalid url".to_string()),
            via: "none".to_string(),
            ..Default::default()
        };
    };
    if parsed.host_str().unwrap_or("").is_empty() {
        return Page {
            url: trimmed.to_string(),
            allowed: true,
            error: Some("invalid url".to_string()),
            via: "none".to_string(),
            ..Default::default()
        };
    }

    let http = client("en");
    if std::env::var("FASTSEARCH_IGNORE_ROBOTS").as_deref() != Ok("1")
        && !robots_allowed(http, trimmed).await
    {
        return Page {
            url: trimmed.to_string(),
            allowed: false,
            error: Some("disallowed by robots.txt".to_string()),
            via: "none".to_string(),
            ..Default::default()
        };
    }

    let resp = match http
        .get(trimmed)
        .header("accept-language", crate::http::accept_language("en"))
        .timeout(Duration::from_secs(15))
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(err) => {
            return Page {
                url: trimmed.to_string(),
                allowed: true,
                error: Some(err.to_string()),
                via: "none".to_string(),
                ..Default::default()
            }
        }
    };
    let status = resp.status();
    if !status.is_success() {
        return Page {
            url: trimmed.to_string(),
            allowed: true,
            error: Some(format!("HTTP {}", status.as_u16())),
            via: "none".to_string(),
            ..Default::default()
        };
    }
    let full_ctype = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let content_type = full_ctype
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if !content_type.is_empty()
        && !["html", "xml", "text", "xhtml"]
            .iter()
            .any(|kind| content_type.contains(kind))
    {
        return Page {
            url: trimmed.to_string(),
            allowed: true,
            content_type: content_type.clone(),
            error: Some(format!("unsupported content-type: {content_type}")),
            via: "none".to_string(),
            ..Default::default()
        };
    }
    let body = match resp.text().await {
        Ok(body) => body,
        Err(err) => {
            return Page {
                url: trimmed.to_string(),
                allowed: true,
                content_type,
                error: Some(err.to_string()),
                via: "none".to_string(),
                ..Default::default()
            }
        }
    };
    let body = truncate_bytes(&body, MAX_BYTES);
    let title = page_title(body);
    let is_plain_text = content_type.starts_with("text/plain")
        || content_type == "text/markdown"
        || content_type == "application/json"
        || content_type == "text/csv";
    let extracted = if is_plain_text {
        body.trim().to_string()
    } else {
        extract_content(body, trimmed)
    };
    let (content, truncated) = take_chars(&extracted, max_chars);
    let error = if content.is_empty() {
        Some("no extractable content".to_string())
    } else {
        None
    };
    Page {
        url: trimmed.to_string(),
        allowed: true,
        title,
        content,
        content_type,
        truncated,
        error,
        via: "direct".to_string(),
        snapshot_url: None,
    }
}

fn truncate_bytes(text: &str, limit: usize) -> &str {
    if text.len() <= limit {
        return text;
    }
    let mut end = limit;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Fetch a page with provider fallback: direct → (optional) headless browser
/// render for JS shells → Wayback → Jina Reader.
///
/// Title and text for a headless-browser render: readability/html2md over the
/// hydrated main container, then JSON-LD/meta fallbacks; if readability still
/// yields too little while the browser's visible `innerText` is substantial
/// (e.g. an unusual layout), the visible text is used as a rescue fallback.
pub fn extract_rendered(rendered: &crate::browser::Rendered, url: &str) -> (String, String) {
    let title = if rendered.title.is_empty() {
        page_title(&rendered.html)
    } else {
        rendered.title.clone()
    };
    let extracted = extract_content(&rendered.html, url);
    let ext_len = extracted.trim().chars().count();
    let text_len = rendered.text.trim().chars().count();
    let content = if ext_len < 400 && text_len >= 120 && text_len > ext_len {
        rendered.text.trim().to_string()
    } else {
        extracted
    };
    (title, content)
}

/// Each path is tried only when the previous one yields no usable content, so
/// a blocked/down/JS-only origin still returns something usable when the page
/// is renderable, archived, or readable through the free Jina Reader endpoint.
/// `render: Some(true)` forces JS rendering (when built with `--features
/// browser` and `FASTSEARCH_BROWSER` is not `off`), `Some(false)` disables it
/// for this call, `None` follows the env policy (auto: only empty/short HTML).
/// The `via` field reports which path served the content.
pub async fn read_page_resilient(url: &str, max_chars: usize, render: Option<bool>) -> Page {
    let direct = read_page(url, max_chars).await;

    let html_like = direct.content_type.is_empty()
        || direct.content_type.contains("html")
        || direct.content_type.contains("xhtml")
        || direct.content_type == "text/plain";
    let short_static = direct.content.chars().count() < 250;
    let can_render = direct.allowed
        && html_like
        && crate::browser::should_render(render)
        && (crate::browser::force_render(render) || short_static);
    if can_render {
        match crate::browser::render(url, crate::browser::timeout()).await {
            Ok(rendered) => {
                let (title, extracted) = extract_rendered(&rendered, url);
                let (content, truncated) = take_chars(&extracted, max_chars);
                if !content.is_empty() {
                    return Page {
                        url: url.to_string(),
                        allowed: true,
                        title,
                        content,
                        content_type: "text/html".to_string(),
                        truncated,
                        error: None,
                        via: "browser".to_string(),
                        snapshot_url: None,
                    };
                }
            }
            Err(err) => {
                if crate::browser::trace_enabled() {
                    eprintln!("[fastsearch] browser render failed for {url}: {err}");
                }
            }
        }
    }

    if !direct.content.is_empty() {
        return direct;
    }

    // 1) Wayback Machine snapshot of the same URL.
    let http = client("en");
    if let Ok(Some(snapshot)) = wayback::closest(http, url, None).await {
        if !snapshot.url.is_empty() {
            let mut archived = read_page(&snapshot.url, max_chars).await;
            if !archived.content.is_empty() {
                archived.via = "wayback".to_string();
                archived.snapshot_url = Some(snapshot.url.clone());
                return archived;
            }
        }
    }

    // 2) Free Jina Reader endpoint (keyless, rate-limited).
    if let Ok(resp) = client("en")
        .get(format!("https://r.jina.ai/{url}"))
        .header("user-agent", USER_AGENT)
        .timeout(Duration::from_secs(25))
        .send()
        .await
    {
        if resp.status().is_success() {
            if let Ok(text) = resp.text().await {
                let text = text.trim().to_string();
                if !text.is_empty() {
                    let (content, truncated) = take_chars(&text, max_chars);
                    return Page {
                        url: url.to_string(),
                        allowed: true,
                        title: String::new(),
                        content,
                        content_type: "text/markdown".to_string(),
                        truncated,
                        error: None,
                        via: "jina".to_string(),
                        snapshot_url: None,
                    };
                }
            }
        }
    }

    let mut out = direct;
    out.via = "none".to_string();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robots_rules_basic() {
        let rules =
            RobotsRules::parse("User-agent: *\nDisallow: /private/\nAllow: /private/open\n");
        assert!(rules.path_allowed("/docs/intro"));
        assert!(!rules.path_allowed("/private/secret"));
        assert!(rules.path_allowed("/private/open/page"));
    }

    #[test]
    fn robots_rules_empty_disallow() {
        let rules = RobotsRules::parse("User-agent: *\nDisallow:\n");
        assert!(rules.path_allowed("/anything"));
    }

    #[test]
    fn extracts_article_content() {
        let html = r#"<html><head><title>Test Article</title></head><body>
            <article><h1>Heading</h1><p>This is the first paragraph with enough text to be considered real content by the extractor.</p>
            <p>Second paragraph adds more useful information about the topic at hand.</p></article>
            <footer>footer stuff</footer></body></html>"#;
        let content = extract_content(html, "https://example.org/article");
        assert!(content.contains("first paragraph"));
        assert!(!content.is_empty());
    }

    #[test]
    fn page_title_decodes_entities() {
        assert_eq!(
            page_title("<html><head><title>A &amp; B — Docs</title></head></html>"),
            "A & B — Docs"
        );
    }

    #[test]
    fn extracts_json_ld_when_readability_finds_nothing() {
        let html = r#"<html><head><script type="application/ld+json">{"@context":"https://schema.org","@type":"Article","headline":"T","articleBody":"This is the full article body stored in JSON-LD for the static page, long enough to be detected."}</script></head><body><div id="root"></div><script src="/app.js"></script><script src="/chunk.js"></script></body></html>"#;
        let content = extract_content(html, "https://example.org/a");
        assert!(content.contains("full article body"), "content={content}");
    }

    #[test]
    fn falls_back_to_meta_description() {
        let html = r#"<html><head><meta name="description" content="A concise page description that is long enough to be used as fallback content when readability extracts nothing useful."></head><body><div id="app"></div></body></html>"#;
        let content = extract_content(html, "https://example.org/");
        assert!(
            content.contains("concise page description"),
            "content={content}"
        );
    }

    #[test]
    fn extract_rendered_prefers_main_html_and_rescues_with_visible_text() {
        let good = crate::browser::Rendered {
            html: r#"<main><h1>Docs Title</h1><p>This paragraph is long enough for readability to extract clean markdown content from the hydrated main container.</p></main>"#.to_string(),
            title: "Docs Title".to_string(),
            text: "Docs Title\nThis paragraph is long enough for readability to extract clean markdown content from the hydrated main container.".to_string(),
            picked: "main".to_string(),
            waited_ms: 0,
        };
        let (title, content) = extract_rendered(&good, "https://example.org/docs");
        assert_eq!(title, "Docs Title");
        assert!(content.contains("Docs Title"), "content={content}");
        assert!(
            content.contains("hydrated main container"),
            "content={content}"
        );

        // Readability gives up on the odd markup, but the browser's visible
        // innerText is substantial → rescue fallback; title comes from <title>.
        let bare = crate::browser::Rendered {
            html: "<html><head><title>From HTML</title></head><body><div></div></body></html>".to_string(),
            title: String::new(),
            text: "Visible text that the browser extracted with innerText, long enough to be used as a rescue fallback when readability gives up on the odd markup.".to_string(),
            picked: "body".to_string(),
            waited_ms: 0,
        };
        let (title, content) = extract_rendered(&bare, "https://example.org/x");
        assert_eq!(title, "From HTML");
        assert!(content.contains("Visible text"), "content={content}");
    }

    #[test]
    fn detects_js_only_shell_pages() {
        let shell = r#"<html><body><div id="root"></div><script src="/a.js"></script><script src="/b.js"></script><script src="/c.js"></script></body></html>"#;
        assert!(looks_like_js_shell(shell, "Enable JavaScript"));
        let article = "<html><body><article><p>Static content</p></article></body></html>";
        assert!(!looks_like_js_shell(article, &"word ".repeat(150)));
    }
}
