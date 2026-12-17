//! Optional JS rendering via headless Chrome/Chromium over CDP
//! (`--features browser`, crate `chromiumoxide`).
//!
//! Why this design:
//! * **chromiumoxide** is the most mature async (tokio) CDP client in Rust,
//!   uses a system Chrome/Chromium/Edge (no Node, no WebDriver, no bundled
//!   browser) and is MIT/Apache-2.0.
//! * Alternatives: `headless_chrome` has a blocking API (needs
//!   `spawn_blocking`); `fantoccini`/`thirtyfour` need a matching
//!   chromedriver/geckodriver; `wry`/WebKit needs a GUI main thread;
//!   `rquickjs`/`boa_engine` have no DOM/layout and cannot render real SPAs;
//!   Servo/Blitz are not production-ready for arbitrary sites.
//! * The browser is launched lazily once and reused; tabs are limited by a
//!   semaphore (`FASTSEARCH_BROWSER_TABS`, default 1). On a render error or
//!   timeout the browser is reset (dropping it kills the child process), and
//!   callers fall back to static HTML / Wayback / Jina, so JS rendering is
//!   always best-effort and never breaks a request.
//!
//! Speed/capture optimisations:
//! * **Page pool**: tabs are kept and navigated again instead of creating and
//!   closing a target on every render (~30–60 ms saved per render, measured on
//!   Chrome 159: `new_page` 30–58 ms vs `goto` on a reused tab 7–16 ms). A
//!   poisoned tab (navigation/eval error) is closed and the request retried
//!   once on a fresh tab, without restarting the browser.
//! * **Adaptive wait instead of a fixed sleep**: one in-page promise waits
//!   until visible text appears and stops changing (~100 ms of quiet, max
//!   `FASTSEARCH_BROWSER_WAIT_MS`, default 1000 ms; an empty `#root/#app/#__next`
//!   keeps waiting). Ready pages complete after ~110–130 ms (was a flat
//!   400 ms), slow SPA hydration up to the max is still captured.
//! * **Resource blocking**: fonts, audio/video and known analytics/ad/tracker
//!   hosts are blocked via `Network.setBlockedURLs` (plus
//!   `--disable-remote-fonts`); images were already disabled.
//! * **Main-content capture in the page**: the same single `evaluate` call
//!   picks the best content container (`main`, `[role=main]`, `article`,
//!   common docs selectors…), strips scripts/styles/nav/aside/footer/etc.,
//!   and returns its HTML together with `document.title` and its visible
//!   `innerText` — less HTML to serialise and a rescue fallback when
//!   readability finds too little.

use std::path::PathBuf;
use std::time::Duration;

/// Browser policy from `FASTSEARCH_BROWSER` (only meaningful when built with
/// `--features browser`; without the feature the module is a no-op).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrowserMode {
    /// Never use the browser (hard kill switch).
    Off,
    /// Render only pages that look like a JS-only shell or came back empty.
    Auto,
    /// Always render `read_page` pages (and try harder in docs deep search).
    On,
}

/// Result of rendering one page in headless Chrome.
#[derive(Clone, Debug, Default)]
pub struct Rendered {
    /// Hydrated HTML of the main content container (boilerplate stripped);
    /// falls back to `<body>` when no reliable container was found.
    pub html: String,
    /// `document.title` after hydration.
    pub title: String,
    /// Visible text (`innerText`) of the chosen container, for rescue fallbacks
    /// when readability-style extraction yields too little.
    pub text: String,
    /// Selector that matched the container (`body` when nothing reliable did).
    pub picked: String,
    /// Milliseconds spent waiting for the content to settle after `load`.
    pub waited_ms: u64,
}

pub fn parse_mode(raw: &str) -> BrowserMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => BrowserMode::Auto,
        "on" | "1" | "true" | "yes" | "force" => BrowserMode::On,
        _ => BrowserMode::Off,
    }
}

pub fn mode_from_env() -> BrowserMode {
    if !cfg!(feature = "browser") {
        return BrowserMode::Off;
    }
    match std::env::var("FASTSEARCH_BROWSER") {
        Ok(raw) if !raw.trim().is_empty() => parse_mode(&raw),
        _ => BrowserMode::Auto,
    }
}

/// May the browser stage run for this request? `render: false` disables it;
/// `FASTSEARCH_BROWSER=off` is a hard kill switch; in builds without the
/// `browser` feature it is always off.
pub fn should_render(flag: Option<bool>) -> bool {
    if flag == Some(false) || !cfg!(feature = "browser") {
        return false;
    }
    mode_from_env() != BrowserMode::Off
}

/// Force rendering even when the static content looks non-empty
/// (`render: true` or `FASTSEARCH_BROWSER=on`).
pub fn force_render(flag: Option<bool>) -> bool {
    should_render(flag) && (flag == Some(true) || mode_from_env() == BrowserMode::On)
}

/// Automatic JS-render fallback for `docs_deep` pages (no per-request flag):
/// enabled when the feature is built and the policy is auto/on.
pub fn docs_enabled() -> bool {
    cfg!(feature = "browser") && mode_from_env() != BrowserMode::Off
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// Total render timeout per page (`FASTSEARCH_BROWSER_TIMEOUT_MS`, default 15 s).
pub fn timeout() -> Duration {
    Duration::from_millis(env_u64("FASTSEARCH_BROWSER_TIMEOUT_MS", 15_000).clamp(2_000, 60_000))
}

/// Maximum time to wait after `load` for visible content to appear and settle
/// (`FASTSEARCH_BROWSER_WAIT_MS`, default 1000 ms, ≤ 5000; 0 = don't wait).
/// The wait ends early (~100 ms of no text growth), so ready pages are fast
/// while slow SPA hydration is still captured.
pub fn wait_after_load() -> Duration {
    Duration::from_millis(env_u64("FASTSEARCH_BROWSER_WAIT_MS", 1_000).min(5_000))
}

/// How many JS-shell pages `docs_deep` may render per query
/// (`FASTSEARCH_BROWSER_MAX_RENDERS`, default 2; 0 disables docs rendering).
pub fn max_docs_renders() -> usize {
    env_u64("FASTSEARCH_BROWSER_MAX_RENDERS", 2).min(20) as usize
}

/// Number of concurrent browser tabs / pooled pages (`FASTSEARCH_BROWSER_TABS`, 1–4).
#[cfg(feature = "browser")]
fn max_tabs() -> usize {
    env_u64("FASTSEARCH_BROWSER_TABS", 1).clamp(1, 4) as usize
}

/// Whether render diagnostics should be printed to stderr
/// (`FASTSEARCH_BROWSER_TRACE=1|on|true`).
pub fn trace_enabled() -> bool {
    matches!(
        std::env::var("FASTSEARCH_BROWSER_TRACE").ok().as_deref(),
        Some("1" | "on" | "true")
    )
}

/// Analytics/ad/tracker hosts that never contribute page content.
#[cfg(feature = "browser")]
const BLOCK_HOSTS: &[&str] = &[
    "*.google-analytics.com",
    "*.googletagmanager.com",
    "*.doubleclick.net",
    "*.googlesyndication.com",
    "*.googleadservices.com",
    "*.facebook.net",
    "*.hotjar.com",
    "*.hotjar.io",
    "*.clarity.ms",
    "*.segment.io",
    "*.segment.com",
    "*.mixpanel.com",
    "*.amplitude.com",
    "*.posthog.com",
    "*.sentry.io",
    "*.intercom.io",
    "*.intercomcdn.com",
    "*.hubspot.com",
    "*.criteo.com",
    "*.taboola.com",
    "*.outbrain.com",
    "mc.yandex.ru",
    "mc.yandex.com",
    "*.top-fwz1.mail.ru",
];

/// URLPattern list for `Network.setBlockedURLs`: fonts, audio/video (text
/// extraction never needs them) and tracker hosts. `FASTSEARCH_BROWSER_BLOCK=off`
/// disables all blocking; `FASTSEARCH_BROWSER_BLOCK_EXTRA` adds comma-separated
/// URLPatterns.
#[cfg(feature = "browser")]
fn block_patterns() -> Vec<String> {
    if matches!(
        std::env::var("FASTSEARCH_BROWSER_BLOCK")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("off" | "0" | "false" | "no")
    ) {
        return Vec::new();
    }
    let mut out: Vec<String> = [
        "*://*:*/*.woff2",
        "*://*:*/*.woff",
        "*://*:*/*.ttf",
        "*://*:*/*.otf",
        "*://*:*/*.eot",
        "*://*:*/*.mp4",
        "*://*:*/*.webm",
        "*://*:*/*.mov",
        "*://*:*/*.mp3",
        "*://*:*/*.m4a",
        "*://*:*/*.ogg",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    for host in BLOCK_HOSTS {
        out.push(format!("*://{host}/*"));
    }
    if let Ok(extra) = std::env::var("FASTSEARCH_BROWSER_BLOCK_EXTRA") {
        for pat in extra.split(',') {
            let pat = pat.trim();
            if !pat.is_empty() {
                out.push(pat.to_string());
            }
        }
    }
    out
}

/// Explicit Chrome/Chromium executable override (`FASTSEARCH_CHROME_PATH`,
/// falling back to the `CHROME` env var). When absent, chromiumoxide's own
/// detection is used (PATH + usual macOS/Windows/Linux install paths).
pub fn chrome_path() -> Option<PathBuf> {
    for key in ["FASTSEARCH_CHROME_PATH", "CHROME"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let path = PathBuf::from(trimmed);
                if path.exists() {
                    return Some(path);
                }
            }
        }
    }
    None
}

/// Human-readable availability for diagnostics: `Some("browser ...")` or None.
pub fn status() -> Option<String> {
    if !cfg!(feature = "browser") {
        return None;
    }
    let mode = mode_from_env();
    if mode == BrowserMode::Off {
        return Some("off".to_string());
    }
    let path = chrome_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "auto-detect".to_string());
    Some(format!("mode={mode:?}, chrome={path}"))
}

/// Start the browser and one pooled tab in the background so the first render
/// does not pay Chrome's launch (~0.8–1 s). Opt-in: `FASTSEARCH_BROWSER_PREWARM=1`
/// (only with `--features browser` and `FASTSEARCH_BROWSER` not `off`).
pub fn maybe_prewarm() {
    if !cfg!(feature = "browser") || mode_from_env() == BrowserMode::Off {
        return;
    }
    if !matches!(
        std::env::var("FASTSEARCH_BROWSER_PREWARM")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "on" | "true" | "yes")
    ) {
        return;
    }
    tokio::spawn(async {
        let _ = prewarm().await;
    });
}

/// Launch Chrome and prepare one pooled tab ahead of the first render.
#[cfg(feature = "browser")]
pub async fn prewarm() -> Result<(), String> {
    imp::prewarm().await
}

/// No-op without the `browser` feature.
#[cfg(not(feature = "browser"))]
pub async fn prewarm() -> Result<(), String> {
    Ok(())
}

/// Render `url` in headless Chrome and return the hydrated main content.
/// Without the `browser` feature this returns an error immediately.
#[cfg(feature = "browser")]
pub async fn render(url: &str, budget: Duration) -> Result<Rendered, String> {
    imp::render(url, budget).await
}

#[cfg(not(feature = "browser"))]
pub async fn render(_url: &str, _budget: Duration) -> Result<Rendered, String> {
    Err("browser feature is not enabled (build with --features browser)".to_string())
}

/// Convenience wrapper returning only the hydrated HTML.
#[cfg(feature = "browser")]
pub async fn render_html(url: &str, budget: Duration) -> Result<String, String> {
    render(url, budget).await.map(|r| r.html)
}

/// Convenience wrapper returning only the hydrated HTML.
#[cfg(not(feature = "browser"))]
pub async fn render_html(_url: &str, _budget: Duration) -> Result<String, String> {
    Err("browser feature is not enabled (build with --features browser)".to_string())
}

#[cfg(feature = "browser")]
mod imp {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::time::Instant;

    use chromiumoxide::browser::{Browser, BrowserConfig};
    use chromiumoxide::cdp::browser_protocol::network::{
        BlockPattern, EnableParams, SetBlockedUrLsParams,
    };
    use chromiumoxide::cdp::js_protocol::runtime::EvaluateParams;
    use chromiumoxide::page::Page;
    use futures::StreamExt;
    use serde::Deserialize;
    use tokio::sync::{Mutex, Semaphore};

    struct Running {
        browser: Arc<Browser>,
        handler: tokio::task::JoinHandle<()>,
        profile: PathBuf,
        /// Reusable tabs (bounded by `max_tabs()`), guarded by a short std mutex.
        pages: std::sync::Mutex<Vec<Page>>,
    }

    static RUNNING: OnceLock<Mutex<Option<Running>>> = OnceLock::new();
    static LAUNCH: Mutex<()> = Mutex::const_new(());
    static TABS: OnceLock<Semaphore> = OnceLock::new();
    static LAUNCH_SEQ: AtomicU64 = AtomicU64::new(0);

    /// chromiumoxide defaults to a single shared profile dir
    /// (`$TMPDIR/chromiumoxide-runner`). That makes launches collide whenever
    /// another instance (second server, leftover process, fast reset/relaunch)
    /// still holds `SingletonLock`, and Chrome aborts. Use a unique profile
    /// per launch instead and remove it when the browser is reset.
    fn new_profile_dir() -> Result<PathBuf, String> {
        let seq = LAUNCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("fastsearch-chrome-{}-{seq}", std::process::id()));
        // Remove leftovers of our own previous launch (e.g. after a crash).
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).map_err(|e| format!("browser profile dir: {e}"))?;
        Ok(dir)
    }

    fn running() -> &'static Mutex<Option<Running>> {
        RUNNING.get_or_init(|| Mutex::new(None))
    }

    fn tabs() -> &'static Semaphore {
        TABS.get_or_init(|| Semaphore::new(max_tabs()))
    }

    fn no_sandbox() -> bool {
        matches!(
            std::env::var("FASTSEARCH_BROWSER_NO_SANDBOX")
                .ok()
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        )
    }

    async fn ensure_browser() -> Result<Arc<Browser>, String> {
        let _launch = LAUNCH.lock().await;
        {
            let mut guard = running().lock().await;
            if let Some(r) = guard.as_ref() {
                if !r.handler.is_finished() {
                    return Ok(r.browser.clone());
                }
                // The connection handler is gone (browser crashed, transport
                // closed, runtime gone): drop the stale handle and relaunch.
                if let Some(stale) = guard.take() {
                    stale.handler.abort();
                    let _ = std::fs::remove_dir_all(&stale.profile);
                }
            }
        }
        let profile = new_profile_dir()?;
        let mut builder = BrowserConfig::builder()
            .user_data_dir(&profile)
            .request_timeout(timeout())
            .window_size(1280, 900)
            .arg("--hide-scrollbars")
            .arg("--mute-audio")
            // Text extraction does not need images, remote fonts or media.
            .arg("--blink-settings=imagesEnabled=false")
            .arg("--disable-remote-fonts")
            .arg("--no-pings")
            .arg("--disable-component-update")
            .arg("--disable-domain-reliability")
            .arg("--disable-background-networking")
            .arg("--disable-blink-features=AutomationControlled");
        if let Some(path) = chrome_path() {
            builder = builder.chrome_executable(path);
        }
        if no_sandbox() {
            builder = builder.no_sandbox();
        }
        let config = match builder.build() {
            Ok(config) => config,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&profile);
                return Err(format!("browser config: {e}"));
            }
        };
        let (browser, mut handler) = match Browser::launch(config).await {
            Ok(pair) => pair,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&profile);
                return Err(format!("browser launch: {e}"));
            }
        };
        let handle = tokio::spawn(async move {
            while let Some(event) = handler.next().await {
                if event.is_err() {
                    break;
                }
            }
        });
        let browser = Arc::new(browser);
        *running().lock().await = Some(Running {
            browser: browser.clone(),
            handler: handle,
            profile,
            pages: std::sync::Mutex::new(Vec::new()),
        });
        Ok(browser)
    }

    async fn reset_browser() {
        let taken = running().lock().await.take();
        if let Some(running) = taken {
            running.handler.abort();
            let profile = running.profile.clone();
            if let Ok(mut pages) = running.pages.lock() {
                pages.clear();
            }
            // Dropping Arc<Browser> runs Browser::drop, which kills the child process.
            drop(running);
            // Give the child a moment to exit, then remove the temporary profile.
            tokio::time::sleep(Duration::from_millis(50)).await;
            let _ = std::fs::remove_dir_all(&profile);
        }
    }

    /// Configure a fresh tab: block fonts/media/trackers via CDP. Done once per
    /// pooled tab (URL blocking survives cross-origin navigations in the tab).
    async fn configure_page(page: &Page) {
        let patterns = block_patterns();
        if patterns.is_empty() {
            return;
        }
        if page.execute(EnableParams::default()).await.is_err() {
            return;
        }
        let params = SetBlockedUrLsParams {
            url_patterns: Some(
                patterns
                    .into_iter()
                    .map(|p| BlockPattern::new(p, true))
                    .collect(),
            ),
        };
        let _ = page.execute(params).await;
    }

    async fn create_page(browser: &Browser) -> Result<Page, String> {
        let page = browser
            .new_page("about:blank")
            .await
            .map_err(|e| format!("browser new page: {e}"))?;
        configure_page(&page).await;
        Ok(page)
    }

    /// Return a healthy tab to the pool; gives it back only when the pool is
    /// full or the browser was reset, so the caller can close it.
    async fn checkin(page: Page) -> Option<Page> {
        let guard = running().lock().await;
        let Some(r) = guard.as_ref() else {
            return Some(page);
        };
        let mut pool = match r.pages.lock() {
            Ok(p) => p,
            Err(_) => return Some(page),
        };
        if pool.len() < max_tabs() {
            pool.push(page);
            None
        } else {
            Some(page)
        }
    }

    #[derive(Deserialize)]
    struct RawRendered {
        title: String,
        html: String,
        #[serde(default)]
        text: String,
        #[serde(default)]
        picked: String,
        #[serde(default)]
        waited_ms: u64,
    }

    struct PageFailure {
        message: String,
        /// The browser/renderer itself may be unhealthy (not a plain navigation
        /// error such as DNS/connection failure of the target site).
        fatal: bool,
    }

    /// Errors that mean the CDP transport/target itself is broken (as opposed
    /// to a navigation error of the target site, which must not reset Chrome).
    fn is_transport_error(err: &str) -> bool {
        let e = err.to_ascii_lowercase();
        [
            "receiver is gone",
            "send failed",
            "channel closed",
            "websocket",
            "broken pipe",
            "not connected",
            "connection closed",
            "browser closed",
            "target closed",
            "session closed",
            "no such target",
        ]
        .iter()
        .any(|needle| e.contains(needle))
    }

    /// A client-side redirect/soft navigation destroyed the JS context while
    /// we were evaluating the settle/extract script; the new document needs a
    /// moment, but the tab itself is fine.
    fn is_context_destroyed(err: &str) -> bool {
        let e = err.to_ascii_lowercase();
        [
            "context was destroyed",
            "cannot find context",
            "cannot find default execution context",
            "inspected target navigated",
            "navigated or closed",
        ]
        .iter()
        .any(|needle| e.contains(needle))
    }

    async fn render_on_page(
        page: &Page,
        url: &str,
        eval: &EvaluateParams,
    ) -> Result<RawRendered, PageFailure> {
        if let Err(err) = page.goto(url).await {
            let message = format!("browser goto: {err}");
            // ERR_ABORTED usually means a redirect/client-side navigation
            // replaced the document before `load`; let the new one settle.
            if message.to_ascii_lowercase().contains("err_aborted") {
                tokio::time::sleep(Duration::from_millis(150)).await;
            } else {
                return Err(PageFailure {
                    fatal: is_transport_error(&message),
                    message,
                });
            }
        }
        let mut last_error = String::new();
        for attempt in 0..3 {
            match page.evaluate(eval.clone()).await {
                Ok(result) => match result.into_value::<RawRendered>() {
                    Ok(raw) => return Ok(raw),
                    Err(e) => {
                        last_error = format!("browser extract value: {e}");
                        break;
                    }
                },
                Err(e) => {
                    let message = format!("browser extract: {e}");
                    if is_context_destroyed(&message) && attempt < 2 {
                        tokio::time::sleep(Duration::from_millis(120)).await;
                        last_error = message;
                        continue;
                    }
                    last_error = message;
                    break;
                }
            }
        }
        Err(PageFailure {
            fatal: !is_context_destroyed(&last_error),
            message: last_error,
        })
    }

    /// Wait for content to settle, then extract the main container — all in one
    /// in-page async IIFE (one CDP round-trip).
    const RENDER_JS: &str = r##"(async () => {
  const maxWait = __MAX_WAIT__;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const MIN_LONG = 200, QUIET_LONG = 100, QUIET_SHORT = 300;
  const ROOT = '#root,#app,#__next,#__nuxt,[data-reactroot]';
  const textLen = () => {
    const b = document.body;
    if (!b) return 0;
    const t = b.innerText;
    return t ? t.trim().length : 0;
  };
  const rootEmpty = () => {
    const r = document.querySelector(ROOT);
    return !!r && r.children.length === 0 && !(r.innerText || '').trim();
  };
  const started = performance.now();
  let last = textLen();
  let changed = started;
  if (maxWait > 0) {
    while (true) {
      await sleep(25);
      const len = textLen();
      if (len !== last) { last = len; changed = performance.now(); }
      const stable = performance.now() - changed;
      if (!rootEmpty()) {
        if (last >= MIN_LONG && stable >= QUIET_LONG) break;
        if (last > 0 && last < MIN_LONG && stable >= QUIET_SHORT) break;
      }
      if (performance.now() - started >= maxWait) break;
    }
  }
  const waitedMs = Math.round(performance.now() - started);
  const bodyText = document.body && document.body.innerText ? document.body.innerText.trim() : '';
  const SEL = ['main', '[role="main"]', 'article', '.theme-doc-markdown', '.markdown-body', '.md-content__inner', '.md-content', '.rst-content', 'div.document', '#mw-content-text', '.entry-content', '.post-content', '.vp-doc', '.docs-content', '.doc-content', '#content', '.content', '[data-pagefind-body]'];
  let best = null, bestLen = 0, picked = 'body';
  const seen = new Set();
  for (const s of SEL) {
    let nodes;
    try { nodes = document.querySelectorAll(s); } catch (e) { continue; }
    for (const el of nodes) {
      if (seen.has(el)) continue;
      seen.add(el);
      const len = (el.innerText || '').trim().length;
      if (len > bestLen) { best = el; bestLen = len; picked = s; }
    }
  }
  if (!best || bestLen < 40 || bestLen < bodyText.length * 0.2) {
    best = document.body;
    bestLen = bodyText.length;
    picked = 'body';
  }
  if (!best) return { title: (document.title || '').trim(), html: '', text: '', picked: 'none', waited_ms: waitedMs };
  const clone = best.cloneNode(true);
  clone.querySelectorAll('script,style,noscript,template,svg,canvas,iframe,nav,aside,footer,form,[role="navigation"],[role="complementary"],[role="banner"],[role="contentinfo"],[aria-hidden="true"],.sidebar,.toc,.table-of-contents,.breadcrumb,.breadcrumbs,.cookie,.cookie-banner,.advertisement,.ads').forEach((n) => n.remove());
  if (picked === 'body') {
    clone.querySelectorAll(':scope > header').forEach((n) => n.remove());
  }
  return {
    title: (document.title || '').trim(),
    html: clone.outerHTML || '',
    text: (best.innerText || '').trim(),
    picked: picked,
    waited_ms: waitedMs
  };
})()"##;

    fn render_eval(max_wait_ms: u64) -> Result<EvaluateParams, String> {
        let js = RENDER_JS.replace("__MAX_WAIT__", &max_wait_ms.to_string());
        EvaluateParams::builder()
            .expression(js)
            .await_promise(true)
            .return_by_value(true)
            .build()
            .map_err(|e| format!("browser eval config: {e}"))
    }

    pub(super) async fn prewarm() -> Result<(), String> {
        let browser = ensure_browser().await?;
        let need_page = {
            let guard = running().lock().await;
            guard
                .as_ref()
                .is_some_and(|r| r.pages.lock().map(|p| p.is_empty()).unwrap_or(false))
        };
        if need_page {
            let page = create_page(&browser).await?;
            if let Some(unpooled) = checkin(page).await {
                let _ = unpooled.close().await;
            }
        }
        Ok(())
    }

    pub(super) async fn render(url: &str, budget: Duration) -> Result<Rendered, String> {
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return Err("browser render requires an http(s) URL".to_string());
        }
        let started = Instant::now();
        let permit = match tokio::time::timeout(budget, tabs().acquire()).await {
            Ok(Ok(permit)) => permit,
            Ok(Err(_)) => return Err("browser semaphore closed".to_string()),
            Err(_) => return Err("browser queue timeout".to_string()),
        };
        let left = budget.saturating_sub(started.elapsed());
        if left.is_zero() {
            drop(permit);
            return Err("browser queue timeout".to_string());
        }
        // Never let the in-page settle wait eat the whole render budget.
        let budget_ms = budget.as_millis() as u64;
        let max_wait = (wait_after_load().as_millis() as u64).min(budget_ms.saturating_sub(250));
        let eval = match render_eval(max_wait) {
            Ok(eval) => eval,
            Err(err) => {
                drop(permit);
                return Err(err);
            }
        };
        let outcome = tokio::time::timeout(left, render_with_budget(url, eval)).await;
        drop(permit);
        match outcome {
            Ok(Ok(rendered)) => {
                if trace_enabled() {
                    eprintln!(
                        "[fastsearch] browser render {url}: total={}ms waited={}ms picked={} html={}B text={} chars",
                        started.elapsed().as_millis(),
                        rendered.waited_ms,
                        rendered.picked,
                        rendered.html.len(),
                        rendered.text.chars().count()
                    );
                }
                Ok(rendered)
            }
            Ok(Err((message, fatal))) => {
                if fatal {
                    reset_browser().await;
                }
                Err(message)
            }
            Err(_) => {
                reset_browser().await;
                Err(format!(
                    "browser render timeout after {} ms",
                    budget.as_millis()
                ))
            }
        }
    }

    async fn render_with_budget(
        url: &str,
        eval: EvaluateParams,
    ) -> Result<Rendered, (String, bool)> {
        let browser = ensure_browser().await.map_err(|e| (e, true))?;
        let pooled = {
            let guard = running().lock().await;
            guard
                .as_ref()
                .and_then(|r| r.pages.lock().ok().and_then(|mut p| p.pop()))
        };
        let mut page_opt = pooled;
        let mut fatal = false;
        loop {
            let reused = page_opt.is_some();
            let page = match page_opt.take() {
                Some(page) => page,
                None => create_page(&browser).await.map_err(|e| (e, true))?,
            };
            match render_on_page(&page, url, &eval).await {
                Ok(raw) => {
                    if let Some(unpooled) = checkin(page).await {
                        let _ = unpooled.close().await;
                    }
                    return Ok(Rendered {
                        html: raw.html,
                        title: raw.title,
                        text: raw.text,
                        picked: raw.picked,
                        waited_ms: raw.waited_ms,
                    });
                }
                Err(err) => {
                    fatal |= err.fatal;
                    let _ = page.close().await;
                    // A pooled tab can be poisoned (e.g. crashed renderer);
                    // retry once on a fresh tab before failing. Plain
                    // navigation errors are the site's, not the tab's.
                    if !reused || !err.fatal {
                        return Err((err.message, fatal));
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "browser"))]
mod browser_live_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    fn serve_once(html: &'static str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    html.len(),
                    html
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        format!("http://{addr}/")
    }

    #[tokio::test]
    #[ignore = "requires a local Chrome/Chromium installation"]
    async fn renders_js_generated_content() {
        let html = r#"<!doctype html><html><body><div id="root"></div><script>
            setTimeout(() => {
                document.getElementById('root').innerHTML = '<h1>Rendered by JS</h1><p>Dynamic content from the browser pipeline.</p>';
            }, 50);
        </script></body></html>"#;
        let url = serve_once(html);
        let out = render_html(&url, Duration::from_secs(20))
            .await
            .expect("browser render");
        assert!(out.contains("Rendered by JS"), "rendered HTML: {out}");
    }

    /// Serves each path from `routes`; unknown paths get a small placeholder.
    fn serve_routes(routes: &'static [(&'static str, &'static str)]) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                std::thread::spawn(move || {
                    let mut buf = [0u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let path = req.split_whitespace().nth(1).unwrap_or("/");
                    let body = routes
                        .iter()
                        .find(|(p, _)| *p == path)
                        .map(|(_, b)| *b)
                        .unwrap_or("<!doctype html><html><body>not found</body></html>");
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(response.as_bytes());
                });
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    #[ignore = "requires a local Chrome/Chromium installation"]
    async fn survives_client_side_redirect() {
        // The page navigates away ~30 ms after load, i.e. while the in-page
        // settle/extract script is still running: the JS context is destroyed
        // and the evaluate must be retried on the new document.
        let routes: &'static [(&'static str, &'static str)] = &[
            (
                "/start",
                r#"<!doctype html><html><head><title>Start</title></head><body>
                <div id="app"></div>
                <script>setTimeout(() => { location.href = '/final'; }, 30);</script>
                </body></html>"#,
            ),
            (
                "/final",
                r#"<!doctype html><html><head><title>Final Page</title></head><body>
                <main><h1>Redirected Content</h1><p>This page was reached by a client-side redirect and its text must be captured after the navigation settles.</p></main>
                </body></html>"#,
            ),
        ];
        let base = serve_routes(routes);
        let out = render(&format!("{base}/start"), Duration::from_secs(20))
            .await
            .expect("browser render");
        assert_eq!(out.picked, "main", "expected <main>: {out:?}");
        assert!(
            out.html.contains("Redirected Content"),
            "html: {}",
            out.html
        );
        assert_eq!(out.title, "Final Page");
    }

    #[tokio::test]
    #[ignore = "requires a local Chrome/Chromium installation"]
    async fn waits_for_hydration_and_trims_boilerplate() {
        // Content appears well after `load` (650 ms) — past the old fixed
        // 400 ms sleep — inside <main>, with nav/aside/footer noise around it.
        let html = r#"<!doctype html><html><head><title>Loading…</title></head><body>
            <div id="app"></div>
            <script>
            setTimeout(() => {
                document.title = 'Hydrated Docs';
                document.getElementById('app').innerHTML =
                    '<nav>NAV_MARKER</nav><aside>ASIDE_MARKER</aside>' +
                    '<main><h1>Deep Hydrated Title</h1><p>This paragraph is produced by JavaScript after a noticeable delay, long enough that a fixed short sleep would have missed it entirely.</p></main>' +
                    '<footer>FOOTER_MARKER</footer>';
            }, 650);
            </script></body></html>"#;
        let url = serve_once(html);
        let out = render(&url, Duration::from_secs(20))
            .await
            .expect("browser render");
        assert_eq!(out.title, "Hydrated Docs");
        assert_eq!(out.picked, "main", "expected <main> to be chosen: {out:?}");
        assert!(
            out.html.contains("Deep Hydrated Title"),
            "html: {}",
            out.html
        );
        assert!(
            !out.html.contains("NAV_MARKER"),
            "nav should be stripped: {}",
            out.html
        );
        assert!(
            !out.html.contains("FOOTER_MARKER"),
            "footer should be stripped: {}",
            out.html
        );
        assert!(
            out.text.contains("Deep Hydrated Title"),
            "text: {}",
            out.text
        );
        assert!(
            out.waited_ms >= 600,
            "should have waited for hydration: {} ms",
            out.waited_ms
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_browser_mode() {
        assert_eq!(parse_mode(""), BrowserMode::Auto);
        assert_eq!(parse_mode("auto"), BrowserMode::Auto);
        assert_eq!(parse_mode("ON"), BrowserMode::On);
        assert_eq!(parse_mode("1"), BrowserMode::On);
        assert_eq!(parse_mode("off"), BrowserMode::Off);
        assert_eq!(parse_mode("0"), BrowserMode::Off);
        assert_eq!(parse_mode("nonsense"), BrowserMode::Off);
    }

    #[test]
    fn without_feature_render_is_disabled() {
        if !cfg!(feature = "browser") {
            assert!(!should_render(None));
            assert!(!should_render(Some(true)));
            assert!(!docs_enabled());
            assert_eq!(mode_from_env(), BrowserMode::Off);
        }
        assert!(!should_render(Some(false)));
    }

    #[test]
    #[cfg(feature = "browser")]
    fn blocks_fonts_media_and_trackers_by_default() {
        let patterns = block_patterns();
        assert!(
            patterns.iter().any(|p| p.contains(".woff2")),
            "fonts: {patterns:?}"
        );
        assert!(
            patterns.iter().any(|p| p.contains(".mp4")),
            "media: {patterns:?}"
        );
        assert!(
            patterns.iter().any(|p| p.contains("google-analytics")),
            "trackers: {patterns:?}"
        );
        assert!(
            patterns.iter().any(|p| p.contains("mc.yandex.ru")),
            "ru trackers: {patterns:?}"
        );
        // All patterns are absolute URLPatterns accepted by Network.setBlockedURLs.
        assert!(patterns.iter().all(|p| p.starts_with("*://")));
    }
}
