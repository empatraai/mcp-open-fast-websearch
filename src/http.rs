//! HTTP plumbing: shared clients, rate gates, circuit-breaker health,
//! URL normalisation for cross-engine de-duplication.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use url::Url;

use crate::lang::profile_for;
use crate::types::EngineError;

pub const USER_AGENT: &str =
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36";

/// Minimum delay between requests to the same engine (politeness + anti-bot).
pub fn min_interval(engine: &str) -> Duration {
    match engine {
        "bing" => Duration::from_millis(300),
        "brave" => Duration::from_millis(800),
        "ddg" => Duration::from_millis(800),
        "searxng" => Duration::from_millis(200),
        // Anonymous Mwmbl tier: 1 request/second.
        "mwmbl" => Duration::from_millis(1000),
        "lyzem" => Duration::from_millis(1000),
        "tgramsearch" => Duration::from_millis(1000),
        "wikipedia" => Duration::from_millis(150),
        "gnews" => Duration::from_millis(300),
        "bing_news" => Duration::from_millis(300),
        "hf" => Duration::from_millis(300),
        "arxiv" => Duration::from_millis(3000),
        _ => Duration::from_millis(300),
    }
}

fn build_client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(Duration::from_secs(15))
        .build()
        .expect("reqwest client")
}

static CLIENT_RU: OnceLock<reqwest::Client> = OnceLock::new();
static CLIENT_EN: OnceLock<reqwest::Client> = OnceLock::new();

/// Shared reqwest client (connection pool reuse). Language only affects the
/// default Accept-Language header, which engines set per request anyway.
pub fn client(lang: &str) -> &'static reqwest::Client {
    if lang == "ru" {
        CLIENT_RU.get_or_init(build_client)
    } else {
        CLIENT_EN.get_or_init(build_client)
    }
}

/// Client that stops on 3xx instead of following redirects. Used to read
/// `Location` from click-cloak endpoints (Brave `/go/v1/<token>`).
static CLIENT_NO_REDIRECT: OnceLock<reqwest::Client> = OnceLock::new();

pub fn client_no_redirect() -> &'static reqwest::Client {
    CLIENT_NO_REDIRECT.get_or_init(|| {
        reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(Duration::from_secs(15))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("reqwest client")
    })
}

/// Browser-impersonating client for fingerprint-sensitive engines (DuckDuckGo).
static DDG_CLIENT: OnceLock<primp::Client> = OnceLock::new();

pub fn ddg_client() -> &'static primp::Client {
    DDG_CLIENT.get_or_init(|| {
        let os = match std::env::consts::OS {
            "macos" => primp::ImpersonateOS::MacOS,
            "linux" => primp::ImpersonateOS::Linux,
            _ => primp::ImpersonateOS::Windows,
        };
        primp::ClientBuilder::new()
            .impersonate(primp::Impersonate::Chrome)
            .impersonate_os(os)
            .build()
            .expect("primp client")
    })
}

/// Accept-Language header value for a language.
pub fn accept_language(lang: &str) -> &'static str {
    profile_for(lang).accept_language
}

// ---------------------------------------------------------------------------
// Retry policy (429 / Retry-After / 5xx / transient network errors)
// ---------------------------------------------------------------------------

/// Retry parameters for one engine call (read from env per request):
/// `FASTSEARCH_RETRY_ATTEMPTS` (default 2), `FASTSEARCH_RETRY_BASE_MS` (350),
/// `FASTSEARCH_RETRY_MAX_MS` (3000), `FASTSEARCH_RETRY_AFTER_MAX_MS` (5000).
#[derive(Clone, Copy, Debug)]
pub struct RetryPolicy {
    pub attempts: u32,
    pub base: Duration,
    pub max: Duration,
    pub retry_after_max: Duration,
}

impl RetryPolicy {
    pub fn from_env() -> Self {
        let attempts = std::env::var("FASTSEARCH_RETRY_ATTEMPTS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(|v| v.min(4))
            .unwrap_or(2);
        let base_ms = std::env::var("FASTSEARCH_RETRY_BASE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v >= 50)
            .unwrap_or(350);
        let max_ms = std::env::var("FASTSEARCH_RETRY_MAX_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v >= 100)
            .unwrap_or(3000);
        let after_ms = std::env::var("FASTSEARCH_RETRY_AFTER_MAX_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| *v >= 100)
            .unwrap_or(5000);
        Self {
            attempts,
            base: Duration::from_millis(base_ms),
            max: Duration::from_millis(max_ms.max(base_ms)),
            retry_after_max: Duration::from_millis(after_ms),
        }
    }
}

/// Parse an integer-seconds `Retry-After` header value.
pub fn parse_retry_after(value: &str) -> Option<Duration> {
    value
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|s| *s > 0)
        .map(Duration::from_secs)
}

/// Build a status error from a reqwest response, capturing `Retry-After`.
pub fn response_error(engine: &str, resp: &reqwest::Response) -> EngineError {
    let retry_after = resp
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_retry_after);
    EngineError::http(engine, resp.status().as_u16()).with_retry_after(retry_after)
}

fn is_transient_message(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    [
        "timed out",
        "timeout",
        "error sending request",
        "connection reset",
        "connection closed",
        "connection refused",
        "dns error",
        "tcp connect",
        "broken pipe",
        "unexpected eof",
        "temporarily unavailable",
        "service unavailable",
    ]
    .iter()
    .any(|p| m.contains(p))
}

fn jittered(delay: Duration) -> Duration {
    if delay.is_zero() {
        return delay;
    }
    let half = delay / 2;
    let half_ms = half.as_millis().max(1) as u64;
    half + Duration::from_millis(fastrand::u64(0..=half_ms))
}

/// Decide whether to retry a failed attempt and how long to pause.
/// `attempt` is 0-based (0 = the first retry after the initial failure).
/// 429 honours `Retry-After` (unless it exceeds `retry_after_max`), 5xx and
/// transient network/timeout errors use exponential backoff with jitter;
/// 4xx (captcha/403/404) and parse errors are never retried.
pub fn retry_delay_with(
    policy: RetryPolicy,
    engine: &str,
    err: &EngineError,
    attempt: u32,
) -> Option<Duration> {
    if attempt >= policy.attempts {
        return None;
    }
    let base = if engine == "mwmbl" {
        Duration::from_millis(1000)
    } else {
        policy.base
    };
    let exp = base.saturating_mul(1u32 << attempt.min(6));
    match err.status {
        Some(429) => match err.retry_after {
            Some(after) if after <= policy.retry_after_max => {
                // Respect the server's explicit wait; a little jitter avoids herds.
                Some(after + Duration::from_millis(fastrand::u64(0..=100)))
            }
            Some(_) => None,
            None => Some(jittered(exp.min(policy.max))),
        },
        Some(status) if (500..600).contains(&status) => Some(jittered(exp.min(policy.max))),
        _ if err.status.is_none() && is_transient_message(&err.message) => {
            Some(jittered(exp.min(policy.max)))
        }
        _ => None,
    }
}

pub fn retry_delay(engine: &str, err: &EngineError, attempt: u32) -> Option<Duration> {
    retry_delay_with(RetryPolicy::from_env(), engine, err, attempt)
}

/// A search engine returning an empty result list usually means a soft block
/// (anomaly page / captcha without an error status). Retry once after a short
/// pause; never for non-search engines.
pub fn retry_after_empty(engine: &str, attempt: u32) -> Option<Duration> {
    let policy = RetryPolicy::from_env();
    if attempt >= policy.attempts.min(1) {
        return None;
    }
    if !matches!(engine, "bing" | "brave" | "searxng" | "ddg") {
        return None;
    }
    Some(jittered(policy.base.min(Duration::from_millis(800))))
}

// ---------------------------------------------------------------------------
// Rate limiting (per-engine minimum interval)
// ---------------------------------------------------------------------------

pub static GATE: OnceLock<RateGate> = OnceLock::new();
pub fn gate() -> &'static RateGate {
    GATE.get_or_init(RateGate::new)
}

pub static HEALTH: OnceLock<EngineHealth> = OnceLock::new();
pub fn health() -> &'static EngineHealth {
    HEALTH.get_or_init(|| EngineHealth::new(Duration::from_secs(15)))
}

pub struct RateGate {
    last: Mutex<HashMap<String, tokio::time::Instant>>,
}

impl RateGate {
    pub fn new() -> Self {
        Self {
            last: Mutex::new(HashMap::new()),
        }
    }

    /// Wait until the engine's minimum interval has elapsed. The map lock is
    /// synchronous and never held across `.await`; after sleeping, an engine's
    /// slot is re-checked in a loop, so two concurrent callers for the same
    /// engine serialize (the second one sleeps again) instead of firing
    /// together.
    pub async fn wait(&self, engine: &str) {
        let interval = min_interval(engine);
        loop {
            let wait = {
                let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
                let now = tokio::time::Instant::now();
                match last.get(engine) {
                    Some(&previous) if now.duration_since(previous) < interval => {
                        interval - now.duration_since(previous)
                    }
                    _ => {
                        last.insert(engine.to_string(), now);
                        return;
                    }
                }
            };
            tokio::time::sleep(wait).await;
        }
    }
}

impl Default for RateGate {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Circuit breaker
// ---------------------------------------------------------------------------

/// Consecutive failures needed before an engine is taken out of rotation.
const FAIL_THRESHOLD: u32 = 2;

#[derive(Clone, Copy, Debug, Default)]
struct EngineState {
    consecutive_fails: u32,
    tripped_until: Option<std::time::Instant>,
}

/// Circuit breaker with a consecutive-failure threshold and growing cooldown.
///
/// A single transient failure (a timeout, a soft-block page, a 429) does not
/// take an engine out of rotation; two in a row do. The first trip pauses the
/// engine for the base cooldown, later consecutive failures double it (capped
/// at 4x). Once the pause expires the next call is a half-open probe: success
/// resets the counter, another failure extends the pause.
pub struct EngineHealth {
    cooldown: Duration,
    state: Mutex<HashMap<String, EngineState>>,
}

impl EngineHealth {
    pub fn new(cooldown: Duration) -> Self {
        Self {
            cooldown,
            state: Mutex::new(HashMap::new()),
        }
    }

    pub fn is_healthy(&self, engine: &str) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match state.get(engine).and_then(|s| s.tripped_until) {
            Some(until) => std::time::Instant::now() >= until,
            None => true,
        }
    }

    /// Record one failed attempt (error, timeout or soft block).
    pub fn mark_failed(&self, engine: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = state.entry(engine.to_string()).or_default();
        entry.consecutive_fails = entry.consecutive_fails.saturating_add(1);
        if entry.consecutive_fails >= FAIL_THRESHOLD {
            let trip = entry.consecutive_fails - FAIL_THRESHOLD + 1;
            let factor = trip.clamp(1, 4);
            entry.tripped_until = Some(std::time::Instant::now() + self.cooldown * factor);
        }
    }

    pub fn mark_ok(&self, engine: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.remove(engine);
    }
}

// ---------------------------------------------------------------------------
// URL normalisation (cross-engine de-duplication)
// ---------------------------------------------------------------------------

pub fn normalize_url(url: &str) -> String {
    let trimmed = url.trim();
    let Ok(parsed) = Url::parse(trimmed) else {
        return trimmed.to_lowercase();
    };
    let scheme = parsed.scheme().to_string();
    let mut host = parsed.host_str().unwrap_or("").to_lowercase();
    if let Some(stripped) = host.strip_prefix("www.") {
        host = stripped.to_string();
    }
    // Drop tracking parameters.
    let mut kept: Vec<(String, String)> = Vec::new();
    for (key, value) in parsed.query_pairs() {
        if !crate::clean::is_tracking_param(&key) {
            kept.push((key.to_string(), value.to_string()));
        }
    }
    kept.sort();
    let query = kept
        .iter()
        .map(|(k, v)| format!("{}={}", k, v))
        .collect::<Vec<_>>()
        .join("&");
    let mut path = parsed.path().trim_end_matches('/').to_string();
    if path.is_empty() {
        path = "/".to_string();
    }
    let port_part = match parsed.port() {
        Some(80) | Some(443) | None => String::new(),
        Some(port) => format!(":{port}"),
    };
    let _ = scheme;
    format!(
        "https://{}{}{}{}",
        host,
        port_part,
        path,
        if query.is_empty() {
            String::new()
        } else {
            format!("?{query}")
        }
    )
}
#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn rate_gate_serializes_concurrent_callers_for_one_engine() {
        let gate = RateGate::new();
        let started = tokio::time::Instant::now();
        tokio::join!(gate.wait("gnews"), gate.wait("gnews"));
        // Both callers are polled back-to-back: the first takes the slot, the
        // second must wait out the engine's minimum interval instead of
        // firing together.
        assert!(
            started.elapsed() >= Duration::from_millis(200),
            "two same-engine callers fired together after {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn rate_gate_does_not_cross_block_other_engines() {
        let gate = RateGate::new();
        gate.wait("gnews").await;
        let started = tokio::time::Instant::now();
        gate.wait("wikipedia").await;
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "unrelated engine blocked: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn engine_health_marks_and_recovers() {
        let health = EngineHealth::new(Duration::from_millis(30));
        assert!(health.is_healthy("bing"));
        // One transient failure does not trip the breaker.
        health.mark_failed("bing");
        assert!(health.is_healthy("bing"));
        // Two consecutive failures do; other engines stay healthy.
        health.mark_failed("bing");
        assert!(!health.is_healthy("bing"));
        assert!(health.is_healthy("brave"));
        // After the cooldown the next call is a half-open probe.
        std::thread::sleep(Duration::from_millis(40));
        assert!(health.is_healthy("bing"));
        health.mark_ok("bing");
        assert!(health.is_healthy("bing"));
        // mark_ok reset the counter: one failure again is tolerated.
        health.mark_failed("bing");
        assert!(health.is_healthy("bing"));
    }

    #[test]
    fn engine_health_backs_off_on_repeated_failures() {
        let health = EngineHealth::new(Duration::from_millis(30));
        health.mark_failed("ddg");
        health.mark_failed("ddg");
        assert!(!health.is_healthy("ddg"));
        std::thread::sleep(Duration::from_millis(35));
        assert!(health.is_healthy("ddg"));
        // Half-open probe failed again: the pause doubles (60 ms).
        health.mark_failed("ddg");
        assert!(!health.is_healthy("ddg"));
        std::thread::sleep(Duration::from_millis(35));
        assert!(
            !health.is_healthy("ddg"),
            "second trip must be longer than 35 ms"
        );
        std::thread::sleep(Duration::from_millis(35));
        assert!(health.is_healthy("ddg"));
    }

    fn test_policy(attempts: u32) -> RetryPolicy {
        RetryPolicy {
            attempts,
            base: Duration::from_millis(200),
            max: Duration::from_millis(1000),
            retry_after_max: Duration::from_millis(5000),
        }
    }

    #[test]
    fn retry_policy_handles_429_retry_after_and_5xx() {
        let p = test_policy(2);
        let e429 = EngineError::http("bing", 429);
        let d = retry_delay_with(p, "bing", &e429, 0).expect("429 is retryable");
        assert!(
            d >= Duration::from_millis(100) && d <= Duration::from_millis(200),
            "{d:?}"
        );

        let e429_after =
            EngineError::http("bing", 429).with_retry_after(Some(Duration::from_secs(2)));
        let d = retry_delay_with(p, "bing", &e429_after, 0).expect("Retry-After is honoured");
        assert!(
            d >= Duration::from_secs(2) && d <= Duration::from_millis(2100),
            "{d:?}"
        );

        let e429_long =
            EngineError::http("bing", 429).with_retry_after(Some(Duration::from_secs(30)));
        assert!(
            retry_delay_with(p, "bing", &e429_long, 0).is_none(),
            "a too long Retry-After must not stall the request"
        );

        let e503 = EngineError::http("brave", 503);
        assert!(retry_delay_with(p, "brave", &e503, 0).is_some());
        let e403 = EngineError::http("brave", 403);
        assert!(retry_delay_with(p, "brave", &e403, 0).is_none());
        let captcha = EngineError::new("bing", "captcha challenge");
        assert!(retry_delay_with(p, "bing", &captcha, 0).is_none());
        assert!(
            retry_delay_with(p, "bing", &e429, 2).is_none(),
            "attempts exhausted"
        );

        let net = EngineError::new("bing", "error sending request: connection reset by peer");
        assert!(retry_delay_with(p, "bing", &net, 0).is_some());

        assert_eq!(parse_retry_after("3"), Some(Duration::from_secs(3)));
        assert_eq!(parse_retry_after("0"), None);
        assert_eq!(parse_retry_after("garbage"), None);
    }
}
