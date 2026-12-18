//! TTL cache: moka in-memory fast path + best-effort on-disk JSON persistence.

use std::path::PathBuf;
use std::time::Duration;

use moka::future::Cache;
use serde_json::Value;

/// Bumped whenever the meaning or shape of cached payloads changes, so a
/// stale disk entry from an older build is ignored instead of served.
const CACHE_KEY_VERSION: &str = "3";

fn cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("FASTSEARCH_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    dirs_cache_home().unwrap_or_else(|| PathBuf::from(".fastsearch-cache"))
}

fn dirs_cache_home() -> Option<PathBuf> {
    // Minimal, dependency-free cache dir resolution.
    let home = std::env::var("HOME").ok()?;
    Some(PathBuf::from(home).join(".cache").join("fastsearch"))
}

pub struct TtlCache {
    mem: Cache<String, Value>,
    dir: PathBuf,
    ttl: Duration,
}

impl TtlCache {
    pub fn new(ttl_secs: u64) -> Self {
        let dir = cache_dir();
        let mem = Cache::builder()
            .time_to_live(Duration::from_secs(ttl_secs))
            .max_capacity(512)
            .build();
        Self {
            mem,
            dir,
            ttl: Duration::from_secs(ttl_secs),
        }
    }

    pub fn make_key(parts: &[&str]) -> String {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        // The schema version prefixes every key: entries written by a build
        // with a different payload shape or query semantics must never be
        // served after an upgrade.
        CACHE_KEY_VERSION.hash(&mut hasher);
        "\u{1f}".hash(&mut hasher);
        parts.join("\u{1f}").hash(&mut hasher);
        format!("{:016x}", hasher.finish())
    }

    fn path(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.json"))
    }

    /// Get from memory; on miss, try a fresh disk entry.
    pub async fn get(&self, key: &str) -> Option<Value> {
        if let Some(value) = self.mem.get(key).await {
            return Some(value);
        }
        let path = self.path(key);
        let raw = tokio::fs::read_to_string(&path).await.ok()?;
        let parsed: Value = serde_json::from_str(&raw).ok()?;
        // Disk entries are stored as {"ts": unix_secs, "data": ...}.
        let ts = parsed.get("ts").and_then(Value::as_u64)?;
        let age = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs()
            .saturating_sub(ts);
        if age >= self.ttl.as_secs() {
            return None;
        }
        let data = parsed.get("data").cloned()?;
        self.mem.insert(key.to_string(), data.clone()).await;
        Some(data)
    }

    /// Store in memory and (best-effort) on disk.
    pub async fn set(&self, key: &str, value: Value) {
        self.mem.insert(key.to_string(), value.clone()).await;
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let envelope = serde_json::json!({ "ts": ts, "data": value });
        let path = self.path(key);
        let dir = self.dir.clone();
        tokio::spawn(async move {
            if tokio::fs::create_dir_all(&dir).await.is_ok() {
                let tmp = path.with_extension("tmp");
                if let Ok(raw) = serde_json::to_vec(&envelope) {
                    if tokio::fs::write(&tmp, raw).await.is_ok() {
                        let _ = tokio::fs::rename(&tmp, &path).await;
                    }
                }
            }
        });
    }
}
