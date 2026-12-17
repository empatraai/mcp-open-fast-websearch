//! Internet Archive (Wayback Machine) — free public APIs, no key.

use serde_json::Value;

use crate::http::gate;
use crate::types::EngineError;

use super::{EngineOpts, Snapshot};

pub fn snapshot_url(url: &str, timestamp: &str) -> String {
    format!("https://web.archive.org/web/{timestamp}/{url}")
}

/// Closest snapshot to a URL (optionally to a given YYYYMMDD timestamp).
pub async fn closest(
    client: &reqwest::Client,
    url: &str,
    timestamp: Option<&str>,
) -> Result<Option<Snapshot>, EngineError> {
    gate().wait("wayback").await;
    let mut params: Vec<(&str, String)> = vec![("url", url.to_string())];
    if let Some(ts) = timestamp {
        params.push(("timestamp", ts.to_string()));
    }
    let resp = client
        .get("https://archive.org/wayback/available")
        .query(&params)
        .send()
        .await
        .map_err(|e| EngineError::new("wayback", e.to_string()))?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        return Err(crate::http::response_error("wayback", &resp));
    }
    let data: Value = resp
        .json()
        .await
        .map_err(|_| EngineError::new("wayback", "invalid JSON"))?;
    let snapshot = data
        .get("archived_snapshots")
        .and_then(|s| s.get("closest"))
        .filter(|s| s.get("available").and_then(Value::as_bool).unwrap_or(false));
    Ok(snapshot.map(|s| Snapshot {
        timestamp: s
            .get("timestamp")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        url: s
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
    }))
}

/// Most recent successful snapshots (CDX, fastLatest).
pub async fn snapshots(
    client: &reqwest::Client,
    url: &str,
    limit: u32,
) -> Result<Vec<Snapshot>, EngineError> {
    gate().wait("wayback").await;
    let params = [
        ("url", url),
        ("output", "json"),
        ("fl", "timestamp"),
        ("filter", "statuscode:200"),
        ("limit", &limit.clamp(1, 100).to_string()),
        ("fastLatest", "true"),
    ];
    let resp = client
        .get("https://web.archive.org/cdx/search/cdx")
        .query(&params)
        .send()
        .await
        .map_err(|e| EngineError::new("wayback", e.to_string()))?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        return Err(crate::http::response_error("wayback", &resp));
    }
    let rows: Value = resp
        .json()
        .await
        .map_err(|_| EngineError::new("wayback", "invalid JSON"))?;
    let mut out = Vec::new();
    if let Some(rows) = rows.as_array() {
        for row in rows.iter().skip(1) {
            if let Some(row) = row.as_array() {
                if let Some(ts) = row.first().and_then(Value::as_str) {
                    out.push(Snapshot {
                        timestamp: ts.to_string(),
                        url: snapshot_url(url, ts),
                    });
                }
            }
        }
    }
    out.truncate(limit as usize);
    Ok(out)
}

/// Normalise a user-supplied URL (scheme optional).
pub fn normalize_input_url(url: &str) -> String {
    let trimmed = url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("https://{trimmed}")
    }
}

/// Parse YYYY-MM-DD (or YYYYMMDD) into a Wayback timestamp.
pub fn parse_as_of(as_of: &str) -> Option<String> {
    let digits: String = as_of.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() >= 8 {
        Some(digits.chars().take(8).collect())
    } else {
        None
    }
}

/// Dummy use of EngineOpts to keep the signature consistent with other engines.
#[allow(dead_code)]
pub fn unused(_: &EngineOpts) {}
