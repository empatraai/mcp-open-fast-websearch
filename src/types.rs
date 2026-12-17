//! Shared result/error types.

use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    #[serde(default)]
    pub snippet: String,
    #[serde(default)]
    pub engine: String,
    #[serde(default)]
    pub published: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub stats: Option<String>,
}

impl SearchResult {
    pub fn new(
        title: impl Into<String>,
        url: impl Into<String>,
        engine: impl Into<String>,
    ) -> Self {
        Self {
            title: title.into(),
            url: url.into(),
            snippet: String::new(),
            engine: engine.into(),
            published: None,
            source: None,
            stats: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineError {
    pub engine: String,
    pub message: String,
    /// HTTP status when the failure came from an HTTP response (drives the
    /// retry policy: 429 / 5xx are retryable, 4xx are not).
    pub status: Option<u16>,
    /// `Retry-After` from the server, when present.
    pub retry_after: Option<Duration>,
}

impl EngineError {
    pub fn new(engine: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            engine: engine.into(),
            message: message.into(),
            status: None,
            retry_after: None,
        }
    }

    /// HTTP status error with the standard `HTTP <status>` message.
    pub fn http(engine: impl Into<String>, status: u16) -> Self {
        Self::new(engine, format!("HTTP {status}")).with_status(status)
    }

    pub fn with_status(mut self, status: u16) -> Self {
        self.status = Some(status);
        self
    }

    pub fn with_retry_after(mut self, retry_after: Option<Duration>) -> Self {
        self.retry_after = retry_after;
        self
    }

    pub fn with_message(mut self, message: impl Into<String>) -> Self {
        self.message = message.into();
        self
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.engine, self.message)
    }
}

impl std::error::Error for EngineError {}

pub type EngineResult = Result<Vec<SearchResult>, EngineError>;
