//! Search engines. Every engine exposes `search(client, query, opts)` returning
//! `EngineResult`; shared state (rate gate, circuit breaker) lives in
//! [`crate::http`]. Engines are stateless.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct Snapshot {
    /// Wayback timestamp (YYYYMMDDhhmmss)
    pub timestamp: String,
    /// Snapshot URL on web.archive.org
    pub url: String,
}

#[derive(Clone, Debug)]
pub struct EngineOpts {
    pub lang: &'static str,
    pub count: u32,
    pub offset: u32,
    pub time_filter: Option<&'static str>,
    /// Engine-specific discriminator (e.g. Hugging Face kind: models|datasets|spaces).
    pub kind: Option<&'static str>,
}

impl EngineOpts {
    pub fn new(
        lang: &'static str,
        count: u32,
        offset: u32,
        time_filter: Option<&'static str>,
    ) -> Self {
        Self {
            lang,
            count,
            offset,
            time_filter,
            kind: None,
        }
    }

    pub fn with_kind(mut self, kind: &'static str) -> Self {
        self.kind = Some(kind);
        self
    }
}

pub mod arxiv;
pub mod bing;
pub mod brave;
pub mod ddg;
pub mod google_news;
pub use google_news::{bing_news, google_news};
pub mod huggingface;
pub mod mwmbl;
pub mod searxng;
pub mod telegram;
pub mod wayback;
pub mod wikipedia;
