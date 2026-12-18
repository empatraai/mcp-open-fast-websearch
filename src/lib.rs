//! mcp-open-fast-websearch — open, key-free multi-engine web search MCP server (RU/EN first).

pub mod browser;
pub mod cache;
pub mod clean;
pub mod dates;
pub mod docs_deep;
pub mod docs_platforms;
pub mod docs_registry;
pub mod engines;
pub mod extract;
pub mod http;
pub mod lang;
pub mod rank;
pub mod render;
#[cfg(feature = "rerank")]
pub mod rerank;
pub mod schema;
pub mod server;
pub mod types;

pub const VERSION: &str = "1.0.2";
