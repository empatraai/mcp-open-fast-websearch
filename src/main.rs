//! mcp-open-fast-websearch binary: MCP server over stdio or Streamable HTTP.

use std::time::Duration;

use rmcp::transport::stdio;
use rmcp::transport::streamable_http_server::{
    session::local::LocalSessionManager, StreamableHttpServerConfig, StreamableHttpService,
};
use rmcp::ServiceExt;

use fastsearch_rs::server::FastSearchServer;

struct Cli {
    transport: String,
    host: String,
    port: u16,
}

fn usage() -> String {
    format!(
        "mcp-open-fast-websearch {} — open, key-free web search MCP server (RU/EN first, arXiv, docs platforms, Hugging Face)\n\n\
         USAGE:\n  mcp-open-fast-websearch [--transport stdio|streamable-http] [--host 127.0.0.1] [--port 8383]\n\n\
         ENV:\n  FASTSEARCH_TRANSPORT       stdio (default) | streamable-http\n  \
         FASTSEARCH_HOST            HTTP bind host (default 127.0.0.1)\n  \
         FASTSEARCH_PORT            HTTP port (default 8383)\n  \
         FASTSEARCH_SEARXNG_URL     optional private SearXNG base URL (JSON API)\n  \
         FASTSEARCH_HF_HOSTS        comma-separated Hugging Face API hosts (default huggingface.co,hf-mirror.com)\n  \
         FASTSEARCH_CACHE_TTL       cache TTL in seconds (default 900)\n  \
         FASTSEARCH_CACHE_DIR       cache directory (default ~/.cache/fastsearch)\n  \
         FASTSEARCH_ENGINE_TIMEOUT  per-engine timeout seconds (default 6.0)\n  \
         FASTSEARCH_IGNORE_ROBOTS   set to 1 to skip robots.txt checks in read_page\n  \
         FASTSEARCH_RERANK          local rerank policy: off (default) | auto | edge | mmarco | lupe\n  \
         FASTSEARCH_RERANK_PREWARM  set to 0 to skip loading the rerank model at startup\n  \
         FASTSEARCH_BROWSER         JS render policy: auto (default) | on | off\n  \
         FASTSEARCH_OUTPUT          text content block format: markdown (default) | json",
        fastsearch_rs::VERSION
    )
}

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn parse_cli() -> Result<Cli, String> {
    let mut cli = Cli {
        transport: env_or("FASTSEARCH_TRANSPORT", "stdio"),
        host: env_or("FASTSEARCH_HOST", "127.0.0.1"),
        port: env_or("FASTSEARCH_PORT", "8383").parse().unwrap_or(8383),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--transport" | "-t" => {
                cli.transport = args.next().ok_or("--transport needs a value")?;
            }
            "--host" => {
                cli.host = args.next().ok_or("--host needs a value")?;
            }
            "--port" => {
                let raw = args.next().ok_or("--port needs a value")?;
                cli.port = raw.parse().map_err(|_| format!("invalid port: {raw}"))?;
            }
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            "--version" | "-V" => {
                println!("mcp-open-fast-websearch {}", fastsearch_rs::VERSION);
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other} (try --help)")),
        }
    }
    match cli.transport.as_str() {
        "stdio" | "streamable-http" => Ok(cli),
        other => Err(format!(
            "unsupported transport '{other}' (expected stdio or streamable-http)"
        )),
    }
}

async fn run_stdio() -> anyhow::Result<()> {
    let server = FastSearchServer::new();
    let service = server.serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}

async fn run_http(host: &str, port: u16) -> anyhow::Result<()> {
    let config = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(false)
        .with_json_response(true);
    let template = FastSearchServer::new();
    let service = StreamableHttpService::new(
        move || Ok(template.clone()),
        LocalSessionManager::default().into(),
        config,
    );
    let app = axum::Router::new().route_service("/mcp", service);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    eprintln!(
        "mcp-open-fast-websearch {} listening on http://{addr}/mcp",
        fastsearch_rs::VERSION
    );
    axum::serve(listener, app).await?;
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = match parse_cli() {
        Ok(cli) => cli,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };
    // Bound overall shutdown waiting in case the client goes away abruptly.
    let _ = Duration::from_secs(1);
    // Opt-in: FASTSEARCH_BROWSER_PREWARM=1 launches headless Chrome ahead of
    // the first render (no-op without `--features browser`).
    fastsearch_rs::browser::maybe_prewarm();
    // Loads the local rerank model ahead of the first search when
    // FASTSEARCH_RERANK is enabled (no-op without `--features rerank`).
    #[cfg(feature = "rerank")]
    fastsearch_rs::rerank::maybe_prewarm();
    match cli.transport.as_str() {
        "streamable-http" => run_http(&cli.host, cli.port).await,
        _ => run_stdio().await,
    }
}
