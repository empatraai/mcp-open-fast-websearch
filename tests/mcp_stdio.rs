//! End-to-end tests for the MCP stdio transport.
//!
//! `offline_tools_list` spawns the real binary and checks the tool catalogue
//! without touching the network. The `#[ignore]` tests perform live calls
//! (`cargo test --test mcp_stdio -- --ignored --test-threads=1`).

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use serde_json::{json, Value};

struct McpClient {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Value>,
    next_id: u64,
    init: Value,
}

impl McpClient {
    fn start() -> Self {
        Self::start_with_env(&[])
    }

    fn start_with_env(extra_env: &[(&str, &str)]) -> Self {
        let cache_dir =
            std::env::temp_dir().join(format!("fastsearch-mcp-test-{}", std::process::id()));
        let mut command = Command::new(env!("CARGO_BIN_EXE_mcp-open-fast-websearch"));
        command
            .arg("--transport")
            .arg("stdio")
            .env("FASTSEARCH_CACHE_DIR", &cache_dir);
        for (key, value) in extra_env {
            command.env(key, value);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn mcp-open-fast-websearch");
        let stdin = child.stdin.take().expect("stdin");
        let stdout = child.stdout.take().expect("stdout");
        let (tx, rx) = mpsc::channel::<Value>();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
                    if tx.send(value).is_err() {
                        break;
                    }
                }
            }
        });
        let mut client = Self {
            child,
            stdin,
            rx,
            next_id: 1,
            init: Value::Null,
        };
        client.initialize();
        client
    }

    fn send(&mut self, message: &Value) {
        let line = serde_json::to_string(message).expect("serialize");
        writeln!(self.stdin, "{line}").expect("write to server stdin");
        self.stdin.flush().expect("flush");
    }

    fn recv(&self, timeout: Duration) -> Value {
        self.rx
            .recv_timeout(timeout)
            .expect("server response timed out")
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let deadline = std::time::Instant::now() + Duration::from_secs(90);
        while std::time::Instant::now() < deadline {
            let message = self.recv(Duration::from_secs(90));
            if message.get("id").and_then(Value::as_u64) == Some(id) {
                return message;
            }
        }
        panic!("no response for request {method}");
    }

    fn notify(&mut self, method: &str, params: Value) {
        self.send(&json!({"jsonrpc": "2.0", "method": method, "params": params}));
    }

    fn initialize(&mut self) {
        let response = self.request(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "fastsearch-tests", "version": "0.1.0"}
            }),
        );
        assert!(
            response.get("result").is_some(),
            "initialize failed: {response}"
        );
        self.init = response["result"].clone();
        self.notify("notifications/initialized", json!({}));
    }

    fn list_tools(&mut self) -> Vec<Value> {
        let response = self.request("tools/list", json!({}));
        response["result"]["tools"]
            .as_array()
            .cloned()
            .unwrap_or_default()
    }

    /// Call a tool and return its structured JSON result.
    fn call_tool(&mut self, name: &str, arguments: Value) -> Value {
        let response = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        assert!(
            response.get("error").is_none(),
            "protocol error: {response}"
        );
        let result = &response["result"];
        let is_error = result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if let Some(structured) = result.get("structuredContent") {
            if !is_error && !structured.is_null() {
                return structured.clone();
            }
        }
        let text = result["content"][0]["text"].as_str().unwrap_or("");
        serde_json::from_str(text).unwrap_or_else(|_| json!({ "text": text, "isError": is_error }))
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn offline_tools_list() {
    let mut client = McpClient::start();
    let tools = client.list_tools();
    let names: Vec<String> = tools
        .iter()
        .filter_map(|t| t["name"].as_str().map(str::to_string))
        .collect();
    for expected in [
        "web_search",
        "news",
        "wiki",
        "docs_search",
        "hf_search",
        "arxiv",
        "telegram_search",
        "wayback",
        "read_page",
    ] {
        assert!(
            names.contains(&expected.to_string()),
            "missing tool {expected}: {names:?}"
        );
    }
    // The optional `rerank` field is part of the output schema in every build
    // (it is simply absent from responses unless the `rerank` feature is on
    // and the stage is enabled), so clients see a stable schema.
    let web_search = tools
        .iter()
        .find(|t| t["name"] == "web_search")
        .expect("web_search tool");
    assert!(
        web_search["outputSchema"]["properties"]
            .get("rerank")
            .is_some(),
        "web_search output schema must expose rerank: {}",
        web_search["outputSchema"]
    );
    assert!(
        web_search["inputSchema"]["properties"]
            .get("rerank")
            .is_some(),
        "web_search input schema missing rerank: {}",
        web_search["inputSchema"]
    );
    assert!(
        web_search["inputSchema"]["properties"]
            .get("thorough")
            .is_some(),
        "web_search input schema missing thorough: {}",
        web_search["inputSchema"]
    );
    let docs_search = tools
        .iter()
        .find(|t| t["name"] == "docs_search")
        .expect("docs_search tool");
    assert!(
        docs_search["inputSchema"]["properties"]
            .get("rerank")
            .is_some(),
        "docs_search input schema missing rerank: {}",
        docs_search["inputSchema"]
    );
    let arxiv = tools
        .iter()
        .find(|t| t["name"] == "arxiv")
        .expect("arxiv tool");
    assert!(
        arxiv.get("outputSchema").is_some(),
        "arxiv must expose an outputSchema"
    );
    assert_eq!(arxiv["annotations"]["readOnlyHint"], json!(true));
    let props = &arxiv["inputSchema"]["properties"];
    for field in [
        "query",
        "field",
        "category",
        "from_date",
        "to_date",
        "sort",
        "count",
    ] {
        assert!(
            props.get(field).is_some(),
            "arxiv input schema missing {field}: {props}"
        );
    }
    let read_page = tools
        .iter()
        .find(|t| t["name"] == "read_page")
        .expect("read_page tool");
    assert!(
        read_page["inputSchema"]["properties"]
            .get("render")
            .is_some(),
        "read_page input schema missing render: {}",
        read_page["inputSchema"]
    );
    let telegram = tools
        .iter()
        .find(|t| t["name"] == "telegram_search")
        .expect("telegram_search tool");
    for field in ["query", "kind", "count", "offset"] {
        assert!(
            telegram["inputSchema"]["properties"].get(field).is_some(),
            "telegram_search input schema missing {field}: {}",
            telegram["inputSchema"]
        );
    }

    // Every tool must be fully documented for MCP clients: title, a
    // meaningful description, safety annotations, a typed input schema with a
    // description for every field, and a structured output schema.
    for tool in &tools {
        let name = tool["name"].as_str().unwrap_or("?");
        assert!(!name.is_empty(), "tool without a name: {tool}");
        let title = tool["title"].as_str().unwrap_or("");
        assert!(!title.is_empty(), "{name}: missing title");
        let desc = tool["description"].as_str().unwrap_or("");
        assert!(
            desc.len() > 40,
            "{name}: description is too short: {desc:?}"
        );
        let ann = &tool["annotations"];
        assert_eq!(
            ann["readOnlyHint"],
            json!(true),
            "{name}: readOnlyHint: {ann}"
        );
        assert_eq!(
            ann["destructiveHint"],
            json!(false),
            "{name}: destructiveHint: {ann}"
        );
        assert_eq!(
            ann["idempotentHint"],
            json!(true),
            "{name}: idempotentHint: {ann}"
        );
        assert_eq!(
            ann["openWorldHint"],
            json!(true),
            "{name}: openWorldHint: {ann}"
        );
        let input = &tool["inputSchema"];
        assert_eq!(
            input["type"],
            json!("object"),
            "{name}: inputSchema: {input}"
        );
        let props = input["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("{name}: inputSchema has no properties: {input}"));
        assert!(!props.is_empty(), "{name}: empty inputSchema");
        for (prop, schema) in props {
            let d = schema["description"].as_str().unwrap_or("");
            assert!(
                !d.is_empty(),
                "{name}.{prop}: missing field description: {schema}"
            );
        }
        let output = &tool["outputSchema"];
        assert_eq!(
            output["type"],
            json!("object"),
            "{name}: missing outputSchema: {output}"
        );
        let out_props = output["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("{name}: outputSchema has no properties: {output}"));
        assert!(!out_props.is_empty(), "{name}: empty outputSchema");
    }
}

#[test]
fn offline_initialize_exposes_server_info_and_instructions() {
    let client = McpClient::start();
    let init = &client.init;
    assert_eq!(
        init["serverInfo"]["name"],
        json!("mcp-open-fast-websearch"),
        "server name: {init}"
    );
    assert_eq!(
        init["serverInfo"]["version"],
        json!(env!("CARGO_PKG_VERSION")),
        "server version: {init}"
    );
    assert!(
        init["capabilities"]["tools"].is_object(),
        "tools capability: {init}"
    );
    let instructions = init["instructions"].as_str().unwrap_or("");
    for needle in [
        "web_search",
        "news",
        "wiki",
        "docs_search",
        "hf_search",
        "arxiv",
        "telegram_search",
        "wayback",
        "read_page",
        "thorough",
        "rerank",
        "render",
        "freshness",
    ] {
        assert!(
            instructions.contains(needle),
            "server instructions must mention {needle}: {instructions}"
        );
    }
}

#[test]
fn offline_validation_errors_are_reported() {
    let mut client = McpClient::start();
    let empty_query = client.request(
        "tools/call",
        json!({"name": "web_search", "arguments": {"query": "   "}}),
    );
    let rejected =
        empty_query.get("error").is_some() || empty_query["result"]["isError"] == json!(true);
    assert!(rejected, "empty query must be rejected: {empty_query}");

    let unknown_tool = client.request(
        "tools/call",
        json!({"name": "definitely_not_a_tool", "arguments": {}}),
    );
    let rejected =
        unknown_tool.get("error").is_some() || unknown_tool["result"]["isError"] == json!(true);
    assert!(rejected, "unknown tool must be rejected: {unknown_tool}");

    let missing_required = client.request("tools/call", json!({"name": "arxiv", "arguments": {}}));
    let rejected = missing_required.get("error").is_some()
        || missing_required["result"]["isError"] == json!(true);
    assert!(
        rejected,
        "missing required argument must be rejected: {missing_required}"
    );
}

#[test]
#[ignore = "live network: arXiv API"]
fn live_arxiv() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "arxiv",
        json!({
            "query": "mixture of experts",
            "category": "cs.CL",
            "sort": "date",
            "count": 3
        }),
    );
    assert!(
        out["error"].is_null() || out.get("error").is_none(),
        "arxiv error: {out}"
    );
    let results = out["results"].as_array().expect("results array");
    assert!(!results.is_empty(), "expected arXiv results: {out}");
    let first = &results[0];
    assert!(!first["arxiv_id"].as_str().unwrap_or("").is_empty());
    assert!(!first["title"].as_str().unwrap_or("").is_empty());
    assert!(first["abs_url"]
        .as_str()
        .unwrap_or("")
        .starts_with("https://arxiv.org/"));
    assert!(first["pdf_url"].as_str().unwrap_or("").contains("/pdf/"));
    assert!(first["authors"].as_array().is_some_and(|a| !a.is_empty()));
    assert!(out["search_query"]
        .as_str()
        .unwrap_or("")
        .contains("cat:cs.CL"));
    assert!(out["total_results"].as_u64().is_some_and(|n| n > 0));
    println!(
        "arxiv: total={} first={:?} ({}) published={} cats={:?}",
        out["total_results"],
        first["title"],
        first["arxiv_id"],
        first["published"],
        first["primary_category"]
    );
}

#[test]
#[ignore = "live network: web search engines"]
fn live_web_search_ru() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "web_search",
        json!({"query": "rust tokio асинхронность", "count": 5}),
    );
    let results = out["results"].as_array().cloned().unwrap_or_default();
    assert!(!results.is_empty(), "expected web results: {out}");
    assert_eq!(out["lang"], json!("ru"));
    println!(
        "web_search: engines_used={:?} engines_failed={:?} results={}",
        out["engines_used"],
        out["engines_failed"],
        results.len()
    );
    for r in results.iter().take(3) {
        println!("  - [{}] {}", r["engine"], r["title"]);
    }
}

#[test]
#[ignore = "live network: Brave Search failover when Bing is disabled"]
fn live_web_search_failover_brave() {
    let mut client = McpClient::start_with_env(&[("FASTSEARCH_DISABLE_ENGINES", "bing")]);
    let out = client.call_tool(
        "web_search",
        json!({"query": "fastapi dependency injection", "count": 5}),
    );
    let results = out["results"].as_array().cloned().unwrap_or_default();
    println!(
        "failover(bing off): engines_used={:?} engines_failed={:?} elapsed_ms={} results={}",
        out["engines_used"],
        out["engines_failed"],
        out["elapsed_ms"],
        results.len()
    );
    for r in results.iter().take(5) {
        println!("  - [{}] {} | {}", r["engine"], r["title"], r["url"]);
    }
    assert!(!results.is_empty(), "expected Brave results: {out}");
    assert!(
        out["engines_used"]
            .as_array()
            .is_some_and(|v| v.iter().any(|x| x == "brave")),
        "expected brave in engines_used: {out}"
    );
    for r in &results {
        let url = r["url"].as_str().unwrap_or("");
        assert!(
            url.starts_with("http"),
            "result URL must be resolved: {url}"
        );
        assert!(
            !url.contains("/go/v1/"),
            "cloak token leaked into URL: {url}"
        );
        assert!(
            !url.contains("search.brave.com"),
            "brave internal URL leaked: {url}"
        );
    }
}

#[test]
#[ignore = "live network: opt-in Mwmbl independent index"]
fn live_web_search_mwmbl() {
    // Mwmbl is opt-in (FASTSEARCH_MWMBL=1); disable the Bing/Brave/DDG path so
    // the assertion proves Mwmbl itself answered.
    let mut client = McpClient::start_with_env(&[
        ("FASTSEARCH_MWMBL", "1"),
        ("FASTSEARCH_DISABLE_ENGINES", "bing,brave,ddg"),
    ]);
    let out = client.call_tool(
        "web_search",
        json!({"query": "rust tokio async runtime", "count": 5}),
    );
    let results = out["results"].as_array().cloned().unwrap_or_default();
    println!(
        "mwmbl: engines_used={:?} engines_failed={:?} elapsed_ms={} results={}",
        out["engines_used"],
        out["engines_failed"],
        out["elapsed_ms"],
        results.len()
    );
    for r in results.iter().take(5) {
        println!("  - [{}] {} | {}", r["engine"], r["title"], r["url"]);
    }
    assert!(!results.is_empty(), "expected Mwmbl results: {out}");
    assert!(
        out["engines_used"]
            .as_array()
            .is_some_and(|v| v.iter().any(|x| x == "mwmbl")),
        "expected mwmbl in engines_used: {out}"
    );
}

#[test]
#[ignore = "live network: thorough RRF fan-out waits for all engines"]
fn live_web_search_thorough() {
    let mut client = McpClient::start_with_env(&[("FASTSEARCH_DISABLE_ENGINES", "bing")]);
    let out = client.call_tool(
        "web_search",
        json!({"query": "rust async runtime", "count": 5, "thorough": true}),
    );
    let results = out["results"].as_array().cloned().unwrap_or_default();
    println!(
        "thorough: engines_used={:?} engines_failed={:?} elapsed_ms={} results={}",
        out["engines_used"],
        out["engines_failed"],
        out["elapsed_ms"],
        results.len()
    );
    assert!(
        !results.is_empty(),
        "expected results in thorough mode: {out}"
    );
    assert!(
        out["engines_used"]
            .as_array()
            .is_some_and(|v| !v.is_empty()),
        "expected at least one engine used: {out}"
    );
}

#[cfg(feature = "rerank")]
#[test]
#[ignore = "live network + local model: web search with native CPU rerank"]
fn live_web_search_rerank() {
    // Requires the Q8_0 model in ~/.cache/fastsearch/models (or FASTSEARCH_MODEL_DIR).
    let mut client = McpClient::start_with_env(&[
        ("FASTSEARCH_RERANK", "edge"),
        ("FASTSEARCH_RERANK_TIMEOUT_MS", "5000"),
    ]);
    let out = client.call_tool(
        "web_search",
        json!({"query": "что такое dependency injection python", "count": 8}),
    );
    let results = out["results"].as_array().cloned().unwrap_or_default();
    println!(
        "rerank: engines_used={:?} results={} rerank={}",
        out["engines_used"],
        results.len(),
        out["rerank"]
    );
    assert!(!results.is_empty(), "expected web results: {out}");
    let info = out
        .get("rerank")
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| panic!("rerank info missing: {out}"));
    let model = info["model"].as_str().unwrap_or("");
    assert!(
        model.contains("edge"),
        "expected RU edge model, got {model:?}"
    );
    let scored = info["scored"].as_u64().unwrap_or(0);
    assert!(
        scored >= 2 && scored as usize <= results.len(),
        "unexpected scored={scored} results={}",
        results.len()
    );
    assert!(
        info["ms"].as_u64().is_some_and(|ms| ms > 0),
        "rerank ms missing: {info}"
    );
    for r in &results {
        let url = r["url"].as_str().unwrap_or("");
        assert!(
            url.starts_with("http"),
            "result URL must be resolved: {url}"
        );
    }
}

#[cfg(feature = "rerank")]
#[test]
#[ignore = "live network + local model: auto rerank = one multilingual model for EN"]
fn live_web_search_rerank_auto_en() {
    // `FASTSEARCH_RERANK=auto` must rerank EN queries with the single
    // multilingual default (ru-reranker-edge-150m), not a language split.
    let mut client = McpClient::start_with_env(&[
        ("FASTSEARCH_RERANK", "auto"),
        ("FASTSEARCH_RERANK_TIMEOUT_MS", "5000"),
    ]);
    let out = client.call_tool(
        "web_search",
        json!({"query": "rust tokio async runtime best practices", "count": 8}),
    );
    let results = out["results"].as_array().cloned().unwrap_or_default();
    println!(
        "rerank auto/EN: engines_used={:?} results={} rerank={}",
        out["engines_used"],
        results.len(),
        out["rerank"]
    );
    assert!(!results.is_empty(), "expected web results: {out}");
    let info = out
        .get("rerank")
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| panic!("rerank info missing: {out}"));
    let model = info["model"].as_str().unwrap_or("");
    assert!(
        model.contains("edge"),
        "auto must use the single multilingual model, got {model:?}"
    );
}

#[cfg(feature = "rerank")]
#[test]
#[ignore = "live network + local model: per-request rerank flag overrides env and cache key"]
fn live_web_search_rerank_param() {
    // Env `off` (unset): an explicit `rerank: true` enables the stage for
    // this request only.
    let mut client = McpClient::start_with_env(&[("FASTSEARCH_RERANK_TIMEOUT_MS", "5000")]);
    let out = client.call_tool(
        "web_search",
        json!({"query": "fastapi dependency injection", "count": 6, "rerank": true}),
    );
    let results = out["results"].as_array().cloned().unwrap_or_default();
    assert!(!results.is_empty(), "expected web results: {out}");
    let info = out
        .get("rerank")
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| panic!("rerank info missing with rerank: true (env off): {out}"));
    assert!(
        info["scored"].as_u64().unwrap_or(0) >= 2,
        "unexpected scored: {info}"
    );
    assert!(
        info["ms"].as_u64().is_some_and(|ms| ms > 0),
        "rerank ms missing: {info}"
    );
    println!("rerank param (env off, rerank: true): {}", info["model"]);

    // Env `auto`: the same query with `rerank: false` must be a separate cache
    // entry without the stage, and `rerank: true` must not reuse it.
    let mut client = McpClient::start_with_env(&[
        ("FASTSEARCH_RERANK", "auto"),
        ("FASTSEARCH_RERANK_TIMEOUT_MS", "5000"),
    ]);
    let plain = client.call_tool(
        "web_search",
        json!({"query": "fastapi dependency injection", "count": 6, "rerank": false}),
    );
    assert!(
        plain.get("rerank").map(|v| v.is_null()).unwrap_or(true),
        "rerank: false must skip the stage even with FASTSEARCH_RERANK=auto: {plain}"
    );
    assert!(
        !plain["results"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .is_empty(),
        "expected results: {plain}"
    );
    let explicit = client.call_tool(
        "web_search",
        json!({"query": "fastapi dependency injection", "count": 6, "rerank": true}),
    );
    assert!(
        explicit.get("rerank").filter(|v| !v.is_null()).is_some(),
        "rerank: true must not be served from the rerank: false cache entry: {explicit}"
    );
    println!(
        "rerank param (env auto): rerank:false cached={} ok, rerank:true cached={} ok",
        plain["cached"], explicit["cached"]
    );

    // docs_search accepts the same per-request flag.
    let docs = client.call_tool(
        "docs_search",
        json!({"query": "fastapi dependencies", "count": 5, "rerank": true}),
    );
    let docs_results = docs["results"].as_array().cloned().unwrap_or_default();
    assert!(!docs_results.is_empty(), "expected docs results: {docs}");
    assert!(
        docs.get("rerank").filter(|v| !v.is_null()).is_some(),
        "docs_search rerank: true must report rerank info: {docs}"
    );
    println!(
        "docs_search rerank param: platform={:?} rerank={}",
        docs["platform"], docs["rerank"]
    );
}

#[test]
#[ignore = "live network: news RSS"]
fn live_news() {
    let mut client = McpClient::start();
    let out = client.call_tool("news", json!({"query": "технологии", "count": 5}));
    assert!(
        !out["results"].as_array().map(Vec::is_empty).unwrap_or(true),
        "expected news: {out}"
    );
    println!(
        "news: engine={:?} error={:?} n={}",
        out["engine"],
        out["error"],
        out["results"].as_array().map(Vec::len).unwrap_or(0)
    );
}

#[test]
#[ignore = "live network: Wikipedia API"]
fn live_wiki() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "wiki",
        json!({"query": "Rust programming language", "count": 3}),
    );
    assert!(
        !out["results"].as_array().map(Vec::is_empty).unwrap_or(true),
        "expected wiki results: {out}"
    );
}

#[test]
#[ignore = "live network: docs platform detection"]
fn live_docs_search() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "docs_search",
        json!({"query": "fastapi dependency injection", "count": 5}),
    );
    assert!(
        !out["results"].as_array().map(Vec::is_empty).unwrap_or(true),
        "expected docs results: {out}"
    );
    assert!(
        out["platform"].as_str().is_some(),
        "expected detected platform: {out}"
    );
    println!(
        "docs: domain={:?} source={} platform={:?} note={:?} engines_used={:?} n={}",
        out["domain"],
        out["domain_source"],
        out["platform"],
        out["note"],
        out["engines_used"],
        out["results"].as_array().map(Vec::len).unwrap_or(0)
    );
    for r in out["results"]
        .as_array()
        .map(|v| v.iter().take(3))
        .into_iter()
        .flatten()
    {
        println!("  - {} | {}", r["title"], r["url"]);
    }
}

#[test]
#[ignore = "live network: Telegram search (Lyzem + TgramSearch)"]
fn live_telegram_search() {
    let mut client = McpClient::start();
    let channels = client.call_tool(
        "telegram_search",
        json!({"query": "python", "kind": "channels", "count": 5}),
    );
    let ch_results = channels["results"].as_array().cloned().unwrap_or_default();
    println!(
        "telegram channels: sources_used={:?} sources_failed={:?} results={}",
        channels["sources_used"],
        channels["sources_failed"],
        ch_results.len()
    );
    for r in ch_results.iter().take(3) {
        println!("  - {} | {} | {:?}", r["title"], r["url"], r["stats"]);
    }
    assert!(
        !ch_results.is_empty(),
        "expected Telegram channels: {channels}"
    );
    assert!(
        channels["sources_used"]
            .as_array()
            .is_some_and(|v| !v.is_empty()),
        "expected a source in sources_used: {channels}"
    );

    let messages = client.call_tool(
        "telegram_search",
        json!({"query": "fastapi", "kind": "messages", "count": 5}),
    );
    let msg_results = messages["results"].as_array().cloned().unwrap_or_default();
    println!(
        "telegram messages: sources_used={:?} sources_failed={:?} results={}",
        messages["sources_used"],
        messages["sources_failed"],
        msg_results.len()
    );
    for r in msg_results.iter().take(3) {
        println!("  - {} | {} | {}", r["title"], r["url"], r["snippet"]);
    }
    assert!(
        !msg_results.is_empty(),
        "expected Telegram message results: {messages}"
    );
    for r in &msg_results {
        assert!(
            r["url"].as_str().unwrap_or("").starts_with("https://"),
            "result URL must be absolute: {r}"
        );
    }
}

#[test]
#[ignore = "live network: Telegram channel fallback (Lyzem disabled → TgramSearch)"]
fn live_telegram_fallback_tgramsearch() {
    let mut client = McpClient::start_with_env(&[("FASTSEARCH_DISABLE_ENGINES", "lyzem")]);
    let out = client.call_tool(
        "telegram_search",
        json!({"query": "python", "kind": "channels", "count": 5}),
    );
    let results = out["results"].as_array().cloned().unwrap_or_default();
    println!(
        "telegram fallback: sources_used={:?} sources_failed={:?} results={}",
        out["sources_used"],
        out["sources_failed"],
        results.len()
    );
    for r in results.iter().take(3) {
        println!("  - {} | {} | {:?}", r["title"], r["url"], r["stats"]);
    }
    assert!(!results.is_empty(), "expected TgramSearch channels: {out}");
    assert!(
        out["sources_used"]
            .as_array()
            .is_some_and(|v| v.iter().any(|x| x == "tgramsearch")),
        "expected tgramsearch in sources_used: {out}"
    );
}

#[test]
#[ignore = "live network: Hugging Face + arXiv"]
fn live_hf_search() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "hf_search",
        json!({"query": "qwen3", "kind": "models", "count": 3}),
    );
    assert!(
        !out["results"].as_array().map(Vec::is_empty).unwrap_or(true),
        "expected HF results: {out}"
    );
}

#[cfg(feature = "browser")]
#[test]
#[ignore = "requires Chrome/Chromium + a local HTTP server: JS rendering through MCP read_page"]
fn live_read_page_browser_render() {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buf = [0u8; 2048];
            let _ = stream.read(&mut buf);
            // The visible text exists only after JS runs (base64 payload), so
            // the static HTML extraction cannot contain it.
            let html = r#"<!doctype html><html><body><div id="root"></div><script>
                document.getElementById('root').innerHTML = atob('PGgxPk1DUCByZW5kZXJlZCB0aXRsZTwvaDE+PHA+Q29udGVudCBpbmplY3RlZCBieSBKYXZhU2NyaXB0IGluIHRoZSBicm93c2VyIHJlbmRlcmluZyB0ZXN0LCBsb25nIGVub3VnaCB0byBiZSBleHRyYWN0ZWQuPC9wPg==');
            </script></body></html>"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                html.len(),
                html
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let url = format!("http://{addr}/");
    let mut client = McpClient::start_with_env(&[
        ("FASTSEARCH_BROWSER", "auto"),
        ("FASTSEARCH_BROWSER_PREWARM", "1"),
    ]);
    // Auto mode: static HTML is a JS shell → browser render without a flag.
    let auto = client.call_tool("read_page", json!({"url": url, "max_chars": 4000}));
    println!(
        "browser read_page (auto): via={} content_len={}",
        auto["via"],
        auto["content"].as_str().unwrap_or("").len()
    );
    assert_eq!(
        auto["via"],
        json!("browser"),
        "auto mode should render a JS shell: {auto}"
    );

    let out = client.call_tool(
        "read_page",
        json!({"url": url, "render": true, "max_chars": 4000}),
    );
    println!(
        "browser read_page: via={} title={:?} content_len={}",
        out["via"],
        out["title"],
        out["content"].as_str().unwrap_or("").len()
    );
    assert_eq!(
        out["via"],
        json!("browser"),
        "expected the browser path: {out}"
    );
    assert!(
        out["content"]
            .as_str()
            .unwrap_or("")
            .contains("Content injected by JavaScript"),
        "expected JS-injected content: {out}"
    );
}

#[test]
#[ignore = "live network: page fetch"]
fn live_read_page() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "read_page",
        json!({"url": "https://www.rust-lang.org/learn", "max_chars": 2000}),
    );
    assert!(
        !out["content"].as_str().unwrap_or("").is_empty(),
        "expected page content: {out}"
    );
    assert_eq!(out["via"], json!("direct"));
}

#[test]
#[ignore = "live network: Wayback API"]
fn live_wayback() {
    let mut client = McpClient::start();
    let out = client.call_tool("wayback", json!({"url": "example.com", "limit": 3}));
    assert!(
        out["closest"].is_object(),
        "expected closest snapshot: {out}"
    );
}

#[test]
#[ignore = "live network: llms.txt index"]
fn live_docs_llms_txt() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "docs_search",
        json!({"query": "useEffect cleanup", "site": "react.dev", "count": 5}),
    );
    println!(
        "llms.txt: platform={:?} note={:?} n={}",
        out["platform"],
        out["note"],
        out["results"].as_array().map(Vec::len).unwrap_or(0)
    );
    for r in out["results"]
        .as_array()
        .map(|v| v.iter().take(3))
        .into_iter()
        .flatten()
    {
        println!("  - {} | {}", r["title"], r["url"]);
    }
    assert_eq!(out["platform"], json!("llms"));
    assert!(
        !out["results"].as_array().map(Vec::is_empty).unwrap_or(true),
        "expected llms results: {out}"
    );
}

#[test]
#[ignore = "live network: llms-full.txt document"]
fn live_docs_llms_full() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "docs_search",
        json!({"query": "relation fields migrate", "site": "prisma.io/docs", "count": 5}),
    );
    println!(
        "llms-full: platform={:?} note={:?} n={}",
        out["platform"],
        out["note"],
        out["results"].as_array().map(Vec::len).unwrap_or(0)
    );
    for r in out["results"]
        .as_array()
        .map(|v| v.iter().take(3))
        .into_iter()
        .flatten()
    {
        println!("  - {} | {}", r["title"], r["url"]);
    }
    assert_eq!(out["platform"], json!("llms-full"));
    assert!(
        !out["results"].as_array().map(Vec::is_empty).unwrap_or(true),
        "expected llms-full results: {out}"
    );
}

#[test]
#[ignore = "live network: Sphinx native index"]
fn live_docs_sphinx() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "docs_search",
        json!({"query": "argparse subcommands", "site": "docs.python.org", "count": 5}),
    );
    println!(
        "sphinx: platform={:?} domain={:?} n={}",
        out["platform"],
        out["domain"],
        out["results"].as_array().map(Vec::len).unwrap_or(0)
    );
    for r in out["results"]
        .as_array()
        .map(|v| v.iter().take(3))
        .into_iter()
        .flatten()
    {
        println!("  - {} | {}", r["title"], r["url"]);
    }
    assert_eq!(out["platform"], json!("sphinx"));
    assert!(
        !out["results"].as_array().map(Vec::is_empty).unwrap_or(true),
        "expected sphinx results: {out}"
    );
}

#[test]
#[ignore = "live network: Docusaurus site (sitemap → page content)"]
fn live_docs_docusaurus() {
    let mut client = McpClient::start();
    let out = client.call_tool(
        "docs_search",
        json!({"query": "plugin lifecycle", "site": "docusaurus.io", "count": 5}),
    );
    println!(
        "docusaurus: platform={:?} note={:?} n={}",
        out["platform"],
        out["note"],
        out["results"].as_array().map(Vec::len).unwrap_or(0)
    );
    for r in out["results"]
        .as_array()
        .map(|v| v.iter().take(3))
        .into_iter()
        .flatten()
    {
        println!("  - {} | {}", r["title"], r["url"]);
    }
    assert!(
        !out["results"].as_array().map(Vec::is_empty).unwrap_or(true),
        "expected docusaurus results: {out}"
    );
}
