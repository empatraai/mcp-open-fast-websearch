# AGENTS.md — guide for AI agents working with this repository

> **Read this file first.** It tells you what `mcp-open-fast-websearch` is, how
> to build, test and use it, how to connect it to MCP clients on your own, where
> the code lives, and which rules are non-negotiable when changing it.
>
> Audience: coding agents (Claude Code, OpenAI Codex, Cursor, Gemini CLI, …) and
> the humans who review their work. `CLAUDE.md` imports this file.

## 1. What this project is

`mcp-open-fast-websearch` (crate `fastsearch_rs`, license MIT, © Empatra AI) is
a **Model Context Protocol (MCP) server for open, key-free web search**, written
in Rust. It runs as a single binary and speaks **stdio** (default) or
**Streamable HTTP** (`/mcp`).

- **9 tools**: `web_search`, `news`, `wiki`, `docs_search`, `arxiv`,
  `hf_search`, `telegram_search`, `wayback`, `read_page`.
- **No API keys, no paid services.** Free engines (Bing HTML, Brave Search,
  DuckDuckGo HTML, optional SearXNG, opt-in Mwmbl) and open APIs (Wikipedia,
  arXiv, Hugging Face, Google/Bing News RSS, Wayback, Lyzem/TgramSearch).
- **RU/EN-first** language handling, date extraction, freshness filtering,
  reciprocal-rank fusion (RRF) across engines, smart retries, circuit breakers.
- **`docs_search`** resolves the official documentation site, detects its
  platform (MkDocs/Material, Sphinx/ReadTheDocs, mdBook, WordPress, MediaWiki)
  and searches inside its index, `llms.txt`/`llms-full.txt`, sitemaps, feeds
  or a bounded crawl.
- **Optional features** (Cargo features, off in the default build):
  - `rerank` — local int4 cross-encoder `ru-reranker-edge-150m` (CPU);
  - `vulkan` — GPU backend through wgpu (Metal/Vulkan/DX12, CPU fallback always);
  - `browser` — JS rendering through system Chrome/Chromium over CDP.
- Current version: **1.0.2**. Repository:
  <https://github.com/empatraai/mcp-open-fast-websearch>.

## 2. If you are asked to install and connect the server

You can do everything below yourself with shell commands / file edits. If the
target client is unclear, detect it: `command -v claude`, `command -v codex`,
`~/.codex/config.toml`, `~/.cursor/mcp.json`,
`~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or
`%APPDATA%\Claude\claude_desktop_config.json` (Windows).

### 2.1 Install (permanent URLs, always the latest release)

macOS / Linux (full build → `~/.local/bin/mcp-open-fast-websearch`):

```bash
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh
```

Windows x64 (PowerShell → `%USERPROFILE%\.local\bin\mcp-open-fast-websearch.exe`,
adds it to the user `PATH`):

```powershell
irm https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.ps1 | iex
```

Options (env vars for both installers): `VARIANT=default` (base build) or
`VARIANT=full` (default), `INSTALL_DIR=<dir>`, `VERSION=v1.0.2` (pin a release).
The default `latest` path uses version-less assets under
`https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/`
and SHA-256 verification; re-running the installer upgrades in place.

Verify:

```bash
mcp-open-fast-websearch --version   # mcp-open-fast-websearch 1.0.2
```

When working inside a source checkout, the equivalent binary is
`target/release/mcp-open-fast-websearch` after building (§4).

### 2.2 Register with an MCP client

Use the **absolute path** to the binary (clients do not expand `~`/`$HOME` in
JSON configs). Optional env: `FASTSEARCH_RERANK=auto` (full build: rerank every
`web_search`/`docs_search`), `FASTSEARCH_BROWSER=auto` (full build with Chrome:
render JS-only pages), `FASTSEARCH_CACHE_DIR=<dir>`.

**Claude Code** (writes user-level config):

```bash
claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
# with optional features:
claude mcp add --scope user --env FASTSEARCH_RERANK=auto --env FASTSEARCH_BROWSER=auto \
  websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
```

**OpenAI Codex CLI**:

```bash
codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
# or with env flags:
codex mcp add websearch --env FASTSEARCH_RERANK=auto --env FASTSEARCH_BROWSER=auto \
  -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
```

Or edit `~/.codex/config.toml`:

```toml
[mcp_servers.websearch]
command = "/Users/<you>/.local/bin/mcp-open-fast-websearch"
args = ["--transport", "stdio"]
env = { FASTSEARCH_RERANK = "auto", FASTSEARCH_BROWSER = "auto" }
```

**Claude Desktop / Cursor / Windsurf / Cline / generic stdio JSON**
(`~/.cursor/mcp.json`, `~/Library/Application Support/Claude/claude_desktop_config.json`, …):

```json
{
  "mcpServers": {
    "websearch": {
      "command": "/Users/<you>/.local/bin/mcp-open-fast-websearch",
      "args": ["--transport", "stdio"],
      "env": { "FASTSEARCH_RERANK": "auto", "FASTSEARCH_BROWSER": "auto" }
    }
  }
}
```

**Streamable HTTP** (one shared local server):

```bash
mcp-open-fast-websearch --transport streamable-http --host 127.0.0.1 --port 8383
# MCP endpoint: http://127.0.0.1:8383/mcp
claude mcp add --transport http --scope user websearch http://127.0.0.1:8383/mcp
```

Per-client details and extra clients (Gemini CLI, OpenCode, …) live in
[`docs/CLIENTS.md`](docs/CLIENTS.md).

### 2.3 Smoke-test the connection

Ask the client to call `web_search` with `{"query": "rust async runtime", "count": 3}`
(or call the binary directly with the JSON-RPC snippet in §4.2). A healthy
result has a Markdown text block (numbered links with `domain · date · engine`
lines) and a matching `structuredContent` JSON object. Partial upstream
failures are reported in `engines_failed` / `sources_failed` and are not
errors — the returned results stay usable.

## 3. Repository map

| Path | Responsibility |
|---|---|
| `src/main.rs` | CLI (`--transport stdio\|streamable-http`, `--host`, `--port`), env usage, startup prewarm |
| `src/lib.rs` | Module exports and `VERSION` |
| `src/server.rs` | `FastSearchServer`: all 9 MCP tools, argument/output models, `outputSchema`, server instructions, hedged fan-out, RRF merge, cache handling |
| `src/engines/` | One module per source: `bing.rs`, `brave.rs`, `ddg.rs`, `searxng.rs`, `mwmbl.rs`, `wikipedia.rs`, `google_news.rs` (`google_news` + `bing_news`), `arxiv.rs`, `huggingface.rs`, `telegram.rs` (Lyzem + TgramSearch), `wayback.rs` |
| `src/http.rs` | Shared HTTP clients (`reqwest`, `primp` for DDG), per-engine rate gates, circuit breaker (`EngineHealth`), retry policy (`Retry-After`, backoff), URL normalisation |
| `src/clean.rs` | Result sanitising: HTML entities, zero-width/control chars, tracking params, URL percent-encoding, news suffix, Telegram promo/spam/junk, HTML stripping |
| `src/render.rs` | Chat-facing Markdown rendering (`ChatRender` for every output + `Page`), `FASTSEARCH_OUTPUT=json` |
| `src/schema.rs` | `PlainU32` JSON-schema helper (plain `integer`/`minimum`, no `format` hints) |
| `src/types.rs` | `SearchResult` (+ `sanitize()`), `EngineError`, `EngineResult` |
| `src/lang.rs` | RU/EN detection, locale profiles (Bing `mkt`, DDG `kl`, news `hl/gl/ceid`, Wikipedia lang) |
| `src/dates.rs` | Date parsing (RU/EN), freshness detection, sorting/enrichment |
| `src/rank.rs` | BM25/BM25F ranking, stemming, snippets |
| `src/docs_registry.rs` | Curated registry of official docs sites |
| `src/docs_platforms.rs` | Docs platform detection + native indexes (MkDocs, Sphinx, mdBook, WordPress, MediaWiki, sitemaps) |
| `src/docs_deep.rs` | Deep in-site search: `llms-full.txt`, `llms.txt`, sitemaps, feeds, BM25 content ranking, bounded crawl, deadlines |
| `src/extract.rs` | `read_page`: robots.txt, readability + `html2md`, main-container fallback, Wayback/Jina fallback chain |
| `src/browser.rs` | `--features browser`: headless Chrome via `chromiumoxide`/CDP, tab pool, resource blocking, extraction, timeouts |
| `src/rerank.rs`, `src/rerank/` | `--features rerank`: model download/cache, tokenizer, native int4 GEMM (CPU + NEON), wgpu GPU backend (`gpu.rs`, `shaders/`), safetensors→GGUF conversion |
| `src/cache.rs` | Memory + disk TTL cache (`CACHE_KEY_VERSION` prefixes every key) |
| `install.sh`, `install.ps1` | One-line installers (macOS/Linux, Windows x64); permanent `/releases/latest/download/…` assets |
| `tests/` | `mcp_stdio.rs` (offline MCP E2E), fixtures (Brave SERP HTML), ignored live tests |
| `tools/modelbench/` | Python research harness (reranker/embedding benchmarks) — never a runtime dependency |
| `tools/dsh-e2e/` | End-to-end runs through DeepSeek Harness; `REPORT.md` records engine/audit findings |
| `.github/workflows/` | `ci.yml` (fmt, clippy, tests, feature checks), `release.yml` (5 targets → versioned + permanent alias assets) |

## 4. Build, test, lint

Requirements: Rust **1.93+** (current stable 1.100 is tested). CI runs on
Ubuntu with `--locked`; keep `Cargo.lock` in sync when bumping dependencies.

### 4.1 Commands

```bash
# base build (~19 MB, all 9 tools, no optional features)
cargo build --release --locked

# full build: local reranker + GPU (wgpu) + headless-Chrome JS rendering
cargo build --release --locked --features "rerank,vulkan,browser"

# formatting / linting (must be clean, CI treats warnings as errors)
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo clippy --all-targets --locked --features "rerank,vulkan,browser" -- -D warnings

# tests — offline, fast
cargo test --lib --locked
cargo test --test mcp_stdio offline_ --locked
cargo test --lib --locked --features "rerank,vulkan,browser"

# live network tests are #[ignore]d; run one at a time if needed
cargo test --lib --features "rerank,vulkan,browser" -- --ignored --test-threads=1
```

Most tests are unit tests in the module they cover (parsers, retry policy,
circuit breaker, cleaning, RRF, render, schema, docs platforms, rerank kernels).
Do not make unit tests depend on the network. `target/` is large (full build
includes wgpu/candle); clean old artifacts if disk space matters.

### 4.2 Run and probe without a client

```bash
./target/release/mcp-open-fast-websearch --version
./target/release/mcp-open-fast-websearch --transport stdio
./target/release/mcp-open-fast-websearch --transport streamable-http --host 127.0.0.1 --port 8383
```

Minimal stdio JSON-RPC smoke test (stdlib-only Python):

```python
import json, os, subprocess
BIN = os.path.expanduser("~/.local/bin/mcp-open-fast-websearch")  # or ./target/release/...
p = subprocess.Popen([BIN, "--transport", "stdio"], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                     env={**os.environ, "FASTSEARCH_CACHE_DIR": "/tmp/fs-smoke"})
n = 0
def rpc(method, params):
    global n; n += 1
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params}) + "\n")
    p.stdin.flush()
    while True:
        d = json.loads(p.stdout.readline())
        if d.get("id") == n: return d
print(rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                         "clientInfo": {"name": "smoke", "version": "0"}})["result"]["serverInfo"])
p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n"); p.stdin.flush()
tools = rpc("tools/list", {})["result"]["tools"]
print(len(tools), [t["name"] for t in tools])   # expect 9 tools, all with outputSchema
r = rpc("tools/call", {"name": "web_search", "arguments": {"query": "rust async runtime", "count": 3, "rerank": False}})
print(r["result"]["content"][0]["text"][:500])  # Markdown text block
print(sorted(r["result"]["structuredContent"].keys()))
p.terminate()
```

For quick manual probes use an isolated `FASTSEARCH_CACHE_DIR` and
`FASTSEARCH_RERANK=off` so timings/results are not polluted by cached entries
or model load.

## 5. How the server works (what to know before changing it)

- **Tool contract.** Every tool has a title, description, annotations,
  documented input schema and `output_schema` (explicit
  `schema_for_output::<T>()`), and returns `CallToolResult` via
  `server::tool_result`: one `text` block (Markdown by default, JSON when
  `FASTSEARCH_OUTPUT=json`) and the same document as `structuredContent`.
  `#[tool_handler]` carries the server instructions. Keep all of this complete
  when adding fields or tools.
- **Web search fan-out.** Engines are spawned concurrently but awaited in
  priority order: Bing → Brave → SearXNG (only if `FASTSEARCH_SEARXNG_URL` is
  set) → DDG → Mwmbl (opt-in `FASTSEARCH_MWMBL=1`). Lower-priority engines
  start after `hedge_delay` (500 ms; Bing 0) and are aborted when the window is
  already full; `thorough: true` awaits every engine. `RrfMerge` fuses lists
  with RRF (K=60), de-duplicates by `http::normalize_url`, fills missing
  metadata from duplicates, and keeps priority-engine order on ties.
- **Retries and circuit breaker.** `run_engine` retries 429 (honours
  `Retry-After` up to `FASTSEARCH_RETRY_AFTER_MAX_MS`), 5xx and transient
  network errors with exponential backoff + jitter, and empty SERPs once; the
  total stays inside the engine timeout (Brave +3 s for link resolution).
  `EngineHealth` trips after **2 consecutive failures**, base cooldown 15 s
  (doubles per repeated trip up to 4×), half-open probe after expiry, reset on
  success (`mark_ok`).
- **Brave link resolution.** Result links are cloaked as `/go/v1/<token>`.
  Sending the SERP URL as `Referer` returns `302 Location: <target>` (~0.5 s).
  Unresolved cards are dropped; **never** rebuild URLs from Brave's semantic
  `<cite>` breadcrumb (`url_from_breadcrumb` rejects non-slug segments) —
  that used to fabricate non-existent paths.
- **Result hygiene.** Engines/parsers may return noisy text; `clean.rs` runs
  both before RRF de-duplication (`SearchResult::sanitize`) and again in
  `SearchResultModel::from` (and HF/arXiv converters). Keep it conservative and
  tested. Do not strip `<expression>`-style text from web snippets globally;
  HTML stripping belongs in parsers where the input is known HTML (e.g. MkDocs
  search index, MediaWiki).
- **Dates and freshness.** `dates.rs` parses RU/EN absolute and relative dates
  from snippets/URLs; time-sensitive queries get an automatic freshness filter
  (`day|week|month`) and, unless `sort` or an explicit `rerank: true` says
  otherwise, date ordering.
- **`docs_search` pipeline.** registry → engine discovery of the domain →
  platform detection and native index (`docs_platforms.rs`) → deep search
  (`docs_deep.rs`, bounded by `FASTSEARCH_DOCS_BUDGET_MS`, default 12 s) →
  `site:`-scoped engine search → unscoped search. The stage deadline is shared:
  pass it through `Deadline::stage()` / `*_with` helpers rather than creating
  independent timeouts.
- **`read_page`.** robots.txt → direct fetch → readability/html2md (plus
  `<main>/<article>` fallback) → optional headless Chrome (`browser` feature,
  `FASTSEARCH_BROWSER=auto|on|off`) → Wayback → Jina Reader. `via` reports the
  path actually used.
- **Optional reranker.** `rerank.rs` lazily downloads `ru-reranker-edge-150m`
  into `FASTSEARCH_MODEL_DIR` (`~/.cache/fastsearch/models`), converts to GGUF
  Q8_0/int4 and runs native inference (CPU always; wgpu GPU when built with
  `vulkan`). Prewarm at startup is on when `FASTSEARCH_RERANK != off`
  (`FASTSEARCH_RERANK_PREWARM=0` disables); cold loads are serialised.
- **Caching.** `cache.rs` keys include `CACHE_KEY_VERSION`, query, lang, count,
  freshness, sort, offset, rerank/thorough flags and SearXNG presence. Empty or
  error results are **not** cached. Bump `CACHE_KEY_VERSION` whenever payload
  semantics change (it is now `"3"`).

## 6. Configuration (most useful environment variables)

Full tables: README.md §Configuration / README.ru.md. The essentials:

| Variable | Default | Meaning |
|---|---|---|
| `FASTSEARCH_TRANSPORT` | `stdio` | `stdio` or `streamable-http` (CLI flags override) |
| `FASTSEARCH_HOST` / `FASTSEARCH_PORT` | `127.0.0.1` / `8383` | HTTP bind; endpoint `/mcp` |
| `FASTSEARCH_RERANK` | `off` | `off\|auto\|edge\|mmarco\|lupe` — needs `--features rerank`; `auto` = `ru-reranker-edge-150m` for RU/EN |
| `FASTSEARCH_RERANK_PREWARM` | on if rerank ≠ off | `0` disables loading the model at startup |
| `FASTSEARCH_RERANK_GPU` | on | `off\|cpu` disables the GPU backend (CPU fallback remains) |
| `FASTSEARCH_RERANK_INT4` | `all` | `all\|weights\|off` int4 re-quantisation at load |
| `FASTSEARCH_BROWSER` | `auto` | `off\|auto\|on` — needs `--features browser` and Chrome/Chromium |
| `FASTSEARCH_BROWSER_PREWARM` | — | `1` launches Chrome and a pooled tab at startup |
| `FASTSEARCH_CHROME_PATH` / `CHROME` | auto-detect | Chrome/Chromium executable path |
| `FASTSEARCH_OUTPUT` | `markdown` | `markdown\|json` — format of the `text` block (`structuredContent` is always JSON) |
| `FASTSEARCH_CACHE_DIR` / `FASTSEARCH_CACHE_TTL` | `~/.cache/fastsearch` / `900` | Disk cache location / TTL seconds |
| `FASTSEARCH_ENGINE_TIMEOUT` | `6.0` | Per-engine timeout seconds (Brave +3 s) |
| `FASTSEARCH_DISABLE_ENGINES` | — | e.g. `bing,brave` or `lyzem,tgramsearch` (diagnostics/failover tests) |
| `FASTSEARCH_SEARXNG_URL` | — | Private SearXNG base URL (JSON API) added as an engine |
| `FASTSEARCH_MWMBL` / `FASTSEARCH_MWMBL_KEY` | — | Opt-in Mwmbl engine (CC BY-NC-SA terms, 1000 req/month anonymous) |
| `FASTSEARCH_DOCS_BUDGET_MS` | `12000` | Soft deadline for `docs_search` deep search (`0`/`off` disables) |
| `FASTSEARCH_RETRY_*`, `FASTSEARCH_RETRY_TRACE` | see README | Retry attempts/backoff/`Retry-After` cap and stderr tracing |
| `FASTSEARCH_IGNORE_ROBOTS` | — | `1` skips robots.txt checks in `read_page` (respect the web) |
| `FASTSEARCH_MODEL_DIR` | `~/.cache/fastsearch/models` | Reranker model directory |

## 7. Rules and constraints (do not break these)

1. **Rust only at runtime.** Python is allowed only in `tools/modelbench` and
   research scripts. No Node, Docker, Python or external services in the
   server's runtime path.
2. **No paid APIs, no API keys, no paywalls/CAPTCHA bypasses.** Sources must be
   free and keyless (or opt-in with their own free tier, like Mwmbl). Respect
   robots.txt, rate limits and polite timeouts. Do not add login/captcha
   circumvention.
3. **MIT license.** New code must be compatible; third-party assets keep their
   own licenses (reranker Apache-2.0; modelbench models as noted).
4. **9 tools stay self-describing.** Title, description, annotations,
   documented input fields (no forbidden JSON-schema `format` hints — use
   `PlainU32`), `output_schema`, and the Markdown text block + structured JSON
   contract.
5. **No server-side embeddings.** Research showed the cross-encoder reranker is
   better and simpler; embeddings stay out of the server.
6. **Reranker is optional** (`rerank` feature) and **always has a CPU
   fallback**; the GPU backend is an accelerator only. The browser feature is
   optional too.
7. **No vision/screenshot analysis path** for pages — keep the JS renderer +
   text extraction approach.
8. **Mwmbl stays opt-in** (`FASTSEARCH_MWMBL=1`) because of its terms/quota.
9. **Sanitise results centrally** via `clean.rs`; never invent URLs (Brave
   breadcrumbs are rejected); keep tests for every new parser/cleanup rule.
10. **Don't cache empty/error outputs**; bump `CACHE_KEY_VERSION` when the
    cached shape/meaning changes.
11. **Keep version in sync** when releasing: `Cargo.toml`, `Cargo.lock`
    (root package), `src/lib.rs` (`VERSION`), `server.json`, `CHANGELOG.md`.
12. **Installing locally:** never `cp` over a running binary in place — write
    `.new` and `mv -f` (atomic replace), otherwise a running process can be
    killed (PDEATHSIG/SIGKILL observed).
13. **Release links are permanent.** Release assets include version-less
    aliases (`mcp-open-fast-websearch-<target>[-full].tar.gz/.zip`) so
    `/releases/latest/download/…` always resolves to the newest release; keep
    `install.sh` / `install.ps1` / docs on those URLs (pinning still uses
    versioned assets).

## 8. Change recipes

- **Add or change a web engine** (`src/engines/<name>.rs`):
  1. implement `search(client, query, opts) -> EngineResult` (parse into
     `SearchResult`, set `engine`, return `Err(EngineError)` for blocks/captcha
     so `engines_failed` is honest);
  2. declare it in `engines/mod.rs`;
  3. wire it into `fanout_search` in `server.rs` (factory + priority list in
     the awaiting loop) and adjust `engine_timeout_for` / `hedge_delay` /
     `retry_after_empty` as needed;
  4. add a rate-gate interval in `http.rs::min_interval` and, if it can soft
     block, make the parser detect that (see `bing::challenged_reason`);
  5. add parser unit tests with a small HTML/JSON fixture and, for keyless
     engines, respect the source's terms.
- **Change an output model or tool signature** (`server.rs`):
  update the `#[derive(JsonSchema)]` model, the `#[tool(... output_schema =
  schema_for_output::<T>())]` attribute, `ChatRender` in `render.rs` (+ tests),
  and bump `CACHE_KEY_VERSION` if the cached payload changes meaning.
  Integer fields use `#[schemars(with = "PlainU32")]` (or `Option<PlainU32>`).
- **Add a docs platform** (`docs_platforms.rs`): detection + `parse_*` +
  `search_*` returning `SearchResult`s, bounded by `Deadline`; register it in
  `detect_and_search_within` and add tests; if it needs page content, extend
  `docs_deep.rs`.
- **Change reranking/browser behaviour**: keep model files cached, keep CPU
  fallback, update `FASTSEARCH_*` docs in README + `usage()` in `main.rs` when
  adding env vars.
- **Change cleaning rules**: put shared rules in `src/clean.rs`, add/extend
  unit tests, and make sure web snippets keep meaningful `<...>` text while
  HTML-origin parsers strip markup themselves.

## 9. Verification checklist before committing

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo clippy --all-targets --locked --features "rerank,vulkan,browser" -- -D warnings
cargo test --lib --locked
cargo test --test mcp_stdio offline_ --locked
cargo test --lib --locked --features "rerank,vulkan,browser"
cargo check --release --locked --features "rerank,vulkan,browser"
```

Plus, for behavioural changes: build the full binary, install it atomically if
needed, and run a short live probe with an isolated `FASTSEARCH_CACHE_DIR`
(remember: from some networks Bing soft-blocks and DDG returns HTTP 202; Brave
is the working general engine — see `tools/dsh-e2e/REPORT.md`). For client-facing
changes, confirm `tools/list` still returns 9 tools with `outputSchema` and no
`format` hints.

## 10. Releasing

1. Bump the version in `Cargo.toml`, `Cargo.lock` (root package), `src/lib.rs`,
   `server.json`; add a `CHANGELOG.md` section; update versioned examples in
   docs (`docs/CLIENTS.md`, installers' comments).
2. Commit on `main`, push, create an annotated tag `vX.Y.Z`, push the tag.
3. Pushing a `v*` tag runs `.github/workflows/release.yml` on macOS, Linux
   (glibc, x64 + arm64) and Windows: it builds the default and full variants,
   packages versioned archives **and version-less alias archives**, writes
   `SHA256SUMS.txt`, and uploads everything to the GitHub Release. `ci.yml` runs
   fmt/clippy/tests on pushes to `main`.
4. Verify the release: permanent URL
   `https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz`
   downloads the new version; `SHA256SUMS.txt` validates; `install.sh` /
   `install.ps1` install `--version` = `X.Y.Z`.

## 11. Known limitations and gotchas

- Engine HTML changes often; a parser may silently return fewer results. Check
  `engines_failed` and add a fixture test when fixing.
- Brave `/go/v1` resolution needs the exact SERP URL as `Referer` and an
  `Accept-Language`; tokens expire/stale cache entries may look like failures
  (cache key versioning handles that).
- DDG HTML may answer `202 anomaly challenge` depending on IP; the engine is
  kept as a fallback and its `uddg=` decoding has a regression test.
- Public SearXNG instances are rate-limited (429) — only a last-resort fallback;
  a private `FASTSEARCH_SEARXNG_URL` is better.
- `rerank` downloads the model on first use (network) and needs ~1.5–2 s cold
  load; GPU needs the `vulkan` feature and a working wgpu backend (CPU fallback
  always works). `fastsearch` logs backend/prewarm lines to stderr.
- `browser` needs Chrome/Chromium installed (`FASTSEARCH_CHROME_PATH`); pages
  behind Cloudflare/login are unreadable; `read_page` reports `via: "none"`.
- `read_page` respects robots.txt unless `FASTSEARCH_IGNORE_ROBOTS=1`.
- JSON schema: avoid `format: uint32/uint64/uint` (clients warn); use
  `PlainU32`.
- The disk cache survives upgrades; an isolated `FASTSEARCH_CACHE_DIR` is the
  easiest way to debug stale-looking results.

## 12. Read next

- [`README.md`](README.md) / [`README.ru.md`](README.ru.md) — full feature,
  setup and benchmark documentation;
- [`docs/CLIENTS.md`](docs/CLIENTS.md) — copy-paste setup for every MCP client;
- [`CHANGELOG.md`](CHANGELOG.md) — what changed and why;
- [`tools/dsh-e2e/REPORT.md`](tools/dsh-e2e/REPORT.md) — end-to-end audit
  findings (engine blocks, fixes, timings);
- [`tools/modelbench/README.md`](tools/modelbench/README.md) — reranker/embedding
  benchmarks and how to reproduce them;
- [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md).
