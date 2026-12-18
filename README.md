<p align="center">
  <img src="docs/assets/banner.png" alt="mcp-open-fast-websearch — open, key-free web search for AI agents" width="100%">
</p>

<p align="center">
  <a href="https://github.com/empatraai/mcp-open-fast-websearch/releases"><img src="https://img.shields.io/github/v/release/empatraai/mcp-open-fast-websearch?color=38bdf8" alt="Latest release"></a>
  <a href="https://github.com/empatraai/mcp-open-fast-websearch/actions/workflows/ci.yml"><img src="https://github.com/empatraai/mcp-open-fast-websearch/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
  <a href="https://www.rust-lang.org"><img src="https://img.shields.io/badge/Rust-1.93%2B-orange.svg" alt="Rust 1.93+"></a>
  <a href="https://modelcontextprotocol.io"><img src="https://img.shields.io/badge/MCP-2026--07--28-6f42c1.svg" alt="MCP 2026-07-28"></a>
  <a href="#highlights"><img src="https://img.shields.io/badge/API%20keys-none-10b981.svg" alt="No API keys"></a>
  <a href="https://github.com/empatraai/mcp-open-fast-websearch/stargazers"><img src="https://img.shields.io/github/stars/empatraai/mcp-open-fast-websearch?style=social" alt="GitHub stars"></a>
</p>

<h3 align="center">Open, key-free web search for AI agents — one fast, self-contained Rust MCP server.</h3>

<p align="center">
  <b>English</b> · <a href="README.ru.md">Русский</a> · <a href="docs/CLIENTS.md">Setup for Claude Code / Codex / Cursor / …</a> · <a href="https://github.com/empatraai/mcp-open-fast-websearch/releases">Releases</a> · <a href="https://github.com/empatraai/mcp-open-fast-websearch/issues">Issues</a>
</p>

`mcp-open-fast-websearch` is a [Model Context Protocol](https://modelcontextprotocol.io) server that gives any MCP-compatible AI client — Claude Code, OpenAI Codex, Claude Desktop, Cursor, Cline, Continue, your own agent — real-time web search, recursive documentation search, arXiv, Hugging Face, Wikipedia, news, Telegram, Wayback Machine and resilient page reading. It runs locally as a single binary, needs **no API keys and no paid services**, and ships with optional **native local neural reranking** (CPU or GPU) and **headless-Chrome JS rendering**.

## Quick start

```bash
# macOS / Linux — installs the latest full build (rerank + GPU + JS render) into ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh

# Windows x64 (PowerShell) — same installer for the latest release
# irm https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.ps1 | iex

# Claude Code
claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# OpenAI Codex CLI
codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
```

Both one-liners use **permanent URLs** and always install the newest release — re-run the same command to upgrade, the client commands never change. No keys to paste, no Docker, no Node, no Python. Direct permanent download links for every platform (macOS arm64/Intel, Linux x86_64/arm64, Windows x64; base and full builds) are in [Installation](#installation) below. Setups for Claude Desktop, Cursor, Windsurf, Cline, Gemini CLI, OpenCode and the HTTP transport are in [`docs/CLIENTS.md`](docs/CLIENTS.md).

## The idea

AI agents search the web constantly, but the good search APIs are paid and keyed, while free/open alternatives each solve only part of the problem: a wrapper around one engine, a self-hosted metasearch stack, or an LLM answer engine that needs its own model. We wanted **one local binary an MCP client can call for real search work** — with nothing else to run:

1. **Search like a person, but in parallel.** Query several free engines at once, keep whichever answer in time (hedged fan-out), fuse their rankings with reciprocal rank fusion, de-duplicate, and fall over to another provider when one is rate-limited, blocked or down.
2. **Search inside documentation, not just for it.** For framework/library/API questions the best source is the official docs site. The server resolves that site, detects its docs platform and queries its native index — or `llms-full.txt` / `llms.txt` / sitemap / bounded crawl — instead of returning one lucky page from a general SERP.
3. **Know what is fresh.** Dates are parsed from snippets and URLs, relative RU/EN phrases are understood, and time-sensitive queries get freshness filters and date ordering automatically.
4. **Optional local intelligence.** A small int4 cross-encoder reranks the top results with no external service (CPU, or GPU via wgpu, CPU fallback always); optional headless Chrome renders JS-only pages that static extraction cannot see.
5. **Stay clean and polite.** No API keys, no paid tiers, MIT code, robots.txt honoured, per-engine rate gates, no CAPTCHA or paywall bypass.

## Highlights

- 🔑 **No API keys, no paid tiers, MIT.** Bing SERP, Brave Search, DuckDuckGo HTML, optional SearXNG and opt-in Mwmbl; official RSS/Atom/MediaWiki/arXiv/Hugging Face APIs. Nothing to sign up for.
- 🛡 **Resilient by design.** Hedged parallel fan-out across engines, reciprocal-rank fusion, de-duplication, per-engine circuit breakers and rate gates, `Retry-After`-aware retries. If a provider is down, blocked or rate-limited, the request automatically takes another path.
- 🧭 **Recursive docs search.** Finds the official documentation site for a framework/library, detects its platform (MkDocs, Sphinx, mdBook, WordPress, MediaWiki), searches its native index — or `llms-full.txt` / `llms.txt` / sitemap / feeds / bounded crawl.
- 🕒 **Dates and freshness.** RU/EN date parsing and automatic freshness filters and ordering for time-sensitive queries.
- 🧠 **Optional local reranker.** `ru-reranker-edge-150m` cross-encoder, int4 (~95 MB), CPU or GPU via wgpu (Metal/Vulkan/DX12), CPU fallback always — no extra service. RuBQ top-1: **0.393 → 0.820**.
- 🌐 **Optional JS rendering.** Headless Chrome over CDP with a page pool, adaptive wait for SPA hydration, resource blocking and in-page main-content extraction (~0.12 s per ready page after warm-up).
- ⚡ **One static Rust binary.** ~19 MB, stdio + Streamable HTTP, 9 tools with typed output schemas, tool annotations, server instructions and a TTL cache (memory + disk).
- 🇷🇺🇬🇧 **RU/EN-first.** Russian and English stemming, locales, sources and date phrases.

## Tools

| Tool | What it does | Free sources |
|---|---|---|
| `web_search` | Parallel multi-engine web search with de-duplication, date extraction and automatic freshness filtering; hedged failover; `thorough: true` waits for all engines and fuses everything with RRF; optional `rerank: bool` | Bing SERP (HTML) → Brave Search (SERP + parallel `/go/v1` link resolution) → SearXNG (own instance + public fallback) → DuckDuckGo HTML → Mwmbl (opt-in) |
| `news` | Recent news, newest-first, with dates | Google News RSS → Bing News RSS fallback |
| `wiki` | Encyclopedic lookup in any language | Wikipedia / MediaWiki API |
| `docs_search` | **Recursive documentation search**: resolves the official docs site, detects the platform and searches inside; optional `rerank: bool` | Curated registry → discovery via search engines; MkDocs/Sphinx/mdBook/WordPress/MediaWiki native indexes; `llms-full.txt`, `llms.txt`, sitemaps (incl. sitemap index + `robots.txt Sitemap:`), RSS/Atom; content BM25; bounded crawl; optional JS-shell render; `site:` fallback |
| `hf_search` | Hugging Face models, datasets, spaces + related arXiv papers | HF Hub API (`huggingface.co` → `hf-mirror.com`), arXiv API |
| `arxiv` | Full arXiv preprint search: fields, categories, date ranges, ordering | Official Atom API `export.arxiv.org/api/query` |
| `telegram_search` | Public Telegram search: channels, groups, bots, telegra.ph and posts/messages (`kind`: all\|channels\|groups\|messages\|bots\|telegraph); `offset` pagination | Lyzem (HTML, no key) → TgramSearch channel directory fallback |
| `wayback` | Internet Archive snapshots for a URL (closest + list, optional `as_of`) | `archive.org/wayback/available`, CDX API |
| `read_page` | Clean text/markdown of a page; honours robots.txt; fallback chain; `render: bool` forces/disables JS rendering; `via` reports `direct\|browser\|wayback\|jina` | direct fetch → optional headless Chrome (`--features browser`) → Wayback → Jina Reader (`r.jina.ai`) |

### What the results look like in chat

Every tool returns **two views of the same answer**:

- **`structuredContent`** — the typed JSON document that matches the tool's
  `outputSchema` (programmatic callers, PTC mode, schema validation);
- **one `text` content block** — a compact Markdown rendering: this is what the
  model reads and what the chat UI shows to the user.

A real `web_search` call (`count: 3`) renders in the transcript as:

```markdown
**web_search** «rust async runtime» — 3 results · 2.5 s
lang: en · engines: brave

1. [The Async Ecosystem - Asynchronous Programming in Rust](https://rust-lang.github.io/async-book/08_ecosystem/00_chapter.html) — rust-lang.github.io · brave
   Popular Async Runtimes: Tokio: A popular async ecosystem with HTTP, gRPC, and tracing frameworks. async-std: A crate that provides asynchronous counterparts to standard library components.

2. [The State of Async Rust: Runtimes | corrode Rust Consulting](https://corrode.dev/blog/async/) — corrode.dev · 2026-07-30 · brave
   But to label Tokio merely as a runtime would be an understatement. Tokio stands as Rust’s canonical async runtime.

3. [Tokio - An asynchronous Rust runtime](https://tokio.rs/) — tokio.rs · brave
   Tokio is a runtime for writing reliable asynchronous applications with Rust. It provides async I/O, networking, scheduling, timers, and more.

Engines failed: bing: empty SERP (no result cards; possible soft block)
```

Design choices behind the layout:

- **numbered results** — the model can cite "result 2", the user scans fast;
- **the title is the link** (`[title](url)`); spaces and parentheses in URLs are
  percent-encoded, so Wikipedia-style links with `(disambiguation)` never break;
- **one metadata line per result**: `domain · source · date · engine · stats`
  (empty fields are simply omitted);
- the **snippet** is collapsed to one line and clipped to 240 characters;
- the **header** carries count, wall time, language, freshness/sort, contributing
  engines, rerank model + time, and `cached` when served from the TTL cache;
- **partial failures** close the block (`Engines failed: …` / `Sources failed: …`)
  so the model knows the answer is degraded and which provider to blame;
- `read_page` returns `# Title`, then `url · via: direct · text/html · N chars`,
  then the clean text itself;
- `arxiv` shows `[PDF]` next to the abstract link, authors, date, categories and
  the abstract; `hf_search` compacts stats (`16.7M downloads · 1.1k likes`);
  `wayback` formats timestamps (`2026-12-18 02:04:54`) newest-first.

For the same results the Markdown block is about a third smaller than the JSON,
so more of the context window stays free for actual work. The
`structuredContent` copy is always the full typed document. Set
`FASTSEARCH_OUTPUT=json` to put the raw JSON document into the text block
instead (for legacy clients that parse the text block).

## How it compares to keyless open-source web search

Same category only: open-source projects that search the web **without API keys** (no paid search APIs, no required keys). Stars and licences as of 2026-12-18. They are all good at what they do — the table is about *shape*: what you have to run and what an MCP client gets.

| Project | ★ | Stack / licence | What it is | What it runs on |
|---|---|---|---|---|
| [SearXNG](https://github.com/searxng/searxng) | 40.6k | Python, AGPL-3.0 | Metasearch engine: web UI + JSON API over 70+ engines | Self-hosted (Docker/Python) or a public instance |
| [Vane / Perplexica](https://github.com/ItzCrazyKns/Vane) | 38.6k | TypeScript, MIT | AI answer / research engine over SearXNG + an LLM | Docker + SearXNG + LLM (local Ollama or a key) |
| [Whoogle](https://github.com/benbusby/whoogle-search) (archived) | 11.5k | Python, MIT | Self-hosted Google SERP proxy UI | Self-hosted |
| [Wigolo](https://github.com/KnockOutEZ/wigolo) | 5.7k | TypeScript | Keyless search, fetch, crawl and research MCP for coding agents: 18 adapters, rank fusion, optional on-device reranker | Node/Docker |
| [AnySearch MCP](https://github.com/anysearch-ai/anysearch-mcp-server) | 2.06k | Node, Apache-2.0 | Unified keyless search MCP (anonymous tier with per-IP limits; optional key) | npx / Node |
| [Open-WebSearch](https://github.com/Aas-ee/open-webSearch) | 1.95k | TypeScript, Apache-2.0 | Keyless multi-engine MCP/CLI/daemon (Bing, DuckDuckGo, Brave, Exa, Sogou) + Playwright browser | Node/npx or Docker |
| [Mwmbl](https://github.com/mwmbl/mwmbl) | 1.9k | Python, AGPL-3.0 | Open search engine with its own crawl and index | Self-hosted or a public instance |
| [duckduckgo-mcp-server](https://github.com/nickclyde/duckduckgo-mcp-server) | 1.6k | Python, MIT | DuckDuckGo-only MCP server | Python/uvx |
| [mcp-searxng](https://github.com/ihor-sokoliuk/mcp-searxng) | 1.4k | TypeScript, MIT | MCP wrapper around your SearXNG instance | Running SearXNG + Node |
| [crw](https://github.com/fastcrw/crw) | 1.4k | Rust, AGPL-3.0 | Scraper / crawler / search API with an MCP server (self-hosted; cloud tier uses a key) | Self-hosted binary or cloud |
| [web-search-mcp](https://github.com/mrkrsl/web-search-mcp) | 1.2k | TypeScript, MIT | Locally hosted keyless search MCP: Bing → Brave → DuckDuckGo through browser automation | Node + Chromium/Firefox |
| [kindly-web-search-mcp-server](https://github.com/Shelpuk-AI-Technology-Consulting/kindly-web-search-mcp-server) | 408 | Python, MIT | Web search + content retrieval MCP (SearXNG first; optional Serper/Tavily keys) | Python/Docker |
| [free-search-mcp](https://github.com/sweetcornna/free-search-mcp) | 208 | Rust, MIT | Single-binary keyless MCP: `search`, `exec`, `ask` + scholarly/arXiv tools | Rust binary |
| [mcpsurfr](https://github.com/nkapila6/mcpsurfr) | 153 | Python, MIT | Web search MCP with local reranking on your machine | Python/Docker |
| [one-search-mcp](https://github.com/yokingma/one-search-mcp) | 149 | TypeScript, MIT | Multi-provider search/scrape MCP (DuckDuckGo, Bing, SearXNG; optional Tavily) | Node/Docker |

### Closest keyless MCP servers at a glance

| | `mcp-open-fast-websearch` | Open-WebSearch | Wigolo | free-search-mcp | duckduckgo-mcp-server | mcp-searxng |
|---|---|---|---|---|---|---|
| Single binary, no Node/Docker/Python | ✅ Rust (~19 MB) | — Node/npx | — Node/Docker | ✅ Rust | — Python/uvx | — Node + SearXNG |
| Multi-engine + failover / rank fusion | ✅ 5 engines | ✅ | ✅ 18 adapters | ✅ 3 engines | — DuckDuckGo only | ✅ via SearXNG |
| Recursive docs search (platforms, `llms.txt`, sitemap, crawl) | ✅ | — | — generic crawl | — | — | — |
| arXiv + Hugging Face + Telegram + Wayback + `read_page` | ✅ | — | — | arXiv/scholar | — | — |
| Local neural reranker | ✅ int4, CPU/GPU | — | ✅ on-device model | — | — | — |
| Headless-browser JS rendering | ✅ system Chrome, page pool | ✅ Playwright | ✅ | ✅ Playwright fallback | — | — |
| RU/EN-first | ✅ | — | — | — | — | — |

`✅` / `—` reflect what each project advertises in its repository on 2026-12-18 (— = not advertised; check their docs).

**What makes this one different**

- **One MIT binary, nothing else to install.** No Node, Docker, Python or a SearXNG instance — download, point your MCP client at it, done. `free-search-mcp` is the other single-binary Rust MCP here; ours is MIT and 9 tools wide.
- **Nine tools, one surface.** Web search, recursive docs search, arXiv, Hugging Face, Telegram, Wikipedia, news, Wayback and resilient page reading — no other keyless project in the list combines docs-deep, arXiv/HF and a fallback-chain reader.
- **Docs-native search.** Platform detection (MkDocs, Sphinx, mdBook, WordPress, MediaWiki), native indexes, `llms-full.txt` / `llms.txt`, sitemap + `robots.txt`, bounded crawl, optional JS render of JS-only pages.
- **Resilience built in.** Hedged fan-out (Bing → Brave → SearXNG → DDG → Mwmbl), RRF, per-engine circuit breakers, rate gates, `Retry-After`-aware retries, optional `thorough` mode.
- **Optional local intelligence in Rust.** int4 cross-encoder (`ru-reranker-edge-150m`, ~95 MB) on CPU or GPU via wgpu with a mandatory CPU fallback; BM25F ranking without any model.
- **RU/EN-first.** Russian and English stemming, dates, freshness, locales and sources.

**Where others may suit you better**

- A web UI with 70+ engines in your own instance → **SearXNG**.
- Synthesized answers / deep research with an LLM → **Vane / Perplexica**, **Wigolo**.
- Your own web index → **Mwmbl**.
- A tiny single-engine MCP → **duckduckgo-mcp-server**, **mcp-searxng**.
- A Python stack with local reranking → **mcpsurfr**; generic crawl/scrape API → **crw**.
- And honestly: no own index, no LLM answer synthesis, a young project with a smaller community than SearXNG, and no head-to-head latency benchmark against the projects above (they need different stacks and setups). The comparison is based on repositories as of 2026-12-18 and on the test suite below.

### Tests and benchmarks

Run on Apple M4 (24 GB), Chrome 159, Rust 1.100, 2026-12-18; live network timings vary with the day and your location.

**Test suite**

| Suite | What it covers | Result |
|---|---|---|
| Unit tests | parsers (Bing/Brave/DDG/Telegram/arXiv/RSS/JSON-LD), dates, docs registry, BM25F, docs platforms, RRF, retries, rate gates, browser modes, reranker math/quantization | 71 (default) · 72 (`browser`) · 91 (`rerank`) · 94 (`vulkan`) · **95** (`rerank,vulkan,browser`) passed; 0 failed |
| Offline MCP E2E | spawns the real binary: initialize, 9 tools with schemas/annotations, validation errors | 3/3 passed, ~0.4 s |
| Live network suite | 17 calls across all 9 tools: arXiv, docs×5 (FastAPI sitemap, Sphinx, llms.txt, llms-full, Docusaurus), HF, news, read_page, Telegram×2, Wayback, web_search (RU, Brave failover, Mwmbl, thorough), wiki | **17/17 passed**, ~37–44 s (individual upstream timeouts are possible — the suite is live) |
| Chrome live tests (`--features browser`) | JS-rendered content, 650 ms hydration + boilerplate stripping, client-side redirect | 3/3 passed, ~4 s |

**Latency (single requests, typical run)**

| Scenario | Measured |
|---|---|
| `web_search` RU (Bing SERP) | ~1.0–1.1 s |
| `web_search` failover (Bing disabled → Brave) | ~2.2 s |
| `web_search` `thorough: true` (all engines + RRF) | ~1.9–3.5 s |
| `web_search` Mwmbl opt-in | ~0.95 s |
| `docs_search` FastAPI (158 sitemap URLs, 8 pages, BM25) | ~2.7–3.1 s |
| `docs_search` Docusaurus (1361 sitemap URLs) | ~3.8 s |
| `docs_search` Prisma `llms-full.txt` (7354 sections) | ~8.5 s |
| `telegram_search` (Lyzem, TgramSearch fallback) | ~1.0–1.7 s |
| `read_page` JS render: ready page / SPA (150 ms hydration) / 625 KB DOM | 116 / 273 / 191 ms after warm-up (first render incl. Chrome launch ~1.4 s) |
| BM25F ranking (docs corpus, per query) | 7.7 ms |

**Ranking quality** (`tools/modelbench`, 150-query sets)

| Method | RuBQ top-1 / MRR | MS MARCO EN top-1 / MRR | 10 SERP snippets |
|---|---|---|---|
| BM25F (always on) | 0.393 / 0.592 | 0.260 / 0.472 | — |
| + `ru-reranker-edge-150m` int4 CPU | 0.813 / 0.888 | 0.487 / 0.662 | 364–381 ms |
| + `ru-reranker-edge-150m` int4 GPU (Metal) | **0.820 / 0.894** | 0.453 / 0.650 | **195–202 ms** |

Method notes: RuBQ (`ai-forever/rubq-reranking`) and MS MARCO (150 EN queries) use positive/negative passage pairs; the SERP batch is the top-10 short snippets of a live `web_search`. Details and reproduction commands: [`tools/modelbench/README.md`](tools/modelbench/README.md).

## Installation

### Prebuilt binaries — permanent links to the latest release

Every release ships two kinds of archives:

- **Permanent, version-less archives** — the URLs below never change: each new
  release publishes assets with the same names, so a bookmark, script or
  install instruction keeps working without a version bump;
- **versioned archives** (`mcp-open-fast-websearch-v<version>-<target>[-full].tar.gz`/`.zip`)
  stay attached to each GitHub Release for pinning or reproducible installs.

| Platform | Base build (~19 MB, 9 tools) | Full build (+ local reranker, GPU, JS render) |
|---|---|---|
| macOS Apple Silicon | [mcp-open-fast-websearch-aarch64-apple-darwin.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin.tar.gz) | [mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz) |
| macOS Intel | [mcp-open-fast-websearch-x86_64-apple-darwin.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-apple-darwin.tar.gz) | [mcp-open-fast-websearch-x86_64-apple-darwin-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-apple-darwin-full.tar.gz) |
| Linux x86_64 | [mcp-open-fast-websearch-x86_64-unknown-linux-gnu.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-unknown-linux-gnu.tar.gz) | [mcp-open-fast-websearch-x86_64-unknown-linux-gnu-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-unknown-linux-gnu-full.tar.gz) |
| Linux arm64 | [mcp-open-fast-websearch-aarch64-unknown-linux-gnu.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-unknown-linux-gnu.tar.gz) | [mcp-open-fast-websearch-aarch64-unknown-linux-gnu-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-unknown-linux-gnu-full.tar.gz) |
| Windows x64 | [mcp-open-fast-websearch-x86_64-pc-windows-msvc.zip](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-pc-windows-msvc.zip) | [mcp-open-fast-websearch-x86_64-pc-windows-msvc-full.zip](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-pc-windows-msvc-full.zip) |

Checksums for the current release: [SHA256SUMS.txt](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/SHA256SUMS.txt).
Each archive contains the `mcp-open-fast-websearch` binary, `README.md`,
`README.ru.md` and `LICENSE`. A direct download example:

```bash
curl -fL -o fastsearch.tar.gz \
  https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz
```

**One-line install — macOS / Linux** (full build into `~/.local/bin`, SHA-256 verified):

```bash
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh
```

**One-line install — Windows x64** (PowerShell; extracts to `%USERPROFILE%\.local\bin`, verifies SHA-256, adds the directory to your user `PATH`):

```powershell
irm https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.ps1 | iex
```

Options (environment variables, both installers):

- `VARIANT=default` — base binary; `VARIANT=full` — full build (default)
- `INSTALL_DIR=/usr/local/bin` — install directory (default `~/.local/bin`)
- `VERSION=v1.0.2` — pin a specific release instead of `latest`

The installers are idempotent and upgrade in place: **re-run the same one-liner
to get the newest release**, then check `mcp-open-fast-websearch --version`.
The default `latest` path downloads from `/releases/latest/download/…`
(version-less asset names, no GitHub API call, no rate limit).

### Build from source

Requires Rust 1.93+ (or current stable).

```bash
git clone https://github.com/empatraai/mcp-open-fast-websearch.git
cd mcp-open-fast-websearch
cargo build --release
# binary: target/release/mcp-open-fast-websearch (~19 MB, LTO, stripped)

# optional feature flags (can be combined):
cargo build --release --features rerank           # local CPU reranker (candle + mistralrs-quant, int4)
cargo build --release --features vulkan           # GPU reranker backend (wgpu: Metal/Vulkan/DX12, CPU fallback always)
cargo build --release --features browser          # JS rendering via system Chrome/Chromium (chromiumoxide/CDP)
cargo build --release --features "rerank,vulkan,browser"   # equivalent of the "full" release
```

Optional extras: `--features browser` needs a locally installed Chrome/Chromium (or `FASTSEARCH_CHROME_PATH`); `rerank`/`vulkan` download the reranker model on first use from Hugging Face into `~/.cache/fastsearch/models`.

## Connect your MCP client

The server works with any MCP-compatible client. Complete copy-paste setups for **Claude Code**, **OpenAI Codex CLI**, **Claude Desktop**, **Cursor**, **Windsurf**, **Cline**, **Gemini CLI** and **OpenCode** are in [`docs/CLIENTS.md`](docs/CLIENTS.md).

### Claude Code

```bash
# install the latest release, then register it for all projects — one command:
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh && \
  claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# already installed? just register:
claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# with the optional reranker + JS rendering enabled by default:
claude mcp add --scope user --env FASTSEARCH_RERANK=auto --env FASTSEARCH_BROWSER=auto \
  websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# or a running Streamable HTTP server instead:
claude mcp add --transport http --scope user websearch http://127.0.0.1:8383/mcp
```

Use `--scope project` to write `.mcp.json` into a repository, or omit `--scope` for the default local scope. Check with `claude mcp list` or `/mcp` inside Claude Code. On Windows, replace `"$HOME/.local/bin/mcp-open-fast-websearch"` with `"$env:USERPROFILE\.local\bin\mcp-open-fast-websearch.exe"` (PowerShell) or the absolute `.exe` path in cmd.

### OpenAI Codex CLI

```bash
# install the latest release, then register — one command:
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh && \
  codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# already installed? just register:
codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# with the optional features:
codex mcp add websearch --env FASTSEARCH_RERANK=auto --env FASTSEARCH_BROWSER=auto \
  -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

codex mcp list
```

Or edit `~/.codex/config.toml` directly (replace `/Users/<you>` with your home directory; on Windows use `C:\\Users\\<you>\\.local\\bin\\mcp-open-fast-websearch.exe`):

```toml
[mcp_servers.websearch]
command = "/Users/<you>/.local/bin/mcp-open-fast-websearch"
args = ["--transport", "stdio"]
env = { FASTSEARCH_RERANK = "auto", FASTSEARCH_BROWSER = "auto" }
```

### Generic stdio JSON (Claude Desktop, Cursor, Windsurf, Cline, ...)

```json
{
  "mcpServers": {
    "websearch": {
      "command": "/Users/<you>/.local/bin/mcp-open-fast-websearch",
      "args": ["--transport", "stdio"],
      "env": {
        "FASTSEARCH_RERANK": "auto",
        "FASTSEARCH_BROWSER": "auto"
      }
    }
  }
}
```

On Windows use `"command": "C:\\Users\\<you>\\.local\\bin\\mcp-open-fast-websearch.exe"`. Config file locations for each client and HTTP registration are in [`docs/CLIENTS.md`](docs/CLIENTS.md).

### Streamable HTTP

```bash
mcp-open-fast-websearch --transport streamable-http --host 127.0.0.1 --port 8383
# MCP endpoint: http://127.0.0.1:8383/mcp
```

`FASTSEARCH_RERANK=auto` enables the local reranker for every `web_search`/`docs_search` call (full build; the model is downloaded once on first use). `FASTSEARCH_BROWSER=auto` lets `read_page` use headless Chrome only for JS-only shells (full build with Chrome installed); `FASTSEARCH_BROWSER_PREWARM=1` warms Chrome up at server start.

## How it works

![How a request flows through mcp-open-fast-websearch: web_search, docs_search and the other tools](docs/assets/pipeline.png)

### Search resilience and ranking

Engine priority: **Bing → Brave → SearXNG (if configured) → DuckDuckGo → Mwmbl (opt-in)**. All engines start concurrently but are awaited in priority order:

- Bing starts immediately; the others are **hedged after 500 ms** (if Bing has already filled the requested window, slower engines are cancelled before hitting the network). A typical `web_search` answers at Bing speed (~0.5–1 s) without extra requests.
- Missing/blocked engines are skipped automatically; results are merged with **reciprocal rank fusion** (K=60) and de-duplicated by normalized URL, so a URL confirmed by several engines rises and missing fields are filled from duplicates.
- Per-engine **rate gates**, **circuit breakers** (trip after 2 consecutive failures; 15 s base cooldown that doubles on repeated failures up to 4×; half-open probe after expiry; success resets), and **smart retries**: HTTP 429 honours `Retry-After` (up to `FASTSEARCH_RETRY_AFTER_MAX_MS`), 5xx and transient network errors use exponential backoff with jitter, other 4xx/captcha responses are not retried; an empty SERP gets one retry.
- `thorough: true` waits for every enabled engine and fuses all result lists (slower, higher recall).

**Dates and freshness** (`src/dates.rs`): dates are extracted from snippets and URLs, relative Russian/English dates are parsed, and freshness-sensitive queries automatically get engines' time filters. A year mentioned in the query only activates a freshness filter if it is the current/next/previous year.

**Ranking without models**: tokenization and stemming for RU/EN, BM25F scoring (title ×3, URL ×1.5, prefix stems, phrase bonus, coverage). On RuBQ (150 queries): top-1 **0.340 → 0.393**, MRR **0.563 → 0.592**; MS MARCO EN: top-1 0.260, MRR 0.472.

### Recursive documentation search (`docs_search`)

1. **Resolve the site**: explicit `site` → curated registry (~290 projects / ~470 aliases, including Russian spellings) → discovery through search engines (`docs.*` heuristics).
2. **Detect the platform and use its native index** (parallel probes with timeouts):
   - MkDocs / Material — `/search/search_index.json` (full text) → BM25;
   - Sphinx / ReadTheDocs — `/searchindex.js` (`Search.setIndex`) with IDF weighting and title/docname boosts;
   - mdBook — `searchindex-<hash>.js` elasticlunr trie;
   - MediaWiki — `/api.php` (`list=search`);
   - WordPress — `/wp-json/wp/v2/search`.
3. **Deep in-site search** (`src/docs_deep.rs`) when there is no native index or it returned nothing:
   - `/llms-full.txt` — the whole documentation as one markdown file, split into heading sections and ranked with BM25;
   - `/llms.txt` — curated markdown link index;
   - sitemap corpus — `robots.txt` first, then its `Sitemap:` candidates plus conventional paths in one parallel wave; sitemap indexes expanded (up to 6 children, parallel); Wayback CDX fallback when no sitemap exists;
   - RSS/Atom feeds; two-stage content search (IDF pre-ranking → up to 8 pages fetched in parallel → readability + html2md → BM25 with title boost → snippets), then a bounded depth-2 crawl;
   - JS-only pages can be rendered by headless Chrome (`--features browser`) up to `FASTSEARCH_BROWSER_MAX_RENDERS` per query (default 2), within the deadline;
   - everything is bounded by a soft budget `FASTSEARCH_DOCS_BUDGET_MS` (default 12 s); accumulated results are returned even if the budget runs out.
4. **Fallback**: `site:<domain> <query>` through the search engines.

### arXiv (`arxiv`)

Uses the official public Atom API (`export.arxiv.org`, ~3 s between requests, rate-gated):

- fields `all | title | author | abstract | category` (`ti:`/`au:`/`abs:`/`cat:`); a ready arXiv expression with `:` is passed through;
- filters `category` (e.g. `cs.CL`, `cs.LG`, `stat.ML`), `from_date` / `to_date` (`YYYY-MM-DD`), sort `relevance | date`, `count` 1–100;
- returns `arxiv_id`, `title`, `authors`, `published`, `updated`, `primary_category`, `categories`, `abs_url`, `pdf_url`, `comment`, `journal_ref`, `doi`, `summary`, `search_query`, `total_results`.

### Hugging Face (`hf_search`)

Queries the Hugging Face Hub API for models, datasets and spaces (with host failover `huggingface.co` → `hf-mirror.com`) and augments with matching arXiv papers.

### Telegram (`telegram_search`)

Public Telegram search with no account and no keys:

- **Lyzem** (primary): `f=all|channels|groups|bots|telegraph|messages`, pagination via `offset`;
- **TgramSearch** (fallback for channel queries): catalog with subscriber counts, descriptions and categories;
- the official Bot API cannot search public channels/messages and `t.me/s/<channel>` covers only one channel, so public keyless search engines are used; rate-gated at 1 req/s per source.

### Page reading (`read_page`)

- Honours `robots.txt` (cached per origin for an hour; `FASTSEARCH_IGNORE_ROBOTS=1` to skip).
- Extraction: [readability](https://crates.io/crates/readability) + [html2md](https://crates.io/crates/html2md), with JSON-LD (`articleBody`/`description`/`text`) and `<meta name="description">` fallbacks; detects JS-only shells.
- Resilient chain: **direct → optional headless-Chrome render → Wayback Machine snapshot → free Jina Reader**; `via` tells which path served the content, and an error/timeout at any stage never fails the request.

### Optional local reranker (`--features rerank`, `--features vulkan`)

- Model: `ru-reranker-edge-150m` (ModernBERT cross-encoder, 150M parameters, Apache-2.0), multilingual enough for RU and EN; GGUF weights quantized to **int4** on load (CPU Q4_K/Q5_0; GPU symmetric int4 per 32), ~95 MB instead of ~570 MB f32.
- Native Rust inference (candle + `mistralrs-quant` layer stack + rayon/NEON GEMM; no Python, no separate service). GPU backend: wgpu 31 compute shaders (Metal on macOS, Vulkan on Linux/Windows, DX12) with a mandatory CPU fallback on any init/batch/timeout error.
- Per-request control: `rerank: true` enables the stage for that call, `false` disables it, omitted follows `FASTSEARCH_RERANK` (`off` by default; `auto` = `ru-reranker-edge-150m` for RU and EN). On error/timeout the engine order is kept; a busy model waits up to `FASTSEARCH_RERANK_WAIT_MS` (250 ms).
- Measured on Apple M4:

| Benchmark | BM25 | CPU int4 | GPU int4 (Metal) |
|---|---|---|---|
| RuBQ reranking, 150 queries — top-1 / MRR | 0.393 / 0.592 | 0.813 / 0.888 | **0.820 / 0.894** |
| MS MARCO EN, 150 queries — top-1 / MRR | 0.260 / 0.472 | 0.487 / 0.662 | 0.453 / 0.650 |
| 10 short SERP snippets (title+snippet) | — | 364–381 ms | **195–202 ms** |
| Full RuBQ 150 (batch) | — | 1498 ms | **798 ms** |

Embeddings were prototyped and measured but intentionally **not** shipped: for web search the cross-encoder gives better quality at comparable latency without another model path and extra memory footprint.

### Optional JS rendering (`--features browser`)

- Uses the system Chrome/Chromium over CDP via [chromiumoxide](https://crates.io/crates/chromiumoxide) 0.9 (async, tokio, MIT/Apache-2.0) — no Node, no WebDriver, no bundled browser.
- In `read_page`: `FASTSEARCH_BROWSER=auto` (default) renders only when static text is shorter than 250 chars (JS shell/empty page); `on` always renders; `off` disables. Per request: `render: true|false` forces/disables it.
- Speed and capture:
  - **page pool** reuses tabs (`goto` ~7–16 ms vs 30–58 ms for `new_page` + `close`); a poisoned tab is retried once on a fresh tab without restarting Chrome;
  - **adaptive wait** inside the page replaces the fixed sleep: waits until visible text appears and stops changing (~100 ms quiet, max `FASTSEARCH_BROWSER_WAIT_MS`, default 1000 ms; an empty `#root/#app/#__next` keeps waiting); handles `ERR_ABORTED` and client-side redirects that destroy the JS context;
  - **resource blocking** via `Network.setBlockedURLs` (fonts, audio/video, known analytics/ad/tracker hosts; images are already disabled in Chrome);
  - **in-page main-content extraction** in the same single `evaluate`: picks the best container (`main`, `[role=main]`, `article`, `.theme-doc-markdown`, `.markdown-body`, `.md-content`, `.rst-content`, `#mw-content-text`, `.vp-doc`, `[data-pagefind-body]`, …), strips scripts/styles/nav/aside/footer/forms/svg/canvas/aria-hidden, returns HTML + title + visible `innerText`; if readability extracts too little (<400 chars), the visible text is used as a rescue fallback;
  - browser launches lazily once (~0.8–1.0 s) and is reused; `FASTSEARCH_BROWSER_PREWARM=1` warms it up at server start.
- Measured on Apple M4 / Chrome 159: ready page **~116 ms** (105 ms wait), SPA hydrating at 150 ms **~273 ms**, 650 ms hydration is captured, 625 KB DOM **~191 ms**; first render including Chrome launch ~1.4 s.

## Configuration

All settings are environment variables (CLI flags: `--transport`, `--host`, `--port`, `--help`, `--version`).

| Variable | Default | Purpose |
|---|---|---|
| `FASTSEARCH_TRANSPORT` | `stdio` | `stdio` \| `streamable-http` |
| `FASTSEARCH_HOST` / `FASTSEARCH_PORT` | `127.0.0.1` / `8383` | HTTP transport bind address |
| `FASTSEARCH_SEARXNG_URL` | — | Own SearXNG instance (JSON API); public instances are only the last resort |
| `FASTSEARCH_HF_HOSTS` | `huggingface.co,hf-mirror.com` | Hugging Face API hosts (tried in order) |
| `FASTSEARCH_CACHE_TTL` | `900` | Cache TTL, seconds |
| `FASTSEARCH_CACHE_DIR` | `~/.cache/fastsearch` | Disk cache directory |
| `FASTSEARCH_ENGINE_TIMEOUT` | `6.0` | Per-engine timeout, seconds (Brave gets +3 s for link resolution); retries fit within this budget |
| `FASTSEARCH_RETRY_ATTEMPTS` | `2` | Retries after 429/5xx/network errors (0–4; 0 disables retries) |
| `FASTSEARCH_RETRY_BASE_MS` | `350` | Base exponential backoff pause, ms (±50% jitter) |
| `FASTSEARCH_RETRY_MAX_MS` | `3000` | Max backoff pause, ms |
| `FASTSEARCH_RETRY_AFTER_MAX_MS` | `5000` | Max `Retry-After` we are willing to wait; larger values are not retried |
| `FASTSEARCH_RETRY_TRACE` | — | `1` logs retries and pauses to stderr |
| `FASTSEARCH_DOCS_BUDGET_MS` | `12000` | Soft budget for the whole `docs_deep` (sitemap + pages + crawl); `off`/`0` disables the deadline |
| `FASTSEARCH_DISABLE_ENGINES` | — | Comma-separated engines to skip (e.g. `bing`, `lyzem,tgramsearch`) |
| `FASTSEARCH_MWMBL` | — | `1 \| on \| true \| auto` enables the opt-in Mwmbl engine (independent index; results CC BY-NC-SA 4.0; anonymous 1000 req/month, 1 req/s) |
| `FASTSEARCH_MWMBL_KEY` | — | Free Mwmbl API key (2000 req/month, 5 req/s) |
| `FASTSEARCH_IGNORE_ROBOTS` | — | `1` skips robots.txt checks in `read_page` |
| `FASTSEARCH_RERANK` | `off` | `--features rerank`: `off \| auto \| edge \| mmarco \| lupe` — global rerank policy; `auto` = `ru-reranker-edge-150m` for RU and EN |
| `FASTSEARCH_RERANK_TOP` | `12` | How many top results the reranker scores (2–30) |
| `FASTSEARCH_RERANK_TIMEOUT_MS` | `800` | Stage timeout; on expiry the engine order is kept |
| `FASTSEARCH_RERANK_WAIT_MS` | `250` | How long to wait for a busy model (0 = skip immediately) |
| `FASTSEARCH_RERANK_PREWARM` | on when `FASTSEARCH_RERANK` is not `off` | Loads the rerank model (and GPU backend) at server start so the first search does not pay the cold load (~1.5–2 s on M4); `0 \| off \| false \| no` disables |
| `FASTSEARCH_RERANK_INT4` | `all` | `all \| weights \| off` — int4 re-quantization of Q8_0 weights at load (GPU is always int4) |
| `FASTSEARCH_RERANK_GPU` | on | `--features vulkan`: `off \| cpu` disables the GPU backend (CPU fallback always remains) |
| `FASTSEARCH_MODEL_DIR` | `~/.cache/fastsearch/models` | Reranker model directory |
| `FASTSEARCH_BROWSER` | `auto` | `--features browser`: `off \| auto \| on` — JS render policy (`auto`: JS-shell/empty/short pages only; `on`: always; `off`: disabled) |
| `FASTSEARCH_BROWSER_TIMEOUT_MS` | `15000` | Per-page render timeout (2000–60000); on timeout the browser is reset and the normal fallback chain runs |
| `FASTSEARCH_BROWSER_WAIT_MS` | `1000` | Max wait after `load` for visible text to appear and settle (~100 ms quiet early-exit); `0` disables waiting; ≤ 5000 |
| `FASTSEARCH_BROWSER_BLOCK` | — | `off \| 0 \| false \| no` disables font/media/tracker blocking |
| `FASTSEARCH_BROWSER_BLOCK_EXTRA` | — | Extra `Network.setBlockedURLs` URLPatterns, comma-separated |
| `FASTSEARCH_BROWSER_PREWARM` | — | `1 \| on \| true \| yes` launches Chrome and one pooled tab at server start |
| `FASTSEARCH_BROWSER_MAX_RENDERS` | `2` | How many JS-shell pages `docs_deep` may render per query (0–20; 0 disables docs rendering) |
| `FASTSEARCH_BROWSER_TABS` | `1` | Concurrent browser tabs / pooled pages (1–4) |
| `FASTSEARCH_BROWSER_NO_SANDBOX` | — | `1 \| on \| true \| yes` passes `--no-sandbox` to Chrome (root/containers) |
| `FASTSEARCH_BROWSER_TRACE` | — | `1` logs render timings and failures to stderr |
| `FASTSEARCH_CHROME_PATH` / `CHROME` | auto-detect | Path to the Chrome/Chromium executable |
| `FASTSEARCH_OUTPUT` | `markdown` | Format of the `text` content block: `markdown` (compact chat rendering) \| `json` (raw JSON document; `structuredContent` is always JSON) |

## Architecture

```
src/
  main.rs            entry point: CLI, stdio / Streamable HTTP (axum)
  server.rs          rmcp server: 9 tools, output schemas, annotations, cache, retries
  lib.rs             module exports and VERSION
  types.rs           SearchResult / EngineError / EngineResult
  lang.rs            RU/EN locale profiles (mkt, setlang, kl, hl/gl/ceid, wiki, Accept-Language)
  dates.rs           date extraction (ISO, RU/EN relative and absolute, URLs), freshness detection, sorting
  cache.rs           TTL cache: moka + disk
  http.rs            clients (reqwest, primp), rate gate, circuit breaker, retry policy (429/Retry-After/5xx), URL normalization
  rank.rs            tokenization, RU/EN stemming, BM25, snippets
  rerank.rs          native reranker (--features rerank/vulkan): ModernBERT, int4, CPU/GPU (wgpu)
  browser.rs         optional JS render (--features browser): chromiumoxide/CDP, lazy Chrome, page pool, adaptive wait, resource blocking, main-content capture
  docs_registry.rs   curated documentation registry (287 entries / 474 aliases)
  docs_platforms.rs  docs platform detection + native search (MkDocs/Sphinx/mdBook/MediaWiki/WordPress)
  docs_deep.rs       deep search: llms.txt/llms-full.txt, sitemap/robots/feeds, content BM25, crawl, optional JS-shell render
  extract.rs         read_page: robots.txt, readability + html2md, JSON-LD/meta fallbacks, direct → browser (opt.) → Wayback → Jina
  engines/
    bing.rs          Bing SERP (HTML), ck/a redirect decoding, freshness filters
    brave.rs         Brave Search SERP + parallel /go/v1 link resolution (Referer → 302)
    ddg.rs           DuckDuckGo HTML via primp (Chrome fingerprint), 202 = anomaly challenge
    searxng.rs       private instance + public fallback (retry on 429)
    wikipedia.rs     MediaWiki API
    google_news.rs   Google News RSS + Bing News RSS
    huggingface.rs   HF Hub API (models/datasets/spaces) with host failover
    arxiv.rs         arXiv Atom API: query builder, parser, search
    telegram.rs      Telegram: Lyzem + TgramSearch fallback
    wayback.rs       closest snapshot + CDX snapshot list
    mwmbl.rs         opt-in Mwmbl engine
tests/
  mcp_stdio.rs       E2E over stdio: initialize, tools/list schemas, live tests
  fixtures/          recorded SERP/RSS/Atom fixtures
tools/
  modelbench/        separate benchmark crate (fastembed/ONNX, research only; not part of the server)
```

## Development and tests

```bash
cargo test --release --lib                        # 71 unit tests (default build)
cargo test --release --lib --features browser     # 72 tests, 4 ignored (3 Chrome live tests + bench)
cargo test --release --lib --features rerank      # 91 tests, 7 ignored (parity/GPU/bench)
cargo test --release --lib --features vulkan      # 94 tests, 10 ignored
cargo test --release --features browser --lib -- --ignored --test-threads=1   # live Chrome tests
cargo test --release --test mcp_stdio offline_tools_list                      # E2E: spawn binary, tools/list, schemas
cargo test --release --test mcp_stdio -- --ignored --test-threads=1           # live network suite
cargo clippy --all-targets -- -D warnings
```

Live tests cover arXiv, web search (RU/EN, failover, Mwmbl, thorough mode), news, Wikipedia, docs search across MkDocs/Sphinx/mdBook/llms.txt/llms-full, Telegram (Lyzem + TgramSearch fallback), Hugging Face, Wayback and `read_page` (including headless-Chrome JS rendering).

The `tools/modelbench` crate holds the standalone model research (rerankers, embeddings, RuBQ/MS MARCO benchmarks) — see [`tools/modelbench/README.md`](tools/modelbench/README.md). It is not required to build or run the server.

## Responsible use and data licences

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **Respect the sources.** `read_page` honours `robots.txt`, engines are rate-limited, there is no CAPTCHA/paywall bypass and no login circumvention. Search engines' terms of service and local law apply to your use; use conservative settings for heavy workloads.
- **Data belongs to its sources:** Wikipedia (CC BY-SA), arXiv (metadata CC0, texts under authors' licences), Hugging Face (model/dataset licences), Internet Archive, Telegram public pages. Mwmbl results are opt-in and CC BY-NC-SA 4.0.
- **Optional models:** `ru-reranker-edge-150m` (Apache-2.0); research models in `tools/modelbench` keep their own licences (Apache-2.0/MIT).
- Third-party HTML layouts change frequently; parsers are best-effort and failures degrade to fallback paths.

## Known limitations

- Some engines block headless/keyless clients: DuckDuckGo HTML currently answers `202` (anomaly challenge) and is kept as a last-resort engine; Brave Search is the working second engine (~2–4 s, so it is hedged and cancelled if Bing already filled the window).
- Public SearXNG instances often return `429` — used only as a last fallback.
- Google SERP is JS-only and not parsed; Bing/Brave/SearXNG/DDG are used instead.
- arXiv asks for ~3 s between requests (rate gate respects this). Wayback CDX is occasionally slow/offline (bounded timeouts, non-fatal).
- JS rendering requires a system Chrome/Chromium and a local CDP; it is the heaviest stage (Chrome launch ~1 s; use `FASTSEARCH_BROWSER_PREWARM=1` or per-page ~0.1–0.3 s after warm-up). Pages behind Cloudflare/CAPTCHA/login are not readable statically or via headless Chrome; `read_page` reports `via: "none"` when nothing was obtained.
- The reranker model is downloaded once from Hugging Face on first use when `rerank` is enabled; CPU-only machines can be slow on long candidate lists (use the per-request `rerank` switch).

## Contributing

Issues and pull requests are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md). Security reports: [`SECURITY.md`](SECURITY.md). Release notes: [`CHANGELOG.md`](CHANGELOG.md).

**AI agents** working in this repository: start with [`AGENTS.md`](AGENTS.md) — it explains the project map, build/test commands, how to install and connect the server to MCP clients on your own, the change recipes and the rules that must not be broken.

## Support the project

If this server saves you an API bill or a few browser tabs:

- ⭐ **Star the repo** — stars help other agent builders discover key-free search.
- 🐛 **Report breakage** — search HTML changes often; an issue with the engine name and a failing query is gold.
- 🔧 **Contribute** — new keyless engines, docs platforms and benchmarks are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
- 📣 **Share your setup** — a link to this repo in your MCP config or a short post goes a long way.

[![Star mcp-open-fast-websearch](https://img.shields.io/badge/⭐%20Star-mcp--open--fast--websearch-38bdf8?style=for-the-badge)](https://github.com/empatraai/mcp-open-fast-websearch/stargazers)

## License

[MIT](LICENSE) © Empatra AI (https://empatra.ai)
