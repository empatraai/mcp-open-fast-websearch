# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] — 2026-12-18

First public release of **mcp-open-fast-websearch** (formerly developed as
`fastsearch-rs`).

### Added

- **MCP server** for open, key-free web search over **stdio** and **Streamable HTTP**
  (MCP spec 2026-07-28, compatible with 2025-11-25), built with `rmcp` 3.x:
  structured output schemas, tool annotations, TTL cache (memory + disk).
- **9 tools**: `web_search`, `news`, `wiki`, `docs_search`, `hf_search`, `arxiv`,
  `telegram_search`, `wayback`, `read_page`.
- **Multi-engine web search** with hedged parallel fan-out (Bing → Brave → SearXNG
  → DuckDuckGo HTML → opt-in Mwmbl), reciprocal rank fusion, de-duplication,
  per-engine rate gates and circuit breakers, smart retries for 429/`Retry-After`
  and 5xx/network errors, `thorough` mode, RU/EN locale profiles, date extraction
  and automatic freshness filtering.
- **Recursive documentation search**: curated registry of official docs sites,
  native indexes for MkDocs/Material, Sphinx/ReadTheDocs, mdBook, MediaWiki and
  WordPress, deep in-site search via `llms-full.txt`, `llms.txt`, sitemaps
  (including sitemap indexes and `robots.txt Sitemap:`), Wayback CDX fallback,
  RSS/Atom feeds, content BM25 and a bounded depth-2 crawl, all within a soft
  time budget.
- **arXiv** search via the official Atom API (fields, categories, date ranges,
  relevance/date ordering) and **Hugging Face** Hub search (models, datasets,
  spaces + related arXiv papers).
- **Telegram** search via keyless public search engines (Lyzem primary,
  TgramSearch channel fallback).
- **Resilient page reading**: robots.txt, readability + html2md extraction,
  JSON-LD and meta-description fallbacks, direct → browser → Wayback → Jina
  Reader fallback chain with `via` reporting.
- **Optional local reranker** (`--features rerank`, `--features vulkan`):
  `ru-reranker-edge-150m` cross-encoder quantized to int4 (~95 MB), native CPU
  inference (candle + `mistralrs-quant` + rayon/NEON) and wgpu GPU backend
  (Metal/Vulkan/DX12) with mandatory CPU fallback; per-request `rerank` switch.
- **Optional JS rendering** (`--features browser`): headless Chrome/Chromium over
  CDP via `chromiumoxide`, page pool, adaptive wait for hydration, resource
  blocking (fonts/media/trackers), in-page main-content extraction, isolated
  temporary Chrome profiles, lazy launch and opt-in prewarm.
- **BM25F ranking** for RU/EN (title/URL boosts, prefix stems, phrase bonus).
- Release packaging: prebuilt binaries for macOS, Linux and Windows (base and
  `full` variants), `install.sh`, checksums, CI and release workflows.

[1.0.0]: https://github.com/empatraai/mcp-open-fast-websearch/releases/tag/v1.0.0
