# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.2] — 2026-12-18

### Added

- **Permanent release links.** Every release now also publishes version-less
  archives (`mcp-open-fast-websearch-<target>[-full].tar.gz` / `.zip`), so
  `https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/…`
  always serves the newest build. Install docs, bookmarks, badges and scripts
  no longer need a version bump per release; versioned `v<version>` archives
  stay attached for pinning.
- **Windows one-line installer** `install.ps1`
  (`irm https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.ps1 | iex`):
  downloads the latest x64 base/full build, verifies SHA-256 against
  `SHA256SUMS.txt`, extracts to `%USERPROFILE%\.local\bin` and adds it to the
  user `PATH`.
- One-command **install + register** snippets for Claude Code and OpenAI Codex
  CLI in both READMEs and `docs/CLIENTS.md`, built on the permanent installer
  URL and the `$HOME/.local/bin/mcp-open-fast-websearch` path.

### Changed

- `install.sh` default `latest` mode now downloads from
  `/releases/latest/download/…` using the permanent version-less asset names —
  no GitHub API call and no rate limit. `VERSION=vX.Y.Z` still installs the
  versioned asset from that exact release.
- Docs actualized: permanent download tables for every platform, upgrade note
  (re-run the same one-liner), and the circuit-breaker / Brave link-resolution
  descriptions now match the v1.0.1 behaviour.

## [1.0.1] — 2026-12-18

### Added

- **Chat-ready output**: every tool now returns **two views** of the answer —
  a compact Markdown rendering in the `text` content block (numbered
  `[title](url)` results, one `domain · source · date · engine · stats` line,
  clipped snippet, header with count/time/lang/freshness/engines/rerank,
  trailing failed-engine diagnostics) and the typed JSON document in
  `structuredContent`; `FASTSEARCH_OUTPUT=json` restores raw JSON in the text
  block. `outputSchema` is declared on all 9 tools.
- **`src/clean.rs`**: shared result sanitising — HTML-entity decoding,
  zero-width/control-character cleanup, click-tracking parameter stripping
  (`utm_*`, `fbclid`, `gclid`, `yclid`, `msclkid`, … plus YouTube `si` /
  `feature`), percent-encoding of non-ASCII URLs, news publisher suffix
  stripping, Telegram promo-tail removal, drug-spam filtering, junk-title
  detection and HTML-tag stripping for MkDocs search-index text.
- **Reranker prewarm**: the model is loaded at server start when
  `FASTSEARCH_RERANK` is not `off` (`FASTSEARCH_RERANK_PREWARM=0` disables),
  and cold loads are serialised so concurrent first searches do not load the
  model twice.
- DeepSeek Harness E2E harness (`tools/dsh-e2e/`) and its 2026-12-18 report.

### Fixed

- **Brave**: cloaked `/go/v1/<token>` links are resolved to real targets
  again (verified 20/20 on live SERPs) and semantic `<cite>` breadcrumbs
  (“site › section › page title”) are no longer turned into fabricated URLs —
  a card whose token does not resolve is dropped instead of returning a wrong
  section link. Brave timeout budget unchanged, resolution is concurrent.
- **DuckDuckGo**: fixed `uddg=` decoding (the encoded target was parsed as a
  bare form key and always decoded to an empty string, so DDG returned zero
  results even on HTTP 200) and sponsored `y.js` / `ad_domain` cards are
  filtered out.
- **Circuit breaker**: a single transient failure no longer takes an engine
  out for 60 s. Two consecutive failures trip it; the base cooldown is 15 s
  and doubles on repeated failures (4× cap); after expiry the next request is
  a half-open probe and success resets the counter.
- **Cache**: cache key version bumped (old entries are ignored); empty and
  error responses are no longer cached, so upstream outages do not stick for
  the whole TTL.
- **JSON schemas**: integer fields are emitted as plain `integer` with
  `minimum` instead of `uint32`/`uint64` `format` hints, removing Ajv
  “unknown format” warnings in MCP clients.
- **Google News**: the duplicated publisher suffix (`Headline - Publisher`)
  is stripped from headlines.
- **Telegram**: ad/promo tails (“Купить рекламу https://telega.in/…”,
  “Реклама/сотрудничество … ?direct”) and hashtag noise are trimmed, obvious
  drug-sale spam and hex-slug titles are dropped, snippets are capped at 280
  characters.
- **MkDocs / Material docs search**: HTML tags in `search_index.json` are
  stripped before BM25 and snippet extraction (clean snippets, no tag tokens).
- **Wikipedia**: URLs are percent-encoded (Cyrillic titles, parentheses).
- **arXiv**: multi-word queries expand into field-scoped clauses so `cat:`
  and `submittedDate:` filters apply; quoted phrases and raw `field:value`
  pass through; empty AND results retry once with OR.
- **`docs_search`**: one stage deadline covers platform probes and deep
  in-site search; browser rendering no longer starts with < 4 s budget.
- **`read_page` extraction**: script/style/noscript/template text no longer
  leaks into the `html2md` fallback, and a substantial
  `<main>/<article>` container is preferred over a short teaser paragraph.
- **`telegram_search`**: Lyzem and TgramSearch run concurrently with an 8 s
  per-source timeout.
- **Bing**: empty anti-bot / “no results” SERPs are reported as engine
  failures in `engines_failed` instead of a silent empty list.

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

[1.0.2]: https://github.com/empatraai/mcp-open-fast-websearch/releases/tag/v1.0.2
[1.0.1]: https://github.com/empatraai/mcp-open-fast-websearch/releases/tag/v1.0.1
[1.0.0]: https://github.com/empatraai/mcp-open-fast-websearch/releases/tag/v1.0.0
