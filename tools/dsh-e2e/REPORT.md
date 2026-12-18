# E2E report — MCP tools through DeepSeek Harness (2026-12-18)

Environment: macOS arm64 (Apple M4, Metal GPU), Chrome installed, server
`mcp-open-fast-websearch 1.0.0` (`rerank,vulkan,browser`), model
`deepseek-v4.1-flash` through the `a6api` provider from the DeepSeek Harness
desktop/headless profile. Every scenario is an agent task that calls the
MCP tool(s) and reports the structured result; raw events are in `runs/`.

## Scenario matrix

| Run | Tool(s) | Key result |
|---|---|---|
| `01-smoke` | `web_search` EN (`Rust programming language`, count 3) | 2735 ms, `engines_used=["brave"]`, rerank GPU int4 (2018 ms cold), 3 results |
| `02-ru-thorough` | `web_search` RU, `thorough: true`, `rerank: true` | 2454 ms, `lang=ru`, `engines_failed.ddg` (HTTP 202 challenge), rerank 1885 ms cold, 5 results |
| `03-freshness` | `web_search` RU, `freshness: "auto"` | `freshness_applied=month`, `sort=date`, all 5 results dated 2026-12-04…2026-12-18 |
| `04-docs` | `docs_search` ×3 | FastAPI → `docs:sitemap+content` 5826 ms; Tokio → `docs:crawl` 14717 ms; Pydantic → `docs:llms-full` 6148 ms; rerank 1745/255/328 ms |
| `05-arxiv-hf` | `arxiv` + `hf_search` | arXiv 1158 ms — **category filter ignored** (see below); HF `qwen3` models 736 ms, 4 items |
| `06-arxiv-fix` | `arxiv` after fix | 1169 ms, `total_results=41`, all top-5 papers have `cs.IR` in categories |
| `07-read-page` | `read_page` static + JS shell | rust-lang `via=direct` 2500 chars; local JS shell `via=browser` with `JS_SHELL_TOKEN_7F3A` (before extraction fix: 339 chars of JS code, `direct`, no token) |
| `08-rest` | `news`, `wiki`, `wayback`, `telegram_search` | news 1262 ms / 3; wiki 899 ms / 2; wayback 3 snapshots + closest; Telegram 30006 ms / 0 (both sources unreachable) |
| `09-engine-diag` | `web_search` + `telegram_search` after fixes | web_search: 0 results, all three engines reported in `engines_failed` (Bing soft block, Brave 429 after 2 retries, DDG challenge); telegram 1588 ms, `lyzem`, 3 results |

Rerank: `FASTSEARCH_RERANK=auto` resolves to `ru-reranker-edge-150m` for
**both** RU and EN queries (the bench-backed choice, see `src/rerank.rs:257`);
cold call ≈ 1.7–2.0 s (model load + GPU init), warm calls 0.25–0.33 s on M4
Metal int4.

## Findings fixed during this pass

1. **arXiv category/date filters were ineffective for multi-word queries**
   (`src/engines/arxiv.rs`). `all:retrieval augmented generation reranking
   AND cat:cs.IR` was parsed by arXiv as only the first word plus loose terms;
   `total_results` was ~1 057 557 and results included `cs.CV`-only papers.
   Fix: one clause per word (`all:retrieval AND all:augmented AND …`), quoted
   phrases kept whole, raw `field:value` expressions untouched, Boolean
   operators filtered out; if strict AND returns nothing, retry once with OR.
   Verified live: total 41, top categories `cs.IR`/`cs.CL` with `cs.IR`.

2. **`docs_search` overshot its 12 s budget** (`docs_deep.rs`,
   `docs_platforms.rs`, `server.rs`). The budget covered only the deep search;
   platform probes ran before it (observed 14.7 s). A single stage deadline now
   starts before the probes, caps every probe request and is shared with the
   deep search; browser render no longer starts with < 4 s left. Measured
   12.9 s (browser auto, `docs:crawl` on tokio.rs) vs 14.7 s before.

3. **`read_page` extraction** (`extract.rs`). Two defects:
   - the `html2md` fallback kept inline `<script>` text, so a JS-only shell
     returned 339 chars of JS code and never triggered browser rendering;
     `script/style/noscript/template` and comments are now stripped;
   - `readability` returned a single teaser paragraph (258 chars) on
     rust-lang.org/learn while `<main>` held ~3 000 chars; the main container
     (`main`, `[role=main]`, `article`, common docs wrappers) now wins when
     readability returned < 600 chars and the container is at least 2× richer.
   Result: rust-lang 258 → 2500 chars (truncated at max_chars); JS shell
   13 chars static → `via=browser` with hydrated text.

4. **`telegram_search` took 30 s when both sources were unreachable**
   (`engines/telegram.rs`): sources ran sequentially with the shared 15 s
   client timeout. Now Lyzem and TgramSearch run concurrently for
   channels/all, each capped by an 8 s per-request timeout; Lyzem still wins
   when both answer. Observed 1.16–1.59 s when Lyzem is reachable (3 results).

5. **Bing silent empty results** (`engines/bing.rs`): in this network Bing
   answered 200 with an anti-bot / “There are no results” page (no `b_algo`).
   That is now reported as an engine error (`empty SERP (no result cards;
   possible soft block)` / `anti-bot challenge` / `captcha challenge`) so it
   shows up in `engines_failed` and failover is visible.

## Network observations (not code defects)

- From this machine only **Brave** produced SERP results during the run:
  Bing returned the soft-block “no results” page for ordinary queries, DDG
  returned `HTTP 202 anomaly challenge`. After a burst of test requests Brave
  itself started returning `HTTP 429` (CloudFront, no `Retry-After` header),
  and `web_search` honestly returned 0 results with all engines in
  `engines_failed`; the circuit breaker/retries work, but there is no fourth
  working keyless SERP in the default chain.
- **Mwmbl** responds from this network (44 results for the test query) but is
  opt-in (`FASTSEARCH_MWMBL=1`) because of its CC BY-NC-SA terms and
  1 000 req/month anonymous limit. It is the natural rescue engine for
  environments where Bing/DDG/Brave are blocked.
- `docs_search` domain discovery goes through the search engines when the
  registry misses; with every engine down a non-registry query (Tokio) returns
  0 results until an engine recovers. Registered docs sites are unaffected.
- Telegram sources (Lyzem/TgramSearch) were unreachable at the start of the
  run (20 s curl timeouts) and reachable later — external connectivity, not
  the parser.
- One DeepSeek model step in `08-rest` failed with a provider connect timeout
  (`172.80.127.126:443`, 10 s) after all tool calls had completed; tool
  results were intact and the shorter rerun (`09-engine-diag`) succeeded.

## Reproduce

```sh
./tools/dsh-e2e/dsh-websearch.sh --json "$(cat tools/dsh-e2e/runs/09-engine-diag.txt)" | tee /tmp/run.jsonl
python3 tools/dsh-e2e/summarize.py /tmp/run.jsonl
```


## Follow-up audit — v1.0.1 (2026-12-18, evening)

After the E2E runs, every engine's raw output was inspected with direct MCP
probes (`FASTSEARCH_CACHE_DIR` pointed at a fresh directory, rerank off to
keep timings comparable). Findings and fixes:

| Finding | Fix |
|---|---|
| Brave `/go/v1/<token>` links resolve to the real target when the SERP URL is sent as `Referer`; the earlier "breadcrumb fallback" produced fabricated URLs (`udemy.com/development`, `reddit.com/r/rust` for a post) because Brave now renders a *semantic* `<cite>` breadcrumb (site › section › page title). The apparent "token stopped resolving" was a stale disk-cache entry from before the cache key was versioned. | `url_from_breadcrumb` rejects any breadcrumb with non-slug segments; a card whose token does not resolve is dropped instead of returning a wrong link. Verified 15/15 resolved on a live EN SERP in ~2.1 s end-to-end. `CACHE_KEY_VERSION` bumped to 3. |
| DuckDuckGo `uddg=` decoder passed a bare percent-encoded URL to `form_urlencoded::parse` (which expects `key=value`), so it always decoded to `""` — DDG would have returned zero results even when HTTP 200 was served. Sponsored `y.js` / `ad_domain` cards were also parsed as organic results. | Decoder fixed (dummy `u=` key), ads filtered, regression test added. On this IP DDG still answers HTTP 202, so the fix is verified by unit tests, not live SERP. |
| Circuit breaker: any single timeout/error banned an engine for 60 s; one slow Brave request made the next web_search return 0 results in 0.5 s with all engines in "circuit-breaker cooldown". | Two consecutive failures to trip; base cooldown 15 s, doubling per repeated trip (4× cap); half-open probe after expiry; success resets. Unit tested. |
| Empty/error responses were cached for the full TTL, so an upstream outage stuck until cache expiry. | Empty/error outputs are not cached; cache key version 3. |
| Telegram Lyzem snippets contained ad tails ("Купить рекламу https://telega.in/…", "Реклама/сотрудничество … ?direct"), drug-sale spam cards and hex-slug titles (`656e74726f7079`). | Promo tails and trailing hashtags stripped, spam/junk cards dropped, snippet capped at 280 chars. |
| Wikipedia URLs kept raw Cyrillic/parentheses; result URLs kept `utm_*` click ids. | Shared `src/clean.rs`: tracking parameters stripped, non-ASCII URLs percent-encoded, HTML entities decoded, whitespace/zero-width cleanup. Applied before RRF de-duplication and again at output model conversion. |
| Google News titles repeated the publisher (`Headline - Publisher`) that `source` already carries. | Suffix stripped when it matches `source`. |
| MkDocs/Material `search_index.json` text contains HTML (`<p>`, `<code>`); snippets showed tags and BM25 counted tag tokens. | Tags stripped before indexing/snippeting (docs search on Material admonitions: clean snippets, better ranking). |
| Bing SERPs from this network are soft-blocked empty pages; Brave is the only general engine answering; DDG is HTTP 202; SearXNG public instances 429. | Bing reports `empty SERP (no result cards; possible soft block)` in `engines_failed`; failover to Brave stays fast. |

Final local verification after the fixes:

- `cargo test --release --lib --features "rerank,vulkan,browser"` — 120 passed, 13 ignored
- `cargo test --release --lib` (default features) — 96 passed, 1 ignored
- `cargo test --release --test mcp_stdio offline_` — 3 passed
- `cargo clippy --release --all-targets --features "rerank,vulkan,browser" -- -D warnings` — clean
- DeepSeek Harness run `11-final-check` (profile `headless`, `deepseek-v4.1-flash`):
  `web_search` returned a Markdown block (`4 results · 6.3 s`, rerank
  `ru-reranker-edge-150m … int4 weights`, 227 ms after a 1.76 s prewarm) and
  `telegram_search` returned 3 clean channel cards; the model's final answer
  carried the resolved URLs.
