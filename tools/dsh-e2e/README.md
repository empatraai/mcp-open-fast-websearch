# E2E runs through DeepSeek Harness

These scripts drive the MCP tools the way a real client does — through an
agent model — using the **DeepSeek Harness** CLI in its `headless` profile
(model `deepseek-v4.1-flash` via the `a6api` provider). Each run is a
one-shot agent task that calls one or more `mcp__websearch__*` tools and
reports the result; `--json` captures every tool call, tool result, usage and
final answer as newline-delimited JSON.

## Files

| File | Purpose |
|---|---|
| `headless-with-websearch.patch.yml` | Overlay for `dsh --profile headless`: LLM provider `a6api` + the local `mcp-open-fast-websearch` stdio server (`serverName: websearch`, `FASTSEARCH_RERANK=auto`, `FASTSEARCH_BROWSER=auto`, isolated `FASTSEARCH_CACHE_DIR=/tmp/fastsearch-dsh-e2e`) |
| `dsh-websearch.sh` | Wrapper: exports `A6API_API_KEY` from `~/.dsh/.credentials.yaml` (the headless profile disables the credentials service) and runs `dsh --profile headless --patch …` |
| `summarize.py` | Prints a compact digest of one `runs/*.jsonl` (tool call args, engine diagnostics, timings, top items, final answer) |
| `runs/NN-*.txt` | Prompt used for the scenario |
| `runs/NN-*.jsonl` / `.err` | Captured run events / stderr |
| `REPORT.md` | Findings from the 2026-12-18 run and the fixes they led to |

## Run one scenario

```sh
# prerequisites: mcp-open-fast-websearch installed at ~/.local/bin and
# /Applications/DeepSeek Harness.app present (DSH_BIN overrides the CLI path)
./tools/dsh-e2e/dsh-websearch.sh --json "$(cat tools/dsh-e2e/runs/02-ru-thorough.txt)" \
  > tools/dsh-e2e/runs/02-ru-thorough.jsonl 2> tools/dsh-e2e/runs/02-ru-thorough.err

python3 tools/dsh-e2e/summarize.py tools/dsh-e2e/runs/02-ru-thorough.jsonl
```

The test server for the browser-render scenario (`07-read-page.txt`) is a
one-file JS shell served on `127.0.0.1:18765`; start one before running it:

```sh
mkdir -p /tmp/js-shell &&
cat > /tmp/js-shell/index.html <<'HTML'
<!doctype html><html><head><title>Loading shell</title></head><body>
<div id="root"></div>
<script>setTimeout(() => {
  document.title = 'JS Shell Rendered';
  document.getElementById('root').innerHTML = '<main><h1>Hydrated via JavaScript</h1><p>JS_SHELL_TOKEN_7F3A: this paragraph exists only after the client-side script runs.</p></main>';
}, 350);</script></body></html>
HTML
(cd /tmp/js-shell && python3 -m http.server 18765 --bind 127.0.0.1)
```

## Notes

- The headless profile disables the `credentials` service, so the wrapper
  reads the key from the user's local `~/.dsh/.credentials.yaml` and exports
  it to that process only; the key is never printed or written into logs.
- The isolated cache directory keeps stale results from older server builds
  out of new test runs (in addition, the disk cache key carries a
  `CACHE_KEY_VERSION` prefix that is bumped when the payload meaning changes).
- Tool results are nested as a JSON string under `"result"` in each
  `tool_result` event; `summarize.py` parses it.
