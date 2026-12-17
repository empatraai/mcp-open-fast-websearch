# Connecting MCP clients

`mcp-open-fast-websearch` works with any MCP-compatible client. It speaks
**stdio** (default) and **Streamable HTTP**. This page lists copy-paste setup
for the most common clients.

## 0. Make sure the binary is installed

```bash
# macOS / Linux one-line install (full build):
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh

# check it works:
mcp-open-fast-websearch --version      # mcp-open-fast-websearch 1.0.0
command -v mcp-open-fast-websearch     # e.g. /Users/<you>/.local/bin/mcp-open-fast-websearch
```

If `command -v` prints nothing, `~/.local/bin` is not on your `PATH` — either
add it (`export PATH="$HOME/.local/bin:$PATH"`) or use the **absolute path** in
the configs below. On Windows the binary is `mcp-open-fast-websearch.exe`
(for example `C:\Users\<you>\.local\bin\mcp-open-fast-websearch.exe`).

Optional environment variables you may want to add to the client's `env`:

| Variable | Effect |
|---|---|
| `FASTSEARCH_RERANK=auto` | Local cross-encoder reranking on every `web_search` / `docs_search` (full build; model is downloaded once on first use) |
| `FASTSEARCH_BROWSER=auto` | Headless-Chrome JS rendering for JS-only pages (full build; requires Chrome/Chromium) |
| `FASTSEARCH_BROWSER_PREWARM=1` | Warm up Chrome at server start (with `browser`) |
| `FASTSEARCH_SEARXNG_URL=http://...` | Add your own SearXNG instance as an extra engine |

Below, replace `/Users/<you>/.local/bin/mcp-open-fast-websearch` with the path
from `command -v mcp-open-fast-websearch`.

## Claude Code (CLI)

```bash
# Register for all your projects (user scope), stdio transport:
claude mcp add --scope user websearch -- /Users/<you>/.local/bin/mcp-open-fast-websearch --transport stdio

# With the optional reranker + JS rendering enabled by default:
claude mcp add --scope user \
  --env FASTSEARCH_RERANK=auto \
  --env FASTSEARCH_BROWSER=auto \
  websearch -- /Users/<you>/.local/bin/mcp-open-fast-websearch --transport stdio
```

Use `--scope project` to write `.mcp.json` into the current repository
(shared with the team) or `--scope local` (default) for just this project and
user. Check with `claude mcp list`, or run `/mcp` inside Claude Code to see the
tools and permissions.

**Streamable HTTP variant:** start the server once, then register the URL:

```bash
mcp-open-fast-websearch --transport streamable-http --host 127.0.0.1 --port 8383 &
claude mcp add --transport http --scope user websearch http://127.0.0.1:8383/mcp
```

## OpenAI Codex CLI

```bash
codex mcp add websearch -- /Users/<you>/.local/bin/mcp-open-fast-websearch --transport stdio

# With optional features:
codex mcp add websearch \
  --env FASTSEARCH_RERANK=auto \
  --env FASTSEARCH_BROWSER=auto \
  -- /Users/<you>/.local/bin/mcp-open-fast-websearch --transport stdio

codex mcp list
```

Or edit `~/.codex/config.toml` directly:

```toml
[mcp_servers.websearch]
command = "/Users/<you>/.local/bin/mcp-open-fast-websearch"
args = ["--transport", "stdio"]
env = { FASTSEARCH_RERANK = "auto", FASTSEARCH_BROWSER = "auto" }
```

For a running HTTP server: `codex mcp add websearch --url http://127.0.0.1:8383/mcp`.

## Claude Desktop

Edit the config file and restart Claude Desktop:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`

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

## Cursor

Global config `~/.cursor/mcp.json` or project `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "websearch": {
      "command": "/Users/<you>/.local/bin/mcp-open-fast-websearch",
      "args": ["--transport", "stdio"],
      "env": {
        "FASTSEARCH_RERANK": "auto"
      }
    }
  }
}
```

Remote (HTTP) servers use `"url": "http://127.0.0.1:8383/mcp"` instead of
`command`/`args`.

## Windsurf

`~/.codeium/windsurf/mcp_config.json`:

```json
{
  "mcpServers": {
    "websearch": {
      "command": "/Users/<you>/.local/bin/mcp-open-fast-websearch",
      "args": ["--transport", "stdio"]
    }
  }
}
```

## Cline (VS Code)

Open the MCP Servers panel → **Configure MCP Servers** → add to
`cline_mcp_settings.json` (same `mcpServers` JSON shape as Claude Desktop):

```json
{
  "mcpServers": {
    "websearch": {
      "command": "/Users/<you>/.local/bin/mcp-open-fast-websearch",
      "args": ["--transport", "stdio"],
      "disabled": false,
      "autoApprove": ["web_search", "read_page"]
    }
  }
}
```

## Gemini CLI

```bash
gemini mcp add websearch /Users/<you>/.local/bin/mcp-open-fast-websearch --transport stdio
# with optional env:
gemini mcp add -e FASTSEARCH_RERANK=auto websearch /Users/<you>/.local/bin/mcp-open-fast-websearch --transport stdio
```

Or `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "websearch": {
      "command": "/Users/<you>/.local/bin/mcp-open-fast-websearch",
      "args": ["--transport", "stdio"]
    }
  }
}
```

## OpenCode

`opencode.json` (project) or `~/.config/opencode/opencode.json` (global):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "websearch": {
      "type": "local",
      "command": ["/Users/<you>/.local/bin/mcp-open-fast-websearch", "--transport", "stdio"],
      "enabled": true
    }
  }
}
```

## Any other MCP client (generic stdio JSON)

```json
{
  "mcpServers": {
    "websearch": {
      "command": "/Users/<you>/.local/bin/mcp-open-fast-websearch",
      "args": ["--transport", "stdio"],
      "env": {}
    }
  }
}
```

For Streamable HTTP (`--transport streamable-http --host 127.0.0.1 --port 8383`),
point the client at `http://127.0.0.1:8383/mcp`. The server binds to loopback
by default and has no built-in authentication — put it behind a reverse proxy
with auth if you ever expose it beyond localhost.

## First checks

After registering the server, ask your agent to call:

- `web_search` with `{"query": "rust async runtime comparison", "count": 5}`
- `docs_search` with `{"query": "dependency injection", "site": "fastapi.tiangolo.com"}`
- `arxiv` with `{"query": "mixture of experts", "category": "cs.CL", "count": 3}`
- `read_page` with `{"url": "https://www.rust-lang.org/learn"}`

If something does not work, check the server's stderr in the client's MCP log
panel; `FASTSEARCH_RETRY_TRACE=1`, `FASTSEARCH_BROWSER_TRACE=1` and
`FASTSEARCH_RERANK_GPU=off` help narrow down engine, browser and GPU issues.
