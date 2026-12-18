# Connecting MCP clients

`mcp-open-fast-websearch` works with any MCP-compatible client. It speaks
**stdio** (default) and **Streamable HTTP**. This page lists copy-paste setup
for the most common clients.

## 0. Install the binary (one line, permanent URLs)

The installers and links below are **permanent**: they always resolve to the
newest release, so the same command upgrades in place (re-run it) and never
needs a version bump.

**macOS / Linux** — full build into `~/.local/bin` (SHA-256 verified):

```bash
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh
```

**Windows x64** (PowerShell) — extracts to `%USERPROFILE%\.local\bin`, verifies SHA-256 and adds the folder to your user `PATH`:

```powershell
irm https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.ps1 | iex
```

Options (environment variables, both installers): `VARIANT=default` (base build
~19 MB) or `VARIANT=full` (default: adds local reranker, GPU backend and JS
rendering), `INSTALL_DIR=<dir>` (default `~/.local/bin`), `VERSION=v1.0.2`
(pin a release instead of `latest`).

**Direct permanent downloads** — `/releases/latest/download/…` always serves
the newest release:

| Platform | Base build | Full build (rerank + GPU + JS) |
|---|---|---|
| macOS Apple Silicon | [mcp-open-fast-websearch-aarch64-apple-darwin.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin.tar.gz) | [mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-apple-darwin-full.tar.gz) |
| macOS Intel | [mcp-open-fast-websearch-x86_64-apple-darwin.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-apple-darwin.tar.gz) | [mcp-open-fast-websearch-x86_64-apple-darwin-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-apple-darwin-full.tar.gz) |
| Linux x86_64 | [mcp-open-fast-websearch-x86_64-unknown-linux-gnu.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-unknown-linux-gnu.tar.gz) | [mcp-open-fast-websearch-x86_64-unknown-linux-gnu-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-unknown-linux-gnu-full.tar.gz) |
| Linux arm64 | [mcp-open-fast-websearch-aarch64-unknown-linux-gnu.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-unknown-linux-gnu.tar.gz) | [mcp-open-fast-websearch-aarch64-unknown-linux-gnu-full.tar.gz](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-aarch64-unknown-linux-gnu-full.tar.gz) |
| Windows x64 | [mcp-open-fast-websearch-x86_64-pc-windows-msvc.zip](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-pc-windows-msvc.zip) | [mcp-open-fast-websearch-x86_64-pc-windows-msvc-full.zip](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/mcp-open-fast-websearch-x86_64-pc-windows-msvc-full.zip) |

Checksums: [SHA256SUMS.txt](https://github.com/empatraai/mcp-open-fast-websearch/releases/latest/download/SHA256SUMS.txt)
(versioned archives `mcp-open-fast-websearch-v<version>-<target>[-full].tar.gz`/`.zip`
stay attached to each release for pinning).

Verify the install:

```bash
mcp-open-fast-websearch --version      # mcp-open-fast-websearch 1.0.2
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

In the JSON/TOML configs below, replace `/Users/<you>/.local/bin/mcp-open-fast-websearch`
with the path from `command -v mcp-open-fast-websearch` (or your actual home
directory — GUI clients do not expand `$HOME`).

## Claude Code (CLI)

```bash
# Install the latest release and register for all your projects — one command:
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh && \
  claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# Already installed? Register only:
claude mcp add --scope user websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# With the optional reranker + JS rendering enabled by default:
claude mcp add --scope user \
  --env FASTSEARCH_RERANK=auto \
  --env FASTSEARCH_BROWSER=auto \
  websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
```

On Windows PowerShell use `"$env:USERPROFILE\.local\bin\mcp-open-fast-websearch.exe"`
instead of `"$HOME/.local/bin/mcp-open-fast-websearch"`.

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
# Install the latest release and register — one command:
curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh && \
  codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# Already installed? Register only:
codex mcp add websearch -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

# With optional features:
codex mcp add websearch \
  --env FASTSEARCH_RERANK=auto \
  --env FASTSEARCH_BROWSER=auto \
  -- "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio

codex mcp list
```

Or edit `~/.codex/config.toml` directly (clients that do not expand `$HOME`
need the absolute path; on Windows use `C:\Users\<you>\.local\bin\mcp-open-fast-websearch.exe`):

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
gemini mcp add websearch "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
# with optional env:
gemini mcp add -e FASTSEARCH_RERANK=auto websearch "$HOME/.local/bin/mcp-open-fast-websearch" --transport stdio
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
