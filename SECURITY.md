# Security Policy

## Reporting a vulnerability

Please report security issues privately via GitHub Security Advisories
("Report a vulnerability" on the repository's Security tab) or by email to
security@empatra.ai. Do not open a public issue for vulnerabilities.

We aim to acknowledge reports within 3 business days and to ship a fix or
mitigation as soon as practical.

## Scope and design notes

- The server is a local MCP process: by default it listens on stdio only. The
  Streamable HTTP transport binds to `127.0.0.1:8383` unless you change
  `FASTSEARCH_HOST`; it has no built-in authentication, so do not expose it to
  untrusted networks without a reverse proxy/auth layer.
- No API keys are required or stored. Optional model downloads go to
  `~/.cache/fastsearch/models`.
- Disk cache entries are stored under `~/.cache/fastsearch` (configurable via
  `FASTSEARCH_CACHE_DIR`).
- `read_page` honours `robots.txt` by default and fetches arbitrary http(s) URLs
  on behalf of the MCP client — only connect trusted clients.
- Headless browser rendering (`--features browser`) launches the locally
  installed Chrome/Chromium with an isolated temporary profile per launch and
  removes it on reset. Use `FASTSEARCH_BROWSER=off` to disable rendering
  entirely.
- The code is written in safe Rust; `unsafe` is not used in the server crate.

Thank you for helping keep the project and its users safe.
