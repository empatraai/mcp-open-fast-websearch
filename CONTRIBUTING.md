# Contributing

Thanks for your interest in `mcp-open-fast-websearch`!

## Ground rules

- **No API keys, no paid services.** The server must stay usable with free,
  key-free sources. Do not add integrations that require paid credentials.
- **Respect the sources.** Keep robots.txt handling, rate limits and polite
  timeouts intact. Do not add CAPTCHA/paywall bypasses or login circumvention.
- **Rust only at runtime.** Python is acceptable for research scripts in
  `tools/modelbench`, never as a runtime dependency of the server.
- **Keep it fast.** New network work should be bounded (timeouts, parallel
  fan-out, budgets); new local inference should stay optional behind a feature.

## Development

```bash
cargo build --release
cargo test --lib
cargo test --test mcp_stdio offline_tools_list
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
```

Optional features:

```bash
cargo test --lib --features browser
cargo test --lib --features "rerank,vulkan"
cargo test --lib --features "rerank,vulkan,browser"
cargo test --features browser --lib -- --ignored --test-threads=1
```

Live tests hit the network (and, for `browser`, require a local Chrome). Run
them one at a time (`--test-threads=1`) so engines do not compete for rate
gates.

## Pull requests

1. Fork the repo and create a topic branch.
2. Add or update tests for the behaviour you change.
3. Update `README.md` / `README.ru.md` and `CHANGELOG.md` when user-facing
   behaviour or configuration changes.
4. Use [Conventional Commits](https://www.conventionalcommits.org/) for commit
   messages if possible (`feat:`, `fix:`, `docs:`, `perf:` ...).
5. Make sure `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`
   and the unit tests pass.

## Reporting issues

Please include the version (`mcp-open-fast-websearch --version`), build
features, OS, the tool call you made, and the full error output. For engine
breakage, mention the engine name and whether `FASTSEARCH_RETRY_TRACE=1` shows
retries.
