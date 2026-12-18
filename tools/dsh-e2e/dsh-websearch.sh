#!/bin/sh
# Run a one-shot headless DeepSeek Harness task with the local MCP server attached.
# The harness credentials service is disabled in the headless profile, so the
# provider key is read from the user's local ~/.dsh/.credentials.yaml and
# exported to this process only (never printed).
set -eu
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DSH="${DSH_BIN:-/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh}"
if [ -z "${A6API_API_KEY:-}" ]; then
  A6API_API_KEY=$(ruby -ryaml -e 'print YAML.load_file(File.expand_path("~/.dsh/.credentials.yaml"))["refs"]["A6API_API_KEY"]')
  export A6API_API_KEY
fi
exec "$DSH" --profile headless --patch "$DIR/headless-with-websearch.patch.yml" --approval-policy never "$@"
