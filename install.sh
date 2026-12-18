#!/bin/sh
# Installer for mcp-open-fast-websearch (macOS / Linux).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/empatraai/mcp-open-fast-websearch/main/install.sh | sh
#
# Environment variables:
#   VARIANT=full|default   full build with rerank+vulkan+browser (default) or base build
#   INSTALL_DIR=<dir>      installation directory (default: $HOME/.local/bin)
#   VERSION=v1.0.2         pin a release tag (default: latest — always the newest release)
#
# Re-run this script to upgrade: the default "latest" path uses permanent
# version-less asset URLs under /releases/latest/download/, so it always installs
# the newest release without any version bump in the command.

set -eu

REPO="empatraai/mcp-open-fast-websearch"
VERSION="${VERSION:-latest}"
VARIANT="${VARIANT:-full}"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
BIN_NAME="mcp-open-fast-websearch"

fail() {
    echo "error: $*" >&2
    exit 1
}

command -v curl >/dev/null 2>&1 || fail "curl is required"
command -v tar >/dev/null 2>&1 || fail "tar is required"

os="$(uname -s)"
arch="$(uname -m)"
case "$os" in
    Darwin) os_part="apple-darwin" ;;
    Linux) os_part="unknown-linux-gnu" ;;
    *) fail "unsupported OS '$os' — download a binary manually from https://github.com/$REPO/releases" ;;
esac
case "$arch" in
    arm64 | aarch64) arch_part="aarch64" ;;
    x86_64 | amd64) arch_part="x86_64" ;;
    *) fail "unsupported architecture '$arch' — download a binary manually from https://github.com/$REPO/releases" ;;
esac
target="${arch_part}-${os_part}"

case "$VARIANT" in
    full) suffix="-full" ;;
    default) suffix="" ;;
    *) fail "unknown VARIANT '$VARIANT' (use 'full' or 'default')" ;;
esac

# `latest` uses the permanent, version-less asset name via /releases/latest/download
# (no API call, no rate limit, always the newest release). A pinned VERSION keeps
# the versioned asset name from that exact release.
if [ "$VERSION" = "latest" ]; then
    asset="${BIN_NAME}-${target}${suffix}.tar.gz"
    release_base="https://github.com/$REPO/releases/latest/download"
else
    ver="${VERSION#v}"
    asset="${BIN_NAME}-v${ver}-${target}${suffix}.tar.gz"
    release_base="https://github.com/$REPO/releases/download/${VERSION}"
fi
url="${release_base}/${asset}"
sums_url="${release_base}/SHA256SUMS.txt"

tmp="$(mktemp -d 2>/dev/null || mktemp -d -t "${BIN_NAME}.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

echo "Downloading $asset ..."
curl -fsSL "$url" -o "$tmp/$asset" ||
    fail "download failed: $url (available assets: https://github.com/$REPO/releases)"

if curl -fsSL "$sums_url" -o "$tmp/SHA256SUMS.txt" 2>/dev/null; then
    expected="$(awk -v f="$asset" '$2 == f || $2 == "*" f { print $1; exit }' "$tmp/SHA256SUMS.txt")"
    if [ -n "$expected" ]; then
        if command -v sha256sum >/dev/null 2>&1; then
            actual="$(sha256sum "$tmp/$asset" | awk '{ print $1 }')"
        else
            actual="$(shasum -a 256 "$tmp/$asset" | awk '{ print $1 }')"
        fi
        [ "$expected" = "$actual" ] || fail "checksum mismatch for $asset"
        echo "Checksum OK"
    fi
fi

tar -xzf "$tmp/$asset" -C "$tmp"
bin="$(find "$tmp" -type f -name "$BIN_NAME" -perm -u+x 2>/dev/null | head -n 1)"
[ -n "$bin" ] || bin="$(find "$tmp" -type f -name "$BIN_NAME" | head -n 1)"
[ -n "$bin" ] || fail "binary $BIN_NAME not found in $asset"

mkdir -p "$INSTALL_DIR"
cp "$bin" "$INSTALL_DIR/$BIN_NAME"
chmod +x "$INSTALL_DIR/$BIN_NAME"

echo "Installed $INSTALL_DIR/$BIN_NAME ($("$INSTALL_DIR/$BIN_NAME" --version 2>/dev/null || echo 'installed'))"
case ":${PATH}:" in
    *":$INSTALL_DIR:"*) ;;
    *) echo "Note: $INSTALL_DIR is not in your PATH. Add it with: export PATH=\"$INSTALL_DIR:\$PATH\"" ;;
esac
