#!/usr/bin/env bash
# Fetch and trim Astral's official statically-linked Linux x86_64 musl CPython 3.12
# into a compact (~12 MB) relocatable `.tar.zst` archive suitable for compile-time
# embedding via `DSH_RL_EMBED_PYTHON_ARCHIVE=... cargo build --release`.
set -euo pipefail

OUT_PATH="${1:-target/python-3.12-static-musl.tar.zst}"
RELEASE="${PTC_PYTHON_RELEASE:-20261215}"
PY_VER="${PTC_PYTHON_VERSION:-3.12.16}"
URL="https://github.com/astral-sh/python-build-standalone/releases/download/${RELEASE}/cpython-${PY_VER}%2B${RELEASE}-x86_64-unknown-linux-musl-lto%2Bstatic-full.tar.zst"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Fetching static musl CPython ${PY_VER}+${RELEASE}..."
curl -fsSL -o "$TMP_DIR/full.tar.zst" "$URL"
mkdir -p "$TMP_DIR/unpacked"
tar --zstd -xf "$TMP_DIR/full.tar.zst" -C "$TMP_DIR/unpacked" python/install
mv "$TMP_DIR/unpacked/python/install" "$TMP_DIR/unpacked/py"
rm -rf "$TMP_DIR/unpacked/python"

strip "$TMP_DIR/unpacked/py/bin/python3.12" 2>/dev/null || true
rm -rf \
  "$TMP_DIR/unpacked/py/include" \
  "$TMP_DIR/unpacked/py/share" \
  "$TMP_DIR/unpacked/py/lib/pkgconfig" \
  "$TMP_DIR/unpacked/py/lib/python3.12/ensurepip" \
  "$TMP_DIR/unpacked/py/lib/python3.12/idlelib" \
  "$TMP_DIR/unpacked/py/lib/python3.12/tkinter" \
  "$TMP_DIR/unpacked/py/lib/python3.12/turtledemo" \
  "$TMP_DIR/unpacked/py/lib/python3.12/turtle.py" \
  "$TMP_DIR/unpacked/py/lib/python3.12/test" \
  "$TMP_DIR/unpacked/py/lib/python3.12/pydoc_data" \
  "$TMP_DIR/unpacked/py/lib/python3.12/lib2to3" \
  "$TMP_DIR/unpacked/py/lib/libtcl"* \
  "$TMP_DIR/unpacked/py/lib/libtk"* \
  "$TMP_DIR/unpacked/py/lib/tcl"* \
  "$TMP_DIR/unpacked/py/lib/tk"*
find "$TMP_DIR/unpacked/py" -name "*.a" -delete
find "$TMP_DIR/unpacked/py" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

mkdir -p "$(dirname "$OUT_PATH")"
tar -cf - -C "$TMP_DIR/unpacked" py | zstd -19 -T0 -o "$OUT_PATH" -f
echo "Wrote $(du -h "$OUT_PATH" | cut -f1) to $OUT_PATH"
