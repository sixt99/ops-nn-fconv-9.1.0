#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

rm -rf -- "$SCRIPT_DIR/build" "$SCRIPT_DIR/dist"
python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir dist .
