#!/bin/sh
# Native CPU fallback when Docker Desktop/daemon is not running.
set -eu
APP_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON="$APP_DIR/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo 'Missing app/.venv. See README.md for Python 3.11 environment setup.' >&2
    exit 1
fi
export MODEL_PATH="${MODEL_PATH:-$APP_DIR/models/base}"
export ADAPTER_PATH="${ADAPTER_PATH-$APP_DIR/models/adapter}"
export OFFLINE="${OFFLINE:-true}"
export DEVICE="${DEVICE:-cpu}"
export BACKEND="${BACKEND:-transformers}"
export RESPONSE_FORMAT="${RESPONSE_FORMAT:-json}"
cd "$APP_DIR"
exec "$PYTHON" -m uvicorn service.main:app --host 127.0.0.1 --port "${PORT:-8000}" --workers 1
