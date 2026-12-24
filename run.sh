#!/usr/bin/env bash
# Start the Supervised Learning Studio locally on port 8170.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if [[ -x "$DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$DIR/.venv/bin/python"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8170}"
echo "Starting Supervised Learning Studio at http://${HOST}:${PORT}"
exec "$PYTHON_BIN" -m uvicorn app:app --host "$HOST" --port "$PORT"
