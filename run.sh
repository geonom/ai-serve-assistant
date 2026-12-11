#!/usr/bin/env bash
# Starts the assistant (ai-serve starts it through its manifest). Needs the gateway (AI_SERVE_URL, default
# http://localhost:8030) for language models, images, speech, transcription and reading documents.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${ASSISTANT_PYTHON:-.venv/bin/python}"
[ -x "$PYTHON" ] || { echo "Run ./setup.sh first." >&2; exit 1; }
# --no-proxy-headers: Tailscale Serve connects from 127.0.0.1 with X-Forwarded-For; the identity check must see the
# real connection, not the rewritten address
exec "$PYTHON" -m uvicorn assistant.app:app --host 127.0.0.1 --port "${PORT:-8098}" --no-proxy-headers
