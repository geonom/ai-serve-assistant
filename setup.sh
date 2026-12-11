#!/usr/bin/env bash
# Set up the assistant: its own environment (.venv) with its Python packages. Needs uv (https://docs.astral.sh/uv/)
# or python3 with venv; ffmpeg on the PATH for slideshow videos and audio. Re-running is fine.
set -euo pipefail
cd "$(dirname "$0")"
if command -v uv >/dev/null; then
    [ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
    uv pip install -q --python .venv/bin/python -r requirements.txt
else
    [ -x .venv/bin/python ] || python3 -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
fi
command -v ffmpeg >/dev/null || echo "note: ffmpeg is missing -- slideshow videos won't work until it is installed"
echo "ready: ./run.sh (or start it from ai-serve's Apps & Services)"
