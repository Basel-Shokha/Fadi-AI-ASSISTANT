#!/usr/bin/env bash
# One-command launcher: creates a venv, installs deps, builds the KB if missing, starts the chat.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -d .venv ]; then python3 -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r local_runner/requirements.txt
if [ ! -f web/public/data/manifest.json ]; then python -m ingest.run_pipeline; fi
exec python local_runner/run_local.py "$@"
