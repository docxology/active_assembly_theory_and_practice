#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv run pytest tests/ -q
# or run the deterministic gate suite:
bash scripts/run_full_verification.sh
