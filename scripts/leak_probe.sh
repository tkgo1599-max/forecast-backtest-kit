#!/usr/bin/env bash
# Run only the leakage regression test, loudly. Useful before trusting
# any change to sql/features.sql.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pytest tests/test_leakage.py -v
