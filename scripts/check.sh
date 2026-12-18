#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s tests
python -m study
python -m study --quality
python -m documents.build
