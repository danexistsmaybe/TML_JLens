#!/bin/bash
# Tables and figures from the raw scores in results/raw/ (no GPU needed).
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY -m analysis.summarize --split val    # results/tables_val/
$PY -m analysis.summarize --split test   # results/tables/ (merges results/raw/multilayer/ if present)
$PY -m analysis.plots                    # results/figures/*.png and results/tables/sensitivity.md
echo "tables and figures written"
