#!/bin/bash
# Multi-layer analysis (.agent/multi-layer-task.md): every metric at layers 9-22, and swaps within three bands.
# Resumable: rerun the same command after an interruption. Run detached:
#   setsid nohup scripts/4_multilayer.sh > logs/multilayer.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=.venv/bin/python
$PY -m tests.check_jacobian
$PY -m src.multilayer check          # saved values at 12 and 18 must reproduce
$PY -m src.multilayer run fast       # Jacobian error, readouts, band swaps (about 1.5 GPU-hours)
echo "fast part finished $(date)"
$PY -m src.multilayer run edits      # edit error at the 12 new layers (about 7.5 GPU-hours)
echo "multilayer finished $(date)"
