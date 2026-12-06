#!/bin/bash
# Stage 0: build the data the experiments read, then compute every Jacobian.
# The manifest, prompt sets and wider selection are tracked in git, so a fresh clone only needs
# the candidate pools (steps 2-3) and the Jacobians (step 6). Every step is deterministic: rerunning
# steps 1-5 rewrites data/splits.json, data/prompts/ and data/selected_windows.json with the
# same contents (extend_splits checks that it reproduces the manifest exactly).
#
# Jacobians: about 9 s per window for all 23 layers on a TITAN RTX; 6,066 windows, about 209 GB in
# data/jacobians_skip16/ (or $JLENS_JACOBIAN_ROOT). Both workers skip finished windows, so an
# interrupted run can be restarted. Run detached:
#   setsid nohup scripts/0_prepare.sh > logs/prepare.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=.venv/bin/python
if [ "$1" = "--rebuild-manifest" ]; then
    $PY -c "from src.corpus import build_splits; build_splits()"   # 1. wiki + stories, 200/50/50 per corpus
fi
$PY -m src.prep.python_corpus       # 2. python windows (500/50/50) and data/python_candidates.pt
$PY -m src.prep.extend_splits       # 3. fit sets to 1000 per corpus; data/{wikitext,tinystories}_candidates.pt
$PY -m src.prep.check_prompts       # 4. prompt sets: data/prompts/pass_at_k.json, swap.json, PROMPTS.md
$PY -m src.experiments features     # 5. mean-residual features for weighting
$PY -m src.experiments wider        #    score every candidate; writes data/selected_windows.json
$PY -m src.compute_jacobians manifest   # 6. Jacobians of the 3,300 manifest windows
$PY -m src.compute_jacobians selected   #    and of experiment 3's selected windows
echo "stage 0 finished"
