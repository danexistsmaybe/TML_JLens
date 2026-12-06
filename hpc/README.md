# Qwen2.5-7B Jacobians on an HPC cluster (Slurm)

The readout viewer (`viewer/`) also shows Qwen2.5-7B. A 7B Jacobian needs an A100, so these steps compute the Jacobians and lenses on a cluster. Everything is in `src/big_model.py`, whose docstring lists the commands. Each command writes a JSON report under `$JLENS_BIG_ROOT` and is safe to rerun.

## What is computed
- **Pools:** wiki, stories and python (each domain's 1000 fit windows from `data/splits.json`), plus a mixed pool of 1000 windows (334 wiki, 333 stories, 333 python, drawn with fixed seeds).
- **Lenses for each pool and target domain:**
  - **random:** 100 random pool windows;
  - **top-n:** the 100 pool windows most similar to the target domain. Similarity is the centered cosine of mean residuals against 25 of the target's validation windows, computed per layer.
- **Pool–target pairs:** each domain pool with its own domain, and the mixed pool with all three domains.
- The first 50 windows of every lens are computed before any 51st, so phase 1 alone gives complete 50-window lenses.
- **Settings:** layers 14 and 21 (the same relative depth as layers 12 and 18 of the 0.5B model), one seed, `SKIP_FIRST` = 16, 128-token windows.
- **Downloads:** only the model. The windows are stored as token ids in `data/splits.json`, and the 7B model shares the 0.5B tokenizer, which `env` checks.

## Setup (login node)
```
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
    --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
cp hpc/env.sh.example hpc/env.sh      # set SCRATCH_DIR; keep large files off the home directory
source hpc/env.sh
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-7B'))"   # ~15 GB
mkdir -p logs
```
The cu124 PyTorch build needs NVIDIA driver 525 or newer.

## Measure (interactive A100 session, 1–2 h)
```
source hpc/env.sh
.venv/bin/python -m src.big_model env
.venv/bin/python -m src.big_model timing --precision fp32
.venv/bin/python -m src.big_model timing --precision tf32
.venv/bin/python -m src.big_model compare        # TF32 vs fp32 Jacobians
.venv/bin/python -m src.big_model layer-check --precision tf32
.venv/bin/python -m src.big_model select         # features, similarity scores, window lists
.venv/bin/python -m src.big_model estimate       # hours and GB
```

## Long run (batch)
Fill in partition, account and time limit in `hpc/jacobians.slurm`, then:
```
sbatch hpc/jacobians.slurm tf32 1     # phase 1: first 50 windows of every lens
sbatch hpc/jacobians.slurm tf32 2     # phase 2: all 100
```
- **Resuming:** finished windows are skipped, so a job that hits its time limit can simply be resubmitted. Never run two jobs on the same folder at once.
- **Progress:** `python -m src.big_model status`.
- **Finish:** `python -m src.big_model fit` (CPU is fine) writes `lenses/<lens>_n100.pt` and `_n50.pt`. Copy `$JLENS_BIG_ROOT` to `data/big/Qwen2.5-7B/` on the machine that runs the viewer, or point `JLENS_BIG_ROOT` at it.

## Measured run (A100-SXM4 80 GB)
| | fp32 | TF32 |
|---|---|---|
| Seconds per window (both layers) | 159 | 30.3 |
| Rows per backward pass | 16 | 32 |
| Finite-difference relative error, layer 14 / 21 | 7.5e-4 / 4.5e-4 | 0.45 / 0.11 (see note) |

- **TF32 vs fp32 Jacobians** (`compare`): relative Frobenius difference 0.05–0.3%. TF32 was used.
- **Note on the TF32 finite-difference numbers:** that check runs its own forward passes in TF32, where a 0.1% nudge is close to the rounding noise of TF32 arithmetic. The Jacobians themselves agree with fp32 to 0.3%, and fp32 passes the check, so the large TF32 numbers reflect the check rather than the matrices.
- **The run:** 947 distinct windows, about 8 GPU-hours, 46 GB (fp16 storage, about 51 MB per window).
- **Layer check:** `layer_check_0.5B.png` and `.json` are the same check on Qwen2.5-0.5B for reference. Concepts surface mainly at layers 19–22 there.
