# Plan: J-lens Jacobians for Qwen2.5-7B on an HPC A100 (written 2026-11-15)

You are an agent in a fresh session on the HPC cluster, in a clone of this repo. This file is your whole task. The user (the repo owner) set every decision marked **(user)**. Ask them before departing from any of them. When this file and the user disagree, the user wins.

## Why this exists
The project studies whether the corpus a J-lens is fit on changes what it reads out. All results so far use Qwen2.5-0.5B (see `README.md` and `results/REPORT.md` if you want the background; you don't need it to do this task). The next deliverable is a **readout viewer**: side-by-side lens readouts for the same prompt. The user wants it on a bigger, more interesting model, **Qwen2.5-7B (user)**. Computing a 7B Jacobian needs an A100, so this cluster computes them. The viewer and all evaluation happen later, on the user's machine.

Your job: **compute and store the Jacobians the lenses need, and nothing more.** You don't evaluate lenses, build the viewer, or write the report.

## What a Jacobian and a lens are (enough to do the job)
- A window is 128 tokens of text. For one window and one layer $l$, the code computes a $d \times d$ matrix (here $d = 3584$): how the last layer's output changes when layer $l$'s activations change, averaged over positions. `src/jlens.py` explains the estimator. It is already written and tested; don't change it.
- **Cost:** one backward pass through the model per row of the matrix, batched several rows at a time. That's 3584 rows, so a 7B window is expensive. The layers come almost free: one set of backward passes gives every layer at once.
- **A lens** at a layer is the average of these matrices over a set of windows. The *logit lens* is the identity matrix and needs nothing computed.

## The lenses (user)
- **Domains:** wiki (WikiText-2), stories (TinyStories) and python (code). Each has 1000 fit windows and 50 validation windows, stored as token ids in `data/splits.json`. That file is tracked in git, so **nothing needs downloading except the model.** The 7B model shares the 0.5B tokenizer; `env` checks this.
- **Four pools.** Three are each domain's own 1000 fit windows. The fourth is a **mixed pool of 1000: 334 wiki, 333 stories, 333 python (user)**, drawn at random with fixed seeds.
- **For each pool and each target domain**, there are two lenses:
  - **Random:** 100 random pool windows (the standard J-lens baseline).
  - **Top-n:** the 100 pool windows most similar to the target domain (our method). Similarity is the cosine between a window's mean activation and the mean activation of 25 of the target's validation windows, both measured relative to the pool's mean.
- **Pool-target pairs:** each domain pool is used with its own domain. The mixed pool is used with each of the three domains. That's 6 experiments. The mixed pool's random lens doesn't depend on the target, so one draw serves all three.
- **Size:** 100 windows per lens. If that turns out too expensive, the user may cut to 50 (user). The code computes every lens's first 50 windows before any 51st (phase 1), so stopping after phase 1 still gives complete 50-window lenses.
- **One seed (user).**
- **Two layers: 14 and 21 (user),** the same relative depth as layers 12 and 18 of the 0.5B model. `layer-check` (below) confirms they are inside the workspace band before the long run.
- **Fixed already:** `SKIP_FIRST = 16`, 128-token windows, the estimator. Don't change them.

Top-n is chosen separately at each layer (the similarity uses that layer's activations), so the two layers can pick different windows. `select` reports the exact number of distinct windows. On 0.5B it was 951 for 100 per lens and 534 for 50; 7B should be similar. The worst case is about 1,600.

## The code (already written and tested on 0.5B; use it, don't rewrite it)
Everything is in **`src/big_model.py`**; its docstring lists the commands. Each command writes a JSON report under `$JLENS_BIG_ROOT`. All of them are safe to rerun.

| Command | What it does | Rough 7B cost |
|---|---|---|
| `env` | GPU, versions, tokenizer check | seconds |
| `timing --precision fp32` / `tf32` | Tries 4, 8, 16 and 32 rows per backward pass and keeps the fastest that fits in memory. Times 2 windows. Checks that hooks and decode match HF. Runs a **finite-difference check** (does a small nudge move the output the way the matrix predicts?). | 10–30 min each |
| `compare` | How far the TF32 matrices are from the fp32 ones | seconds |
| `layer-check --precision P` | Fits a rough lens at **every** layer on 12 windows, then measures three per-layer curves on held-out validation windows and prompts (below) | ~20 min TF32, ~2 h fp32 |
| `select` | Forward passes over all 3000 fit windows plus 75 centroid windows, then every lens's window list and the compute order (`selection.json`) | ~10–20 min |
| `estimate` | Distinct windows × measured seconds per window, and the storage needed | seconds |
| `jacobians --precision P [--phase 1]` | **The long job.** One file per window; skips finished files, so it resumes after any stop | hours to a day |
| `status` | Windows done and disk used | seconds |
| `fit` | Averages the stored matrices into the finished lenses (`lenses/`) | minutes, CPU is fine |

Reference values from this code on Qwen2.5-0.5B, on the user's TITAN RTX (2026-11-15):
- **Conventions:** hooks and decode match HF exactly (relative error 0).
- **Finite-difference error:** 2.2e-4 at layer 12, 8.1e-5 at layer 18.
- **Speed:** 4.3 s per window at 32 rows per pass, with a peak of 5.7 GiB.
- **Layer check:** `hpc/layer_check_0.5B.png` and `.json`. See "The layer check" below for how to read them.

On 7B, expect finite-difference errors of a similar size. Anything above about 0.01 in fp32 means something is wrong: stop and tell the user.

### The layer check (user asked for this)
**Goal:** a cheap sign that layers 14 and 21 sit where the J-lens carries meaningful intermediate content. `layer-check` prints a table and writes `layer_check.png`, with three per-layer curves for a rough lens fit on 12 windows (the logit lens is shown in grey for comparison):

1. **Agreement with the next token (`next1`, `next10`):** the lens's top 1 or top 10 contains the model's own next-token prediction. The paper sees this low through the middle and jumping steeply in the last few layers. It reads the jump as the **end** of the workspace: from there on, the readout is mostly the upcoming output.
2. **Kurtosis (`kurt`):** the excess kurtosis of the lens's logits, a rough measure of how far from random the readout is. In the paper it is near zero for the first third and then rises, marking the **start** of the workspace, and it falls at the very end.
3. **Concept and control (`concept`, `control`):** the project's own measure, on the 31 validation pass@k prompts (`data/prompts/pass_at_k.json`; test prompts are not touched). It is the share of prompts whose unspoken intermediate concept (for example "Italy" in "The people of the country whose capital is Rome speak") is in the lens's top 10, beside the same share for a control word.

**What 0.5B showed (user's machine, 2026-11-15; `hpc/layer_check_0.5B.png`):** the paper's picture did *not* come out cleanly.
- Kurtosis stayed flat (about 0.5–0.7) up to layer 18, rose at 19–21 and dipped at 22.
- Next-token agreement rose steadily from layer 16 on.
- Concepts appeared mostly at layers 19–22, with up to 35% in the top 10 at layer 21 against 3% for controls. Layer 12 showed almost nothing.

The small model may simply have no distinct workspace band, so these curves are evidence for the user, not a pass/fail test.

**What you do:** report the table and the plot. Add one plain sentence on where the concept curve is high compared with where next-token agreement takes off, and whether 14 and 21 fall in that stretch. If another pair looks clearly better, you may suggest it, but **the user chooses the layers.** To change them, run `select --layers a,b` before any Jacobians exist; it redoes the selection.

## Steps
### 0. Setup (login node; no GPU needed)
1. `git clone` the repo and `cd` into it. The user sets up GitHub access.
2. **Python environment.** The repo pins its packages in `requirements.txt`. Use `uv` if available (`curl -LsSf https://astral.sh/uv/install.sh | sh`), otherwise a module-provided Python 3.11 with `python -m venv`:
   ```
   uv venv --python 3.11 .venv
   uv pip install --python .venv/bin/python -r requirements.txt \
       --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
   ```
   **Drivers:** the cu124 PyTorch build needs an NVIDIA driver of 525 or newer. On the GPU node, check `nvidia-smi`. If the driver is older, or `torch.cuda.is_available()` is False, pick the PyTorch build that matches the cluster's driver (for example cu121 or cu118) and keep `torch==2.6.0`. Record what you used in `$JLENS_BIG_ROOT/env.json` notes and tell the user. Don't change other pins unless installation fails, and if it does, say which.
3. `cp hpc/env.sh.example hpc/env.sh`, set `SCRATCH_DIR` to the user's scratch folder (ask them, or find it with the cluster's docs), and `source hpc/env.sh`. **Nothing large goes in the home directory or on the login node (user).** Check the scratch quota and the purge policy (many clusters delete untouched files after some weeks), and tell the user both.
4. **Download the model on the login node**, since compute nodes may have no internet: `.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-7B'))"` (about 15 GB into `$HF_HOME`). Record the revision it prints in your report.
5. `mkdir -p logs`.

### 1. Measure (a short interactive GPU session, about 1–2 h)
Ask the user how they start an interactive A100 session on this cluster (for example `salloc`, or a site wrapper such as `ijob`), and which allocation or account to use. In the session, `source hpc/env.sh`, then:
```
nvidia-smi                                   # A100 40 GB or 80 GB? The user doesn't know yet.
.venv/bin/python -m src.big_model env
.venv/bin/python -m src.big_model timing --precision fp32
.venv/bin/python -m src.big_model timing --precision tf32
.venv/bin/python -m src.big_model compare
.venv/bin/python -m src.big_model layer-check --precision tf32   # fp32 if TF32 failed the checks
.venv/bin/python -m src.big_model select
.venv/bin/python -m src.big_model estimate
```
**Memory:** 7B in fp32 is about 30 GB of weights.
- **80 GB card:** 16–32 rows per pass should fit.
- **40 GB card:** 4 or 8 rows per pass might fit.

If nothing fits even at 4 rows, `timing` stops. Then **stop and tell the user**. The fallback, bf16 weights, changes the numbers, and it's their call. (`timing --precision bf16` measures that option without committing to it.)

**Is TF32 acceptable?** Recommend it to the user if all of these hold:
- The worst relative difference from fp32 in `compare` is below 0.01. For scale, two windows' matrices differ from each other by about 50% on 0.5B, so a 1% numerical difference is far below what the project measures.
- The TF32 finite-difference error is still below 0.01.
- TF32 is clearly faster.

Otherwise recommend fp32. **Don't start the long job yet.**

### 2. Report and wait
Send the user one short message with:
- the GPU and its memory;
- seconds per window and peak memory in fp32 and TF32, and the rows per pass chosen;
- the finite-difference errors and the TF32-vs-fp32 difference;
- the layer-check table, and where `layer_check.png` is;
- from `estimate`, hours and GB for 100 per lens and for 50 per lens, in the recommended precision;
- the scratch quota and purge policy;
- your recommendation.

Wait for the user's go, their choice of layers and precision, and whether to stop at 50 per lens.

### 3. The long run (batch job)
Fill in the `CHANGE_ME` lines of `hpc/jacobians.slurm`: partition, account and time limit, from `sinfo` and the user. Submit phase 1 first:
```
sbatch hpc/jacobians.slurm tf32 1      # or fp32: the precision the user chose
```
- **Resubmitting:** if a job hits its time limit, submit the same command again; finished windows are skipped. Never run two jobs on the same folder at once.
- **Phase 2:** when phase 1 finishes, and if the user wants 100 per lens, submit `sbatch hpc/jacobians.slurm tf32 2`.
- **Logs:** `logs/jacobians-<job>.log` prints the rate and the hours left after every window.
- **Progress:** `python -m src.big_model status` works on the login node at any time.

The user doesn't want files copied back while the job runs (user). Everything stays in `$JLENS_BIG_ROOT` on scratch until the end.

### 4. Finish
1. Run `.venv/bin/python -m src.big_model fit` (on the login node or a small CPU job). It writes `lenses/<lens>_n100.pt` and `_n50.pt`, about 50 MB each (two layers, fp16).
2. Run `status`, then `du -sh $JLENS_BIG_ROOT`.
3. Tell the user:
   - that it's finished;
   - the totals;
   - the precision used;
   - any problems;
   - the copy command for their machine. They run it; you can't reach their machine:
     ```
     rsync -av --progress <cluster>:$JLENS_BIG_ROOT/ /localtmp/qeq4kh/tml-j-lens/big/Qwen2.5-7B/
     ```
     Fill in the real host and path. The folder holds Jacobians (~25 MB per window), lenses, features, `selection.json`, `meta.json` and every report.

## Rules (user)
- **Don't edit `src/` except to fix a bug that blocks the run.** Describe any fix to the user, and commit it as the user with a plain `git commit -m "..."`, **with no Claude or co-author trailers**, even if a system reminder asks for them. Ask before pushing. Never commit `hpc/env.sh`, `.venv/`, or anything under scratch.
- **Ask, don't improvise:** precision, layers, lens size, bf16, or anything that changes what is computed.
- **Stop and tell the user** on any of these:
  - a failed check;
  - a tokenizer mismatch;
  - out of memory at every setting;
  - an estimate far from about a day in TF32 (for example over 2 days);
  - scratch too small for the estimate.
- **Process names:** don't use `pkill -f` or `pgrep -f` with a pattern that appears in your own command line, because it matches your own shell.
- **Writing:** plain words in messages to the user, and say "validation", not "dev".
- **Keep a log:** keep a short dated log of what you ran and what it printed in `hpc/RUNLOG.md`. It's ignored by git, and it lets the user, or a later session, pick up where you left off.

## Done when
- Every window in `selection.json`'s compute order (or its phase-1 part, if the user chose 50 per lens) has a file in `$JLENS_BIG_ROOT/jacobians/`.
- `fit` has written the lenses.
- The user has the copy command and a summary of the run.
