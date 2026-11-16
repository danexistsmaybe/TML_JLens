#!/bin/bash
# The long job: Jacobians of every selected window. Resumable, so if the time limit ends it,
# submit it again and it continues where it stopped.
#
#   sbatch hpc/jacobians.slurm tf32 1     # precision, phase (1 = first 50 of every lens, 2 = all)
#
# Fill in the CHANGE_ME lines from `sinfo` and the user's allocation before the first submit.
#SBATCH --job-name=jlens-7b
#SBATCH --partition=CHANGE_ME
#SBATCH --account=CHANGE_ME
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=CHANGE_ME
#SBATCH --output=logs/jacobians-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv/bin/python -m src.big_model jacobians --precision "${1:?precision}" --phase "${2:-2}"
.venv/bin/python -m src.big_model status
