#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=hand_eval
#SBATCH --output=nas/logs/hand_eval-%j.out
# Held-out evaluation (exp_metrics) of the hand.sbatch students + the original klein_s/m/l.  Submit from the pool root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
$PY nas/baselines/hand_eval.py
