#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=nt_hand_eval
#SBATCH --output=nt_tinynas/logs/nt_hand_eval-%j.out
# Held-out evaluation (aa_exp_metrics) of the nt_hand.sbatch students + the original klein_s/m/l.  Submit from the pool root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
$PY nt_tinynas/nt_johnson/nt_hand_eval.py
