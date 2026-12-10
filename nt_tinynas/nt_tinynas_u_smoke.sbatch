#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --job-name=nt_tinynas_u_smoke
#SBATCH --output=logs/nt_tinynas_u_smoke-%j.out
# Smoke test for tinynas_u: fit the latency model, build the feasible space, then 300 training steps
# (builds the video-pair cache, measures s/step and GPU memory with the full U-Net loss).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
nvidia-smi --query-gpu=name --format=csv,noheader || true
$PY -m tinynas_u.latency fit --lut latency_lut_compiled.json --roofline nt_roofline_pi.json --out latency_model_u.json
$PY -m tinynas_u.space --latency_model latency_model_u.json --budget_ms 50 --slack 0.2 --out runs/nt_space_u
$PY -m tinynas_u.train_supernet --feasible runs/nt_space_u/feasible_space.json --out runs/nt_sn_u_smoke --steps 60000     --max_steps_this_run 300 --log_every 50 --eval_every 1000000 --resume 0
echo NT_TINYNAS_U_SMOKE_DONE
