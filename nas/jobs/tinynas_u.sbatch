#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=tinynas_u
#SBATCH --output=logs/tinynas_u-%j.out
# TinyNAS over chain-style AND U-Net-style students (package tinynas_u), trained with the U-Net students' loss
# (L1 + LPIPS + PatchGAN + noise stability + flow temporal loss, + in-place distillation).
#   1. latency model fitted to latencies already measured on the Pi (latency_lut_compiled.json, roofline_pi.json)
#   2. feasible space: estimated latency <= 50 ms * (1 + 20% slack)
#   3. supernet training (100k steps, ~0.09 s/step on an L40S), checkpoints kept at 30k / 60k / 100k
#   4. search on the final checkpoint -> search/final_candidates.json (best overall + best of each style)
#   5. export the final candidates as ONNX for profiling on the Pi (the profiled latency decides)
# Requeue-safe: training resumes from runs/$RUN/supernet.pt; a finished search is skipped.
#   Submit from nas/:  mkdir -p logs && sbatch jobs/tinynas_u.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"      # run from nas/
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
RUN=${RUN:-sn_u}; STEPS=${STEPS:-100000}; SPACE=${SPACE:-runs/space_u}; LAT=${LAT:-latency_model_u.json}
BUDGET=${BUDGET_MS:-50}; SLACK=${SLACK:-0.2}
[ -f $LAT ] || $PY -m tinynas_u.latency fit --lut latency_lut_compiled.json --roofline roofline_pi.json --out $LAT
[ -f $SPACE/feasible_space.json ] || $PY -m tinynas_u.space --latency_model $LAT --budget_ms $BUDGET --slack $SLACK --out $SPACE
$PY -m tinynas_u.train_supernet --feasible $SPACE/feasible_space.json --out runs/$RUN --steps $STEPS --keep_at 30000,60000,$STEPS
S=$(printf "%06d" $STEPS)
[ -f runs/$RUN/search_step$S/final_candidates.json ] || \
  $PY -m tinynas_u.search --ckpt runs/$RUN/supernet_step$S.pt --out runs/$RUN/search_step$S --latency_model $LAT \
      --budget_ms $BUDGET --slack $SLACK --n_eval 300 --verify_top 15 --final_k 6
$PY -m tinynas_u.export --ckpt runs/$RUN/supernet_step$S.pt --candidates runs/$RUN/search_step$S/final_candidates.json \
    --latency_model $LAT --out runs/$RUN/export
echo NT_TINYNAS_U_DONE
