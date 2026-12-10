#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=nt_tinynas_u_kr
#SBATCH --output=logs/nt_tinynas_u_kr-%j.out
# U-Net TinyNAS rerun with train_klein.py's optimiser recipe (which closed the stills gap to klein_m for single nets,
# runs/nt_klein_recipe): lr 2e-3 OneCycleLR (pct_start 0.05), Adam betas (0.5,0.99), bs 64, fp32, no grad clipping.
# Same feasible space, latency model, loss (incl. in-place distillation) and 15% val split as nt_tinynas_u.sbatch;
# 40k steps (each trains largest + smallest + 2 random sub-networks). New names: runs/nt_sn_u_kr/.
#   Submit from nt_tinynas/:  sbatch nt_tinynas_u_kr.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
RUN=${RUN:-nt_sn_u_kr}; STEPS=${STEPS:-40000}; SPACE=${SPACE:-runs/nt_space_u}; LAT=${LAT:-latency_model_u.json}
BUDGET=${BUDGET_MS:-50}; SLACK=${SLACK:-0.2}; KEEP=${KEEP:-20000,$STEPS}; EVAL=${EVAL:-2000}
RECIPE="--lr 2e-3 --sched onecycle --pct_start 0.05 --betas 0.5,0.99 --bs 64 --amp 0 --clip 0"
[ -f $SPACE/feasible_space.json ] || { echo "missing $SPACE/feasible_space.json"; exit 1; }
$PY -m tinynas_u.train_supernet --feasible $SPACE/feasible_space.json --out runs/$RUN --steps $STEPS --keep_at $KEEP \
    --eval_every $EVAL $RECIPE
S=$(printf "%06d" $STEPS)
[ -f runs/$RUN/search_step$S/final_candidates.json ] || \
  $PY -m tinynas_u.search --ckpt runs/$RUN/supernet_step$S.pt --out runs/$RUN/search_step$S --latency_model $LAT \
      --budget_ms $BUDGET --slack $SLACK --n_eval 300 --verify_top 15 --final_k 6
$PY -m tinynas_u.export --ckpt runs/$RUN/supernet_step$S.pt --candidates runs/$RUN/search_step$S/final_candidates.json \
    --latency_model $LAT --out runs/$RUN/export
echo NT_TINYNAS_U_KR_DONE
