#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=nas
#SBATCH --output=logs/nas-%j.out
# Job 1: space -> supernet (100k steps, checkpoints kept at KEEP_AT) -> full search on every kept checkpoint
# -> export top 3 of the final search. Submit from nas/:  mkdir -p logs && sbatch jobs/tinynas.sbatch
# Env overrides: RUN, STEPS, KEEP_AT, EVAL_EVERY, TRAIN_PI_GMACS, SEARCH_PI_GMACS, BUDGET_MS, L2_KB, THREADS, LUT, PY.
# Requeue-safe: training resumes from runs/$RUN/supernet.pt; finished searches are skipped.
# Pinned to L40S: the dfot env's torch 2.3 + cu121 does not support B200 (sm_100), and timing transfers.
# Measured on L40S: 0.042 s/step, 1.3 GB GPU memory -> 100k steps ~ 71 min.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"      # run from nas/
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}      # torch, lpips, numpy, pillow, matplotlib, onnx, onnxruntime
if ! $PY -c "import onnx, onnxruntime" 2>/dev/null; then  # fallback: small venv on top of the env
  V=$PWD/.venv_onnx
  [ -x $V/bin/python ] || { $PY -m venv --system-site-packages $V && $V/bin/pip install -q onnx onnxruntime "numpy<2"; }
  PY=$V/bin/python
fi
RUN=${RUN:-sn_klein}; STEPS=${STEPS:-100000}; KEEP_AT=${KEEP_AT:-30000,60000,$STEPS}; EVAL_EVERY=${EVAL_EVERY:-2000}
COMMON="--budget_ms ${BUDGET_MS:-50} --l2_kb ${L2_KB:-512} --threads ${THREADS:-3} --lut ${LUT:-latency_lut.json}"
SPACE=runs/space_g${TRAIN_PI_GMACS:-4}

# 1. training space: deliberately wider than the pessimistic 2 GMAC/s, so the search can filter down later
$PY -m tinynas.space $COMMON --pi_gmacs ${TRAIN_PI_GMACS:-4} --out $SPACE
# 2. supernet
$PY -m tinynas.train_supernet --feasible $SPACE/feasible_space.json --out runs/$RUN --steps $STEPS --eval_every $EVAL_EVERY --keep_at $KEEP_AT
# 3. full search (val + test for every feasible config) on each kept checkpoint
for s in ${KEEP_AT//,/ }; do
  S=$(printf "%06d" $s)
  [ -f runs/$RUN/search_step$S/top3.json ] && continue
  $PY -m tinynas.search --ckpt runs/$RUN/supernet_step$S.pt --out runs/$RUN/search_step$S $COMMON --pi_gmacs ${SEARCH_PI_GMACS:-4}
done
# 4. export the top 3 of the final search
FINAL=runs/$RUN/search_step$(printf "%06d" $STEPS)
for k in 1 2 3; do $PY -m tinynas.export --ckpt runs/$RUN/supernet_step$(printf "%06d" $STEPS).pt --top3 $FINAL/top3.json --rank $k --out runs/$RUN/export; done
$PY -m tinynas.summarize --sn runs/$RUN
echo NT_TINYNAS_DONE
