#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=nt_tinynas_lut
#SBATCH --output=logs/nt_tinynas_lut-%j.out
# TinyNAS rerun with latencies measured on the Pi (nt_onnx2pi compiled backend, 3 threads, whole networks) instead
# of the 4 GMAC/s MAC model. Same pipeline as nt_tinynas.sbatch (space -> supernet -> search -> export), new names:
#   LUT  = latency_lut_compiled.json  (from nt_compiler/nt_pi_lut_compiled.py on the Pi)
#   runs/nt_space_lut/, runs/nt_sn_klein_lut/
# The L2 limit is lifted (L2_KB=1e9): it assumed int8 activations, the models run in float32, and the measured
# whole-network timings already include any cache effects.
# Requeue-safe: training resumes from runs/$RUN/supernet.pt; finished searches are skipped. If 6 h is not
# enough, resubmit the same script and it continues.
#   Submit from nt_tinynas/:  mkdir -p logs && sbatch nt_tinynas_lut.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
RUN=${RUN:-nt_sn_klein_lut}; STEPS=${STEPS:-100000}; KEEP_AT=${KEEP_AT:-30000,60000,$STEPS}; EVAL_EVERY=${EVAL_EVERY:-2000}
LUT=${LUT:-latency_lut_compiled.json}
[ -f "$LUT" ] || { echo "missing $LUT"; exit 1; }
COMMON="--budget_ms ${BUDGET_MS:-50} --l2_kb ${L2_KB:-1000000000} --threads ${THREADS:-3} --lut $LUT --pi_gmacs ${PI_GMACS:-15.8}"
SPACE=${SPACE:-runs/nt_space_lut}

$PY -m tinynas.space $COMMON --out $SPACE
$PY -m tinynas.train_supernet --feasible $SPACE/feasible_space.json --out runs/$RUN --steps $STEPS --eval_every $EVAL_EVERY --keep_at $KEEP_AT
for s in ${KEEP_AT//,/ }; do
  S=$(printf "%06d" $s)
  [ -f runs/$RUN/search_step$S/top3.json ] && continue
  $PY -m tinynas.search --ckpt runs/$RUN/supernet_step$S.pt --out runs/$RUN/search_step$S $COMMON
done
FINAL=runs/$RUN/search_step$(printf "%06d" $STEPS)
for k in 1 2 3; do $PY -m tinynas.export --ckpt runs/$RUN/supernet_step$(printf "%06d" $STEPS).pt --top3 $FINAL/top3.json --rank $k --out runs/$RUN/export; done
$PY -m tinynas.summarize --sn runs/$RUN --out runs/nt_summary_lut --lut $LUT
echo NT_TINYNAS_LUT_DONE
