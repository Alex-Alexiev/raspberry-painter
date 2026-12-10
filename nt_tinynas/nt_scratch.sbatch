#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=nt_scratch
#SBATCH --output=logs/nt_scratch-%j.out
# Job 2 (run after job 1): from-scratch baselines with the same losses and step budget, 5 processes sharing one GPU
# (each uses ~1-2 GB and leaves the GPU mostly idle on its own):
#   the top 3 configs of the final search + johnson_w32_d3 + johnson_ds_w32_d3 (hand-designed, input 64).
# Submit:  sbatch --dependency=afterok:<job1 id> nt_scratch.sbatch
# Requeue-safe: each model resumes from runs/nt_scratch/<arch>/model.pt; finished models are skipped.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
RUN=${RUN:-nt_sn_klein}; STEPS=${STEPS:-100000}
TOP3=runs/$RUN/search_step$(printf "%06d" $STEPS)/top3.json
ARCHS=$($PY -c "import json; print(' '.join(r['name'] for r in json.load(open('$TOP3'))['top3']))")
ARCHS="$ARCHS ${HAND:-johnson_w32_d3 johnson_ds_w32_d3}"
echo "from-scratch archs: $ARCHS"
mkdir -p runs/nt_scratch
export OMP_NUM_THREADS=1
pids=()
for a in $ARCHS; do
  $PY -m tinynas.train_single --arch $a --out runs/nt_scratch --steps $STEPS > runs/nt_scratch/train_$a.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
grep -h "^FINAL" runs/nt_scratch/train_*.log || true
$PY -m tinynas.summarize --sn runs/$RUN --scratch runs/nt_scratch --out runs/summary
[ $fail = 0 ] && echo NT_SCRATCH_DONE || { echo "some baseline failed: see runs/nt_scratch/train_*.log"; exit 1; }
