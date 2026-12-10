#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=nt_ft_u
#SBATCH --output=logs/nt_ft_u-%j.out
# Fine-tune the top 3 configs of the U-Net TinyNAS search (runs/nt_sn_u, 100k) on their own, starting from the
# BN-recalibrated supernet weights: 20k steps, lr 5e-5 cosine, same loss minus distillation. 3 runs in parallel
# on one GPU. Requeue-safe (each run resumes from runs/$OUT/<cfg>/ft.pt).
#   From scratch:  SCRATCH=1 STEPS=100000 LR=2e-4 OUT=runs/nt_scratch_u sbatch --job-name=nt_scratch_u --time=06:00:00 nt_ft_u.sbatch
#   Submit from nt_tinynas/:  sbatch nt_ft_u.sbatch      (smoke: STEPS=40 EVAL=20 OUT=runs/nt_ft_u_smoke CFGS=w128_d2_k5_r64_l2_s1_p1)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
CKPT=${CKPT:-runs/nt_sn_u/supernet_step100000.pt}; OUT=${OUT:-runs/nt_ft_u}
STEPS=${STEPS:-20000}; LR=${LR:-5e-5}; EVAL=${EVAL:-2000}; SCRATCH=${SCRATCH:-0}
CFGS=${CFGS:-"w128_d2_k5_r96_l2_s1_p1 w128_d2_k5_r64_l2_s1_p1 w128_d2_k5_r96_l2_s1_p0"}
mkdir -p $OUT
pids=()
for c in $CFGS; do
  $PY -m tinynas_u.finetune --ckpt $CKPT --cfg $c --out $OUT --steps $STEPS --lr $LR --eval_every $EVAL --scratch $SCRATCH \
      --latency_model latency_model_u.json > $OUT/train_$c.log 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do wait ${pids[$i]} || { echo "FAILED: run $i (see $OUT/train_*.log)"; fail=1; }; done
grep -h FT_RESULT $OUT/train_*.log || true
[ $fail = 0 ] && echo NT_FT_U_DONE
exit $fail
