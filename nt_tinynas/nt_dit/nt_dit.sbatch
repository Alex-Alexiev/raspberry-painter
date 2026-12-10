#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=nt_dit
#SBATCH --output=nt_tinynas/logs/nt_dit-%j.out
# Pixel-space DiT diffusion student (rectified flow) on one prompt's teacher pairs; eval at 1/2/4/8 steps; ONNX export.
#   Submit from the pool root:  DSIZE=s TAG=klein ITERS=60000 sbatch nt_tinynas/nt_dit/nt_dit.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}; DSIZE=${DSIZE:-s}; TAG=${TAG:-klein}; ITERS=${ITERS:-60000}; NAME=${NAME:-dit_${DSIZE}_${TAG}}; EXTRA=${EXTRA:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
$PY nt_tinynas/nt_dit/train_dit.py --size $DSIZE --tag $TAG --iters $ITERS --name $NAME $EXTRA
