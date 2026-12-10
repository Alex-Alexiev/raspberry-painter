#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=dit_reg
#SBATCH --output=nas/logs/dit_reg-%j.out
# Ablation: the dit DiT trained as a one-step regressor (OBJ=mse | l1lpips), same everything else; eval + ONNX export.
#   Submit from the pool root:  OBJ=mse DSIZE=s TAG=klein ITERS=60000 sbatch nas/dit/dit_reg.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}; DSIZE=${DSIZE:-s}; TAG=${TAG:-klein}; ITERS=${ITERS:-60000}; OBJ=${OBJ:-mse}; NAME=${NAME:-dit_${DSIZE}_${TAG}_reg_${OBJ}}; EXTRA=${EXTRA:-}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
$PY nas/dit/train_dit_reg.py --objective $OBJ --size $DSIZE --tag $TAG --iters $ITERS --name $NAME $EXTRA
