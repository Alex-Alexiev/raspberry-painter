#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=big_klein
#SBATCH --array=0-7
#SBATCH --output=nas/logs/big_klein-%A_%a.out
# Van Gogh teacher on data/big.npz (24k stills) -> nas/data/big_klein.<k>.npz. Submit from the pool root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
nvidia-smi --query-gpu=name --format=csv,noheader || true
$PY nas/dit/gen_big_klein.py --shard ${SHARD:-$SLURM_ARRAY_TASK_ID} ${EXTRA:-}
