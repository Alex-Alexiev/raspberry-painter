#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-6
#SBATCH --job-name=nt_hand
#SBATCH --output=nt_tinynas/logs/nt_hand-%A_%a.out
# Hand-designed Van Gogh students trained with one recipe: Johnson-style CNNs (tinynas/baselines.py) and U-Nets (models.Student),
# all with klein_s/m/l's settings (8000 iters, bs 64, L1 + LPIPS + 0.1 GAN + 0.5 stability + 2.0 flow temporal, video + stills).
#   Submit from the pool root:  sbatch nt_tinynas/nt_johnson/nt_hand.sbatch   -> ckpt/nt_{johnson_*,unet_*}_klein.{pt,onnx}
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
export TAG=klein WANDB_MODE=disabled
ARCH=(johnson_w16_d2 johnson_w32_d3 johnson_w64_d5 johnson_ds_w32_d3 unet unet unet)
SIZE=(m m m m s m l)
NAME=(nt_johnson_w16_d2_klein nt_johnson_w32_d3_klein nt_johnson_w64_d5_klein nt_johnson_ds_w32_d3_klein nt_unet_s_klein nt_unet_m_klein nt_unet_l_klein)
i=${SLURM_ARRAY_TASK_ID}
nvidia-smi --query-gpu=name --format=csv,noheader || true
$PY nt_tinynas/nt_johnson/nt_train_klein.py --arch ${ARCH[$i]} --size ${SIZE[$i]} --name ${NAME[$i]} \
    --iters 8000 --bs 64 --gan 0.1 --temp 2.0 --stab 0.5 --every 4 --video 1 --stills 1
echo NT_HAND_TRAIN_DONE ${NAME[$i]}
