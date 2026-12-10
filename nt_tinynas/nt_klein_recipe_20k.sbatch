#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --job-name=nt_klein_recipe_20k
#SBATCH --output=nt_tinynas/logs/nt_klein_recipe_20k-%j.out
# Picks of the train_klein-recipe U-Net supernet search at 20k steps (runs/nt_sn_u_kr/search_step020000), each trained
# on its own with the train_klein.py recipe (8k iters, lr 2e-3 OneCycle, bs 64, same losses; r96/r128 via --in_res),
# then held-out scores next to klein_m and the earlier nt_kr_* runs (Student m rerun etc.).
#   Submit from the pool root:  sbatch nt_tinynas/nt_klein_recipe_20k.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export WANDB_MODE=disabled
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}; EXTRA=${EXTRA:-}; PFX=${PFX:-nt_kr20k}
CFGS=${CFGS:-"w96_d2_k5_r96_l2_s1_p1 w96_d3_k5_r96_l2_s1_p1 w96_d4_k5_r128_l2_s1_p1 w48_d4_k5_r128_l2_s1_p1"}
L=nt_tinynas/runs/nt_klein_recipe; mkdir -p $L
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
pids=()
for c in $CFGS; do
  $PY nt_tinynas/nt_train_klein_u.py --name ${PFX}_$c --arch nt --size $c $EXTRA > $L/train_${PFX}_$c.log 2>&1 & pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
grep -h -E "NT_SCRIPT|FINAL|NT_EXPORTED|Error" $L/train_${PFX}_*.log || true
[ $fail = 0 ] || { echo "a training run failed"; exit 1; }
$PY nt_tinynas/nt_kr_eval.py ckpt/klein_m.onnx $L/nt_kr_unet_m.onnx $L/nt_kr_w128_d2_k5_r64_l2_s1_p1.onnx $L/${PFX}_*.onnx
mv $L/heldout_eval.json $L/heldout_eval_${PFX}.json
echo NT_KLEIN_RECIPE_20K_DONE
