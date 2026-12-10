#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --job-name=klein_recipe
#SBATCH --output=nas/logs/klein_recipe-%j.out
# Clean test: the same pipeline/train_klein.py recipe (unchanged, defaults: lr 2e-3 OneCycle, Adam betas (0.5,0.99), bs 64,
# 8k iters, GAN 0.1, flow temporal 2.0, stability 0.5, all train clips, 64x64 inputs) for three architectures, in parallel:
#   kr_unet_m                    models.Student("m")  (control: should land near ckpt/klein_m)
#   kr_w128_d3_k3_r64_l2_s1_p1   the same network built by tinynas_u (enc1 5x5 instead of 3x3)
#   kr_w128_d2_k5_r64_l2_s1_p1   the search's top-3 pick at 64 px input
# then held-out scores for all three + the saved klein_m.   Submit from the pool root:  sbatch nas/jobs/klein_recipe.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export WANDB_MODE=disabled
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}; EXTRA=${EXTRA:-}; PFX=${PFX:-kr}
L=nas/runs/klein_recipe; mkdir -p $L
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
pids=()
run() { n=$1; shift; $PY nas/train_klein_u.py --name $n "$@" $EXTRA > $L/train_$n.log 2>&1 & pids+=($!); }
run ${PFX}_unet_m --arch unet --size m
run ${PFX}_w128_d3_k3_r64_l2_s1_p1 --arch nt --size w128_d3_k3_r64_l2_s1_p1
run ${PFX}_w128_d2_k5_r64_l2_s1_p1 --arch nt --size w128_d2_k5_r64_l2_s1_p1
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
grep -h -E "FINAL|NT_EXPORTED|Error" $L/train_${PFX}_*.log || true
[ $fail = 0 ] || { echo "a training run failed"; exit 1; }
$PY nas/kr_eval.py ckpt/klein_m.onnx $L/${PFX}_*.onnx
echo NT_KLEIN_RECIPE_DONE
