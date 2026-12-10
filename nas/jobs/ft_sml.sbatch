#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --job-name=ft_sml
#SBATCH --output=logs/ft_sml-%j.out
# Fine-tuned TinyNAS s / m / l students for one style. pick_sml.py picks the best-LPIPS architecture under
# 12 / 25 / 50 ms (est. compiled Pi 4 latency) from the style's search; each is fine-tuned on its own from the
# BN-recalibrated supernet weights (tinynas_u.finetune: 20k steps, lr 5e-5 cosine, same recipe as the Van Gogh
# finalist), the 3 in parallel on one GPU. Requeue-safe. Outputs: $RUN/ft_sml/<NAME>_tinynas_{s,m,l}.onnx + metrics.
#   Submit from nas/:  TINYNAS_TAG=field NAME=field sbatch jobs/ft_sml.sbatch
#                 Van Gogh:   TINYNAS_TAG=klein RUN=runs/sn_u NAME=vangogh sbatch jobs/ft_sml.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"      # run from nas/
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
TAG=${TINYNAS_TAG:?set TINYNAS_TAG}; export TINYNAS_TAG; NAME=${NAME:-$TAG}; RUN=${RUN:-runs/sn_u_$TAG}
OUT=$RUN/ft_sml; STEPS=${STEPS:-20000}; LR=${LR:-5e-5}; EVAL=${EVAL:-2000}
mkdir -p $OUT
$PY pick_sml.py $RUN/search_step100000/pareto.csv | tee $OUT/picks.txt
pids=(); sizes=()
while read -r size cfg ms lp; do
  $PY -m tinynas_u.finetune --ckpt $RUN/supernet_step100000.pt --cfg $cfg --out $OUT/$size --steps $STEPS --lr $LR \
      --eval_every $EVAL --latency_model latency_model_u.json > $OUT/train_$size.log 2>&1 &
  pids+=($!); sizes+=($size)
done < $OUT/picks.txt
fail=0
for i in "${!pids[@]}"; do wait ${pids[$i]} || { echo "FAILED: ${sizes[$i]} (see $OUT/train_${sizes[$i]}.log)"; fail=1; }; done
while read -r size cfg ms lp; do
  m=$(ls $OUT/$size/*/tinynas_u_ft_*.onnx 2>/dev/null | head -1)
  [ -n "$m" ] && cp "$m" $OUT/.tmp_$size.onnx && mv $OUT/.tmp_$size.onnx $OUT/${NAME}_tinynas_$size.onnx
done < $OUT/picks.txt
grep -h FT_RESULT $OUT/train_*.log | cut -c1-400 || true
ls -la $OUT/*.onnx || true
[ $fail = 0 ] && echo NT_FT_SML_DONE
exit $fail
