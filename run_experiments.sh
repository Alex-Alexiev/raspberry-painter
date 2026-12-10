#!/bin/bash
# Raspberry PaInter: push-the-button experiments. Results go to results/.
#
#   ./run_experiments.sh pi --pi user@host          (from your laptop; Pi set up with pi/setup_pi.sh)
#       Compiler experiments on the Raspberry Pi 4 for every ONNX student in models/ (plus any --model extra.onnx):
#       1. nt_onnx2pi vs ONNX Runtime: output check (max |diff|) and median latency, 3 threads  -> results/pi/compiler_vs_ort.txt
#       2. Winograd off / F(2x2,3x3) / F(4x4,3x3) with per-layer profiles                         -> results/pi/nt_wino_results.json
#       3. roofline (FLOPs, bytes, achieved GFLOP/s) + plot                                       -> results/pi/nt_roofline.{json,png}
#       4. hardware utilisation (multiplies actually executed / time vs FP32 peak)                -> results/pi/nt_actual_util.json
#
#   ./run_experiments.sh cluster [--tag klein]       (on the Slurm cluster, with the teacher data for --tag in data/)
#       Submits the training experiments:
#       1. TinyNAS U-Net search (supernet 100k steps, Winograd-aware latency table, 50 ms)  -> nt_tinynas/runs/nt_sn_u_<tag>
#       2. hand-designed baselines, one recipe: Johnson-style CNNs w16/w32/w64/DS + U-Net s/m/l, held-out eval
#                                                                                            -> nt_tinynas/runs/nt_hand_eval.json
#       3. DiT diffusion student + one-step regression ablations (MSE, L1+LPIPS)              -> nt_tinynas/runs/nt_dit/
#       (2 and 3 are the Van Gogh "klein" experiments of the report.)
#
#   ./run_experiments.sh figures                    (after the cluster jobs finish)
#       results/nt_why_unet.png: U-Net vs Johnson CNN vs DiT (LPIPS-VGG on video, flicker) against Pi latency.
#
# Environment: SBATCH_ARGS (e.g. "--account=X --partition=Y"), PY_ENV for cluster jobs, PI_PY / PI_DIR as in run_pipeline.sh.
set -euo pipefail
cd "$(dirname "$0")"
die() { echo "error: $*" >&2; exit 1; }
cmd=${1:-}; [ -n "$cmd" ] && shift || { sed -n '2,24p' "$0"; exit 1; }
case $cmd in -h|--help|help) sed -n '2,24p' "$0"; exit 0 ;; esac
PI="${PI:-}" TAG=klein EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in --pi) PI=$2; shift ;; --tag) TAG=$2; shift ;; --model) EXTRA+=("$2"); shift ;; *) die "unknown option $1" ;; esac; shift
done
SB="sbatch --parsable ${SBATCH_ARGS:-}"
PI_PY=${PI_PY:-'$HOME/ledenv/bin/python'}; PI_DIR=${PI_DIR:-raspberry-painter}   # PI_PY is expanded on the Pi

case $cmd in
  pi)
    [ -n "$PI" ] || die "--pi user@host"
    mkdir -p results/pi
    ssh "$PI" "mkdir -p $PI_DIR/models/exp"
    rsync -a --exclude __pycache__ --exclude 'build*/' nt_compiler "$PI:$PI_DIR/"
    rsync -a models/*.onnx ${EXTRA[@]+"${EXTRA[@]}"} "$PI:$PI_DIR/models/exp/"
    echo "== running on the Pi (about 10-20 min; keep the LED display stopped so the timings are clean)"
    ssh "$PI" "cd $PI_DIR/nt_compiler && set -e
      M=\$(ls ../models/exp/*.onnx); : > ../compiler_vs_ort.txt
      for m in \$M; do n=\$(basename \$m .onnx)
        echo \"\$n: \$(taskset -c 0-2 $PI_PY -m nt_onnx2pi run \$m -o build_exp/\$n --bench 200 --threads 3 2>&1 \
              | grep -E 'M MACs|PASS|FAIL|ONNX Runtime:' | tr '\n' ' ')\" | tee -a ../compiler_vs_ort.txt
      done
      taskset -c 0-2 $PI_PY nt_actual_util.py build_exp/* --out ../nt_actual_util.json
      taskset -c 0-2 $PI_PY nt_wino_bench.py --models \$M --out ../nt_wino
      taskset -c 0-2 $PI_PY nt_roofline.py --models \$M --threads 3 --out ../nt_roofline.json
      vcgencmd get_throttled || true"
    rsync -a "$PI:$PI_DIR/compiler_vs_ort.txt" "$PI:$PI_DIR/nt_actual_util.json" "$PI:$PI_DIR/nt_roofline.json" \
          "$PI:$PI_DIR/nt_wino/nt_wino_results.json" results/pi/
    python3 nt_compiler/nt_roofline_plot.py results/pi/nt_roofline.json --out results/pi/nt_roofline.png \
      || echo "(plotting needs matplotlib on this machine: pip install matplotlib)"
    echo "results in results/pi/" ;;

  cluster)
    mkdir -p logs nt_tinynas/logs
    for f in data/train_$TAG.0.npz data/test_$TAG.npz data/video/train_$TAG.0.npy data/video/test_$TAG.npy; do
      [ -e "$f" ] || die "missing $f: make the teacher data first (./run_pipeline.sh train ...)"; done
    A=$(cd nt_tinynas && TINYNAS_TAG=$TAG RUN=nt_sn_u_$TAG SPACE=runs/nt_space_u_w LAT=latency_table_u_f43.json \
        $SB -J "nt_tinynas_u_$TAG" nt_tinynas_u.sbatch)
    echo "1. TinyNAS U-Net search: job $A -> nt_tinynas/runs/nt_sn_u_$TAG"
    if [ "$TAG" = klein ]; then
      H=$($SB nt_tinynas/nt_johnson/nt_hand.sbatch); HE=$($SB --dependency=afterok:$H nt_tinynas/nt_johnson/nt_hand_eval.sbatch)
      echo "2. hand-designed baselines: jobs $H (train) -> $HE (eval)"
      D=$(DSIZE=s TAG=klein ITERS=60000 $SB nt_tinynas/nt_dit/nt_dit.sbatch)
      R1=$(OBJ=mse $SB nt_tinynas/nt_dit/nt_dit_reg.sbatch); R2=$(OBJ=l1lpips $SB nt_tinynas/nt_dit/nt_dit_reg.sbatch)
      echo "3. DiT: job $D (diffusion), $R1 / $R2 (regression ablations)"
    else
      echo "(experiments 2 and 3 are defined for the Van Gogh tag klein)"
    fi ;;

  figures)
    E=nt_tinynas/runs/nt_hand_eval.json; D=nt_tinynas/runs/nt_dit
    for f in $E $D/dit_s_klein_eval.json $D/dit_s_klein_reg_l1lpips_eval.json; do [ -f "$f" ] || die "missing $f (run ./run_experiments.sh cluster first)"; done
    mkdir -p results
    python3 nt_tinynas/nt_johnson/nt_hand_fig.py --eval $E --dit $D/dit_s_klein_eval.json --dit_reg $D/dit_s_klein_reg_l1lpips_eval.json \
      --out results/nt_why_unet.png ;;

  *) die "unknown command $cmd (pi | cluster | figures)" ;;
esac
