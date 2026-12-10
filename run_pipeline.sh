#!/bin/bash
# Raspberry PaInter: push-the-button pipeline, from a text prompt to a style-transfer student on a Mac or a Raspberry Pi.
#
#   ./run_pipeline.sh demo   --target mac|pi [--style vangogh|field|noir|thermal|synthwave] [--pi user@host]
#        Run a bundled TinyNAS student (models/). No GPU, no training. The quickest check that everything works.
#
#   ./run_pipeline.sh train  --tag nt_mystyle --prompt "Repaint this photo as ..." [--label "My style"]
#                            [--recipe quick|full] [--tinynas] [--wait]                    (on the Slurm cluster)
#        prompt -> FLUX.2 klein teacher data -> U-Net students s/m -> held-out metrics -> ONNX in ckpt/.
#        --tinynas also runs the hardware-aware TinyNAS U-Net search for this style (exports to nt_tinynas/runs/).
#
#   ./run_pipeline.sh status --tag nt_mystyle                                                (on the cluster)
#
#   ./run_pipeline.sh deploy --target mac|pi (--tag nt_mystyle [--size m] | --model path.onnx)
#                            [--from user@cluster:/path/to/raspberry-painter] [--pi user@host] [--ort]
#        Mac: copies the ONNX student into nt_mac_app/ckpt/ and opens the webcam viewer.
#        Pi : copies the student and the compiler to the Pi, compiles it (checked against ONNX Runtime and timed),
#             builds the LED binary and streams the webcam through it onto the 64x64 panel. --ort runs ONNX Runtime instead.
#
#   ./run_pipeline.sh display --pi user@host [--model extra.onnx]                            (from your laptop)
#        Starts the LED display server on the Pi: webcam -> any student in models/ -> panel, with a web page
#        (http://<pi>:8080) to switch style/model and tune brightness, contrast, saturation, gamma, zoom, ...
#
#   ./run_pipeline.sh data   [--link /path/to/existing/data]                                 (on the cluster, once)
#        Builds the input image and video pools (data/) from public datasets, or links an existing data/ folder.
#
# Environment: SBATCH_ARGS (e.g. "--account=X --partition=Y"), PY_ENV (GPU venv for the cluster jobs, default .venv),
# HF_HOME (FLUX.2 klein cache), PI_PY (Python on the Pi, default ~/ledenv/bin/python from pi/setup_pi.sh), PI_DIR (default raspberry-painter).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD

die() { echo "error: $*" >&2; exit 1; }
cmd=${1:-}; [ -n "$cmd" ] && shift || { sed -n '2,31p' "$0"; exit 1; }
case $cmd in -h|--help|help) sed -n '2,31p' "$0"; exit 0 ;; esac
TAG="" PROMPT="" LABEL="" RECIPE=quick TINYNAS=0 WAIT=0 TARGET="" STYLE=vangogh PI="${PI:-}" FROM="" MODEL="" SIZE=m ORT=0 LINK=""
while [ $# -gt 0 ]; do
  case $1 in
    --tag) TAG=$2; shift ;;          --prompt) PROMPT=$2; shift ;;   --label) LABEL=$2; shift ;;
    --recipe) RECIPE=$2; shift ;;    --tinynas) TINYNAS=1 ;;         --wait) WAIT=1 ;;
    --target) TARGET=$2; shift ;;    --style) STYLE=$2; shift ;;     --pi) PI=$2; shift ;;
    --from) FROM=$2; shift ;;        --model) MODEL=$2; shift ;;     --size) SIZE=$2; shift ;;
    --ort) ORT=1 ;;                  --link) LINK=$2; shift ;;
    -h|--help) sed -n '2,31p' "$0"; exit 0 ;;
    *) die "unknown option $1 (see ./run_pipeline.sh --help)" ;;
  esac; shift
done
SB="sbatch --parsable ${SBATCH_ARGS:-}"
PI_PY=${PI_PY:-'$HOME/ledenv/bin/python'}; PI_DIR=${PI_DIR:-raspberry-painter}   # PI_PY is expanded on the Pi

check_inputs() {   # the shared input pools every style is built from (see ./run_pipeline.sh data)
  local miss=0
  for f in data/train.npz data/test.npz data/video/train.npy data/video/test.npy data/video/train_flow.npz data/video/test_flow.npz; do
    [ -e "$f" ] || { echo "missing input $f"; miss=1; }
  done
  if [ "$RECIPE" = full ]; then for f in data/big.npz data/video/train2.npy data/video/train2_flow.npz; do
    [ -e "$f" ] || { echo "missing input $f (full recipe)"; miss=1; }; done; fi
  [ $miss = 0 ] || die "build the inputs first: ./run_pipeline.sh data   (or --link an existing data/ folder)"
}

wait_jobs() {      # block until the given Slurm jobs have left the queue; fail if one did not complete
  echo "waiting for jobs $* (Ctrl+C stops waiting, not the jobs)"
  while squeue -h -j "$(IFS=,; echo "$*")" 2>/dev/null | grep -q .; do sleep 60; done
  local bad; bad=$(sacct -n -X -j "$(IFS=,; echo "$*")" -o JobID,State | grep -v -E "COMPLETED" || true)
  [ -z "$bad" ] || { echo "$bad"; die "a job did not complete; see logs/ and out/task_*.log"; }
}

ssh_pi() { [ -n "$PI" ] || die "--pi user@host is required for --target pi"; ssh "$PI" "$@"; }

deploy_mac() {     # $1 = onnx path
  local name; name=$(basename "$1" .onnx)
  case $name in nt_*|field_*|cartoon_*|klein_*|lego_*) ;; *) name=nt_$name ;; esac   # the viewer lists these prefixes
  mkdir -p nt_mac_app/ckpt && cp "$1" "nt_mac_app/ckpt/$name.onnx"
  echo "starting the Mac viewer with $name (first run installs its venv, about a minute)"
  exec ./nt_mac_app/run_mac.sh --student "$name"
}

deploy_pi() {      # $1 = onnx path
  local name; name=$(basename "$1" .onnx)
  echo "== copying the compiler, the Pi scripts and $name to $PI:$PI_DIR"
  ssh_pi "mkdir -p $PI_DIR/models"
  rsync -a --exclude __pycache__ --exclude 'build*/' nt_compiler pi "$PI:$PI_DIR/"
  rsync -a "$1" "$PI:$PI_DIR/models/$name.onnx"
  if [ "$ORT" = 1 ]; then
    echo "== ONNX Runtime on the Pi: webcam -> LED panel (Ctrl+C to stop)"
    exec ssh -t "$PI" "cd $PI_DIR && sudo \$(command -v $PI_PY) pi/nt_pi_camera.py --model models/$name.onnx"
  fi
  echo "== compiling for the Pi, checking against ONNX Runtime and timing (3 threads)"
  ssh_pi "cd $PI_DIR/nt_compiler && taskset -c 0-2 $PI_PY -m nt_onnx2pi run ../models/$name.onnx -o build/$name --bench 100 --threads 3"
  echo "== building the LED binary (needs ~/rpi-rgb-led-matrix, see pi/setup_pi.sh)"
  ssh_pi "cd $PI_DIR/nt_compiler/build/$name && make -s led"
  echo "== webcam -> compiled student -> 64x64 LED panel (Ctrl+C to stop)"
  exec ssh -t "$PI" "ffmpeg -loglevel error -f v4l2 -input_format mjpeg -video_size 640x480 -i /dev/video0 -f rawvideo -pix_fmt rgb24 - \
       | sudo taskset -c 0-2 $PI_DIR/nt_compiler/build/$name/model_led --camera 640x480 --matrix --threads 3"
}

case $cmd in
  demo)
    [ -n "$TARGET" ] || die "--target mac|pi"
    m=models/nt_${STYLE}_tinynas_u.onnx; [ -f "$m" ] || die "no bundled model $m (see models/README.md)"
    if [ "$TARGET" = mac ]; then deploy_mac "$m"; else deploy_pi "$m"; fi ;;

  display)
    [ -n "$PI" ] || die "--pi user@host"
    ssh "$PI" "mkdir -p $PI_DIR/models"
    rsync -a --exclude __pycache__ --exclude 'nt_display_settings.json' --exclude snapshots pi "$PI:$PI_DIR/"
    rsync -a models/*.onnx ${MODEL:+"$MODEL"} "$PI:$PI_DIR/models/"
    # [n]t_... keeps pkill from matching this ssh command itself; PYBIN is resolved as the user, before sudo
    ssh -n "$PI" "sudo pkill -f 'python[^ ]* [^ ]*[n]t_display_server.py' || true; sleep 1; cd $PI_DIR && PYBIN=$PI_PY && \
      sudo -b sh -c \"exec setsid \$PYBIN pi/nt_display/nt_display_server.py --pwm-bits 8 --refresh-hz 200 > display.log 2>&1 < /dev/null\" \
      > /dev/null 2>&1 < /dev/null"
    sleep 8; ssh "$PI" "tail -2 $PI_DIR/display.log"
    host=${PI#*@}; echo "open http://$host:8080 (stop it with: ssh $PI \"sudo pkill -f [n]t_display_server.py\")" ;;

  data)
    mkdir -p data/video logs
    if [ -n "$LINK" ]; then
      [ -d "$LINK" ] || die "$LINK is not a folder"; [ -e data/train.npz ] && die "data/ already has files; not linking"
      rmdir data/video data 2>/dev/null || true; ln -s "$LINK" data; echo "data -> $LINK"; exit 0
    fi
    J=$($SB -J rp-data --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=06:00:00 --output=logs/rp-data-%j.out --wrap "set -e
      export PATH=${PY_ENV:-$ROOT/.venv}/bin:\$PATH HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
      [ -f data/faces.npy ] || python prep_data.py                  # CelebA-HQ faces + COCO people (Hugging Face datasets)
      [ -f data/train.npz ] || python gen_data.py                   # 128 px input crops: data/train.npz, data/test.npz
      [ -f data/big.npz ] || python prep_big.py                     # 24000 more stills (full recipe)
      [ -f data/video/train.npy ] || python prep_video.py           # HDTF + UCF101 clips: video/train.npy, video/test.npy
      [ -f data/video/train2.npy ] || python prep_video2.py         # CelebV-HQ + HDTF + HMDB51 clips (full recipe)
      for s in train test train2; do [ -f data/video/\${s}_flow.npz ] || EVERY=\$([ \$s = train2 ] && echo 4 || echo 1) python video_flow.py \$s; done")
    echo "submitted data job $J (logs/rp-data-$J.out). Respect the dataset licences: research use only, do not redistribute." ;;

  train)
    [ -n "$TAG" ] && [ -n "$PROMPT" ] || die "--tag and --prompt are required"
    check_inputs; mkdir -p logs ckpt out
    python3 nt_make_tasks.py --tag "$TAG" --prompt "$PROMPT" --label "$LABEL" --recipe "$RECIPE"
    nt=$(grep -c . "slurm/${TAG}_train.txt")
    A=$(TASKS=slurm/${TAG}_teach.txt $SB -J "${TAG}-teach" --array=0-3 slurm/nt_tasks.sbatch)
    B=$(TASKS=slurm/${TAG}_train.txt $SB -J "${TAG}-train" --array=0-$((nt - 1)) --dependency=afterok:$A slurm/nt_tasks.sbatch)
    C=$(TASKS=slurm/${TAG}_eval.txt  $SB -J "${TAG}-eval"  --array=0 --dependency=afterok:$B slurm/nt_tasks.sbatch)
    echo "teacher $A -> students $B -> eval/export $C"; JOBS="$A $B $C"
    if [ "$TINYNAS" = 1 ]; then
      D=$(cd nt_tinynas && mkdir -p logs && TINYNAS_TAG=$TAG RUN=nt_sn_u_$TAG SPACE=runs/nt_space_u_w LAT=latency_table_u_f43.json \
          $SB -J "${TAG}-tinynas" --dependency=afterok:$A nt_tinynas_u.sbatch)
      echo "TinyNAS U-Net search $D -> nt_tinynas/runs/nt_sn_u_$TAG/export/"; JOBS="$JOBS $D"
    fi
    echo "students will be ckpt/${TAG}_{s,m}.onnx; metrics out/video_metrics_${TAG}.json. Check with: ./run_pipeline.sh status --tag $TAG"
    [ "$WAIT" = 1 ] && { wait_jobs $JOBS; ./run_pipeline.sh status --tag "$TAG"; } ;;

  status)
    [ -n "$TAG" ] || die "--tag"
    for f in slurm/${TAG}_teach.txt slurm/${TAG}_train.txt slurm/${TAG}_eval.txt; do
      [ -f "$f" ] || die "no task files for $TAG (run train first)"
      n=$(grep -c . "$f"); d=0; while read -r _ o _; do [ -e "$o" ] && d=$((d + 1)); done < "$f"
      echo "$(basename "$f" .txt): $d / $n outputs done"
    done
    [ -f "out/video_metrics_${TAG}.json" ] && python3 -c "import json; print(json.dumps(json.load(open('out/video_metrics_${TAG}.json')), indent=1))" | head -30
    ls ckpt/${TAG}_*.onnx nt_tinynas/runs/nt_sn_u_${TAG}/export/*.onnx 2>/dev/null || true ;;

  deploy)
    [ -n "$TARGET" ] || die "--target mac|pi"
    if [ -z "$MODEL" ]; then
      [ -n "$TAG" ] || die "--tag (or --model path.onnx)"
      MODEL=ckpt/${TAG}_${SIZE}.onnx
      if [ -n "$FROM" ]; then mkdir -p ckpt; echo "fetching $MODEL from $FROM"; scp "$FROM/$MODEL" "$MODEL"; fi
    fi
    [ -f "$MODEL" ] || die "$MODEL not found (train it first, or fetch it with --from user@cluster:/path/to/repo)"
    if [ "$TARGET" = mac ]; then deploy_mac "$MODEL"; else deploy_pi "$MODEL"; fi ;;

  *) die "unknown command $cmd (demo | display | data | train | status | deploy)" ;;
esac
