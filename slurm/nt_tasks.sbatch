#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%A_%a.out
# Task-file runner (a portable version of slurm/aa_tasks.sbatch). Runs every line of $TASKS whose first field is this
# array index: "<index> <output> <command>". A task whose output already exists is skipped, so resubmitting is safe;
# a per-output lock stops two jobs from building the same file.
#   TASKS=slurm/nt_mystyle_teach.txt sbatch --array=0-3 slurm/nt_tasks.sbatch     (run_pipeline.sh does this for you)
# Environment: PY_ENV = a Python venv/conda env with requirements-gpu.txt (default: .venv in the repo),
#              HF_HOME = where the FLUX.2 klein weights (about 16 GB) are cached. Cluster options (account, partition,
#              GPU type) go on the sbatch command line or in SBATCH_ARGS for run_pipeline.sh.
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PY_ENV=${PY_ENV:-$PWD/.venv}
[ -d "$PY_ENV/bin" ] && export PATH=$PY_ENV/bin:$PATH
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
echo "GPU $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) on $(hostname); python $(command -v python)"
me=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p out/locks logs
while read -r _ out cmd; do
  [ -f "$out" ] && continue
  L=out/locks/$(basename "$out").lock
  if [ "$out" != none ]; then
    while ! mkdir "$L" 2>/dev/null; do
      own=$(cat "$L/owner" 2>/dev/null); st=$(squeue -h -j "$own" -o %T 2>/dev/null)
      if [ -z "$st" ] || [ "$st" != RUNNING ] || [ "$own" = "$me" ]; then rm -rf "$L"; continue; fi
      echo "WAIT $out (built by $own)"; sleep 60
    done
    echo "$me" > "$L/owner"
    [ -f "$out" ] && { rm -rf "$L"; continue; }
  fi
  echo "RUN $cmd"; eval "$cmd" >> "out/task_$(basename "$out").log" 2>&1; rc=$?
  [ "$out" != none ] && rm -rf "$L"
  [ $rc -ne 0 ] && { echo "FAILED $out rc=$rc (log: out/task_$(basename "$out").log)"; exit 1; }
done < <(grep "^${SLURM_ARRAY_TASK_ID:-0} " "$TASKS")
echo TASKS_DONE "${SLURM_ARRAY_TASK_ID:-0}"
