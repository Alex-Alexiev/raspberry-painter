#!/bin/bash
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --job-name=latency_w
#SBATCH --output=logs/latency_w-%j.out
# Winograd-aware Pi latency for tinynas_u: compile every config of the default grid and of the big grid
# (jobs/tinynas_u_big.sbatch) with compiler, sum the per-layer latency model (latency_layers_coef.json), and rebuild
# the feasible spaces with it (same budgets / slack as the original pipelines). New files only:
#   latency_table_u_f43.json, latency_table_u_big_f43.json, runs/space_u_w/, runs/space_u_big_w/
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PY=${PY:-${PY_ENV:+$PY_ENV/bin/}python}
export OMP_NUM_THREADS=1
$PY -m tinynas_u.latency_table --coef latency_layers_coef.json --winograd f43 --out latency_table_u_f43.json
$PY -m tinynas_u.space --latency_model latency_table_u_f43.json --budget_ms 50 --slack 0.2 --out runs/space_u_w
export TINYNAS_U_GRID='{"width":[64,96,128,160,192,256],"depth":[1,2,3,4,5,6,7,8],"kernel":[3,5],"res":[64,96,128],"levels":[2],"skip":[1],"postrelu":[0,1]}'
$PY -m tinynas_u.latency_table --coef latency_layers_coef.json --winograd f43 --out latency_table_u_big_f43.json
$PY -m tinynas_u.space --latency_model latency_table_u_big_f43.json --budget_ms 120 --slack 0.2 --out runs/space_u_big_w
echo NT_LATENCY_W_DONE
