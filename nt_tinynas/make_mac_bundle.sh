#!/bin/bash
# Builds nt_mac_app/: the desktop viewer (prompt_app.py + lab_core.py) with the Van Gogh students, ready to copy to a Mac.
# Usage (from the repo root): bash nt_tinynas/make_mac_bundle.sh [extra.onnx ...]
set -euo pipefail
cd "$(dirname "$0")/.."
B=nt_mac_app; mkdir -p $B/ckpt
cp prompt_app.py lab_core.py $B/
cp ckpt/nt_tinynas_*.onnx $B/ckpt/                  # TinyNAS supernet top 3
cp ckpt/klein_s.onnx ckpt/klein_m.onnx ckpt/klein_l.onnx $B/ckpt/   # earlier Van Gogh U-Net students, for comparison
for f in "$@"; do cp "$f" $B/ckpt/; done
cp nt_tinynas/mac/run_mac.sh nt_tinynas/mac/README.md $B/; chmod +x $B/run_mac.sh
du -sh $B; ls $B $B/ckpt
