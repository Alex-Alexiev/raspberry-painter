#!/bin/bash
# Run the Raspberry PaInter viewer on a Mac. First run creates .venv here and installs the four packages it needs.
#   ./run_mac.sh                                  webcam
#   ./run_mac.sh --source clip.mp4                a video file instead of the webcam
#   ./run_mac.sh --student nt_tinynas_w32_d3_k5_r96
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
if ! $PY -c "import tkinter" 2>/dev/null; then
  echo "This Python ($PY) has no Tk. Install Python from python.org (includes Tk), or with Homebrew: brew install python-tk@3.12,"
  echo "then rerun with PY=python3.12 ./run_mac.sh"; exit 1
fi
if [ ! -x .venv/bin/python ]; then
  $PY -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q onnxruntime opencv-python pillow numpy
fi
export STUDENT_THREADS=${STUDENT_THREADS:-3}     # same thread count as on the Pi
exec .venv/bin/python prompt_app.py "$@"
