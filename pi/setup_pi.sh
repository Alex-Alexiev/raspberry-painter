#!/bin/bash
# One-time setup of a Raspberry Pi 4 (Raspberry Pi OS Bookworm or Trixie, 64-bit) for Raspberry PaInter. Run on the Pi:
#   bash pi/setup_pi.sh
# Installs the build tools, ffmpeg (USB webcam), the hzeller rpi-rgb-led-matrix library (Adafruit RGB Matrix HAT/Bonnet,
# 64x64 panel) and a Python venv (~/ledenv) with onnx/onnxruntime/numpy/pillow + the rgbmatrix bindings.
# The two boot changes below reduce LED flicker; they are printed, not applied, because they edit /boot.
set -euo pipefail
sudo apt-get update
sudo apt-get install -y git g++ make ffmpeg python3-venv python3-dev cython3 rsync
if [ ! -d ~/rpi-rgb-led-matrix ]; then
  git clone --depth 1 https://github.com/hzeller/rpi-rgb-led-matrix ~/rpi-rgb-led-matrix
fi
make -C ~/rpi-rgb-led-matrix/lib -j3
python3 -m venv ~/ledenv
~/ledenv/bin/pip install -q --upgrade pip
~/ledenv/bin/pip install -q onnx onnxruntime numpy pillow
# Python bindings. Newer rpi-rgb-led-matrix builds them with CMake from the repository root (pip install .), and its
# Pillow shim needs Pillow's C headers, which Pillow's wheels don't ship: copy them from the matching source release.
if [ -f ~/rpi-rgb-led-matrix/pyproject.toml ]; then
  command -v cmake > /dev/null || sudo apt-get install -y cmake
  PV=$(~/ledenv/bin/python -c "import PIL; print(PIL.__version__)"); T=$(mktemp -d)
  ~/ledenv/bin/pip download -q --no-deps --no-binary :all: "pillow==$PV" -d "$T"
  tar xzf "$T"/pillow-*.tar.gz -C "$T"
  cp "$T"/pillow-*/src/libImaging/*.h ~/rpi-rgb-led-matrix/bindings/python/rgbmatrix/shims/
  rm -rf "$T"
  (cd ~/rpi-rgb-led-matrix && ~/ledenv/bin/pip install -q .)
else   # older versions: Makefile target
  make -C ~/rpi-rgb-led-matrix/bindings/python build-python PYTHON=$HOME/ledenv/bin/python
  ~/ledenv/bin/pip install -q ~/rpi-rgb-led-matrix/bindings/python
fi
~/ledenv/bin/python -c "import rgbmatrix, onnxruntime; print('rgbmatrix and onnxruntime OK')"
cat <<'EOF'

Done. The display server and LED scripts need root for the panel's GPIO; if sudo asks for a password,
allow it without one for this user (see pi/config/README.md). From your laptop:  ./run_pipeline.sh demo --target pi --pi <user>@<pi-host>

Recommended for a steady LED panel (edit by hand, then reboot):
  1. /boot/firmware/cmdline.txt : append " isolcpus=3" to the single line, so core 3 only runs the LED refresh thread
     (the students use cores 0-2).
  2. /boot/firmware/config.txt  : set "dtparam=audio=off" (the on-board sound uses the same PWM hardware as the panel).
EOF
