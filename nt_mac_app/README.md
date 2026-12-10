# Raspberry PaInter viewer for macOS (Van Gogh students)

The project's desktop viewer (`prompt_app.py`), with the TinyNAS supernet's top 3 students and the earlier Van Gogh
U-Net students (`klein_s/m/l`) for comparison.

## Run
    ./run_mac.sh

The first run creates `.venv/` here and installs `onnxruntime opencv-python pillow numpy` (about a minute). It needs
a Python with Tk: the python.org installer has it; with Homebrew, run `brew install python-tk@3.12` and start with
`PY=python3.12 ./run_mac.sh`. macOS asks your terminal app for camera access the first time. If you denied it, allow it in
System Settings > Privacy & Security > Camera, then restart the terminal.

Options: `--source clip.mp4` (a video instead of the webcam), `--camera N`, `--student <name>`.

## Live student tab
Choose the model in "Student model". The window shows the webcam, the 64x64 output as the LED panel would show it, and the input
at the model's own resolution. You can save the current frame in the LED matrix formats to `frames/`.

| Model | Input | Est. Pi latency (4 GMAC/s model) | Test LPIPS (lower is better) |
|---|---|---|---|
| `nt_tinynas_w32_d3_k5_r96` | 96 px | 49.9 ms | 0.0866 |
| `nt_tinynas_w32_d3_k5_r64` | 64 px | 46.9 ms | 0.0862 |
| `nt_tinynas_w24_d5_k5_r128` | 128 px | 49.3 ms | 0.0914 |

The "ms per frame" shown is your Mac's CPU, which is much faster than the Pi. Use the Pi LUT for real latency.
The "Try prompts" tab runs the FLUX.2 klein teacher. It needs an NVIDIA GPU and diffusers, so it does not work on a Mac.
