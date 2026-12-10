# Bundled students

Five TinyNAS U-Net students, one per style, ready for `./run_pipeline.sh demo --target mac|pi --style <style>`.
Each takes an RGB image in [0, 1] at its input resolution (`x`, 1×3×R×R, R in the ONNX metadata `input_res`)
and returns the stylised 64×64 frame for the LED panel (`y`, 1×3×64×64). The search picked each one as the best
architecture under the 50 ms Raspberry Pi 4 budget (3 threads, compiled with `nt_compiler`, Winograd F(4×4,3×3)).

| File | Style (prompt in `prompts/`) | Architecture | Input | Est. Pi 4 latency | Weights |
|---|---|---|---|---|---|
| `nt_vangogh_tinynas_u.onnx` | Van Gogh (`klein`, prompt in `klein.py`) | U-Net, width 128, 2 blocks, 5×5, 2 levels, skips | 96 px | 37.6 ms | fine-tuned 20k steps |
| `nt_field_tinynas_u.onnx` | Field and blue sky (`field`) | U-Net, width 128, 2 blocks, 5×5, 2 levels, skips | 128 px | 41.7 ms | supernet |
| `nt_noir_tinynas_u.onnx` | Noir, red accent (`aa_noir`) | U-Net, width 128, 3 blocks, 5×5, 2 levels, skips | 96 px | 47.1 ms | supernet |
| `nt_thermal_tinynas_u.onnx` | Thermal camera (`aa_thermal`) | U-Net, width 128, 3 blocks, 5×5, 2 levels, skips | 96 px | 47.1 ms | supernet |
| `nt_synthwave_tinynas_u.onnx` | Synthwave sunset (`aa_synthwave`) | U-Net, width 128, 2 blocks, 5×5, 2 levels, skips | 128 px | 41.7 ms | supernet |

"Est. Pi 4 latency" comes from the search's latency table (`nt_tinynas/latency_table_u_f43.json`), which compiles each
architecture with the real compiler. Measure it on your Pi with `./run_experiments.sh pi --pi user@host`.
In the display server (ONNX Runtime, 3 threads, live webcam) we measured 75 ms (Van Gogh), 83 ms (field) and
100 ms (noir); the compiler is 1.7–2.4× faster than ONNX Runtime on our other U-Nets.
"supernet" means the weights were taken straight from the trained supernet; the Van Gogh student was fine-tuned alone
for 20k more steps (`nt_tinynas/nt_ft_u.sbatch`), which lowered its flicker from 9.74 to 8.97.

Van Gogh student on the held-out test set (`aa_exp_metrics.py`; lower is better):
LPIPS-VGG 0.237 (stills) / 0.175 (video), LPIPS-AlexNet 0.104 / 0.064, temporal error (flicker, 0–255) 8.97.
The klein teacher itself flickers at 11.4.

These are distilled from FLUX.2 klein 4B outputs on photos and clips from CelebA-HQ, COCO, HDTF, UCF101, CelebV-HQ and
HMDB51. They are shared for research and teaching only; the training data is not included.
