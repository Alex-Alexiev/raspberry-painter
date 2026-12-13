# Raspberry PaInter

Real-time, text-prompted style transfer of a live webcam feed onto a 64×64 RGB LED matrix driven by a Raspberry Pi 4.

You describe a style in words ("Repaint this photo as a Van Gogh oil painting…"). A large image-editing model,
**FLUX.2 klein 4B**, repaints a few thousand photos and video frames in that style. Those pairs then train
(distil) a **tiny U-Net student**, which runs on the Pi's CPU in under 50 ms per frame. A **hardware-aware
TinyNAS search** picks the student's architecture under that latency budget, and our **ONNX-to-C++ compiler**
(`compiler/`, package `onnx2pi`) makes it run about 1.7–2.4× faster than ONNX Runtime on the Pi.

**Demo:** the 64×64 LED panel cycling through nine styles (neon outlines, glowing Smiski, Smiski people, paper-cut collage,
Van Gogh, molten lava, field and blue sky, anime cyberpunk, film noir), each run by a distilled student on the Pi.

https://github.com/user-attachments/assets/a0f164c8-20c8-4e84-9b22-04081a445898

```
 text prompt ──► FLUX.2 klein teacher ──► (photo, styled photo) pairs ──► U-Net student / TinyNAS search ──► ONNX
   (GPU, Slurm)        ~0.5 s per frame          stills + video clips           L1 + LPIPS + GAN + flicker loss      │
                                                                                                                    ▼
                                         Mac: webcam viewer (ONNX Runtime)   or   Pi: onnx2pi → C++ → LED panel
```

## Quick start: run a bundled student (no GPU)

`models/` has TinyNAS students named `<style>_tinynas_<size>.onnx`: Van Gogh, field and blue sky, noir,
thermal camera and synthwave, size `l` (largest under the 50 ms budget; see [models/README.md](models/README.md)).

**On a Mac (or any laptop with a webcam):**
```bash
./run_pipeline.sh demo --target mac --style vangogh          # --size s|m|l picks the student size (default l)
```
The first run creates `mac_app/.venv` and installs `onnxruntime opencv-python pillow numpy` (about a minute).
It needs a Python with Tk: use the python.org installer, or `brew install python-tk@3.12` and `PY=python3.12`.
macOS asks for camera access the first time.

**On a Raspberry Pi 4** with an Adafruit RGB Matrix HAT/Bonnet, a 64×64 panel and a USB webcam:
```bash
ssh <user>@<pi-host> 'git clone https://github.com/Alex-Alexiev/raspberry-painter && bash raspberry-painter/pi/setup_pi.sh'
./run_pipeline.sh demo --target pi --style noir --pi <user>@<pi-host>          # run from your laptop
```
This copies the compiler and the student to the Pi. It then compiles the student and checks the output against
ONNX Runtime, times it, builds the LED binary and streams the webcam through it onto the panel. Add `--ort` to run
ONNX Runtime instead of the compiled code.

**Pi display server with a web control page:**
```bash
./run_pipeline.sh display --pi <user>@<pi-host>      # then open http://<pi-host>:8080 on a phone or laptop
```
This runs every student in `models/` live (webcam → student → panel) with ONNX Runtime on 3 threads. The bundled
TinyNAS students run at 75–100 ms (about 10–11 fps) this way; the original U-Net `s` students run at about 25 ms (30 fps).
Use `demo`/`deploy --target pi` for the compiled models, which the search sized to fit 50 ms. The page lets you
switch style and model, and adjust panel brightness, contrast, saturation, gamma, hue, warmth, sharpening,
smoothing, zoom and mirroring. The settings persist across restarts.

## The full pipeline: your own prompt

### 1. Set up the cluster (once)
You need a Slurm cluster with a 48 GB GPU (we used NVIDIA L40S) for the teacher.
```bash
git clone https://github.com/Alex-Alexiev/raspberry-painter && cd raspberry-painter
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-gpu.txt     # job scripts use .venv (or set PY_ENV)
export HF_HOME=/path/with/20GB/free       # FLUX.2 klein weights, about 16 GB
export SBATCH_ARGS="--account=<your account> --partition=<gpu partition>"
```

### 2. Build the input pools (once)
```bash
./run_pipeline.sh data          # or: ./run_pipeline.sh data --link /path/to/an/existing/data
```
This downloads the inputs from Hugging Face datasets into `data/`:
- portraits and scenes from CelebA-HQ and COCO, as 128 px crops
- video clips from HDTF, UCF101, CelebV-HQ and HMDB51, at 49 frames and 256 px

It also precomputes RAFT optical flow for the temporal loss. These datasets are for research use only; don't
redistribute them. Nothing under `data/` is ever committed.

### 3. Prompt → students (one command)
```bash
./run_pipeline.sh train --tag mystyle --label "Stained glass" --tinynas \
    --prompt "Repaint this photo as a stained glass window with bold black lead lines. Keep the same people, poses and composition."
```
This writes `prompts/mystyle.json` and three task files (`pipeline/make_tasks.py`), then chains the Slurm jobs:

| Stage | What it does | Output | Time (L40S) |
|---|---|---|---|
| teacher | klein (4 steps, 512 px, seed 0) on 3000 stills, 190 clips (every 4th frame) and the held-out test set | `data/*_mystyle*` | ~1 GPU-h over 4 jobs |
| students | U-Net `s` and `m`, 8000 iterations, L1 + LPIPS(VGG) + 0.1 PatchGAN + 0.5 noise stability + 2.0 flow-warped temporal loss | `ckpt/mystyle_{s,m}.pt` | ~10 min each |
| eval/export | LPIPS to the teacher and flicker on held-out stills and video; ONNX export | `out/video_metrics_mystyle.json`, `ckpt/*.onnx` | minutes |
| `--tinynas` | supernet (100k steps) + search under the 50 ms Pi budget + ONNX export of 6 finalists | `nas/runs/sn_u_mystyle/export/` | ~2 h |

`--recipe full` uses Alexander's larger recipe: 8× more stills, 17× more clips and 30k iterations, for about
3–6 GPU-hours of teacher time. `--wait` blocks until every job has finished. Resubmitting is safe, because tasks
whose output already exists are skipped. Check progress with `./run_pipeline.sh status --tag mystyle`.

Before training, try prompts with `pipeline/prompt_test.py`: it runs klein on test scenes and saves 64×64 previews.
Small details disappear at 64×64, so bold shapes and colours work best.

### 4. Deploy (from your laptop)
```bash
./run_pipeline.sh deploy --target mac --tag mystyle --from <user>@<cluster>:/path/to/raspberry-painter
./run_pipeline.sh deploy --target pi  --tag mystyle --from <user>@<cluster>:/path/to/raspberry-painter --pi <user>@<pi-host>
./run_pipeline.sh deploy --target pi  --model nas/runs/sn_u_mystyle/export/<finalist>.onnx --pi <user>@<pi-host>
```

## Reproducing the experiments

```bash
./run_experiments.sh pi --pi <user>@<pi-host>   # compiler vs ONNX Runtime, Winograd, roofline, utilisation -> results/pi/
./run_experiments.sh cluster                    # TinyNAS search, Johnson/U-Net baselines, DiT ablations (Van Gogh)
./run_experiments.sh figures                    # results/why_unet.png once the cluster jobs are done
```

Main results (Van Gogh; Raspberry Pi 4 at 1.8 GHz, 3 threads; lower LPIPS and flicker are better):

| Finding | Numbers |
|---|---|
| The compiler beats ONNX Runtime | U-Net s / m / l: 7.1 / 27.0 / 66.1 ms against 12.6 / 45.1 / 122.0 ms (1.7–1.9×); Johnson CNNs 1.8–2.4×; outputs match within 7e-6 |
| How much of the Pi it uses | 70–102 % of FP32 peak counted as plain-convolution MACs; Winograd executes ~3× fewer multiplies, so actual arithmetic-unit use is 24–33 % (40–47 % without Winograd) |
| Why a U-Net | At equal latency, U-Nets are ~20 % closer to the teacher than Johnson-style CNNs trained with the same recipe (LPIPS-VGG on video 0.198 vs 0.242 at ~7 ms, 0.175 vs 0.219 at ~27 ms) |
| Why not diffusion | A 33M-parameter DiT student takes 591 ms per step on the Pi (639 ms in ONNX Runtime). The same DiT trained as a one-step regressor matches or beats it, so the diffusion objective adds cost without quality. U-Net m matches the best DiT (0.175 vs 0.172) at 1/22 of the latency, with less flicker |
| TinyNAS | Searched U-Net (37.6 ms est.): LPIPS-VGG 0.237 / 0.175 (stills / video), flicker 8.97 against the teacher's 11.4 |
| LED panel | One full refresh of the 64×64 panel takes 9.5 ms (105 Hz) on its own core |

## Repository map

```
run_pipeline.sh, run_experiments.sh   push-the-button entry points (start here)
pipeline/   prompt -> teacher -> students: make_tasks.py (task files), klein.py / teach_stills.py / teach_video.py
            (FLUX.2 klein teacher), prep_*.py / gen_data.py / flow.py / video_flow.py (input pools, RAFT flow),
            models.py / train_klein.py (U-Net students and loss), video_eval.py / exp_metrics.py (held-out metrics),
            export_onnx.py, prompt_test.py (try prompts), eval_led.py / led_loss.py (LED-aware evaluation)
prompts/    one JSON per style (the file name is the style tag); prompts/trials/ holds the prompt trials
slurm/      tasks.sbatch: runs one task file line per output, skipping finished outputs
nas/        hardware-aware TinyNAS: tinynas_u/ (U-Net + chain search space, supernet, search, export, fine-tuning),
            tinynas/ (shared data, evaluation, export code), latency tables, pick_sml.py (s/m/l picks),
            jobs/*.sbatch (submit from nas/), baselines/ (Johnson-style CNNs vs U-Nets), dit/ (diffusion students)
compiler/   onnx2pi: ONNX -> NHWC C++ with NEON kernels, Winograd, fusion, a static memory plan and camera/LED ends;
            roofline.py, wino_bench.py, actual_util.py (benchmarks)
mac_app/    desktop webcam viewer (run_mac.sh)
pi/         setup_pi.sh, camera.py (ONNX Runtime webcam -> LED), run_image.py (one image), pi_demo.py (first demo),
            display/ (LED display server + web control page)
models/     bundled ONNX students
```

Pipeline scripts run from the repository root (`python pipeline/train_klein.py ...`); data, checkpoints and outputs go
to `data/`, `ckpt/` and `out/` there. TinyNAS jobs run from `nas/` (`cd nas && sbatch jobs/tinynas_u.sbatch`).

The compiler on its own:
`python3 -m onnx2pi run model.onnx -o build/model --bench 200 --threads 3`
(run from `compiler/` on the Pi). This compiles the model, checks it against ONNX Runtime on random inputs and
compares the speed of the two.

## Notes
- Authors: the distillation pipeline, prompts and LED-aware evaluation are Alexander's; TinyNAS, the compiler, the
  Mac viewer and the Pi display server are Natalie's (see the git history for details).
- Training data, teacher outputs and checkpoints are not in the repository; only the small students in
  `models/` are. CelebA-HQ (non-commercial, no redistribution) and CelebV-HQ (research only) licences apply to
  anything trained from them.
