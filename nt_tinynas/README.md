# nt_tinynas: TinyNAS supernet for the Van Gogh (klein) student

Hardware-aware NAS (MCUNet / TinyNAS + Once-for-All sandwich training) for the 128x128 -> 64x64
image-to-image student that runs on a Raspberry Pi 4 (3 inference threads, >= 15 FPS end to end).
Run every command from this folder (`nt_tinynas/`). Outputs go to `runs/`, the decoded data cache to `cache/`.

| Step | Command |
|---|---|
| 1. Search-space optimisation | `python -m tinynas.space --pi_gmacs 4 --out runs/space_g4` (budgets: `--budget_ms --pi_gmacs --l2_kb --threads --lut --config`) |
| 2. Supernet training | `python -m tinynas.train_supernet --feasible runs/space_g4/feasible_space.json --out runs/nt_sn_klein` |
| 3. Search | `python -m tinynas.search --ckpt runs/nt_sn_klein/supernet.pt` -> `search/pareto.csv`, `pareto.png`, `top3.json` |
| 4. Export | `python -m tinynas.export --ckpt runs/nt_sn_klein/supernet.pt --top3 runs/nt_sn_klein/search/top3.json --rank 1` |
| Eval one config | `python -m tinynas.evaluate --ckpt runs/nt_sn_klein/supernet.pt --cfg w24_d3_k3_r96 --split test` |
| Pi latency LUT | `python -m tinynas.pi_lut make --out lut_models`, then on the Pi: `taskset -c 0-2 python3 pi_lut.py run --dir lut_models --threads 3`; copy `latency_lut.json` here and rerun steps 1 and 3 |

All of it in one Slurm job: `mkdir -p logs && sbatch nt_tinynas.sbatch`.

## Data
`--data klein` (the default) reads the project's Van Gogh pairs from `../data`: 3000 stills plus 190 video clips
x 13 teacher frames (every 4th input frame). Every still counts as its own clip. The data is split by clip
(85/15, seed 0), so the validation set is unseen clips. `--split test` evaluates on the held-out
`test_klein` stills and the 14 test clips (teacher for all 49 frames). `--data png:<dir>` reads the Colab
format instead (`inputs/<clip>_<frame:05d>.png`, `targets/...`).

## Design choices (for the report)

**Search-space optimisation and training space**
- The supernet is trained over the configs that are feasible at **4 GMAC/s** (50 ms, 512 KB int8 activations,
  3 threads). The 2 GMAC/s default is pessimistic, and a trained supernet cannot gain larger models later.
  This gives **91 of 150 configs**, widths 16-64 (7 at width 48, 1 at width 64: `w64_d1_k3_r64`), all depths,
  both kernels and all three resolutions. The full resolution set {64, 96, 128} with max width 64 has the
  highest mean feasible compute (0.088 GMACs), so the MCUNet heuristic chooses it. The largest config,
  used as the sandwich "largest", is `w32_d3_k5_r96` (0.20 GMACs); the smallest is `w16_d1_k3_r64` (0.014 GMACs).
- At 2 GMAC/s, only 59 configs fit (widths 16-32).
- `search.py` filters the trained configs again with its own budgets, so the real Pi LUT
  (`--lut latency_lut.json`) can narrow the choice without retraining.

**Architecture**
- **Half widths:** enc1 and the decoder use `half(W)` = W/2 rounded up to a multiple of 8, so every channel count
  stays NEON-friendly. W = 16, 24, 32, 48, 64 gives 8, 16, 16, 24, 32 (so W=24 gets 16 channels, not 12).
- **Trunk at 32x32:** enc2 (stride 2) outputs R/2. For R=128 it is average-pooled 2x (exact, a cheap
  `AveragePool` in ONNX). For R=96 it is resized bilinearly from 48 to 32 (a non-integer ratio, an ONNX
  `Resize`). For R=64 nothing changes. The trunk MACs are the same for every R; only enc1/enc2 cost grows with R.
- **Decoder:** nearest-neighbour 2x upsample, then conv 3x3 + BN + ReLU, then conv 3x3 + sigmoid. This is
  simpler to slice by width than pixel-shuffle and has the same MACs.
- **Elastic kernels:** K=3 uses the centre 3x3 of the stored 5x5 weights. An OFA 9x9 kernel transform exists
  (`--kernel_transform 1`) but is off by default.
- BatchNorm everywhere, sliced to the active width. It is folded into the convs at export. No attention or other non-local layers.

**Training**
- Sandwich rule per step: largest + smallest + 2 random feasible configs, with gradients accumulated and one Adam step
  (lr 2e-4, cosine decay, batch 32, fp16 AMP).
- Loss: 1.0 L1 + 0.5 LPIPS against the teacher, + 0.5 L1 to the detached output of the largest config
  (in-place distillation, for every non-largest config), + 0.2 stability.
- **LPIPS backbone:** VGG for the training loss (as in the project's earlier students), AlexNet for all
  evaluation and search. Using different networks keeps the reported metric from being optimised directly.
- **Stability loss:** noise (sigma up to 0.02) plus a random shift of 2 or 4 px on the 128 input, which is
  1 or 2 px at the 64 output for every R. The target is the shifted, detached clean output, and a 4 px
  border is ignored.
- Only horizontal-flip augmentation.

**Evaluation**
- BN statistics are recalibrated before every sub-network evaluation and export: reset, cumulative average
  (momentum=None), 500 training images in train mode. The BN stats saved in the checkpoint are meaningless.
- LPIPS (AlexNet) and L1 against the teacher at 64x64.
- **Flicker** = mean |out[t+1] - out[t]| over consecutive frames of each clip, divided by the same quantity for
  the teacher. Stills don't contribute. **In the klein training pool, consecutive teacher frames are 4 input
  frames apart** (the teacher was run on frames 0, 4, ..., 48), so validation flicker uses a 4-frame gap. The
  held-out test clips have teacher output for every frame, so test flicker uses a 1-frame gap. The two numbers
  are not directly comparable.
- Validation set: 15% of clips (seed 0), i.e. 28 unseen video clips plus 15% of the stills (814 frames).
  Test set: the held-out `test_klein` stills (160) and 14 test clips x 49 frames.

**Latency**
- With a LUT, a config's latency is the whole-network Pi timing when one exists. Otherwise it is the sum of the
  per-unit timings (enc1, enc2, block, dec) minus the repeated `session.run` overhead. Without a LUT,
  latency = 1000 x GMACs / PI_GMACS.
- **Export format:** an exported ONNX model takes `x` as 1x3xRxR RGB in [0,1] and stores its config in the
  metadata (`tinynas_cfg`, `input_res`). `../pi_demo.py` reads `input_res` (or the model's input shape) and resizes
  the camera frame to R. Existing 64x64 students behave as before.

**Environment:** the `dfot` conda env (torch 2.3 + cu121, lpips, onnx 1.23, onnxruntime 1.23). Jobs are pinned
to L40S GPUs, because this torch build cannot run on B200.

## Experiments in the full run (jobs `nt_tinynas.sbatch` -> `nt_scratch.sbatch`)

| Output | Contents |
|---|---|
| `runs/nt_sn_klein/supernet_step{030000,060000,100000}.pt` | supernet checkpoints |
| `runs/nt_sn_klein/search_stepNNNNNN/` | full search on each checkpoint: `pareto.csv` (val **and test** metrics for all 91 configs), `pareto.png`, `top3.json` |
| `runs/nt_sn_klein/val_log.csv` | val LPIPS / L1 / flicker of largest, smallest, mid1, mid2 every 2000 steps |
| `runs/nt_scratch/<arch>/` | from-scratch baselines: `metrics.json`, `val_log.csv`, BN-folded ONNX, grids |
| `runs/summary/summary.csv` | **every result in one table** (see `python -m tinynas.summarize -h` for columns) |
| `runs/summary/ws_vs_scratch.csv`, `matched_latency.csv` | derived tables for comparisons (a) and (b) |
| `runs/summary/val_curves.png`, `pareto_by_steps.png` | validation curves; configs coloured by training length |

**Training length.** The 30k and 60k checkpoints come from the same 100k-step run with a cosine schedule over 100k steps.
At 30k and 60k the learning rate is still about 79% and 35% of its peak, so these are intermediate snapshots of one run, not
separately trained 30k and 60k supernets (those would have their own annealed schedules).

**From-scratch baselines.** The top 3 configs of the final (100k) search, plus two hand-designed students
(`tinynas/baselines.py`, input 64x64, BatchNorm instead of Johnson's InstanceNorm so it can be folded):
- `johnson_w32_d3`: 9x9 conv 3->16, 3x3 stride-2 conv 16->32, 3 residual blocks (3x3) at width 32 and 32x32,
  nearest-upsample + 3x3 conv 32->16, 9x9 conv 16->3, sigmoid. 0.112 GMACs, 72.5K params, 28 ms at 4 GMAC/s.
- `johnson_ds_w32_d3`: the same, with every conv except the first made depthwise-separable (depthwise KxK + BN + ReLU,
  then pointwise 1x1 + BN). 0.033 GMACs, 15.1K params, 8.4 ms at 4 GMAC/s.

Each is trained alone with the same data, split, optimiser, batch size, 100k steps and losses (L1 + 0.5 LPIPS(VGG)
+ 0.2 stability). The only difference is that there is no in-place distillation term, because a single net has no largest
sub-network. A from-scratch model sees 100k updates; inside the supernet a given config is updated only when it is
sampled (or is the largest/smallest), but it shares weights with all the others. From-scratch models use their own
BN running statistics; supernet configs are BN-recalibrated. The 5 baselines train in parallel on one GPU.

**Matched latency** (`matched_latency.csv`): for each hand-designed net, the TinyNAS config from the final
supernet with the best val LPIPS among those whose estimated latency is <= the hand-designed net's. This is computed
for the MAC model at 4 and at 2 GMAC/s, and for the Pi LUT once `latency_lut.json` exists (`pi_lut make` also exports
the two hand-designed nets as whole networks, so the LUT times them directly). The TinyNAS config is chosen on val
LPIPS; compare on the test columns.
