"""nt_: why we moved forward with the U-Net. Hand-designed Van Gogh students (U-Net, Johnson-style CNN, DiT) on the project's
held-out yardstick (aa_exp_metrics: LPIPS-VGG on video, flow-warped temporal error) against Pi 4 frame latency.
Same look as report/aa_poster_experiments/aa_exp_figs.py (6 in wide, 300 dpi, text >= 14 pt, crimson = the subject, greys = rest).
  python nt_hand_fig.py --eval nt_hand_eval.json --dit dit_s_klein_eval.json --out nt_why_unet.png [--fonts DIR]
Latencies: measured on the Pi 4 (1.8 GHz, 3 threads, nt_compiler with Winograd), per frame; DiT = per step x steps."""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--eval", required=True); ap.add_argument("--dit", required=True); ap.add_argument("--out", default="nt_why_unet.png")
ap.add_argument("--fonts", default=""); ap.add_argument("--dit_reg", default="")
a = ap.parse_args()
fam = "DejaVu Sans"
for f in (glob.glob(os.path.join(a.fonts, "Inter-*.ttf")) if a.fonts else []):
    font_manager.fontManager.addfont(f); fam = "Inter"
ACC, INK, INK2, MUTED, MID, LIGHT, GRID = "#B5174F", "#1F1F1F", "#4A4A4A", "#6B6B6B", "#8C8C8C", "#C9C9C9", "#E4E4E4"
plt.rcParams.update({"font.family": fam, "font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "legend.fontsize": 14, "axes.edgecolor": MID, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.size": 4, "ytick.major.size": 0, "savefig.dpi": 300, "figure.dpi": 100})
W, H = 6.0, 8.6

# Pi 4 latency per frame, ms (compiled, 3 threads). U-Net l shares models.Student("l") with aa_wood_l.
LAT = {"unet/s": 7.11, "unet/m": 26.86, "unet/l": 65.94,
       "johnson/johnson_w16_d2": 2.33, "johnson/johnson_w32_d3": 7.43, "johnson/johnson_w64_d5": 27.04, "johnson/johnson_ds_w32_d3": 3.80}
DIT_STEP_MS = 591.0          # DiT-S, one sampling step (compiled; ONNX Runtime 639 ms)
TEACHER_TEMPORAL = 11.40     # klein teacher, same metric (out/aa_exp_temporal_vangogh.json)

E = json.load(open(a.eval)); Dd = json.load(open(a.dit))
fams = [("unet", ["unet/s", "unet/m", "unet/l"], ["s", "m", "l"], ACC, "o"),
        ("johnson", ["johnson/johnson_w16_d2", "johnson/johnson_w32_d3", "johnson/johnson_w64_d5"], ["w16", "w32", "w64"], MID, "s")]

fig = plt.figure(figsize=(W, H))
top_in, bot_in, gap_in = 1.32, 1.18, 0.55
ph = (H - top_in - bot_in - gap_in) / 2
ax1 = fig.add_axes([0.17, (bot_in + ph + gap_in) / H, 0.78, ph / H])
ax2 = fig.add_axes([0.17, bot_in / H, 0.78, ph / H], sharex=ax1)

for ax, key in ((ax1, "lpips_video"), (ax2, "temporal_error")):
    ax.axvline(50, color=MID, lw=1.2, ls=(0, (4, 3)), zorder=0)
    for fam_, keys, labels, color, marker in fams:
        pts = [(LAT[k], E[k][key], lab) for k, lab in zip(keys, labels) if k in E]
        if not pts:
            continue
        xs, ys, labs = zip(*pts)
        ax.plot(xs, ys, color=color, lw=2 if fam_ == "unet" else 1.4, zorder=2)
        ax.scatter(xs, ys, s=80, color=color, marker=marker, zorder=4, edgecolor="white", linewidth=1.5)
        for x, y, lab in (pts if ax is ax1 else []):    # size labels once (top panel); x is shared
            up = fam_ != "unet"            # Johnson labels above their points, U-Net labels below
            ax.annotate(lab, (x, y), xytext=(0, 9 if up else -11), textcoords="offset points", ha="center",
                        va="bottom" if up else "top", fontsize=14, color=MUTED if up else INK)
    k = "johnson/johnson_ds_w32_d3"
    if k in E:
        ax.scatter([LAT[k]], [E[k][key]], s=80, marker="s", facecolor="white", edgecolor=MID, linewidth=1.8, zorder=4)
        if ax is ax1: ax.annotate("DS", (LAT[k], E[k][key]), xytext=(0, -11), textcoords="offset points", ha="center", va="top", fontsize=14, color=MUTED)
    dpts = [(DIT_STEP_MS * s, Dd[f"steps{s}"][key], f"{s} step" + ("s" if s > 1 else "")) for s in (1, 2) if f"steps{s}" in Dd]
    xs, ys, _ = zip(*dpts)
    ax.plot(xs, ys, color=INK2, lw=1.4, zorder=2)
    ax.scatter(xs, ys, s=95, marker="D", color=INK2, zorder=4, edgecolor="white", linewidth=1.5)
    for x, y, lab in dpts:
        ax.annotate(lab, (x, y), xytext=(-12, 0) if lab.startswith("1") else (0, -12), textcoords="offset points",
                    ha="right" if lab.startswith("1") else "center", va="center" if lab.startswith("1") else "top", fontsize=14, color=INK2)
    if a.dit_reg:                       # same DiT trained as a one-step regressor (L1 + LPIPS)
        rr = json.load(open(a.dit_reg))["steps1"][key]
        ax.scatter([DIT_STEP_MS], [rr], s=95, marker="D", facecolor="white", edgecolor=INK2, linewidth=1.8, zorder=5)
        ax.annotate("regressor", (DIT_STEP_MS, rr), xytext=(-12, 0), textcoords="offset points", ha="right", va="center", fontsize=14, color=INK2)
    ax.grid(axis="both", color=GRID, linewidth=0.8); ax.set_axisbelow(True)

ax2.axhline(TEACHER_TEMPORAL, color=INK2, lw=1, ls=":", zorder=0)
ax2.text(1.6, TEACHER_TEMPORAL, "teacher", va="bottom", ha="left", fontsize=14, color=INK2)
ax1.text(50 * 1.08, 1.0, "50 ms budget", transform=ax1.get_xaxis_transform(), va="top", ha="left", fontsize=14, color=MUTED)
ax1.set_xscale("log"); ax1.set_xlim(1.5, 2500)
ax1.set_xticks([2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]); ax1.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "500", "1k", "2k"])
plt.setp(ax1.get_xticklabels(), visible=False)
ax1.set_ylabel("LPIPS-VGG, video"); ax2.set_ylabel("temporal error")
ax2.set_xlabel("Pi 4 latency per frame, compiled (ms, log)")
for ax in (ax1, ax2):
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.10 * (hi - lo), hi + 0.14 * (hi - lo))

fig.text(0.02, 1 - 0.10 / H, "Why we build on the U-Net", ha="left", va="top", fontsize=17, fontweight="semibold", color=INK)
fig.text(0.02, 1 - 0.46 / H, "Van Gogh, held-out test, one training recipe; lower is better", ha="left", va="top", fontsize=14, color=MUTED)
legend = [Line2D([], [], marker="o", ls="-", lw=2, ms=9, color=ACC, mec="white", label="U-Net"),
          Line2D([], [], marker="s", ls="-", lw=1.4, ms=9, color=MID, mec="white", label="Johnson CNN"),
          Line2D([], [], marker="D", ls="-", lw=1.4, ms=9, color=INK2, mec="white", label="DiT")]
fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.78 / H), ncol=3, frameon=False, fontsize=14,
           handletextpad=0.6, columnspacing=1.2, borderaxespad=0)
fig.text(0.02, 0.06 / H, "RESULT: U-Net/Johnson one recipe (8k it); DiT 60k it", ha="left", va="bottom",
         fontsize=14, color=MUTED, style="italic")
fig.savefig(a.out + ".tmp.png", facecolor="white"); os.replace(a.out + ".tmp.png", a.out); plt.close(fig)
print("wrote", a.out)
