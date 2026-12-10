"""Plot nt_roofline.json (from nt_roofline.py) as a roofline for the Raspberry Pi 4.
  python3 nt_roofline_plot.py nt_roofline.json --out nt_roofline.png
Ceilings are the measured ones: 1 FMLA.4S per cycle per core at 1.8 GHz (14.4 GFLOP/s per core), and STREAM-style
triad bandwidth for DRAM and the shared 1 MB L2."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("json")
ap.add_argument("--out", default="nt_roofline.png")
ap.add_argument("--peak-per-core", type=float, default=14.4, help="GFLOP/s per core (measured FMA peak)")
ap.add_argument("--dram", type=float, default=4.5, help="GB/s (measured triad)")
ap.add_argument("--l2", type=float, default=17.0, help="GB/s (measured triad, L2-resident)")
ap.add_argument("--layers-of", default="nt_tinynas_w32_d3_k5_r64", help="model whose layers get their own panel")
a = ap.parse_args()
d = json.load(open(a.json))
T = d["threads"]
peak = a.peak_per_core * T

SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
ORT, COMP = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
LABELS = {"nt_tinynas_w32_d3_k5_r64": "TinyNAS r64", "nt_tinynas_w32_d3_k5_r96": "TinyNAS r96",
          "nt_tinynas_w24_d5_k5_r128": "TinyNAS r128", "nt_scratch_johnson_w32_d3": "Johnson",
          "nt_scratch_johnson_ds_w32_d3": "Johnson DS", "klein_s": "U-Net s", "klein_m": "U-Net m",
          "aa_wood_l": "U-Net l", "field_deep_l": "U-Net deep-l", "lego_attn_m": "Attn U-Net m", "adain_64": "AdaIN"}

# label placement (offset in points, alignment) so the clustered models stay readable
OFFS = {"TinyNAS r64": (10, 4, "left"), "TinyNAS r96": (-2, 12, "center"), "TinyNAS r128": (-10, 6, "right"),
        "Johnson": (-10, 4, "right"), "U-Net s": (-10, -2, "right"), "U-Net m": (8, 7, "left"),
        "U-Net l": (10, -1, "left"), "U-Net deep-l": (-10, 0, "right"), "AdaIN": (10, -6, "left"),
        "Attn U-Net m": (-10, -2, "right"), "Johnson DS": (10, 0, "left")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), facecolor=SURF, gridspec_kw={"width_ratios": [1.15, 1]})


def roof(ax, xmin, xmax):
    x = np.logspace(np.log10(xmin), np.log10(xmax), 400)
    for bw, name, ls in ((a.dram, f"DRAM {a.dram:g} GB/s", "-"), (a.l2, f"L2 {a.l2:g} GB/s", "--")):
        y = np.minimum(peak, bw * x)
        ax.plot(x, y, color=INK2, lw=1.4, ls=ls, zorder=1)
        xr = peak / bw
        xs = max(xmin * 1.3, xr / 8)  # label just right of / below the sloped line
        ax.annotate(name, (xs, bw * xs), xytext=(10, -2), textcoords="offset points", color=INK2, fontsize=9, ha="left", va="top")
        ax.axvline(xr, color=GRID, lw=1, zorder=0)
    ax.text(xmax / 1.15, peak * 1.07, f"FP32 FMA peak, {T} cores: {peak:.1f} GFLOP/s", color=INK2, fontsize=9, ha="right", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_facecolor(SURF)
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 50, 100, 200]))
    ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 40]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(fmt)
        axis.set_minor_locator(NullLocator())
    ax.set_xlabel("Arithmetic intensity (FLOP / byte, no inter-layer cache reuse)")
    ax.set_ylabel("Achieved GFLOP/s")


# ---- left: whole models, ONNX Runtime vs compiled
ax = axes[0]
ms = d["models"]
ai = np.array([m["flops"] / m["bytes"] for m in ms])
roof(ax, 1, max(200, ai.max() * 2))
for m, x in zip(ms, ai):
    yo, yc = m["flops"] / m["ort_ms"] / 1e6, m["flops"] / m["compiled_ms"] / 1e6
    ax.plot([x, x], [yo, yc], color=GRID, lw=1.5, zorder=2)
    ax.scatter([x], [yo], s=64, color=ORT, edgecolor=SURF, linewidth=2, zorder=3)
    ax.scatter([x], [yc], s=64, color=COMP, edgecolor=SURF, linewidth=2, zorder=3)
    lab = LABELS.get(m["name"], m["name"])
    dx, dy, ha = OFFS.get(lab, (8, 4, "left"))
    ax.annotate(lab, (x, max(yo, yc)), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK, ha=ha, va="center")
ax.scatter([], [], s=64, color=ORT, label="ONNX Runtime")
ax.scatter([], [], s=64, color=COMP, label="nt_onnx2pi (compiled)")
ax.legend(loc="lower right", frameon=False, fontsize=9)
ys = [m["flops"] / m[k] / 1e6 for m in ms for k in ("ort_ms", "compiled_ms")]
ax.set_ylim(min(ys) / 3, peak * 1.6)
ax.set_title("Whole models on the Pi 4 (64x64 output, 3 threads)", loc="left", fontsize=12, color=INK, pad=12)

# ---- right: layers of one compiled model
ax = axes[1]
lm = next((m for m in ms if m["name"] == a.layers_of), ms[0])
L = [l for l in lm["layers"] if l["ms"] > 0]
roof(ax, 0.5, 400)
kinds = {}
for l in L:
    flops = max(2 * l["macs"], 1)
    x, y = flops / l["bytes"], flops / l["ms"] / 1e6
    if l["macs"] == 0:  # data movement (pad, resize): no FLOPs, show its bandwidth instead on the x-axis floor
        continue
    k = l["kernel"].split()[0] + " " + (l["kernel"].split()[1] if len(l["kernel"].split()) > 1 else "")
    ax.scatter([x], [y], s=20 + 400 * l["ms"] / lm["compiled_ms"], color=COMP, alpha=0.85, edgecolor=SURF, linewidth=1.5, zorder=3)
    kinds.setdefault(k.strip(), []).append((x, y, l["ms"]))
for k, pts in kinds.items():
    x, y, _ = max(pts, key=lambda p: p[2])
    n = len(pts)
    ax.annotate(f"{k}" + (f" (x{n})" if n > 1 else ""), (x, y), xytext=(8, -12), textcoords="offset points", fontsize=8.5, color=INK)
mv = [l for l in L if l["macs"] == 0]
if mv:
    t = sum(l["ms"] for l in mv)
    ax.text(0.98, 0.04, f"not shown: {len(mv)} data-movement layers (pad / resize),\n{t:.2f} ms = {100 * t / lm['compiled_ms']:.0f}% of the run",
            color=INK2, fontsize=8.5, ha="right", va="bottom", transform=ax.transAxes)
ys = [2 * l["macs"] / l["ms"] / 1e6 for l in L if l["macs"]]
ax.set_ylim(min(ys) / 3, peak * 1.6)
ax.set_title(f"Layers of {LABELS.get(lm['name'], lm['name'])}, compiled (dot area = share of time)", loc="left",
             fontsize=12, color=INK, pad=12)

fig.text(0.01, 0.01, "Ceilings measured on this Pi: FMA microbenchmark (1 FMLA.4S/cycle/core at 1.8 GHz) and triad "
         "bandwidth. FLOPs count conv and matmul only.", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(a.out, dpi=150, facecolor=SURF)
print("wrote", a.out)
