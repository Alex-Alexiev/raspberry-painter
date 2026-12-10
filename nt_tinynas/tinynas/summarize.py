"""Collect every result into one CSV plus validation-curve plots.

  python -m tinynas.summarize [--sn runs/nt_sn_klein] [--scratch runs/nt_scratch] [--out runs/summary] [--lut latency_lut.json]

summary.csv: one row per (model, training): every config evaluated by the search at each kept supernet checkpoint
  (training = weight-sharing, train_steps = 30000/60000/100000), plus every from-scratch model.
  Columns: model, kind (tinynas|hand), training, train_steps, width, depth, kernel, res, gmacs, params,
  est_ms_g4, est_ms_g2 (MAC model at 4 / 2 GMAC/s), est_ms_lut (Pi LUT, if latency_lut.json exists),
  val_lpips, val_l1, val_flicker, test_lpips, test_l1, test_flicker, val_pareto, search_rank.
Derived tables (same numbers, for convenience):
  ws_vs_scratch.csv   (a) the same architecture, weight-sharing (each checkpoint) vs from scratch
  matched_latency.csv (b) each hand-designed net vs the best TinyNAS config (by val LPIPS, final supernet) whose
                      estimated latency is <= the hand-designed net's, using est_ms_g4, est_ms_g2 and LUT if any
Plots: val_curves.png (supernet: largest/smallest/mid configs; from-scratch models), pareto_by_steps.png.
"""
import argparse
import csv
import glob
import json
import math
import os
import re

from .common import CSVLog, parse_cfg
from .space import est_latency, load_lut

COLS = ["model", "kind", "training", "train_steps", "width", "depth", "kernel", "res", "gmacs", "params",
        "est_ms_g4", "est_ms_g2", "est_ms_lut", "val_lpips", "val_l1", "val_flicker", "test_lpips", "test_l1", "test_flicker",
        "val_pareto", "search_rank"]


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def supernet_rows(sn, lut):
    rows = []
    for d in sorted(glob.glob(os.path.join(sn, "search_step*"))):
        steps = int(re.search(r"search_step(\d+)", d).group(1))
        p = os.path.join(d, "pareto.csv")
        if not os.path.exists(p):
            continue
        rank = {}
        if os.path.exists(os.path.join(d, "top3.json")):
            with open(os.path.join(d, "top3.json")) as f:
                rank = {r["name"]: i + 1 for i, r in enumerate(json.load(f)["top3"])}
        for r in read_csv(p):
            g = fnum(r["gmacs"])
            cfg = parse_cfg(r["name"])
            ms_lut = est_latency(cfg, g, 4.0, lut) if lut else (float("nan"), "macs")
            rows.append(dict(model=r["name"], kind="tinynas", training="weight-sharing", train_steps=steps, **cfg,
                             gmacs=g, params=int(r["params"]), est_ms_g4=1000 * g / 4.0, est_ms_g2=1000 * g / 2.0,
                             est_ms_lut=ms_lut[0] if ms_lut[1] != "macs" else float("nan"),
                             val_lpips=fnum(r["lpips"]), val_l1=fnum(r["l1"]), val_flicker=fnum(r["flicker"]),
                             test_lpips=fnum(r.get("test_lpips")), test_l1=fnum(r.get("test_l1")), test_flicker=fnum(r.get("test_flicker")),
                             val_pareto=r["pareto"], search_rank=rank.get(r["name"], "")))
    return rows


def scratch_rows(scratch):
    rows = []
    for p in sorted(glob.glob(os.path.join(scratch, "*", "metrics.json"))):
        with open(p) as f:
            m = json.load(f)
        rows.append(dict(model=m["arch"], kind=m["kind"], training="scratch", train_steps=m["steps"],
                         width=m.get("width", ""), depth=m.get("depth", ""), kernel=m.get("kernel", ""), res=m["res"],
                         gmacs=m["gmacs"], params=m["params"], est_ms_g4=m["est_ms_g4"], est_ms_g2=m["est_ms_g2"],
                         est_ms_lut=m.get("est_ms_lut", float("nan")),
                         val_lpips=m["val_lpips"], val_l1=m["val_l1"], val_flicker=m["val_flicker"],
                         test_lpips=m["test_lpips"], test_l1=m["test_l1"], test_flicker=m["test_flicker"], val_pareto="", search_rank=""))
    return rows


def write(rows, path, cols):
    if os.path.exists(path):
        os.remove(path)
    log = CSVLog(path)
    for r in rows:
        log.write({k: r.get(k, "") for k in cols})


def plots(sn, scratch, rows, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots"); return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130, sharey=True)
    vp = os.path.join(sn, "val_log.csv")
    if os.path.exists(vp):
        v = read_csv(vp)
        for which in ("largest", "mid2", "mid1", "smallest"):
            pts = sorted((int(r["step"]), fnum(r["lpips"])) for r in v if r["which"] == which)
            if pts:
                name = next(r["name"] for r in v if r["which"] == which)
                ax[0].plot([p[0] for p in pts], [p[1] for p in pts], label=f"{which} ({name})")
        for s in sorted({r["train_steps"] for r in rows if r["training"] == "weight-sharing"}):
            ax[0].axvline(s, c="gray", ls=":", lw=0.8)
    ax[0].set_title("Supernet (weight-sharing), BN-recalibrated"); ax[0].set_xlabel("step"); ax[0].set_ylabel("val LPIPS (alex)")
    for p in sorted(glob.glob(os.path.join(scratch, "*", "val_log.csv"))):
        v = read_csv(p)
        ax[1].plot([int(r["step"]) for r in v], [fnum(r["lpips"]) for r in v], label=os.path.basename(os.path.dirname(p)))
    ax[1].set_title("From scratch"); ax[1].set_xlabel("step")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7)
        a.set_ylim(top=min(0.4, a.get_ylim()[1]))
    fig.tight_layout(); fig.savefig(os.path.join(out, "val_curves.png")); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=130)
    for s in sorted({r["train_steps"] for r in rows if r["training"] == "weight-sharing"}):
        rr = sorted([r for r in rows if r["training"] == "weight-sharing" and r["train_steps"] == s], key=lambda r: r["est_ms_g4"])
        ax.scatter([r["est_ms_g4"] for r in rr], [r["val_lpips"] for r in rr], s=8, alpha=0.5, label=f"supernet @ {s // 1000}k")
    for r in rows:
        if r["training"] == "scratch":
            ax.scatter([r["est_ms_g4"]], [r["val_lpips"]], marker="*" if r["kind"] == "hand" else "D", s=80, edgecolor="k", zorder=5)
            ax.annotate(r["model"], (r["est_ms_g4"], r["val_lpips"]), fontsize=6, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("est. Pi latency, MAC model @ 4 GMAC/s (ms)"); ax.set_ylabel("val LPIPS (alex)")
    ax.set_title("Configs by training length; from-scratch models marked"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "pareto_by_steps.png")); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sn", default="runs/nt_sn_klein")
    ap.add_argument("--scratch", default="runs/nt_scratch")
    ap.add_argument("--out", default="runs/summary")
    ap.add_argument("--lut", default="latency_lut.json")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lut = load_lut(a.lut)
    sn, sc = supernet_rows(a.sn, lut), scratch_rows(a.scratch)
    rows = sn + sc
    write(rows, os.path.join(a.out, "summary.csv"), COLS)

    # (a) weight-sharing vs scratch for the same architecture
    ws = []
    for s in sc:
        if s["kind"] != "tinynas":
            continue
        for r in sorted([r for r in sn if r["model"] == s["model"]], key=lambda r: r["train_steps"]):
            ws.append(dict(model=s["model"], est_ms_g4=s["est_ms_g4"], gmacs=s["gmacs"], ws_steps=r["train_steps"],
                           ws_val_lpips=r["val_lpips"], scratch_val_lpips=s["val_lpips"], d_val_lpips=r["val_lpips"] - s["val_lpips"],
                           ws_test_lpips=r["test_lpips"], scratch_test_lpips=s["test_lpips"], d_test_lpips=r["test_lpips"] - s["test_lpips"],
                           ws_test_flicker=r["test_flicker"], scratch_test_flicker=s["test_flicker"]))
    write(ws, os.path.join(a.out, "ws_vs_scratch.csv"), list(ws[0].keys()) if ws else ["model"])

    # (b) hand-designed vs TinyNAS at matched estimated latency (final supernet checkpoint)
    final = max((r["train_steps"] for r in sn), default=None)
    pool = [r for r in sn if r["train_steps"] == final]
    mt = []
    for h in [r for r in sc if r["kind"] == "hand"]:
        for lat in ("est_ms_g4", "est_ms_g2", "est_ms_lut"):
            if math.isnan(fnum(h[lat])):
                continue
            ok = [r for r in pool if not math.isnan(fnum(r[lat])) and r[lat] <= h[lat] + 1e-9]
            if not ok:
                continue
            b = min(ok, key=lambda r: r["val_lpips"])
            scr = next((s for s in sc if s["model"] == b["model"]), None)
            mt.append(dict(latency_model=lat, hand_model=h["model"], hand_est_ms=h[lat], hand_gmacs=h["gmacs"],
                           hand_val_lpips=h["val_lpips"], hand_test_lpips=h["test_lpips"], hand_test_flicker=h["test_flicker"],
                           tinynas_model=b["model"], tinynas_est_ms=b[lat], tinynas_gmacs=b["gmacs"],
                           tinynas_ws_val_lpips=b["val_lpips"], tinynas_ws_test_lpips=b["test_lpips"], tinynas_ws_test_flicker=b["test_flicker"],
                           tinynas_scratch_test_lpips=scr["test_lpips"] if scr else ""))
    write(mt, os.path.join(a.out, "matched_latency.csv"), list(mt[0].keys()) if mt else ["latency_model"])
    plots(a.sn, a.scratch, rows, a.out)
    print(f"summary: {len(sn)} weight-sharing rows ({sorted({r['train_steps'] for r in sn})}), {len(sc)} from-scratch rows -> {a.out}")


if __name__ == "__main__":
    main()
