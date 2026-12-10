"""Search-space optimisation, the "Tiny" in TinyNAS (section 6).

  python -m tinynas.space --out runs/space [--budget_ms 50 --pi_gmacs 2.0 --l2_kb 512 --threads 3]
                          [--lut latency_lut.json] [--space auto|full|"res=64,96;maxw=48"] [--config budgets.json]

Profiles all 150 configs (MACs, params, largest activation) on an instantiated static sub-network,
estimates Pi latency (MAC model, or the on-device LUT from pi_lut.py when given), filters by the
latency and L2 budgets, compares candidate sub-spaces by the compute of their feasible models
(MCUNet heuristic) and writes feasible_space.json + all_space.csv.
"""
import argparse
import json
import os
import warnings

import numpy as np
import torch
import torch.nn as nn

from .common import DEFAULTS, GRID, CSVLog, all_configs, atomic_json, cfg_name
from .supernet import StaticStudent, fold_bn, unit_specs


# ----------------------------------------------------------------------------- profiling
def profile(cfg):
    """MACs, deployed params (BN folded) and largest activation (elements, batch 1) of a config."""
    return profile_model(StaticStudent(cfg), cfg["res"])


@torch.no_grad()
def profile_model(m, res):
    """Same, for any static nn.Module taking a 1x3xRxR input (used for the hand-designed baselines too)."""
    m = m.eval()
    st = dict(macs=0, act=3 * res ** 2)

    def conv_hook(mod, inp, out):
        st["macs"] += out[0].numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]

    def act_hook(mod, inp, out):
        if torch.is_tensor(out):
            st["act"] = max(st["act"], out[0].numel())

    hs = []
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            hs.append(mod.register_forward_hook(conv_hook))
        if len(list(mod.children())) == 0 or mod is not m:
            hs.append(mod.register_forward_hook(act_hook))
    m(torch.zeros(1, 3, res, res))
    for h in hs:
        h.remove()
    params = sum(p.numel() for p in fold_bn(m).parameters())
    return dict(gmacs=st["macs"] / 1e9, params=params, act_elems=st["act"], act_kb=st["act"] / 1024.0)


# ----------------------------------------------------------------------------- latency
def load_lut(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def est_latency(cfg, gmacs, pi_gmacs=DEFAULTS["PI_GMACS"], lut=None, threads=DEFAULTS["THREADS"]):
    """(est_ms, source). LUT priority: whole-network timing > sum of per-unit timings > MAC model."""
    if lut is not None:
        if int(lut.get("threads", threads)) != int(threads):
            warnings.warn(f"LUT measured with {lut.get('threads')} threads, budget assumes {threads}")
        nets = lut.get("networks", {})
        if cfg_name(cfg) in nets:
            return float(nets[cfg_name(cfg)]), "lut_net"
        units = lut.get("units", {})
        sigs = [s for s, _ in unit_specs(cfg)]
        if all(s in units for s in sigs):
            ov = float(lut.get("overhead_ms", 0.0))       # one session.run() overhead is inside every unit timing
            return sum(float(units[s]) - ov for s in sigs) + ov, "lut_units"
    return 1000.0 * gmacs / pi_gmacs, "macs"


def est_latency_named(name, gmacs, pi_gmacs=DEFAULTS["PI_GMACS"], lut=None):
    """Latency of a non-grid network (e.g. a hand-designed baseline): LUT whole-network timing or MAC model."""
    if lut is not None and name in lut.get("networks", {}):
        return float(lut["networks"][name]), "lut_net"
    return 1000.0 * gmacs / pi_gmacs, "macs"


def profile_grid(budget_ms, pi_gmacs, l2_kb, threads, lut=None):
    rows = []
    for c in all_configs():
        p = profile(c)
        ms, src = est_latency(c, p["gmacs"], pi_gmacs, lut, threads)
        feas = ms <= budget_ms and p["act_kb"] <= l2_kb      # int8: 1 byte per element
        rows.append(dict(**c, name=cfg_name(c), gmacs=round(p["gmacs"], 5), params=p["params"],
                         est_ms=round(ms, 3), act_kb=round(p["act_kb"], 2), lat_source=src, feasible=feas))
    return rows


# ----------------------------------------------------------------------------- space selection
def parse_space(s):
    """'res=64,96;maxw=48' -> dict(res=[64, 96], maxw=48)."""
    d = dict(res=GRID["res"], maxw=max(GRID["width"]))
    for part in filter(None, s.split(";")):
        k, v = part.split("=")
        d[k.strip()] = [int(t) for t in v.split(",")] if k.strip() == "res" else int(v)
    return d


def space_label(sp):
    return f"res={','.join(map(str, sp['res']))};maxw={sp['maxw']}"


def in_space(row, sp):
    return row["res"] in sp["res"] and row["width"] <= sp["maxw"]


def candidate_spaces():
    return [dict(res=r, maxw=w) for r in ([64], [64, 96], [64, 96, 128]) for w in (48, 64)]


def compare_spaces(rows, spaces, min_count=5):
    out = []
    for sp in spaces:
        g = np.array([r["gmacs"] for r in rows if r["feasible"] and in_space(r, sp)])
        out.append(dict(space=space_label(sp), sp=sp, n_total=sum(in_space(r, sp) for r in rows), n_feasible=len(g),
                        mean_gmacs=float(g.mean()) if len(g) else 0.0, p75_gmacs=float(np.percentile(g, 75)) if len(g) else 0.0,
                        max_gmacs=float(g.max()) if len(g) else 0.0))
    ok = [o for o in out if o["n_feasible"] >= min_count] or out
    best = max(ok, key=lambda o: (round(o["mean_gmacs"], 6), round(o["p75_gmacs"], 6), o["n_feasible"], o["n_total"]))
    return out, best


# ----------------------------------------------------------------------------- io helpers
def load_feasible(path):
    """-> (configs list of dicts, metadata dict). Accepts a bare list too."""
    with open(path) as f:
        d = json.load(f)
    if isinstance(d, list):
        return d, {}
    return d["configs"], {k: v for k, v in d.items() if k != "configs"}


def strip(c):
    return {k: int(c[k]) for k in ("width", "depth", "kernel", "res")}


def add_budget_args(ap):
    ap.add_argument("--config", help="JSON with INFER_BUDGET_MS / PI_GMACS / L2_LIMIT_KB / THREADS")
    ap.add_argument("--budget_ms", "--budget-ms", type=float, help=f"INFER_BUDGET_MS (default {DEFAULTS['INFER_BUDGET_MS']})")
    ap.add_argument("--pi_gmacs", "--pi-gmacs", type=float, help=f"PI_GMACS (default {DEFAULTS['PI_GMACS']})")
    ap.add_argument("--l2_kb", "--l2-kb", type=float, help=f"L2_LIMIT_KB (default {DEFAULTS['L2_LIMIT_KB']})")
    ap.add_argument("--threads", type=int, help=f"THREADS (default {DEFAULTS['THREADS']})")
    ap.add_argument("--lut", default="latency_lut.json", help="latency LUT from pi_lut.py (used if it exists)")


def resolve_budgets(a):
    b = dict(DEFAULTS)
    if a.config:
        with open(a.config) as f:
            b.update(json.load(f))
    for k, attr in (("INFER_BUDGET_MS", "budget_ms"), ("PI_GMACS", "pi_gmacs"), ("L2_LIMIT_KB", "l2_kb"), ("THREADS", "threads")):
        if getattr(a, attr) is not None:
            b[k] = getattr(a, attr)
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_budget_args(ap)
    ap.add_argument("--space", default="auto", help="auto | full | 'res=64,96;maxw=48'")
    ap.add_argument("--min_count", type=int, default=5, help="auto: ignore spaces with fewer feasible configs")
    ap.add_argument("--out", default="runs/space")
    a = ap.parse_args()
    b = resolve_budgets(a)
    lut = load_lut(a.lut)
    print(f"budgets: {b}  latency model: {'LUT ' + a.lut if lut else 'MACs / PI_GMACS'}")

    rows = profile_grid(b["INFER_BUDGET_MS"], b["PI_GMACS"], b["L2_LIMIT_KB"], b["THREADS"], lut)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "all_space.csv")
    if os.path.exists(p):
        os.remove(p)
    log = CSVLog(p)
    for r in rows:
        log.write(r)

    cmp_, best = compare_spaces(rows, candidate_spaces(), a.min_count)
    print("\nSpace comparison (feasible models only; MCUNet: prefer higher compute)")
    print(f"{'space':28s} {'total':>5s} {'feas':>5s} {'mean GMACs':>11s} {'p75 GMACs':>10s} {'max GMACs':>10s}")
    for o in cmp_:
        print(f"{o['space']:28s} {o['n_total']:5d} {o['n_feasible']:5d} {o['mean_gmacs']:11.4f} {o['p75_gmacs']:10.4f} {o['max_gmacs']:10.4f}"
              + ("   <- best" if o is best else ""))
    if a.space == "auto":
        sp = best["sp"]
    elif a.space == "full":
        sp = parse_space("")
    else:
        sp = parse_space(a.space)
    feas = [r for r in rows if r["feasible"] and in_space(r, sp)]
    if not feas:
        raise SystemExit("no feasible configuration: relax the budgets")
    g = [r["gmacs"] for r in feas]
    print(f"\nchosen space: {space_label(sp)}  feasible: {len(feas)} / {sum(in_space(r, sp) for r in rows)}"
          f"  GMACs min {min(g):.4f} max {max(g):.4f}  est_ms max {max(r['est_ms'] for r in feas):.1f}")
    for k in ("width", "depth", "kernel", "res"):
        print(f"  {k:6s}: " + "  ".join(f"{v}:{sum(r[k] == v for r in feas)}" for v in GRID[k]))
    out = dict(budgets=b, latency_model="lut" if lut else "macs", space=space_label(sp), comparison=[{k: v for k, v in o.items() if k != "sp"} for o in cmp_],
               configs=[{k: r[k] for k in ("width", "depth", "kernel", "res", "name", "gmacs", "params", "est_ms", "act_kb", "lat_source")} for r in feas])
    atomic_json(out, os.path.join(a.out, "feasible_space.json"))
    print("wrote", os.path.join(a.out, "feasible_space.json"), "and all_space.csv")


if __name__ == "__main__":
    main()
