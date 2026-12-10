"""Pi latency estimate for any config, fitted to latencies already measured on the Pi (onnx2pi compiled
backend, 3 threads), so only the final candidates need to be profiled on the device.

  python -m tinynas_u.latency fit --lut latency_lut_compiled.json --roofline roofline_pi.json --out latency_model.json

Model: ms = a * GMACs + b * conv activation traffic (M elements, each conv's input + output) + c * conv count + d,
non-negative coefficients, least squares. On the measured U-Nets it is accurate to about 7-18% (it under-estimates
the wider ones), so the search keeps candidates up to --slack over the budget and the Pi profiling of the final
candidates decides which really fit. (A feature for convs whose weights exceed the 1 MB L2 cache did not help:
three U-Net points cannot identify it.) Training points: every measured original-TinyNAS network (chain style),
the Johnson baseline, and the project's U-Net students (models.Student s / m / l: skips, 16x16 bottleneck).
The fit report includes a hold-out check: fitted on the chain-style networks only, how well it predicts the U-Nets.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

FEATURES = ("gmacs", "act_m", "n_conv", "one")


@torch.no_grad()
def features(model, res):
    model = model.eval()
    st = dict(macs=0, act=0, n=0)

    def hook(mod, inp, out):
        st["macs"] += out[0].numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        st["act"] += inp[0][0].numel() + out[0].numel()
        st["n"] += 1

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    model(torch.zeros(1, 3, res, res))
    for h in hs:
        h.remove()
    return dict(gmacs=st["macs"] / 1e9, act_m=st["act"] / 1e6, n_conv=st["n"], one=1.0)


def vec(f):
    return np.array([f[k] for k in FEATURES], np.float64)


def nnls(A, y):
    try:
        from scipy.optimize import nnls as _nnls
        return _nnls(A, y)[0]
    except ImportError:                         # projected least squares
        x = np.linalg.lstsq(A, y, rcond=None)[0]
        for _ in range(50):
            neg = x < 0
            if not neg.any():
                break
            x[neg] = 0
            free = ~neg
            x[free] = np.linalg.lstsq(A[:, free], y, rcond=None)[0]
            x = np.maximum(x, 0)
        return x


def training_points(lut_path, roofline_path):
    """[(name, kind, features, measured ms)]"""
    from tinynas.common import parse_cfg as parse_chain
    from tinynas.supernet import StaticStudent
    lut = json.load(open(lut_path))["networks"]
    pts = []
    for name, ms in lut.items():
        if name.startswith("w"):
            c = parse_chain(name)
            pts.append((name, "chain", features(StaticStudent(c), c["res"]), ms))
    if "johnson_w32_d3" in lut:
        from tinynas.baselines import build_arch
        net, r, _, _ = build_arch("johnson_w32_d3")
        pts.append(("johnson_w32_d3", "johnson", features(net, r), lut["johnson_w32_d3"]))
    if roofline_path and os.path.exists(roofline_path):
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raspberry-painter
        sys.path.insert(0, os.path.join(repo, "pipeline"))
        from models import Student
        size = {"klein_s": "s", "klein_m": "m", "wood_l": "l"}
        for m in json.load(open(roofline_path))["models"]:
            if m["name"] in size:
                pts.append((m["name"], "unet", features(Student(size[m["name"]]), 64), m["compiled_ms"]))
    return pts


def fit(pts):
    A = np.stack([vec(f) for _, _, f, _ in pts]); y = np.array([ms for *_, ms in pts])
    return nnls(A, y)


def report(coef, pts, label):
    rows = []
    for name, kind, f, ms in pts:
        p = float(vec(f) @ coef)
        rows.append((name, kind, ms, p, (p - ms) / ms * 100))
    err = np.array([r[4] for r in rows])
    print(f"{label}: mean |err| {np.abs(err).mean():.1f}%  max |err| {np.abs(err).max():.1f}%  (n={len(rows)})")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--lut", default="latency_lut_compiled.json")
    f.add_argument("--roofline", default="roofline_pi.json")
    f.add_argument("--out", default="latency_model.json")
    a = ap.parse_args()
    pts = training_points(a.lut, a.roofline)
    chain = [p for p in pts if p[1] == "chain"]
    other = [p for p in pts if p[1] != "chain"]
    c0 = fit(chain)
    print("hold-out check (fit on chain-style only):")
    report(c0, chain, "  chain (train)")
    for name, kind, ms, p, e in report(c0, other, "  U-Net + Johnson (held out)"):
        print(f"    {name:18s} measured {ms:7.2f} ms  predicted {p:7.2f} ms  ({e:+.1f}%)")
    coef = fit(pts)
    print("final fit (all points):", {k: round(float(v), 4) for k, v in zip(FEATURES, coef)})
    rows = report(coef, pts, "  all")
    out = dict(features=list(FEATURES), coef=[float(v) for v in coef], n_points=len(pts),
               holdout=[dict(name=r[0], measured_ms=r[2], predicted_ms=r[3], err_pct=r[4]) for r in report(c0, other, "")],
               points=[dict(name=r[0], kind=r[1], measured_ms=r[2], predicted_ms=r[3], err_pct=r[4]) for r in rows])
    tmp = a.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, a.out)
    print("wrote", a.out)


class LatencyModel:
    def __init__(self, path):
        d = json.load(open(path))
        self.coef = np.array(d["coef"]); assert tuple(d["features"]) == FEATURES

    def __call__(self, model, res):
        return float(vec(features(model, res)) @ self.coef)


if __name__ == "__main__":
    main()


class TableLatency:
    """Latency looked up per config from a table written by latency_table.py (compiled latency, Winograd-aware)."""

    def __init__(self, d):
        self.table, self.winograd = d["table"], d.get("winograd")

    def __call__(self, model, res):
        from .common import cfg_name
        return float(self.table[cfg_name(model.cfg)])


def load_latency(path):
    """A fitted whole-network model (latency.py fit) or a per-config table (latency_table.py), by file content."""
    d = json.load(open(path))
    return TableLatency(d) if d.get("kind") == "table" else LatencyModel(path)
