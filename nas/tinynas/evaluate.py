"""Evaluation of a sub-network (section 9): LPIPS (AlexNet) + L1 vs. teacher at 64x64, flicker ratio,
MACs / params / est_ms, and a PNG grid (input | teacher | student).

  python -m tinynas.evaluate --ckpt runs/sn/supernet.pt --cfg w24_d3_k3_r96 [--split val|test] [--out DIR]

Flicker = mean |out_t+1 - out_t| over consecutive frames of each clip, divided by the same quantity for
the teacher on those frames (< 1: more stable than the teacher). Stills (single-frame clips) do not
contribute. In the klein train pool, consecutive teacher frames are 4 input frames apart; in the
held-out test split they are adjacent.
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from .common import cfg_name, load_lpips, parse_cfg, pick_device
from .data import consecutive_pairs, load_frames, split_by_clip
from .recalibrate import recalibrate
from .space import est_latency, load_lut, profile
from .supernet import Supernet, resize_input


class EvalSet:
    """A split held on the device: X uint8 (N,3,128,128), Y uint8 (N,3,64,64), consecutive pairs."""

    def __init__(self, fr, idx, device):
        idx = np.asarray(idx)
        sub = fr.subset(idx)
        self.X = torch.from_numpy(sub.X).to(device).permute(0, 3, 1, 2).contiguous()
        self.Y = torch.from_numpy(sub.Y).to(device).permute(0, 3, 1, 2).contiguous()
        self.pairs = torch.from_numpy(consecutive_pairs(sub)).to(device)
        # 8 frames for the PNG grid: spread over the set, deterministic
        self.grid_idx = np.linspace(0, len(sub) - 1, 8).round().astype(int)
        self.device = device

    def __len__(self):
        return len(self.X)


@torch.no_grad()
def predict(model, cfg, X, bs=200):
    outs = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].float() / 255
        outs.append(model(resize_input(x, cfg["res"])).float().clamp(0, 1))
    return torch.cat(outs)


@torch.no_grad()
def evaluate(model, cfg, ev: EvalSet, lp, costs=None, grid_path=None, bs=200):
    """Assumes the model is already recalibrated for cfg and in eval mode."""
    model.set_active(cfg)
    out = predict(model, cfg, ev.X, bs)
    y = ev.Y.float() / 255
    lps = torch.cat([lp(out[i:i + bs], y[i:i + bs], normalize=True).flatten() for i in range(0, len(out), bs)])
    r = dict(name=cfg_name(cfg), **cfg, lpips=lps.mean().item(), l1=(out - y).abs().mean().item())
    if len(ev.pairs):
        a, b = ev.pairs[:, 0], ev.pairs[:, 1]
        ds = (out[b] - out[a]).abs().mean().item()
        dt = (y[b] - y[a]).abs().mean().item()
        r.update(flicker=ds / max(dt, 1e-8), flicker_student=ds * 255, flicker_teacher=dt * 255)
    else:
        r.update(flicker=float("nan"), flicker_student=float("nan"), flicker_teacher=float("nan"))
    if costs is not None:
        r.update({k: costs[k] for k in ("gmacs", "params", "est_ms") if k in costs})
    if grid_path:
        save_grid(ev.X[ev.grid_idx], ev.Y[ev.grid_idx], out[ev.grid_idx], grid_path)
    return r


def save_grid(x, y, o, path):
    """Rows = frames; columns = input (128) | teacher (64 -> 128 nearest) | student (64 -> 128 nearest)."""
    up = lambda t: torch.nn.functional.interpolate(t, scale_factor=2, mode="nearest")
    x = x.float() / 255 if x.dtype == torch.uint8 else x
    y = y.float() / 255 if y.dtype == torch.uint8 else y
    rows = torch.cat([x, up(y), up(o)], 3)                  # (8, 3, 128, 384)
    img = torch.cat(list(rows), 1)                           # (3, 8*128, 384)
    a = (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(a).save(path)


def costs_for(cfg, feasible=None, pi_gmacs=2.0, lut=None, threads=3):
    """Cost entry from feasible_space.json if present, else profile on the fly."""
    for c in feasible or []:
        if all(int(c[k]) == cfg[k] for k in ("width", "depth", "kernel", "res")):
            return c
    p = profile(cfg)
    p["est_ms"], _ = est_latency(cfg, p["gmacs"], pi_gmacs, lut, threads)
    return p


def load_supernet(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = Supernet(**ck["hparams"]).to(device)
    m.load_state_dict(ck["model"])
    return m.eval(), ck


def build_eval_sets(data, split, device, val_frac=0.15, seed=0):
    """-> (calibration X uint8 on device, EvalSet). Calibration always uses training-split images."""
    fr = load_frames(data, "train")
    tr, va = split_by_clip(fr, val_frac, seed)
    calib = torch.from_numpy(fr.X[tr]).to(device).permute(0, 3, 1, 2).contiguous()
    if split == "test":
        ft = load_frames(data, "test")
        ev = EvalSet(ft, np.arange(len(ft)), device)
    else:
        ev = EvalSet(fr, va, device)
    return calib, ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", action="append", required=True, help="e.g. w24_d3_k3_r96 (repeatable)")
    ap.add_argument("--data", default="klein")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--feasible", default=None, help="feasible_space.json for est_ms (default: from checkpoint dir)")
    ap.add_argument("--lut", default="latency_lut.json")
    ap.add_argument("--calib_n", type=int, default=500)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    model, ck = load_supernet(a.ckpt, dev)
    feas = ck.get("feasible", [])
    if a.feasible:
        from .space import load_feasible
        feas = load_feasible(a.feasible)[0]
    calib, ev = build_eval_sets(a.data, a.split, dev, ck["args"].get("val_frac", 0.15), ck["args"].get("seed", 0))
    lp = load_lpips("alex", dev)
    out = a.out or os.path.join(os.path.dirname(a.ckpt), f"eval_{a.split}")
    res = []
    for s in a.cfg:
        cfg = parse_cfg(s)
        recalibrate(model, cfg, calib, a.calib_n)
        r = evaluate(model, cfg, ev, lp, costs_for(cfg, feas, lut=load_lut(a.lut)), os.path.join(out, f"grid_{cfg_name(cfg)}.png"))
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}))
        res.append(r)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
