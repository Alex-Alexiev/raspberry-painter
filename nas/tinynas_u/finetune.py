"""Fine-tune one tinynas_u sub-network on its own, starting from its (BN-recalibrated) supernet weights.

  python -m tinynas_u.finetune --ckpt runs/sn_u/supernet_step100000.pt --cfg w128_d2_k5_r96_l2_s1_p1 \
      --out runs/ft_u --steps 20000 --lr 5e-5

Same data, split and loss as train_supernet.py, minus in-place distillation (a single net has no largest
sub-network):  1.0 L1 + 1.0 LPIPS-VGG + 0.1 hinge-GAN + 0.5 noise stability + 2.0 flow temporal loss.
The discriminator starts from the supernet's. Cosine LR over --steps. Val (AlexNet LPIPS, flicker) every
--eval_every steps; at the end val + held-out test, BN-folded .pt + .onnx export, metrics.json.
Resumable (requeue-safe) from <out>/<cfg>/ft.pt.

--scratch 1: random init and a fresh discriminator instead (from-scratch baseline; use --lr 2e-4 --steps 100000).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tinynas.data import GPUBatcher, load_frames, split_by_clip
from tinynas.evaluate import EvalSet, evaluate
from tinynas.export import add_onnx_metadata, onnx_export
from tinynas.recalibrate import recalibrate
from tinynas.space import profile_model

from .common import CSVLog, atomic_json, atomic_torch_save, cfg_name, load_lpips, parse_cfg, pick_device
from .data import VideoBatcher, load_video_pairs
from .latency import load_latency
from .search import load_supernet
from .supernet import UStatic, extract_subnet, fold_bn, resize_input
from .train_supernet import noisy, to64

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))      # pipeline modules (flow, models)
from flow import warp            # noqa: E402
from models import Disc          # noqa: E402


class Wrap(nn.Module):
    """UStatic with the supernet interface used by tinynas.evaluate (takes the 128x128 frame, resizes to R)."""

    def __init__(self, net):
        super().__init__()
        self.net, self.R = net, net.R

    def set_active(self, cfg):
        pass

    def bn_layers(self):
        return [m for m in self.modules() if isinstance(m, nn.BatchNorm2d)]

    def forward(self, x):
        return self.net(resize_input(x, self.R))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--out", default="runs/ft_u")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--w_l1", type=float, default=1.0)
    ap.add_argument("--w_lpips", type=float, default=1.0)
    ap.add_argument("--w_gan", type=float, default=0.1)
    ap.add_argument("--w_stab", type=float, default=0.5)
    ap.add_argument("--w_temp", type=float, default=2.0)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--calib_n", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--latency_model", default="latency_model_u.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scratch", type=int, default=0, help="1 = random init + fresh discriminator")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    dev = pick_device(a.device)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    cfg = parse_cfg(a.cfg); name = cfg_name(cfg)
    out = os.path.join(a.out, name); os.makedirs(out, exist_ok=True)

    sup, ck = load_supernet(a.ckpt, dev)
    vf, sd = ck["args"].get("val_frac", 0.15), ck["args"].get("seed", 0)      # the supernet's split
    fr = load_frames("klein", "train")
    tr, va = split_by_clip(fr, vf, sd)
    stills = GPUBatcher(fr, tr, dev)
    video = VideoBatcher(load_video_pairs(set(np.unique(fr.clip[va]).tolist())), dev)
    ev = EvalSet(fr, va, dev)
    ft = load_frames("klein", "test")
    evt = EvalSet(ft, np.arange(len(ft)), dev)
    calib = stills.X if hasattr(stills, "X") else torch.from_numpy(fr.X[tr]).to(dev).permute(0, 3, 1, 2).contiguous()

    D = Disc().to(dev)
    if a.scratch:
        model = Wrap(UStatic(cfg)).to(dev)
        lr_d = 4e-4
    else:
        recalibrate(sup, cfg, calib, a.calib_n)
        model = Wrap(extract_subnet(sup.float().cpu().eval(), cfg)).to(dev)
        D.load_state_dict(ck["disc"])
        lr_d = 4e-4 * a.lr / ck["args"]["lr"]
    del sup
    opt = torch.optim.Adam(model.parameters(), a.lr)
    optD = torch.optim.Adam(D.parameters(), lr_d, betas=(0.5, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    use_amp = bool(a.amp) and dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    lp_train, lp_eval = load_lpips("vgg", dev), load_lpips("alex", dev)

    ck_path = os.path.join(out, "ft.pt"); step = 0
    if os.path.exists(ck_path):
        c = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"]); D.load_state_dict(c["disc"]); optD.load_state_dict(c["optD"]); step = c["step"]
        print(f"resumed from step {step}", flush=True)

    def save():
        atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                               disc=D.state_dict(), optD=optD.state_dict(), step=step, cfg=cfg, args=vars(a)), ck_path)

    tlog, vlog = CSVLog(os.path.join(out, "train_log.csv")), CSVLog(os.path.join(out, "val_log.csv"))

    def run_eval(es, tag, grid=None):
        model.eval()
        r = evaluate(model, cfg, es, lp_eval, None, grid)
        model.train()
        print(f"{tag} step {step} {name} lpips {r['lpips']:.4f} l1 {r['l1']:.4f} flicker {r['flicker']:.3f}", flush=True)
        return r

    if step == 0:
        r = run_eval(ev, "VAL"); vlog.write(dict(step=0, lpips=r["lpips"], l1=r["l1"], flicker=r["flicker"]))
        rt = run_eval(evt, "TEST"); atomic_json(dict(val=r, test=rt), os.path.join(out, "start_metrics.json"))

    model.train(); t0, acc, n_acc = time.time(), {}, 0
    while step < a.steps:
        nv = a.bs // 2
        x0, x1, yv, flow, mask = video.sample(nv)
        xs, ys = stills.sample(a.bs - nv)
        x, y = torch.cat([x0, xs]), torch.cat([yv, ys])
        opt.zero_grad(set_to_none=True)
        L = {}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            o = model(noisy(x)); o32 = o.float()
            L["l1"] = a.w_l1 * F.l1_loss(o32, y)
            L["lpips"] = a.w_lpips * lp_train(o, y, normalize=True).mean()
            if a.w_stab:
                L["stab"] = a.w_stab * F.l1_loss(model(noisy(x)).float(), o32.detach())
            if a.w_temp:
                o1 = model(noisy(x1)).float()
                L["temp"] = a.w_temp * ((o32[:nv] - warp(o1, flow)).abs() * mask).sum() / (mask.sum() * 3 + 1)
        if a.w_gan:
            with torch.autocast("cuda", enabled=False):
                L["gan"] = -a.w_gan * D(to64(x), o32).mean()
        loss = sum(L.values())
        scaler.scale(loss).backward()
        if a.clip > 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt); scaler.update(); sched.step()
        if a.w_gan:
            x64 = to64(x)
            ld = F.relu(1 - D(x64, y)).mean() + F.relu(1 + D(x64, o32.detach())).mean()
            optD.zero_grad(set_to_none=True); ld.backward(); optD.step()
            L["disc"] = ld
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + v.item()
        step += 1; n_acc += 1
        if step % a.log_every == 0:
            dt = time.time() - t0
            row = dict(step=step, lr=sched.get_last_lr()[0], s_per_step=dt / n_acc, **{k: v / n_acc for k, v in acc.items()})
            tlog.write(row)
            print(f"step {step} " + " ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "step"), flush=True)
            t0, acc, n_acc = time.time(), {}, 0
        if step % a.eval_every == 0 or step == a.steps:
            r = run_eval(ev, "VAL"); vlog.write(dict(step=step, lpips=r["lpips"], l1=r["l1"], flicker=r["flicker"]))
            save(); t0 = time.time()

    # final: val + test, fold BN, export
    rv = run_eval(ev, "VAL", os.path.join(out, "final_val.png"))
    rt = run_eval(evt, "TEST", os.path.join(out, "final_test.png"))
    static = model.net.cpu().float().eval()
    folded = fold_bn(static).eval()
    R = cfg["res"]
    xx = torch.rand(4, 3, R, R)
    with torch.no_grad():
        dfold = (folded(xx) - static(xx)).abs().max().item()
    prof = dict(profile_model(static, R), est_ms=load_latency(a.latency_model)(static, R))
    base = f"tinynas_u_{'scratch' if a.scratch else 'ft'}_{name}"
    atomic_torch_save(dict(cfg=cfg, state_dict=folded.state_dict(), input_res=R, bn_folded=True, **prof), os.path.join(out, base + ".pt"))
    onnx_export(folded, torch.rand(1, 3, R, R), os.path.join(out, base + ".onnx"))
    add_onnx_metadata(os.path.join(out, base + ".onnx"), dict(tinynas_cfg=json.dumps(cfg), input_res=str(R), output_res="64",
                                                             space="tinynas_u", init="scratch" if a.scratch else "supernet", train_steps=str(a.steps)))
    start = json.load(open(os.path.join(out, "start_metrics.json")))
    m = dict(name=name, cfg=cfg, scratch=a.scratch, steps=a.steps, lr=a.lr, fold_max_diff=dfold, **{k: prof.get(k) for k in ("gmacs", "params", "est_ms")},
             start_val_lpips=start["val"]["lpips"], start_test_lpips=start["test"]["lpips"],
             start_val_flicker=start["val"]["flicker"], start_test_flicker=start["test"]["flicker"],
             val_lpips=rv["lpips"], val_l1=rv["l1"], val_flicker=rv["flicker"],
             test_lpips=rt["lpips"], test_l1=rt["l1"], test_flicker=rt["flicker"], onnx=os.path.join(out, base + ".onnx"))
    atomic_json(m, os.path.join(out, "metrics.json"))
    print("FT_RESULT " + json.dumps(m), flush=True)


if __name__ == "__main__":
    main()
