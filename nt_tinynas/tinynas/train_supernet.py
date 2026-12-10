"""Sandwich-rule distillation training of the elastic supernet over the feasible space (section 7).

  python -m tinynas.train_supernet --feasible runs/space/feasible_space.json --out runs/nt_sn_klein [--steps 30000]

Each step: one batch (loaded at 128), then forward/backward for 4 sub-networks with gradient
accumulation and one Adam step: largest (most MACs), smallest (fewest MACs), 2 uniform samples.
  L_s = 1.0 L1(y_s, t) + 0.5 LPIPS(y_s, t)
      + 0.5 L1(y_s, y_largest.detach())                       (in-place distillation, non-largest only)
      + 0.2 L1(f_s(x'), shift(f_s(x)).detach())               (stability; x' = noisy, 1-2 px shifted x)
Every --eval_every steps: BN-recalibrate + evaluate largest, smallest and 2 fixed middle configs on the
validation clips, log to val_log.csv, save the checkpoint (resumable; safe for preemptible jobs).
"""
import argparse
import math
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from .common import CSVLog, atomic_torch_save, cfg_name, load_lpips, pick_device
from .data import GPUBatcher, load_frames, split_by_clip
from .evaluate import EvalSet, evaluate
from .recalibrate import recalibrate
from .space import load_feasible, strip
from .supernet import Supernet


def shift(t, dx, dy):
    """Translate content by (dx, dy) pixels (right/down positive) with replicate padding."""
    p = max(abs(dx), abs(dy))
    if p == 0:
        return t
    H, W = t.shape[-2:]
    t = F.pad(t, (p, p, p, p), mode="replicate")
    return t[..., p - dy:p - dy + H, p - dx:p - dx + W]


def noisy(x):
    return (x + torch.randn_like(x) * 0.02 * torch.rand(len(x), 1, 1, 1, device=x.device)).clamp(0, 1)


def pick_eval_configs(feas):
    by = sorted(feas, key=lambda c: c["gmacs"])
    n = len(by)
    named = dict(smallest=by[0], mid1=by[n // 3], mid2=by[(2 * n) // 3], largest=by[-1])
    return {k: strip(v) for k, v in named.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feasible", default="runs/space/feasible_space.json")
    ap.add_argument("--data", default="klein", help="klein | png:<dir>")
    ap.add_argument("--out", default="runs/nt_sn_klein")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n_random", type=int, default=2, help="uniformly sampled sub-networks per step")
    ap.add_argument("--w_l1", type=float, default=1.0)
    ap.add_argument("--w_lpips", type=float, default=0.5)
    ap.add_argument("--w_distill", type=float, default=0.5)
    ap.add_argument("--stab", type=int, default=1, help="stability loss on/off")
    ap.add_argument("--w_stab", type=float, default=0.2)
    ap.add_argument("--lpips_net", default="vgg", help="LPIPS backbone for the training loss (eval always uses alex)")
    ap.add_argument("--kernel_transform", type=int, default=0, help="OFA 9x9 transform for K=3 (enable if K=3 is poor)")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--clip", type=float, default=0.0, help="grad-norm clip, 0 = off")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--calib_n", type=int, default=500)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--keep_at", default="", help="comma-separated steps at which to keep a copy supernet_stepNNNNNN.pt")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    dev = pick_device(a.device)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    os.makedirs(a.out, exist_ok=True)
    feas, meta = load_feasible(a.feasible)
    feas_cfgs = [strip(c) for c in feas]
    largest = strip(max(feas, key=lambda c: c["gmacs"]))
    smallest = strip(min(feas, key=lambda c: c["gmacs"]))
    eval_cfgs = pick_eval_configs(feas)
    cost = {cfg_name(strip(c)): c for c in feas}
    print(f"feasible configs: {len(feas)}  largest {cfg_name(largest)}  smallest {cfg_name(smallest)}", flush=True)

    fr = load_frames(a.data, "train")
    tr, va = split_by_clip(fr, a.val_frac, a.seed)
    train = GPUBatcher(fr, tr, dev)
    ev = EvalSet(fr, va, dev)
    print(f"train frames {len(train)}  val frames {len(ev)}  val consecutive pairs {len(ev.pairs)}", flush=True)

    hp = dict(max_width=max(c["width"] for c in feas_cfgs), max_depth=max(c["depth"] for c in feas_cfgs),
              max_kernel=max(c["kernel"] for c in feas_cfgs), kernel_transform=bool(a.kernel_transform))
    model = Supernet(**hp).to(dev)
    print("supernet", hp, "params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    use_amp = bool(a.amp) and dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    lp_train = load_lpips(a.lpips_net, dev)
    lp_eval = load_lpips("alex", dev)

    ck_path = os.path.join(a.out, "supernet.pt")
    step = 0
    if a.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); step = ck["step"]
        print(f"resumed from step {step}", flush=True)

    def save():
        atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                               step=step, hparams=hp, args=vars(a), feasible=feas, budgets=meta.get("budgets"),
                               eval_cfgs=eval_cfgs), ck_path)

    tlog, vlog = CSVLog(os.path.join(a.out, "train_log.csv")), CSVLog(os.path.join(a.out, "val_log.csv"))

    def run_eval():
        te = time.time()
        for tag, c in eval_cfgs.items():
            recalibrate(model, c, train.X, a.calib_n)
            r = evaluate(model, c, ev, lp_eval, cost[cfg_name(c)],
                         os.path.join(a.out, "grids", f"step{step:06d}_{tag}.png") if tag in ("largest", "smallest") else None)
            vlog.write(dict(step=step, which=tag, **{k: r[k] for k in ("name", "lpips", "l1", "flicker", "gmacs", "params", "est_ms")}))
            print(f"VAL step {step} {tag:8s} {r['name']:16s} lpips {r['lpips']:.4f} l1 {r['l1']:.4f} flicker {r['flicker']:.3f}", flush=True)
        print(f"EVAL_TIME step {step} {time.time() - te:.1f}s", flush=True)
        model.train()

    def sub_loss(c, x, y, y_large=None):
        model.set_active(c)
        L = {}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(noisy(x))
            o32 = out.float()
            L["l1"] = a.w_l1 * F.l1_loss(o32, y)
            L["lpips"] = a.w_lpips * lp_train(out, y, normalize=True).mean()
            if y_large is not None:
                L["distill"] = a.w_distill * F.l1_loss(o32, y_large)
            if a.stab:
                dx, dy = 0, 0
                while dx == 0 and dy == 0:
                    dx, dy = random.randint(-2, 2), random.randint(-2, 2)
                o2 = model(shift(noisy(x), 2 * dx, 2 * dy)).float()     # 2 px at 128 input = 1 px at 64 output
                ref = shift(o32.detach(), dx, dy)
                m = 4
                L["stab"] = a.w_stab * F.l1_loss(o2[..., m:-m, m:-m], ref[..., m:-m, m:-m])
        return out.detach().float(), L

    keep_at = {int(s) for s in a.keep_at.split(",") if s.strip()}
    model.train()
    t0, acc, n_acc = time.time(), {}, 0
    if step == 0:
        run_eval()
        t0 = time.time()
    while step < a.steps:
        x, y = train.sample(a.bs)
        opt.zero_grad(set_to_none=True)
        cfgs = [largest, smallest] + random.sample(feas_cfgs, min(a.n_random, len(feas_cfgs)))
        y_large = None
        for i, c in enumerate(cfgs):
            out, L = sub_loss(c, x, y, y_large)
            loss = sum(L.values())
            scaler.scale(loss).backward()
            if i == 0:
                y_large = out
            role = "large" if i == 0 else "small" if i == 1 else "rand"
            for k, v in L.items():
                acc[f"{role}_{k}"] = acc.get(f"{role}_{k}", 0.0) + v.item()
            acc["total"] = acc.get("total", 0.0) + loss.item()
        if a.clip > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt); scaler.update(); sched.step()
        step += 1; n_acc += 1
        if step % a.log_every == 0:
            nr = max(1, min(a.n_random, len(feas_cfgs)))     # rand_* losses are averaged over the random sub-networks
            dt = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
            row = dict(step=step, lr=sched.get_last_lr()[0], it_s=n_acc / dt, s_per_step=dt / n_acc, gpu_mem_gb=mem,
                       **{k: v / n_acc / (nr if k.startswith("rand_") else 1) for k, v in acc.items()})
            tlog.write(row)
            print(f"step {step} " + " ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "step"), flush=True)
            t0, acc, n_acc = time.time(), {}, 0
        if step % a.eval_every == 0 or step == a.steps or step in keep_at:
            run_eval()
            save()
            if step in keep_at:
                shutil.copyfile(ck_path, os.path.join(a.out, f"supernet_step{step:06d}.pt"))
                print(f"kept checkpoint at step {step}", flush=True)
            t0 = time.time()
    save()
    print("done; checkpoint", ck_path, flush=True)


if __name__ == "__main__":
    main()
