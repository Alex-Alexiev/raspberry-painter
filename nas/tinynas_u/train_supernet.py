"""Sandwich training of the chain + U-Net supernet with the U-Net students' loss (pipeline/train_klein.py).

  python -m tinynas_u.train_supernet --feasible runs/space_u/feasible_space.json --out runs/sn_u --steps 60000

Each step samples the largest, the smallest and --n_random random feasible configs. Half the batch is video pairs
(with flow), half stills / video teacher frames (horizontally flipped at random). For each sub-network s:
  L_s = 1.0 L1(y_s, t) + 1.0 LPIPS-VGG(y_s, t)
      + 0.1 hinge-GAN (conditional PatchGAN, models.Disc)
      + 0.5 L1(f_s(noisy x), y_s.detach())                       (noise stability, as pipeline/train_klein.py)
      + 2.0 masked L1(y_s(t), warp(y_s(t+1), flow))              (flow temporal loss on the video half)
      + 0.5 L1(y_s, y_largest.detach())                          (in-place distillation, non-largest only)
The discriminator is updated once per step on all sampled sub-networks' outputs. BN-recalibrated validation of
four fixed configs every --eval_every steps; resumable checkpoints (safe for preemption / requeue).
"""
import argparse
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from tinynas.data import GPUBatcher, load_frames, split_by_clip
from tinynas.evaluate import EvalSet, evaluate
from tinynas.recalibrate import recalibrate

from .common import CSVLog, atomic_torch_save, cfg_name, load_lpips, pick_device, strip
from .data import VideoBatcher, load_video_pairs
from .supernet import USupernet

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # raspberry-painter
sys.path.insert(0, os.path.join(REPO, "pipeline"))      # pipeline modules (flow, models)
from flow import warp            # noqa: E402  (project code)
from models import Disc          # noqa: E402


def noisy(x):
    return (x + torch.randn_like(x) * 0.02 * torch.rand(len(x), 1, 1, 1, device=x.device)).clamp(0, 1)


def to64(x):
    return F.interpolate(x, size=(64, 64), mode="area")


def load_feasible(path):
    import json
    with open(path) as f:
        d = json.load(f)
    return d["configs"], {k: v for k, v in d.items() if k != "configs"}


def pick_eval_configs(feas):
    """Largest and smallest, plus the largest of each style (levels x skip) not already chosen."""
    by = sorted(feas, key=lambda c: c["gmacs"])
    named = dict(smallest=by[0], largest=by[-1])
    for lv in (1, 2):
        for sk in (0, 1):
            cs = [c for c in by if c["levels"] == lv and c["skip"] == sk]
            if cs:
                named[f"l{lv}s{sk}"] = cs[len(cs) // 2]
    return {k: strip(v) for k, v in named.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feasible", default="runs/space_u/feasible_space.json")
    ap.add_argument("--out", default="runs/sn_u")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=32, help="half video pairs, half stills")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--betas", default="0.9,0.999", help="Adam betas (pipeline/train_klein.py: 0.5,0.99)")
    ap.add_argument("--sched", default="cosine", choices=["cosine", "onecycle"], help="onecycle = pipeline/train_klein.py OneCycleLR")
    ap.add_argument("--pct_start", type=float, default=0.05)
    ap.add_argument("--n_random", type=int, default=2)
    ap.add_argument("--w_l1", type=float, default=1.0)
    ap.add_argument("--w_lpips", type=float, default=1.0)
    ap.add_argument("--w_gan", type=float, default=0.1)
    ap.add_argument("--w_stab", type=float, default=0.5)
    ap.add_argument("--w_temp", type=float, default=2.0)
    ap.add_argument("--w_distill", type=float, default=0.5)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--calib_n", type=int, default=500)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--keep_at", default="")
    ap.add_argument("--max_steps_this_run", type=int, default=0, help="stop (after saving) once this many steps ran; 0 = no limit")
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

    fr = load_frames("klein", "train")
    tr, va = split_by_clip(fr, a.val_frac, a.seed)
    stills = GPUBatcher(fr, tr, dev)
    video = VideoBatcher(load_video_pairs(set(np.unique(fr.clip[va]).tolist())), dev)
    ev = EvalSet(fr, va, dev)
    print(f"train frames {len(stills)}  video pairs {len(video)}  val frames {len(ev)}", flush=True)

    hp = dict(max_width=max(c["width"] for c in feas_cfgs), max_depth=max(c["depth"] for c in feas_cfgs),
              max_kernel=max(c["kernel"] for c in feas_cfgs))
    model = USupernet(**hp).to(dev)
    D = Disc().to(dev)
    print("supernet", hp, "params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.Adam(model.parameters(), a.lr, betas=tuple(float(b) for b in a.betas.split(",")))
    optD = torch.optim.Adam(D.parameters(), 4e-4, betas=(0.5, 0.99))
    if a.sched == "onecycle":    # exactly pipeline/train_klein.py's schedule (incl. its default momentum cycling)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=a.pct_start)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    use_amp = bool(a.amp) and dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    lp_train = load_lpips("vgg", dev)
    lp_eval = load_lpips("alex", dev)

    ck_path = os.path.join(a.out, "supernet.pt")
    step = 0
    if a.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); D.load_state_dict(ck["disc"]); optD.load_state_dict(ck["optD"]); step = ck["step"]
        print(f"resumed from step {step}", flush=True)

    def save():
        atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                               disc=D.state_dict(), optD=optD.state_dict(), step=step, hparams=hp, args=vars(a), feasible=feas,
                               budgets=meta.get("budgets"), eval_cfgs=eval_cfgs, space="tinynas_u"), ck_path)

    tlog, vlog = CSVLog(os.path.join(a.out, "train_log.csv")), CSVLog(os.path.join(a.out, "val_log.csv"))

    def run_eval():
        te = time.time()
        for tag, c in eval_cfgs.items():
            recalibrate(model, c, stills.X, a.calib_n)
            r = evaluate(model, c, ev, lp_eval, cost[cfg_name(c)],
                         os.path.join(a.out, "grids", f"step{step:06d}_{tag}.png") if tag in ("largest", "smallest") else None)
            r["name"] = cfg_name(c)          # tinynas.evaluate names configs without the style fields
            vlog.write(dict(step=step, which=tag, **{k: r[k] for k in ("name", "lpips", "l1", "flicker", "gmacs", "params", "est_ms")}))
            print(f"VAL step {step} {tag:8s} {r['name']:28s} lpips {r['lpips']:.4f} l1 {r['l1']:.4f} flicker {r['flicker']:.3f}", flush=True)
        print(f"EVAL_TIME step {step} {time.time() - te:.1f}s", flush=True)
        model.train()

    def sub_loss(c, x, y, x1, flow, mask, nv, y_large):
        """x: [video half; stills half] at 128, y: teacher at 64; x1/flow/mask: the video half's next frame."""
        model.set_active(c)
        L = {}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(noisy(x)); o32 = out.float()
            L["l1"] = a.w_l1 * F.l1_loss(o32, y)
            L["lpips"] = a.w_lpips * lp_train(out, y, normalize=True).mean()
            if y_large is not None:
                L["distill"] = a.w_distill * F.l1_loss(o32, y_large)
            if a.w_stab:
                L["stab"] = a.w_stab * F.l1_loss(model(noisy(x)).float(), o32.detach())
            if a.w_temp:
                o1 = model(noisy(x1)).float()
                L["temp"] = a.w_temp * ((o32[:nv] - warp(o1, flow)).abs() * mask).sum() / (mask.sum() * 3 + 1)
        if a.w_gan:
            with torch.autocast("cuda", enabled=False):
                L["gan"] = -a.w_gan * D(to64(x), o32).mean()
        return o32.detach(), L

    keep_at = {int(s) for s in a.keep_at.split(",") if s.strip()}
    model.train()
    t0, acc, n_acc, ran = time.time(), {}, 0, 0
    if step == 0:
        run_eval(); t0 = time.time()
    while step < a.steps:
        nv = a.bs // 2
        x0, x1, yv, flow, mask = video.sample(nv)
        xs, ys = stills.sample(a.bs - nv)
        x, y = torch.cat([x0, xs]), torch.cat([yv, ys])
        opt.zero_grad(set_to_none=True)
        cfgs = [largest, smallest] + random.sample(feas_cfgs, min(a.n_random, len(feas_cfgs)))
        y_large, outs = None, []
        for i, c in enumerate(cfgs):
            out, L = sub_loss(c, x, y, x1, flow, mask, nv, y_large)
            loss = sum(L.values())
            scaler.scale(loss).backward()
            outs.append(out)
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
        if a.w_gan:      # one discriminator step on the real pair and every sampled sub-network's output
            x64 = to64(x)
            ld = F.relu(1 - D(x64, y)).mean() + sum(F.relu(1 + D(x64, o)).mean() for o in outs) / len(outs)
            optD.zero_grad(set_to_none=True); ld.backward(); optD.step()
            acc["disc"] = acc.get("disc", 0.0) + ld.item()
        step += 1; n_acc += 1; ran += 1
        if step % a.log_every == 0:
            nr = max(1, min(a.n_random, len(feas_cfgs)))
            dt = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
            row = dict(step=step, lr=sched.get_last_lr()[0], it_s=n_acc / dt, s_per_step=dt / n_acc, gpu_mem_gb=mem,
                       **{k: v / n_acc / (nr if k.startswith("rand_") else 1) for k, v in acc.items()})
            tlog.write(row)
            print(f"step {step} " + " ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "step"), flush=True)
            t0, acc, n_acc = time.time(), {}, 0
        if step % a.eval_every == 0 or step == a.steps or step in keep_at:
            run_eval(); save()
            if step in keep_at:
                shutil.copyfile(ck_path, os.path.join(a.out, f"supernet_step{step:06d}.pt"))
                print(f"kept checkpoint at step {step}", flush=True)
            t0 = time.time()
        if a.max_steps_this_run and ran >= a.max_steps_this_run:
            save(); print(f"stopping after {ran} steps this run (step {step})", flush=True)
            return
    save()
    print("done; checkpoint", ck_path, flush=True)


if __name__ == "__main__":
    main()
