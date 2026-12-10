"""From-scratch training of one architecture, as a baseline for the supernet.

  python -m tinynas.train_single --arch w32_d3_k5_r96 --out runs/nt_scratch [--steps 100000]
  python -m tinynas.train_single --arch johnson_w32_d3 ...   /   --arch johnson_ds_w32_d3 ...

Same data, split, optimiser (Adam 2e-4, cosine), batch 32, AMP, step count and losses as the supernet:
  1.0 L1 + 0.5 LPIPS(VGG) + 0.2 stability. There is no in-place distillation term, because a single net has
  no "largest" sub-network to distil from.
BN uses its own running statistics (momentum 0.1); there are no shared weights, so no recalibration is needed.
Writes <out>/<arch>/: model.pt (resumable), val_log.csv, train_log.csv, metrics.json (final val + test,
GMACs, params, est_ms), a BN-folded ONNX with the config in its metadata, and PNG grids.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .baselines import Fixed, build_arch
from .common import CSVLog, atomic_json, atomic_torch_save, load_lpips, pick_device
from .data import GPUBatcher, load_frames, split_by_clip
from .evaluate import EvalSet, evaluate
from .space import est_latency, est_latency_named, load_lut, profile_model
from .supernet import fold_bn
from .train_supernet import noisy, shift


def costs(name, net, res, cfg, kind, lut):
    p = profile_model(net, res)
    est = lambda g: (est_latency(cfg, p["gmacs"], g)[0] if kind == "tinynas" else est_latency_named(name, p["gmacs"], g)[0])
    r = dict(gmacs=p["gmacs"], params=p["params"], act_kb=p["act_kb"], est_ms_g4=est(4.0), est_ms_g2=est(2.0))
    if lut is not None:
        ms, src = est_latency(cfg, p["gmacs"], 4.0, lut) if kind == "tinynas" else est_latency_named(name, p["gmacs"], 4.0, lut)
        r["est_ms_lut"] = ms if src != "macs" else float("nan")
    r["est_ms"] = r["est_ms_g4"]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--out", default="runs/nt_scratch")
    ap.add_argument("--data", default="klein")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w_l1", type=float, default=1.0)
    ap.add_argument("--w_lpips", type=float, default=0.5)
    ap.add_argument("--stab", type=int, default=1)
    ap.add_argument("--w_stab", type=float, default=0.2)
    ap.add_argument("--lpips_net", default="vgg")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--lut", default="latency_lut.json")
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    dev = pick_device(a.device)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    out = os.path.join(a.out, a.arch)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "metrics.json")):
        print(f"{a.arch}: metrics.json exists, nothing to do"); return

    net, res, cfg, kind = build_arch(a.arch)
    c = costs(a.arch, net, res, cfg, kind, load_lut(a.lut))
    model = Fixed(net, res).to(dev)
    print(f"{a.arch} ({kind}) res {res}  GMACs {c['gmacs']:.4f}  params {c['params']}  est_ms@4 {c['est_ms_g4']:.1f}", flush=True)

    fr = load_frames(a.data, "train")
    tr, va = split_by_clip(fr, a.val_frac, a.seed)
    train = GPUBatcher(fr, tr, dev)
    ev = EvalSet(fr, va, dev)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    use_amp = bool(a.amp) and dev.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    lp_train, lp_eval = load_lpips(a.lpips_net, dev), load_lpips("alex", dev)

    ck_path, step = os.path.join(out, "model.pt"), 0
    if a.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"]); step = ck["step"]
        print(f"resumed from step {step}", flush=True)

    def save():
        atomic_torch_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                               step=step, arch=a.arch, res=res, cfg=cfg, kind=kind, args=vars(a)), ck_path)

    tlog, vlog = CSVLog(os.path.join(out, "train_log.csv")), CSVLog(os.path.join(out, "val_log.csv"))

    def run_eval():
        model.eval()
        r = evaluate(model, cfg, ev, lp_eval, c)
        vlog.write(dict(step=step, name=a.arch, lpips=r["lpips"], l1=r["l1"], flicker=r["flicker"]))
        print(f"VAL step {step} {a.arch} lpips {r['lpips']:.4f} l1 {r['l1']:.4f} flicker {r['flicker']:.3f}", flush=True)
        model.train()
        return r

    if step == 0:
        run_eval()
    model.train()
    t0, acc, n_acc = time.time(), {}, 0
    while step < a.steps:
        x, y = train.sample(a.bs)
        opt.zero_grad(set_to_none=True)
        L = {}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            o = model(noisy(x))
            o32 = o.float()
            L["l1"] = a.w_l1 * F.l1_loss(o32, y)
            L["lpips"] = a.w_lpips * lp_train(o, y, normalize=True).mean()
            if a.stab:
                dx, dy = 0, 0
                while dx == 0 and dy == 0:
                    dx, dy = random.randint(-2, 2), random.randint(-2, 2)
                o2 = model(shift(noisy(x), 2 * dx, 2 * dy)).float()
                ref = shift(o32.detach(), dx, dy)
                L["stab"] = a.w_stab * F.l1_loss(o2[..., 4:-4, 4:-4], ref[..., 4:-4, 4:-4])
        loss = sum(L.values())
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        step += 1; n_acc += 1
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + v.item()
        if step % a.log_every == 0:
            dt = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
            row = dict(step=step, lr=sched.get_last_lr()[0], s_per_step=dt / n_acc, gpu_mem_gb=mem, **{k: v / n_acc for k, v in acc.items()})
            tlog.write(row)
            if step % (10 * a.log_every) == 0:
                print(f"{a.arch} step {step} " + " ".join(f"{k} {v:.4g}" for k, v in row.items() if k != "step"), flush=True)
            t0, acc, n_acc = time.time(), {}, 0
        if step % a.eval_every == 0 or step == a.steps:
            run_eval(); save(); t0 = time.time()
    save()

    # final metrics: val + held-out test, grids, BN-folded ONNX export
    model.eval()
    rv = evaluate(model, cfg, ev, lp_eval, c, os.path.join(out, "grid_val.png"))
    ft = load_frames(a.data, "test")
    rt = evaluate(model, cfg, EvalSet(ft, np.arange(len(ft)), dev), lp_eval, None, os.path.join(out, "grid_test.png"))
    m = dict(arch=a.arch, kind=kind, res=res, steps=step, **{k: v for k, v in c.items()},
             val_lpips=rv["lpips"], val_l1=rv["l1"], val_flicker=rv["flicker"],
             test_lpips=rt["lpips"], test_l1=rt["l1"], test_flicker=rt["flicker"],
             **({k: cfg[k] for k in ("width", "depth", "kernel")} if kind == "tinynas" else {}))
    try:
        from .export import add_onnx_metadata, onnx_export
        folded = fold_bn(net.cpu()).eval()
        p = os.path.join(out, f"nt_scratch_{a.arch}.onnx")
        onnx_export(folded, torch.rand(1, 3, res, res), p)
        add_onnx_metadata(p, dict(arch=a.arch, input_res=str(res), output_res="64"))
        m["onnx"] = p
    except Exception as e:      # export is a convenience; never lose the metrics because of it
        print("ONNX export failed:", e, flush=True)
    atomic_json(m, os.path.join(out, "metrics.json"))
    print("FINAL", json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)


if __name__ == "__main__":
    main()
