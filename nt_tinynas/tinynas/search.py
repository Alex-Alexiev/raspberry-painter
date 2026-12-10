"""One-shot search over the trained supernet under the latency budget (section 10).

  python -m tinynas.search --ckpt runs/nt_sn_klein/supernet.pt [--budget_ms 50 --lut latency_lut.json]

1. Recalibrate BN + evaluate (val LPIPS) every feasible config if there are <= --exhaustive_max of them,
   otherwise --n_eval random ones.
2. If not exhaustive: fit a quality predictor (ridge or small MLP on one-hot width/depth/kernel/res),
   report held-out Pearson/Spearman correlation, then evolutionary search (population 50, 20
   generations, mutation + crossover) for the best predicted LPIPS with est_ms <= budget; the best
   predicted candidates are then evaluated for real.
3. Outputs in --out: pareto.csv (all evaluated configs, est_ms vs LPIPS, Pareto flag), pareto.png,
   top3.json with real (recalibrated) metrics, PNG grids of the top 3, and their held-out test metrics.
"""
import argparse
import json
import os
import random

import numpy as np
import torch

from .common import GRID, KEYS, CSVLog, atomic_json, cfg_name, load_lpips, pick_device
from .evaluate import EvalSet, build_eval_sets, evaluate, load_supernet
from .data import load_frames
from .recalibrate import recalibrate
from .space import add_budget_args, est_latency, load_feasible, load_lut, profile, resolve_budgets, strip


def encode(c):
    v = []
    for k in KEYS:
        v += [1.0 if c[k] == g else 0.0 for g in GRID[k]]
    return np.array(v, np.float32)


class Ridge:
    def __init__(self, lam=1e-2):
        self.lam = lam

    def fit(self, X, y):
        Xb = np.c_[X, np.ones(len(X))]
        self.w = np.linalg.solve(Xb.T @ Xb + self.lam * np.eye(Xb.shape[1]), Xb.T @ y)
        return self

    def predict(self, X):
        return np.c_[X, np.ones(len(X))] @ self.w


class MLP:
    def __init__(self, hidden=64, epochs=2000, seed=0):
        self.hidden, self.epochs, self.seed = hidden, epochs, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.mu, self.sd = float(y.mean()), float(y.std() + 1e-8)
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.hidden), torch.nn.ReLU(), torch.nn.Linear(self.hidden, 1))
        opt = torch.optim.Adam(self.net.parameters(), 1e-2, weight_decay=1e-4)
        Xt, yt = torch.from_numpy(X), torch.from_numpy(((y - self.mu) / self.sd).astype(np.float32))[:, None]
        for _ in range(self.epochs):
            opt.zero_grad(); loss = ((self.net(Xt) - yt) ** 2).mean(); loss.backward(); opt.step()
        return self

    def predict(self, X):
        with torch.no_grad():
            return self.net(torch.from_numpy(X)).numpy()[:, 0] * self.sd + self.mu


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def pareto_mask(ms, q):
    """Lower est_ms and lower LPIPS are both better."""
    order = np.lexsort((q, ms))
    best, mask = np.inf, np.zeros(len(ms), bool)
    for i in order:
        if q[i] < best:
            mask[i], best = True, q[i]
    return mask


def evolve(feasible, score, pop=50, gens=20, mut_p=0.3, parents=0.5, seed=0):
    """Maximise score(cfg) over a finite feasible set (the latency constraint is the set itself)."""
    rng = random.Random(seed)
    keyset = {cfg_name(c): c for c in feasible}

    def valid(c):
        return cfg_name(c) in keyset

    def mutate(c):
        for _ in range(50):
            n = {k: (rng.choice(GRID[k]) if rng.random() < mut_p else c[k]) for k in KEYS}
            if valid(n):
                return n
        return dict(c)

    def cross(a, b):
        for _ in range(50):
            n = {k: rng.choice([a[k], b[k]]) for k in KEYS}
            if valid(n):
                return n
        return dict(a)

    P = [dict(c) for c in rng.sample(feasible, min(pop, len(feasible)))]
    seen = {}
    for g in range(gens):
        for c in P:
            seen.setdefault(cfg_name(c), (score(c), c))
        P = sorted(P, key=lambda c: -seen[cfg_name(c)][0])
        top = P[:max(2, int(parents * pop))]
        kids = []
        while len(kids) < pop - len(top):
            kids.append(mutate(rng.choice(top)) if rng.random() < 0.5 else cross(*rng.sample(top, 2)))
        P = top + kids
        print(f"  gen {g:2d}: best predicted score {seen[cfg_name(P[0])][0]:.5f} ({cfg_name(P[0])})", flush=True)
    return [c for _, c in sorted(seen.values(), key=lambda t: -t[0])]


def plot(rows, path, budget):
    ms = np.array([r["est_ms"] for r in rows]); q = np.array([r["lpips"] for r in rows]); par = np.array([r["pareto"] for r in rows])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=130)
        ax.scatter(ms[~par], q[~par], s=14, c="#9aa5b1", label="evaluated")
        o = np.argsort(ms[par])
        ax.plot(ms[par][o], q[par][o], "-o", ms=4, c="#1f6feb", label="Pareto front")
        ax.axvline(budget, ls="--", c="#cf222e", lw=1, label=f"budget {budget:g} ms")
        for r in sorted(rows, key=lambda r: r["lpips"])[:3]:
            ax.annotate(r["name"], (r["est_ms"], r["lpips"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("estimated Pi latency (ms, 3 threads)"); ax.set_ylabel("val LPIPS (alex) vs teacher, lower is better")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(path); plt.close(fig)
    except ImportError:
        from PIL import Image, ImageDraw
        W, H, m = 640, 440, 50
        img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
        x0, x1, y0, y1 = 0, max(ms.max(), budget) * 1.05, q.min() * 0.97, q.max() * 1.03
        px = lambda a, b: (m + (a - x0) / (x1 - x0) * (W - 2 * m), H - m - (b - y0) / (y1 - y0) * (H - 2 * m))
        d.rectangle([m, m, W - m, H - m], outline="black")
        bx = px(budget, y0)[0]; d.line([bx, m, bx, H - m], fill="red")
        for a, b, p in zip(ms, q, par):
            X, Y = px(a, b); d.ellipse([X - 3, Y - 3, X + 3, Y + 3], fill="blue" if p else "gray")
        d.text((W // 2 - 60, H - 30), "est ms (Pi)", fill="black"); d.text((5, 20), f"LPIPS {y0:.3f}-{y1:.3f}", fill="black")
        img.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--feasible", default=None, help="feasible_space.json (default: the one stored in the checkpoint)")
    add_budget_args(ap)
    ap.add_argument("--data", default="klein")
    ap.add_argument("--out", default=None)
    ap.add_argument("--exhaustive_max", type=int, default=200)
    ap.add_argument("--n_eval", type=int, default=150)
    ap.add_argument("--predictor", default="ridge", choices=["ridge", "mlp"])
    ap.add_argument("--pop", type=int, default=50)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--verify_top", type=int, default=10, help="non-exhaustive: real-evaluate this many best predicted")
    ap.add_argument("--calib_n", type=int, default=500)
    ap.add_argument("--test", type=int, default=1, help="also evaluate every evaluated config on the held-out test split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = pick_device(a.device)
    random.seed(a.seed); np.random.seed(a.seed)

    model, ck = load_supernet(a.ckpt, dev)
    feas = load_feasible(a.feasible)[0] if a.feasible else ck["feasible"]
    b = resolve_budgets(a)
    lut = load_lut(a.lut)
    # recompute est_ms with current budgets / LUT and drop configs the supernet cannot represent
    cands = []
    for c in feas:
        c = strip(c)
        if c["width"] > model.max_width or c["depth"] > model.max_depth or c["kernel"] > model.max_kernel:
            continue
        p = profile(c)
        ms, src = est_latency(c, p["gmacs"], b["PI_GMACS"], lut, b["THREADS"])
        if ms <= b["INFER_BUDGET_MS"] and p["act_kb"] <= b["L2_LIMIT_KB"]:
            cands.append(dict(**c, name=cfg_name(c), gmacs=p["gmacs"], params=p["params"], est_ms=ms, act_kb=p["act_kb"], lat_source=src))
    if not cands:
        raise SystemExit("no feasible configuration under the current budgets")
    print(f"feasible configs under budget {b['INFER_BUDGET_MS']} ms: {len(cands)}  (latency: {'LUT' if lut else 'MACs'})", flush=True)

    out = a.out or os.path.join(os.path.dirname(a.ckpt), "search")
    os.makedirs(out, exist_ok=True)
    args0 = ck["args"]
    calib, ev = build_eval_sets(a.data, "val", dev, args0.get("val_frac", 0.15), args0.get("seed", 0))
    lp = load_lpips("alex", dev)
    cost = {c["name"]: c for c in cands}
    results = {}
    evt = None
    if a.test:
        ft = load_frames(a.data, "test")
        evt = EvalSet(ft, np.arange(len(ft)), dev)

    def real(c):
        n = cfg_name(c)
        if n not in results:
            recalibrate(model, strip(c), calib, a.calib_n)
            r = evaluate(model, strip(c), ev, lp, cost[n])
            if evt is not None:      # same recalibrated BN stats, held-out test split
                t = evaluate(model, strip(c), evt, lp, None)
                r.update(test_lpips=t["lpips"], test_l1=t["l1"], test_flicker=t["flicker"])
            results[n] = r
            print(f"  eval {n:16s} est {r['est_ms']:6.1f} ms  GMACs {r['gmacs']:.4f}  lpips {r['lpips']:.4f}  flicker {r['flicker']:.3f}", flush=True)
        return results[n]

    exhaustive = len(cands) <= a.exhaustive_max
    pred_info = None
    if exhaustive:
        print(f"exhaustive: evaluating all {len(cands)} feasible configs", flush=True)
        for c in cands:
            real(c)
    else:
        sample = random.sample(cands, min(a.n_eval, len(cands)))
        print(f"evaluating {len(sample)} random configs for the predictor", flush=True)
        for c in sample:
            real(c)
        X = np.stack([encode(c) for c in sample]); y = np.array([results[cfg_name(c)]["lpips"] for c in sample])
        perm = np.random.permutation(len(X)); k = int(0.8 * len(X)); tr, te = perm[:k], perm[k:]
        P = Ridge if a.predictor == "ridge" else MLP
        pm = P().fit(X[tr], y[tr]); ph = pm.predict(X[te])
        pred_info = dict(predictor=a.predictor, n_train=int(k), n_test=int(len(te)),
                         pearson=float(np.corrcoef(ph, y[te])[0, 1]), spearman=spearman(ph, y[te]))
        print(f"predictor held-out: pearson {pred_info['pearson']:.3f}  spearman {pred_info['spearman']:.3f}", flush=True)
        pm = P().fit(X, y)
        ranked = evolve(cands, lambda c: -float(pm.predict(encode(c)[None])[0]), a.pop, a.gens, seed=a.seed)
        for c in ranked[:a.verify_top]:
            real(cost[cfg_name(c)])

    rows = sorted(results.values(), key=lambda r: r["est_ms"])
    par = pareto_mask(np.array([r["est_ms"] for r in rows]), np.array([r["lpips"] for r in rows]))
    for r, p in zip(rows, par):
        r["pareto"] = bool(p)
    pp = os.path.join(out, "pareto.csv")
    if os.path.exists(pp):
        os.remove(pp)
    log = CSVLog(pp)
    for r in rows:
        log.write({k: r.get(k, "") for k in ("name", "width", "depth", "kernel", "res", "est_ms", "gmacs", "params", "lpips", "l1", "flicker",
                                              "test_lpips", "test_l1", "test_flicker", "pareto")})
    plot(rows, os.path.join(out, "pareto.png"), b["INFER_BUDGET_MS"])

    top = sorted(rows, key=lambda r: r["lpips"])[:3]
    for i, r in enumerate(top):
        c = strip(r)
        recalibrate(model, c, calib, a.calib_n)
        evaluate(model, c, ev, lp, None, os.path.join(out, f"top{i + 1}_{r['name']}_val.png"))
        if evt is not None:
            t = evaluate(model, c, evt, lp, None, os.path.join(out, f"top{i + 1}_{r['name']}_test.png"))
            r["test"] = {k: t[k] for k in ("lpips", "l1", "flicker", "flicker_student", "flicker_teacher")}
    atomic_json(dict(budgets=b, latency_model="lut" if lut else "macs", exhaustive=exhaustive, n_feasible=len(cands),
                     n_evaluated=len(results), predictor=pred_info, top3=top), os.path.join(out, "top3.json"))
    print("\nTop 3 by real val LPIPS (after BN recalibration):")
    for i, r in enumerate(top):
        t = r.get("test", {})
        print(f"  {i + 1}. {r['name']:16s} est {r['est_ms']:5.1f} ms  GMACs {r['gmacs']:.4f}  params {r['params']}  "
              f"val lpips {r['lpips']:.4f}  flicker {r['flicker']:.3f}" + (f"  | test lpips {t['lpips']:.4f} flicker {t['flicker']:.3f}" if t else ""))
    print("wrote", out)


if __name__ == "__main__":
    main()
