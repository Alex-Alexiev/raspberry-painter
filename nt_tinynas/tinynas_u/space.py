"""Feasible space for tinynas_u: profile all configs of GRID (1680 by default; TINYNAS_U_GRID overrides) (MACs, params, largest activation), estimate Pi latency
with the fitted model (latency.py), keep the configs under the budget (+ slack, see latency.py).

  python -m tinynas_u.space --latency_model latency_model.json --budget_ms 50 --slack 0.2 --out runs/nt_space_u
"""
import argparse
import collections
import os

from tinynas.space import profile_model

from .common import CSVLog, GRID, KEYS, all_configs, atomic_json, cfg_name
from .latency import load_latency
from .supernet import UStatic


def profile_grid(lat, budget_ms, slack):
    rows = []
    for c in all_configs():
        m = UStatic(c)
        p = profile_model(m, c["res"])
        ms = lat(m, c["res"])
        rows.append(dict(**c, name=cfg_name(c), gmacs=round(p["gmacs"], 5), params=p["params"], act_kb=round(p["act_kb"], 2),
                         est_ms=round(ms, 3), feasible=ms <= budget_ms * (1 + slack)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latency_model", default="latency_model.json")
    ap.add_argument("--budget_ms", type=float, default=50.0)
    ap.add_argument("--slack", type=float, default=0.2, help="keep configs up to budget * (1 + slack); Pi profiling decides")
    ap.add_argument("--out", default="runs/nt_space_u")
    a = ap.parse_args()
    lat = load_latency(a.latency_model)
    rows = profile_grid(lat, a.budget_ms, a.slack)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, "all_space.csv")
    if os.path.exists(p):
        os.remove(p)
    log = CSVLog(p)
    for r in rows:
        log.write(r)
    feas = [r for r in rows if r["feasible"]]
    print(f"budget {a.budget_ms} ms (+{a.slack:.0%} slack): {len(feas)} / {len(rows)} configs feasible")
    for k in KEYS:
        cnt = collections.Counter(r[k] for r in feas)
        print(f"  {k:9s}: " + "  ".join(f"{v}:{cnt.get(v, 0)}" for v in GRID[k]))
    style = collections.Counter((r["levels"], r["skip"]) for r in feas)
    print("  styles (levels, skip): " + "  ".join(f"{s}:{n}" for s, n in sorted(style.items())))
    atomic_json(dict(budgets=dict(INFER_BUDGET_MS=a.budget_ms, slack=a.slack, THREADS=3), latency_model=os.path.abspath(a.latency_model), grid=GRID,
                     configs=[{k: r[k] for k in (*KEYS, "name", "gmacs", "params", "est_ms", "act_kb")} for r in feas]),
                os.path.join(a.out, "feasible_space.json"))
    print("wrote", os.path.join(a.out, "feasible_space.json"))


if __name__ == "__main__":
    main()
