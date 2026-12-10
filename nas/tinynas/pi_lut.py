"""On-device latency lookup table (section 12).

Step 1, on any machine with torch (GPU node or laptop): export one ONNX model per LUT unit
(enc1 per res/width, enc2 per res/width, residual block per width/kernel, decoder per width), a tiny
"overhead" model, and optionally every whole network:
    python -m tinynas.pi_lut make --out lut_models [--networks all|feasible|none] [--feasible runs/space/feasible_space.json]

Step 2, on the Raspberry Pi (needs only numpy + onnxruntime; copy this file and lut_models/):
    python3 pi_lut.py run --dir lut_models --threads 3 --out latency_lut.json
Run it with the LED-matrix process active (it occupies the 4th core) or pin to cores 0-2:
    taskset -c 0-2 python3 pi_lut.py run --dir lut_models --threads 3

Step 3: copy latency_lut.json back and pass it to space.py / search.py (--lut). space.py uses a whole-
network timing if present, else the sum of unit timings minus the repeated per-run overhead.
"""
import argparse
import json
import os
import platform
import time


# ----------------------------------------------------------------------------- make (torch side)
def make(a):
    import torch
    try:
        from .common import GRID, all_configs, cfg_name
        from .export import onnx_export
        from .space import load_feasible, strip
        from .supernet import StaticStudent, build_unit, fold_bn, unit_specs
        from .baselines import build_arch
    except ImportError:
        from tinynas.baselines import build_arch
        from tinynas.common import GRID, all_configs, cfg_name
        from tinynas.export import onnx_export
        from tinynas.space import load_feasible, strip
        from tinynas.supernet import StaticStudent, build_unit, fold_bn, unit_specs

    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    man = dict(models=[])
    units = {}
    for c in all_configs(GRID):
        for sig, shape in unit_specs(c):
            units[sig] = shape
    for sig, shape in sorted(units.items()):
        m = fold_bn(build_unit(sig)).eval()
        f = f"unit_{sig}.onnx"
        onnx_export(m, torch.rand(1, *shape), os.path.join(a.out, f))
        man["models"].append(dict(kind="unit", key=sig, file=f, shape=[1, *shape]))
    ov = torch.nn.Conv2d(8, 8, 1).eval()
    onnx_export(ov, torch.rand(1, 8, 4, 4), os.path.join(a.out, "overhead.onnx"))
    man["models"].append(dict(kind="overhead", key="overhead", file="overhead.onnx", shape=[1, 8, 4, 4]))
    nets = []
    if a.networks == "all":
        nets = all_configs(GRID)
    elif a.networks == "feasible":
        nets = [strip(c) for c in load_feasible(a.feasible)[0]]
    for c in nets:
        m = fold_bn(StaticStudent(c)).eval()
        f = f"net_{cfg_name(c)}.onnx"
        onnx_export(m, torch.rand(1, 3, c["res"], c["res"]), os.path.join(a.out, f))
        man["models"].append(dict(kind="net", key=cfg_name(c), file=f, shape=[1, 3, c["res"], c["res"]]))
    for name in a.hand.split(","):          # hand-designed baselines, timed as whole networks
        if not name:
            continue
        net, r, _, _ = build_arch(name)
        f = f"net_{name}.onnx"
        onnx_export(fold_bn(net).eval(), torch.rand(1, 3, r, r), os.path.join(a.out, f))
        man["models"].append(dict(kind="net", key=name, file=f, shape=[1, 3, r, r]))
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    print(f"wrote {len(units)} units, 1 overhead model, {len(nets)} networks to {a.out}")


# ----------------------------------------------------------------------------- run (Pi side; numpy + onnxruntime only)
def time_model(path, shape, threads, runs, warmup):
    import numpy as np
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    x = np.random.rand(*shape).astype(np.float32)
    for _ in range(warmup):
        s.run(None, {name: x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        s.run(None, {name: x})
        ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1e3
    return float(np.median(ts)), float(np.percentile(ts, 90))


def run(a):
    import onnxruntime as ort
    with open(os.path.join(a.dir, "manifest.json")) as fh:
        man = json.load(fh)
    lut = dict(threads=a.threads, runs=a.runs, device=platform.platform(), machine=platform.machine(),
               onnxruntime=ort.__version__, created=time.strftime("%Y-%m-%d %H:%M:%S"), units={}, networks={}, p90={})
    for i, m in enumerate(man["models"]):
        if m["kind"] == "net" and a.skip_networks:
            continue
        med, p90 = time_model(os.path.join(a.dir, m["file"]), m["shape"], a.threads, a.runs, a.warmup)
        if m["kind"] == "unit":
            lut["units"][m["key"]] = med
        elif m["kind"] == "net":
            lut["networks"][m["key"]] = med
        else:
            lut["overhead_ms"] = med
        lut["p90"][m["key"]] = p90
        print(f"[{i + 1}/{len(man['models'])}] {m['kind']:8s} {m['key']:22s} median {med:8.3f} ms  p90 {p90:8.3f} ms", flush=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(lut, fh, indent=1)
    os.replace(tmp, a.out)
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("--out", default="lut_models")
    m.add_argument("--networks", default="all", choices=["all", "feasible", "none"])
    m.add_argument("--feasible", default="runs/space_g4/feasible_space.json")
    m.add_argument("--hand", default="johnson_w32_d3,johnson_ds_w32_d3", help="hand-designed nets to time (comma-separated)")
    r = sp.add_parser("run")
    r.add_argument("--dir", default="lut_models")
    r.add_argument("--threads", type=int, default=3)
    r.add_argument("--runs", type=int, default=200)
    r.add_argument("--warmup", type=int, default=20)
    r.add_argument("--skip_networks", action="store_true")
    r.add_argument("--out", default="latency_lut.json")
    a = ap.parse_args()
    make(a) if a.cmd == "make" else run(a)


if __name__ == "__main__":
    main()
