"""Winograd vs direct convolution on the Pi: compile each model with --winograd off / f23 / f43, check it against
ONNX Runtime, time it (3 threads) and profile every layer.  Run on the Pi from this folder:
  taskset -c 0-2 ~/ledenv/bin/python nt_wino_bench.py --models ~/nt_painter/models/klein_s.onnx ... --out ~/nt_painter/nt_wino
Writes <out>/nt_wino_results.json (one entry per model x mode, with per-layer times)."""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def build(job):
    path, mode, out = job
    from nt_onnx2pi import compile_model
    from nt_onnx2pi.verify import build as make
    t = time.time()
    compile_model(path, out, winograd=mode)
    exe = make(out)
    return exe, time.time() - t


def check(exe, path, shape, threads):
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    worst = 0.0
    with tempfile.TemporaryDirectory() as td:
        for seed in (1, 2):
            x = np.random.default_rng(seed).random(shape, dtype=np.float32)
            x.tofile(f"{td}/i.bin")
            subprocess.run([exe, "--check", f"{td}/i.bin", f"{td}/o.bin", "--threads", str(threads)], check=True)
            ref = s.run(None, {s.get_inputs()[0].name: x})[0]
            got = np.fromfile(f"{td}/o.bin", np.float32).reshape(ref.shape)
            if np.isnan(got).any() != np.isnan(ref).any():
                return float("inf")
            worst = max(worst, float(np.nanmax(np.abs(got - ref))))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--modes", default="off,f23,f43")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default=os.path.expanduser("~/nt_painter/nt_wino"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    modes = a.modes.split(",")
    jobs = [(p, m, os.path.join(a.out, "build", f"{os.path.splitext(os.path.basename(p))[0]}__{m}")) for p in a.models for m in modes]
    with ProcessPoolExecutor(2) as ex:
        built = list(ex.map(build, jobs))
    print(f"compiled {len(jobs)} builds", flush=True)
    res_path = os.path.join(a.out, "nt_wino_results.json")
    results = []
    for (path, mode, out), (exe, ctime) in zip(jobs, built):
        meta = json.load(open(os.path.join(out, "meta.json")))
        err = check(exe, path, meta["input_shape"], a.threads)
        time.sleep(2)
        runs = max(20, min(300, int(300 * 0.2e9 / max(meta["macs"], 1))))
        txt = subprocess.run([exe, "--bench", str(runs), "--profile", "--threads", str(a.threads)], check=True,
                             capture_output=True, text=True).stdout
        ms = float(re.search(r"median ([\d.]+) ms", txt).group(1))
        layers = [dict(l, ms=float(m.group(1))) for l, m in zip(meta["layers"], re.finditer(r"^\s+\d+\s+([\d.]+) ms", txt, re.M))]
        thr = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip()
        r = dict(model=os.path.splitext(os.path.basename(path))[0], mode=mode, ms=ms, runs=runs, max_abs_diff=err,
                 gflop=2 * meta["macs"] / 1e9, wino_layers=meta.get("winograd", {}), compile_s=ctime, throttled=thr, layers=layers)
        results.append(r)
        print(f"{r['model']:40s} {mode:4s} {ms:8.2f} ms  max|diff| {err:.1e}  wino {r['wino_layers']}  {thr}", flush=True)
        with open(res_path + ".tmp", "w") as f:
            json.dump(results, f, indent=1)
        os.replace(res_path + ".tmp", res_path)
    print("wrote", res_path)


if __name__ == "__main__":
    main()
