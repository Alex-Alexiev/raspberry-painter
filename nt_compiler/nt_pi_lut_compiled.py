"""Latency LUT for TinyNAS measured with the nt_onnx2pi compiled backend (same JSON format as tinynas/pi_lut.py).
On the Pi, after copying lut_models/ from `python -m tinynas.pi_lut make --networks all`:
  python3 nt_pi_lut_compiled.py --dir lut_models --threads 3 --out latency_lut_compiled.json
Compiles every whole network (3 in parallel), checks each against ONNX Runtime on one random input, then times
them one at a time. Units are not needed: space.py/search.py prefer whole-network timings."""
import argparse
import json
import os
import platform
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def build_one(args):
    path, out = args
    from nt_onnx2pi import compile_model
    from nt_onnx2pi.verify import build
    compile_model(path, out)
    return build(out)


def check(exe, path, shape, threads):
    import onnxruntime as ort
    import tempfile
    x = np.random.default_rng(1).random(shape, dtype=np.float32)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    ref = s.run(None, {s.get_inputs()[0].name: x})[0]
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.bin"), os.path.join(td, "out.bin")
        x.tofile(fi)
        subprocess.run([exe, "--check", fi, fo, "--threads", str(threads)], check=True)
        return float(np.abs(np.fromfile(fo, np.float32).reshape(ref.shape) - ref).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="lut_models")
    ap.add_argument("--build", default=os.path.expanduser("~/nt_painter/build_lut"))
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=3, help="parallel compiles")
    ap.add_argument("--out", default="latency_lut_compiled.json")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dir, "manifest.json")))
    nets = [m for m in man["models"] if m["kind"] == "net"]
    jobs = [(os.path.join(a.dir, m["file"]), os.path.join(a.build, m["key"])) for m in nets]
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        exes = list(ex.map(build_one, jobs))
    print(f"compiled {len(exes)} networks in {time.time() - t0:.0f} s", flush=True)
    lut = dict(threads=a.threads, runs=a.runs, device=platform.platform(), machine=platform.machine(),
               backend="nt_onnx2pi", created=time.strftime("%Y-%m-%d %H:%M:%S"), units={}, networks={}, p90={},
               overhead_ms=0.0, max_abs_err={})
    for i, (m, exe) in enumerate(zip(nets, exes)):
        err = check(exe, os.path.join(a.dir, m["file"]), m["shape"], a.threads)
        txt = subprocess.run([exe, "--bench", str(a.runs), "--threads", str(a.threads)], check=True,
                             capture_output=True, text=True).stdout
        med = float(re.search(r"median ([\d.]+) ms", txt).group(1))
        p90 = float(re.search(r"p90 ([\d.]+) ms", txt).group(1))
        lut["networks"][m["key"]], lut["p90"][m["key"]], lut["max_abs_err"][m["key"]] = med, p90, err
        print(f"[{i + 1}/{len(nets)}] {m['key']:22s} median {med:8.3f} ms  p90 {p90:8.3f} ms  max|diff| vs ORT {err:.1e}", flush=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(lut, fh, indent=1)
    os.replace(tmp, a.out)
    print("wrote", a.out, "| worst max|diff|", max(lut["max_abs_err"].values()))


if __name__ == "__main__":
    main()
