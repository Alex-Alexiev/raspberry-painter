"""Roofline data for the Pi: compile each model, benchmark it (compiled, per layer, and with ONNX Runtime) and write
nt_roofline.json with FLOPs, bytes and achieved GFLOP/s.  Run on the Pi from this folder:
  python3 nt_roofline.py --models ~/nt_painter/models/{klein_s,klein_m}.onnx --threads 3 --out nt_roofline.json
FLOPs = 2 x conv/matmul MACs. Bytes = what each layer reads and writes (activations + weights) with no cache reuse
between layers: an upper bound on memory traffic, so the plotted intensity is a lower bound."""
import argparse, json, os, re, subprocess, time
import numpy as np
from nt_onnx2pi import compile_model
from nt_onnx2pi.verify import build, ort_session

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--runs", type=int, default=100)
ap.add_argument("--build", default=os.path.expanduser("~/nt_painter/build"))
ap.add_argument("--out", default="nt_roofline.json")
a = ap.parse_args()
res = []
for path in a.models:
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(a.build, name)
    compile_model(path, out)
    exe = build(out)
    meta = json.load(open(os.path.join(out, "meta.json")))
    runs = max(5, min(a.runs, int(a.runs * 2e8 / max(meta["macs"], 1))))
    txt = subprocess.run([exe, "--bench", str(runs), "--profile", "--threads", str(a.threads)], check=True,
                         capture_output=True, text=True).stdout
    ms = float(re.search(r"median ([\d.]+) ms", txt).group(1))
    layer_ms = [float(m.group(1)) for m in re.finditer(r"^\s+\d+\s+([\d.]+) ms", txt, re.M)]
    sess = ort_session(path, a.threads)
    x = np.random.default_rng(0).random(meta["input_shape"], dtype=np.float32)
    iname = sess.get_inputs()[0].name
    for _ in range(5):
        sess.run(None, {iname: x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); sess.run(None, {iname: x}); ts.append(time.perf_counter() - t)
    ort_ms = float(np.median(ts) * 1e3)
    layers = [dict(l, ms=m) for l, m in zip(meta["layers"], layer_ms)]
    total_bytes = sum(l["bytes"] for l in meta["layers"])
    r = dict(name=name, macs=meta["macs"], flops=2 * meta["macs"], bytes=total_bytes, weight_bytes=meta["weight_bytes"],
             arena_bytes=meta["arena_bytes"], compiled_ms=ms, ort_ms=ort_ms, runs=runs, layers=layers)
    res.append(r)
    print(f"{name:<34} {r['flops'] / 1e9:7.3f} GFLOP  {total_bytes / 1e6:8.2f} MB  AI {r['flops'] / total_bytes:6.1f}  "
          f"compiled {ms:8.2f} ms ({r['flops'] / ms / 1e6:5.1f} GFLOP/s)  ORT {ort_ms:8.2f} ms ({r['flops'] / ort_ms / 1e6:5.1f} GFLOP/s)", flush=True)
json.dump(dict(threads=a.threads, models=res), open(a.out, "w"), indent=1)
