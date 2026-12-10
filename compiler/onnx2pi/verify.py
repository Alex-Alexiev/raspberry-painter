"""Stage 6: build the generated program, check it against ONNX Runtime on random and real frames, and benchmark."""
import json
import os
import re
import subprocess
import tempfile
import time

import numpy as np


def build(outdir, target="model"):
    subprocess.run(["make", "-s", "-C", outdir, target], check=True)
    return os.path.join(outdir, target)


def load_image(path, shape):
    from PIL import Image
    _, c, h, w = shape
    img = Image.open(path).convert("RGB")
    iw, ih = img.size
    s = min(iw, ih)
    img = img.crop(((iw - s) // 2, (ih - s) // 2, (iw + s) // 2, (ih + s) // 2)).resize((w, h), Image.BOX)
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def ort_session(onnx_path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    return ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])


def debug(outdir, onnx_path, threads=3):
    """Run one random input with every layer dumped and report how far each layer is from the ONNX reference."""
    import onnx
    from onnx.reference import ReferenceEvaluator
    meta = json.load(open(os.path.join(outdir, "meta.json")))
    exe = build(outdir)
    x = np.random.default_rng(100).random(meta["input_shape"], dtype=np.float32)
    model = onnx.load(onnx_path)
    iname = [i.name for i in model.graph.input if i.name not in {t.name for t in model.graph.initializer}][0]
    ref = ReferenceEvaluator(model).run(None, {iname: x}, intermediate=True)
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.bin"), os.path.join(td, "out.bin")
        x.tofile(fi)
        subprocess.run([exe, "--check", fi, fo, "--threads", str(threads), "--dump", td], check=True)
        for k, name in enumerate(meta["dumps"]):
            if name not in ref:
                continue
            r = np.asarray(ref[name], np.float32)
            got = np.fromfile(os.path.join(td, f"{k}.bin"), np.float32)
            if got.size != r.size:
                err = float("inf")
            else:
                rr = r.ravel()
                mism = np.isnan(got) != np.isnan(rr)
                err = float(np.max(np.where(mism, np.inf, np.where(np.isnan(got), 0.0, np.abs(got - rr)))))
            flag = "" if err <= 1e-4 * max(1.0, float(np.nanmax(np.abs(r)))) else "   <-- MISMATCH"
            print(f"  {k:>3} {name[:60]:<60} {list(r.shape)} max|diff| {err:.2e}{flag}")


def verify(outdir, onnx_path, images=(), threads=3, n_random=3, bench=200, atol=1e-4):
    meta = json.load(open(os.path.join(outdir, "meta.json")))
    shape = meta["input_shape"]
    exe = build(outdir)
    sess = ort_session(onnx_path, threads)
    iname = sess.get_inputs()[0].name
    cases = [(f"random {k}", np.random.default_rng(100 + k).random(shape, dtype=np.float32)) for k in range(n_random)]
    if len(shape) == 4 and shape[1] == 3:
        cases += [(os.path.basename(p), load_image(p, shape)) for p in images]
    worst = 0.0
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.bin"), os.path.join(td, "out.bin")
        for label, x in cases:
            x.astype(np.float32).tofile(fi)
            subprocess.run([exe, "--check", fi, fo, "--threads", str(threads)], check=True)
            ref = sess.run(None, {iname: x})[0]
            got = np.fromfile(fo, dtype=np.float32).reshape(ref.shape)
            # NaN must never pass: a NaN where the reference has a value (or vice versa) counts as an infinite error,
            # and max() over NaN would otherwise silently ignore it
            mism = np.isnan(got) != np.isnan(ref)
            err = np.where(np.isnan(got) & np.isnan(ref), 0.0, np.abs(got - ref))
            err = np.where(mism, np.inf, err)
            e = float(np.max(err))
            worst = e if e > worst else worst
            nan_note = f"   NaN: compiled {np.isnan(got).mean():.1%}, reference {np.isnan(ref).mean():.1%}" if np.isnan(got).any() or np.isnan(ref).any() else ""
            print(f"  {label:<24} max |diff| {e:.2e}   mean |diff| {float(np.mean(np.where(mism, 0, err))):.2e}{nan_note}")
    ok = worst <= atol
    print(f"  {'PASS' if ok else 'FAIL'}: max |diff| {worst:.2e} vs ONNX Runtime (tolerance {atol:g})")
    if bench:
        x = np.random.default_rng(0).random(shape, dtype=np.float32)
        for _ in range(20):
            sess.run(None, {iname: x})
        ts = []
        for _ in range(bench):
            t = time.perf_counter()
            sess.run(None, {iname: x})
            ts.append(time.perf_counter() - t)
        ort_ms = float(np.median(ts) * 1e3)
        out = subprocess.run([exe, "--bench", str(bench), "--threads", str(threads)], check=True, capture_output=True, text=True).stdout
        ours = float(re.search(r"median ([\d.]+) ms", out).group(1))
        print(f"  ONNX Runtime: median {ort_ms:.2f} ms;  compiled: median {ours:.2f} ms  ({ort_ms / ours:.2f}x)   [{threads} threads]")
    return ok
