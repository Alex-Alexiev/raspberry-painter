"""Time a 4-step rectified-flow sample with an nt_dit step model (ONNX Runtime, CPU). Run on the Pi:
  pip install onnxruntime numpy
  python3 nt_dit_bench.py nt_dit_s_step.onnx [--threads 4] [--steps 4] [--runs 3]"""
import argparse, time
import numpy as np, onnxruntime as ort

ap = argparse.ArgumentParser(); ap.add_argument("onnx"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--steps", type=int, default=4); ap.add_argument("--runs", type=int, default=3)
a = ap.parse_args()
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
s = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
cam = np.random.uniform(-1, 1, (1, 3, 64, 64)).astype(np.float32)


def sample():                       # Euler on the rectified-flow ODE, noise (t=1) -> image (t=0)
    x = np.random.randn(1, 3, 64, 64).astype(np.float32); ts = np.linspace(1, 0, a.steps + 1, dtype=np.float32)
    for i in range(a.steps):
        v = s.run(None, {"xt": x, "cam": cam, "t": ts[i:i + 1]})[0]; x = x + (ts[i + 1] - ts[i]) * v
    return x


sample()                            # warm-up
st = []
for _ in range(a.runs):
    t0 = time.perf_counter(); sample(); st.append(time.perf_counter() - t0)
print(f"{a.onnx}: threads {a.threads}, {a.steps} steps -> {np.median(st):.2f} s/frame (median of {a.runs}), {np.median(st) / a.steps:.3f} s/step")
