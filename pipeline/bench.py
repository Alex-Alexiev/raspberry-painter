"""CPU latency of each student via ONNX Runtime at 64x64 (and AdaIN architecture for reference)."""
import torch, numpy as np, onnxruntime as ort, time, json, sys
from models import Student, SIZES
def bench(path, shape, threads, n=300):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]); feeds = {i.name: np.random.rand(*[d if isinstance(d, int) else 1 for d in i.shape]).astype(np.float32) for i in s.get_inputs()}
    for _ in range(20): s.run(None, feeds)
    ts = []
    for _ in range(n): t = time.perf_counter(); s.run(None, feeds); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3)
def macs(m, x):
    tot = 0
    def hook(mod, i, o):
        nonlocal tot; tot += o.numel() / o.shape[1] * mod.weight.numel() / 1  # out HxW * (Cout*Cin/g*k*k)
    hs = [l.register_forward_hook(hook) for l in m.modules() if isinstance(l, torch.nn.Conv2d)]
    m(x); [h.remove() for h in hs]; return tot
res = {}
for k in SIZES:
    m = Student(k).eval(); x = torch.rand(1, 3, 64, 64)
    torch.onnx.export(m, x, f"ckpt/arch_{k}.onnx", opset_version=17, dynamo=False)
    res[k] = dict(params=sum(p.numel() for p in m.parameters()), mmacs=macs(m, x) / 1e6, ms_1t=bench(f"ckpt/arch_{k}.onnx", None, 1), ms_3t=bench(f"ckpt/arch_{k}.onnx", None, 3))
    print(k, res[k], flush=True)
json.dump(res, open("out/bench.json", "w"), indent=1)
