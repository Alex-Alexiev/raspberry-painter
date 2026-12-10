"""Per-layer Pi latency model for nt_onnx2pi (3 threads), fitted on per-layer profiles measured on the Pi
(nt_compiler/nt_wino_bench.py: 11 models x direct / Winograd builds, 792 layers). A network's latency is the sum over
the layers the compiler actually generates for it (so it follows the compiler's Winograd choices).
Features follow how each kernel works:
  direct conv:  padded MACs (output channels rounded up to 8), output pixels, weight bytes re-read per output row,
                all / thread balance, and a constant (convs with < 8 output channels have their own coefficients)
  winograd:     GEMM MACs (tiles * N^2 * CI * CO_pad), input-transform work (tiles * CI * N^3), output-transform work
                (tiles * CO * N^2 * M), transformed-weight bytes re-read per tile row, all / thread balance over tile
                rows, and a constant
  other layers: bytes moved and a constant
thread balance = rows / (3 * ceil(rows / 3)): rows are split statically over 3 threads."""
import math
import numpy as np

T = 3
WINO = {"F2_3": (2, 4), "F4_3": (4, 6), "F2_5": (2, 6)}   # (M, N)


def kind(l):
    k = l["kernel"]
    if k.startswith("winograd"):
        return "wino_" + k.split()[1]
    if k.startswith("conv2d"):
        if l["w_shape"] and l["w_shape"][1] < 4:
            return "conv_thin"                         # e.g. the RGB input conv: scalar channel loop
        if l["w_shape"][0] < 8:
            return "conv_co_small"                     # e.g. the 3-channel output conv: one partial channel block
        return "conv_s2" if l["stride"] and l["stride"][0] == 2 else "conv"
    return "move"


def balance(rows):
    return rows / (T * math.ceil(rows / T))


def features(l):
    k = kind(l)
    oh, ow = l["out_shape"][2], l["out_shape"][3]
    if k.startswith("wino"):
        m, n = WINO[k[5:]]
        co, ci = l["w_shape"][0], l["w_shape"][1]
        tiles = (oh // m) * (ow // m)
        b = balance(oh // m)
        cop = 8 * math.ceil(co / 8)
        wbytes = (oh // m) * n * n * ci * cop * 4          # transformed weights are re-read once per tile row
        return k, [tiles * n * n * ci * cop / 1e6 / b, tiles * ci * n ** 3 / 1e6 / b, tiles * co * n * n * m / 1e6 / b,
                   wbytes / 1e6 / b, 1.0]
    if k.startswith("conv"):
        co, ci, kh, kw = l["w_shape"]
        cop = 8 * math.ceil(co / 8)
        b = balance(oh)
        wbytes = oh * kh * kw * ci * cop * 4               # weights are re-read once per output row
        macs = oh * ow * (cop if k != "conv_co_small" else co) * ci * kh * kw
        return k, [macs / 1e6 / b, oh * ow / 1e6 / b, wbytes / 1e6 / b, 1.0]
    return k, [l["bytes"] / 1e6, 1.0]


def fit(builds):
    by = {}
    for b in builds.values():
        for l in b["layers"]:
            k, f = features(l)
            by.setdefault(k, ([], []))
            by[k][0].append(f); by[k][1].append(l["ms"])
    coef = {}
    for k, (A, y) in by.items():
        A, y = np.array(A), np.array(y)
        try:
            from scipy.optimize import nnls
            c = nnls(A, y)[0]
        except ImportError:
            c = np.maximum(np.linalg.lstsq(A, y, rcond=None)[0], 0)
        coef[k] = c.tolist()
    return coef


def predict_layer(l, coef):
    k, f = features(l)
    return float(np.dot(coef[k], f))


def predict(layers, coef):
    return sum(predict_layer(l, coef) for l in layers)
