"""Stages 4 and 5: pick a kernel template for every layer, fill in its exact sizes, and emit C++.
Output directory: model.cpp (one call per layer), model.h, weights.bin (packed weights and index tables,
linked into the binary with .incbin), layers.txt (the layer list), the runtime headers and a Makefile.
"""
import json
import os
import shutil

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from . import wino
from .layout import BINARY, UNARY
from .memory import ALIAS_OPS

F32, I32 = np.float32, np.int32
ACT_ID = {None: 0, "relu": 1, "sigmoid": 2, "tanh": 3, "leaky": 4, "clip": 5, "hsig": 6, "hswish": 7}
UNARY_ID = {"Relu": 1, "Sigmoid": 2, "Tanh": 3, "LeakyRelu": 4, "Clip": 5, "HardSigmoid": 6, "HardSwish": 7,
            "Erf": 20, "Sqrt": 21, "Exp": 22, "Log": 23, "Abs": 24, "Neg": 25, "Reciprocal": 26, "Elu": 27,
            "Softplus": 28, "Floor": 29, "Ceil": 30, "Gelu": 31, "Pow": 33, "Sin": 34, "Cos": 35, "Softsign": 36,
            "Selu": 37}
BINARY_ID = {"Add": 0, "Sub": 1, "Mul": 2, "Div": 3, "Pow": 4, "Max": 5, "Min": 6, "PRelu": 7}
REDUCE_ID = {"ReduceSum": 0, "ReduceMean": 1, "ReduceMax": 2, "ReduceMin": 3, "ReduceProd": 4, "ReduceL1": 5,
             "ReduceL2": 6, "ReduceSumSquare": 7, "ReduceLogSumExp": 8}
DATA_MOVE = {"Transpose", "Slice", "Split", "Gather", "GatherElements", "Expand", "Tile", "Pad", "Resize",
             "DepthToSpace", "SpaceToDepth", "ReverseSequence"}
RUNTIME = os.path.join(os.path.dirname(__file__), "runtime")


def fl(x):
    """C++ float literal."""
    x = float(x)
    if np.isinf(x):
        return "INFINITY" if x > 0 else "-INFINITY"
    return repr(x) + "f" if "e" in repr(x) or "." in repr(x) else repr(x) + ".f"


def dense_strides(shape):
    st, acc = [], 1
    for d in reversed(shape):
        st.append(acc)
        acc *= d
    return st[::-1]


def d6(vals, fill):
    vals = list(vals)
    if len(vals) > 6:
        raise NotImplementedError("tensors of rank > 6")
    return "nt::D6{{" + ",".join(str(int(v)) for v in [fill] * (6 - len(vals)) + vals) + "}}"


class Blob:
    """weights.bin: every constant array, 64-byte aligned."""

    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, arr):
        b = np.ascontiguousarray(arr).tobytes()
        off = self.size
        pad = (-len(b)) % 64
        self.parts.append(b + b"\0" * pad)
        self.size += len(b) + pad
        return off


def parse_winograd(spec):
    """'off' | 'f23' | 'f43' | explicit 'K:VARIANT,...' (e.g. '3:F4_3,5:off') -> {kernel size: variant}."""
    spec = (spec or "off").strip()
    presets = {"off": {}, "f23": {3: "F2_3", 5: "F2_5"}, "f43": {3: "F4_3", 5: "F2_5"}}
    if spec in presets:
        return dict(presets[spec])
    out = {}
    for part in filter(None, spec.split(",")):
        k, v = part.split(":")
        if v.lower() != "off":
            if v not in wino.VARIANTS or wino.info(v)[1] != int(k):
                raise ValueError(f"bad winograd variant {v} for {k}x{k} kernels")
            out[int(k)] = v
    return out


class Gen:
    def __init__(self, g, offsets, arena, winograd=None):
        self.g, self.offsets, self.arena = g, offsets, arena
        self.winograd, self.wino_used = parse_winograd(winograd), {}
        self.blob, self.code, self.rows, self.cache, self.prof, self.prof_meta = Blob(), [], [], {}, [], []

    # ---- operands
    def p(self, name):
        """Pointer expression for a tensor (activation in the arena, or constant in the blob)."""
        t = self.g.t(name)
        if t.const:
            return self.cf(name)
        return f"(A+{self.offsets[self.g.root(name)] + self.g.offset(name)})"

    def cf(self, name_or_arr, dtype=F32):
        if isinstance(name_or_arr, str):
            key = (name_or_arr, np.dtype(dtype).str)
            if key not in self.cache:
                self.cache[key] = self.cf(self.g.t(name_or_arr).value, dtype)
            return self.cache[key]
        off = self.blob.add(np.asarray(name_or_arr).astype(dtype))
        return f"{'F' if dtype == F32 else 'I'}({off})"

    def ps(self, name):
        return self.g.pstride(name)

    def emit(self, line, n, kernel, macs=0):
        self.code.append("  " + line)
        ins = [f"{i}{list(self.g.t(i).shape)}" for i in n.inputs if i is not None and self.g.is_dyn(i)]
        outs = [f"{o}{list(self.g.t(o).shape)}" for o in n.outputs if o]
        self.rows.append((n.op, kernel, ", ".join(ins), ", ".join(outs), self.g.t(n.outputs[0]).layout, macs))

    # ---- dispatch
    def node(self, n):
        g, op = self.g, n.op
        if op in ALIAS_OPS and n.attrs.get("alias"):
            self.rows.append((op, "alias (no code)", n.inputs[0], n.outputs[0], "logical", 0))
            return
        fn = getattr(self, "op_" + op, None)
        if fn is not None and not (op in DATA_MOVE and g.t(n.outputs[0]).layout == "logical"):
            return fn(n)
        if op in UNARY or (op == "Pow" and not g.is_dyn(n.inputs[1]) and g.t(n.inputs[1]).numel == 1):
            return self.unary(n)
        if op in BINARY:
            return self.binary(n)
        if op in REDUCE_ID:
            return self.reduce(n)
        if op in DATA_MOVE:
            return self.data_move(n)
        raise NotImplementedError(f"op {op} ('{n.name}') is not supported")

    @staticmethod
    def act(n):
        a = n.attrs.get("act")
        return (ACT_ID[None], 0.0, 0.0) if a is None else (ACT_ID[a[0]], a[1], a[2])

    # ---- image ops (nhwc)
    def op_Conv(self, n):
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        X, Y = g.t(x), g.t(y)
        W, B, gr = n.attrs["W"], n.attrs["B"], n.attrs["group"]
        co, cig, kh, kw = W.shape
        cog = co // gr
        (sh, sw), (dh, dw), (pt, pl) = n.attrs["s"], n.attrs["d"], n.attrs["pads"]
        ih, iw, oh, ow = X.shape[2], X.shape[3], Y.shape[2], Y.shape[3]
        act, aa, ab = self.act(n)
        res = n.inputs[1] if n.attrs.get("res") else None
        IS, OS, RS = self.ps(x), self.ps(y), (self.ps(res) if res else 0)
        rp = self.p(res) if res else "nullptr"
        macs = oh * ow * co * cig * kh * kw
        common = f"{ih},{iw},{oh},{ow},{kh},{kw},{sh},{sw},{pt},{pl},{dh},{dw},{IS},{OS},{RS},{act},{'true' if res else 'false'}"
        if cig == 1 and cog == 1:
            c4 = (co + 3) // 4 * 4
            wp = np.zeros((kh, kw, c4), F32)
            wp[:, :, :co] = W[:, 0].transpose(1, 2, 0)
            bp = np.zeros(c4, F32)
            bp[:co] = B
            return self.emit(f"nt::dwconv<{co},{common}>(P, {self.p(x)}, {self.cf(wp)}, {self.cf(bp)}, {rp}, {self.p(y)}, {fl(aa)}, {fl(ab)});",
                             n, f"dwconv {kh}x{kw}/{sh}", macs)
        var = self.winograd.get(kh)
        if var and gr == 1 and kh == kw and (sh, sw) == (1, 1) and (dh, dw) == (1, 1) and (pt, pl) == (0, 0):
            m, r, nt = wino.info(var)
            if (cig % 4 == 0 and co % 4 == 0 and cig >= 8 and co >= 8 and oh % m == 0 and ow % m == 0
                    and ih >= oh + kh - 1 and iw >= ow + kw - 1):
                cob = (co + 7) // 8
                U = np.zeros((nt * nt, cob * 8, cig), F32)
                U[:, :co] = wino.transform_weights(W, var)
                U = np.ascontiguousarray(U.reshape(nt * nt, cob, 8, cig).transpose(0, 1, 3, 2))
                bp = np.zeros(cob * 8, F32)
                bp[:co] = B
                self.wino_used[var] = self.wino_used.get(var, 0) + 1
                return self.emit(f"nt::wino_conv<ntw::Wino{var},{cig},{co},{ih},{iw},{oh},{ow},{IS},{OS},{RS},{act},{'true' if res else 'false'}>"
                                 f"(P, {self.p(x)}, {self.cf(U)}, {self.cf(bp)}, {rp}, {self.p(y)}, {fl(aa)}, {fl(ab)});",
                                 n, f"winograd {var} {kh}x{kw}" + (" +res" if res else ""), macs)
        cob = (cog + 7) // 8
        for gi in range(gr):
            wg = np.zeros((cob * 8, kh, kw, cig), F32)
            wg[:cog] = W[gi * cog:(gi + 1) * cog].transpose(0, 2, 3, 1)
            wg = wg.reshape(cob, 8, kh, kw, cig).transpose(0, 2, 3, 4, 1)
            bg = np.zeros(cob * 8, F32)
            bg[:cog] = B[gi * cog:(gi + 1) * cog]
            r = f"{rp}+{gi * cog}" if res else "nullptr"
            self.emit(f"nt::conv2d<{cig},{cog},{common}>(P, {self.p(x)}+{gi * cig}, {self.cf(wg)}, {self.cf(bg)}, {r}, {self.p(y)}+{gi * cog}, {fl(aa)}, {fl(ab)});",
                      n, f"conv2d {kh}x{kw}/{sh}" + (f" group {gi}" if gr > 1 else "") + (" +res" if res else ""), macs // gr)

    def op_ConvTranspose(self, n):
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        X, Y = g.t(x), g.t(y)
        W, B, gr = n.attrs["W"], n.attrs["B"], n.attrs["group"]
        ci, cog, kh, kw = W.shape
        cig = ci // gr
        (sh, sw), (dh, dw), (pt, pl) = n.attrs["s"], n.attrs["d"], n.attrs["pads"]
        act, aa, ab = self.act(n)
        cob = (cog + 7) // 8
        for gi in range(gr):
            wg = np.zeros((cig, cob * 8, kh, kw), F32)
            wg[:, :cog] = W[gi * cig:(gi + 1) * cig]
            wg = wg.reshape(cig, cob, 8, kh, kw).transpose(1, 3, 4, 0, 2)
            bg = np.zeros(cob * 8, F32)
            bg[:cog] = B[gi * cog:(gi + 1) * cog]
            self.emit(f"nt::convT<{cig},{cog},{X.shape[2]},{X.shape[3]},{Y.shape[2]},{Y.shape[3]},{kh},{kw},{sh},{sw},{pt},{pl},{dh},{dw},"
                      f"{self.ps(x)},{self.ps(y)},{act}>(P, {self.p(x)}+{gi * cig}, {self.cf(wg)}, {self.cf(bg)}, {self.p(y)}+{gi * cog}, {fl(aa)}, {fl(ab)});",
                      n, f"convT {kh}x{kw}/{sh}", X.shape[2] * X.shape[3] * ci * cog * kh * kw // 1)

    def _pool(self, n, mode):
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        X, Y = g.t(x), g.t(y)
        if len(n.outputs) > 1 and n.outputs[1] and g.consumers().get(n.outputs[1]):
            raise NotImplementedError("MaxPool Indices output")
        kh, kw = n.attrs["kernel_shape"]
        sh, sw = n.attrs.get("strides", [1, 1])
        dh, dw = n.attrs.get("dilations", [1, 1])
        pads = list(n.attrs.get("pads", [0, 0, 0, 0]))
        ap = n.attrs.get("auto_pad", "NOTSET")
        ih, iw, oh, ow = X.shape[2], X.shape[3], Y.shape[2], Y.shape[3]
        if ap in ("SAME_UPPER", "SAME_LOWER"):
            for i, (o, s, k, d, inn) in enumerate(((oh, sh, kh, dh, ih), (ow, sw, kw, dw, iw))):
                total = max((o - 1) * s + (k - 1) * d + 1 - inn, 0)
                pads[i] = total // 2 if ap == "SAME_UPPER" else total - total // 2
                pads[i + 2] = total - pads[i]
        elif ap == "VALID":
            pads = [0, 0, 0, 0]
        if mode != 0 and (dh, dw) != (1, 1):
            raise NotImplementedError("dilated AveragePool")
        if mode != 0 and n.attrs.get("count_include_pad", 0):
            mode = 2
        self.emit(f"nt::pool2d<{X.shape[1]},{ih},{iw},{oh},{ow},{kh},{kw},{sh},{sw},{pads[0]},{pads[1]},{pads[2]},{pads[3]},{dh},{dw},"
                  f"{self.ps(x)},{self.ps(y)},{mode}>(P, {self.p(x)}, {self.p(y)});", n, f"{'max' if mode == 0 else 'avg'}pool {kh}x{kw}/{sh}")

    def op_MaxPool(self, n):
        self._pool(n, 0)

    def op_AveragePool(self, n):
        self._pool(n, 1)

    def _gpool(self, n, mode):
        x = n.inputs[0]
        X = self.g.t(x)
        self.emit(f"nt::gpool<{X.shape[1]},{X.shape[2] * X.shape[3]},{self.ps(x)},{mode}>(P, {self.p(x)}, {self.p(n.outputs[0])});",
                  n, "global pool")

    def op_GlobalAveragePool(self, n):
        self._gpool(n, 1)

    def op_GlobalMaxPool(self, n):
        self._gpool(n, 0)

    def op_Resize(self, n):
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        X, Y = g.t(x), g.t(y)
        mode = n.attrs.get("mode", "nearest")
        ctm = n.attrs.get("coordinate_transformation_mode", "half_pixel")
        if n.attrs.get("antialias", 0):
            raise NotImplementedError("Resize with antialias")
        if ctm == "tf_crop_and_resize":
            raise NotImplementedError("Resize tf_crop_and_resize")
        scales = None
        if g.opset >= 11 or n.op != "Resize":
            sc = n.inputs[2] if len(n.inputs) > 2 else None
            sz = n.inputs[3] if len(n.inputs) > 3 else None
            if sz and g.t(sz).numel:
                scales = [Y.shape[i] / X.shape[i] for i in range(4)]
            elif sc and g.t(sc).numel:
                scales = [float(v) for v in g.t(sc).value]
        else:
            scales = [float(v) for v in g.t(n.inputs[1]).value]
        if scales is None:
            scales = [Y.shape[i] / X.shape[i] for i in range(4)]
        if "axes" in n.attrs:
            raise NotImplementedError("Resize with axes")
        tabs = [resize_coords(Y.shape[2 + i], X.shape[2 + i], scales[2 + i], ctm, mode, n.attrs.get("nearest_mode", "round_prefer_floor"))
                for i in range(2)]
        C, (oh, ow), iw = X.shape[1], Y.shape[2:], X.shape[3]
        if mode == "nearest":
            self.emit(f"nt::resize_nearest<{C},{oh},{ow},{iw},{self.ps(x)},{self.ps(y)}>(P, {self.p(x)}, {self.p(y)}, "
                      f"{self.cf(tabs[0], I32)}, {self.cf(tabs[1], I32)});", n, f"resize nearest ({ctm})")
        else:
            (ya, yb, wy), (xa, xb, wx) = tabs
            self.emit(f"nt::resize_linear<{C},{oh},{ow},{iw},{self.ps(x)},{self.ps(y)}>(P, {self.p(x)}, {self.p(y)}, "
                      f"{self.cf(ya, I32)}, {self.cf(yb, I32)}, {self.cf(wy)}, {self.cf(xa, I32)}, {self.cf(xb, I32)}, {self.cf(wx)});",
                      n, f"resize bilinear ({ctm})")

    def op_DepthToSpace(self, n):
        x, y = n.inputs[0], n.outputs[0]
        X, Y = self.g.t(x), self.g.t(y)
        b = n.attrs["blocksize"]
        crd = n.attrs.get("mode", "DCR") == "CRD"
        self.emit(f"nt::d2s<{Y.shape[1]},{X.shape[2]},{X.shape[3]},{b},{self.ps(x)},{self.ps(y)},{'true' if crd else 'false'}>(P, {self.p(x)}, {self.p(y)});",
                  n, "depth-to-space")

    def op_SpaceToDepth(self, n):
        x, y = n.inputs[0], n.outputs[0]
        X, Y = self.g.t(x), self.g.t(y)
        self.emit(f"nt::s2d<{X.shape[1]},{Y.shape[2]},{Y.shape[3]},{n.attrs['blocksize']},{self.ps(x)},{self.ps(y)}>(P, {self.p(x)}, {self.p(y)});",
                  n, "space-to-depth")

    def op_Pad(self, n):
        from .layout import pad_amounts
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        X, Y = g.t(x), g.t(y)
        pads = pad_amounts(g, n)
        mode = {"constant": 0, "reflect": 1, "edge": 2, "wrap": 3}[n.attrs.get("mode", "constant")]
        cv = n.attrs.get("value", 0.0)
        if g.opset >= 11 and len(n.inputs) > 2 and n.inputs[2]:
            cv = float(g.t(n.inputs[2]).value)
        self.emit(f"nt::pad2d<{X.shape[1]},{X.shape[2]},{X.shape[3]},{Y.shape[2]},{Y.shape[3]},{pads[2]},{pads[3]},"
                  f"{self.ps(x)},{self.ps(y)},{mode}>(P, {self.p(x)}, {self.p(y)}, {fl(cv)});", n, "pad")

    def op_Concat(self, n):
        g = self.g
        y = n.outputs[0]
        Y = g.t(y)
        if Y.layout == "nhwc":
            skip, off = set(n.attrs.get("aliased", [])), 0
            hw = Y.shape[2] * Y.shape[3]
            for i in n.inputs:
                c = g.t(i).shape[1]
                if i not in skip:
                    self.emit(f"nt::copy_px<{hw},{c},{self.ps(i)},{self.ps(y)}>(P, {self.p(i)}, {self.p(y)}+{off});", n, "concat copy")
                off += c
            if skip:
                self.rows.append(("Concat", f"{len(skip)} input(s) written in place", "", y, "nhwc", 0))
            return
        axis = n.attrs["axis"] % len(Y.shape)
        ost, off = dense_strides(Y.shape), 0
        for i in n.inputs:
            sh = g.t(i).shape
            self.emit(f"nt::copy_nd(P, {self.p(i)}, {self.p(y)}+{off * ost[axis]}, {d6(sh, 1)}, {d6(dense_strides(sh), 0)}, {d6(ost, 0)});",
                      n, "concat copy")
            off += sh[axis]

    def op_ToNHWC(self, n):
        x, y = n.inputs[0], n.outputs[0]
        X = self.g.t(x)
        self.emit(f"nt::to_nhwc<{X.shape[1]},{X.shape[2] * X.shape[3]},{self.ps(y)}>(P, {self.p(x)}, {self.p(y)});", n, "layout NCHW->NHWC")

    def op_ToNCHW(self, n):
        x, y = n.inputs[0], n.outputs[0]
        X = self.g.t(x)
        self.emit(f"nt::to_nchw<{X.shape[1]},{X.shape[2] * X.shape[3]},{self.ps(x)}>(P, {self.p(x)}, {self.p(y)});", n, "layout NHWC->NCHW")

    def op_ChannelAffine(self, n):
        x, y = n.inputs[0], n.outputs[0]
        X = self.g.t(x)
        act, aa, ab = self.act(n)
        C = X.shape[1]
        if X.layout == "nhwc":
            c4 = (C + 3) // 4 * 4
            s, b = np.zeros(c4, F32), np.zeros(c4, F32)
            s[:C], b[:C] = n.attrs["s"], n.attrs["b"]
            self.emit(f"nt::affine_px<{C},{X.shape[2] * X.shape[3]},{self.ps(x)},{self.ps(y)},{act}>(P, {self.p(x)}, {self.cf(s)}, {self.cf(b)}, {self.p(y)}, {fl(aa)}, {fl(ab)});",
                      n, "channel affine")
        else:
            inner = int(np.prod(X.shape[2:], dtype=np.int64))
            self.emit(f"nt::affine_ch<{X.shape[0]},{C},{inner},{act}>(P, {self.p(x)}, {self.cf(n.attrs['s'])}, {self.cf(n.attrs['b'])}, {self.p(y)}, {fl(aa)}, {fl(ab)});",
                      n, "channel affine")

    # ---- elementwise
    def unary(self, n):
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        X = g.t(x)
        op = UNARY_ID[n.op]
        a = b = 0.0
        if n.op == "LeakyRelu":
            a = n.attrs.get("alpha", 0.01)
        elif n.op in ("Clip", "HardSigmoid", "HardSwish"):
            from .passes import act_of
            _, a, b = act_of(g, n)
        elif n.op == "Elu":
            a = n.attrs.get("alpha", 1.0)
        elif n.op == "Selu":
            a, b = n.attrs.get("alpha", 1.6732632423543772), n.attrs.get("gamma", 1.0507009873554805)
        elif n.op == "Gelu" and n.attrs.get("approximate", "none") == "tanh":
            op = 32
        elif n.op == "Pow":
            a = float(g.t(n.inputs[1]).value)
        if X.layout == "nhwc" and (self.ps(x) != X.shape[1] or self.ps(y) != X.shape[1]):
            self.emit(f"nt::unary_px<{op},{X.shape[2] * X.shape[3]},{X.shape[1]},{self.ps(x)},{self.ps(y)}>(P, {self.p(x)}, {self.p(y)}, {fl(a)}, {fl(b)});",
                      n, n.op.lower())
        else:
            self.emit(f"nt::unary<{op},{X.numel}>(P, {self.p(x)}, {self.p(y)}, {fl(a)}, {fl(b)});", n, n.op.lower())

    def binary(self, n):
        g = self.g
        a, b = n.inputs
        y = n.outputs[0]
        A, B, Y = g.t(a), g.t(b), g.t(y)
        op = BINARY_ID[n.op]
        act, aa, ab = self.act(n)
        dyn = [i for i in (a, b) if g.is_dyn(i)]
        nhwc = Y.layout == "nhwc"
        if len(dyn) == 2 and A.shape == B.shape == Y.shape:
            if nhwc and not (self.ps(a) == self.ps(b) == self.ps(y) == Y.shape[1]):
                self.emit(f"nt::binary_px<{op},{act},{Y.shape[2] * Y.shape[3]},{Y.shape[1]},{self.ps(a)},{self.ps(b)},{self.ps(y)}>"
                          f"(P, {self.p(a)}, {self.p(b)}, {self.p(y)}, {fl(aa)}, {fl(ab)});", n, n.op.lower())
            else:
                self.emit(f"nt::binary<{op},{act},{Y.numel}>(P, {self.p(a)}, {self.p(b)}, {self.p(y)}, {fl(aa)}, {fl(ab)});", n, n.op.lower())
            return
        if len(dyn) == 1:
            x = dyn[0]
            c = g.t(b if x == a else a)
            if c.numel == 1 and g.t(x).shape == Y.shape:
                rev = "true" if x == b else "false"
                s = fl(c.value.reshape(()))
                if nhwc:
                    hw, C = Y.shape[2] * Y.shape[3], Y.shape[1]
                    self.emit(f"nt::binary_s<{op},{act},{hw},{C},{self.ps(x)},{self.ps(y)},{rev}>(P, {self.p(x)}, {s}, {self.p(y)}, {fl(aa)}, {fl(ab)});",
                              n, n.op.lower() + " scalar")
                else:
                    self.emit(f"nt::binary_s<{op},{act},1,{Y.numel},0,0,{rev}>(P, {self.p(x)}, {s}, {self.p(y)}, {fl(aa)}, {fl(ab)});",
                              n, n.op.lower() + " scalar")
                return
        # general numpy broadcasting (logical layout)
        r = len(Y.shape)
        sx, sy = bstrides(A.shape, r, Y.shape), bstrides(B.shape, r, Y.shape)
        self.emit(f"nt::bcast<{op},{act}>(P, {self.p(a)}, {self.p(b)}, {self.p(y)}, {d6(Y.shape, 1)}, {d6(sx, 0)}, {d6(sy, 0)}, {fl(aa)}, {fl(ab)});",
                  n, n.op.lower() + " broadcast")

    # ---- logical-layout ops
    def op_MatMul(self, n):
        g = self.g
        a, b = n.inputs[0], n.inputs[1]
        y = n.outputs[0]
        ash, bsh = list(g.t(a).shape), list(g.t(b).shape)
        if len(ash) == 1:
            ash = [1] + ash
        if len(bsh) == 1:
            bsh = bsh + [1]
        M, K = ash[-2:]
        N = bsh[-1]
        act, aa, ab = self.act(n)
        bias = n.attrs.get("bias")
        if not g.is_dyn(b) and len(g.t(b).shape) == 2 and g.is_dyn(a):
            # constant weights: pack into 8-column panels now; batches of A run one after another
            nb = int(np.prod(ash[:-2], dtype=np.int64)) if len(ash) > 2 else 1
            NB = (N + 7) // 8
            Bp = np.zeros((K, NB * 8), F32)
            Bp[:, :N] = g.t(b).value.astype(F32)
            Bp = np.ascontiguousarray(Bp.reshape(K, NB, 8).transpose(1, 0, 2))
            bp = np.zeros(NB * 8, F32)
            if bias is not None:
                bp[:N] = bias
            res = n.inputs[2] if n.attrs.get("res") else None
            rarg = f", {self.p(res)} + (size_t)bi * {M * N}" if res else ""
            call = (f"nt::gemm_packed<{M},{N},{K},{act},{'true' if bias is not None else 'false'},{'true' if res else 'false'}>"
                    f"(P, {self.p(a)} + (size_t)bi * {M * K}, {self.cf(Bp)}, {self.cf(bp)}, {self.p(y)} + (size_t)bi * {M * N}, {fl(aa)}, {fl(ab)}{rarg});")
            return self.emit(f"for (int bi = 0; bi < {nb}; ++bi) {call}", n, "gemm (packed weights)" + (" +bias" if bias is not None else "")
                             + (" +res" if res else ""), nb * M * N * K)
        assert bias is None and act == 0
        bt = bool(n.attrs.get("bt"))
        if bt:                      # b holds B transposed: [..., N, K]
            bsh = bsh[:-2] + [bsh[-1], bsh[-2]]
            N = bsh[-1]
        batch = np.broadcast_shapes(tuple(ash[:-2]), tuple(bsh[:-2]))
        nb = int(np.prod(batch, dtype=np.int64))
        ia = np.broadcast_to(np.arange(int(np.prod(ash[:-2], dtype=np.int64))).reshape(ash[:-2]), batch).ravel() * M * K
        ib = np.broadcast_to(np.arange(int(np.prod(bsh[:-2], dtype=np.int64))).reshape(bsh[:-2]), batch).ravel() * K * N
        self.emit(f"nt::matmul_dyn<{M},{N},{K},{'true' if bt else 'false'}>(P, {self.p(a)}, {self.p(b)}, {self.p(y)}, {nb}, {self.cf(ia, I32)}, {self.cf(ib, I32)});",
                  n, "matmul (runtime-packed" + (", B^T" if bt else "") + ")", nb * M * N * K)

    def op_FusedEW(self, n):
        g = self.g
        N = g.t(n.outputs[0]).numel
        prog = n.attrs["prog"]
        vec = {"Add": "nt::add({0}, {1})", "Sub": "nt::sub({0}, {1})", "Mul": "nt::mul({0}, {1})", "Div": "nt::dv({0}, {1})",
               "Max": "nt::mx({0}, {1})", "Min": "nt::mn({0}, {1})"}
        sca = {"Add": "({0} + {1})", "Sub": "({0} - {1})", "Mul": "({0} * {1})", "Div": "({0} / {1})",
               "Max": "std::max({0}, {1})", "Min": "std::min({0}, {1})"}

        def arg(a, v):
            kind, x = a
            if kind == "in":
                return f"x{x}"
            if kind == "v":
                return f"v{x}"
            return f"nt::dup({fl(x)})" if v else fl(x)

        def body(v):
            lines = []
            for k, st in enumerate(prog):
                a = [arg(x, v) for x in st["args"]]
                e = a[0] if st["op"] == "Act" else (vec if v else sca)[st["op"]].format(*a)
                if st.get("act"):
                    aid, aa, ab = ACT_ID[st["act"][0]], st["act"][1], st["act"][2]
                    e = f"nt::act{'4' if v else '1'}<{aid}>({e}, {fl(aa)}, {fl(ab)})"
                lines.append(f"const {'nt::f4' if v else 'float'} v{k} = {e};")
            return " ".join(lines)
        loads_v = " ".join(f"const nt::f4 x{k} = nt::ld(i{k} + i);" for k in range(len(n.inputs)))
        loads_s = " ".join(f"const float x{k} = i{k}[i];" for k in range(len(n.inputs)))
        stores_v = " ".join(f"nt::st(o{k} + i, v{s});" for k, s in enumerate(n.attrs["out_steps"]))
        stores_s = " ".join(f"o{k}[i] = v{s};" for k, s in enumerate(n.attrs["out_steps"]))
        ptrs = " ".join([f"const float* i{k} = {self.p(x)};" for k, x in enumerate(n.inputs)] +
                        [f"float* o{k} = {self.p(y)};" for k, y in enumerate(n.outputs)])
        code = (f"{{ {ptrs} constexpr int N = {N};\n"
                f"    P.run_if(N >= nt::EW_BLOCK, (N + nt::EW_BLOCK - 1) / nt::EW_BLOCK, [&](int lo, int hi) {{\n"
                f"      int i = lo * nt::EW_BLOCK; const int e = std::min(N, hi * nt::EW_BLOCK);\n"
                f"      for (; i + 4 <= e; i += 4) {{ {loads_v} {body(True)} {stores_v} }}\n"
                f"      for (; i < e; ++i) {{ {loads_s} {body(False)} {stores_s} }}\n"
                f"    }}); }}")
        self.emit(code, n, f"fused elementwise ({len(prog)} ops)")

    def op_Gemm(self, n):
        raise NotImplementedError("Gemm should have been rewritten")

    def _softmax(self, n, log):
        x, y = n.inputs[0], n.outputs[0]
        sh = self.g.t(x).shape
        r = len(sh)
        if self.g.opset >= 13:
            ax = n.attrs.get("axis", -1) % r
            outer, nn, inner = int(np.prod(sh[:ax])), sh[ax], int(np.prod(sh[ax + 1:]))
        else:
            ax = n.attrs.get("axis", 1) % r
            outer, nn, inner = int(np.prod(sh[:ax])), int(np.prod(sh[ax:])), 1
        sc = n.attrs.get("scale", 1.0)
        self.emit(f"nt::softmax<{outer},{nn},{inner},{'true' if log else 'false'}>(P, {self.p(x)}, {self.p(y)}, {fl(sc)});", n,
                  "softmax" + (f" (x{sc:.4g})" if sc != 1.0 else ""))

    def op_Softmax(self, n):
        self._softmax(n, False)

    def op_LogSoftmax(self, n):
        self._softmax(n, True)

    def op_LayerNormalization(self, n):
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        if any(o and g.consumers().get(o) for o in n.outputs[1:]):
            raise NotImplementedError("LayerNormalization Mean/InvStdDev outputs")
        sh = g.t(x).shape
        ax = n.attrs.get("axis", -1) % len(sh)
        tail = sh[ax:]
        nn = int(np.prod(tail))

        def full(name):
            if name is None:
                return "nullptr"
            if g.is_dyn(name):
                raise NotImplementedError("LayerNormalization with non-constant scale/bias")
            return self.cf(np.broadcast_to(g.t(name).value.astype(F32), tail).ravel())
        sc = full(n.inputs[1])
        bi = full(n.inputs[2] if len(n.inputs) > 2 else None)
        self.emit(f"nt::layernorm<{int(np.prod(sh[:ax]))},{nn}>(P, {self.p(x)}, {self.p(y)}, {sc}, {bi}, {fl(n.attrs.get('epsilon', 1e-5))});",
                  n, "layernorm")

    def op_InstanceNormalization(self, n):
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        sh = g.t(x).shape
        self.emit(f"nt::instnorm<{sh[0] * sh[1]},{sh[1]},{int(np.prod(sh[2:]))}>(P, {self.p(x)}, {self.p(y)}, {self.cf(n.inputs[1])}, "
                  f"{self.cf(n.inputs[2])}, {fl(n.attrs.get('epsilon', 1e-5))});", n, "instancenorm")

    def reduce(self, n):
        g = self.g
        x, y = n.inputs[0], n.outputs[0]
        sh = g.t(x).shape
        axes = n.attrs.get("axes")
        if axes is None and len(n.inputs) > 1 and n.inputs[1]:
            axes = [int(v) for v in g.t(n.inputs[1]).value]
        if not axes:
            if n.attrs.get("noop_with_empty_axes", 0):
                return self.emit(f"nt::copy_nd(P, {self.p(x)}, {self.p(y)}, {d6([g.t(x).numel], 1)}, {d6([1], 0)}, {d6([1], 0)});", n, "copy")
            axes = list(range(len(sh)))
        red = sorted(a % len(sh) for a in axes)
        keep = [d for d in range(len(sh)) if d not in red]
        st = np.array(dense_strides(sh), np.int64)

        def offs(dims):
            if not dims:
                return np.zeros(1, np.int64)
            idx = np.indices([sh[d] for d in dims]).reshape(len(dims), -1)
            return (idx * st[dims][:, None]).sum(0)
        bo, orr = offs(keep), offs(red)
        self.emit(f"nt::reduce<{REDUCE_ID[n.op]},{len(bo)},{len(orr)}>(P, {self.p(x)}, {self.p(y)}, {self.cf(bo, I32)}, {self.cf(orr, I32)});",
                  n, n.op.lower())

    def data_move(self, n):
        """Pure data movement in logical layout: find where every output element comes from by running the op on
        an index tensor, then emit a strided copy when the mapping is affine, or a gather table when it is not."""
        g = self.g
        x = n.inputs[0]
        maps, cv = index_maps(g, n)
        for y, idx in zip(n.outputs, maps):
            if not y:
                continue
            fit = affine_fit(idx)
            if fit is not None:
                off, st = fit
                self.emit(f"nt::copy_nd(P, {self.p(x)}+{off}, {self.p(y)}, {d6(idx.shape, 1)}, {d6(st, 0)}, {d6(dense_strides(idx.shape), 0)});",
                          n, n.op.lower() + " (strided copy)")
            else:
                self.emit(f"nt::gather<{idx.size}>(P, {self.p(x)}, {self.p(y)}, {self.cf(idx.ravel(), I32)}, {fl(cv)});",
                          n, n.op.lower() + " (gather table)")


def node_bytes(g, n):
    """Bytes a layer reads and writes if nothing is already in cache: activations in and out, plus weights."""
    seen, total = set(), 0
    for name in list(n.inputs) + list(n.outputs):
        if name is None or name in seen:
            continue
        seen.add(name)
        total += g.t(name).numel
    for key in ("W", "B", "s", "b"):
        v = n.attrs.get(key)
        if isinstance(v, np.ndarray):
            total += v.size
    return 4 * int(total)


def bstrides(shape, r, yshape):
    shape = [1] * (r - len(shape)) + list(shape)
    st = dense_strides(shape)
    return [0 if shape[i] == 1 and yshape[i] != 1 else st[i] for i in range(r)]


def resize_coords(out_len, in_len, scale, ctm, mode, nearest_mode):
    """Source coordinates of an ONNX Resize along one axis, in float32 like ONNX Runtime."""
    x = np.arange(out_len, dtype=F32)
    s = F32(scale)
    if ctm == "half_pixel":
        xo = (x + F32(0.5)) / s - F32(0.5)
    elif ctm == "pytorch_half_pixel":
        xo = (x + F32(0.5)) / s - F32(0.5) if out_len > 1 else np.zeros_like(x)
    elif ctm == "align_corners":
        xo = x * F32(in_len - 1) / F32(out_len - 1) if out_len > 1 else np.zeros_like(x)
    elif ctm == "asymmetric":
        xo = x / s
    elif ctm == "tf_half_pixel_for_nn":
        xo = (x + F32(0.5)) / s
    elif ctm == "half_pixel_symmetric":
        adj = F32(out_len) / (s * F32(in_len))
        xo = F32(in_len) / 2 * (1 - adj) + (x + F32(0.5)) / s - F32(0.5)
    else:
        raise NotImplementedError(f"Resize coordinate_transformation_mode {ctm}")
    xo = xo.astype(F32)
    if mode == "nearest":
        fl_ = np.floor(xo)
        half = xo == fl_ + F32(0.5)
        rnd = np.sign(xo) * np.floor(np.abs(xo) + F32(0.5))
        if nearest_mode == "round_prefer_floor":
            i = np.where(half, fl_, rnd)
        elif nearest_mode == "round_prefer_ceil":
            i = np.where(half, np.ceil(xo), rnd)
        elif nearest_mode == "floor":
            i = fl_
        elif nearest_mode == "ceil":
            i = np.ceil(xo)
        else:
            raise NotImplementedError(f"Resize nearest_mode {nearest_mode}")
        return np.clip(i, 0, in_len - 1).astype(I32)
    if mode != "linear":
        raise NotImplementedError(f"Resize mode {mode}")
    xi = np.clip(xo, 0, in_len - 1)
    x0 = np.floor(xi).astype(I32)
    x1 = np.minimum(x0 + 1, in_len - 1).astype(I32)
    return x0, x1, (xi - x0).astype(F32)


def index_maps(g, n):
    """For a data-movement node, the input element index of every output element (-1 = padding constant)."""
    from onnx.reference import ReferenceEvaluator
    X = g.t(n.inputs[0])
    data = np.arange(1, X.numel + 1, dtype=np.float64).reshape(X.shape)
    names, inits = ["d"], []
    cv = 0.0
    for j, nm in enumerate(n.inputs[1:], 1):
        if nm is None:
            names.append("")
            continue
        t = g.t(nm)
        if not t.const:
            raise NotImplementedError(f"{n.op} '{n.name}' with a non-constant input {j}")
        v = np.asarray(t.value)
        if n.op == "Pad" and j == 2:
            cv, v = float(v), np.zeros_like(v, dtype=np.float64)
        inits.append(numpy_helper.from_array(v, f"c{j}"))
        names.append(f"c{j}")
    attrs = dict(n.attrs)
    if n.op == "Pad" and "value" in attrs:
        cv, attrs["value"] = float(attrs["value"]), 0.0
    outs = [f"o{k}" for k in range(len(n.outputs))]
    model = helper.make_model(
        helper.make_graph([helper.make_node(n.op, names, outs, **attrs)], "m",
                          [helper.make_tensor_value_info("d", TensorProto.DOUBLE, X.shape)],
                          [helper.make_tensor_value_info(o, TensorProto.DOUBLE, None) for o in outs], inits),
        opset_imports=[helper.make_opsetid("", g.opset)])
    res = ReferenceEvaluator(model).run(None, {"d": data})
    maps = []
    for r in res:
        r = np.asarray(r)
        if not np.array_equal(r, np.rint(r)):
            raise NotImplementedError(f"{n.op} '{n.name}' is not pure data movement in this configuration (e.g. linear Resize "
                                      "on a non-image tensor)")
        maps.append(np.rint(r).astype(np.int64) - 1)
    return maps, cv


def affine_fit(idx):
    if idx.size == 0 or (idx < 0).any() or idx.ndim > 6:
        return None
    off = int(idx.flat[0])
    st = []
    for d in range(idx.ndim):
        if idx.shape[d] > 1:
            e = [0] * idx.ndim
            e[d] = 1
            st.append(int(idx[tuple(e)]) - off)
        else:
            st.append(0)
    pred = np.full(idx.shape, off, np.int64)
    for d in range(idx.ndim):
        sh = [1] * idx.ndim
        sh[d] = idx.shape[d]
        pred = pred + np.arange(idx.shape[d]).reshape(sh) * st[d]
    return (off, st) if np.array_equal(pred, idx) else None


INCBIN = r'''#if defined(__APPLE__)
__asm__(".section __TEXT,__const\n.balign 64\n.globl _ntm_blob\n_ntm_blob:\n.incbin \"weights.bin\"\n.balign 64\n.text\n");
#else
__asm__(".section .rodata\n.balign 64\n.global ntm_blob\nntm_blob:\n.incbin \"weights.bin\"\n.balign 64\n.previous\n");
#endif
extern "C" const unsigned char ntm_blob[];'''

MAKEFILE = r'''# Build the compiled model.  `make` -> ./model ; `make led` -> ./model_led (drives the LED matrix, run with sudo)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -mcpu=native -fno-math-errno -pthread -Wall -Wno-unused-variable -Wno-unused-but-set-variable
RGB ?= $(HOME)/rpi-rgb-led-matrix

model: model.cpp nt_main.cpp model.h nt_kernels.h nt_runtime.h weights.bin
	$(CXX) $(CXXFLAGS) -o $@ model.cpp nt_main.cpp

led: model_led
model_led: model.cpp nt_main.cpp model.h nt_kernels.h nt_runtime.h weights.bin $(RGB)/lib/librgbmatrix.a
	$(CXX) $(CXXFLAGS) -DNT_LED -I$(RGB)/include -o $@ model.cpp nt_main.cpp $(RGB)/lib/librgbmatrix.a -lrt -lm

$(RGB)/lib/librgbmatrix.a:
	$(MAKE) -C $(RGB)/lib

clean:
	rm -f model model_led
.PHONY: led clean
'''


def generate(g, offsets, arena, outdir, name, persistent, winograd=None):
    os.makedirs(outdir, exist_ok=True)
    gen = Gen(g, offsets, arena, winograd)
    dumps = []
    for n in g.nodes:
        before, rows_before = len(gen.code), len(gen.rows)
        gen.node(n)
        if len(gen.code) > before:
            k = len(gen.prof)
            gen.prof.append(f"{n.op} -> {n.outputs[0]}"[:70])
            gen.prof_meta.append(dict(op=n.op, kernel=gen.rows[rows_before][1] if len(gen.rows) > rows_before else n.op,
                                      macs=int(sum(r[5] for r in gen.rows[rows_before:])), bytes=node_bytes(g, n),
                                      in_shape=list(g.t(n.inputs[0]).shape) if n.inputs and n.inputs[0] else None,
                                      out_shape=list(g.t(n.outputs[0]).shape),
                                      w_shape=list(n.attrs["W"].shape) if isinstance(n.attrs.get("W"), np.ndarray) else None,
                                      stride=[int(v) for v in n.attrs["s"]] if n.op in ("Conv", "ConvTranspose") else None))
            gen.code.insert(before, f"  if (prof) t0 = now();")
            gen.code.append(f"  if (prof) prof[{k}] += now() - t0;")
        if n.op in ALIAS_OPS and n.attrs.get("alias"):
            continue
        for o in n.outputs:
            if o and g.is_dyn(o):
                t = g.t(o)
                nhwc = t.layout == "nhwc"
                C, HW = (t.shape[1], t.shape[2] * t.shape[3]) if nhwc else (1, t.numel)
                gen.code.append(f"  if (dump_dir) dump({len(dumps)}, {gen.p(o)}, {t.numel}, {C}, {HW}, {g.pstride(o) if nhwc else 1}, {'true' if nhwc else 'false'});")
                dumps.append(o)
    X, Y = g.t(g.input), g.t(g.output)
    xin, yout = gen.p(g.input), gen.p(g.output)
    in_nhwc, out_nhwc = X.layout == "nhwc", Y.layout == "nhwc"

    def tr(nhwc, shape, src, dst, to_model):
        if not nhwc:
            return f"  std::memcpy({dst}, {src}, sizeof(float) * {int(np.prod(shape))});"
        C, HW = shape[1], shape[2] * shape[3]
        if to_model:
            return f"  for (int c = 0; c < {C}; ++c) for (int p = 0; p < {HW}; ++p) {dst}[p * {C} + c] = {src}[c * {HW} + p];"
        return f"  for (int c = 0; c < {C}; ++c) for (int p = 0; p < {HW}; ++p) {dst}[c * {HW} + p] = {src}[p * {C} + c];"

    with open(os.path.join(outdir, "weights.bin.tmp"), "wb") as f:
        for part in gen.blob.parts:
            f.write(part)
    os.replace(os.path.join(outdir, "weights.bin.tmp"), os.path.join(outdir, "weights.bin"))

    shape = lambda s: "{" + ",".join(str(d) for d in s) + "}"
    model_h = f'''// Generated by nt_onnx2pi from {name}. Do not edit.
#pragma once
namespace ntm {{
inline constexpr const char* NAME = "{name}";
inline constexpr int IN_RANK = {len(X.shape)};
inline constexpr int IN_SHAPE[] = {shape(X.shape)};
inline constexpr long IN_NUMEL = {X.numel};
inline constexpr bool IN_NHWC = {"true" if in_nhwc else "false"};   // layout of input()
inline constexpr int OUT_RANK = {len(Y.shape)};
inline constexpr int OUT_SHAPE[] = {shape(Y.shape)};
inline constexpr long OUT_NUMEL = {Y.numel};
inline constexpr bool OUT_NHWC = {"true" if out_nhwc else "false"};  // layout of output()
inline constexpr long ARENA_FLOATS = {arena};
inline constexpr bool PERSISTENT = {"true" if persistent else "false"};   // every activation keeps its own buffer
void init(int threads);              // start the thread pool (call once)
void run();                          // input() -> output()
float* input();                      // model input, in its internal layout (see IN_NHWC)
const float* output();               // model output, in its internal layout (see OUT_NHWC)
void set_input_nchw(const float* x); // copy an ONNX-layout input in
void get_output_nchw(float* y);      // copy the output out in ONNX layout
void set_dump_dir(const char* d);    // debug: dump every layer's output to d/<k>.bin
void set_profile(double* acc);       // accumulate per-layer milliseconds into acc[profile_size()]
int profile_size();
const char* profile_name(int k);
}}  // namespace ntm
'''
    wino_structs = ("namespace ntw {\n" + "\n".join(wino.struct_code(v) for v in sorted(gen.wino_used)) + "\n}  // namespace ntw\n") if gen.wino_used else ""
    model_cpp = f'''// Generated by nt_onnx2pi from {name}. Do not edit.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "model.h"
#include "nt_kernels.h"
{INCBIN}
#define F(o) ((const float*)(ntm_blob + (o)))
#define I(o) ((const int*)(ntm_blob + (o)))
{wino_structs}
namespace ntm {{
alignas(64) static float A[{max(arena, 16)}];
static nt::Pool* pool = nullptr;
static const char* dump_dir = nullptr;
void set_dump_dir(const char* d) {{ dump_dir = d; }}
// Debug: write tensor k (in ONNX layout) to <dump_dir>/<k>.bin
static void dump(int k, const float* p, long n, int C, int HW, int ps, bool nhwc) {{
  char path[1024];
  std::snprintf(path, sizeof path, "%s/%d.bin", dump_dir, k);
  FILE* f = std::fopen(path, "wb");
  if (!f) return;
  if (!nhwc) std::fwrite(p, sizeof(float), n, f);
  else for (int c = 0; c < C; ++c) for (int q = 0; q < HW; ++q) std::fwrite(p + (long)q * ps + c, sizeof(float), 1, f);
  std::fclose(f);
}}
void init(int threads) {{ if (!pool) pool = new nt::Pool(threads); }}
static double* prof = nullptr;
static double now() {{ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }}
inline constexpr int N_PROF = {max(len(gen.prof), 1)};
static const char* PROF_NAMES[N_PROF] = {{{", ".join(json.dumps(p) for p in gen.prof) or '""'}}};
void set_profile(double* acc) {{ prof = acc; }}
int profile_size() {{ return N_PROF; }}
const char* profile_name(int k) {{ return PROF_NAMES[k]; }}
float* input() {{ return {xin}; }}
const float* output() {{ return {yout}; }}
void set_input_nchw(const float* x) {{
  float* d = {xin};
{tr(in_nhwc, X.shape, "x", "d", True)}
}}
void get_output_nchw(float* y) {{
  const float* s = {yout};
{tr(out_nhwc, Y.shape, "s", "y", False)}
}}
void run() {{
  nt::Pool& P = *pool;
  double t0 = 0;
{chr(10).join(gen.code)}
}}
}}  // namespace ntm
'''
    for fname, text in (("model.h", model_h), ("model.cpp", model_cpp), ("Makefile", MAKEFILE)):
        with open(os.path.join(outdir, fname), "w") as f:
            f.write(text)
    for f in ("nt_kernels.h", "nt_runtime.h", "nt_main.cpp"):
        shutil.copy(os.path.join(RUNTIME, f), os.path.join(outdir, f))

    total_macs = sum(r[5] for r in gen.rows)
    lines = [f"{name}: input {list(X.shape)} ({X.layout}), output {list(Y.shape)} ({Y.layout})",
             f"arena {arena * 4 / 1024:.1f} KiB ({'persistent buffers' if persistent else 'shared buffers'}), "
             f"weights {gen.blob.size / 1024:.1f} KiB, {total_macs / 1e6:.2f} M MACs", "",
             f"{'#':>3}  {'op':<18} {'kernel':<34} {'MMACs':>7}  output"]
    for k, (op, kern, ins, outs, lay, macs) in enumerate(gen.rows):
        lines.append(f"{k:>3}  {op:<18} {kern:<34} {macs / 1e6:>7.2f}  {outs} {lay}")
    report = "\n".join(lines) + "\n"
    with open(os.path.join(outdir, "layers.txt"), "w") as f:
        f.write(report)
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump({"name": name, "input_shape": list(X.shape), "output_shape": list(Y.shape), "dumps": dumps, "winograd": gen.wino_used,
                   "macs": int(total_macs), "weight_bytes": gen.blob.size, "arena_bytes": arena * 4, "layers": gen.prof_meta}, f)
    return report
