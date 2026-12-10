"""Stage 1, graph simplification.
- canonical forms: Conv/ConvTranspose carry their weights, bias and explicit pads; BatchNorm becomes a per-channel
  affine; Gemm becomes MatMul (+ Mul + Add); Upsample becomes Resize; Identity/Dropout/Cast-to-float vanish.
- folding: Add/Sub/Mul/Div by a per-channel constant become an affine, and affines fold into the conv before them
  (this is how BatchNorm disappears into the conv weights).
- fusion: a residual Add, then an activation (ReLU, sigmoid, tanh, leaky ReLU, clip, hard sigmoid, hard swish),
  are fused into the conv that precedes them.
"""
import numpy as np

from .ir import Node

F32 = np.float32
ACTS = {"Relu", "Sigmoid", "Tanh", "LeakyRelu", "Clip", "HardSigmoid", "HardSwish"}


def cval(g, name):
    if name is None:
        return None
    t = g.t(name)
    if not t.const:
        raise NotImplementedError(f"tensor '{name}' must be constant")
    return t.value


def run(g, fuse=True):
    canonicalize(g)
    per_channel_affine(g)
    if fuse:
        fold_affine(g)
        fuse_matmul_bias(g)
        fold_layernorm_affine(g)
        fuse_matmul_scale(g)
        fold_softmax_scale(g)
        fold_matmul_transpose(g)
        fuse_residual(g)
        fuse_activation(g)
    dce(g)


# ---------------------------------------------------------------- canonical forms
def canonicalize(g):
    out = []
    for n in list(g.nodes):
        if n.op in ("Identity", "Dropout") or (n.op == "Cast" and n.attrs.get("to") == 1):
            if n.op == "Dropout" and len(n.outputs) > 1 and n.outputs[1] and g.consumers().get(n.outputs[1]):
                raise NotImplementedError("Dropout mask output is used")
            g.replace_uses(n.outputs[0], n.inputs[0])
            continue
        if n.op in ("Conv", "ConvTranspose"):
            canon_conv(g, n)
        elif n.op == "BatchNormalization":
            n = bn_to_affine(g, n)
        elif n.op == "Gemm":
            out.extend(gemm_to_matmul(g, n))
            continue
        elif n.op == "Upsample":
            mode = n.attrs.get("mode", "nearest")
            scales = n.inputs[1] if len(n.inputs) > 1 else g.const(np.array(n.attrs["scales"], F32))
            n = Node("Resize", [n.inputs[0], None, scales], n.outputs,
                     {"mode": mode, "coordinate_transformation_mode": "asymmetric", "nearest_mode": "floor"}, n.name)
        out.append(n)
    g.nodes = out


def canon_conv(g, n):
    W = g.t(n.inputs[1])
    if not W.const:
        raise NotImplementedError(f"{n.op} '{n.name}' has non-constant weights")
    W = W.value.astype(F32).copy()
    if W.ndim != 4:
        raise NotImplementedError(f"{n.op} '{n.name}' is {W.ndim - 2}-D; only 2-D convolutions are supported")
    X, Y = g.t(n.inputs[0]), g.t(n.outputs[0])
    gr = n.attrs.get("group", 1)
    k = list(W.shape[2:])
    s = list(n.attrs.get("strides", [1, 1]))
    d = list(n.attrs.get("dilations", [1, 1]))
    pads = list(n.attrs.get("pads", [0, 0, 0, 0]))
    ap = n.attrs.get("auto_pad", "NOTSET")
    cout = W.shape[0] if n.op == "Conv" else W.shape[1] * gr
    B = cval(g, n.inputs[2]).astype(F32).copy() if len(n.inputs) > 2 and n.inputs[2] else np.zeros(cout, F32)
    if n.op == "Conv":
        if ap in ("SAME_UPPER", "SAME_LOWER"):
            for i in range(2):
                total = max((Y.shape[2 + i] - 1) * s[i] + (k[i] - 1) * d[i] + 1 - X.shape[2 + i], 0)
                pads[i] = total // 2 if ap == "SAME_UPPER" else total - total // 2
        elif ap == "VALID":
            pads = [0, 0, 0, 0]
    elif ap != "NOTSET" or "output_shape" in n.attrs:
        opad = n.attrs.get("output_padding", [0, 0])
        for i in range(2):
            total = s[i] * (X.shape[2 + i] - 1) + opad[i] + (k[i] - 1) * d[i] + 1 - Y.shape[2 + i]
            pads[i] = total // 2 if ap == "SAME_UPPER" else total - total // 2
    n.attrs = dict(W=W, B=B, k=k, s=s, d=d, group=gr, pads=pads[:2])
    n.inputs = [n.inputs[0]]


def bn_to_affine(g, n):
    if n.attrs.get("training_mode", 0):
        raise NotImplementedError("BatchNormalization in training mode")
    if any(o and g.consumers().get(o) for o in n.outputs[1:]):
        raise NotImplementedError("BatchNormalization running-statistics outputs are used")
    sc, b, mean, var = (cval(g, i).astype(np.float64) for i in n.inputs[1:5])
    s = sc / np.sqrt(var + n.attrs.get("epsilon", 1e-5))
    return Node("ChannelAffine", [n.inputs[0]], [n.outputs[0]], dict(s=s.astype(F32), b=(b - mean * s).astype(F32)), n.name)


def gemm_to_matmul(g, n):
    A, B = n.inputs[0], n.inputs[1]
    C = n.inputs[2] if len(n.inputs) > 2 else None
    alpha, beta = n.attrs.get("alpha", 1.0), n.attrs.get("beta", 1.0)
    Y = n.outputs[0]
    ysh = g.t(Y).shape
    nodes = []
    if n.attrs.get("transA", 0):
        if g.t(A).const:
            A = g.const(g.t(A).value.T)
        else:
            a2 = g.fresh(A, g.t(A).shape[::-1])
            nodes.append(Node("Transpose", [A], [a2], {"perm": [1, 0]}))
            A = a2
    if g.t(B).const:
        bv = g.t(B).value.astype(F32)
        B = g.const((bv.T if n.attrs.get("transB", 0) else bv) * F32(alpha))
        alpha = 1.0
    elif n.attrs.get("transB", 0):
        b2 = g.fresh(B, g.t(B).shape[::-1])
        nodes.append(Node("Transpose", [B], [b2], {"perm": [1, 0]}))
        B = b2
    has_c = C is not None and beta != 0
    cur = Y if (alpha == 1 and not has_c) else g.fresh(Y, ysh)
    nodes.append(Node("MatMul", [A, B], [cur]))
    if alpha != 1:
        t = Y if not has_c else g.fresh(Y, ysh)
        nodes.append(Node("Mul", [cur, g.const(np.array(alpha, F32))], [t]))
        cur = t
    if has_c:
        if g.t(C).const:
            nodes.append(Node("Add", [cur, g.const(g.t(C).value.astype(F32) * F32(beta))], [Y]))
        else:
            c2 = C
            if beta != 1:
                c2 = g.fresh(C, g.t(C).shape)
                nodes.append(Node("Mul", [C, g.const(np.array(beta, F32))], [c2]))
            nodes.append(Node("Add", [cur, c2], [Y]))
    return nodes


# ---------------------------------------------------------------- folding
def per_channel_affine(g):
    """x (4-D) op c, with c constant over N, H and W, becomes ChannelAffine(x) with per-channel scale and shift."""
    for i, n in enumerate(g.nodes):
        if n.op not in ("Add", "Sub", "Mul", "Div") or len(n.inputs) != 2:
            continue
        a, b = n.inputs
        dyn = [x for x in (a, b) if g.is_dyn(x)]
        if len(dyn) != 1:
            continue
        x = dyn[0]
        X, c = g.t(x), g.t(b if x == a else a).value
        if len(X.shape) != 4 or g.t(n.outputs[0]).shape != X.shape or c.dtype.kind != "f":
            continue
        if c.size == 1:          # a scalar works in any layout (binary_s); an affine would force channels-last
            continue
        try:
            full = np.broadcast_to(c, X.shape)
        except ValueError:
            continue
        if not np.all(full == full[:1, :, :1, :1]):
            continue
        cc = full[0, :, 0, 0].astype(F32)
        one, zero = np.ones_like(cc), np.zeros_like(cc)
        first = x == a
        if n.op == "Add":
            s, sh = one, cc
        elif n.op == "Sub":
            s, sh = (one, -cc) if first else (-one, cc)
        elif n.op == "Mul":
            s, sh = cc, zero
        elif first:
            s, sh = (1 / cc).astype(F32), zero
        else:
            continue
        g.nodes[i] = Node("ChannelAffine", [x], n.outputs, dict(s=s, b=sh), n.name)


def single_use(g, t, consumers):
    return t != g.output and len(consumers.get(t, [])) == 1


def fold_affine(g):
    """ChannelAffine after a Conv / ConvTranspose / ChannelAffine whose output it alone uses: fold it in."""
    changed = True
    while changed:
        changed = False
        prod, cons = g.producers(), g.consumers()
        for n in g.nodes:
            if n.op != "ChannelAffine" or "act" in n.attrs:
                continue
            x = n.inputs[0]
            p = prod.get(x)
            if p is None or not single_use(g, x, cons) or "act" in p.attrs or "res" in p.attrs:
                continue
            s, b = n.attrs["s"], n.attrs["b"]
            if p.op == "Conv":
                p.attrs["W"] *= s[:, None, None, None]
                p.attrs["B"] = p.attrs["B"] * s + b
            elif p.op == "ConvTranspose":
                W, gr = p.attrs["W"], p.attrs["group"]
                cig, cog = W.shape[0] // gr, W.shape[1]
                for gi in range(gr):
                    W[gi * cig:(gi + 1) * cig] *= s[gi * cog:(gi + 1) * cog][None, :, None, None]
                p.attrs["B"] = p.attrs["B"] * s + b
            elif p.op == "ChannelAffine":
                p.attrs["b"] = p.attrs["b"] * s + b
                p.attrs["s"] = p.attrs["s"] * s
            else:
                continue
            p.outputs = n.outputs
            g.nodes.remove(n)
            changed = True
            break


# ---------------------------------------------------------------- transformer folds
def _last_axis_vec(g, name, N, like):
    """Constant `name` as a length-N vector if it only varies along the last axis of tensor `like`, else None."""
    if name is None or g.is_dyn(name):
        return None
    v = np.asarray(g.t(name).value, np.float32)
    try:
        full = np.broadcast_to(v, g.t(like).shape)
    except ValueError:
        return None
    flat = full.reshape(-1, N)
    return flat[0].copy() if np.all(flat == flat[:1]) else None


def fold_layernorm_affine(g):
    """LayerNorm (last axis) -> Mul(const over the last axis) -> Add(const): fold into the LayerNorm's scale and
    bias (DiT adaLN modulation with a fixed timestep)."""
    changed = True
    while changed:
        changed = False
        prod, cons = g.producers(), g.consumers()
        for n in list(g.nodes):
            if n.op not in ("Mul", "Add") or len(n.inputs) != 2 or "act" in n.attrs:
                continue
            x = next((i for i in n.inputs if g.is_dyn(i)), None)
            c = next((i for i in n.inputs if i is not None and not g.is_dyn(i)), None)
            L = prod.get(x)
            if x is None or c is None or L is None or L.op != "LayerNormalization" or not single_use(g, x, cons):
                continue
            sh = g.t(x).shape
            if L.attrs.get("axis", -1) % len(sh) != len(sh) - 1 or g.t(n.outputs[0]).shape != sh:
                continue
            N = sh[-1]
            v = _last_axis_vec(g, c, N, x)
            if v is None or any(o for o in L.outputs[1:] if o and cons.get(o)):
                continue
            s = np.broadcast_to(np.asarray(g.t(L.inputs[1]).value, np.float32), (N,)).copy() if L.inputs[1] else np.ones(N, np.float32)
            b = (np.broadcast_to(np.asarray(g.t(L.inputs[2]).value, np.float32), (N,)).copy()
                 if len(L.inputs) > 2 and L.inputs[2] else np.zeros(N, np.float32))
            if n.op == "Mul":
                s, b = s * v, b * v
            else:
                b = b + v
            L.inputs = [L.inputs[0], g.const(s.astype(np.float32)), g.const(b.astype(np.float32))]
            L.outputs = [n.outputs[0]]
            g.nodes.remove(n)
            changed = True
            break


def fuse_matmul_scale(g):
    """MatMul(x, constant W) [+ bias] -> Mul(constant over the last axis): scale W's columns and the bias."""
    changed = True
    while changed:
        changed = False
        prod, cons = g.producers(), g.consumers()
        for n in list(g.nodes):
            if n.op != "Mul" or len(n.inputs) != 2 or "act" in n.attrs:
                continue
            x = next((i for i in n.inputs if g.is_dyn(i)), None)
            c = next((i for i in n.inputs if i is not None and not g.is_dyn(i)), None)
            p = prod.get(x)
            if x is None or c is None or p is None or p.op != "MatMul" or g.is_dyn(p.inputs[1]) or "act" in p.attrs or "res" in p.attrs:
                continue
            W = g.t(p.inputs[1]).value
            if W.ndim != 2 or not single_use(g, x, cons) or g.t(n.outputs[0]).shape != g.t(x).shape:
                continue
            v = _last_axis_vec(g, c, W.shape[1], x)
            if v is None:
                continue
            p.inputs = [p.inputs[0], g.const((W.astype(np.float32) * v[None, :]).astype(np.float32))]
            if p.attrs.get("bias") is not None:
                p.attrs["bias"] = (p.attrs["bias"] * v).astype(np.float32)
            p.outputs = n.outputs
            g.nodes.remove(n)
            changed = True
            break


def fold_softmax_scale(g):
    """Mul/Div by a scalar constant right before a Softmax: becomes the softmax's input scale (attention's 1/sqrt(d))."""
    prod, cons = g.producers(), g.consumers()
    for n in list(g.nodes):
        if n.op != "Softmax":
            continue
        p = prod.get(n.inputs[0])
        if p is None or p.op not in ("Mul", "Div") or "act" in p.attrs or not single_use(g, n.inputs[0], cons):
            continue
        x = p.inputs[0] if g.is_dyn(p.inputs[0]) else p.inputs[1]
        c = p.inputs[1] if x == p.inputs[0] else p.inputs[0]
        if g.is_dyn(c) or g.t(c).numel != 1 or (p.op == "Div" and c == p.inputs[0]) or g.t(x).shape != g.t(n.inputs[0]).shape:
            continue
        v = float(np.asarray(g.t(c).value).reshape(()))
        n.attrs["scale"] = n.attrs.get("scale", 1.0) * (1.0 / v if p.op == "Div" else v)
        n.inputs = [x]
        g.nodes.remove(p)


def fold_matmul_transpose(g):
    """MatMul(a, Transpose(b) swapping the last two axes): read b transposed while packing (attention's K^T)."""
    prod, cons = g.producers(), g.consumers()
    for n in list(g.nodes):
        if n.op != "MatMul" or not g.is_dyn(n.inputs[1]):
            continue
        t = prod.get(n.inputs[1])
        if t is None or t.op != "Transpose" or not single_use(g, n.inputs[1], cons):
            continue
        r = len(g.t(t.inputs[0]).shape)
        perm = list(t.attrs["perm"]) if "perm" in t.attrs else list(range(r))[::-1]
        if r < 2 or perm != list(range(r - 2)) + [r - 1, r - 2]:
            continue
        n.inputs = [n.inputs[0], t.inputs[0]]
        n.attrs["bt"] = True
        g.nodes.remove(t)


# ---------------------------------------------------------------- fusion
def fuse_matmul_bias(g):
    """MatMul(x, constant W) -> Add(constant b over the last axis): fold b into the GEMM as its bias."""
    changed = True
    while changed:
        changed = False
        prod, cons = g.producers(), g.consumers()
        for n in list(g.nodes):
            if n.op != "Add" or len(n.inputs) != 2:
                continue
            x = next((i for i in n.inputs if g.is_dyn(i)), None)
            cst = next((i for i in n.inputs if i is not None and not g.is_dyn(i)), None)
            p = prod.get(x)
            if x is None or cst is None or p is None or p.op != "MatMul" or "bias" in p.attrs or not single_use(g, x, cons):
                continue
            if g.is_dyn(p.inputs[1]) or len(g.t(p.inputs[1]).shape) != 2:
                continue
            N = g.t(p.inputs[1]).shape[1]
            v = np.asarray(g.t(cst).value, np.float32)
            if v.size != N or (v.ndim and v.shape[-1] != N) or g.t(n.outputs[0]).shape != g.t(x).shape:
                continue
            p.attrs["bias"] = v.reshape(N)
            p.outputs = n.outputs
            g.nodes.remove(n)
            changed = True
            break



def fuse_residual(g):
    """Add(conv_out, r) -> conv with the residual r added in its epilogue (the conv moves to the Add's place)."""
    changed = True
    while changed:
        changed = False
        prod, cons = g.producers(), g.consumers()
        for i, n in enumerate(g.nodes):
            if n.op != "Add" or len(n.inputs) != 2 or not all(g.is_dyn(x) for x in n.inputs) or n.inputs[0] == n.inputs[1]:
                continue
            if not (g.t(n.inputs[0]).shape == g.t(n.inputs[1]).shape == g.t(n.outputs[0]).shape):
                continue
            cands = [x for x in n.inputs if prod.get(x) is not None and single_use(g, x, cons)
                     and (prod[x].op == "Conv" or (prod[x].op == "MatMul" and not g.is_dyn(prod[x].inputs[1])
                                                   and len(g.t(prod[x].inputs[1]).shape) == 2))
                     and "act" not in prod[x].attrs and "res" not in prod[x].attrs]
            if not cands:
                continue
            x = max(cands, key=lambda t: g.nodes.index(prod[t]))
            p = prod[x]
            p.attrs["res"] = True                # the residual becomes an extra input (conv: 2nd, matmul: 3rd)
            other = n.inputs[1] if x == n.inputs[0] else n.inputs[0]
            p.inputs = [p.inputs[0], other] if p.op == "Conv" else [p.inputs[0], p.inputs[1], other]
            p.outputs = n.outputs
            g.nodes.remove(p)                 # p runs before the Add; it now runs where the Add was
            g.nodes[g.nodes.index(n)] = p
            changed = True
            break


def act_of(g, n):
    if n.op == "Relu":
        return ("relu", 0.0, 0.0)
    if n.op == "Sigmoid":
        return ("sigmoid", 0.0, 0.0)
    if n.op == "Tanh":
        return ("tanh", 0.0, 0.0)
    if n.op == "LeakyRelu":
        return ("leaky", n.attrs.get("alpha", 0.01), 0.0)
    if n.op == "HardSigmoid":
        return ("hsig", n.attrs.get("alpha", 0.2), n.attrs.get("beta", 0.5))
    if n.op == "HardSwish":
        return ("hswish", 0.0, 0.0)
    if n.op == "Clip":
        lo = n.attrs.get("min", -np.inf)
        hi = n.attrs.get("max", np.inf)
        if len(n.inputs) > 1 and n.inputs[1]:
            lo = float(cval(g, n.inputs[1]))
        if len(n.inputs) > 2 and n.inputs[2]:
            hi = float(cval(g, n.inputs[2]))
        return ("clip", float(max(lo, -3.4e38)), float(min(hi, 3.4e38)))
    return None


def fuse_activation(g):
    """Activation after a Conv / ConvTranspose / ChannelAffine / binary op whose output it alone uses: fuse it."""
    changed = True
    while changed:
        changed = False
        prod, cons = g.producers(), g.consumers()
        for n in g.nodes:
            if n.op not in ACTS:
                continue
            x = n.inputs[0]
            p = prod.get(x)
            if p is None or not single_use(g, x, cons) or "act" in p.attrs:
                continue
            if p.op not in ("Conv", "ConvTranspose", "ChannelAffine", "Add", "Sub", "Mul", "Div") and not (
                    p.op == "MatMul" and not g.is_dyn(p.inputs[1])):
                continue
            p.attrs["act"] = act_of(g, n)
            p.outputs = n.outputs
            g.nodes.remove(n)
            changed = True
            break


def dce(g):
    changed = True
    while changed:
        cons = g.consumers()
        keep = [n for n in g.nodes if any(o and (o == g.output or cons.get(o)) for o in n.outputs)]
        changed = len(keep) != len(g.nodes)
        g.nodes = keep


def explicit_padding(g):
    """Give each padded nhwc conv a zero-padded copy of its input, so every output pixel takes the fast tiled path
    instead of the clipped border path. The copy is cheap next to the conv itself."""
    from .ir import Node as N
    out = []
    for n in g.nodes:
        if n.op in ("Conv",) and any(n.attrs["pads"]) and g.t(n.inputs[0]).layout == "nhwc":
            X, Y = g.t(n.inputs[0]), g.t(n.outputs[0])
            (pt, pl), (kh, kw) = n.attrs["pads"], n.attrs["k"]
            (sh, sw), (dh, dw) = n.attrs["s"], n.attrs["d"]
            hp = max(X.shape[2] + pt, (Y.shape[2] - 1) * sh + (kh - 1) * dh + 1)
            wp = max(X.shape[3] + pl, (Y.shape[3] - 1) * sw + (kw - 1) * dw + 1)
            pb, pr = hp - X.shape[2] - pt, wp - X.shape[3] - pl
            xp = g.fresh(n.inputs[0], (1, X.shape[1], hp, wp))
            g.t(xp).layout = "nhwc"
            pads = g.const(np.array([0, 0, pt, pl, 0, 0, pb, pr], np.int64))
            out.append(N("Pad", [n.inputs[0], pads], [xp], {"mode": "constant"}))
            n.inputs = [xp] + n.inputs[1:]
            n.attrs["pads"] = [0, 0]
        out.append(n)
    g.nodes = out


# ---------------------------------------------------------------- elementwise fusion
EW_BINARY = {"Add", "Sub", "Mul", "Div", "Max", "Min"}


def _ew_ok(g, n):
    """An elementwise node the fused kernel can compute 4 lanes at a time: binary ops (+ fused activation) or an
    activation, every dynamic input the output's shape, constants scalar, logical (dense row-major) layout."""
    if not n.outputs or n.outputs[0] is None or g.t(n.outputs[0]).layout != "logical":
        return False
    sh = g.t(n.outputs[0]).shape
    if n.op in EW_BINARY and len(n.inputs) == 2:
        pass
    elif n.op in ACTS and len(g.dyn_inputs(n)) == 1:
        if n.op == "Clip" and any(i is not None and g.is_dyn(i) for i in n.inputs[1:]):
            return False
    else:
        return False
    for i in n.inputs[:2] if n.op in EW_BINARY else n.inputs[:1]:
        if i is None:
            return False
        if g.is_dyn(i):
            if g.t(i).shape != sh:
                return False
        elif g.t(i).numel != 1:
            return False
    return True


def fuse_elementwise(g):
    """Runs of consecutive elementwise nodes that feed each other become one FusedEW node: one pass over memory,
    vectorised, instead of one pass per op (e.g. GELU exported as 8 ops)."""
    cons = g.consumers()
    out, i, nodes = [], 0, g.nodes
    while i < len(nodes):
        n = nodes[i]
        if not _ew_ok(g, n):
            out.append(n); i += 1
            continue
        region, produced = [n], {n.outputs[0]}
        j = i + 1
        while j < len(nodes) and _ew_ok(g, nodes[j]) and any(x in produced for x in nodes[j].inputs) \
                and g.t(nodes[j].outputs[0]).shape == g.t(n.outputs[0]).shape:
            region.append(nodes[j]); produced.add(nodes[j].outputs[0]); j += 1
        if len(region) < 2:
            out.append(n); i += 1
            continue
        rset = {id(r) for r in region}
        ext, prog, ref = [], [], {}
        for r in region:
            ops = []
            for x in (r.inputs[:2] if r.op in EW_BINARY else r.inputs[:1]):
                if x in ref:
                    ops.append(("v", ref[x]))
                elif g.is_dyn(x):
                    if x not in ext:
                        ext.append(x)
                    ops.append(("in", ext.index(x)))
                else:
                    ops.append(("c", float(np.asarray(g.t(x).value).reshape(()))))
            if r.op in EW_BINARY:
                prog.append(dict(op=r.op, args=ops, act=r.attrs.get("act")))
            else:
                prog.append(dict(op="Act", args=ops, act=act_of(g, r)))
            ref[r.outputs[0]] = len(prog) - 1
        outs = [r.outputs[0] for r in region
                if r.outputs[0] == g.output or any(id(c) not in rset for c in cons.get(r.outputs[0], []))]
        out.append(Node("FusedEW", ext, outs, dict(prog=prog, out_steps=[ref[o] for o in outs]), name="fused_" + region[-1].name))
        i = j
    g.nodes = out
