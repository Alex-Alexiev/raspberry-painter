"""Stage 2, the layer list: give every activation a layout.
Image ops (conv, pooling, resize, ...) run channels-last ("nhwc"): the NEON kernels vectorise over channels.
Elementwise ops keep whatever layout their input has. Everything else (reshape, matmul, softmax, ...) runs in the
ONNX order ("logical"). ToNHWC / ToNCHW nodes are inserted where the two meet.
"""
from .ir import Node

IMAGE_OPS = {"Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool",
             "DepthToSpace", "SpaceToDepth"}
UNARY = {"Relu", "Sigmoid", "Tanh", "LeakyRelu", "Clip", "HardSigmoid", "HardSwish", "Erf", "Sqrt", "Exp", "Log",
         "Abs", "Neg", "Reciprocal", "Elu", "Softplus", "Floor", "Ceil", "Gelu", "Sin", "Cos", "Softsign", "Selu"}
BINARY = {"Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "PRelu"}


def is_4d1(g, name):
    return name is not None and len(g.t(name).shape) == 4 and g.t(name).shape[0] == 1


def is_image(g, n):
    x = n.inputs[0] if n.inputs else None
    if n.op in IMAGE_OPS:
        if not is_4d1(g, x):
            raise NotImplementedError(f"{n.op} '{n.name}' needs a 4-D input with batch 1, got {g.t(x).shape}")
        return True
    if n.op == "ChannelAffine":
        return is_4d1(g, x)
    if n.op == "Resize":
        y = g.t(n.outputs[0]).shape
        return is_4d1(g, x) and y[:2] == g.t(x).shape[:2] and n.attrs.get("mode", "nearest") in ("nearest", "linear")
    if n.op == "Concat":
        ins = [i for i in n.inputs if i]
        axis = n.attrs.get("axis", 1)
        return (all(g.is_dyn(i) and is_4d1(g, i) for i in ins) and (axis % 4) == 1)
    if n.op == "Pad":
        if not is_4d1(g, x):
            return False
        pads = pad_amounts(g, n)
        return pads is not None and pads[0] == pads[1] == pads[4] == pads[5] == 0
    return False


def pad_amounts(g, n):
    """Pads as [n0, c0, h0, w0, n1, c1, h1, w1] for a 4-D Pad, or None when they are not constant / use axes."""
    p = g.t(n.inputs[1]) if len(n.inputs) > 1 and n.inputs[1] else None
    if p is None and "pads" in n.attrs:  # opset < 11 keeps pads in an attribute
        return list(n.attrs["pads"])
    if p is None or not p.const or (len(n.inputs) > 3 and n.inputs[3]):
        return None
    return [int(v) for v in p.value]


def assign(g):
    layout = {}
    cons = g.consumers()
    x = g.input
    layout[x] = "nhwc" if is_4d1(g, x) and any(is_image(g, c) for c in cons.get(x, [])) else "logical"
    cache, out = {}, []

    def need(t, want):
        if t is None or not g.is_dyn(t) or layout[t] == want:
            return t
        if (t, want) not in cache:
            new = g.fresh(t, g.t(t).shape)
            out.append(Node("ToNHWC" if want == "nhwc" else "ToNCHW", [t], [new]))
            layout[new] = want
            cache[(t, want)] = new
        return cache[(t, want)]

    for n in g.nodes:
        dyn = g.dyn_inputs(n)
        if is_image(g, n):
            n.inputs = [need(i, "nhwc") for i in n.inputs]
            lay = "nhwc"
        elif n.op in UNARY or (n.op == "Pow" and not g.is_dyn(n.inputs[1]) and g.t(n.inputs[1]).numel == 1):
            lay = layout[dyn[0]]
        elif n.op in BINARY and len(n.inputs) == 2:
            yshape = g.t(n.outputs[0]).shape
            if len(dyn) == 2 and g.t(dyn[0]).shape == g.t(dyn[1]).shape == yshape:
                lay = "nhwc" if "nhwc" in (layout[dyn[0]], layout[dyn[1]]) else "logical"
            elif len(dyn) == 1 and g.t(next(i for i in n.inputs if i != dyn[0])).numel == 1 and g.t(dyn[0]).shape == yshape:
                lay = layout[dyn[0]]
            else:
                lay = "logical"
            n.inputs = [need(i, lay) for i in n.inputs]
        else:
            n.inputs = [need(i, "logical") for i in n.inputs]
            lay = "logical"
        for o in n.outputs:
            if o:
                layout[o] = lay if is_4d1(g, o) else "logical"
        out.append(n)
    g.nodes = out
    for t, lay in layout.items():
        g.t(t).layout = lay
