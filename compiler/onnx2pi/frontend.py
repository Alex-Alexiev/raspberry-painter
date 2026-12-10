"""Load an ONNX model, fix the input shape, and fold everything that does not depend on the input."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .ir import Graph, Node, Tensor

NONDET = {"RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike", "Multinomial", "Bernoulli"}


def attrs_of(node):
    d = {}
    for a in node.attribute:
        v = helper.get_attribute_value(a)
        if isinstance(v, bytes):
            v = v.decode()
        elif isinstance(v, list) and v and isinstance(v[0], bytes):
            v = [x.decode() for x in v]
        elif isinstance(v, onnx.TensorProto):
            v = numpy_helper.to_array(v)
        d[a.name] = v
    return d


def load(path, input_shape=None):
    model = onnx.load(path)
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 13)
    g = model.graph
    init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    ins = [i for i in g.input if i.name not in init]
    if len(ins) != 1 or len(g.output) != 1:
        raise ValueError(f"need exactly one input and one output, got {len(ins)} inputs and {len(g.output)} outputs")
    inp = ins[0]
    if inp.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError("the model input must be float32")
    dims = [d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else None for d in inp.type.tensor_type.shape.dim]
    if input_shape is not None:
        if len(input_shape) != len(dims):
            raise ValueError(f"--input-shape has rank {len(input_shape)}, the model input has rank {len(dims)}")
        dims = list(input_shape)
    if any(d is None for d in dims):
        raise ValueError(f"input '{inp.name}' has dynamic dims {dims}; pass --input-shape")
    for n in g.node:
        if n.domain not in ("", "ai.onnx"):
            raise NotImplementedError(f"custom-domain op {n.domain}::{n.op_type}")

    # Run the model once on a random input with ONNX's reference evaluator. This gives the exact shape of every
    # intermediate tensor and the value of everything that does not depend on the input (shape arithmetic, etc.).
    from onnx.reference import ReferenceEvaluator
    x = np.random.default_rng(0).random(dims, dtype=np.float32)
    vals = ReferenceEvaluator(model).run(None, {inp.name: x}, intermediate=True)

    const = dict(init)
    tensors, nodes = {}, []
    for n in g.node:
        real_in = [i for i in n.input if i]
        if n.op_type == "Constant" or n.op_type in ("Shape", "Size") or (
                n.op_type not in NONDET and all(i in const for i in real_in)):
            for o in n.output:
                if o:
                    const[o] = np.asarray(vals[o])
            continue
        for o in n.output:
            if not o:
                continue
            v = np.asarray(vals[o])
            if v.dtype != np.float32:
                raise NotImplementedError(f"{n.op_type} '{n.name}' makes the non-float32 tensor '{o}' ({v.dtype}) at run "
                                          "time; only float32 activations are supported")
            tensors[o] = Tensor(o, tuple(v.shape))
        nodes.append(Node(n.op_type, [i if i else None for i in n.input], [o if o else None for o in n.output],
                          attrs_of(n), n.name))
    for name, v in const.items():
        tensors.setdefault(name, Tensor(name, tuple(np.shape(v)), np.asarray(v)))
    tensors[inp.name] = Tensor(inp.name, tuple(dims))
    out = g.output[0].name
    if out not in tensors or tensors[out].const:
        raise ValueError("the model output does not depend on its input")
    return Graph(tensors, nodes, inp.name, out, opset)
