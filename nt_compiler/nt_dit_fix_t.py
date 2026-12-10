"""Make a single-input DiT step model for nt_onnx2pi: fold a fixed timestep t into the graph (the whole timestep /
adaLN branch becomes constant) and take xt and cam as one 6-channel input x6 = concat(xt, cam) (the model's first op)."""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

src, t, dst = sys.argv[1], float(sys.argv[2]), sys.argv[3]
m = onnx.load(src)
g = m.graph
cat = next(n for n in g.node if n.op_type == "Concat" and list(n.input) == ["xt", "cam"])
for n in g.node:
    n.input[:] = ["x6" if i == cat.output[0] else i for i in n.input]
g.node.remove(cat)
keep = [i for i in g.input if i.name not in ("xt", "cam", "t")]
del g.input[:]
g.input.extend([helper.make_tensor_value_info("x6", TensorProto.FLOAT, [1, 6, 64, 64])] + keep)
g.initializer.append(numpy_helper.from_array(np.array([t], np.float32), "t"))
onnx.checker.check_model(m)
onnx.save(m, dst)
print("wrote", dst, "t =", t)
