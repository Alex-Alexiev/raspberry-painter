"""Intermediate representation: a flat, topologically ordered list of layers with every shape known."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Tensor:
    name: str
    shape: tuple
    value: "np.ndarray | None" = None  # set for constants (weights, folded shape arithmetic)
    layout: str = "logical"             # "logical" = ONNX row-major order; "nhwc" = channels-last (4-D, batch 1)
    view_of: "str | None" = None        # stored inside another tensor's buffer (reshape alias, concat slice, in place)
    view_off: int = 0                   # element offset inside that buffer
    pstride: int = 0                    # nhwc only: floats between neighbouring pixels (0 = dense, i.e. C)

    @property
    def const(self):
        return self.value is not None

    @property
    def numel(self):
        return int(np.prod(self.shape, dtype=np.int64))


@dataclass
class Node:
    op: str
    inputs: list
    outputs: list
    attrs: dict = field(default_factory=dict)
    name: str = ""


class Graph:
    def __init__(self, tensors, nodes, input, output, opset):
        self.tensors, self.nodes, self.input, self.output, self.opset = tensors, nodes, input, output, opset
        self._n = 0

    def t(self, name):
        return self.tensors[name]

    def is_dyn(self, name):
        return name is not None and not self.tensors[name].const

    def dyn_inputs(self, n):
        return [i for i in n.inputs if self.is_dyn(i)]

    def producers(self):
        return {o: n for n in self.nodes for o in n.outputs if o}

    def consumers(self):
        c = {}
        for n in self.nodes:
            for i in n.inputs:
                if i is not None:
                    c.setdefault(i, []).append(n)
        return c

    def fresh(self, base, shape, value=None):
        self._n += 1
        name = f"{base}__nt{self._n}"
        self.tensors[name] = Tensor(name, tuple(shape), value)
        return name

    def const(self, value, base="c"):
        v = np.asarray(value)
        return self.fresh(base, v.shape, v)

    def replace_uses(self, old, new):
        for n in self.nodes:
            n.inputs = [new if i == old else i for i in n.inputs]
        if self.output == old:
            self.output = new

    def root(self, name):
        """The tensor that owns the buffer `name` lives in (views can chain)."""
        while self.tensors[name].view_of is not None:
            name = self.tensors[name].view_of
        return name

    def offset(self, name):
        """Element offset of `name` inside its root buffer."""
        off = 0
        while self.tensors[name].view_of is not None:
            off += self.tensors[name].view_off
            name = self.tensors[name].view_of
        return off

    def pstride(self, name):
        t = self.tensors[name]
        return t.pstride or t.shape[1]
