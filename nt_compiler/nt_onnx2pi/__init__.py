"""nt_onnx2pi: compile an ONNX model into a standalone NEON C++ program for the Raspberry Pi.

Stages: (1) simplify the graph (fold BatchNorm, fuse residual adds and activations into convs), (2) build a flat
layer list with every shape and layout known, (3) plan memory (one static arena, aliases for reshape/concat/in-place,
optional persistent buffers), (4) pick a kernel template per layer filled with its exact sizes, (5) emit C++ with the
camera preprocessing and LED postprocessing, (6) verify against ONNX Runtime and benchmark (verify.py).
"""
import os

from . import codegen, frontend, layout, memory, passes


def compile_model(onnx_path, outdir, input_shape=None, persistent=False, fuse=True, winograd="f43"):
    g = frontend.load(onnx_path, input_shape)
    passes.run(g, fuse=fuse)
    layout.assign(g)
    if fuse:
        passes.explicit_padding(g)
        passes.fuse_elementwise(g)
    memory.make_views(g, persistent)
    offsets, arena = memory.plan(g, persistent)
    name = os.path.splitext(os.path.basename(onnx_path))[0]
    return codegen.generate(g, offsets, arena, outdir, name, persistent, winograd)
