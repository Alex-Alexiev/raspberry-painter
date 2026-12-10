"""Command line.
  python -m nt_onnx2pi compile model.onnx -o build/model [--input-shape 1,3,64,64] [--persistent] [--no-fuse]
  python -m nt_onnx2pi verify build/model --onnx model.onnx [--images a.jpg b.png] [--threads 3] [--bench 200]
  python -m nt_onnx2pi run model.onnx -o build/model [...]      # compile + verify + benchmark
"""
import argparse
import sys

from . import compile_model


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nt_onnx2pi", description="Compile an ONNX model to NEON C++ for the Raspberry Pi.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("compile", "run"):
        p = sub.add_parser(cmd)
        p.add_argument("onnx")
        p.add_argument("-o", "--out", required=True, help="output directory")
        p.add_argument("--input-shape", help="e.g. 1,3,64,64 (needed when the model input has dynamic dims)")
        p.add_argument("--persistent", action="store_true", help="every activation keeps its own buffer across frames")
        p.add_argument("--no-fuse", action="store_true", help="skip folding/fusion (for debugging)")
        p.add_argument("--winograd", default="f43", help="f43 (default: 3x3 -> F(4x4,3x3), 5x5 -> F(2x2,5x5)) | f23 | off | explicit, e.g. 3:F4_3,5:off")
    for cmd in ("verify", "run"):
        p = sub.choices[cmd] if cmd == "run" else sub.add_parser(cmd)
        if cmd == "verify":
            p.add_argument("out")
            p.add_argument("--onnx", required=True)
        p.add_argument("--images", nargs="*", default=[])
        p.add_argument("--threads", type=int, default=3)
        p.add_argument("--bench", type=int, default=200)
        p.add_argument("--atol", type=float, default=1e-4)
        p.add_argument("--debug", action="store_true", help="compare every layer with the ONNX reference evaluator")
    a = ap.parse_args(argv)
    if a.cmd in ("compile", "run"):
        shape = tuple(int(v) for v in a.input_shape.split(",")) if a.input_shape else None
        print(compile_model(a.onnx, a.out, shape, a.persistent, not a.no_fuse, a.winograd), end="")
    if a.cmd in ("verify", "run"):
        from .verify import debug, verify
        if a.debug:
            debug(a.out, a.onnx, a.threads)
        ok = verify(a.out, a.onnx if a.cmd == "verify" else a.onnx, a.images, a.threads, bench=a.bench, atol=a.atol)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
