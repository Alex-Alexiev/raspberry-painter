"""Pi latency table for every config of the grid, from the per-layer model (layer_latency.py) applied to the layer
list the compiler (nt_compiler/nt_onnx2pi) generates for each config, with and without Winograd convolution.

  python -m tinynas_u.latency_table --coef latency_layers_coef.json --winograd f43 --out latency_table_u_f43.json
Honours TINYNAS_U_GRID like every tinynas_u step. Use the table anywhere a --latency_model is taken (latency.py
load_latency() recognises it); est_ms then means the compiled model's latency under the --winograd policy.
"""
import argparse
import json
import os
import sys
import tempfile
from multiprocessing import Pool

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # raspberry-painter
sys.path.insert(0, os.path.join(REPO, "nt_compiler"))

from .common import GRID, all_configs, cfg_name     # noqa: E402
from .layer_latency import predict                  # noqa: E402
from .supernet import UStatic, fold_bn              # noqa: E402

_COEF, _POLICIES = None, None


def _init(coef_path, policies):
    global _COEF, _POLICIES
    _COEF, _POLICIES = json.load(open(coef_path))["coef"], policies
    torch.set_num_threads(1)


def _one(cfg):
    from nt_onnx2pi import compile_model
    R = cfg["res"]
    m = fold_bn(UStatic(cfg)).eval()
    out = {}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.onnx")
        kw = {"dynamo": False} if "dynamo" in torch.onnx.export.__code__.co_varnames else {}
        torch.onnx.export(m, torch.rand(1, 3, R, R), p, opset_version=17, input_names=["x"], output_names=["y"], **kw)
        for pol in _POLICIES:
            od = os.path.join(d, pol)
            compile_model(p, od, winograd=pol)
            layers = json.load(open(os.path.join(od, "meta.json")))["layers"]
            out[pol] = round(predict(layers, _COEF), 3)
    return cfg_name(cfg), out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coef", default="latency_layers_coef.json")
    ap.add_argument("--winograd", default="f43", help="the deployment policy the table is for (also computes 'off' for comparison)")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfgs = all_configs()
    pols = [a.winograd] + (["off"] if a.winograd != "off" else [])
    with Pool(a.procs, initializer=_init, initargs=(a.coef, pols)) as pool:
        res = dict(pool.imap_unordered(_one, cfgs, chunksize=4))
    out = dict(kind="table", winograd=a.winograd, grid=GRID, coef=os.path.abspath(a.coef), n=len(res),
               table={k: v[a.winograd] for k, v in res.items()}, table_off={k: v.get("off") for k, v in res.items()})
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}: {len(res)} configs, policy {a.winograd}")


if __name__ == "__main__":
    main()
