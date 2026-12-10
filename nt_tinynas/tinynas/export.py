"""Extract a chosen sub-network as a standalone static model, fold BatchNorm into conv, export ONNX
(section 11).

  python -m tinynas.export --ckpt runs/nt_sn_klein/supernet.pt --cfg w24_d3_k3_r96
  python -m tinynas.export --ckpt runs/nt_sn_klein/supernet.pt --top3 runs/nt_sn_klein/search/top3.json --rank 1

Steps: BN-recalibrate the sub-network on training images -> copy the weight slices into a plain
StaticStudent -> check it matches the supernet -> fold BN -> check again -> save
<name>.pt (state dict + cfg) and <name>.onnx (opset 17, input "x" 1x3xRxR RGB in [0,1], output
"y" 1x3x64x64 in [0,1]). The camera frame must be resized to R x R on the Pi (cv2.INTER_AREA).
"""
import argparse
import json
import os

import numpy as np
import torch

from .common import atomic_torch_save, cfg_name, parse_cfg, pick_device
from .evaluate import build_eval_sets, costs_for, load_supernet
from .recalibrate import recalibrate
from .space import load_lut, strip
from .supernet import StaticStudent, extract_subnet, fold_bn, resize_input


def onnx_export(model, x, path, opset=17):
    tmp = path + ".tmp"
    kw = dict(opset_version=opset, input_names=["x"], output_names=["y"], do_constant_folding=True)
    try:
        torch.onnx.export(model, x, tmp, dynamo=False, **kw)
    except TypeError:                       # older torch without the dynamo argument
        torch.onnx.export(model, x, tmp, **kw)
    os.replace(tmp, path)


def add_onnx_metadata(path, meta):
    """Store the sub-network config in the ONNX file (metadata_props), so the Pi demo can read R."""
    import onnx
    m = onnx.load(path)
    for k, v in meta.items():
        p = m.metadata_props.add(); p.key, p.value = k, v
    tmp = path + ".tmp"
    onnx.save(m, tmp)
    os.replace(tmp, path)


def load_static(path):
    """Load an exported .pt (BN-folded StaticStudent)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = fold_bn(StaticStudent(ck["cfg"]))
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck["cfg"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default=None, help="e.g. w24_d3_k3_r96")
    ap.add_argument("--top3", default=None, help="top3.json from search.py (use with --rank)")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--data", default="klein")
    ap.add_argument("--calib_n", type=int, default=500)
    ap.add_argument("--name", default=None, help="output basename (default nt_tinynas_<cfg>)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--lut", default="latency_lut.json")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.top3:
        with open(a.top3) as f:
            cfg = strip(json.load(f)["top3"][a.rank - 1])
    elif a.cfg:
        cfg = parse_cfg(a.cfg)
    else:
        raise SystemExit("give --cfg or --top3")
    dev = pick_device(a.device)
    sup, ck = load_supernet(a.ckpt, dev)
    calib, ev = build_eval_sets(a.data, "val", dev, ck["args"].get("val_frac", 0.15), ck["args"].get("seed", 0))
    recalibrate(sup, cfg, calib, a.calib_n)

    R = cfg["res"]
    x = resize_input(ev.X[:16].float() / 255, R).cpu()
    with torch.no_grad():
        # compare everything on the CPU in fp32: a GPU reference differs by ~1e-3 because of TF32 convolutions
        sup_cpu = sup.cpu().eval()
        ref = sup_cpu(x)
        static = extract_subnet(sup_cpu, cfg).eval()
        d1 = (static(x) - ref).abs().max().item()
        folded = fold_bn(static).eval()
        d2 = (folded(x) - ref).abs().max().item()
    print(f"{cfg_name(cfg)}: max |static - supernet| {d1:.2e}   max |folded - supernet| {d2:.2e}")
    assert d1 < 1e-4 and d2 < 1e-4, "extracted model does not match the supernet"

    name = a.name or f"nt_tinynas_{cfg_name(cfg)}"
    out = a.out or os.path.join(os.path.dirname(a.ckpt), "export")
    os.makedirs(out, exist_ok=True)
    c = costs_for(cfg, ck.get("feasible"), lut=load_lut(a.lut))
    atomic_torch_save(dict(cfg=cfg, state_dict=folded.state_dict(), input_res=R, bn_folded=True,
                           gmacs=c.get("gmacs"), params=c.get("params"), est_ms=c.get("est_ms")), os.path.join(out, name + ".pt"))
    onnx_path = os.path.join(out, name + ".onnx")
    onnx_export(folded, torch.rand(1, 3, R, R), onnx_path, a.opset)
    add_onnx_metadata(onnx_path, dict(tinynas_cfg=json.dumps(cfg), input_res=str(R), output_res="64"))
    print(f"wrote {os.path.join(out, name + '.pt')} and {onnx_path}  (input x: 1x3x{R}x{R} RGB [0,1] -> y: 1x3x64x64)")
    print(f"GMACs {c.get('gmacs'):.4f}  params {c.get('params')}  est_ms {c.get('est_ms'):.1f}")
    try:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1   # avoids affinity errors under Slurm
        s = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        xo = x[:1].cpu().numpy().astype(np.float32)
        yo = s.run(None, {"x": xo})[0]
        print(f"onnxruntime check: max |onnx - torch| {np.abs(yo - folded(torch.from_numpy(xo)).detach().numpy()).max():.2e}")
    except ImportError:
        print("onnxruntime not installed; skipped the ONNX numerical check")


if __name__ == "__main__":
    main()
