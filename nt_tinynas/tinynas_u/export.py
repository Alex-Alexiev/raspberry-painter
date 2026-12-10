"""Export tinynas_u sub-networks (adapted from tinynas/export.py): recalibrate BN, extract a UStatic, check it
matches the supernet, fold BN, save .pt + .onnx with the config in the ONNX metadata.

  python -m tinynas_u.export --ckpt runs/nt_sn_u/supernet.pt --cfg w32_d3_k5_r96_l2_s1_p1
  python -m tinynas_u.export --ckpt runs/nt_sn_u/supernet.pt --candidates runs/nt_sn_u/search/final_candidates.json

Steps: BN-recalibrate the sub-network on training images -> copy the weight slices into a plain
UStatic -> check it matches the supernet -> fold BN -> check again -> save
<name>.pt (state dict + cfg) and <name>.onnx (opset 17, input "x" 1x3xRxR RGB in [0,1], output
"y" 1x3x64x64 in [0,1]). The camera frame must be resized to R x R on the Pi (cv2.INTER_AREA).
"""
import argparse
import json
import os

import numpy as np
import torch

from tinynas.evaluate import build_eval_sets
from tinynas.export import add_onnx_metadata, onnx_export
from tinynas.recalibrate import recalibrate
from tinynas.space import profile_model

from .common import atomic_torch_save, cfg_name, parse_cfg, pick_device, strip
from .latency import load_latency
from .search import load_supernet
from .supernet import UStatic, extract_subnet, fold_bn, resize_input


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", default=None, help="e.g. w24_d3_k3_r96")
    ap.add_argument("--candidates", default=None, help="final_candidates.json from search.py: export every candidate")
    ap.add_argument("--data", default="klein")
    ap.add_argument("--calib_n", type=int, default=500)
    ap.add_argument("--name", default=None, help="output basename (default nt_tinynas_<cfg>)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--latency_model", default="latency_model.json")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.candidates:
        with open(a.candidates) as f:
            cfgs = [strip(c) for c in json.load(f)["candidates"]]
    elif a.cfg:
        cfgs = [parse_cfg(a.cfg)]
    else:
        raise SystemExit("give --cfg or --candidates")
    dev = pick_device(a.device)
    sup0, ck = load_supernet(a.ckpt, dev)
    calib, ev = build_eval_sets(a.data, "val", dev, ck["args"].get("val_frac", 0.15), ck["args"].get("seed", 0))
    lat = load_latency(a.latency_model)
    for cfg in cfgs:
        export_one(a, sup0, cfg, calib, ev, lat, dev)


def export_one(a, sup, cfg, calib, ev, lat, dev):
    sup = sup.to(dev)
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

    name = (a.name if a.name and not a.candidates else None) or f"nt_tinynas_u_{cfg_name(cfg)}"
    out = a.out or os.path.join(os.path.dirname(a.ckpt), "export")
    os.makedirs(out, exist_ok=True)
    st = UStatic(cfg)
    c = dict(profile_model(st, R), est_ms=lat(st, R))
    atomic_torch_save(dict(cfg=cfg, state_dict=folded.state_dict(), input_res=R, bn_folded=True,
                           gmacs=c.get("gmacs"), params=c.get("params"), est_ms=c.get("est_ms")), os.path.join(out, name + ".pt"))
    onnx_path = os.path.join(out, name + ".onnx")
    onnx_export(folded, torch.rand(1, 3, R, R), onnx_path, a.opset)
    add_onnx_metadata(onnx_path, dict(tinynas_cfg=json.dumps(cfg), input_res=str(R), output_res="64", space="tinynas_u"))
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
