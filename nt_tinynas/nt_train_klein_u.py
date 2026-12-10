"""Train a tinynas_u architecture with the project's train_klein.py recipe, unchanged (read-only use).

  python nt_tinynas/nt_train_klein_u.py --name nt_kr_<cfg> --arch nt --size w128_d2_k5_r64_l2_s1_p1   (+ any train_klein.py args)
  python nt_tinynas/nt_train_klein_u.py --name nt_kr_unet_m --arch unet --size m                      (control: models.Student)

Run from the pool root. Only models.build is extended (arch "nt": size = a tinynas_u config name, built as UStatic).
r64 configs run train_klein.py itself; r96/r128 configs run nt_tinynas/nt_train_klein_res.py (train_klein.py with
--in_res R: inputs kept at R x R, everything else identical). After training, exports ONNX
(input x 1x3xRxR, output y 1x3x64x64) to nt_tinynas/runs/nt_klein_recipe/<name>.onnx.
"""
import os
import runpy
import sys

ROOT = os.getcwd()
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "nt_tinynas"))
import torch          # noqa: E402
import models         # noqa: E402
from tinynas_u.common import parse_cfg   # noqa: E402
from tinynas_u.supernet import UStatic   # noqa: E402

_orig_build = models.build


def build(arch="unet", size="m"):
    if arch == "nt":
        cfg = parse_cfg(size)
        return UStatic(cfg)
    return _orig_build(arch, size)


models.build = build

if __name__ == "__main__":
    argv = sys.argv[1:]
    name = argv[argv.index("--name") + 1]
    arch = argv[argv.index("--arch") + 1] if "--arch" in argv else "unet"
    size = argv[argv.index("--size") + 1] if "--size" in argv else "m"
    R = parse_cfg(size)["res"] if arch == "nt" else 64
    script = "train_klein.py" if R == 64 else "nt_tinynas/nt_train_klein_res.py"
    sys.argv = [script] + argv + ([] if R == 64 else ["--in_res", str(R)])
    print("NT_SCRIPT", script, "in_res", R, flush=True)
    runpy.run_path(os.path.join(ROOT, script), run_name="__main__")

    out = os.path.join(ROOT, "nt_tinynas/runs/nt_klein_recipe"); os.makedirs(out, exist_ok=True)
    ck = torch.load(os.path.join(ROOT, "ckpt", f"{name}.pt"), map_location="cpu", weights_only=False)
    net = build(arch, size); net.load_state_dict(ck["sd"]); net.eval()
    onx = os.path.join(out, f"{name}.onnx")
    from tinynas.export import onnx_export      # handles torch versions with / without the dynamo argument
    onnx_export(net, torch.rand(1, 3, R, R), onx)
    if R != 64:      # record the input size for aa_exp_metrics.run_onnx (it also reads the input shape)
        from tinynas.export import add_onnx_metadata
        add_onnx_metadata(onx, dict(input_res=str(R), output_res="64"))
    print("NT_EXPORTED", onx, "params", sum(p.numel() for p in net.parameters()), flush=True)
