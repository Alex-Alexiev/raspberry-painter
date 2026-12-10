"""Score the hand-designed Van Gogh students (Johnson-style CNNs and U-Nets trained with the same pipeline/train_klein.py
recipe, plus the original klein_s/m/l) on the project's held-out yardstick, with the same code as
u_heldout_eval.py (exp_metrics). Writes nas/runs/hand_eval.json. Run from the pool root."""
import json, os, sys, torch, lpips
sys.path.insert(0, os.path.join(os.getcwd(), "pipeline"))
from exp_metrics import load_heldout, metrics, run_onnx
dev = os.environ.get("DEV", "cuda:0" if torch.cuda.is_available() else "cpu")
H = load_heldout("klein", "data", dev)
lv = lpips.LPIPS(net="vgg", verbose=False).to(dev); la = lpips.LPIPS(net="alex", verbose=False).to(dev)
models = {f"johnson/{n}": f"ckpt/{n}_klein.onnx" for n in ("johnson_w16_d2", "johnson_w32_d3", "johnson_w64_d5", "johnson_ds_w32_d3")}
models.update({f"unet/{s}": f"ckpt/unet_{s}_klein.onnx" for s in ("s", "m", "l")})
models.update({f"unet_original/{s}": f"ckpt/klein_{s}.onnx" for s in ("s", "m", "l")})
res = {}
for k, p in models.items():
    if not os.path.exists(p):
        print("missing", p, flush=True); continue
    o_s, o_v, r = run_onnx(p, H)
    res[k] = dict(onnx=p, input_res=r, **metrics(o_s, o_v, H, lv, la))
    print(k, {a: round(b, 4) for a, b in res[k].items() if isinstance(b, float)}, flush=True)
out = "nas/runs/hand_eval.json"
json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
print("NT_HAND_EVAL_DONE")
