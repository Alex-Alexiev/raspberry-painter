"""Score the U-Net TinyNAS models (shared weights / fine-tuned / from scratch) on the project's held-out yardstick,
with the same code as aa_nas_eval.py (aa_exp_metrics: LPIPS-VGG/Alex on stills and video, flow-warped temporal error).
Read-only use of the project code; writes nt_tinynas/runs/nt_u_heldout_eval.json. Run from the pool root."""
import glob, json, os, sys, torch, lpips
sys.path.insert(0, os.getcwd())
from aa_exp_metrics import load_heldout, metrics, run_onnx
dev = os.environ.get("DEV", "cuda:0" if torch.cuda.is_available() else "cpu")
H = load_heldout("klein", "data", dev)
lv = lpips.LPIPS(net="vgg", verbose=False).to(dev); la = lpips.LPIPS(net="alex", verbose=False).to(dev)
T = "nt_tinynas/runs"
models = {}
for c in ("w128_d2_k5_r96_l2_s1_p1", "w128_d2_k5_r64_l2_s1_p1", "w128_d2_k5_r96_l2_s1_p0"):
    models[f"shared/{c}"] = f"{T}/nt_sn_u/export/nt_tinynas_u_{c}.onnx"
    models[f"finetuned/{c}"] = f"{T}/nt_ft_u/{c}/nt_tinynas_u_ft_{c}.onnx"
    models[f"scratch/{c}"] = f"{T}/nt_scratch_u/{c}/nt_tinynas_u_scratch_{c}.onnx"
res = {}
for k, p in models.items():
    o_s, o_v, r = run_onnx(p, H)
    res[k] = dict(onnx=p, input_res=r, **metrics(o_s, o_v, H, lv, la))
    print(k, {a: round(b, 4) for a, b in res[k].items() if isinstance(b, float)}, flush=True)
json.dump(res, open(f"{T}/nt_u_heldout_eval.json", "w"), indent=1)
print("NT_U_EVAL_DONE")
