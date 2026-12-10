"""Held-out scores (same code as aa_nas_eval.py) for the train_klein.py-recipe runs and the saved klein_m.
Run from the pool root:  python nt_tinynas/nt_kr_eval.py [onnx ...]   -> nt_tinynas/runs/nt_klein_recipe/heldout_eval.json"""
import glob, json, os, sys, torch, lpips
sys.path.insert(0, os.getcwd())
from aa_exp_metrics import load_heldout, metrics, run_onnx
dev = os.environ.get("DEV", "cuda:0" if torch.cuda.is_available() else "cpu")
H = load_heldout("klein", "data", dev)
lv = lpips.LPIPS(net="vgg", verbose=False).to(dev); la = lpips.LPIPS(net="alex", verbose=False).to(dev)
paths = sys.argv[1:] or ["ckpt/klein_m.onnx"] + sorted(glob.glob("nt_tinynas/runs/nt_klein_recipe/nt_kr_*.onnx"))
res = {}
for p in paths:
    o_s, o_v, r = run_onnx(p, H)
    res[os.path.basename(p)[:-5]] = dict(onnx=p, input_res=r, **metrics(o_s, o_v, H, lv, la))
    print(os.path.basename(p), {a: round(b, 4) for a, b in res[os.path.basename(p)[:-5]].items() if isinstance(b, float)}, flush=True)
out = "nt_tinynas/runs/nt_klein_recipe/heldout_eval.json"; os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1); print("NT_KR_EVAL_DONE")
