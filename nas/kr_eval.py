"""Held-out scores (same code as nas_eval.py) for the pipeline/train_klein.py-recipe runs and the saved klein_m.
Run from the pool root:  python nas/kr_eval.py [onnx ...]   -> nas/runs/klein_recipe/heldout_eval.json"""
import glob, json, os, sys, torch, lpips
sys.path.insert(0, os.path.join(os.getcwd(), "pipeline"))
from exp_metrics import load_heldout, metrics, run_onnx
dev = os.environ.get("DEV", "cuda:0" if torch.cuda.is_available() else "cpu")
H = load_heldout("klein", "data", dev)
lv = lpips.LPIPS(net="vgg", verbose=False).to(dev); la = lpips.LPIPS(net="alex", verbose=False).to(dev)
paths = sys.argv[1:] or ["ckpt/klein_m.onnx"] + sorted(glob.glob("nas/runs/klein_recipe/kr_*.onnx"))
res = {}
for p in paths:
    o_s, o_v, r = run_onnx(p, H)
    res[os.path.basename(p)[:-5]] = dict(onnx=p, input_res=r, **metrics(o_s, o_v, H, lv, la))
    print(os.path.basename(p), {a: round(b, 4) for a, b in res[os.path.basename(p)[:-5]].items() if isinstance(b, float)}, flush=True)
out = "nas/runs/klein_recipe/heldout_eval.json"; os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1); print("NT_KR_EVAL_DONE")
