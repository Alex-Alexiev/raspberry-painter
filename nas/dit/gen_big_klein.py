"""Van Gogh (klein) teacher targets for data/big.npz (24k CelebA-HQ + COCO stills, 128 px), the set the other styles' big_<tag>
shards use. Same layout as data/big_<tag>.<k>.npz: shard k = big.npz[k::8], x/y uint8 [3000,128,128,3], idx.
Teacher = pipeline/klein.py's Klein (FLUX.2-klein-4B, 4 steps, seed 0, 512 px), output area-resized to 128.
Writes nas/data/big_klein.<k>.npz (never data/). Resumable: partial results in <out>.part.npz every 200 images.
  python nas/dit/gen_big_klein.py --shard 0"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.getcwd(), "pipeline"))
import numpy as np, torch, torch.nn.functional as F
from klein import Klein

ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, required=True); ap.add_argument("--nshards", type=int, default=8)
ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
OUT = os.path.join("nas", "data"); os.makedirs(OUT, exist_ok=True)
out = os.path.join(OUT, f"big_klein.{a.shard}.npz"); part = out[:-4] + ".part.npz"
if os.path.exists(out):
    print("exists", out); sys.exit(0)
B = np.load("data/big.npz", mmap_mode="r")["x"]; idx = np.arange(a.shard, len(B), a.nshards)
if a.limit:
    idx = idx[:a.limit]
X = np.asarray(B[idx]); Y = np.zeros_like(X); done = 0
if os.path.exists(part):
    p = np.load(part); done = int(p["done"]); Y[:done] = p["y"][:done]; print("resumed at", done, flush=True)
T = Klein()
t0 = time.time()
for i in range(done, len(X)):
    y = T(X[i:i + 1])                                                   # [1,512,512,3]
    t = torch.from_numpy(y).permute(0, 3, 1, 2).float()
    Y[i] = F.interpolate(t, size=(128, 128), mode="area").round().byte().permute(0, 2, 3, 1).numpy()[0]
    if (i + 1) % 200 == 0 or i + 1 == len(X):
        np.savez(part[:-4] + ".tmp.npz", y=Y, done=i + 1); os.replace(part[:-4] + ".tmp.npz", part)
        print(f"{i + 1}/{len(X)} {(time.time() - t0) / (i + 1 - done):.2f}s/img", flush=True)
np.savez(out, x=X, y=Y, idx=idx); os.remove(part)
print("NT_BIG_KLEIN_DONE", out, flush=True)
