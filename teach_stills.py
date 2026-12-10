"""klein targets for still images.  python teach_stills.py train 0/3   |   python teach_stills.py test"""
import os, sys, numpy as np, torch, torch.nn.functional as F, time
from klein import Klein
split = sys.argv[1]; si, sn = map(int, (sys.argv[2] if len(sys.argv) > 2 else "0/1").split("/"))
X = np.load(f"data/{split}.npz")["x"]                       # uint8 [N,128,128,3]
MORE = os.environ.get("MORE"); perm = np.random.default_rng(0).permutation(len(X))
idx = np.arange(len(X)) if split in ("test", "big") else perm[3000:] if MORE else perm[:3000]
idx = idx[si::sn]; K = Klein(); out = []; t0 = time.time()
for j in range(0, len(idx), 16):
    y = K(X[idx[j:j + 16]]); t = torch.from_numpy(y).permute(0, 3, 1, 2).float()
    out.append(F.interpolate(t, size=(128, 128), mode="area").round().byte().permute(0, 2, 3, 1).numpy())
    if j % 160 == 0: print(split, j, len(idx), f"{time.time() - t0:.0f}s", flush=True)
sfx = "" if sn == 1 else f".{si}"
np.savez(f"data/{'more' if MORE else split}_{os.environ.get('TAG', 'klein')}{sfx}.npz", x=X[idx], y=np.concatenate(out), idx=idx); print("DONE", (time.time() - t0) / len(idx), "s/img")
