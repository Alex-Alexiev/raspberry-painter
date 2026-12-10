"""Does this env's teacher reproduce the existing Van Gogh targets? Run pipeline/klein.py's Klein on 24 inputs of data/train_klein.0.npz
and of data/big_field.0.npz-free big.npz (speed), compare with stored y (L1 on 0-255, at 128 px)."""
import os, sys, time; sys.path.insert(0, os.path.join(os.getcwd(), "pipeline"))
import numpy as np, torch, torch.nn.functional as F
from klein import Klein
d = np.load("data/train_klein.0.npz"); X, Y = d["x"][:24], d["y"][:24]
T = Klein(); T(X[:1]); t0 = time.time(); O = T(X)
dt = (time.time() - t0) / len(X)
O = F.interpolate(torch.from_numpy(O).permute(0, 3, 1, 2).float(), size=(128, 128), mode="area").round().permute(0, 2, 3, 1).numpy()
l1 = np.abs(O - Y.astype(np.float32)).mean(axis=(1, 2, 3))
print(f"{dt:.2f} s/img; L1 vs stored targets per image: mean {l1.mean():.2f} median {np.median(l1):.2f} max {l1.max():.2f}")
ref = np.abs(Y[1:].astype(np.float32) - Y[:-1]).mean(); print(f"(for scale: L1 between different stored targets {ref:.2f})")
np.save("nas/runs/dit/check_klein.npy", np.stack([X, Y, O.astype(np.uint8)]))
