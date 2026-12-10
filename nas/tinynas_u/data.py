"""Video pairs for the flow-warped temporal loss (as pipeline/train_klein.py), at the TinyNAS input size (128x128).

For every training clip (validation clips excluded, same split as tinynas.data.split_by_clip): input frames t and
t+1 for t = 0, 4, ..., 44, the klein teacher at t (64x64), and the RAFT flow t -> t+1 with its validity mask
(64x64, data/video/train_flow.npz). Cached as uint8 / float16 under nas/cache/.
"""
import glob
import os

import numpy as np
import torch

from tinynas.data import CACHE_DIR, REPO_DATA, TAG, _area


def load_video_pairs(val_clip_ids, root=REPO_DATA, every=4, cache_dir=CACHE_DIR):
    path = os.path.join(cache_dir, f"{TAG}_vpairs_val{len(val_clip_ids)}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["X0"], d["X1"], d["Y"], d["F"], d["M"]
    V = np.load(f"{root}/video/train.npy", mmap_mode="r"); N, T = V.shape[:2]
    sh = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"{root}/video/train_{TAG}.*.npy"))]; ns = len(sh)
    fl = np.load(f"{root}/video/train_flow.npz")
    flow, mask = fl["flow"], fl["mask"]
    tj = np.arange(min(sh[0].shape[1], (T - 2) // every + 1)); t = tj * every
    X0, X1, Y, F_, M = [], [], [], [], []
    for i in range(N):
        if 1_000_000 + i in val_clip_ids:
            continue
        X0.append(_area(np.asarray(V[i, t]), 128)); X1.append(_area(np.asarray(V[i, t + 1]), 128))
        Y.append(_area(np.asarray(sh[i % ns][i // ns][tj]), 64))
        F_.append(flow[i, t].astype(np.float16)); M.append(mask[i, t])
    out = [np.concatenate(a) for a in (X0, X1, Y, F_, M)]
    os.makedirs(cache_dir, exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        np.savez(f, X0=out[0], X1=out[1], Y=out[2], F=out[3], M=out[4])
    os.replace(path + ".tmp", path)
    return out


class VideoBatcher:
    """Video pairs held on the device; sample() -> x_t, x_t+1 (3x128x128), teacher_t (3x64x64), flow, mask."""

    def __init__(self, arrays, device):
        X0, X1, Y, F_, M = arrays
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        self.X0, self.X1, self.Y = (to(a).permute(0, 3, 1, 2).contiguous() for a in (X0, X1, Y))
        self.F, self.M = to(F_), to(M)
        self.device = device

    def __len__(self):
        return len(self.X0)

    def sample(self, bs):
        i = torch.randint(0, len(self.X0), (bs,), device=self.device)
        return (self.X0[i].float() / 255, self.X1[i].float() / 255, self.Y[i].float() / 255,
                self.F[i].float(), self.M[i].float())
