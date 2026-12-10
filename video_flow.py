"""Precompute RAFT flow (t -> t+1) and validity masks at 64x64 for the real clips."""
import sys, numpy as np, torch
from flow import flow_and_mask
import os
dev = "cuda:0"; EVERY = int(os.environ.get("EVERY", 1))
for split in sys.argv[1:]:
    V = np.load(f"data/video/{split}.npy", mmap_mode="r"); Fl, Mk = [], []
    for i in range(len(V)):
        v = torch.from_numpy(np.asarray(V[i])).permute(0, 3, 1, 2).float() / 255; ts = torch.arange(0, len(v) - 1, EVERY)
        f, m = flow_and_mask(v[ts], v[ts + 1], dev); F_ = np.zeros((len(v) - 1, 2, 64, 64), np.float16); M_ = np.zeros((len(v) - 1, 1, 64, 64), bool)
        F_[ts.numpy()] = f.half().cpu().numpy(); M_[ts.numpy()] = m.bool().cpu().numpy(); Fl.append(F_); Mk.append(M_)      # frames that are never used stay empty
        if i % 20 == 0: print(split, i, len(V), float(m.mean()), flush=True)
    np.savez(f"data/video/{split}_flow.npz", flow=np.stack(Fl), mask=np.stack(Mk))
