"""Paired data: 128x128 camera frame -> 64x64 teacher output, with clip ids for split-by-clip and
consecutive-frame pairs.

Two sources (``--data``):
  klein          The project's Van Gogh ("klein" tag) data in <repo>/data (default):
                   stills  data/train_klein.{0,1,2}.npz  (x, y at 128)      -> each still is its own clip
                   video   data/video/train.npy (190 clips x 49 x 256^2) + train_klein.{0,1,2}.npy
                           (teacher for input frames 0, 4, ..., 48; clip i in shard i % 3, row i // 3)
                 split="test" uses the held-out data/test_klein.npz + data/video/test{,_klein}.npy
                 (teacher for all 49 frames). Never train on it.
                 Consecutive *teacher* frames in train video are 4 input frames apart; in test they are 1.
  png:<dir>      The Colab format: <dir>/inputs/<clip>_<frame:05d>.png (128x128),
                 <dir>/targets/<same name> (64x64). split="test" reads <dir>/test/ if it exists.

The decoded arrays are cached once as uint8 .npz under nt_tinynas/cache/.
"""
import glob
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # .../nt_tinynas
REPO_DATA = os.path.join(os.path.dirname(PKG_ROOT), "data")                  # .../raspberry-painter/data
CACHE_DIR = os.path.join(PKG_ROOT, "cache")
TAG = os.environ.get("TINYNAS_TAG", "klein")   # data tag; default klein = Van Gogh oil portrait (nt 2026-12-09: env override)


class Frames:
    """X uint8 (N,128,128,3) input, Y uint8 (N,64,64,3) target, clip int64 (N,), frame int64 (N,)."""

    def __init__(self, X, Y, clip, frame):
        self.X, self.Y, self.clip, self.frame = X, Y, np.asarray(clip, np.int64), np.asarray(frame, np.int64)

    def __len__(self):
        return len(self.X)

    def subset(self, idx):
        return Frames(self.X[idx], self.Y[idx], self.clip[idx], self.frame[idx])


def _area(a, size, chunk=256):
    """uint8 NHWC -> uint8 NHWC at size x size (area interpolation)."""
    if a.shape[1] == size:
        return np.ascontiguousarray(a)
    out = []
    for i in range(0, len(a), chunk):
        t = torch.from_numpy(np.ascontiguousarray(a[i:i + chunk])).permute(0, 3, 1, 2).float()
        t = F.interpolate(t, size=(size, size), mode="area").round().clamp(0, 255).byte()
        out.append(t.permute(0, 2, 3, 1).numpy())
    return np.concatenate(out)


def _load_klein(split, root):
    X, Y, C, T = [], [], [], []
    stills = sorted(glob.glob(f"{root}/train_{TAG}.*.npz")) if split == "train" else [f"{root}/test_{TAG}.npz"]
    n = 0
    for f in stills:
        d = np.load(f)
        X.append(_area(d["x"], 128)); Y.append(_area(d["y"], 64))
        k = len(d["x"]); C.append(np.arange(n, n + k)); T.append(np.zeros(k, np.int64)); n += k
    print(f"[data] {split} stills: {n}", flush=True)
    if split == "train":
        V = np.load(f"{root}/video/train.npy", mmap_mode="r")
        sh = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"{root}/video/train_{TAG}.*.npy"))]
        ns, tp = len(sh), sh[0].shape[1]
        fr = np.arange(tp) * ((V.shape[1] - 1) // (tp - 1))           # 0, 4, ..., 48
        for i in range(V.shape[0]):
            X.append(_area(np.asarray(V[i, fr]), 128)); Y.append(_area(np.asarray(sh[i % ns][i // ns]), 64))
            C.append(np.full(tp, 1_000_000 + i)); T.append(fr)
        print(f"[data] train video: {V.shape[0]} clips x {tp} teacher frames (input stride {fr[1]})", flush=True)
    else:
        V = np.load(f"{root}/video/test.npy", mmap_mode="r"); Yv = np.load(f"{root}/video/test_{TAG}.npy", mmap_mode="r")
        for i in range(V.shape[0]):
            X.append(_area(np.asarray(V[i]), 128)); Y.append(_area(np.asarray(Yv[i]), 64))
            C.append(np.full(V.shape[1], 1_000_000 + i)); T.append(np.arange(V.shape[1]))
        print(f"[data] test video: {V.shape[0]} clips x {V.shape[1]} frames", flush=True)
    return Frames(np.concatenate(X), np.concatenate(Y), np.concatenate(C), np.concatenate(T))


_NAME = re.compile(r"^(.*)_(\d+)\.png$")


def _load_png(split, root):
    from PIL import Image
    if split == "test":
        if not os.path.isdir(os.path.join(root, "test")):
            raise FileNotFoundError(f"{root}/test not found; use --eval_split val")
        root = os.path.join(root, "test")
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "inputs", "*.png")))
    clips, X, Y, C, T = {}, [], [], [], []
    for nm in names:
        m = _NAME.match(nm)
        tp = os.path.join(root, "targets", nm)
        if not m or not os.path.exists(tp):
            continue
        x = Image.open(os.path.join(root, "inputs", nm)).convert("RGB")
        y = Image.open(tp).convert("RGB")
        if x.size != (128, 128):
            x = x.resize((128, 128), Image.BOX)
        if y.size != (64, 64):
            y = y.resize((64, 64), Image.BOX)
        X.append(np.asarray(x)); Y.append(np.asarray(y))
        C.append(clips.setdefault(m.group(1), len(clips))); T.append(int(m.group(2)))
    print(f"[data] png {split}: {len(X)} pairs, {len(clips)} clips", flush=True)
    return Frames(np.stack(X), np.stack(Y), C, T)


def load_frames(source="klein", split="train", root=None, cache_dir=CACHE_DIR):
    """Load (and cache) all frames of a split. split='train' is the pool that gets split by clip into
    train/val; split='test' is the held-out set."""
    if source.startswith("png:"):
        root = source[4:]
        key = f"png_{re.sub(r'[^A-Za-z0-9]+', '_', os.path.abspath(root))[-60:]}_{split}"
        loader = lambda: _load_png(split, root)
    else:
        root = root or REPO_DATA
        key = f"{source}_{split}" if TAG == "klein" else f"{source}_{TAG}_{split}"   # per-style cache (default name unchanged)
        loader = lambda: _load_klein(split, root)
    path = os.path.join(cache_dir, key + ".npz")
    if os.path.exists(path):
        d = np.load(path)
        return Frames(d["X"], d["Y"], d["clip"], d["frame"])
    fr = loader()
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, X=fr.X, Y=fr.Y, clip=fr.clip, frame=fr.frame)
    os.replace(tmp, path)
    return fr


def split_by_clip(fr: Frames, val_frac=0.15, seed=0):
    """Indices (train, val), split by clip so validation clips are unseen videos."""
    clips = np.unique(fr.clip)
    rng = np.random.default_rng(seed)
    val_clips = set(rng.choice(clips, int(round(val_frac * len(clips))), replace=False).tolist())
    is_val = np.array([c in val_clips for c in fr.clip])
    return np.where(~is_val)[0], np.where(is_val)[0]


def consecutive_pairs(fr: Frames, idx=None):
    """(M, 2) array of indices (t, t+1): next available frame of the same clip, in frame order."""
    idx = np.arange(len(fr)) if idx is None else np.asarray(idx)
    order = idx[np.lexsort((fr.frame[idx], fr.clip[idx]))]
    a, b = order[:-1], order[1:]
    keep = fr.clip[a] == fr.clip[b]
    return np.stack([a[keep], b[keep]], 1)


def _chw(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255


class PairDataset(Dataset):
    """(input 3x128x128, target 3x64x64), floats in [0, 1]."""

    def __init__(self, fr: Frames, idx=None):
        self.fr, self.idx = fr, np.arange(len(fr)) if idx is None else np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return _chw(self.fr.X[j]), _chw(self.fr.Y[j])


class ConsecutiveDataset(Dataset):
    """(input_t, input_t+1, target_t, target_t+1) from the same clip, for stability/temporal losses."""

    def __init__(self, fr: Frames, idx=None):
        self.fr, self.pairs = fr, consecutive_pairs(fr, idx)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b = self.pairs[i]
        X, Y = self.fr.X, self.fr.Y
        return _chw(X[a]), _chw(X[b]), _chw(Y[a]), _chw(Y[b])


class GPUBatcher:
    """Keeps a split on the device as uint8 and samples random batches (much faster than a DataLoader
    for a few thousand small images)."""

    def __init__(self, fr: Frames, idx, device):
        idx = np.asarray(idx)
        self.X = torch.from_numpy(fr.X[idx]).to(device).permute(0, 3, 1, 2).contiguous()
        self.Y = torch.from_numpy(fr.Y[idx]).to(device).permute(0, 3, 1, 2).contiguous()
        self.device = device

    def __len__(self):
        return len(self.X)

    def sample(self, bs, flip=True, generator=None):
        i = torch.randint(0, len(self.X), (bs,), device=self.device, generator=generator)
        x, y = self.X[i].float() / 255, self.Y[i].float() / 255
        if flip:
            f = torch.rand(bs, device=self.device) < 0.5
            x = torch.where(f[:, None, None, None], x.flip(-1), x)
            y = torch.where(f[:, None, None, None], y.flip(-1), y)
        return x, y

    def get(self, i):
        return self.X[i].float() / 255, self.Y[i].float() / 255


def load_splits(source="klein", val_frac=0.15, seed=0, root=None):
    """Convenience: (frames, train_idx, val_idx)."""
    fr = load_frames(source, "train", root)
    tr, va = split_by_clip(fr, val_frac, seed)
    return fr, tr, va
