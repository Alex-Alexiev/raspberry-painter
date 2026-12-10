"""Generate (input, teacher output) pairs + test clips for temporal consistency. Stored at 128px."""
import numpy as np, torch, time
import torch.nn.functional as F
from teacher import Teacher

rng = np.random.default_rng(0)
faces = np.load("data/faces.npy", mmap_mode="r"); people = np.load("data/people.npy", mmap_mode="r")
train_src = [faces[i] for i in range(2900)] + [people[i] for i in range(1440)]
test_src = [faces[i] for i in range(2900, 3000)] + [people[i] for i in range(1440, 1500)]
T = Teacher(strength=0.67, steps=6)

def down(x, s):  # uint8 BHWC -> uint8 BHWC area-resized
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float()
    return F.interpolate(t, size=(s, s), mode="area").round().byte().permute(0, 2, 3, 1).numpy()

def run(crops, bs=8):
    X, Y = [], []
    for i in range(0, len(crops), bs):
        b = crops[i:i + bs]
        # crops may differ in size: resize each to 256 first
        b = np.stack([F.interpolate(torch.from_numpy(np.ascontiguousarray(c)).permute(2, 0, 1)[None].float(), size=(256, 256), mode="bilinear", antialias=True)[0].round().byte().permute(1, 2, 0).numpy() for c in b])
        X.append(down(b, 128)); Y.append(down(T(b), 128))
        if i % 400 == 0: print(i, len(crops), time.strftime("%X"), flush=True)
    return np.concatenate(X), np.concatenate(Y)

def rcrop(im):
    s = int(256 * rng.uniform(0.6, 1.0)); x = rng.integers(0, 257 - s); y = rng.integers(0, 257 - s)
    return im[y:y + s, x:x + s]

# test stills (full frame)
X, Y = run(test_src); np.savez("data/test.npz", x=X, y=Y)
# clips: pan (1 output px / frame at 64px == 3 src px with a 192 window) and static, both with sensor noise
NF = 16; clips_pan, clips_static = [], []
idx = list(range(0, 8)) + list(range(100, 104))
dirs = [(1, 0), (0, 1), (1, 1), (-1, 1)]
for k, i in enumerate(idx):
    im = test_src[i].astype(np.float32); dx, dy = dirs[k % 4]
    x0 = 32 - dx * 3 * NF // 2; y0 = 32 - dy * 3 * NF // 2
    for f in range(NF):
        xx, yy = x0 + dx * 3 * f, y0 + dy * 3 * f
        c = im[yy:yy + 192, xx:xx + 192] + rng.normal(0, 3.0, (192, 192, 3))
        clips_pan.append(np.clip(c, 0, 255).astype(np.uint8))
    for f in range(8):
        c = im[32:224, 32:224] + rng.normal(0, 3.0, (192, 192, 3))
        clips_static.append(np.clip(c, 0, 255).astype(np.uint8))
X, Y = run(clips_pan); np.savez("data/clips_pan.npz", x=X.reshape(12, NF, 128, 128, 3), y=Y.reshape(12, NF, 128, 128, 3), dirs=np.array([dirs[k % 4] for k in range(12)]))
X, Y = run(clips_static); np.savez("data/clips_static.npz", x=X.reshape(12, 8, 128, 128, 3), y=Y.reshape(12, 8, 128, 128, 3))
print("clips done", flush=True)
# training pairs: one random crop per source image + the full frame for half of them
crops = [rcrop(im) for im in train_src] + [train_src[i] for i in range(0, len(train_src), 2)]
X, Y = run(crops); np.savez("data/train.npz", x=X, y=Y)
print("done", len(X), flush=True)
