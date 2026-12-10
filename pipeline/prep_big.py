"""More still images for teacher targets: images the first experiment never used (so the held-out test stills stay held out).
Writes data/big.npz  x uint8 [N,128,128,3]."""
import numpy as np, itertools
from datasets import load_dataset
from PIL import Image
def sq(im, size=128):
    im = im.convert("RGB"); w, h = im.size; s = min(w, h)
    return np.asarray(im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.LANCZOS))
def grab(name, skip, n):
    ds = load_dataset(name, split="train", streaming=True); out = []
    for i, ex in enumerate(itertools.islice(ds, skip, skip + n)):
        out.append(sq(ex["image"]))
        if i % 2000 == 0: print(name, i, flush=True)
    return out
x = grab("korexyz/celeba-hq-256x256", 3000, 12000) + grab("sayakpaul/coco-30-val-2014", 1500, 12000)
np.savez("data/big.npz", x=np.stack(x)); print("DONE", len(x))
