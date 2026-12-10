"""Download a small set of people images (faces + in-the-wild people) and store as 256x256 uint8 npy."""
import sys, numpy as np, itertools
from datasets import load_dataset
from PIL import Image

def center_square(im, size=256):
    im = im.convert("RGB"); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.LANCZOS))

def grab(name, n, key="image", split="train", **kw):
    ds = load_dataset(name, split=split, streaming=True, **kw)
    out = []
    for ex in itertools.islice(ds, n):
        out.append(center_square(ex[key]))
    print(name, len(out), flush=True)
    return out

which = sys.argv[1]
if which == "faces":
    np.save("data/faces.npy", np.stack(grab("korexyz/celeba-hq-256x256", 3000)))
else:
    np.save("data/people.npy", np.stack(grab("sayakpaul/coco-30-val-2014", 1500)))
