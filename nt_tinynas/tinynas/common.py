"""Shared helpers: search-space grid, config naming, CSV logging, atomic saves."""
import csv
import itertools
import json
import os

import torch

# Full elastic grid (section 5). 5 x 5 x 2 x 3 = 150 configurations.
GRID = dict(width=[16, 24, 32, 48, 64], depth=[1, 2, 3, 4, 5], kernel=[3, 5], res=[64, 96, 128])
KEYS = ("width", "depth", "kernel", "res")

# Budget defaults (section 6). All are overridable on the command line, because they
# will be updated after measuring on the real Pi.
DEFAULTS = dict(INFER_BUDGET_MS=50.0, PI_GMACS=2.0, L2_LIMIT_KB=512.0, THREADS=3)

TRUNK_RES = 32      # residual trunk always runs at 32x32
OUT_RES = 64        # output is always 64x64


def half(w):
    """Channel count of enc1/dec for trunk width w: W/2 rounded up to a multiple of 8 (NEON-friendly).
    16->8, 24->16, 32->16, 48->24, 64->32."""
    return 8 * -(-w // 16)


def all_configs(grid=GRID):
    return [dict(zip(KEYS, v)) for v in itertools.product(*(grid[k] for k in KEYS))]


def cfg_name(c):
    return f"w{c['width']}_d{c['depth']}_k{c['kernel']}_r{c['res']}"


def parse_cfg(s):
    """'w32_d3_k3_r96' or a JSON dict -> config dict."""
    s = s.strip()
    if s.startswith("{"):
        d = json.loads(s)
        return {k: int(d[k]) for k in KEYS}
    p = dict((t[0], int(t[1:])) for t in s.split("_"))
    return dict(width=p["w"], depth=p["d"], kernel=p["k"], res=p["r"])


def pick_device(dev=None):
    if dev:
        return torch.device(dev)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def atomic_torch_save(obj, path):
    """Write under a temporary name and rename, so nobody reads a half-written file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


class CSVLog:
    """Append rows (dicts) to a CSV; the header is the key set of the first row written."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.fields = None
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path) as f:
                self.fields = next(csv.reader(f))

    def write(self, row):
        new = self.fields is None
        if new:
            self.fields = list(row.keys())
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def load_lpips(net, device):
    import lpips
    m = lpips.LPIPS(net=net, verbose=False).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m
