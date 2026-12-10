"""Search space of the U-Net-aware TinyNAS (tinynas_u): the original chain-style student plus U-Net-style
variants, all at 64x64 output.

  width     trunk channels W                         16 24 32 48 64 96 128
  depth     residual blocks in the trunk             1-5
  kernel    trunk kernel                             3 / 5
  res       input resolution R                       64 / 96 / 128
  levels    downsampling stages before the trunk     1 -> trunk at 32x32 (original TinyNAS)
                                                     2 -> trunk at 16x16 (U-Net-style bottleneck)
  skip      encoder features concatenated into       0 / 1
            the decoder at each level
  postrelu  ReLU after the residual add              0 (original TinyNAS) / 1 (models.Student)

levels=1, skip=0, postrelu=0 is exactly the original TinyNAS space; levels=2, skip=1, postrelu=1 is the
models.Student U-Net topology. 7 x 5 x 2 x 3 x 2 x 2 x 2 = 1680 configurations.
"""
import itertools
import json
import os

from tinynas.common import CSVLog, atomic_json, atomic_torch_save, half, load_lpips, pick_device  # noqa: F401  (re-exported)

GRID = dict(width=[16, 24, 32, 48, 64, 96, 128], depth=[1, 2, 3, 4, 5], kernel=[3, 5], res=[64, 96, 128],
            levels=[1, 2], skip=[0, 1], postrelu=[0, 1])
# Optional override for a different search space (e.g. the large one, jobs/tinynas_u_big.sbatch): a JSON dict with the
# same keys in TINYNAS_U_GRID. Every tinynas_u step (space, supernet, search, export) must run with the same value.
if os.environ.get("TINYNAS_U_GRID"):
    _g = json.loads(os.environ["TINYNAS_U_GRID"])
    assert list(_g) == list(GRID), f"TINYNAS_U_GRID must have the keys {list(GRID)} in this order"
    GRID = {k: [int(v) for v in _g[k]] for k in GRID}
KEYS = tuple(GRID)
OUT_RES = 64


def q8(x):
    """Round up to a multiple of 8 (NEON-friendly), at least 8."""
    return max(8, 8 * -(-int(round(x)) // 8))


def chans(cfg):
    """Channels per level. levels=1: enc1/dec at half(W) (as in the original TinyNAS), trunk W at 32x32.
    levels=2: W/4 at 64x64, W/2 at 32x32, trunk W at 16x16 (the models.Student w / 2w / 4w ratio)."""
    W = cfg["width"]
    if cfg["levels"] == 1:
        return dict(c64=half(W), c32=W, trunk_res=32)
    return dict(c64=q8(W / 4), c32=q8(W / 2), trunk_res=16)


def all_configs(grid=GRID):
    return [dict(zip(KEYS, v)) for v in itertools.product(*(grid[k] for k in KEYS))]


def cfg_name(c):
    return f"w{c['width']}_d{c['depth']}_k{c['kernel']}_r{c['res']}_l{c['levels']}_s{c['skip']}_p{c['postrelu']}"


_LETTER = dict(w="width", d="depth", k="kernel", r="res", l="levels", s="skip", p="postrelu")


def parse_cfg(s):
    """'w32_d3_k5_r96_l2_s1_p1' or a JSON dict -> config dict."""
    s = s.strip()
    if s.startswith("{"):
        d = json.loads(s)
        return {k: int(d[k]) for k in KEYS}
    return {_LETTER[t[0]]: int(t[1:]) for t in s.split("_")}


def strip(c):
    return {k: int(c[k]) for k in KEYS}
