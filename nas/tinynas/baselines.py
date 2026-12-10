"""Hand-designed students for the TinyNAS comparison, and arch-name parsing for from-scratch training.

Arch names:
  w32_d3_k5_r96         a config from the search space (StaticStudent), trained on its own
  johnson_w32_d3        hand-designed Johnson-style net: 9x9 head, stride-2 down, 3 residual blocks at width 32,
                        nearest-upsample + conv, 9x9 tail; input 64x64 (the project's usual resolution)
  johnson_ds_w32_d3     the same with every conv except the first (3-channel input) made depthwise-separable
                        (depthwise KxK + BN + ReLU, then pointwise 1x1 + BN), MobileNet-style
Both hand-designed nets use BatchNorm (instead of Johnson's InstanceNorm) so BN folds into the convs on the Pi.
Optional suffix _r<R> sets the input resolution (default 64); the trunk runs at R/2.
"""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import parse_cfg
from .supernet import StaticStudent, resize_input


def conv_bn(cin, cout, k, stride=1, groups=1, relu=True):
    layers = [nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def sep(cin, cout, k, stride=1, relu=True):
    """Depthwise-separable conv: depthwise KxK (+BN+ReLU) then pointwise 1x1 (+BN, optional ReLU)."""
    return nn.Sequential(conv_bn(cin, cin, k, stride, groups=cin, relu=True), conv_bn(cin, cout, 1, relu=relu))


class Res(nn.Module):
    def __init__(self, w, ds):
        super().__init__()
        mk = sep if ds else conv_bn
        self.f1, self.f2 = mk(w, w, 3), mk(w, w, 3, relu=False)

    def forward(self, x):
        return x + self.f2(self.f1(x))


class JohnsonNet(nn.Module):
    def __init__(self, width=32, blocks=3, ds=False):
        super().__init__()
        h = width // 2
        mk = sep if ds else conv_bn
        self.head = conv_bn(3, h, 9)
        self.down = mk(h, width, 3, stride=2)
        self.blocks = nn.Sequential(*[Res(width, ds) for _ in range(blocks)])
        self.up = mk(width, h, 3)
        # tail: plain 9x9 conv with bias (Johnson); depthwise 9x9 + pointwise for the DS variant
        self.tail = (nn.Sequential(conv_bn(h, h, 9, groups=h), nn.Conv2d(h, 3, 1)) if ds else nn.Conv2d(h, 3, 9, 1, 4))

    def forward(self, x):
        x = self.blocks(self.down(self.head(x)))
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return torch.sigmoid(self.tail(self.up(x)))


_HAND = re.compile(r"^johnson(_ds)?_w(\d+)_d(\d+)(?:_r(\d+))?$")


def build_arch(name):
    """-> (static nn.Module taking RxR input, res, cfg-like dict for evaluate(), kind)."""
    m = _HAND.match(name)
    if m:
        ds, w, d, r = bool(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4) or 64)
        return JohnsonNet(w, d, ds), r, dict(width=w, depth=d, kernel=3, res=r), "hand"
    cfg = parse_cfg(name)
    return StaticStudent(cfg), cfg["res"], cfg, "tinynas"


class Fixed(nn.Module):
    """Wraps a static net so it has the Supernet interface used by evaluate(): set_active() is a no-op and
    forward() resizes the 128x128 frame to the net's working resolution."""

    def __init__(self, net, res):
        super().__init__()
        self.net, self.res = net, res

    def set_active(self, cfg):
        pass

    def forward(self, x):
        return self.net(resize_input(x, self.res))
