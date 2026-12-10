"""Elastic supernet over chain-style and U-Net-style students, and the static sub-network for one config.

  input 3 x R x R (forward() resizes the 128x128 frame to R with area interpolation)
  enc1:  conv 5x5, 3 -> c64, BN, ReLU                               @ R
  levels=1:  enc2: conv 3x3 s2, c64 -> W            @ R/2, then to 32x32;  trunk @ 32x32
  levels=2:  enc2: conv 3x3 s2, c64 -> c32          @ R/2, then to 32x32
             enc3: conv 3x3 s2, c32 -> W            @ 16x16;              trunk @ 16x16
  trunk: D residual blocks, width W, kernel K (conv-BN-ReLU, conv-BN, + input, optional ReLU after the add)
  levels=2:  dec2: nearest x2, conv 3x3 [W (+ c32 skip from enc2)] -> c32, BN, ReLU   @ 32
  dec1: nearest x2, conv 3x3 [c_in (+ c64 skip from enc1, resized to 64)] -> c64, BN, ReLU   @ 64
  out:  conv 3x3, c64 -> 3, sigmoid                                 @ 64

Weight sharing of the skips: a conv over concat([up, skip]) equals conv_main(up) + conv_skip(skip), so each
decoder stage stores the two halves separately; skip=0 drops the second term and width slicing works on
both halves independently. extract_subnet() concatenates them back into one conv over a real concat.
The two downsampling depths have their own encoder/decoder stages; enc1, the trunk blocks and the output
conv are shared by all configs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tinynas.supernet import ConvBNReLU, DynBN, DynConv2d, fold_bn, resize_input  # noqa: F401  (fold_bn re-exported)

from .common import OUT_RES, chans, half, q8


def to_res(x, size, s=None):
    """Bring a feature map to size x size: identity, average pooling (integer ratio) or bilinear. Pass the
    static input size s when tracing for ONNX so the choice is a Python int."""
    s = int(x.shape[-1]) if s is None else s
    if s == size:
        return x
    if s % size == 0:
        return F.avg_pool2d(x, s // size)
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def up2(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


class DynResBlockP(nn.Module):
    def __init__(self, w_max, k_max):
        super().__init__()
        self.c1, self.b1 = DynConv2d(w_max, w_max, k_max), DynBN(w_max)
        self.c2, self.b2 = DynConv2d(w_max, w_max, k_max), DynBN(w_max)

    def forward(self, x, k, post):
        w = x.shape[1]
        y = x + self.b2(self.c2(F.relu(self.b1(self.c1(x, w, k))), w, k))
        return F.relu(y) if post else y


class DynDec(nn.Module):
    """Decoder stage: conv over [upsampled input, skip] as two weight halves, then BN + ReLU."""

    def __init__(self, in_max, skip_max, out_max):
        super().__init__()
        self.main, self.skip, self.bn = DynConv2d(in_max, out_max, 3), DynConv2d(skip_max, out_max, 3), DynBN(out_max)

    def forward(self, x, skip, out_ch):
        h = self.main(up2(x), out_ch)
        if skip is not None:
            h = h + self.skip(skip, out_ch)
        return F.relu(self.bn(h))


class USupernet(nn.Module):
    def __init__(self, max_width=128, max_depth=5, max_kernel=5):
        super().__init__()
        W = max_width
        self.max_width, self.max_depth, self.max_kernel = max_width, max_depth, max_kernel
        c64 = half(W)                     # largest c64 over both depths (half(W) >= q8(W/4))
        c32 = q8(W / 2)
        self.enc1, self.bn1 = DynConv2d(3, c64, 5), DynBN(c64)
        # levels = 1
        self.enc2_1, self.bn2_1 = DynConv2d(c64, W, 3, stride=2), DynBN(W)
        self.dec1_1 = DynDec(W, c64, c64)
        # levels = 2
        self.enc2_2, self.bn2_2 = DynConv2d(c64, c32, 3, stride=2), DynBN(c32)
        self.enc3_2, self.bn3_2 = DynConv2d(c32, W, 3, stride=2), DynBN(W)
        self.dec2_2 = DynDec(W, c32, c32)
        self.dec1_2 = DynDec(c32, c64, c64)
        # shared
        self.blocks = nn.ModuleList(DynResBlockP(W, max_kernel) for _ in range(max_depth))
        self.out = DynConv2d(c64, 3, 3, bias=True)
        self.active = dict(width=W, depth=max_depth, kernel=max_kernel, res=128, levels=1, skip=1, postrelu=0)

    def hparams(self):
        return dict(max_width=self.max_width, max_depth=self.max_depth, max_kernel=self.max_kernel)

    def set_active(self, cfg):
        assert cfg["width"] <= self.max_width and cfg["depth"] <= self.max_depth and cfg["kernel"] <= self.max_kernel, cfg
        self.active = dict(cfg)

    def forward(self, x):
        c = self.active
        ch, W, k, post = chans(c), c["width"], c["kernel"], c["postrelu"]
        x = resize_input(x, c["res"])
        e1 = F.relu(self.bn1(self.enc1(x, ch["c64"])))                                   # @ R
        s64 = to_res(e1, OUT_RES) if c["skip"] else None
        if c["levels"] == 1:
            h = to_res(F.relu(self.bn2_1(self.enc2_1(e1, W))), 32)
            for b in self.blocks[:c["depth"]]:
                h = b(h, k, post)
            h = self.dec1_1(h, s64, ch["c64"])
        else:
            e2 = to_res(F.relu(self.bn2_2(self.enc2_2(e1, ch["c32"]))), 32)
            h = F.relu(self.bn3_2(self.enc3_2(e2, W)))                                    # @ 16
            for b in self.blocks[:c["depth"]]:
                h = b(h, k, post)
            h = self.dec2_2(h, e2 if c["skip"] else None, ch["c32"])
            h = self.dec1_2(h, s64, ch["c64"])
        return torch.sigmoid(self.out(h, 3))

    def bn_layers(self):
        return [m for m in self.modules() if isinstance(m, nn.BatchNorm2d)]


# ----------------------------------------------------------------------------- static sub-network
class ResBlockP(nn.Module):
    def __init__(self, w, k, post):
        super().__init__()
        self.f1, self.f2, self.post = ConvBNReLU(w, w, k), ConvBNReLU(w, w, k, relu=False), post

    def forward(self, x):
        y = x + self.f2(self.f1(x))
        return F.relu(y) if self.post else y


class Dec(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.f = ConvBNReLU(cin + cskip, cout, 3)

    def forward(self, x, skip=None):
        x = up2(x)
        return self.f(x if skip is None else torch.cat([x, skip], 1))


class UStatic(nn.Module):
    """Plain nn.Conv2d / BatchNorm2d network for one config; input already at R x R."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        ch, W, k, R = chans(cfg), cfg["width"], cfg["kernel"], cfg["res"]
        self.R, self.skip, self.levels = R, cfg["skip"], cfg["levels"]
        self.enc1 = ConvBNReLU(3, ch["c64"], 5)
        if self.levels == 1:
            self.enc2 = ConvBNReLU(ch["c64"], W, 3, 2)
            self.dec1 = Dec(W, ch["c64"] if self.skip else 0, ch["c64"])
        else:
            self.enc2 = ConvBNReLU(ch["c64"], ch["c32"], 3, 2)
            self.enc3 = ConvBNReLU(ch["c32"], W, 3, 2)
            self.dec2 = Dec(W, ch["c32"] if self.skip else 0, ch["c32"])
            self.dec1 = Dec(ch["c32"], ch["c64"] if self.skip else 0, ch["c64"])
        self.blocks = nn.Sequential(*[ResBlockP(W, k, cfg["postrelu"]) for _ in range(cfg["depth"])])
        self.out = nn.Conv2d(ch["c64"], 3, 3, 1, 1, bias=True)

    def forward(self, x):
        e1 = self.enc1(x)
        s64 = to_res(e1, OUT_RES, self.R) if self.skip else None
        e2 = to_res(self.enc2(e1), 32, self.R // 2)
        if self.levels == 1:
            h = self.dec1(self.blocks(e2), s64)
        else:
            h = self.dec2(self.blocks(self.enc3(e2)), e2 if self.skip else None)
            h = self.dec1(h, s64)
        return torch.sigmoid(self.out(h))


def _copy_conv(dst, src, out_ch, in_ch, k):
    with torch.no_grad():
        dst.weight.copy_(src.effective_weight(out_ch, in_ch, k))
        if dst.bias is not None:
            dst.bias.copy_(src.effective_bias(out_ch))


def _copy_bn(dst, src):
    c = dst.num_features
    with torch.no_grad():
        dst.weight.copy_(src.weight[:c]); dst.bias.copy_(src.bias[:c])
        dst.running_mean.copy_(src.running_mean[:c]); dst.running_var.copy_(src.running_var[:c])
    dst.eps = src.eps


def _copy_dec(dst, src, cin, cskip, cout):
    with torch.no_grad():
        w = src.main.effective_weight(cout, cin, 3)
        if cskip:
            w = torch.cat([w, src.skip.effective_weight(cout, cskip, 3)], 1)
        dst.f[0].weight.copy_(w)
    _copy_bn(dst.f[1], src.bn)


def extract_subnet(sup: USupernet, cfg):
    """Copy the active slice of the supernet (weights + BN stats) into a UStatic."""
    ch, W, k = chans(cfg), cfg["width"], cfg["kernel"]
    m = UStatic(cfg)
    _copy_conv(m.enc1[0], sup.enc1, ch["c64"], 3, 5); _copy_bn(m.enc1[1], sup.bn1)
    if cfg["levels"] == 1:
        _copy_conv(m.enc2[0], sup.enc2_1, W, ch["c64"], 3); _copy_bn(m.enc2[1], sup.bn2_1)
        _copy_dec(m.dec1, sup.dec1_1, W, ch["c64"] if cfg["skip"] else 0, ch["c64"])
    else:
        _copy_conv(m.enc2[0], sup.enc2_2, ch["c32"], ch["c64"], 3); _copy_bn(m.enc2[1], sup.bn2_2)
        _copy_conv(m.enc3[0], sup.enc3_2, W, ch["c32"], 3); _copy_bn(m.enc3[1], sup.bn3_2)
        _copy_dec(m.dec2, sup.dec2_2, W, ch["c32"] if cfg["skip"] else 0, ch["c32"])
        _copy_dec(m.dec1, sup.dec1_2, ch["c32"], ch["c64"] if cfg["skip"] else 0, ch["c64"])
    for sb, db in zip(sup.blocks, m.blocks):
        _copy_conv(db.f1[0], sb.c1, W, W, k); _copy_bn(db.f1[1], sb.b1)
        _copy_conv(db.f2[0], sb.c2, W, W, k); _copy_bn(db.f2[1], sb.b2)
    _copy_conv(m.out, sup.out, 3, ch["c64"], 3)
    return m
