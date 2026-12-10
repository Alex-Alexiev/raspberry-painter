"""Elastic Johnson-style student supernet (section 5) and its static sub-network.

  input 3 x R x R (R in {64, 96, 128}; forward() resizes the 128x128 frame to R with area interpolation)
  enc1: conv 5x5, 3 -> half(W), BN, ReLU                      @ R
  enc2: conv 3x3 stride 2, half(W) -> W, BN, ReLU             @ R/2
        then down to 32x32 if R > 64 (avg-pool for R=128, bilinear for R=96)
  trunk: D residual blocks @ 32x32: conv KxK, BN, ReLU, conv KxK, BN, + skip
  dec:  nearest-upsample x2, conv 3x3, W -> half(W), BN, ReLU @ 64
  out:  conv 3x3, half(W) -> 3, sigmoid                       @ 64

Elastic dims: width (first-channel slicing), depth (first D blocks), trunk kernel (centre crop of
the stored 5x5, optionally through a learned 9x9 transform as in OFA), resolution.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import OUT_RES, TRUNK_RES, half


def resize_input(x, r):
    """Resize a batch of frames to working resolution r (area interpolation, like cv2.INTER_AREA)."""
    if x.shape[-1] == r:
        return x
    return F.interpolate(x, size=(r, r), mode="area")


def to_trunk(x, s=None):
    """Bring the enc2 output (R/2) down to the 32x32 trunk resolution. Pass the static size s when
    tracing for ONNX so the pooling choice is a Python int, not a traced tensor."""
    s = int(x.shape[-1]) if s is None else s
    if s == TRUNK_RES:
        return x
    if s % TRUNK_RES == 0:
        return F.avg_pool2d(x, s // TRUNK_RES)
    return F.interpolate(x, size=(TRUNK_RES, TRUNK_RES), mode="bilinear", align_corners=False)


# ----------------------------------------------------------------------------- elastic layers
class DynConv2d(nn.Module):
    """Conv storing max-size weights; uses weight[:out, :in] and the centre k x k of the kernel."""

    def __init__(self, in_max, out_max, k_max, stride=1, bias=False, kernel_transform=False):
        super().__init__()
        self.in_max, self.out_max, self.k_max, self.stride = in_max, out_max, k_max, stride
        self.weight = nn.Parameter(torch.empty(out_max, in_max, k_max, k_max))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(out_max)) if bias else None
        # OFA kernel transform: one (k*k x k*k) matrix per smaller kernel size, initialised to identity.
        self.kt = nn.ParameterDict()
        if kernel_transform:
            for k in range(3, k_max, 2):
                self.kt[str(k)] = nn.Parameter(torch.eye(k * k))

    def effective_weight(self, out_ch, in_ch, k):
        w = self.weight[:out_ch, :in_ch]
        if k < self.k_max:
            o = (self.k_max - k) // 2
            w = w[:, :, o:o + k, o:o + k]
            if str(k) in self.kt:
                sh = w.shape
                w = (w.reshape(-1, k * k) @ self.kt[str(k)]).reshape(sh)
        return w.contiguous()

    def effective_bias(self, out_ch):
        return None if self.bias is None else self.bias[:out_ch]

    def forward(self, x, out_ch, k=None):
        k = k or self.k_max
        w = self.effective_weight(out_ch, x.shape[1], k)
        return F.conv2d(x, w, self.effective_bias(out_ch), self.stride, k // 2)


class DynBN(nn.BatchNorm2d):
    """BatchNorm whose running stats and affine params are sliced to the active channel count.
    Slices of the 1-D buffers are views, so running-stat updates write into the shared buffers."""

    def forward(self, x):
        c = x.shape[1]
        rm, rv = self.running_mean[:c], self.running_var[:c]
        if self.training:
            self.num_batches_tracked.add_(1)
            f = (1.0 / float(self.num_batches_tracked)) if self.momentum is None else self.momentum
            return F.batch_norm(x, rm, rv, self.weight[:c], self.bias[:c], True, f, self.eps)
        return F.batch_norm(x, rm, rv, self.weight[:c], self.bias[:c], False, 0.0, self.eps)


class DynResBlock(nn.Module):
    def __init__(self, w_max, k_max, kernel_transform=False):
        super().__init__()
        self.c1 = DynConv2d(w_max, w_max, k_max, kernel_transform=kernel_transform)
        self.b1 = DynBN(w_max)
        self.c2 = DynConv2d(w_max, w_max, k_max, kernel_transform=kernel_transform)
        self.b2 = DynBN(w_max)

    def forward(self, x, k):
        w = x.shape[1]
        h = F.relu(self.b1(self.c1(x, w, k)))
        return x + self.b2(self.c2(h, w, k))


class Supernet(nn.Module):
    def __init__(self, max_width=64, max_depth=5, max_kernel=5, kernel_transform=False):
        super().__init__()
        self.max_width, self.max_depth, self.max_kernel = max_width, max_depth, max_kernel
        self.kernel_transform = kernel_transform
        hm = half(max_width)
        self.enc1 = DynConv2d(3, hm, 5)
        self.bn1 = DynBN(hm)
        self.enc2 = DynConv2d(hm, max_width, 3, stride=2)
        self.bn2 = DynBN(max_width)
        self.blocks = nn.ModuleList(DynResBlock(max_width, max_kernel, kernel_transform) for _ in range(max_depth))
        self.dec = DynConv2d(max_width, hm, 3)
        self.bnd = DynBN(hm)
        self.out = DynConv2d(hm, 3, 3, bias=True)
        self.active = dict(width=max_width, depth=max_depth, kernel=max_kernel, res=128)

    def hparams(self):
        return dict(max_width=self.max_width, max_depth=self.max_depth, max_kernel=self.max_kernel,
                    kernel_transform=self.kernel_transform)

    def set_active(self, cfg):
        assert cfg["width"] <= self.max_width and cfg["depth"] <= self.max_depth and cfg["kernel"] <= self.max_kernel, cfg
        assert cfg["width"] % 8 == 0
        self.active = dict(cfg)

    def forward(self, x):
        c = self.active
        w, hw = c["width"], half(c["width"])
        x = resize_input(x, c["res"])
        x = F.relu(self.bn1(self.enc1(x, hw)))
        x = F.relu(self.bn2(self.enc2(x, w)))
        x = to_trunk(x)
        for b in self.blocks[:c["depth"]]:
            x = b(x, c["kernel"])
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = F.relu(self.bnd(self.dec(x, hw)))
        return torch.sigmoid(self.out(x, 3))

    def bn_layers(self):
        return [m for m in self.modules() if isinstance(m, nn.BatchNorm2d)]


# ----------------------------------------------------------------------------- static sub-network
class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k, stride=1, relu=True):
        layers = [nn.Conv2d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm2d(cout)]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class Enc(nn.Module):
    """enc1 (unit 'enc1') or enc2 + trunk resize (unit 'enc2')."""

    def __init__(self, cin, cout, k, stride, out_res=None):
        super().__init__()
        self.f = ConvBNReLU(cin, cout, k, stride)
        self.out_res = out_res          # set for enc2 when R > 64: static size before the trunk resize

    def forward(self, x):
        x = self.f(x)
        return to_trunk(x, self.out_res) if self.out_res else x


class ResBlock(nn.Module):
    def __init__(self, w, k):
        super().__init__()
        self.f1 = ConvBNReLU(w, w, k)
        self.f2 = ConvBNReLU(w, w, k, relu=False)

    def forward(self, x):
        return x + self.f2(self.f1(x))


class Dec(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.f = ConvBNReLU(w, half(w), 3)
        self.out = nn.Conv2d(half(w), 3, 3, 1, 1, bias=True)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return torch.sigmoid(self.out(self.f(x)))


def unit_specs(cfg):
    """Latency-LUT units of a config: list of (signature, input shape (C, H, W)).
    space.py sums LUT entries over exactly these units; pi_lut.py times exactly these modules."""
    w, d, k, r = cfg["width"], cfg["depth"], cfg["kernel"], cfg["res"]
    u = [(f"enc1_r{r}_w{w}", (3, r, r)), (f"enc2_r{r}_w{w}", (half(w), r, r))]
    u += [(f"block_w{w}_k{k}", (w, TRUNK_RES, TRUNK_RES))] * d
    u += [(f"dec_w{w}", (w, TRUNK_RES, TRUNK_RES))]
    return u


def build_unit(sig):
    """Instantiate the static module for a LUT unit signature (random weights)."""
    p = sig.split("_")
    a = {t[0]: int(t[1:]) for t in p[1:]}
    if p[0] == "enc1":
        return Enc(3, half(a["w"]), 5, 1)
    if p[0] == "enc2":
        return Enc(half(a["w"]), a["w"], 3, 2, out_res=a["r"] // 2 if a["r"] > 64 else None)
    if p[0] == "block":
        return ResBlock(a["w"], a["k"])
    if p[0] == "dec":
        return Dec(a["w"])
    raise ValueError(sig)


class StaticStudent(nn.Module):
    """Plain nn.Conv2d / nn.BatchNorm2d network for one config. Takes input already at R x R."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        w, k, r = cfg["width"], cfg["kernel"], cfg["res"]
        self.enc1 = Enc(3, half(w), 5, 1)
        self.enc2 = Enc(half(w), w, 3, 2, out_res=r // 2 if r > 64 else None)
        self.blocks = nn.Sequential(*[ResBlock(w, k) for _ in range(cfg["depth"])])
        self.dec = Dec(w)

    def forward(self, x):
        return self.dec(self.blocks(self.enc2(self.enc1(x))))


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


def extract_subnet(sup: Supernet, cfg):
    """Copy the active slice of the supernet (weights + BN stats) into a StaticStudent."""
    w, k, hw = cfg["width"], cfg["kernel"], half(cfg["width"])
    m = StaticStudent(cfg)
    _copy_conv(m.enc1.f[0], sup.enc1, hw, 3, 5); _copy_bn(m.enc1.f[1], sup.bn1)
    _copy_conv(m.enc2.f[0], sup.enc2, w, hw, 3); _copy_bn(m.enc2.f[1], sup.bn2)
    for sb, db in zip(sup.blocks, m.blocks):
        _copy_conv(db.f1[0], sb.c1, w, w, k); _copy_bn(db.f1[1], sb.b1)
        _copy_conv(db.f2[0], sb.c2, w, w, k); _copy_bn(db.f2[1], sb.b2)
    _copy_conv(m.dec.f[0], sup.dec, hw, w, 3); _copy_bn(m.dec.f[1], sup.bnd)
    _copy_conv(m.dec.out, sup.out, 3, hw, 3)
    return m


def fold_bn(model):
    """Return a copy with every Conv2d->BatchNorm2d pair folded into the conv (BN -> Identity)."""
    m = copy.deepcopy(model).eval()

    def walk(mod):
        names = list(mod._modules.keys())
        for i, n in enumerate(names):
            ch = mod._modules[n]
            if isinstance(ch, nn.BatchNorm2d) and i > 0 and isinstance(mod._modules[names[i - 1]], nn.Conv2d):
                conv = mod._modules[names[i - 1]]
                s = ch.weight / torch.sqrt(ch.running_var + ch.eps)
                with torch.no_grad():
                    b = conv.bias if conv.bias is not None else torch.zeros_like(ch.running_mean)
                    conv.weight.mul_(s.view(-1, 1, 1, 1))
                    new_b = (b - ch.running_mean) * s + ch.bias
                    conv.bias = nn.Parameter(new_b)
                mod._modules[n] = nn.Identity()
            else:
                walk(ch)

    walk(m)
    return m
