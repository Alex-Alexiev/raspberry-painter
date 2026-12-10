import torch, torch.nn as nn, torch.nn.functional as F

SIZES = {"xs": (8, 1), "s": (16, 2), "m": (32, 3), "l": (48, 5), "xl": (64, 8), "xxl": (96, 12)}  # (base width, #res blocks at 1/4 res)

def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

class Res(nn.Module):
    def __init__(s, c):
        super().__init__(); s.a = cbr(c, c); s.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
    def forward(s, x): return F.relu(x + s.b(s.a(x)))

class Student(nn.Module):
    """Tiny U-Net: 64x64 -> 64x64. Only conv / BN (foldable) / ReLU / nearest-resize: runs on any embedded runtime."""
    def __init__(s, size="s"):
        super().__init__(); w, n = SIZES[size]
        s.e1 = cbr(3, w); s.e2 = cbr(w, 2 * w, 2); s.e3 = cbr(2 * w, 4 * w, 2)
        s.mid = nn.Sequential(*[Res(4 * w) for _ in range(n)])
        s.d2 = cbr(4 * w + 2 * w, 2 * w); s.d1 = cbr(2 * w + w, w); s.out = nn.Conv2d(w, 3, 3, 1, 1)
    def forward(s, x):  # x in [0,1]
        a = s.e1(x); b = s.e2(a); c = s.mid(s.e3(b))
        u = s.d2(torch.cat([F.interpolate(c, scale_factor=2.0, mode="nearest"), b], 1))
        u = s.d1(torch.cat([F.interpolate(u, scale_factor=2.0, mode="nearest"), a], 1))
        return torch.sigmoid(s.out(u))

class Disc(nn.Module):
    def __init__(s, w=48):
        super().__init__(); sn = nn.utils.spectral_norm
        s.net = nn.Sequential(sn(nn.Conv2d(6, w, 4, 2, 1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(w, 2 * w, 4, 2, 1)), nn.LeakyReLU(0.2),
                              sn(nn.Conv2d(2 * w, 4 * w, 4, 2, 1)), nn.LeakyReLU(0.2), sn(nn.Conv2d(4 * w, 1, 3, 1, 1)))
    def forward(s, x, y): return s.net(torch.cat([x, y], 1) * 2 - 1)


# ---------------------------------------------------------------- other student architectures
def up(x): return F.interpolate(x, scale_factor=2.0, mode="nearest")

DEEP = {"m": (32, 1), "l": (48, 2), "xl": (64, 2)}      # (base width, res blocks per level)
class DeepUNet(nn.Module):
    """U-Net that goes down to 4x4, so the bottleneck sees the whole frame. Many parameters but few operations (they sit at low res)."""
    def __init__(s, size="m"):
        super().__init__(); w, n = DEEP[size]; c = [w, 2 * w, 4 * w, 8 * w, 8 * w]; R = lambda ch: [Res(ch) for _ in range(n)]
        s.enc = nn.ModuleList([cbr(3, c[0])] + [nn.Sequential(cbr(c[i - 1], c[i], 2), *R(c[i])) for i in range(1, 5)])
        s.dec = nn.ModuleList([nn.Sequential(cbr(c[i + 1] + c[i], c[i]), *(R(c[i]) if i else [])) for i in range(4)])
        s.out = nn.Conv2d(w, 3, 3, 1, 1)
    def forward(s, x):
        f = []
        for e in s.enc: x = e(x); f.append(x)
        for i in (3, 2, 1, 0): x = s.dec[i](torch.cat([up(x), f[i]], 1))
        return torch.sigmoid(s.out(x))

class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
    def forward(s, x):
        B, N, D = x.shape; q, k, v = s.qkv(x).view(B, N, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        a = ((q @ k.transpose(-1, -2)) * (D // s.h) ** -0.5).softmax(-1)
        return s.o((a @ v).transpose(1, 2).reshape(B, N, D))

class TBlock(nn.Module):
    def __init__(s, d, h=8):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.a = Attn(d, h); s.n2 = nn.LayerNorm(d); s.m = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(s, x): x = x + s.a(s.n1(x)); return x + s.m(s.n2(x))

class Trans(nn.Module):
    """k transformer blocks over an [B,d,h,w] feature map (h*w = n tokens)."""
    def __init__(s, d, k, n):
        super().__init__(); s.pos = nn.Parameter(torch.zeros(1, n, d)); nn.init.normal_(s.pos, std=0.02); s.b = nn.Sequential(*[TBlock(d) for _ in range(k)]); s.n = nn.LayerNorm(d)
    def forward(s, x):
        B, D, H, W = x.shape; t = s.n(s.b(x.flatten(2).transpose(1, 2) + s.pos)); return t.transpose(1, 2).reshape(B, D, H, W)

ATTN = {"m": (32, 256, 4), "l": (48, 384, 6), "xl": (64, 512, 8)}   # (base width, token dim, transformer depth)
class AttnUNet(nn.Module):
    """Conv U-Net with a transformer at 8x8 (64 tokens): global attention where it is cheap, convolutions for detail."""
    def __init__(s, size="m"):
        super().__init__(); w, d, k = ATTN[size]
        s.e1 = cbr(3, w); s.e2 = nn.Sequential(cbr(w, 2 * w, 2), Res(2 * w)); s.e3 = nn.Sequential(cbr(2 * w, 4 * w, 2), Res(4 * w)); s.e4 = cbr(4 * w, d, 2)
        s.t = Trans(d, k, 64)
        s.d3 = nn.Sequential(cbr(d + 4 * w, 4 * w), Res(4 * w)); s.d2 = nn.Sequential(cbr(6 * w, 2 * w), Res(2 * w)); s.d1 = cbr(3 * w, w); s.out = nn.Conv2d(w, 3, 3, 1, 1)
    def forward(s, x):
        a = s.e1(x); b = s.e2(a); c = s.e3(b); t = s.t(s.e4(c))
        u = s.d3(torch.cat([up(t), c], 1)); u = s.d2(torch.cat([up(u), b], 1)); u = s.d1(torch.cat([up(u), a], 1))
        return torch.sigmoid(s.out(u))

VIT = {"s": (192, 6), "b": (384, 8), "l": (512, 12)}     # (token dim, depth)
class ViT(nn.Module):
    """Plain vision transformer: 4x4 patches -> 256 tokens -> pixel-shuffle back, plus a small conv head that also sees the input."""
    def __init__(s, size="s"):
        super().__init__(); d, k = VIT[size]
        s.patch = nn.Conv2d(3, d, 4, 4); s.t = Trans(d, k, 256); s.unpatch = nn.Conv2d(d, 32 * 16, 1); s.ps = nn.PixelShuffle(4)
        s.head = nn.Sequential(cbr(32 + 3, 32), nn.Conv2d(32, 3, 3, 1, 1))
    def forward(s, x): return torch.sigmoid(s.head(torch.cat([s.ps(s.unpatch(s.t(s.patch(x)))), x], 1)))

ARCH = {"unet": Student, "deep": DeepUNet, "attn": AttnUNet, "vit": ViT}
def build(arch="unet", size="m"): return ARCH[arch](size)
def from_ckpt(c): m = build(c.get("arch", "unet"), c["size"]); m.load_state_dict(c["sd"]); return m
