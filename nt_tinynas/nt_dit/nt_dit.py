"""nt_dit: small pixel-space image-to-image diffusion transformer (rectified flow) for the Pi.
One forward = one sampling step. Input: noisy image x_t (3ch) + camera frame (3ch), 64x64, patch 4 -> 256 tokens.
Timestep conditioning via adaLN-Zero (as in DiT). Output: velocity (3ch, 64x64).
  python nt_dit.py --export   -> nt_dit_{s,b}_step.onnx (fp32, opset 17)"""
import argparse, math
import torch, torch.nn as nn, torch.nn.functional as F

CFG = dict(s=(384, 12, 6), b=(768, 12, 12))   # width, depth, heads (DiT-S / DiT-B)


def t_embed(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    a = t[:, None] * 1000 * f[None]
    return torch.cat([a.cos(), a.sin()], 1)


class Block(nn.Module):
    def __init__(s, w, h):
        super().__init__(); s.h = h
        s.n1 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6); s.qkv = nn.Linear(w, 3 * w); s.proj = nn.Linear(w, w)
        s.n2 = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6); s.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(approximate="tanh"), nn.Linear(4 * w, w))
        s.ada = nn.Linear(w, 6 * w); nn.init.zeros_(s.ada.weight); nn.init.zeros_(s.ada.bias)

    def forward(s, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = s.ada(F.silu(c))[:, None].chunk(6, 2)
        B, N, W = x.shape
        q, k, v = s.qkv(s.n1(x) * (1 + sc1) + sh1).view(B, N, 3, s.h, W // s.h).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(W // s.h), -1) @ v      # explicit attention: exports to plain MatMul/Softmax
        x = x + g1 * s.proj(a.transpose(1, 2).reshape(B, N, W))
        return x + g2 * s.mlp(s.n2(x) * (1 + sc2) + sh2)


class DiT(nn.Module):
    def __init__(s, size="s", res=64, patch=4, cin=6, cout=3):
        super().__init__(); w, d, h = CFG[size]; s.p, s.res, s.w, s.cout = patch, res, w, cout
        n = (res // patch) ** 2
        s.emb = nn.Conv2d(cin, w, patch, patch); s.pos = nn.Parameter(torch.randn(1, n, w) * 0.02)
        s.temb = nn.Sequential(nn.Linear(256, w), nn.SiLU(), nn.Linear(w, w))
        s.blocks = nn.ModuleList([Block(w, h) for _ in range(d)])
        s.nf = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6); s.adaf = nn.Linear(w, 2 * w)
        s.out = nn.Linear(w, patch * patch * cout); nn.init.zeros_(s.adaf.weight); nn.init.zeros_(s.adaf.bias)

    def forward(s, xt, cam, t):          # xt, cam (B,3,64,64) in [-1,1]; t (B,) in [0,1]
        x = s.emb(torch.cat([xt, cam], 1)).flatten(2).transpose(1, 2) + s.pos
        c = s.temb(t_embed(t, 256))
        for b in s.blocks:
            x = b(x, c)
        sh, sc = s.adaf(F.silu(c))[:, None].chunk(2, 2)
        x = s.out(s.nf(x) * (1 + sc) + sh)
        g, p = s.res // s.p, s.p
        return x.view(-1, g, g, p, p, s.cout).permute(0, 5, 1, 3, 2, 4).reshape(-1, s.cout, s.res, s.res)


def flops(m):
    w, d = m.w, len(m.blocks); n = (m.res // m.p) ** 2
    per = 2 * n * (12 * w * w) + 2 * 2 * n * n * w            # linear layers + attention matmuls
    return d * per + 2 * n * w * (6 * m.p ** 2) + 2 * n * w * m.p ** 2 * m.cout


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--export", action="store_true"); ap.add_argument("--sizes", default="s,b")
    a = ap.parse_args()
    for sz in a.sizes.split(","):
        m = DiT(sz).eval()
        print(f"DiT-{sz.upper()}: {sum(p.numel() for p in m.parameters()) / 1e6:.1f} M params, {flops(m) / 1e9:.1f} GFLOP/step")
        if a.export:
            ex = (torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64), torch.tensor([0.5]))
            torch.onnx.export(m, ex, f"nt_dit_{sz}_step.onnx", input_names=["xt", "cam", "t"], output_names=["v"], opset_version=17, dynamo=False)
            print("  wrote", f"nt_dit_{sz}_step.onnx")
