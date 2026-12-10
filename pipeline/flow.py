"""Optical flow helpers (RAFT from torchvision) used for temporal metrics and temporal training loss."""
import torch, torch.nn.functional as F
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
_m = {}
def raft(dev):
    if dev not in _m: _m[dev] = raft_large(weights=Raft_Large_Weights.DEFAULT).to(dev).eval()
    return _m[dev]
@torch.no_grad()
def flow_pair(a, b, dev, bs=8):
    """a,b: float [N,3,H,W] in [0,1], H,W multiple of 8. returns flow a->b [N,2,H,W] (pixels)."""
    out = []
    for i in range(0, len(a), bs):
        out.append(raft(dev)(a[i:i + bs].to(dev) * 2 - 1, b[i:i + bs].to(dev) * 2 - 1, num_flow_updates=12)[-1])
    return torch.cat(out)
def warp(img, flow):
    """sample img (frame t+1) at x+flow -> aligned to frame t. flow in pixels of img's resolution."""
    n, _, h, w = img.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=img.device), torch.arange(w, device=img.device), indexing="ij")
    gx = (xs[None] + flow[:, 0] + 0.5) / w * 2 - 1; gy = (ys[None] + flow[:, 1] + 0.5) / h * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=False)
def flow_and_mask(a, b, dev, out=64):
    """flow a->b downscaled to out x out, and validity mask (forward-backward consistent, in-bounds)."""
    f = flow_pair(a, b, dev); g = flow_pair(b, a, dev); H = a.shape[-1]
    fb = f + warp(g, f)
    ok = (fb.norm(dim=1, keepdim=True) < 1.5).float()
    s = out / H
    f64 = F.interpolate(f, size=(out, out), mode="area") * s
    m64 = (F.interpolate(ok, size=(out, out), mode="area") > 0.9).float()
    ys, xs = torch.meshgrid(torch.arange(out, device=f.device), torch.arange(out, device=f.device), indexing="ij")
    inb = ((xs[None] + f64[:, 0] >= 0) & (xs[None] + f64[:, 0] <= out - 1) & (ys[None] + f64[:, 1] >= 0) & (ys[None] + f64[:, 1] <= out - 1)).float()[:, None]
    return f64, m64 * inb
