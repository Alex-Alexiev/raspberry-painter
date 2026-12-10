"""aa_: differentiable LED-panel renderer (torch) for training students with the loss in "on the panel" space.
Torch port of aa_led_render.led_photo(): Adafruit 3649 = 64x64 RGB, 2.5 mm pitch, 160x160 mm, black-face SMD (product page).
LED package size is not on the page; P2.5 panels use ~1.4-1.5 mm (SMD1415/1515) emitters, so the lit dot covers ~55-60% of the
pitch (fill=0.55, like aa_led_render). Steps, all differentiable (quantisation through a straight-through estimator):
  1. colour depth: round each channel to 2**bits-1 levels (lab_core.quantise, e.g. 5-6-5 / 3-3-2); STE = identity gradient
  2. 8-bit value -> emitted linear light (rpi-rgb-led-matrix uses 11-bit PWM with CIE1931 correction, so perceived brightness
     follows the 8-bit value; modelled as sRGB decode), times a fixed +-3% per-LED brightness spread (same seed as led_photo)
  3. upsample to ppl px per LED, multiply by the soft rounded-square dot mask; gaps show the unlit face (10,10,12)
  4. light effects: bleed into neighbouring LEDs (gaussian sigma 0.6 pitch, weight glow) + wide bloom (sigma 2 pitch, glow/4)
  5. soft highlight roll-off l/(1+0.15 l), sRGB encode -> [0,1] "photo of the panel", B x 3 x 64ppl x 64ppl
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

def _kernel(p, fill=0.55, soft=0.9, round_=0.25):
    """Same dot shape as aa_led_render._kernel (round_=0.25); round_=1 gives a round dot."""
    c = (np.arange(p) + 0.5) / p - 0.5; r = fill / 2
    d = np.maximum(np.abs(c)[:, None], np.abs(c)[None, :])
    e = np.sqrt(np.abs(c)[:, None] ** 2 + np.abs(c)[None, :] ** 2)
    d = (1 - round_) * d + round_ * e * 0.95
    return np.clip((r - d) / (soft / p) + 0.5, 0, 1)

def srgb_to_lin(a): return torch.where(a <= 0.04045, a / 12.92, ((a.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)
def lin_to_srgb(l):
    l = l.clamp(0, 1); return torch.where(l <= 0.0031308, l * 12.92, 1.055 * l.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)

def quant_ste(y, depth):
    """Per-channel bit depth (r,g,b bits) with a straight-through estimator: forward = quantised, backward = identity."""
    if depth is None: return y
    n = torch.tensor([2 ** b - 1 for b in depth], dtype=y.dtype, device=y.device).view(1, 3, 1, 1)
    q = torch.round(torch.round(y * n) / n * 255) / 255           # lab_core.quantise: levels -> back to 8-bit
    return y + (q - y).detach()

def _gauss1d(sig, truncate=4.0):
    r = int(truncate * sig + 0.5); x = torch.arange(-r, r + 1, dtype=torch.float32); k = torch.exp(-0.5 * (x / sig) ** 2); return k / k.sum()

class LEDRender(nn.Module):
    def __init__(self, ppl=6, depth=(5, 6, 5), fill=0.55, soft=0.9, glow=0.30, rolloff=0.15, gain=True, round_=0.25):
        super().__init__(); self.p, self.depth, self.glow, self.rolloff = ppl, (tuple(depth) if depth else None), glow, rolloff
        k = torch.tensor(_kernel(ppl, fill, soft, round_), dtype=torch.float32)
        self.register_buffer("mask", k.repeat(64, 64)[None, None])
        g = (1 + 0.03 * np.random.default_rng(3649).standard_normal((64, 64, 1)))[..., 0] if gain else np.ones((64, 64))
        self.register_buffer("gain", torch.tensor(g, dtype=torch.float32)[None, None])
        self.register_buffer("face", srgb_to_lin(torch.tensor([10, 10, 12], dtype=torch.float32) / 255).view(1, 3, 1, 1))
        self.blurs = [(0.6 * ppl, glow), (2.0 * ppl, glow * 0.25)]
        for i, (s, _) in enumerate(self.blurs): self.register_buffer(f"g{i}", _gauss1d(s))

    def _blur(self, x, k):        # separable gaussian, zero padding (scipy mode="constant")
        r = (len(k) - 1) // 2; C = x.shape[1]
        x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), padding=(0, r), groups=C)
        return F.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), padding=(r, 0), groups=C)

    def forward(self, y):         # y: B x 3 x 64 x 64 in [0,1]
        y = quant_ste(y.clamp(0, 1), self.depth)
        em = srgb_to_lin(y) * self.gain
        img = em.repeat_interleave(self.p, 2).repeat_interleave(self.p, 3) * self.mask
        lin = self.face * (1 - self.mask) + img
        for i, (_, w) in enumerate(self.blurs):
            if w > 0: lin = lin + w * self._blur(img, getattr(self, f"g{i}"))
        lin = lin / (1 + self.rolloff * lin)
        return lin_to_srgb(lin)

def distance_view(r, size):
    """Rendered panel as seen from further away: area-resample to size x size (input to LPIPS)."""
    return F.interpolate(r, size=(size, size), mode="area")

if __name__ == "__main__":      # CPU check against the PIL/numpy led_photo (no border) and the STE gradient
    import sys; sys.path.insert(0, "."); from aa_led_render import led_photo
    rng = np.random.default_rng(0); a = (rng.random((64, 64, 3)) ** 2 * 255).round().astype(np.uint8)
    ref = np.asarray(led_photo(a, ppl=6, depth=None, border=False)).astype(np.float32)
    R = LEDRender(ppl=6, depth=None); t = torch.tensor(a).permute(2, 0, 1)[None].float() / 255
    out = (R(t)[0].permute(1, 2, 0).numpy() * 255)
    print("max |torch - led_photo| (0-255):", np.abs(out - ref).max(), "mean:", np.abs(out - ref).mean())
    t.requires_grad_(True); R2 = LEDRender(ppl=6, depth=(3, 3, 2)); R2(t).mean().backward(); print("grad ok, mean |grad|", t.grad.abs().mean().item())
