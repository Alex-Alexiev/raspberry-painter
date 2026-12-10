"""aa_: evaluate students in plain 64x64 space AND in LED-panel render space on held-out data (never trained on).
usage: TAG=cyber DROOT=<data dir> OUT=out/aa_ledloss_cyber python aa_eval_led.py name1 name2 ...
Plain metrics use the same definitions as video_eval.py / train_klein.py (LPIPS-VGG and L1 to the teacher, flow-warped temporal error 0-255).
LED metrics: renderer variants that differ from the training one (training: ppl 6, 5-6-5, distance view 192):
  led10_full  : ppl 10, full 8-bit colour, square-ish dots (as aa_led_render.led_photo)  -> L1 (0-255) on the full render, LPIPS on 224 px distance view
  led10_565   : same, 16-bit 5-6-5 (the training depth)
  led10_332   : same, 8-bit 3-3-2
  led10_round : round dots, fill 0.6, stronger glow 0.45 (robustness check: a renderer the students never saw)
  led_temporal: flow-warped temporal error measured on the rendered panel (ppl 6), 0-255
Writes OUT.json and OUT.npz (uint8 64x64 outputs for stills and video for the report sheets)."""
import os, sys, json, numpy as np, torch, torch.nn.functional as F, lpips
from models import from_ckpt
from flow import warp
from aa_led_loss import LEDRender, distance_view
dev = "cuda:0"; TAG = os.environ["TAG"]; DR = os.environ.get("DROOT", "data"); OUT = os.environ["OUT"]
def to64(x):
    s = x.shape; t = torch.from_numpy(np.ascontiguousarray(x)).to(dev).view(-1, *s[-3:]).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(t, size=(64, 64), mode="area").view(*s[:-3], 3, 64, 64)
d = np.load(f"{DR}/test_{TAG}.npz"); XS, YS = to64(d["x"]), to64(d["y"])
XV = to64(np.load(f"{DR}/video/test.npy")); YV = to64(np.load(f"{DR}/video/test_{TAG}.npy"))
fl = np.load(f"{DR}/video/test_flow.npz"); FL = torch.from_numpy(fl["flow"]).to(dev).float(); MK = torch.from_numpy(fl["mask"]).to(dev).float()
lp = lpips.LPIPS(net="vgg", verbose=False).to(dev)
RV = {"led10_full": LEDRender(10, None), "led10_565": LEDRender(10, (5, 6, 5)), "led10_332": LEDRender(10, (3, 3, 2)),
      "led10_round": LEDRender(10, None, fill=0.6, glow=0.45, round_=1.0)}
RV = {k: v.to(dev) for k, v in RV.items()}; R6 = LEDRender(6, None).to(dev)

@torch.no_grad()
def temporal(o, rend=None):
    e = n = 0
    for i in range(len(o)):
        a, b, m = o[i, :-1], warp(o[i, 1:], FL[i]), MK[i]
        if rend is not None:
            a = torch.cat([rend(a[j:j + 16]) for j in range(0, len(a), 16)]); b = torch.cat([rend(b[j:j + 16]) for j in range(0, len(b), 16)])
            m = m.repeat_interleave(rend.p, 2).repeat_interleave(rend.p, 3)
        dd = (a - b).abs() * m; e += dd.sum().item(); n += m.sum().item() * 3
    return e / n * 255

@torch.no_grad()
def led_metrics(o, y):   # o, y: N x 3 x 64 x 64
    r = {}
    for k, R in RV.items():
        l1 = lpv = 0
        for i in range(0, len(o), 20):
            ro, ry = R(o[i:i + 20]), R(y[i:i + 20]); n = len(ro)
            l1 += (ro - ry).abs().mean().item() * 255 * n; lpv += lp(distance_view(ro, 224), distance_view(ry, 224), normalize=True).mean().item() * n
        r[f"{k}_l1"] = l1 / len(o); r[f"{k}_lpips"] = lpv / len(o)
    return r

@torch.no_grad()
def evaluate(o_s, o_v):
    r = {"stills_lpips64": float(np.mean([lp(o_s[i:i + 40], YS[i:i + 40], normalize=True).mean().item() for i in range(0, len(o_s), 40)])),
         "stills_l1_64": (o_s - YS).abs().mean().item() * 255,
         "video_lpips64": float(np.mean([lp(o_v[i], YV[i], normalize=True).mean().item() for i in range(len(o_v))])),
         "temporal_error": temporal(o_v), "led_temporal": temporal(o_v, R6)}
    r.update({"stills_" + k: v for k, v in led_metrics(o_s, YS).items()})
    vsub = o_v[:, ::4].reshape(-1, 3, 64, 64); ysub = YV[:, ::4].reshape(-1, 3, 64, 64)   # every 4th test frame (13 per clip)
    r.update({"video_" + k: v for k, v in led_metrics(vsub, ysub).items()})
    return r

res = {}; outs = {}
u8 = lambda o: (o.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
res["teacher"] = {"temporal_error": temporal(YV), "led_temporal": temporal(YV, R6)}; print("teacher", res["teacher"], flush=True)
res["input"] = {"temporal_error": temporal(XV)}
for name in sys.argv[1:]:
    if not os.path.exists(f"ckpt/{name}.pt"): print("missing", name); continue
    m = from_ckpt(torch.load(f"ckpt/{name}.pt", map_location=dev)).to(dev).eval()
    with torch.no_grad():
        o_s = torch.cat([m(XS[i:i + 40]) for i in range(0, len(XS), 40)]); o_v = torch.stack([m(XV[i]) for i in range(len(XV))])
    res[name] = evaluate(o_s, o_v); outs[name] = (o_s, o_v); print(name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
json.dump(res, open(OUT + ".json.tmp", "w"), indent=1); os.replace(OUT + ".json.tmp", OUT + ".json")
sv = {"stills_input": u8(XS), "stills_teacher": u8(YS), "video_input": u8(XV.flatten(0, 1)), "video_teacher": u8(YV.flatten(0, 1))}
for k, (a, b) in outs.items(): sv["stills_" + k] = u8(a); sv["video_" + k] = u8(b.flatten(0, 1))
np.savez_compressed(OUT + ".tmp.npz", **sv); os.replace(OUT + ".tmp.npz", OUT + ".npz"); print("wrote", OUT + ".json/.npz")
