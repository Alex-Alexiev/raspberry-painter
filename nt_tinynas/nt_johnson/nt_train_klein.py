"""Student distilled from the klein teacher. Data: real video frames (with optical-flow temporal loss) and/or stills."""
import argparse, os, sys, glob, json, numpy as np, torch, torch.nn.functional as F, time, lpips
# nt_ copy of train_klein.py (identical recipe) that can also build the hand-designed Johnson-style CNNs of
# nt_tinynas/tinynas/baselines.py, so U-Net and Johnson students are trained and evaluated the same way.
#   run from the pool root:  TAG=klein python nt_tinynas/nt_johnson/nt_train_klein.py --arch johnson_w32_d3 --name nt_johnson_w32_d3_klein
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "nt_tinynas"))
from models import build as _build, Disc


def build(arch, size):
    if arch.startswith("johnson"):
        from tinynas.baselines import build_arch
        net, res, _, _ = build_arch(arch)
        assert res == 64, "the train_klein data pipeline is 64x64"
        return net
    return _build(arch, size)
from flow import warp
import wb
ap = argparse.ArgumentParser()
ap.add_argument("--name"); ap.add_argument("--size", default="m"); ap.add_argument("--video", type=int, default=1); ap.add_argument("--stills", type=int, default=1)
ap.add_argument("--gan", type=float, default=0.1); ap.add_argument("--temp", type=float, default=2.0); ap.add_argument("--stab", type=float, default=0.5)
ap.add_argument("--iters", type=int, default=8000); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--dev", default="cuda:0"); ap.add_argument("--every", type=int, default=4)
ap.add_argument("--vsets", default="train"); ap.add_argument("--arch", default="unet"); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--more", type=int, default=0); ap.add_argument("--clip", type=float, default=0)
ap.add_argument("--log_every", type=int, default=100); ap.add_argument("--eval_every", type=int, default=2500)
a = ap.parse_args(); TAG = os.environ.get("TAG", "klein"); dev = a.dev; torch.manual_seed(0); torch.backends.cudnn.benchmark = True
def to64(x):
    s = x.shape; t = torch.from_numpy(np.ascontiguousarray(x)).to(dev).view(-1, *s[-3:]).permute(0, 3, 1, 2).float()
    return F.interpolate(t, size=(64, 64), mode="area").round().byte().view(*s[:-3], 3, 64, 64)
if a.video:      # flat list of (frame t, frame t+1, teacher target for t, flow, mask) over every clip of every video set
    P = [[], [], [], [], []]
    for name in a.vsets.split(","):
        V = np.load(f"data/video/{name}.npy", mmap_mode="r"); N, T = V.shape[:2]; every = a.every
        X = torch.cat([to64(np.asarray(V[i:i + 8])) for i in range(0, N, 8)])
        sh = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"data/video/{name}_{TAG}.*.npy"))]; ns = len(sh)
        Y = torch.cat([to64(np.asarray(sh[i % ns][i // ns]))[None] for i in range(N)]); TP = Y.shape[1]
        if a.more and name == "train":      # extra teacher frames half-way between the original ones (offset every/2)
            sm = [np.load(f) for f in sorted(glob.glob(f"data/video/more_{TAG}.*.npy"))]; Ym = to64(np.stack([sm[i % ns][i // ns] for i in range(N)]))
            Y2 = torch.empty(N, TP + Ym.shape[1], 3, 64, 64, dtype=torch.uint8, device=dev); Y2[:, 0::2] = Y; Y2[:, 1::2] = Ym; Y = Y2; TP = Y.shape[1]; every //= 2
        fl = np.load(f"data/video/{name}_flow.npz"); tj = torch.arange(min(TP, (T - 2) // every + 1)); t = tj * every
        for k, v in enumerate((X[:, t], X[:, t + 1], Y[:, tj], torch.from_numpy(fl["flow"][:, t.numpy()]).to(dev), torch.from_numpy(fl["mask"][:, t.numpy()]).to(dev))): P[k].append(v.flatten(0, 1))
        print("video set", name, "clips", N, "pairs", len(P[0][-1]), flush=True); del X, Y, fl
    PX, PX1, PY, PF, PM = [torch.cat(p) for p in P]; del P
if a.stills:
    ds = [np.load(f) for f in sorted(glob.glob(f"data/train_{TAG}.*.npz")) + (sorted(glob.glob(f"data/more_{TAG}.*.npz")) if a.more else []) + (sorted(glob.glob(f"data/big_{TAG}.*.npz")) if a.more > 1 else [])]
    XS = to64(np.concatenate([d["x"] for d in ds])); YS = to64(np.concatenate([d["y"] for d in ds])); print("stills", len(XS), flush=True)
G = build(a.arch, a.size).to(dev); opt = torch.optim.Adam(G.parameters(), a.lr, betas=(0.5, 0.99)); print(a.name, "params", sum(p.numel() for p in G.parameters()), flush=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.iters, pct_start=0.05)
if a.gan > 0: D = Disc().to(dev); optD = torch.optim.Adam(D.parameters(), 4e-4, betas=(0.5, 0.99))
lp = lpips.LPIPS(net="vgg", verbose=False).to(dev); t0 = time.time()
# held-out data for scores during training: test stills (input/teacher) and test clips (input/teacher/flow)
HS = None
if os.path.exists(f"data/test_{TAG}.npz"):
    d = np.load(f"data/test_{TAG}.npz"); HS = (to64(d["x"]), to64(d["y"]))
HV = None
if os.path.exists(f"data/video/test_{TAG}.npy"):
    fl = np.load("data/video/test_flow.npz")
    HV = (to64(np.load("data/video/test.npy")), to64(np.load(f"data/video/test_{TAG}.npy")), torch.from_numpy(fl["flow"]).to(dev).float(), torch.from_numpy(fl["mask"]).to(dev).float())
SEL = [0, 3, 7, 12, 21, 100, 104, 111, 125, 140]
def u8(o): return (o.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
def heldout(it, final=False):
    """Scores on held-out data: LPIPS to the teacher (stills and video), flicker (flow-warped frame difference, 0-255). Logs images."""
    G.eval(); r = {}; logs = {}
    with torch.no_grad():
        if HS is not None:
            xt, yt = HS[0].float() / 255, HS[1].float() / 255; o = G(xt); r["test/lpips_stills"] = lp(o, yt, normalize=True).mean().item()
            r["test/l1_stills"] = (o - yt).abs().mean().item() * 255
            logs["samples/stills"] = wb.image(wb.grid([u8(xt[SEL]), u8(yt[SEL]), u8(o[SEL])]), "rows: input / klein teacher / student (held-out)")
        if a.stills: r["train/lpips_stills"] = float(np.mean([lp(G(XS[i:i + 100].float() / 255), YS[i:i + 100].float() / 255, normalize=True).mean().item() for i in range(0, min(1000, len(XS)), 100)]))
        if HV is not None:
            vx, vy, fl, mk = HV; e = n = 0; lv = []; outs = []
            for i in range(len(vx)):
                xi = vx[i].float() / 255; o = G(xi); outs.append(o); lv.append(lp(o, vy[i].float() / 255, normalize=True).mean().item())
                d = (o[:-1] - warp(o[1:], fl[i])).abs() * mk[i]; e += d.sum().item(); n += mk[i].sum().item() * 3
            r["test/lpips_video"] = float(np.mean(lv)); r["test/flicker_video"] = e / n * 255
            if final or it == 0:
                for k in (0, 10):
                    fr = np.concatenate([u8(vx[k].float() / 255), u8(vy[k].float() / 255), u8(outs[k])], 2)
                    logs[f"samples/video_clip{k}"] = wb.video(np.repeat(np.repeat(fr, 3, 1), 3, 2), caption="input | klein teacher | student (held-out)")
    G.train(); wb.log({**r, **{k: v for k, v in logs.items() if v is not None}}, step=it)
    print("HELDOUT", it, {k: round(v, 4) for k, v in r.items()}, flush=True); return r
nparams = sum(p.numel() for p in G.parameters())
wb.init(name=a.name, group=TAG, job_type="train", config={**vars(a), "tag": TAG, "params": nparams, "prompt": (json.load(open(f"prompts/{TAG}.json"))["prompt"] if os.path.exists(f"prompts/{TAG}.json") else ""),
        "stills": len(XS) if a.stills else 0, "video_pairs": len(PX) if a.video else 0})
wb.summary({"params": nparams}); acc = {}
noisy = lambda x: (x + torch.randn_like(x) * 0.02 * torch.rand(len(x), 1, 1, 1, device=dev)).clamp(0, 1)
bv = (a.bs // 2 if a.stills else a.bs) if a.video else 0; bs_s = a.bs - bv
for it in range(a.iters):
    xs, ys = [], []
    if a.video:
        pi = torch.randint(0, len(PX), (bv,), device=dev)
        xs.append(PX[pi].float() / 255); ys.append(PY[pi].float() / 255); x1 = PX1[pi].float() / 255; f = PF[pi].float(); m = PM[pi].float()
    if a.stills:
        si = torch.randint(0, len(XS), (bs_s,), device=dev); xs.append(XS[si].float() / 255); ys.append(YS[si].float() / 255)
    x = torch.cat(xs); y = torch.cat(ys); flip = torch.rand(1).item() < 0.5 and not a.video   # flips only when no flow is involved
    if flip: x, y = x.flip(-1), y.flip(-1)
    out = G(noisy(x)); L = {}
    L["l1"] = F.l1_loss(out, y); L["lpips"] = lp(out, y, normalize=True).mean()
    if a.gan > 0:
        ld = F.relu(1 - D(x, y)).mean() + F.relu(1 + D(x, out.detach())).mean(); optD.zero_grad(); ld.backward(); optD.step(); acc["disc"] = acc.get("disc", 0) + ld.item()
        L["gan"] = -a.gan * D(x, out).mean()
    if a.video and a.temp > 0:
        o1 = G(noisy(x1)); L["temp"] = a.temp * ((out[:bv] - warp(o1, f)).abs() * m).sum() / (m.sum() * 3 + 1)
    if a.stab > 0: L["stab"] = a.stab * F.l1_loss(G(noisy(x)), out.detach())
    loss = sum(L.values()); opt.zero_grad(); loss.backward()
    if a.clip > 0: torch.nn.utils.clip_grad_norm_(G.parameters(), a.clip)
    opt.step(); sched.step()
    for k, v in L.items(): acc[k] = acc.get(k, 0) + v.item()
    acc["total"] = acc.get("total", 0) + loss.item()
    if (it + 1) % a.log_every == 0:
        wb.log({**{f"loss/{k}": v / a.log_every for k, v in acc.items()}, "lr": sched.get_last_lr()[0], "it_per_s": (it + 1) / (time.time() - t0)}, step=it + 1); acc = {}
    if it % a.eval_every == 0: heldout(it)
    if it % 1000 == 0 or it == a.iters - 1: print(a.name, it, f"{time.time() - t0:.0f}s", {k: round(v.item(), 4) for k, v in L.items()}, flush=True)
torch.save({"arch": a.arch, "size": a.size, "sd": G.state_dict(), "args": vars(a), "wandb_id": wb.run.id if wb.run else None}, f"ckpt/{a.name}.pt.tmp")
os.replace(f"ckpt/{a.name}.pt.tmp", f"ckpt/{a.name}.pt")
# ONNX export for the Pi and for aa_exp_metrics.run_onnx (input 1x3x64x64 in [0,1] -> 1x3x64x64)
_G = G.cpu().eval(); _kw = dict(opset_version=17, input_names=["x"], output_names=["y"])
try:
    torch.onnx.export(_G, torch.rand(1, 3, 64, 64), f"ckpt/{a.name}.onnx.tmp", dynamo=False, **_kw)
except TypeError:                                   # torch 2.3 has no dynamo argument
    torch.onnx.export(_G, torch.rand(1, 3, 64, 64), f"ckpt/{a.name}.onnx.tmp", **_kw)
os.replace(f"ckpt/{a.name}.onnx.tmp", f"ckpt/{a.name}.onnx"); G.to(dev)
# final scores, including the overfitting check (distance to the teacher on stills it trained on vs held-out stills)
h = heldout(a.iters, final=True); r = {}
if "train/lpips_stills" in h: r["train"] = h["train/lpips_stills"]
if "test/lpips_stills" in h: r["test"] = h["test/lpips_stills"]
wb.summary({("final/" + k.split("/", 1)[1] if "/" in k else k): v for k, v in h.items()})
print("FINAL", a.name, a.arch, a.size, "params", nparams, "lpips", {k: round(float(v), 4) for k, v in r.items()}, flush=True)
wb.finish()
