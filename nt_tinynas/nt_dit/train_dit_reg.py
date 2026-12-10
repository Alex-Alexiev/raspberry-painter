"""Ablation of train_dit.py: the same DiT-S, data, optimiser, schedule, EMA, batch size and evaluation, but trained as a
plain one-step regressor instead of a rectified-flow diffusion model. The noise input is zero and the timestep fixed at
1.0, so the network maps camera frame -> stylised frame in one forward pass. Isolates the diffusion objective from the
transformer architecture.
  --objective mse      MSE on the image (rectified flow is also an MSE objective)
  --objective l1lpips  L1 + LPIPS-VGG on the image (the CNN students' perceptual loss, without GAN / flow terms)
Data: exactly train_klein.py's 64 px pairs (video frames every 4th + stills), inputs = camera frame, targets = teacher.
Convention (matches nt_dit_bench.py): x_t = (1-t) x0 + t z, t=1 noise -> t=0 image, model predicts v = z - x0.
  python nt_tinynas/nt_dit/train_dit.py --size s --tag klein --iters 60000 --name dit_s_klein
Resumable from <OUT>/<name>.part.pt."""
import argparse, copy, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.getcwd())
import numpy as np, torch, torch.nn.functional as F, lpips
from nt_dit import DiT

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="dit_s_klein_reg"); ap.add_argument("--size", default="s"); ap.add_argument("--tag", default="klein")
ap.add_argument("--iters", type=int, default=60000); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--warmup", type=int, default=2000); ap.add_argument("--ema", type=float, default=0.9995); ap.add_argument("--every", type=int, default=4)
ap.add_argument("--eval_steps", default="1"); ap.add_argument("--log_every", type=int, default=500); ap.add_argument("--save_every", type=int, default=5000)
ap.add_argument("--dev", default="cuda:0"); ap.add_argument("--eval_only", type=int, default=0)
ap.add_argument("--objective", default="mse", choices=["mse", "l1lpips"])
ap.add_argument("--big", type=int, default=0)   # 1: add the 24k big.npz stills with teacher targets (data/big_<tag> or nt_tinynas/data/big_<tag>)
a = ap.parse_args(); dev = a.dev; torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
OUT = os.path.join(os.getcwd(), "nt_tinynas", "runs", "nt_dit"); os.makedirs(OUT, exist_ok=True)


def to64(x):      # as train_klein.py
    s = x.shape; t = torch.from_numpy(np.ascontiguousarray(x)).to(dev).view(-1, *s[-3:]).permute(0, 3, 1, 2).float()
    return F.interpolate(t, size=(64, 64), mode="area").round().byte().view(*s[:-3], 3, 64, 64)


G = DiT(a.size).to(dev); E = copy.deepcopy(G).eval().requires_grad_(False)
print(a.name, f"DiT-{a.size.upper()} params {sum(p.numel() for p in G.parameters()) / 1e6:.1f} M", flush=True)
part = os.path.join(OUT, f"{a.name}.part.pt"); final = os.path.join(OUT, f"{a.name}.pt")

if not a.eval_only:
    V = np.load("data/video/train.npy", mmap_mode="r"); N, T = V.shape[:2]
    X = torch.cat([to64(np.asarray(V[i:i + 8])) for i in range(0, N, 8)])
    sh = [np.load(f, mmap_mode="r") for f in sorted(glob.glob(f"data/video/train_{a.tag}.*.npy"))]; ns = len(sh)
    Y = torch.cat([to64(np.asarray(sh[i % ns][i // ns]))[None] for i in range(N)]); TP = Y.shape[1]
    tj = torch.arange(min(TP, (T - 2) // a.every + 1))
    PX, PY = X[:, tj * a.every].flatten(0, 1), Y[:, tj].flatten(0, 1); del X, Y
    ds = [np.load(f) for f in sorted(glob.glob(f"data/train_{a.tag}.*.npz"))]
    if a.big:
        bf = sorted(glob.glob(f"data/big_{a.tag}.*.npz")) or sorted(glob.glob(f"nt_tinynas/data/big_{a.tag}.*.npz"))
        assert len(bf) == 8, bf; ds = ds + [np.load(f) for f in bf]
    XS = torch.cat([to64(d["x"]) for d in ds]); YS = torch.cat([to64(d["y"]) for d in ds])
    AX, AY = torch.cat([PX, XS]), torch.cat([PY, YS]); del PX, PY, XS, YS
    print(f"pairs {len(AX)} (video + stills)", flush=True)

    opt = torch.optim.AdamW(G.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    if a.objective == "l1lpips":
        lp_train = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / a.warmup))
    start = 0
    if os.path.exists(part):
        c = torch.load(part, map_location=dev); G.load_state_dict(c["G"]); E.load_state_dict(c["E"]); opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"]); start = c["it"]; print("resumed at", start, flush=True)
    acc, t0 = 0.0, time.time()
    for it in range(start, a.iters):
        i = torch.randint(0, len(AX), (a.bs,), device=dev)
        cam = AX[i].float() / 127.5 - 1; x0 = AY[i].float() / 127.5 - 1
        flip = torch.rand(a.bs, device=dev) < 0.5; cam = torch.where(flip[:, None, None, None], cam.flip(3), cam); x0 = torch.where(flip[:, None, None, None], x0.flip(3), x0)
        t = torch.ones(a.bs, device=dev); xt = torch.zeros_like(x0)      # regression: no noise, fixed timestep
        with torch.autocast("cuda", torch.bfloat16):
            pred = G(xt, cam, t)
        pred = pred.float()
        if a.objective == "mse":
            loss = F.mse_loss(pred, x0)
        else:                                                           # L1 + LPIPS on images in [0, 1]
            p01, y01 = ((pred + 1) / 2).clamp(0, 1), (x0 + 1) / 2
            loss = F.l1_loss(p01, y01) + lp_train(p01, y01, normalize=True).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for pe, pg in zip(E.parameters(), G.parameters()):
                pe.lerp_(pg, 1 - a.ema)
        acc += loss.item()
        if (it + 1) % a.log_every == 0:
            print(f"it {it + 1} {(time.time() - t0) / a.log_every:.3f}s/it loss {acc / a.log_every:.4f}", flush=True); acc, t0 = 0.0, time.time()
        if (it + 1) % a.save_every == 0 and it + 1 < a.iters:
            torch.save(dict(G=G.state_dict(), E=E.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it + 1), part + ".tmp"); os.replace(part + ".tmp", part)
    torch.save(dict(sd=E.state_dict(), size=a.size, tag=a.tag, args=vars(a)), final)
    if os.path.exists(part):
        os.remove(part)
    print("NT_DIT_REG_TRAIN_DONE", final, flush=True)
    del AX, AY

# ---------------- eval (EMA weights), same frames / preprocessing as eval_multi.py and aa_exp_metrics.run_onnx
from aa_exp_metrics import area, load_heldout, metrics
E.load_state_dict(torch.load(final, map_location=dev)["sd"]); E.eval()
lv = lpips.LPIPS(net="vgg", verbose=False).to(dev); la = lpips.LPIPS(net="alex", verbose=False).to(dev)
H = load_heldout(a.tag, "data", dev)
z0 = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(0)).to(dev)   # one fixed noise for every frame (no seed flicker)


@torch.no_grad()
def sample(cam01, steps):                 # one forward pass; `steps` is ignored (kept for the eval loop below)
    cam = cam01 * 2 - 1
    out = E(torch.zeros_like(cam), cam, torch.ones(len(cam), device=dev))
    return ((out + 1) / 2).clamp(0, 1)


res = {}
for st in map(int, a.eval_steps.split(",")):
    xs = F.interpolate(area(H["xs"], 128, dev), size=(64, 64), mode="area")
    o_s = torch.cat([sample(xs[i:i + 80], st) for i in range(0, len(xs), 80)])
    o_v = torch.stack([sample(F.interpolate(area(cl, 128, dev), size=(64, 64), mode="area"), st) for cl in H["xv"]])
    res[f"steps{st}"] = metrics(o_s, o_v, H, lv, la)
    print(f"steps {st}:", {k: round(v, 4) for k, v in res[f'steps{st}'].items()}, flush=True)
    if st == 1:
        import torchvision.utils as vu
        vu.save_image(torch.cat([xs[:8], o_s[:8], H["ys"][:8]]), os.path.join(OUT, f"{a.name}_samples.png"), nrow=8)
json.dump(res, open(os.path.join(OUT, f"{a.name}_eval.json"), "w"), indent=1)
E.cpu().float()
ex = (torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64), torch.tensor([0.5])); kw = dict(input_names=["xt", "cam", "t"], output_names=["v"], opset_version=17)
try:
    torch.onnx.export(E, ex, os.path.join(OUT, f"{a.name}_step.onnx"), dynamo=False, **kw)
except TypeError:                           # torch 2.3 has no dynamo argument
    torch.onnx.export(E, ex, os.path.join(OUT, f"{a.name}_step.onnx"), **kw)
print("NT_DIT_REG_DONE", flush=True)
