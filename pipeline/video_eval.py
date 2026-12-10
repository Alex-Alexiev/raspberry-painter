"""Evaluate teachers and students on held-out REAL clips at 64x64: flow-warped temporal error + change from input. Makes GIFs."""
import numpy as np, torch, torch.nn.functional as F, json, os, sys, lpips
from PIL import Image
from models import from_ckpt
from flow import warp
import wb
dev = os.environ.get("DEV", "cuda:0"); TAG = os.environ.get("TAG", "klein"); SFX = os.environ.get("SFXOVR") or ("" if TAG == "klein" else "_" + TAG)
V = np.load("data/video/test.npy"); N, T = V.shape[:2]
def to64(x):
    s = x.shape; t = torch.from_numpy(np.ascontiguousarray(x)).to(dev).view(-1, *s[-3:]).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(t, size=(64, 64), mode="area").view(*s[:-3], 3, 64, 64)
X = to64(V); fl = np.load("data/video/test_flow.npz"); FL = torch.from_numpy(fl["flow"]).to(dev).float(); MK = torch.from_numpy(fl["mask"]).to(dev).float()
lp = lpips.LPIPS(net="vgg", verbose=False).to(dev)
def temporal(o):      # o [N,T,3,64,64]; mean |o_t - warp(o_t+1)| over valid pixels, 0-255
    e = 0; n = 0
    for i in range(len(o)):
        d = ((o[i, :-1] - warp(o[i, 1:], FL[i])).abs() * MK[i]); e += d.sum().item(); n += MK[i].sum().item() * 3
    return e / n * 255
def contrast(o): return (((o[..., 1:, :] - o[..., :-1, :]).abs().mean() + (o[..., :, 1:] - o[..., :, :-1]).abs().mean()) / 2 * 255).item()
res, outs = {}, {}
def score(name, o, ref=None):
    with torch.no_grad():
        r = dict(temporal_error=temporal(o), change_from_input=(o - X[:len(o)]).abs().mean().item() * 255, local_contrast=contrast(o))
        if ref is not None: r["lpips_to_teacher"] = float(np.mean([lp(o[i], ref[i], normalize=True).mean().item() for i in range(N)]))
    res[name] = r; outs[name] = o; print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
score("input", X)
teachers = [t for t in (["turbo", "klein", "wan60", "wan80", "kleinwan40"] if TAG == "klein" else [TAG]) if os.path.exists(f"data/video/test_{t}.npy")]
for t in teachers: score("teacher_" + t, to64(np.load(f"data/video/test_{t}.npy")))
if "teacher_klein" in outs: score("teacher_klein_first6", outs["teacher_klein"][:6])
for arg in sys.argv[1:]:          # name[:teacher]  -> student checkpoints
    name, _, tch = arg.partition(":")
    if not os.path.exists(f"ckpt/{name}.pt"): continue
    c = torch.load(f"ckpt/{name}.pt", map_location=dev); m = from_ckpt(c).to(dev).eval()
    with torch.no_grad(): o = torch.stack([m(X[i]) for i in range(N)])
    score(name, o, outs.get("teacher_" + tch))
json.dump(res, open(f"out/video_metrics{SFX}.json", "w"), indent=1)
def big(a, s): return np.repeat(np.repeat(a, s, 0), s, 1)
def u8(o): return (o.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
def gif(path, cols, clips, s=4):
    fr = []
    for k in clips:
        cc = [u8(outs[c][k]) for c in cols]
        for f in range(T): fr.append(Image.fromarray(np.concatenate([np.pad(big(c[f], s), ((3, 3), (3, 3), (0, 0))) for c in cc], 1)))
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=80, loop=0); print("gif", path, cols)
clips = [0, 1, 2, 3, 10, 11]
gif(f"out/video_teachers{SFX}.gif", ["input"] + ["teacher_" + t for t in teachers], clips[:4], 3)
st = [k for k in outs if not k.startswith("teacher_") and k != "input"]
if st:
    best = [a.partition(":")[2] for a in sys.argv[1:] if a.partition(":")[2]]
    gif(f"out/video_students{SFX}.gif", ["input"] + sorted(set("teacher_" + b for b in best)) + st, clips, 3)
# stills: input / klein teacher / students on held-out images
if os.path.exists(f"data/test_{TAG}.npz"):
    d = np.load(f"data/test_{TAG}.npz"); XS, YS = to64(d["x"]), to64(d["y"]); rows = [("input", XS), ("teacher_" + TAG, YS)]; sres = {}
    for arg in sys.argv[1:]:
        name = arg.partition(":")[0]
        if not os.path.exists(f"ckpt/{name}.pt"): continue
        c = torch.load(f"ckpt/{name}.pt", map_location=dev); m = from_ckpt(c).to(dev).eval()
        with torch.no_grad(): o = torch.cat([m(XS[i:i + 40]) for i in range(0, len(XS), 40)]); sres[name] = dict(lpips_to_klein=lp(o, YS, normalize=True).mean().item(), l1_to_klein=(o - YS).abs().mean().item() * 255)
        rows.append((name, o)); print("stills", name, sres[name], flush=True)
    sel = [0, 3, 7, 12, 21, 100, 104, 111, 125, 140]
    Image.fromarray(np.concatenate([np.concatenate([np.pad(big(u8(o[sel])[i], 3), ((2, 2), (2, 2), (0, 0))) for i in range(len(sel))], 1) for _, o in rows], 0)).save(f"out/klein_stills{SFX}.png")
    json.dump(dict(rows=[r for r, _ in rows], metrics=sres), open(f"out/klein_stills{SFX}.json", "w"), indent=1)
np.savez_compressed(f"out/video_outputs{SFX}.npz", **{k: u8(v.view(-1, 3, 64, 64)) for k, v in outs.items()})
# Weights & Biases: one eval run per prompt (table, stills grid, videos), and video/stills scores added to each student's training run
ids = {}
for arg in sys.argv[1:]:
    name = arg.partition(":")[0]
    if os.path.exists(f"ckpt/{name}.pt"): ids[name] = torch.load(f"ckpt/{name}.pt", map_location="cpu").get("wandb_id")
if wb.wandb is not None and os.environ.get("WANDB_MODE") != "disabled":
    st_scores = globals().get("sres", {}); cap = "rows: " + " / ".join(r for r, _ in globals()["rows"]) if "rows" in globals() else None
    if wb.init(name=f"eval_{TAG}", group=TAG, job_type="eval", config={"tag": TAG, "students": list(ids)}):
        cols = ["model", "lpips_to_teacher_video", "temporal_error", "change_from_input", "local_contrast", "lpips_to_teacher_stills", "l1_to_teacher_stills"]
        trows = [[k, v.get("lpips_to_teacher"), v["temporal_error"], v["change_from_input"], v["local_contrast"], st_scores.get(k, {}).get("lpips_to_klein"), st_scores.get(k, {}).get("l1_to_klein")] for k, v in res.items()]
        d = {"metrics": wb.wandb.Table(columns=cols, data=trows)}
        if os.path.exists(f"out/klein_stills{SFX}.png"): d["stills_grid"] = wb.image(np.array(Image.open(f"out/klein_stills{SFX}.png")), cap)
        for p in (f"out/video_students{SFX}.gif", f"out/video_teachers{SFX}.gif"):
            if os.path.exists(p): d[os.path.basename(p).split(".")[0]] = wb.wandb.Video(p, format="gif")
        wb.log(d); wb.summary({f"{k}/{m}": x for k, v in res.items() for m, x in v.items()}); wb.finish()
    for name, rid in ids.items():
        if not rid or name not in res: continue
        if wb.init(id=rid, resume="must"):
            wb.summary({**{f"eval/{m}": x for m, x in res[name].items()}, **{f"eval/stills_{m}": x for m, x in st_scores.get(name, {}).items()}}); wb.finish()
