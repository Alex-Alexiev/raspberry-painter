"""Try candidate klein prompts before committing to full teacher generation + training.
For each prompt variant: klein on 12 held-out stills and 4 held-out clips (25 frames each), then teacher flicker on the clips.
Writes out/ptest/<name>.npz (stills 256 px, clip frames 128 px) and out/ptest/metrics.json.   python prompt_test.py"""
import os, json, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import Flux2KleinPipeline
from flow import warp
dev = "cuda:0"; OUT = os.environ.get("PTEST_OUT", "out/ptest"); os.makedirs(OUT, exist_ok=True)
VARS = os.environ.get("PTEST_VARIANTS", "raw,keep").split(",")
KEEP = "Repaint this photo as {}. Keep the same people, faces, expressions, poses, clothing and composition."
P = {   # tag: (label, raw prompt exactly as proposed, style phrase for the KEEP template)
 "cyber":  ("Anime cyberpunk", "an anime-style cyberpunk scene at dusk, with neon magenta and cyan signs, dark city towers, a blue sky and cel-shaded characters",
            "an anime-style cyberpunk scene at dusk, with neon magenta and cyan signs, dark city towers, a blue sky and cel-shaded characters"),
 "popart": ("Pop art comic", "Pop art comic: a 1960s pop-art comic panel, thick black outlines, flat primary colours (red, yellow, blue), halftone dots, bold shadows.",
            "a 1960s pop-art comic panel, thick black outlines, flat primary colours (red, yellow, blue), halftone dots, bold shadows"),
 "warhol": ("Warhol screen print", "Andy Warhol-style screen print: a four-colour silkscreen portrait, flat saturated colours, high-contrast face, slight misregistration.",
            "an Andy Warhol-style four-colour silkscreen portrait, flat saturated colours, high-contrast face, slight misregistration"),
 "paper":  ("Layered paper world", "Layered paper world: a handcrafted paper-cut scene, people and surroundings built from overlapping coloured paper shapes, bold silhouettes, deep navy shadows, coral and turquoise palette, simple facial features, strong separation between foreground and background.",
            "a handcrafted paper-cut scene, people and surroundings built from overlapping coloured paper shapes, bold silhouettes, deep navy shadows, coral and turquoise palette, simple facial features, strong separation between foreground and background"),
 "wood":   ("Japanese woodblock", "a Japanese woodblock print of the scene, bold dark contours, flat indigo, cream and vermilion colours, broad graphic shadows, simplified faces, minimal texture, preserve the original poses and composition.",
            "a Japanese woodblock print of the scene, bold dark contours, flat indigo, cream and vermilion colours, broad graphic shadows, simplified faces, minimal texture"),
}
if os.environ.get("PTEST_PROMPTS"): P = {k: tuple(v) for k, v in json.load(open(os.environ["PTEST_PROMPTS"])).items()}
SEL = [0, 3, 7, 12, 21, 40, 100, 104, 111, 125, 140, 150]; CLIPS = [0, 1, 2, 3]; T = 25
XS = np.load("data/test_field.npz")["x"][SEL]                      # held-out stills, 128 px (same input size the teacher sees in training)
V = np.load("data/video/test.npy", mmap_mode="r"); XV = np.stack([np.asarray(V[c, :T]) for c in CLIPS])   # [4,25,256,256,3]
fl = np.load("data/video/test_flow.npz"); FL = torch.from_numpy(fl["flow"][CLIPS, :T - 1]).float().to(dev); MK = torch.from_numpy(fl["mask"][CLIPS, :T - 1]).float().to(dev)
if os.environ.get("PTEST_SCENES"):   # aa_: alternative inputs, e.g. data/aa_scenes.npz from aa_pick_scenes.py (x, clips, flow, mask)
    sc = np.load(os.environ["PTEST_SCENES"]); XS, XV = sc["x"], sc["clips"][:, :T]; CLIPS = list(range(len(XV)))
    FL = torch.from_numpy(sc["flow"][:, :T - 1]).float().to(dev); MK = torch.from_numpy(sc["mask"][:, :T - 1]).float().to(dev)
def to64(x):
    s = x.shape; t = torch.from_numpy(np.ascontiguousarray(x)).to(dev).view(-1, *s[-3:]).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(t, size=(64, 64), mode="area").view(*s[:-3], 3, 64, 64)
def down(y, s): return F.interpolate(torch.from_numpy(y).permute(0, 3, 1, 2).float(), size=(s, s), mode="area").round().byte().permute(0, 2, 3, 1).numpy()
def temporal(o):
    e = n = 0
    for i in range(len(o)): d = (o[i, :-1] - warp(o[i, 1:], FL[i])).abs() * MK[i]; e += d.sum().item(); n += MK[i].sum().item() * 3
    return e / n * 255
def contrast(o): return (((o[..., 1:, :] - o[..., :-1, :]).abs().mean() + (o[..., :, 1:] - o[..., :, :-1]).abs().mean()) / 2 * 255).item()
def metrics(v, s):   # v: clip frames [4,T,H,W,3], s: stills
    o, x, os_, xs = to64(v), to64(XV), to64(s), to64(XS)
    return dict(temporal_error=temporal(o), change_from_input=(os_ - xs).abs().mean().item() * 255, local_contrast_64=contrast(os_),
                colourfulness=float(np.mean(np.std(os_.permute(0, 2, 3, 1).cpu().numpy() * 255, -1))))
pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to(dev); pipe.set_progress_bar_config(disable=True)
@torch.no_grad()
def run(emb, frames):
    return np.stack([np.asarray(pipe(image=Image.fromarray(f).resize((512, 512), Image.BICUBIC), prompt_embeds=emb, height=512, width=512, num_inference_steps=4,
                                     guidance_scale=1.0, generator=torch.Generator(dev).manual_seed(0)).images[0]) for f in frames])
res = json.load(open(f"{OUT}/metrics.json")) if os.path.exists(f"{OUT}/metrics.json") else {}
with torch.no_grad():
    res["input"] = dict(temporal_error=temporal(to64(XV)), change_from_input=0.0, local_contrast_64=contrast(to64(XS)),
                        colourfulness=float(np.mean(np.std(to64(XS).permute(0, 2, 3, 1).cpu().numpy() * 255, -1))))
    for base in [b for b in ("field", "cartoon", "lego", "cyber") if os.path.exists(f"data/video/test_{b}.npy") and not os.environ.get("PTEST_SCENES")]:        # existing teachers on the same clips/stills, for calibration
        tv = np.load(f"data/video/test_{base}.npy", mmap_mode="r"); ts = np.load(f"data/test_{base}.npz")["y"][SEL]
        res["ref_" + base] = metrics(np.stack([np.asarray(tv[c, :T]) for c in CLIPS]), ts); print("ref", base, res["ref_" + base], flush=True)
for tag, (label, raw, style) in P.items():
    for var, prompt in [(v, raw if v == "raw" else KEEP.format(style)) for v in VARS]:
        name = f"{tag}_{var}"
        if os.path.exists(f"{OUT}/{name}.npz"): continue
        t0 = time.time()
        with torch.no_grad(): emb = pipe.encode_prompt(prompt, device=dev)[0]
        s = run(emb, XS); v = np.stack([run(emb, XV[i]) for i in range(len(CLIPS))])
        s256 = down(s, 256); v128 = np.stack([down(c, 128) for c in v])
        np.savez(f"{OUT}/{name}.npz", stills=s256, clips=v128, stills_in=XS, clips_in=np.stack([down(c, 128) for c in XV]))
        with torch.no_grad(): res[name] = dict(label=label, variant=var, prompt=prompt, **metrics(v128, s256), sec_per_frame=(time.time() - t0) / (len(XS) + len(CLIPS) * T))
        print(name, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in res[name].items() if k != "prompt"}, flush=True)
        json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1)
print("PTEST_DONE")
