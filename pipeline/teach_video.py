"""Run a teacher over real clips.  python teach_video.py <teacher> <split> [--every K] [--src other_teacher_output]
teachers:  turbo  (SD-Turbo img2img per frame, the first teacher)
           klein  (FLUX.2 klein 4B instruction edit per frame, fixed seed)
           wan    (Wan 2.1 1.3B video-to-video on the whole clip: temporally consistent by construction)
           kleinwan (klein per frame, then low-strength Wan v2v over the klein frames to remove flicker)
Output: data/video/<split>_<tag>.npy uint8 [N,T',128,128,3] and a few full-res clips for inspection."""
import argparse, os, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("teacher"); ap.add_argument("split"); ap.add_argument("--every", type=int, default=1)
ap.add_argument("--strength", type=float, default=0.65); ap.add_argument("--steps", type=int, default=30); ap.add_argument("--tag", default=None)
ap.add_argument("--n", type=int, default=0); ap.add_argument("--shard", default="0/1"); ap.add_argument("--offset", type=int, default=0); ap.add_argument("--outname", default=None)
a = ap.parse_args(); dev = "cuda:0"; tag = a.tag or a.teacher
STYLE = "a Vincent van Gogh oil painting, thick swirling impasto brush strokes, Starry Night style, vivid blue and yellow"
V = np.load(f"data/video/{a.split}.npy", mmap_mode="r")
N = a.n or len(V); si, sn = map(int, a.shard.split("/")); ids = [i for i in range(N) if i % sn == si]
def down(x, s=128):
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float()
    return F.interpolate(t, size=(s, s), mode="area").round().byte().permute(0, 2, 3, 1).numpy()
def up_pil(f, s): return Image.fromarray(f).resize((s, s), Image.BICUBIC)

if a.teacher == "turbo":
    from teacher import Teacher
    T = Teacher(strength=0.67, steps=6)
    def run(clip): return np.concatenate([T(clip[i:i + 16]) for i in range(0, len(clip), 16)])
if a.teacher in ("klein", "kleinwan"):
    from klein import Klein
    klein = Klein(dev); run = klein
if a.teacher in ("wan", "kleinwan"):
    from diffusers import WanVideoToVideoPipeline, AutoencoderKLWan, UniPCMultistepScheduler
    mid = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    vae = AutoencoderKLWan.from_pretrained(mid, subfolder="vae", torch_dtype=torch.float32)
    wp = WanVideoToVideoPipeline.from_pretrained(mid, vae=vae, torch_dtype=torch.bfloat16)
    wp.scheduler = UniPCMultistepScheduler.from_config(wp.scheduler.config, flow_shift=3.0); wp.to(dev); wp.set_progress_bar_config(disable=True)
    WPROMPT = "A video in the style of " + STYLE + ". Expressive painted portrait, visible brushwork on every surface, same person and motion."
    NEG = "photo, photorealistic, realistic, blurry, low quality, distorted face, deformed, extra limbs, text, watermark"
    def wan(clip, strength):
        vid = [up_pil(f, 480) for f in clip]
        o = wp(video=vid, prompt=WPROMPT, negative_prompt=NEG, height=480, width=480, num_inference_steps=a.steps, guidance_scale=5.0, strength=strength,
               generator=torch.Generator(dev).manual_seed(0), output_type="np").frames[0]
        return (np.clip(o, 0, 1) * 255).round().astype(np.uint8)
    if a.teacher == "wan": run = lambda clip: wan(clip, a.strength)
    else: run = lambda clip: wan(klein(clip), a.strength)

outs, t0 = [], time.time(); os.makedirs("out/full", exist_ok=True)
for j, i in enumerate(ids):
    clip = np.asarray(V[i]) if a.teacher in ("wan", "kleinwan") else np.asarray(V[i][a.offset::a.every])
    y = run(clip)
    if a.teacher in ("wan", "kleinwan"): y = y[:len(clip)][::a.every]
    if a.split == "test" and i < 6: np.save(f"out/full/{tag}_{i}.npy", down(y, 256))
    outs.append(down(y))
    print(tag, a.split, j + 1, len(ids), f"{time.time() - t0:.0f}s", y.shape, flush=True)
sfx = "" if sn == 1 else f".{si}"
np.save(f"data/video/{a.outname or a.split}_{tag}{sfx}.npy", np.stack(outs)); print("DONE", tag, f"{(time.time() - t0) / max(1, sum(len(o) for o in outs)):.2f} s/frame")
