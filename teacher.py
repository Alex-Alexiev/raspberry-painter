"""Teacher: SD-Turbo img2img with a fixed prompt and FIXED noise (so the mapping is as deterministic as possible)."""
import os, sys, time, numpy as np, torch
import torch.nn.functional as F
from diffusers import AutoPipelineForImage2Image

PROMPT = "an expressive oil painting in the style of Vincent van Gogh, thick swirling impasto brush strokes, Starry Night, vivid blue and yellow"
DEV = os.environ.get("DEV", "cuda:1")

class Teacher:
    def __init__(self, prompt=PROMPT, strength=0.5, steps=4, res=512, seed=0, mem_frac=None):
        if mem_frac: torch.cuda.set_per_process_memory_fraction(mem_frac, int(DEV[-1]))
        p = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16", safety_checker=None)
        p.set_progress_bar_config(disable=True)
        p.to(DEV)
        self.p, self.strength, self.steps, self.res, self.seed = p, strength, steps, res, seed
        self.emb = p.encode_prompt(prompt, DEV, 1, False)[0]
        p.text_encoder = None; torch.cuda.empty_cache()

    @torch.no_grad()
    def __call__(self, x):
        """x: uint8 [B,H,W,3] numpy -> uint8 [B,res,res,3]"""
        t = torch.from_numpy(x).to(DEV).permute(0, 3, 1, 2).half() / 127.5 - 1
        t = F.interpolate(t.float(), size=(self.res, self.res), mode="bicubic", align_corners=False).clamp(-1, 1).half()
        B = t.shape[0]
        g = torch.Generator(DEV).manual_seed(self.seed)
        # same noise for every image in the batch and every call
        lat_shape = (1, 4, self.res // 8, self.res // 8)
        noise = torch.randn(lat_shape, generator=g, device=DEV, dtype=torch.float16).repeat(B, 1, 1, 1)
        p = self.p
        lat = p.vae.encode(t).latent_dist.mean * p.vae.config.scaling_factor
        p.scheduler.set_timesteps(self.steps, device=DEV)
        n = max(1, int(round(self.steps * self.strength)))
        ts = p.scheduler.timesteps[-n:]
        p.scheduler._step_index = None; p.scheduler._begin_index = None
        lat = p.scheduler.add_noise(lat, noise, ts[:1])
        p.scheduler.set_begin_index(self.steps - n) if hasattr(p.scheduler, "set_begin_index") else None
        emb = self.emb.repeat(B, 1, 1)
        for tt in ts:
            li = p.scheduler.scale_model_input(lat, tt)
            eps = p.unet(li, tt, encoder_hidden_states=emb).sample
            lat = p.scheduler.step(eps, tt, lat, generator=g).prev_sample
        img = p.vae.decode(lat / p.vae.config.scaling_factor).sample
        return ((img.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()

if __name__ == "__main__":
    from PIL import Image
    faces = np.load("data/faces.npy", mmap_mode="r"); people = np.load("data/people.npy", mmap_mode="r")
    x = np.concatenate([faces[:4], people[[3, 10, 20, 31]]])
    rows = [np.concatenate(list(x), 1)]
    for s, st in [(0.6, 5), (0.67, 6), (0.75, 4)]:
        T = Teacher(strength=s, steps=st, mem_frac=None)
        t0 = time.time(); y = np.concatenate([T(x[:4]), T(x[4:])]); dt = time.time() - t0
        print(s, st, "sec/img", dt / 8, "peak MB", torch.cuda.max_memory_allocated(int(DEV[-1])) / 2**20, flush=True)
        y256 = np.stack([np.asarray(Image.fromarray(i).resize((256, 256), Image.LANCZOS)) for i in y])
        y64 = np.stack([np.asarray(Image.fromarray(i).resize((64, 64), Image.BOX).resize((256, 256), Image.NEAREST)) for i in y])
        rows += [np.concatenate(list(y256), 1), np.concatenate(list(y64), 1)]
        del T; torch.cuda.empty_cache()
    Image.fromarray(np.concatenate(rows, 0)).save("out/teacher_test.jpg", quality=88)
