"""FLUX.2 klein 4B instruction-edit teacher (fixed prompt, fixed seed)."""
import numpy as np, torch
from PIL import Image
STYLE = "a Vincent van Gogh oil painting, thick swirling impasto brush strokes, Starry Night style, vivid blue and yellow"
PROMPT = "Repaint this photo as " + STYLE + ". Keep the same people, faces, expressions, poses, clothing and composition."
import os, json
if os.environ.get("PROMPT_FILE"): PROMPT = json.load(open(os.environ["PROMPT_FILE"]))["prompt"]
class Klein:
    def __init__(s, dev="cuda:0", prompt=PROMPT, res=512):
        from diffusers import Flux2KleinPipeline
        s.p = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to(dev); s.p.set_progress_bar_config(disable=True)
        s.dev, s.res = dev, res; print('KLEIN PROMPT:', prompt, flush=True)
        with torch.no_grad(): s.emb = s.p.encode_prompt(prompt, device=dev)[0]
    @torch.no_grad()
    def __call__(s, frames):
        """uint8 [N,H,W,3] -> uint8 [N,res,res,3]"""
        out = []
        for f in frames:
            im = s.p(image=Image.fromarray(f).resize((s.res, s.res), Image.BICUBIC), prompt_embeds=s.emb, height=s.res, width=s.res,
                     num_inference_steps=4, guidance_scale=1.0, generator=torch.Generator(s.dev).manual_seed(0)).images[0]
            out.append(np.asarray(im))
        return np.stack(out)
