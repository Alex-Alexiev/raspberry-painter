"""Shared pieces of the prompt lab: the klein teacher (lazy, on the GPU) and the distilled students (ONNX, CPU). No GUI code.

Memory: klein loads only on first use, from disk straight onto the GPU (never held in system RAM). The text encoder and the
image model take turns on the 12 GB GPU, so a NEW prompt takes about 30 s; repeats are fast.
"""
import gc, glob, json, os, re, shutil, time, threading
import numpy as np, onnxruntime as ort
from PIL import Image

DEV = os.environ.get("KLEIN_GPU", "cuda:0")          # torch cuda:0 is the RTX 4070 on this machine
REPO = "black-forest-labs/FLUX.2-klein-4B"
RES, STEPS, SEED = 512, 4, 0
KEEP = "Keep the same people, faces, expressions, poses, clothing and composition."
DEFAULT_STYLE = "a Vincent van Gogh oil painting, thick swirling impasto brush strokes, Starry Night style, vivid blue and yellow"
EXAMPLES = [
    DEFAULT_STYLE,
    "a LEGO scene where the people look like LEGO minifigures and everything else looks like it is built out of LEGO bricks",
    "a Japanese ukiyo-e woodblock print with bold outlines and flat colours",
    "a bold pop-art comic panel with halftone dots and thick black outlines",
    "a stained glass window with thick black lead lines and glowing saturated colours",
    "an 8-bit pixel art video game character with a limited bright palette",
    "a neon cyberpunk illustration with glowing magenta and cyan rim light",
    "a watercolour painting with soft washes and visible paper texture",
]
HERE = os.path.dirname(os.path.abspath(__file__))
CHOSEN = os.path.join(HERE, "chosen_prompt.json")
lock = threading.Lock()
pipe, TCLS, emb_cache = None, None, {}


def _index():
    from huggingface_hub import hf_hub_download
    return json.load(open(hf_hub_download(REPO, "model_index.json")))


def _load_transformer():
    global TCLS
    import torch
    if TCLS is None:
        import diffusers
        TCLS = getattr(diffusers, _index()["transformer"][1])
    pipe.transformer = TCLS.from_pretrained(REPO, subfolder="transformer", torch_dtype=torch.bfloat16, device_map=DEV, low_cpu_mem_usage=True)


def _free(name):
    import torch
    setattr(pipe, name, None); gc.collect(); torch.cuda.empty_cache()


def _ensure_klein():
    global pipe
    if pipe is None:
        import torch
        from diffusers import Flux2KleinPipeline
        print("Loading FLUX.2 klein 4B image model onto", DEV, "...", flush=True)
        pipe = Flux2KleinPipeline.from_pretrained(REPO, text_encoder=None, transformer=None, torch_dtype=torch.bfloat16)
        pipe.set_progress_bar_config(disable=True); pipe.vae.to(DEV); _load_transformer()


def build_prompt(style, raw):
    return style.strip() if raw else f"Repaint this photo as {style.strip().rstrip('.')}. {KEEP}"


def _embed(prompt):
    import torch
    if prompt not in emb_cache:      # swap: image model off the GPU, text encoder on, encode, swap back
        import transformers
        _free("transformer")
        cls = getattr(transformers, _index()["text_encoder"][1])
        pipe.text_encoder = cls.from_pretrained(REPO, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map={"": DEV}, low_cpu_mem_usage=True)
        with torch.no_grad():
            emb_cache[prompt] = pipe.encode_prompt(prompt, device=DEV)[0].cpu()
        _free("text_encoder"); _load_transformer()
    return emb_cache[prompt].to(DEV)


def klein(photo, style, raw=False):
    """photo: PIL image. Returns (512 px PIL output, seconds, note, full prompt). Blocks; call from a worker thread."""
    import torch
    prompt = build_prompt(style, raw); src = square(photo); t0 = time.time()
    with lock, torch.no_grad():
        first = pipe is None; _ensure_klein(); new = prompt not in emb_cache
        out = pipe(image=src, prompt_embeds=_embed(prompt), height=RES, width=RES, num_inference_steps=STEPS, guidance_scale=1.0,
                   generator=torch.Generator(DEV).manual_seed(SEED)).images[0]
    note = "includes loading the model" if first else "includes encoding the new prompt" if new else ""
    return out, time.time() - t0, note, prompt


def save_chosen(style, raw):
    """Writes chosen_prompt.json (read by the training pipeline). Any previous one is first copied into prompts/."""
    d = dict(style=style.strip(), raw=bool(raw), prompt=build_prompt(style, raw), res=RES, steps=STEPS, seed=SEED, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    if os.path.exists(CHOSEN):
        os.makedirs(os.path.join(HERE, "prompts"), exist_ok=True)
        shutil.copy2(CHOSEN, os.path.join(HERE, "prompts", time.strftime("chosen_before_%Y%m%d_%H%M%S.json")))
    json.dump(d, open(CHOSEN, "w"), indent=1)
    return d


# ---------------------------------------------------------------- distilled students (ONNX, CPU)
_SZ = {"s": "S", "m": "M", "l": "L", "xl": "XL", "xxl": "XXL", "b": "B"}
_STYLE = {"klein": "Van Gogh", "lego": "LEGO", "cartoon": "Cartoon", "field": "Field background"}
_ARCH = {"unet": "U-Net", "deep": "deep U-Net", "attn": "U-Net + attention", "vit": "ViT"}
_sess = {}


def find_students():
    return {os.path.basename(p)[:-5]: p for p in sorted(glob.glob(os.path.join(HERE, "ckpt", "*.onnx")))}


_STYLE_NAMES = {"vangogh": "Van Gogh", "klein": "Van Gogh", "rhead": "Raspberry heads", "neon": "Neon outlines",
                "smiski_keep": "Smiski (in the scene)", "smiski_dark": "Smiski (glowing)", "field": "Field and blue sky",
                "popart": "Pop art", "lego": "LEGO"}


def student_note(name):
    m = re.match(r"^([a-z0-9_]+?)_tinynas_(s|m|l)$", name)      # TinyNAS U-Net students, e.g. noir_tinynas_l
    if m:
        cfg = json.loads((_session(name).get_modelmeta().custom_metadata_map or {}).get("tinynas_cfg", "{}"))
        return (f"{_STYLE_NAMES.get(m.group(1), m.group(1).replace('_', ' ').capitalize())} · TinyNAS U-Net {m.group(2).upper()} · "
                f"width {cfg.get('width')}, {cfg.get('depth')} blocks, {cfg.get('kernel')}×{cfg.get('kernel')} kernels · {cfg.get('res')} px input")
    if name.startswith("tinynas_w"):      # older Van Gogh TinyNAS supernet exports, e.g. tinynas_w32_d3_k5_r96
        c = {t[0]: t[1:] for t in name[len("tinynas_"):].split("_")}
        return f"Van Gogh · TinyNAS supernet · width {c.get('w')}, {c.get('d')} blocks, {c.get('k')}×{c.get('k')} kernels · {c.get('r')} px input"
    p = name.split("_"); arch = next((_ARCH[x] for x in p if x in _ARCH), "U-Net"); size = next((_SZ[x] for x in p[1:] if x in _SZ), "")
    return f"{_STYLE.get(p[0], _STYLE_NAMES.get(p[0], p[0].capitalize()))} · {arch} {size}" + (" · 2× data" if "more" in p else " · all data" if "big" in p else " · early preview" if "early" in p else "")


def _session(name):
    if name not in _sess:
        so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("STUDENT_THREADS", 2)); so.inter_op_num_threads = 1
        _sess[name] = ort.InferenceSession(find_students()[name], so, providers=["CPUExecutionProvider"])
    return _sess[name]


def student_res(name):
    """Input resolution the student expects: 'input_res' metadata (TinyNAS exports: 64, 96 or 128), else the model's
    fixed input size, else 64. All the older students give 64."""
    s = _session(name); meta = s.get_modelmeta().custom_metadata_map or {}; d = s.get_inputs()[0].shape[-1]
    return int(meta["input_res"]) if "input_res" in meta else d if isinstance(d, int) else 64


def student_run(name, img64):
    """img64: uint8 [R,R,3] at student_res(name) (64 for the older students) -> (float [64,64,3] in 0..1, milliseconds)"""
    s = _session(name)
    x = (img64.astype(np.float32) / 255).transpose(2, 0, 1)[None]; t = time.perf_counter()
    y = s.run(None, {s.get_inputs()[0].name: x})[0][0].transpose(1, 2, 0)
    return y, (time.perf_counter() - t) * 1e3


def square(img, res=RES):
    img = img.convert("RGB"); w, h = img.size; s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((res, res), Image.LANCZOS)


def to64(img):
    return np.asarray(square(img, 256).resize((64, 64), Image.BOX))


def led(img, size=512):
    return img.resize((64, 64), Image.BOX).resize((size, size), Image.NEAREST)


DEPTHS = {"8-bit colour (256 colours, 3-3-2)": (3, 3, 2), "16-bit colour (5-6-5)": (5, 6, 5), "24-bit colour (full)": (8, 8, 8)}


def levels(a, depth=(3, 3, 2)):
    """uint8 [..,3] -> integer level per channel (0 .. 2**bits-1)."""
    a = np.asarray(a).astype(np.float32)
    return np.stack([np.round(a[..., c] / 255 * (2 ** b - 1)) for c, b in enumerate(depth)], -1).astype(np.uint16)


def quantise(a, depth=(3, 3, 2)):
    """uint8 [..,3] -> the same picture with colours reduced to `depth` bits per channel, expanded back to 0..255."""
    lv = levels(a, depth)
    return np.stack([np.round(lv[..., c] / (2 ** b - 1) * 255) for c, b in enumerate(depth)], -1).astype(np.uint8)


FRAMES = os.path.join(HERE, "frames")


def save_frame(a, depth=(3, 3, 2), tag="frame"):
    """Saves one 64x64 frame for the LED matrix, colours already reduced to `depth`. Files (same stem, in frames/):
      .png     64x64 PNG (lossless), e.g. for rpi-rgb-led-matrix's led-image-viewer
      .rgb     raw RGB888: 12,288 bytes, rows top to bottom, pixels left to right, bytes R,G,B
      .rgb332  (8-bit setting) 4,096 bytes, one byte per pixel RRRGGGBB
      .rgb565  (16-bit setting) 8,192 bytes, one little-endian uint16 per pixel RRRRRGGGGGGBBBBB
    Returns the list of paths."""
    a = np.asarray(a.convert("RGB").resize((64, 64), Image.BOX)) if isinstance(a, Image.Image) else np.asarray(a)
    assert a.shape == (64, 64, 3), a.shape
    os.makedirs(FRAMES, exist_ok=True); stem = os.path.join(FRAMES, f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}")
    q = quantise(a, depth); Image.fromarray(q).save(stem + ".png"); q.tofile(stem + ".rgb"); out = [stem + ".png", stem + ".rgb"]
    lv = levels(a, depth)
    if tuple(depth) == (3, 3, 2): ((lv[..., 0] << 5) | (lv[..., 1] << 2) | lv[..., 2]).astype(np.uint8).tofile(stem + ".rgb332"); out.append(stem + ".rgb332")
    if tuple(depth) == (5, 6, 5): ((lv[..., 0] << 11) | (lv[..., 1] << 5) | lv[..., 2]).astype("<u2").tofile(stem + ".rgb565"); out.append(stem + ".rgb565")
    return out


def panel(a, depth=(3, 3, 2), cell=10, gap=0.1, size=None):
    """a: uint8 [64,64,3] -> PIL image that looks like an LED panel: colours reduced to `depth` bits per channel (r, g, b),
    every pixel drawn as a square with a dark gap of `gap` (fraction of the pixel pitch) around it."""
    q = quantise(a, depth)
    img = np.repeat(np.repeat(q, cell, 0), cell, 1); g = max(1, round(cell * gap)) if gap > 0 else 0
    if g:
        m = np.arange(img.shape[0]) % cell >= cell - g; img[m] = 0; img[:, m] = 0
    img = Image.fromarray(img)
    return img.resize((size, size), Image.LANCZOS) if size else img


def panel_of(img, **kw):
    return panel(np.asarray(img.convert("RGB").resize((64, 64), Image.BOX)), **kw)
