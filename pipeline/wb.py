"""Optional Weights & Biases logging. Off when wandb is missing or WANDB_MODE=disabled; never lets a logging error stop training."""
import os, numpy as np
PROJECT = os.environ.get("WANDB_PROJECT", "led-style-transfer")
run = None
try:
    import wandb
except Exception:
    wandb = None

def init(**kw):
    global run
    if wandb is None or os.environ.get("WANDB_MODE") == "disabled": return None
    try: run = wandb.init(project=PROJECT, **kw)
    except Exception as e: print("wandb init failed:", e, flush=True); run = None
    return run

def log(d, step=None):
    if run is None: return
    try: run.log(d, step=step)
    except Exception as e: print("wandb log failed:", e, flush=True)

def summary(d):
    if run is None: return
    try: run.summary.update(d)
    except Exception as e: print("wandb summary failed:", e, flush=True)

def image(a, caption=None):     # a: HxWx3 uint8
    return wandb.Image(a, caption=caption) if run is not None else None

def video(frames, fps=12, caption=None):   # frames: T x H x W x 3 uint8; written as a GIF with PIL (no moviepy needed)
    if run is None: return None
    try:
        import tempfile
        from PIL import Image
        fr = [Image.fromarray(np.ascontiguousarray(f)) for f in frames]
        path = tempfile.NamedTemporaryFile(suffix=".gif", delete=False).name
        fr[0].save(path, save_all=True, append_images=fr[1:], duration=int(1000 / fps), loop=0)
        return wandb.Video(path, caption=caption, format="gif")
    except Exception as e: print("wandb video failed:", e, flush=True); return None

def finish():
    global run
    if run is None: return
    try: run.finish()
    except Exception as e: print("wandb finish failed:", e, flush=True)
    run = None

def grid(rows, scale=4, pad=2):
    """rows: list of uint8 arrays [n,64,64,3] -> one image, each row a model, columns the samples (nearest-neighbour upscaled)."""
    out = []
    for r in rows:
        cells = [np.pad(np.repeat(np.repeat(c, scale, 0), scale, 1), ((pad, pad), (pad, pad), (0, 0))) for c in r]
        out.append(np.concatenate(cells, 1))
    return np.concatenate(out, 0)
