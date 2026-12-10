#!/usr/bin/env python3
"""Raspberry PaInter display server: USB webcam -> style model -> 64x64 LED matrix, with a web page to pick the
style/model and adjust how the result looks on the panel.

  sudo ~/ledenv/bin/python pi/display/display_server.py --pwm-bits 8 --refresh-hz 200   [--models DIR] [--mapping adafruit-hat-pwm]
  (or from your laptop: ./run_pipeline.sh display --pi user@host)
  (sudo gives the panel's refresh thread realtime priority, i.e. less flicker; --no-matrix = web preview only)

Then open http://<pi address>:8080 from a phone or laptop on the same network.
Needs: ffmpeg, onnxruntime, numpy, pillow, and the rpi-rgb-led-matrix Python bindings for the panel.
"""
import argparse
import glob
import io
import json
import re
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# Filename keyword -> style shown in the UI (prompts in the project's prompts/<tag>.json).
# (keyword in the model file name, label on the page, prompt file in prompts/ or None). First match wins, so specific
# keywords come before generic ones. The page shows each style's prompt from prompts/<name>.json.
STYLES = [("smiski_dark", "Smiski: glowing figures on dark", "smiski_dark"),
          ("smiski_keep", "Smiski: toy figures in the scene", "smiski_keep"),
          ("klein", "Van Gogh oil painting", "klein"), ("vangogh", "Van Gogh oil painting", "klein"),
          ("adain", "Starry Night (AdaIN reference style)", None),
          ("cartoon", "Cartoon characters", "cartoon"), ("lego", "LEGO minifigures and bricks", "lego"),
          ("field", "Background: field and blue sky", "field"), ("cyber", "Anime cyberpunk at dusk", "cyber"),
          ("lava", "Molten lava people", "lava"), ("noir", "Film noir comic, red accent", "noir"),
          ("paper", "Paper-cut collage", "paper"), ("popart", "1960s pop-art comic", "popart"),
          ("synthwave", "1980s synthwave poster", "synthwave"), ("thermal", "Thermal camera heat map", "thermal"),
          ("wood", "Japanese woodblock print", "wood"), ("warhol", "Warhol silkscreen portrait", "warhol"),
          ("rhead", "Raspberry heads", "rhead"), ("neon", "Neon outlines on black", "neon"),
          ("tinynas", "Van Gogh oil painting", "klein"), ("johnson", "Van Gogh oil painting", "klein"),
          ("distill", "Van Gogh oil painting", "klein")]   # generic names last: a style keyword wins
DEFAULTS = dict(model="", passthrough=False, blank=False, test_pattern=False, panel_brightness=60, brightness=0.0, contrast=1.0,
                saturation=1.0, gamma=1.0, hue=0.0, warmth=0.0, sharpen=0.0, smoothing=0.0, mirror=True, flip=False,
                zoom=1.0, threads=3, max_fps=30)   # 3 inference threads; core 3 is the LED refresh
RANGES = dict(panel_brightness=(1, 100), brightness=(-0.5, 0.5), contrast=(0.0, 3.0), saturation=(0.0, 3.0),
              gamma=(0.2, 3.0), hue=(-180.0, 180.0), warmth=(-1.0, 1.0), sharpen=(0.0, 3.0), smoothing=(0.0, 0.95),
              zoom=(1.0, 3.0), threads=(1, 3), max_fps=(1, 60))


EST = {}   # filled in main() from model_estimates.json
PROMPTS = {}   # filled in main(): style label -> prompt


def base_name(f):
    """File name without .onnx and without an aa_/nt_ prefix (older deployments still use them)."""
    n = f[:-5] if f.endswith(".onnx") else f
    for pre in ("aa_", "nt_"):
        n = n[len(pre):] if n.startswith(pre) else n
    return n


def display_name(f):
    """Name shown on the page, tagged as a hand-designed or a TinyNAS-searched student:
    noir_tinynas_l -> "noir_l · TinyNAS", tinynas_w32_d3_k5_r64 -> "w32_d3_k5_r64 · TinyNAS", cyber_m -> "cyber_m · hand"."""
    n = base_name(f)
    if "tinynas" in n:
        return n.replace("_tinynas_u", "").replace("_tinynas_", "_").replace("tinynas_", "") + " · TinyNAS"
    return n.replace("scratch_", "") + " · hand"


def load_estimates():
    """Estimated compiled latency per model file (model_estimates.json next to this script), {} if missing."""
    try:
        return json.load(open(os.path.join(HERE, "model_estimates.json")))["models"]
    except (OSError, ValueError, KeyError):
        return {}


def rainbow(t, size=64):
    """Diagonal rainbow (uint8 size x size x 3) that scrolls with time t (seconds)."""
    yy, xx = np.mgrid[0:size, 0:size]
    h = ((xx + yy) / (2 * size) + 0.3 * t) % 1.0 * 6
    k = lambda n: np.clip(np.abs((n + h) % 6 - 3) - 1, 0, 1)      # HSV -> RGB with S = V = 1
    return (np.stack([k(0), k(4), k(2)], -1) * 255).astype(np.uint8)


def style_of(name):
    low = name.lower()
    return next((label for key, label, _ in STYLES if key in low), "Other")


def load_prompts():
    """Style label -> the teacher prompt behind it, from the repository's prompts/ (and pipeline/klein.py for Van Gogh)."""
    root = os.path.join(HERE, "..", "..")
    out = {}
    for _, label, pf in STYLES:
        if not pf or label in out:
            continue
        try:
            if pf == "klein":
                src = open(os.path.join(root, "pipeline", "klein.py")).read()
                out[label] = "Repaint this photo as " + re.search(r'^STYLE = "(.*)"', src, re.M).group(1) + "."
            else:
                out[label] = json.load(open(os.path.join(root, "prompts", pf + ".json")))["prompt"]
        except (OSError, ValueError, KeyError, AttributeError):
            pass
    return out


def adjust(y, s):
    """Display adjustments on a float HxWx3 image in [0, 1]."""
    if s["warmth"]:
        y = y * np.array([1 + 0.25 * s["warmth"], 1.0, 1 - 0.25 * s["warmth"]], np.float32)
    if s["hue"]:
        a = np.deg2rad(s["hue"])  # rotate chroma in YIQ space
        T = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], np.float32)
        R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]], np.float32)
        y = y @ (np.linalg.inv(T) @ R @ T).T.astype(np.float32)
    if s["saturation"] != 1:
        luma = (y @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
        y = luma + (y - luma) * s["saturation"]
    if s["contrast"] != 1:
        y = (y - 0.5) * s["contrast"] + 0.5
    if s["brightness"]:
        y = y + s["brightness"]
    if s["sharpen"]:
        p = np.pad(y, ((1, 1), (1, 1), (0, 0)), mode="edge")
        blur = sum(p[i:i + y.shape[0], j:j + y.shape[1]] for i in range(3) for j in range(3)) / 9
        y = y + s["sharpen"] * (y - blur)
    y = np.clip(y, 0, 1)
    if s["gamma"] != 1:
        y = y ** (1 / s["gamma"])
    return y


class Painter:
    def __init__(self, models_dir, state_path, use_matrix, device, cam_size, panel=None):
        self.panel = panel or {}
        self.models_dir, self.state_path, self.device, self.cam_size = models_dir, state_path, device, cam_size
        self.settings = dict(DEFAULTS)
        try:
            with open(state_path) as f:
                self.settings.update({k: v for k, v in json.load(f).items() if k in DEFAULTS})
        except (OSError, ValueError):
            pass
        self.models = self.scan()
        if self.settings["model"] not in {m["file"] for m in self.models} and self.models:
            self.settings["model"] = self.models[0]["file"]
        self.lock = threading.Lock()
        self.new_frame = threading.Condition(self.lock)
        self.frame, self.frame_id = None, 0
        self.sess = self.sess_key = None
        self.res = 64
        self.ff = self.ff_key = None
        self.prev = None
        self.preview_in = np.zeros((64, 64, 3), np.uint8)
        self.preview_out = np.zeros((64, 64, 3), np.uint8)
        self.stats = dict(fps=0.0, model_ms=0.0, camera="starting", matrix="off", error="")
        self.matrix = self.canvas = None
        if use_matrix:
            self.open_matrix()

    def scan(self):
        out = []
        for p in sorted(glob.glob(os.path.join(self.models_dir, "*.onnx"))):
            f = os.path.basename(p)
            e = EST.get(base_name(f), {})
            out.append(dict(file=f, name=display_name(f), style=style_of(f), mb=round(os.path.getsize(p) / 1e6, 2),
                            est_ms=e.get("ms"), est_source=e.get("source", "")))
        return out

    def open_matrix(self):
        try:
            from rgbmatrix import RGBMatrix, RGBMatrixOptions
            o = RGBMatrixOptions()
            o.rows = o.cols = 64
            o.hardware_mapping = self.panel.get("mapping", "adafruit-hat")
            o.gpio_slowdown = self.panel.get("slowdown", 4)
            o.pwm_bits = self.panel.get("pwm_bits", 11)
            if self.panel.get("refresh_hz"):
                o.limit_refresh_rate_hz = self.panel["refresh_hz"]
            o.brightness = int(self.settings["panel_brightness"])
            if os.geteuid() != 0:  # without root: no hardware pulsing (works for users in the gpio group)
                o.disable_hardware_pulsing = True
            if hasattr(o, "drop_privileges"):
                o.drop_privileges = False  # keep access to the models and the settings file in $HOME
            before = set(os.listdir("/proc/self/task"))
            self.matrix = RGBMatrix(options=o)
            self.canvas = self.matrix.CreateFrameCanvas()
            pin_refresh_thread(set(os.listdir("/proc/self/task")) - before)
            self.stats["matrix"] = "on"
        except Exception as e:  # not root, no bindings, no panel: keep going with the web preview
            self.stats["matrix"] = f"unavailable ({e})"

    # ---- settings
    def update(self, changes):
        with self.lock:
            for k, v in changes.items():
                if k not in DEFAULTS:
                    continue
                if isinstance(DEFAULTS[k], bool):
                    v = bool(v)
                elif isinstance(DEFAULTS[k], (int, float)):
                    lo, hi = RANGES.get(k, (-1e9, 1e9))
                    v = type(DEFAULTS[k])(min(max(float(v), lo), hi))
                elif k == "model" and v not in {m["file"] for m in self.models}:
                    continue
                self.settings[k] = v
            if self.matrix is not None:
                self.matrix.brightness = int(self.settings["panel_brightness"])
            snapshot = dict(self.settings)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(snapshot, f, indent=1)
        os.replace(tmp, self.state_path)
        chown_to_user(self.state_path)

    def state(self):
        with self.lock:
            return dict(settings=self.settings, defaults=DEFAULTS, ranges=RANGES, models=self.models,
                        prompts=PROMPTS, stats=dict(self.stats, input_res=self.res))

    # ---- model and camera
    def ensure_model(self, s):
        key = (s["model"], s["threads"])
        if key == self.sess_key or not s["model"]:
            return
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = int(s["threads"]), 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # idle threads must not steal the LED core
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        sess = ort.InferenceSession(os.path.join(self.models_dir, s["model"]), so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        meta = sess.get_modelmeta().custom_metadata_map or {}
        self.res = int(meta["input_res"]) if "input_res" in meta else (inp.shape[-1] if isinstance(inp.shape[-1], int) else 64)
        self.sess, self.sess_key, self.prev = sess, key, None

    def ensure_camera(self, s):
        key = (self.res, round(s["zoom"], 2))
        if key == self.ff_key and self.ff and self.ff.poll() is None:
            return
        if self.ff:
            self.ff.kill()
            self.ff.wait()
        w, h = self.cam_size
        crop = f"min(iw\\,ih)/{key[1]}"
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "v4l2", "-input_format", "mjpeg", "-video_size", f"{w}x{h}",
               "-framerate", "30", "-i", self.device, "-vf", f"crop={crop}:{crop},scale={self.res}:{self.res}:flags=area",
               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
        self.ff = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self.ff_key = key
        threading.Thread(target=self.reader, args=(self.ff, self.res), daemon=True).start()

    def reader(self, proc, res):
        n = res * res * 3
        f = io.BufferedReader(proc.stdout, buffer_size=n * 2)
        while True:
            buf = f.read(n)
            if len(buf) < n:
                err = proc.stderr.read().decode(errors="replace").strip() if proc.poll() is not None else ""
                with self.lock:
                    if self.ff is proc:
                        self.stats["camera"] = f"stopped {err[-200:]}".strip()
                return
            with self.new_frame:
                if self.ff is proc:
                    self.frame = np.frombuffer(buf, np.uint8).reshape(res, res, 3)
                    self.frame_id += 1
                    self.stats["camera"] = "ok"
                    self.new_frame.notify_all()

    # ---- main loop
    def loop(self):
        seen, t_fps, n_fps = 0, time.perf_counter(), 0
        while True:
            with self.lock:
                s = dict(self.settings)
            try:
                self.ensure_model(s)
                self.ensure_camera(s)
                self.stats["error"] = ""
            except Exception as e:
                self.stats["error"] = str(e)
                time.sleep(1)
                continue
            with self.new_frame:
                self.new_frame.wait_for(lambda: self.frame_id != seen, timeout=1.0)
                if self.frame_id == seen or self.frame is None or self.frame.shape[0] != self.res:
                    continue
                seen, x = self.frame_id, self.frame
            t0 = time.perf_counter()
            if s["mirror"]:
                x = x[:, ::-1]
            if s["flip"]:
                x = x[::-1]
            if s["passthrough"] or self.sess is None:
                y = np.asarray(Image.fromarray(np.ascontiguousarray(x)).resize((64, 64), Image.BOX), np.float32) / 255
                model_ms = 0.0
            else:
                inp = np.ascontiguousarray(x.transpose(2, 0, 1)[None], np.float32) / 255
                t = time.perf_counter()
                y = self.sess.run(None, {self.sess.get_inputs()[0].name: inp})[0][0].transpose(1, 2, 0)
                model_ms = (time.perf_counter() - t) * 1e3
                if y.shape[:2] != (64, 64):
                    y = np.asarray(Image.fromarray((np.clip(y, 0, 1) * 255).astype(np.uint8)).resize((64, 64), Image.BOX), np.float32) / 255
            if s["smoothing"] > 0 and self.prev is not None and self.prev.shape == y.shape:
                y = s["smoothing"] * self.prev + (1 - s["smoothing"]) * y
            self.prev = y
            out = (adjust(y, s) * 255 + 0.5).astype(np.uint8)
            if s["blank"]:
                out[:] = 0
            if s.get("test_pattern"):          # scrolling rainbow drawn by the server: checks page -> server -> panel
                out = rainbow(time.perf_counter())
            if self.matrix is not None:
                self.canvas.SetImage(Image.fromarray(out))
                self.canvas = self.matrix.SwapOnVSync(self.canvas)
            with self.lock:
                self.preview_in, self.preview_out = np.ascontiguousarray(x), out
                self.stats["model_ms"] = round(model_ms, 2)
            n_fps += 1
            now = time.perf_counter()
            if now - t_fps >= 1.0:
                self.stats["fps"] = round(n_fps / (now - t_fps), 1)
                t_fps, n_fps = now, 0
            wait = 1.0 / s["max_fps"] - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)

    def preview_png(self, which):
        with self.lock:
            img = self.preview_in if which == "in" else self.preview_out
        buf = io.BytesIO()
        Image.fromarray(img).resize((256, 256), Image.NEAREST).save(buf, "PNG")
        return buf.getvalue()

    def snapshot(self):
        d = os.path.join(HERE, "snapshots")
        os.makedirs(d, exist_ok=True)
        chown_to_user(d)
        with self.lock:
            out = self.preview_out.copy()
            model = self.settings["model"]
        path = os.path.join(d, f"snap_{time.strftime('%Y%m%d_%H%M%S')}_{os.path.splitext(model)[0]}.png")
        Image.fromarray(out).save(path)
        chown_to_user(path)
        return os.path.basename(path)


LED_CORE = 3


def pin_refresh_thread(led_tids):
    """The LED refresh thread gets core 3 to itself; this thread (and every thread or process started from it
    later: inference, ffmpeg, HTTP) is kept on cores 0-2, so nothing preempts the refresh."""
    n = os.cpu_count() or 1
    if n < 2:
        return
    for tid in led_tids:
        try:
            os.sched_setaffinity(int(tid), {LED_CORE % n})
        except OSError:
            pass
    os.sched_setaffinity(0, set(range(n)) - {LED_CORE % n})


def chown_to_user(path):
    """Files written while running under sudo should still belong to the user."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid:
        try:
            os.chown(path, int(uid), int(gid))
        except OSError:
            pass


def make_handler(painter):
    page = open(os.path.join(HERE, "index.html"), "rb").read()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/api/state":
                self.send(200, json.dumps(painter.state()).encode(), "application/json")
            elif path in ("/preview/in.png", "/preview/out.png"):
                self.send(200, painter.preview_png(path[9:-4]), "image/png")
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
            try:
                if self.path == "/api/settings":
                    painter.update(json.loads(body or b"{}"))
                    self.send(200, json.dumps(painter.state()).encode(), "application/json")
                elif self.path == "/api/reset":
                    painter.update({k: v for k, v in DEFAULTS.items() if k != "model"})
                    self.send(200, json.dumps(painter.state()).encode(), "application/json")
                elif self.path == "/api/snapshot":
                    self.send(200, json.dumps({"file": painter.snapshot()}).encode(), "application/json")
                elif self.path == "/api/rescan":
                    with painter.lock:
                        painter.models = painter.scan()
                    self.send(200, json.dumps(painter.state()).encode(), "application/json")
                else:
                    self.send(404, b"not found", "text/plain")
            except Exception as e:
                self.send(400, json.dumps({"error": str(e)}).encode(), "application/json")
    return H


def main():
    global EST, PROMPTS
    EST = load_estimates()
    PROMPTS = load_prompts()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    home = os.path.expanduser("~" + os.environ.get("SUDO_USER", ""))
    repo_models = os.path.join(HERE, "..", "..", "models")      # models/ of the repository (pi/display/ -> ../../models)
    ap.add_argument("--models", default=os.path.normpath(repo_models) if os.path.isdir(repo_models) else os.path.join(home, "painter", "models"))
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--camera-size", default="640x480")
    ap.add_argument("--state", default=os.path.join(HERE, "display_settings.json"))
    ap.add_argument("--no-matrix", action="store_true")
    ap.add_argument("--pwm-bits", type=int, default=11, help="1-11; fewer bits = faster, steadier refresh, fewer colours")
    ap.add_argument("--refresh-hz", type=int, default=0, help="cap the panel refresh rate (steadier brightness), 0 = off")
    ap.add_argument("--slowdown", type=int, default=4, help="GPIO slowdown (Pi 4: 3-5)")
    ap.add_argument("--mapping", default="adafruit-hat", help="adafruit-hat, or adafruit-hat-pwm once GPIO4-GPIO18 are bridged")
    a = ap.parse_args()
    painter = Painter(a.models, a.state, not a.no_matrix, a.device, tuple(int(v) for v in a.camera_size.split("x")),
                      dict(pwm_bits=a.pwm_bits, refresh_hz=a.refresh_hz, slowdown=a.slowdown, mapping=a.mapping))
    threading.Thread(target=painter.loop, daemon=True).start()
    print(f"Raspberry PaInter display: http://{a.host}:{a.port}  ({len(painter.models)} models, matrix {painter.stats['matrix']})", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(painter)).serve_forever()


if __name__ == "__main__":
    main()
