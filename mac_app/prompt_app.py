"""Prompt lab, desktop version (no browser): live webcam, the klein teacher for trying prompts, and the distilled students.

    cd ~/dev/led-style-transfer && ./run_prompt_app.sh

Tab "Live student": runs a distilled student (ONNX, CPU) on the live webcam at 64x64, as the LED panel would show it.
Tab "Try prompts": freeze a webcam frame (or open an image), type a style, see the klein teacher's result. Same model,
    resolution, steps and seed as the distillation pipeline. "Save as chosen prompt" writes chosen_prompt.json.

Options: --camera N (default 0), --source FILE (use a video or image file instead of the webcam), --width/--height.
"""
import argparse, os, sys, threading, time, queue
import numpy as np, cv2, tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import lab_core as core

ap = argparse.ArgumentParser()
ap.add_argument("--camera", type=int, default=0); ap.add_argument("--source", default=None); ap.add_argument("--student", default="")
ap.add_argument("--width", type=int, default=640); ap.add_argument("--height", type=int, default=480)
ap.add_argument("--selftest", default=None, help="developer check: run for a few seconds, save a screenshot to this path, exit")
ap.add_argument("--selftest-klein", action="store_true")
args = ap.parse_args()


class Camera:
    """Reads frames on its own thread; .frame is always the newest RGB frame (or None)."""
    def __init__(s):
        s.frame, s.err, s.cap, s.run, s.idx, s.n = None, "", None, False, None, 0
    def start(s, idx):
        s.stop(); s.idx, s.err, s.run = idx, "", True; s.th = threading.Thread(target=s.loop, daemon=True); s.th.start()
    def stop(s):
        s.run = False
        if getattr(s, "th", None) and s.th.is_alive(): s.th.join(timeout=2)
        s.frame = None
    def loop(s):
        if args.source:
            cap = cv2.VideoCapture(args.source)
        else:
            if sys.platform.startswith("linux"):       # V4L2 + MJPG on Linux (the original setup)
                cap = cv2.VideoCapture(s.idx, cv2.CAP_V4L2); cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            elif sys.platform == "darwin":             # macOS: V4L2 does not exist there; use AVFoundation
                cap = cv2.VideoCapture(s.idx, cv2.CAP_AVFOUNDATION)
            else:
                cap = cv2.VideoCapture(s.idx)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            hint = (" On macOS, allow camera access for your terminal app (System Settings > Privacy & Security > Camera), restart the"
                    " terminal, or try camera 1 (camera 0 can be an iPhone via Continuity Camera).") if sys.platform == "darwin" and not args.source else ""
            s.err = f"Could not open {'file ' + args.source if args.source else 'camera ' + str(s.idx)}. Is another program using it?" + hint; s.run = False; return
        bad = 0
        while s.run:
            ok, f = cap.read()
            if not ok:
                if args.source: cap.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, f = cap.read()      # loop files
                if not ok:
                    bad += 1; time.sleep(0.05)
                    if bad > 40: s.err = "The camera stopped sending frames."; break
                    continue
            bad = 0; s.frame = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); s.n += 1
            if args.source: time.sleep(1 / 25)
        cap.release(); s.run = False


def sq(a):  # centre square crop of an RGB array
    h, w = a.shape[:2]; m = min(h, w); return a[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]


class App:
    def __init__(s, root):
        s.root = root; root.title("Klein prompt lab"); s.cam = Camera(); s.students = core.find_students(); s.photo = None; s.frozen = False
        s.live = dict(out=None, inp=None, ms=0.0, fps=0.0); s.keep = {}; s.history = []; s.busy = False; s.msgs = queue.Queue(); s.result = None
        top = ttk.Frame(root, padding=6); top.pack(fill="x")
        ttk.Label(top, text="Camera").pack(side="left"); s.cam_idx = tk.StringVar(value=str(args.camera))
        ttk.Spinbox(top, from_=0, to=9, width=3, textvariable=s.cam_idx).pack(side="left", padx=4)
        ttk.Button(top, text="Restart camera", command=s.start_cam).pack(side="left"); s.mirror = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Mirror", variable=s.mirror).pack(side="left", padx=8)
        s.pixels = tk.BooleanVar(value=True); ttk.Checkbutton(top, text="LED panel look (10% gap between pixels)", variable=s.pixels).pack(side="left", padx=8)
        s.depth = tk.StringVar(value=list(core.DEPTHS)[0]); ttk.Combobox(top, values=list(core.DEPTHS), textvariable=s.depth, state="readonly", width=32).pack(side="left")
        s.cam_msg = ttk.Label(top, text="", foreground="#b00020"); s.cam_msg.pack(side="left", padx=8)
        s.nb = ttk.Notebook(root); s.nb.pack(fill="both", expand=True, padx=6, pady=(0, 6))
        s.build_live(); s.build_prompts()
        root.protocol("WM_DELETE_WINDOW", s.close); s.start_cam()
        threading.Thread(target=s.live_loop, daemon=True).start(); s.tick()

    # ------------------------------------------------------------ tab 1: live student
    def build_live(s):
        f = ttk.Frame(s.nb, padding=8); s.nb.add(f, text="Live student")
        left = ttk.Frame(f); left.grid(row=0, column=0, sticky="n", padx=(0, 10))
        s.l_cam = ttk.Label(left); s.l_cam.pack(); ttk.Label(left, text="Webcam").pack()
        names = list(s.students); s.student = tk.StringVar(value=args.student if args.student in s.students else "cartoon_m" if "cartoon_m" in s.students else names[0] if names else "")
        ttk.Label(left, text="Student model").pack(anchor="w", pady=(10, 0))
        cb = ttk.Combobox(left, values=names, textvariable=s.student, state="readonly", width=30); cb.pack(anchor="w")
        s.l_note = ttk.Label(left, text=""); s.l_note.pack(anchor="w")
        ttk.Label(left, text="Smoothing over time (0 = off; higher is steadier but ghosts on motion)", wraplength=300).pack(anchor="w", pady=(10, 0))
        s.smooth = tk.DoubleVar(value=0.0); ttk.Scale(left, from_=0, to=0.9, variable=s.smooth, length=300).pack(anchor="w")
        s.l_speed = ttk.Label(left, text="", wraplength=300); s.l_speed.pack(anchor="w", pady=(10, 0))
        ttk.Button(left, text="Save 64×64 frame for the LED matrix", command=s.save_live).pack(anchor="w", pady=(10, 0))
        s.l_saved = ttk.Label(left, text="", wraplength=300, justify="left"); s.l_saved.pack(anchor="w")
        if not names: ttk.Label(left, text="No student models found in ckpt/ (cartoon_*.onnx, klein_*.onnx, lego_*.onnx).", foreground="#b00020").pack(anchor="w")
        mid = ttk.Frame(f); mid.grid(row=0, column=1, sticky="n"); s.l_out = ttk.Label(mid); s.l_out.pack(); ttk.Label(mid, text="Student output (64×64, as on the LED panel)").pack()
        right = ttk.Frame(f); right.grid(row=0, column=2, sticky="n", padx=(10, 0)); s.l_in = ttk.Label(right); s.l_in.pack(); s.l_in_cap = ttk.Label(right, text="Input (64×64)"); s.l_in_cap.pack()

    def live_loop(s):       # worker thread: newest frame -> student -> s.live
        prev, pname, last, n0 = None, None, time.perf_counter(), -1
        while True:
            fr, name = s.cam.frame, s.student.get() if s.students else ""
            if fr is None or not name or s.tab != 0 or s.cam.n == n0: time.sleep(0.005); continue
            n0 = s.cam.n; a = sq(fr); a = a[:, ::-1] if s.mirror_v else a
            r = core.student_res(name)      # 64 for the older students; 64/96/128 for TinyNAS exports
            x = np.asarray(Image.fromarray(np.ascontiguousarray(a)).resize((256, 256), Image.BILINEAR).resize((r, r), Image.BOX))
            try: y, ms = core.student_run(name, x)
            except Exception as e: s.msgs.put(("cam", f"Student failed: {e}")); time.sleep(1); continue
            k = s.smooth_v
            if k > 0 and pname == name and prev is not None: y = k * prev + (1 - k) * y
            prev, pname = y, name; now = time.perf_counter(); fps = 1 / max(now - last, 1e-6); last = now
            s.live = dict(out=(np.clip(y, 0, 1) * 255).astype(np.uint8), inp=x, ms=ms, fps=0.9 * s.live["fps"] + 0.1 * fps)

    # ------------------------------------------------------------ tab 2: klein prompts
    def build_prompts(s):
        f = ttk.Frame(s.nb, padding=8); s.nb.add(f, text="Try prompts (klein teacher)")
        left = ttk.Frame(f); left.grid(row=0, column=0, sticky="n", padx=(0, 10))
        s.p_photo = ttk.Label(left); s.p_photo.pack(); s.p_cap = ttk.Label(left, text="Live webcam"); s.p_cap.pack()
        b = ttk.Frame(left); b.pack(pady=4)
        s.b_freeze = ttk.Button(b, text="Capture photo", command=s.freeze); s.b_freeze.pack(side="left")
        ttk.Button(b, text="Back to live", command=s.unfreeze).pack(side="left", padx=4); ttk.Button(b, text="Open image…", command=s.open_image).pack(side="left")
        ttk.Label(left, text="Style: completes “Repaint this photo as …”").pack(anchor="w", pady=(8, 0))
        s.style = tk.Text(left, height=4, width=52, wrap="word"); s.style.pack(); s.style.insert("1.0", core.DEFAULT_STYLE)
        s.example = tk.StringVar(); ex = ttk.Combobox(left, values=core.EXAMPLES, textvariable=s.example, state="readonly", width=50); ex.pack(pady=4); ex.set("Example styles…")
        ex.bind("<<ComboboxSelected>>", lambda e: s.set_style(s.example.get()))
        s.raw = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="Use my text as the whole instruction", variable=s.raw).pack(anchor="w")
        b2 = ttk.Frame(left); b2.pack(pady=6, anchor="w")
        s.b_go = ttk.Button(b2, text="Generate with klein", command=s.generate); s.b_go.pack(side="left"); ttk.Button(b2, text="Save as chosen prompt", command=s.save).pack(side="left", padx=6)
        s.p_status = ttk.Label(left, text="The first Generate loads the model (about 40 s). Each new prompt takes about 30 s; repeats about 2 s.", wraplength=400, justify="left"); s.p_status.pack(anchor="w")
        mid = ttk.Frame(f); mid.grid(row=0, column=1, sticky="n"); s.p_out = ttk.Label(mid); s.p_out.pack(); ttk.Label(mid, text="Klein output (512 px)").pack()
        right = ttk.Frame(f); right.grid(row=0, column=2, sticky="n", padx=(10, 0))
        s.p_led = ttk.Label(right); s.p_led.pack(); ttk.Label(right, text="Klein output on the 64×64 panel").pack()
        s.p_inled = ttk.Label(right); s.p_inled.pack(pady=(8, 0)); ttk.Label(right, text="Input on the 64×64 panel").pack()
        ttk.Button(right, text="Save klein 64×64 frame for the LED matrix", command=s.save_klein).pack(pady=(8, 0))
        s.p_saved = ttk.Label(right, text="", wraplength=320, justify="left"); s.p_saved.pack()
        s.hist = ttk.Frame(f); s.hist.grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0)); ttk.Label(s.hist, text="Tried so far (click to bring one back):").pack(side="left")
        s.show(s.p_out, Image.new("RGB", (512, 512), "#202020"))
        for w in (s.p_led, s.p_inled): s.show(w, Image.new("RGB", (320, 320), "#202020"))

    def set_style(s, t): s.style.delete("1.0", "end"); s.style.insert("1.0", t)
    def freeze(s):
        if s.cam.frame is None: return messagebox.showinfo("No camera frame", "The camera is not sending frames yet.")
        a = sq(s.cam.frame); s.photo = Image.fromarray(np.ascontiguousarray(a[:, ::-1] if s.mirror.get() else a)); s.frozen = True; s.p_cap.config(text="Captured photo")
        s.show(s.p_photo, s.photo.resize((400, 400), Image.LANCZOS))
    def unfreeze(s): s.frozen = False; s.p_cap.config(text="Live webcam")
    def open_image(s):
        p = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*")])
        if p: s.photo = core.square(Image.open(p)); s.frozen = True; s.p_cap.config(text=os.path.basename(p)); s.show(s.p_photo, s.photo.resize((400, 400), Image.LANCZOS))
    def generate(s):
        if s.busy: return
        if not s.frozen: s.freeze()
        style = s.style.get("1.0", "end").strip()
        if s.photo is None or not style: return messagebox.showinfo("Missing input", "Capture a photo and type a style first.")
        s.busy = True; s.b_go.state(["disabled"]); s.t_gen = time.time(); photo, raw = s.photo, s.raw.get()
        def work():
            try: s.msgs.put(("done", (*core.klein(photo, style, raw), style, raw, photo)))
            except Exception as e: s.msgs.put(("fail", f"{type(e).__name__}: {e}"))
        threading.Thread(target=work, daemon=True).start()
    def finish(s, out, dt, note, prompt, style, raw, photo):
        s.result = out; s.show(s.p_out, out); s.show(s.p_led, s.led(out, 320)); s.show(s.p_inled, s.led(photo, 320))
        s.p_status.config(text=f"{dt:.1f} s{' (' + note + ')' if note else ''}. Full instruction sent to the model:\n{prompt}")
        th = ImageTk.PhotoImage(out.resize((96, 96), Image.LANCZOS)); s.history.insert(0, th)
        b = tk.Button(s.hist, image=th, relief="flat", command=lambda: (s.set_style(style), s.raw.set(raw), s.show(s.p_out, out), s.show(s.p_led, s.led(out, 320)))); b.pack(side="left", padx=2)
        if len(s.hist.winfo_children()) > 11: s.hist.winfo_children()[1].destroy()
    def save(s):
        style = s.style.get("1.0", "end").strip()
        if not style: return messagebox.showinfo("Missing input", "Type a style first.")
        d = core.save_chosen(style, s.raw.get()); s.p_status.config(text=f"Saved to {core.CHOSEN}\n{d['prompt']}")

    # ------------------------------------------------------------ saving frames for the real panel
    def _saved(s, w, paths):
        w.config(text="Saved (colours as in the dropdown):\n" + "\n".join(os.path.relpath(p, core.HERE) for p in paths))
    def save_live(s):
        if s.live["out"] is None: return messagebox.showinfo("Nothing yet", "No student frame yet.")
        s._saved(s.l_saved, core.save_frame(s.live["out"].copy(), core.DEPTHS[s.depth.get()], s.student.get()))
    def save_klein(s):
        if s.result is None: return messagebox.showinfo("Nothing yet", "Generate an image with klein first.")
        s._saved(s.p_saved, core.save_frame(s.result, core.DEPTHS[s.depth.get()], "klein"))

    # ------------------------------------------------------------ shared
    def led(s, a, size=None):      # 64x64 array or any PIL image -> how the panel would show it
        a = np.asarray(a.convert("RGB").resize((64, 64), Image.BOX)) if isinstance(a, Image.Image) else a
        if s.pixels.get(): return core.panel(a, core.DEPTHS[s.depth.get()], size=size)
        return core.panel(a, core.DEPTHS[s.depth.get()], gap=0, size=size)
    def show(s, w, img): ph = ImageTk.PhotoImage(img); w.config(image=ph); s.keep[w] = ph
    def start_cam(s):
        try: idx = int(s.cam_idx.get())
        except ValueError: return
        if sys.platform == "darwin" and not args.source and not getattr(s, "_mac_auth", False):
            # macOS shows the camera-permission dialog only when the camera is first opened on the main thread; the capture
            # thread cannot do it ("can not spin main run loop from other thread"). Open once here, then hand over.
            s._mac_auth = True; cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION).release()
        s.cam.start(idx)
    @property
    def tab(s): return getattr(s, "_tab", 0)
    @property
    def mirror_v(s): return getattr(s, "_mirror", True)
    @property
    def smooth_v(s): return getattr(s, "_smooth", 0.0)
    def tick(s):        # UI thread, ~30 times a second: copy widget state for the worker, blit newest images
        s._tab = s.nb.index(s.nb.select()); s._mirror = s.mirror.get(); s._smooth = float(s.smooth.get()); s.cam_msg.config(text=s.cam.err)
        while not s.msgs.empty():
            k, v = s.msgs.get()
            if k == "done": s.finish(*v)
            if k == "fail": s.p_status.config(text="Klein failed: " + v)
            if k == "cam": s.cam_msg.config(text=v)
            if k in ("done", "fail"): s.busy = False; s.b_go.state(["!disabled"])
        if s.busy: s.p_status.config(text=f"Working… {time.time() - s.t_gen:.0f} s")
        fr = s.cam.frame
        if fr is not None:
            a = sq(fr); a = np.ascontiguousarray(a[:, ::-1] if s._mirror else a)
            if s._tab == 0: s.show(s.l_cam, Image.fromarray(a).resize((320, 320), Image.BILINEAR))
            elif not s.frozen: s.show(s.p_photo, Image.fromarray(a).resize((400, 400), Image.BILINEAR))
        if s._tab == 0 and s.live["out"] is not None:
            L = s.live; s.show(s.l_out, s.led(L["out"])); s.show(s.l_in, Image.fromarray(L["inp"]).resize((256, 256), Image.NEAREST)); s.l_in_cap.config(text=f"Input ({L['inp'].shape[1]}×{L['inp'].shape[0]})")
            s.l_speed.config(text=f"{L['ms']:.1f} ms per frame in the network · {L['fps']:.0f} frames per second end to end"); s.l_note.config(text=core.student_note(s.student.get()))
        s.root.after(33, s.tick)
    def close(s): s.cam.stop(); s.root.destroy()


if __name__ == "__main__":
    root = tk.Tk(); app = App(root)
    if args.selftest:       # developer check, no webcam needed when used with --source
        from PIL import ImageGrab
        def shot(tag): root.update(); x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height(); ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(args.selftest.replace(".png", f"_{tag}.png"))
        def step1(): app.save_live(); print("saved:", app.l_saved.cget("text").replace(chr(10), " | "), flush=True); print("live", {k: (v.shape if hasattr(v, "shape") else round(v, 1)) for k, v in app.live.items()}, "cam err:", repr(app.cam.err), flush=True); shot("live"); app.nb.select(1); root.after(1500, step2)
        def step2():
            app.freeze()
            if args.selftest_klein: app.generate(); root.after(1000, step3)
            else: shot("prompts"); app.close()
        def step3():
            if app.busy: return root.after(1000, step3)
            print("klein:", app.p_status.cget("text")[:120], flush=True); shot("prompts"); app.close()
        root.after(4000, step1)
    root.mainloop()
