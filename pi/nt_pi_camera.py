"""Webcam -> ONNX Runtime student -> 64x64 LED panel, on the Raspberry Pi (the uncompiled baseline of run_pipeline.sh deploy --ort).
    sudo $(command -v python3) pi/nt_pi_camera.py --model models/nt_vangogh_tinynas_u.onnx [--device /dev/video0] [--brightness 50]
Reads MJPEG frames from the USB webcam through ffmpeg, centre-crops them, resizes to the model's input resolution (64, 96
or 128 px, from the ONNX metadata), runs the student on 3 threads (core 3 is left to the LED refresh) and shows the
64x64 output. Prints the frame rate and model latency every 2 s. Needs: onnxruntime numpy pillow, ffmpeg, rgbmatrix."""
import argparse, subprocess, time
import numpy as np, onnxruntime as ort
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--device", default="/dev/video0")
ap.add_argument("--size", default="640x480"); ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--brightness", type=int, default=50); ap.add_argument("--slowdown", type=int, default=4)
ap.add_argument("--no-matrix", action="store_true", help="run without the LED panel (prints timings only)")
a = ap.parse_args()

so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
so.add_session_config_entry("session.intra_op.allow_spinning", "0")      # idle threads must not steal the LED core
s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"]); inp = s.get_inputs()[0]
meta = s.get_modelmeta().custom_metadata_map or {}
R = int(meta["input_res"]) if "input_res" in meta else (inp.shape[-1] if isinstance(inp.shape[-1], int) else 64)
W, H = map(int, a.size.split("x")); S = min(W, H)
print(f"{a.model}: {R} px input, {a.threads} threads")

matrix = canvas = None
if not a.no_matrix:
    from rgbmatrix import RGBMatrix, RGBMatrixOptions
    o = RGBMatrixOptions(); o.rows = o.cols = 64; o.hardware_mapping = "adafruit-hat"; o.gpio_slowdown = a.slowdown
    o.brightness = a.brightness; o.drop_privileges = False
    matrix = RGBMatrix(options=o); canvas = matrix.CreateFrameCanvas()

cam = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-f", "v4l2", "-input_format", "mjpeg", "-video_size", a.size,
                        "-i", a.device, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=W * H * 3 * 2)
n, t_model, t_last = 0, 0.0, time.perf_counter()
try:
    while True:
        buf = cam.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = Image.frombuffer("RGB", (W, H), buf).crop(((W - S) // 2, (H - S) // 2, (W + S) // 2, (H + S) // 2)).resize((R, R), Image.BOX)
        x = (np.asarray(img, np.float32) / 255).transpose(2, 0, 1)[None]
        t0 = time.perf_counter(); y = s.run(None, {inp.name: x})[0][0]; t_model += time.perf_counter() - t0
        out = Image.fromarray((np.clip(y.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8))
        if matrix:
            canvas.SetImage(out.resize((64, 64), Image.NEAREST)); canvas = matrix.SwapOnVSync(canvas)
        n += 1
        if time.perf_counter() - t_last > 2:
            dt = time.perf_counter() - t_last
            print(f"{n / dt:5.1f} fps, model {1e3 * t_model / n:6.1f} ms", flush=True); n, t_model, t_last = 0, 0.0, time.perf_counter()
except KeyboardInterrupt:
    pass
finally:
    cam.kill()
    if matrix:
        matrix.Clear()
