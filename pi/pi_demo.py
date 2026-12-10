"""Camera -> 64x64 student -> LED matrix loop.  Runs on a Raspberry Pi (or a desktop for testing).
  python pi_demo.py --model ckpt/distill_m.onnx --source 0 --display matrix
Needs: onnxruntime, opencv-python-headless, numpy; for --display matrix also hzeller rpi-rgb-led-matrix python bindings.
NOT yet tested on Pi hardware -- the capture/inference path was tested on a desktop with a video file."""
import argparse, time, numpy as np, cv2, onnxruntime as ort
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--source", default="0"); ap.add_argument("--display", default="none", choices=["none", "window", "matrix"])
ap.add_argument("--threads", type=int, default=3)      # leave one core for the LED refresh thread
ap.add_argument("--ema", type=float, default=0.0)      # optional output smoothing, 0 = off
ap.add_argument("--frames", type=int, default=0)
a = ap.parse_args()
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
# Working resolution: tinynas exports store their config in the ONNX metadata (input_res); otherwise use the
# model's fixed input shape; fall back to 64 (the original behaviour, which existing 64x64 students also give).
inp = sess.get_inputs()[0]; meta = sess.get_modelmeta().custom_metadata_map or {}
res = int(meta["input_res"]) if "input_res" in meta else (inp.shape[-1] if isinstance(inp.shape[-1], int) else 64)
print(f"model input {inp.name} {inp.shape}, resizing camera frames to {res}x{res}")
cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
if a.display == "matrix":
    from rgbmatrix import RGBMatrix, RGBMatrixOptions
    from PIL import Image
    o = RGBMatrixOptions(); o.rows = 64; o.cols = 64; o.hardware_mapping = "adafruit-hat"; matrix = RGBMatrix(options=o)
prev, n, t0, t_inf = None, 0, time.perf_counter(), 0.0
while True:
    ok, frame = cap.read()
    if not ok or (a.frames and n >= a.frames): break
    h, w = frame.shape[:2]; s = min(h, w); frame = frame[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    x = cv2.resize(frame, (res, res), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0   # BGR->RGB
    t = time.perf_counter(); y = sess.run(None, {inp.name: x.transpose(2, 0, 1)[None]})[0][0].transpose(1, 2, 0); t_inf += time.perf_counter() - t
    if a.ema > 0 and prev is not None: y = a.ema * prev + (1 - a.ema) * y
    prev = y; out = (np.clip(y, 0, 1) * 255).astype(np.uint8); n += 1
    if a.display == "matrix": matrix.SetImage(Image.fromarray(out))
    elif a.display == "window":
        cv2.imshow("led", cv2.resize(out[:, :, ::-1], (512, 512), interpolation=cv2.INTER_NEAREST))
        if cv2.waitKey(1) == 27: break
dt = time.perf_counter() - t0
print(f"{n} frames, {n / dt:.1f} fps end-to-end, {1e3 * t_inf / max(n, 1):.2f} ms inference/frame")
