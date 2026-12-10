"""Run one nt_tinynas ONNX student on the Raspberry Pi: image (or random input) -> 64x64 output, plus latency.
  python3 nt_pi_run.py --model nt_tinynas_w32_d3_k5_r64.onnx --image photo.png --out out.png
  sudo ~/ledenv/bin/python nt_pi_run.py --model ... --image ... --matrix     # also show the result on the LED panel
Needs: onnxruntime, numpy, pillow (+ rgbmatrix for --matrix). Uses PIL only, no OpenCV."""
import argparse, time, numpy as np, onnxruntime as ort
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--image", default="", help="input image; empty = random noise (latency only)")
ap.add_argument("--out", default="nt_pi_out.png")
ap.add_argument("--threads", type=int, default=3)       # leave one core for the LED refresh thread
ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--runs", type=int, default=200)
ap.add_argument("--matrix", action="store_true"); ap.add_argument("--brightness", type=int, default=50)
a = ap.parse_args()
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]; meta = sess.get_modelmeta().custom_metadata_map or {}
res = int(meta["input_res"]) if "input_res" in meta else (inp.shape[-1] if isinstance(inp.shape[-1], int) else 64)
print(f"model {a.model}: input {inp.name} {inp.shape}, cfg {meta.get('tinynas_cfg', '?')}, {a.threads} threads")
if a.image:   # centre crop to square, area-like downsample to the model's input resolution, RGB in [0,1]
    img = Image.open(a.image).convert("RGB"); w, h = img.size; s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((res, res), Image.BOX)
    x = np.asarray(img, dtype=np.float32) / 255.0
else:
    x = np.random.default_rng(0).random((res, res, 3), dtype=np.float32)
feed = {inp.name: np.ascontiguousarray(x.transpose(2, 0, 1)[None])}
for _ in range(a.warmup): sess.run(None, feed)
ts = []
for _ in range(a.runs): t = time.perf_counter(); y = sess.run(None, feed)[0]; ts.append(time.perf_counter() - t)
ts = np.array(ts) * 1e3
print(f"latency over {a.runs} runs: median {np.median(ts):.2f} ms, p90 {np.percentile(ts, 90):.2f} ms, "
      f"min {ts.min():.2f} ms -> {1e3 / np.median(ts):.1f} inferences/s")
out = (np.clip(y[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
Image.fromarray(out).save(a.out); print(f"saved {out.shape[1]}x{out.shape[0]} output to {a.out}")
if a.matrix:
    from rgbmatrix import RGBMatrix, RGBMatrixOptions
    o = RGBMatrixOptions(); o.rows, o.cols = 64, 64; o.hardware_mapping = "adafruit-hat"; o.gpio_slowdown = 4; o.brightness = a.brightness
    m = RGBMatrix(options=o); m.SetImage(Image.fromarray(out).resize((64, 64), Image.NEAREST))
    print("showing on the LED matrix; Ctrl+C to exit")
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt: m.Clear()
