"""aa_: shared held-out metrics for the poster experiments (same definitions as video_eval.py / aa_eval_led.py).
  load_heldout(tag, droot, dev) -> dict with stills (inputs at 128 px, teacher at 64 px) and video (inputs at 256 px, teacher at
  64 px, RAFT flow + mask). Never trains on anything; only reads data/test_<tag>.npz and data/video/test*.
  metrics(o_s, o_v, H, lp_vgg, lp_alex) -> LPIPS-VGG (project metric) and LPIPS-Alex (Natalie's TinyNAS metric) to the teacher on
  stills and video, L1 on stills (0-255) and the flow-warped temporal error ("flicker", 0-255).
  run_onnx(path, H) -> outputs of an ONNX student (input resolution from its metadata or input shape; area resize like training)."""
import numpy as np, torch, torch.nn.functional as F
from flow import warp


def area(x, r, dev):     # uint8 NHWC (any leading dims) -> float N...x3xRxR in [0,1], area interpolation (as training)
    s = x.shape; t = torch.from_numpy(np.ascontiguousarray(x)).to(dev).view(-1, *s[-3:]).permute(0, 3, 1, 2).float() / 255
    return F.interpolate(t, size=(r, r), mode="area").view(*s[:-3], 3, r, r) if t.shape[-1] != r else t.view(*s[:-3], 3, r, r)


def load_heldout(tag, droot="data", dev="cpu"):
    d = np.load(f"{droot}/test_{tag}.npz"); fl = np.load(f"{droot}/video/test_flow.npz")
    return dict(dev=dev, xs=d["x"], ys=area(d["y"], 64, dev), xv=np.load(f"{droot}/video/test.npy"),
                yv=area(np.load(f"{droot}/video/test_{tag}.npy"), 64, dev),
                fl=torch.from_numpy(fl["flow"]).to(dev).float(), mk=torch.from_numpy(fl["mask"]).to(dev).float())


@torch.no_grad()
def temporal(o, H):      # o [N,T,3,64,64]
    e = n = 0
    for i in range(len(o)):
        d = (o[i, :-1] - warp(o[i, 1:], H["fl"][i])).abs() * H["mk"][i]; e += d.sum().item(); n += H["mk"][i].sum().item() * 3
    return e / n * 255


@torch.no_grad()
def metrics(o_s, o_v, H, lp_vgg, lp_alex=None):
    ys, yv = H["ys"], H["yv"]
    lp = lambda net, a, b: float(np.mean([net(a[i:i + 40], b[i:i + 40], normalize=True).mean().item() for i in range(0, len(a), 40)]))
    fv, fy = o_v.reshape(-1, 3, 64, 64), yv.reshape(-1, 3, 64, 64)
    r = dict(lpips_stills=lp(lp_vgg, o_s, ys), lpips_video=lp(lp_vgg, fv, fy), l1_stills=(o_s - ys).abs().mean().item() * 255,
             temporal_error=temporal(o_v, H))
    if lp_alex is not None:
        r.update(lpips_alex_stills=lp(lp_alex, o_s, ys), lpips_alex_video=lp(lp_alex, fv, fy))
    return r


def onnx_res(sess):
    meta = sess.get_modelmeta().custom_metadata_map or {}; shp = sess.get_inputs()[0].shape
    return int(meta["input_res"]) if "input_res" in meta else (shp[-1] if isinstance(shp[-1], int) else 64)


@torch.no_grad()
def run_onnx(path, H, threads=8):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]); r = onnx_res(s); name = s.get_inputs()[0].name
    def run(x):            # x float N x 3 x R x R (torch) -> torch N x 3 x 64 x 64
        out = [torch.from_numpy(s.run(None, {name: x[i:i + 1].cpu().numpy()})[0]) for i in range(len(x))]
        return torch.cat(out).to(H["dev"]).clamp(0, 1)
    xs = area(H["xs"], 128, H["dev"]); xs = F.interpolate(xs, size=(r, r), mode="area") if r != 128 else xs
    o_s = run(xs); o_v = []
    for c in H["xv"]:                                       # 256 px clip -> 128 (as the teacher/Natalie pipeline) -> R
        x = area(c, 128, H["dev"]); x = F.interpolate(x, size=(r, r), mode="area") if r != 128 else x; o_v.append(run(x))
    return o_s, torch.stack(o_v), r
