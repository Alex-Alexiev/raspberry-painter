"""Hardware utilisation of compiled builds (run on the Pi):  python3 nt_actual_util.py build/<model> [...] --out util.json
Hardware utilisation of compiled builds: multiplies actually executed (Winograd layers counted in the transformed
domain, n^2 per tile per Cin x Cout) / time, vs 21.6 GMAC/s FP32 peak on 3 cores. Also splits time into MAC layers
vs layers with no multiplies (pad, resize, softmax, layernorm...), using the per-layer profile."""
import json, math, os, re, subprocess
PEAK = 21.6e9
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("builds", nargs="+", help="build folders written by nt_onnx2pi"); ap.add_argument("--out", default="nt_actual_util.json")
args = ap.parse_args()
builds = {os.path.basename(os.path.normpath(d)): d for d in args.builds}
WN = {"F2_3": (2, 3), "F4_3": (4, 3), "F2_5": (2, 5)}
def exe_of(d):
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if os.path.isfile(p) and os.access(p, os.X_OK) and not f.endswith((".py", ".sh", ".json")): return p
out = {}
for name, d in builds.items():
    if not os.path.isdir(d): print(name, "missing", d); continue
    m = json.load(open(os.path.join(d, "meta.json"))); exe = exe_of(d)
    runs = max(20, min(200, int(200 * 0.2e9 / m["macs"])))
    txt = subprocess.run([exe, "--bench", str(runs), "--profile", "--threads", "3"], capture_output=True, text=True, check=True).stdout
    ms = float(re.search(r"median ([\d.]+) ms", txt).group(1))
    lt = [float(x) for x in re.findall(r"^\s+\d+\s+([\d.]+) ms", txt, re.M)]
    direct = actual = t_mac = t_nomac = 0.0
    for l, t in zip(m["layers"], lt):
        direct += l["macs"]
        k = re.search(r"winograd (F\d_\d)", l["kernel"] or "")
        if k:
            mm, r = WN[k.group(1)]; n = mm + r - 1; _, co, H, W = l["out_shape"]; ci = l["w_shape"][1]
            a = math.ceil(H / mm) * math.ceil(W / mm) * n * n * ci * co
        else:
            a = l["macs"]
        actual += a
        if l["macs"]: t_mac += t
        else: t_nomac += t
    tsum = t_mac + t_nomac
    r = dict(ms=ms, direct=direct, actual=actual, eff=direct / (ms * 1e-3) / PEAK, hw=actual / (ms * 1e-3) / PEAK,
             hw_maclayers=actual / (t_mac / tsum * ms * 1e-3) / PEAK, nomac_share=t_nomac / tsum)
    out[name] = r
    print(f"{name:15s} {ms:7.2f} ms  direct {direct/1e6:7.0f} M  executed {actual/1e6:7.0f} M ({actual/direct:4.0%})  "
          f"effective {r['eff']:5.0%}  hardware {r['hw']:5.0%}  hardware in MAC layers {r['hw_maclayers']:5.0%}  "
          f"time in no-MAC layers {r['nomac_share']:4.0%}", flush=True)
json.dump(out, open(args.out, "w"), indent=1); print("wrote", args.out)
