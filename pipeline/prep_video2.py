"""A bigger set of real human video clips for training (the 14 held-out test clips are untouched).
  HDTF talking heads: every identity except the held-out ones, up to 3 segments each
  CelebV-HQ talking heads: many different people, in-the-wild framing and lighting
  HMDB51: people moving (whole body, several people, low-res film and web video)
-> data/video/train2.npy uint8 [N,49,256,256,3] at ~12.5 fps, plus train2_sources.json"""
import os, random, json, numpy as np
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
from prep_video_lib import read_clip, T, RES
N_CELEB, N_HMDB = int(os.environ.get("N_CELEB", 1800)), int(os.environ.get("N_HMDB", 800))
api = HfApi(); jobs = []
# HDTF: reproduce the first script's identity order so its test identities (the first ones) are never used here
files = [s.rfilename for s in api.dataset_info("saeed-5959/hdtf").siblings if s.rfilename.endswith(".mp4")]
groups = {}
for f in files: groups.setdefault(f.rsplit("_", 1)[0], []).append(f)
keys = sorted(groups); random.seed(0); random.shuffle(keys)
for i, k in enumerate(keys):
    if i < 20: continue                                   # held-out identities (10 test clips, with a safety margin)
    g = sorted(groups[k]); fr = (0.15, 0.85) if i < 180 else (0.15, 0.5, 0.85)       # the first script already took the middle segment of the early ones
    for j in sorted({int(len(g) * x) for x in fr}): jobs.append(("saeed-5959/hdtf", g[j]))
rng = random.Random(1)
cf = sorted(s.rfilename for s in api.dataset_info("saeed-5959/celebv_hq_head_talking").siblings if s.rfilename.endswith(".mp4"))
by = {}
for f in cf: by.setdefault(os.path.basename(f).rsplit("_", 1)[0], []).append(f)       # one clip per source video
ck = sorted(by); rng.shuffle(ck); jobs += [("saeed-5959/celebv_hq_head_talking", by[k][0]) for k in ck[:N_CELEB]]
hf = sorted(s.rfilename for s in api.dataset_info("divm/hmdb51").siblings if s.rfilename.startswith("train/") and s.rfilename.endswith(".mp4"))
rng.shuffle(hf); jobs += [("divm/hmdb51", f) for f in hf[:N_HMDB]]
print("candidates", len(jobs), flush=True)
def get(job):
    try: return job, read_clip(hf_hub_download(job[0], job[1], repo_type="dataset"), 2)
    except Exception as e: print("skip", job[1].encode("ascii", "ignore").decode(), type(e).__name__, flush=True); return job, None
tmp = np.lib.format.open_memmap("data/video/train2_tmp.npy", mode="w+", dtype=np.uint8, shape=(len(jobs), T, RES, RES, 3)); n = 0; src = []
with ThreadPoolExecutor(int(os.environ.get("WORKERS", 3))) as ex:
    for job, c in ex.map(get, jobs):
        if c is None: continue
        tmp[n] = c; n += 1; src.append(job)
        if n % 100 == 0: print(n, len(jobs), flush=True)
out = np.lib.format.open_memmap("data/video/train2_part.npy", mode="w+", dtype=np.uint8, shape=(n, T, RES, RES, 3))
for i in range(0, n, 64): out[i:min(i + 64, n)] = tmp[i:min(i + 64, n)]
out.flush(); del out, tmp; os.rename("data/video/train2_part.npy", "data/video/train2.npy"); os.remove("data/video/train2_tmp.npy")
json.dump(src, open("data/video/train2_sources.json", "w")); print("DONE clips", n, {r: sum(1 for s in src if s[0] == r) for r in {s[0] for s in src}})
