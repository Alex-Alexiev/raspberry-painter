"""Real video clips: HDTF talking heads (+ UCF101 subset for body motion). -> data/video/{train,test}.npy uint8 [N,T,256,256,3] at ~12.5 fps."""
import os, random, tarfile, glob, numpy as np, cv2
from huggingface_hub import HfApi, hf_hub_download
T, RES = 49, 256
random.seed(0); os.makedirs("data/video", exist_ok=True)
def read_clip(path, step):
    cap = cv2.VideoCapture(path); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    cap.release()
    if len(fr) < (T - 1) * step + 1: step = 1
    if len(fr) < T: return None
    s = (len(fr) - ((T - 1) * step + 1)) // 2; fr = fr[s:s + (T - 1) * step + 1:step]
    out = []
    for f in fr:
        h, w = f.shape[:2]; m = min(h, w); f = f[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m]
        out.append(cv2.resize(f, (RES, RES), interpolation=cv2.INTER_AREA)[:, :, ::-1])
    return np.stack(out)
files = [s.rfilename for s in HfApi().dataset_info("saeed-5959/hdtf").siblings if s.rfilename.endswith(".mp4")]
groups = {}
for f in files: groups.setdefault(f.rsplit("_", 1)[0], []).append(f)
keys = sorted(groups); random.shuffle(keys)
N_TRAIN, N_TEST = int(os.environ.get("N_TRAIN", 150)), 10
clips = []
for k in keys:
    if len(clips) >= N_TRAIN + N_TEST: break
    f = sorted(groups[k])[len(groups[k]) // 2]
    c = read_clip(hf_hub_download("saeed-5959/hdtf", f, repo_type="dataset"), 2)
    if c is not None: clips.append(c); print(len(clips), f.encode("ascii", "ignore").decode(), flush=True)
test, train = clips[:N_TEST], clips[N_TEST:]
# UCF101 subset: people moving (lower quality 320x240 source)
tp = hf_hub_download("sayakpaul/ucf101-subset", "UCF101_subset.tar.gz", repo_type="dataset")
tarfile.open(tp).extractall("data/video/ucf")
avis = sorted(glob.glob("data/video/ucf/**/*.avi", recursive=True)); random.shuffle(avis)
u = []
for a in avis:
    if len(u) >= 44: break
    c = read_clip(a, 2)
    if c is not None: u.append(c)
print("ucf clips", len(u), "of", len(avis))
test += u[:4]; train += u[4:]
np.save("data/video/test.npy", np.stack(test)); np.save("data/video/train.npy", np.stack(train))
print("train", len(train), "test", len(test))
