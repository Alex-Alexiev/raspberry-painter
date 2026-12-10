import numpy as np, cv2
T, RES = 49, 256
def read_clip(path, step):
    """centre T frames of a video, every `step`-th frame, centre-square, RES px, RGB uint8; None if too short"""
    cap = cv2.VideoCapture(path); fr = []
    while len(fr) < 600:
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
