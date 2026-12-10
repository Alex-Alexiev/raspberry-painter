"""Winograd F(m, r) transforms (correlation, as conv2d): Y = AT [ (G g G^T) * (BT d BT^T) ] AT^T.

Derived by Toom-Cook with the points 0, 1, -1 (, 2, -2) and infinity, and checked against direct convolution
(max error ~1e-14 in float64); see the generator kept with the compiler experiments (wino/gen_wino.py).
F2_3: 3x3 kernel, 2x2 outputs per 4x4 tile (2.25x fewer multiplies); F4_3: 3x3, 4x4 per 6x6 (4x);
F2_5: 5x5, 2x2 per 6x6 (2.78x).
"""
import numpy as np

_B6 = [[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0], [0, 4, -4, -1, 1, 0], [0, -2, -1, 2, 1, 0], [0, 2, -1, -2, 1, 0],
       [0, 4, 0, -5, 0, 1]]
VARIANTS = {
    "F2_3": dict(m=2, r=3,
                 BT=[[-1, 0, 1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, -1, 0, 1]],
                 AT=[[1, 1, 1, 0], [0, 1, -1, 1]],
                 G=[[-1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]]),
}


def _cook_toom(points, m, r):
    """Same construction as gen_wino.py, in float64 (exact enough for the small integer points used here)."""
    a = [float(p) for p in points]
    n = m + r - 1
    AT = np.zeros((m, n)); G = np.zeros((n, r))
    for i, ai in enumerate(a):
        f = np.prod([ai - aj for j, aj in enumerate(a) if j != i])
        AT[:, i] = [ai ** j for j in range(m)]
        G[i] = [ai ** k / f for k in range(r)]
    AT[m - 1, n - 1] = 1; G[n - 1, r - 1] = 1
    BT = np.zeros((n, n))
    for l in range(n):
        Mx = np.array([[AT[j, i] * G[i, k] for i in range(n)] for j in range(m) for k in range(r)])
        rhs = np.array([1.0 if l == j + k else 0.0 for j in range(m) for k in range(r)])
        BT[:, l] = np.linalg.lstsq(Mx, rhs, rcond=None)[0]
    return np.round(AT, 12), np.round(G, 12), np.round(BT, 12)


for _name, (_m, _r, _pts) in {"F2_3": (2, 3, [0, 1, -1]), "F4_3": (4, 3, [0, 1, -1, 2, -2]), "F2_5": (2, 5, [0, 1, -1, 2, -2])}.items():
    _AT, _G, _BT = _cook_toom(_pts, _m, _r)
    VARIANTS[_name] = dict(m=_m, r=_r, BT=_BT.tolist(), AT=_AT.tolist(), G=_G.tolist())


def info(name):
    v = VARIANTS[name]
    return v["m"], v["r"], v["m"] + v["r"] - 1


def transform_weights(W, name):
    """W: [CO, CI, r, r] -> U: [n*n, CO, CI] = G g G^T for every (co, ci)."""
    v = VARIANTS[name]
    G = np.array(v["G"], np.float64)
    n = G.shape[0]
    U = np.einsum("ak,ockl,bl->aboc", G, W.astype(np.float64), G)
    return U.reshape(n * n, W.shape[0], W.shape[1]).astype(np.float32)


def struct_code(name):
    """C++ struct with the variant's constexpr transforms, for the generated model.cpp."""
    v = VARIANTS[name]
    m, n = v["m"], v["m"] + v["r"] - 1
    fmt = lambda rows: "{" + ", ".join("{" + ", ".join(f"{float(x)!r}f" for x in row) + "}" for row in rows) + "}"
    return (f"struct Wino{name} {{ static constexpr int N = {n}, M = {m};\n"
            f"  static constexpr float BT[{n}][{n}] = {fmt(v['BT'])};\n"
            f"  static constexpr float AT[{m}][{n}] = {fmt(v['AT'])}; }};")


def self_check():
    rng = np.random.default_rng(0)
    for name, v in VARIANTS.items():
        m, r, n = info(name)
        AT, G, BT = (np.array(v[k], np.float64) for k in ("AT", "G", "BT"))
        err = 0.0
        for _ in range(50):
            d = rng.standard_normal((n, n)); g = rng.standard_normal((r, r))
            ref = np.array([[np.sum(d[i:i + r, j:j + r] * g) for j in range(m)] for i in range(m)])
            err = max(err, float(np.abs(AT @ ((G @ g @ G.T) * (BT @ d @ BT.T)) @ AT.T - ref).max()))
        assert err < 1e-9, (name, err)
    return True
