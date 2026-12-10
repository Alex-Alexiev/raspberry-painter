"""Winograd F(m, r) transforms for correlation (what conv2d computes): y = AT [ (G g) * (BT d) ], n = m + r - 1.

Toom-Cook with n - 1 finite points a_i plus the point at infinity:
  AT[j, i] = a_i^j (finite i), AT[:, inf] = e_{m-1}
  G[i, k]  = a_i^k / prod_{j != i} (a_i - a_j) (finite i), G[inf, :] = e_{r-1}
and BT is solved exactly from the defining identity sum_i AT[j,i] G[i,k] BT[i,l] = [l == j + k] for all j, k, l.
2-D: Y = AT [ (G g G^T) * (BT d BT^T) ] AT^T.
"""
import json

import numpy as np
from sympy import Matrix, Rational, prod, zeros


def transforms(points, m, r):
    a = [Rational(p) for p in points]
    n = m + r - 1
    assert len(a) == n - 1
    AT = zeros(m, n)
    G = zeros(n, r)
    for i, ai in enumerate(a):
        f = prod([ai - aj for j, aj in enumerate(a) if j != i])
        for j in range(m):
            AT[j, i] = ai ** j
        for k in range(r):
            G[i, k] = ai ** k / f
    AT[m - 1, n - 1] = 1
    G[n - 1, r - 1] = 1
    BT = zeros(n, n)
    for l in range(n):
        rows, rhs = [], []
        for j in range(m):
            for k in range(r):
                rows.append([AT[j, i] * G[i, k] for i in range(n)])
                rhs.append(1 if l == j + k else 0)
        M, b = Matrix(rows), Matrix(rhs)
        sol = (M.T * M).LUsolve(M.T * b)                      # exact normal equations (system is consistent)
        assert M * sol == b, f"inconsistent system for F({m},{r}) column {l}"
        for i in range(n):
            BT[i, l] = sol[i]
    return AT, G, BT


def check(AT, G, BT, m, r, trials=300):
    rng = np.random.default_rng(0)
    AT, G, BT = (np.array(M.tolist(), dtype=np.float64) for M in (AT, G, BT))
    n = m + r - 1
    err = 0.0
    for _ in range(trials):
        d = rng.standard_normal((n, n)); g = rng.standard_normal((r, r))
        ref = np.array([[np.sum(d[i:i + r, j:j + r] * g) for j in range(m)] for i in range(m)])
        Y = AT @ ((G @ g @ G.T) * (BT @ d @ BT.T)) @ AT.T
        err = max(err, float(np.abs(Y - ref).max()))
    return err


if __name__ == "__main__":
    out = {}
    for name, (m, r, pts) in {"F2_3": (2, 3, [0, 1, -1]), "F4_3": (4, 3, [0, 1, -1, 2, -2]),
                              "F2_5": (2, 5, [0, 1, -1, 2, -2])}.items():
        AT, G, BT = transforms(pts, m, r)
        e = check(AT, G, BT, m, r)
        nmul = (m + r - 1) ** 2 / m ** 2
        print(f"{name}: tile {m + r - 1}x{m + r - 1}, {r * r / nmul:.2f}x fewer multiplies than direct;  "
              f"max |winograd - direct| over random tiles {e:.1e}")
        out[name] = dict(m=m, r=r, n=m + r - 1, AT=[[float(v) for v in row] for row in AT.tolist()],
                         G=[[float(v) for v in row] for row in G.tolist()], BT=[[float(v) for v in row] for row in BT.tolist()])
    for name in out:
        print(name, "BT =", out[name]["BT"])
    json.dump(out, open("wino_matrices.json", "w"), indent=1)
