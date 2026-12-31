"""Points on all surfaces of the survey near the lap (walls, roofs, ground), with their directions: surf1.npz"""

from photos import *
import sys, pickle, time, numpy as np, shapely

import heights_official as ho
from mesh import triangulate
import shapely.geometry as sg
from common import E0, N0

t0 = time.time()
rng = np.random.default_rng(1)
B = pickle.load(open(WORK + "walls1.pkl", "rb"))
lap = np.load(WORK + "route.npz")["p"]
line = sg.LineString(np.vstack([lap, lap[:1]]))
shapely.prepare(line)
P, N, K = [], [], []


def tris(r):
    n = np.cross(r, np.roll(r, -1, 0)).sum(0)
    n /= np.linalg.norm(n) + 1e-12
    u = np.cross(n, [0, 0, 1.0])
    u = np.array([1.0, 0, 0]) if np.linalg.norm(u) < 1e-3 else u / np.linalg.norm(u)
    v = np.cross(n, u)
    o = r[0]
    p = sg.Polygon(np.c_[(r - o) @ u, (r - o) @ v])
    p = p if p.is_valid else p.buffer(0)
    t = triangulate(p)
    t = np.asarray(t).reshape(-1, 3, 2)
    return o + t[..., :1] * u + t[..., 1:] * v, n


for i, (g, d) in enumerate(B):
    if line.distance(g) > 60:
        continue
    for kind, rings in ((1, d["walls"]), (2, d["roofs"])):
        for r in rings:
            try:
                t, n = tris(r)
            except Exception:
                continue
            if not len(t):
                continue
            a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
            m = rng.poisson(a * 4)
            k = np.repeat(np.arange(len(t)), m)
            if not len(k):
                continue
            f = rng.random((len(k), 2))
            s = f.sum(1) > 1
            f[s] = 1 - f[s]
            q = t[k, 0] + f[:, :1] * (t[k, 1] - t[k, 0]) + f[:, 1:] * (t[k, 2] - t[k, 0])
            P.append(q)
            N.append(np.broadcast_to(n, q.shape))
            K.append(np.full(len(q), kind))
x0, y0 = lap.min(0) - 80
x1, y1 = lap.max(0) + 80
h, X0, Y0 = ho.read((x0, y0, x1, y1))
print("ground", h.shape, X0, Y0, "unknown", np.isnan(h).mean().round(3))
np.save(WORK + "dgm1.npy", h.astype(np.float32))
gx, gy = np.gradient(np.nan_to_num(h, nan=140.0))
ix, iy = np.indices(h.shape)
near = shapely.dwithin(line, shapely.points(X0 + ix[::4, ::4], Y0 + iy[::4, ::4]), 45)
near = np.repeat(np.repeat(near, 4, 0), 4, 1)[: h.shape[0], : h.shape[1]] & ~np.isnan(h)
q = np.c_[X0 + ix[near], Y0 + iy[near], h[near]]
n = np.c_[-gx[near], -gy[near], np.ones(near.sum())]
n /= np.linalg.norm(n, axis=1)[:, None]
P.append(q)
N.append(n)
K.append(np.zeros(len(q), int))
P = np.concatenate(P)
N = np.concatenate(N)
K = np.concatenate(K)
np.savez(WORK + "surf1.npz", p=P, n=N.astype(np.float32), k=K.astype(np.int8), x0=X0, y0=Y0)
print(len(P), "points", np.bincount(K), round(time.time() - t0, 1), "s")
