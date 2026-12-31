"""The walls that can be seen from the new lap: which.pkl [(building, wall, share seen, closest metre, distance, side)]"""

from photos import *
import sys, pickle, time, numpy as np
from cam import *
from front import Wall
from scipy.spatial import cKDTree

t = time.time()
B = pickle.load(open(WORK + "walls1.pkl", "rb"))
p = np.load(WORK + "route.npz")["p"]
S = Scene(B)
H = np.load(WORK + "dgm1.npy")
z = np.load(WORK + "surf1.npz")
X0, Y0 = float(z["x0"]), float(z["y0"])
g = lambda q: H[np.clip(np.round(q[..., 0] - X0).astype(int), 0, H.shape[0] - 1), np.clip(np.round(q[..., 1] - Y0).astype(int), 0, H.shape[1] - 1)]
at = np.arange(0, len(p), 5)
eye = np.c_[p[at], g(p[at]) + 3.4]
tree = cKDTree(eye[:, :2])
out = []
all_ = 0
for i, (gm, d) in enumerate(B):
    for j, r in enumerate(d["walls"]):
        try:
            w = Wall(r)
        except Exception:
            continue
        if not np.isfinite(w.n).all() or abs(w.n[2]) > 0.3 or w.L < 0.8 or w.H < 1.2 or w.L * w.H < 3:
            continue
        k = tree.query_ball_point(w.mid[:2], 95)
        if not k:
            continue
        k = np.array(k)
        f = (eye[k] - w.mid) @ w.n
        k = k[f > 0.5]
        if not len(k):
            continue
        all_ += 1
        G, a, b = w.grid(min(1.0, 40 / max(w.L, w.H)))
        m = w.inside(a, b)
        P = G[m] + w.n * 0.06
        if not len(P):
            continue
        P = P[np.linspace(0, len(P) - 1, min(len(P), 24)).astype(int)]
        k = k[np.argsort(np.linalg.norm(eye[k] - w.mid, axis=1))][:26]
        o = np.repeat(eye[k], len(P), 0)
        q = np.tile(P, (len(k), 1))
        see = S.free(o, q, 0.1).reshape(len(k), len(P))
        if see.any(0).mean() < 0.08:
            continue
        # how large it gets: solid angle, best over the places
        D = np.linalg.norm(eye[k] - w.mid, axis=1)
        c = ((eye[k] - w.mid) @ w.n) / D
        big = see.mean(1) * c * w.L * w.H / D**2
        n = big.argmax()
        if big[n] < 0.004:
            continue
        out.append((i, j, float(see.any(0).mean()), int(at[k[n]]), float(D.min()), float(big[n]), float(w.L), float(w.H)))
a = np.array([o[2:] for o in out])
print(
    all_,
    "walls face the lap,",
    len(out),
    "are seen; area",
    round((a[:, 4] * a[:, 5]).sum()),
    "m2; distance",
    np.percentile(a[:, 2], (10, 50, 90)).round(1),
    "width",
    np.percentile(a[:, 4], (10, 50, 90)).round(1),
    len({o[0] for o in out}),
    "buildings",
    round(time.time() - t, 1),
    "s",
)
pickle.dump(out, open(WORK + "which.pkl", "wb"))
