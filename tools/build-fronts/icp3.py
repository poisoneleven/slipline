"""Each photo on its own: the points around it are fitted to the survey's surfaces from many starts; along a drive the shifts must go together. cams.pkl {photo: centre, rotation (world to camera), camera, how good}"""

from photos import *
import pickle, time, sys, numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from multiprocessing import Pool

S = np.load(WORK + "surf1.npz")
T = cKDTree(S["p"])
SN = S["n"].astype(float)
SP = S["p"]
SK = S["k"]
H = np.load(WORK + "dgm1.npy")
X0, Y0 = float(S["x0"]), float(S["y0"])
SIG = np.array([6.0, 6.0, 1.0, np.radians(3), np.radians(3), np.radians(4), 0.16])  # how far from the start one believes in: shift (m), tilt, turn, size


def ground(xy):
    i = np.clip(np.round(np.asarray(xy) - (X0, Y0)).astype(int), 0, np.array(H.shape) - 1)
    return H[i[..., 0], i[..., 1]]


def icp(P, p, rounds, w=None):
    """P (n,3) relative to the camera's start, p = [shift 3, rotation vector 3, log size] and the start itself; points to planes"""
    c, p = p[0], p[1].copy()
    info = None
    for sig, n in rounds:
        for _ in range(n):
            R = Rot.from_rotvec(p[3:6]).as_matrix()
            y = np.exp(p[6]) * P @ R.T
            q = y + c + p[:3]
            D, I = T.query(q, distance_upper_bound=2.0 * sig)
            ok = np.isfinite(D)
            if ok.sum() < 20:
                return None
            nn = SN[I[ok]]
            e = ((SP[I[ok]] - q[ok]) * nn).sum(1)
            yy = y[ok]
            g = np.exp(-((e / sig) ** 2) - (D[ok] / (1.4 * sig)) ** 2) / 0.15**2
            J = np.c_[nn, np.cross(yy, nn), (nn * yy).sum(1)]
            A = (J * g[:, None]).T @ J + np.diag(1 / SIG**2)
            p = p + np.linalg.solve(A, (J * g[:, None]).T @ e - p / SIG**2)
            p[3:6] = np.clip(p[3:6], -0.16, 0.16)
            p[6] = np.clip(p[6], -0.5, 0.35)
        g = g * 0.15**2
        info = (
            float(g.sum() - 0.5 * (p * p / SIG**2).sum()),
            float(np.sqrt((g * e * e).sum() / max(g.sum(), 1e-9))),
            float(g.sum() / len(P)),
            float(g[SK[I[ok]] == 1].sum()),
        )
    return p, info


def job(a):
    s, Q = a
    c = s["c"].copy()
    if not (X0 + 5 < c[0] < X0 + H.shape[0] - 5 and Y0 + 5 < c[1] < Y0 + H.shape[1] - 5):
        return s["id"], []
    c[2] = ground(c[:2]) + 1.45
    P = Q - s["c"]
    P = P[(np.linalg.norm(P[:, :2], axis=1) < 42)]
    if len(P) < 40:
        return s["id"], []
    if len(P) > 900:
        P = P[np.random.default_rng(0).choice(len(P), 900, replace=False)]
    got = []
    for dx, dy in ((0, 0), (-5, 0), (5, 0), (0, -5), (0, 5), (-4, -4), (4, 4), (-4, 4), (4, -4)):
        for z in (-0.30, -0.18, -0.07, 0.05, 0.16):
            r = icp(P[:500], (c, np.array([dx, dy, 0, 0, 0, 0, z])), ((2.0, 4), (1.0, 4)))
            if r:
                got.append(r)
    got.sort(key=lambda r: -r[1][0])
    out = []
    for p, i in got:
        if any(np.linalg.norm(p[:2] - q[:2]) < 0.8 for q, _ in out):
            continue
        r = icp(P, (c, p), ((0.6, 6), (0.3, 8)))
        if r and not any(np.linalg.norm(r[0][:2] - q[:2]) < 0.4 for q, _ in out):
            out.append(r)
        if len(out) >= 6:
            break
    return s["id"], [(c, p, i, len(P)) for p, i in out]


if __name__ == "__main__":
    # again for all photos of the clouds whose own fits do not go together
    import json

    t0 = time.time()
    fits, where = pickle.load(open(WORK + "fits1.pkl", "rb"))
    ch = pickle.load(open(WORK + "chain.pkl", "rb"))
    near = json.load(open(WORK + "near1.json"))
    O = {k: Q for k, Q, c, sh in pickle.load(open(WORK + "clouds.pkl", "rb"))}
    dev = {}
    for i, v in ch.items():
        dev.setdefault((v["seq"], v["cluster"]), []).append(v["dev"])
    good = {k for k, v in dev.items() if np.median(v) < 0.25 and len(v) > 4}
    P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
    todo = [i for i in near if i in where and (P[i]["sequence"], where[i][0]) not in good]
    print(len(good), "drives are good,", len(todo), "photos again", flush=True)
    n = 0
    with Pool(4) as p:
        for i, v in p.imap_unordered(job, [(where[i][1], O[where[i][0]]) for i in todo], chunksize=2):
            n += 1
            if v:
                fits[i] = v
            if n % 60 == 0:
                print(n, round(time.time() - t0), "s", flush=True)
    pickle.dump((fits, where), open(WORK + "fits2.pkl", "wb"))
    print(sum(bool(v) for v in fits.values()), "with a fit", round(time.time() - t0), "s")
