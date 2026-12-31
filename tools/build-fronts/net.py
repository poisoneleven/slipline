"""All photos together. Points that two photos share lie on a wall or roof of the survey: the line of sight of one photo is followed to the surface and seen from the other one. Each photo's pose is moved until these fit, together with the edges of the houses; round after round. net.pkl"""

from photos import *
import sys, pickle, time, os, json, numpy as np, cv2
from cam import *
from starts import starts
from scipy.spatial.transform import Rotation as Rot
from multiprocessing import Pool

cv2.setNumThreads(1)


def rays_of(cam, uv):
    """pixels -> directions in the camera's axes (the inverse of project)"""
    w, h = cam["width"], cam["height"]
    big = max(w, h)
    f = cam.get("focal", cam.get("focal_x", 0.85))
    k1, k2 = cam.get("k1", 0), cam.get("k2", 0)
    t = cam["projection_type"]
    if t in ("spherical", "equirectangular"):
        lon = (uv[:, 0] / w - 0.5) * 2 * np.pi
        lat = (0.5 - uv[:, 1] / h) * np.pi
        return np.c_[np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)]
    a = (uv[:, 0] - w / 2) / big / f
    b = (uv[:, 1] - h / 2) / big / f
    r = np.hypot(a, b)
    if t == "fisheye":
        th = r.copy()
        for _ in range(8):
            th = th - (th * (1 + th * th * (k1 + th * th * k2)) - r) / (1 + th * th * (3 * k1 + 5 * th * th * k2))
        s = np.where(r > 1e-9, np.sin(th) / np.maximum(r, 1e-9), 1)
        return np.c_[a * s, b * s, np.cos(th)]
    q = r.copy()
    for _ in range(10):
        q = q - (q * (1 + q * q * (k1 + q * q * k2)) - r) / (1 + q * q * (3 * k1 + 5 * q * q * k2))
    s = np.where(r > 1e-9, q / np.maximum(r, 1e-9), 1)
    d = np.c_[a * s, b * s, np.ones(len(a))]
    return d / np.linalg.norm(d, axis=1)[:, None]


class Hits:
    """all walls and roofs near the lap: where does a line of sight end?"""

    def __init__(s, B):
        s.sc = Scene(B)
        t = s.sc.t
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        s.n = n / np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)

    def __call__(s, o, d, far=75.0):
        r = s.sc.scene.run(np.broadcast_to(o, d.shape).astype(np.float32).copy(), d.astype(np.float32), output=True)
        k = r["primID"]
        t = r["tfar"].astype(float)
        ok = (k >= 0) & (t < far) & (t > 1.5)
        k = np.maximum(k, 0)
        c = -(s.n[k] * d).sum(1)
        ok &= c > 0.13
        X = np.where(ok[:, None], o + d * np.where(ok, t, 0)[:, None], np.nan)
        return X


def basis(r):
    a = np.where(np.abs(r[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    t1 = np.cross(a, r)
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    return t1, np.cross(r, t1)


def off(c, R, X, r):
    """angle between where X should be seen and the ray (rad)"""
    y = (X - c) @ R.T
    y /= np.linalg.norm(y, axis=1)[:, None]
    return np.linalg.norm(np.cross(y, r), axis=1) + np.where((y * r).sum(1) < 0, 3, 0)


def refine(c, R, X, r, w, sig=(0.02, 0.008, 0.004, 0.0025), n=5, prior=None):
    """robust fit of a pose to points X seen along rays r"""
    t1, t2 = basis(r)
    c0, R0 = c.copy(), R.copy()
    for s in sig:
        for _ in range(n):
            y = (X - c) @ R.T
            L = np.linalg.norm(y, axis=1)
            d = y / L[:, None]
            e1, e2 = (t1 * d).sum(1), (t2 * d).sum(1)
            q = w / (1 + ((e1 * e1 + e2 * e2) / s**2)) ** 2 * ((d * r).sum(1) > 0)
            A = np.zeros((6, 6))
            b = np.zeros(6)
            for t, e in ((t1, e1), (t2, e2)):
                g = (t - d * e[:, None]) / L[:, None]  # d e / d y
                J = np.c_[-g @ R, np.cross(y, g)]  # shift of c, rotation from the left
                A += (J * q[:, None]).T @ J
                b -= (J * q[:, None]).T @ e
            A += np.diag([1e-7 * q.sum()] * 3 + [1e-7 * q.sum()] * 3) + np.eye(6) * 1e-12
            x = np.linalg.solve(A, b)
            c = c + np.clip(x[:3], -1, 1)
            R = Rot.from_rotvec(np.clip(x[3:], -0.2, 0.2)).as_matrix() @ R
    return c, R


def ransac(X, r, w, rng, n=260, tol=0.009, guess=None):
    """a pose out of points and rays, however wrong the start: three points at a time"""
    best = (0, None, None)
    N = len(X)
    p = w / w.sum()
    cand = [] if guess is None else list(guess)

    def rate(c, R):
        e = off(c, R, X, r)
        return float((w * np.maximum(0, 1 - (e / tol) ** 2)).sum())

    for c, R in cand:
        s = rate(c, R)
        if s > best[0]:
            best = (s, c, R)
    for _ in range(n):
        k = rng.choice(N, 3, replace=False, p=p)
        q = r[k]
        m = q.sum(0)
        m /= np.linalg.norm(m) + 1e-9
        if (q @ m).min() < 0.35:
            continue
        a = np.linalg.norm(np.cross(X[k[1]] - X[k[0]], X[k[2]] - X[k[0]]))
        if a < 0.5:
            continue
        ax = np.cross(m, [0, 0, 1.0])
        s = np.linalg.norm(ax)
        T = np.eye(3) if s < 1e-9 else Rot.from_rotvec(ax / s * np.arctan2(s, m[2])).as_matrix()
        v = q @ T.T
        try:
            ok, rv, tv = cv2.solveP3P(X[k].reshape(-1, 1, 3) - X[k[0]], (v[:, :2] / v[:, 2:]).reshape(-1, 1, 2), np.eye(3), None, cv2.SOLVEPNP_AP3P)
        except cv2.error:
            continue
        for a_, b_ in zip(rv, tv):
            R = T.T @ cv2.Rodrigues(a_)[0]
            c = -R.T @ (T.T @ b_.ravel()) + X[k[0]]
            s = rate(c, R)
            if s > best[0]:
                best = (s, c, R)
    return best


class Net:
    def __init__(s):
        s.S = starts()
        s.P = pickle.load(open(WORK + "pairs.pkl", "rb"))
        s.B = pickle.load(open(WORK + "walls1.pkl", "rb"))
        s.H = Hits(s.B)
        s.ids = sorted({i for p in s.P for i in p} & set(s.S))
        s.ray = {}
        s.X = {}
        s.of = {i: [] for i in s.ids}
        for i in s.ids:
            uv = np.load(WORK + f"sift/{i}.npz")["uv"]
            s.ray[i] = rays_of(s.S[i]["cam"], uv)
        for (i, j), (m, q) in s.P.items():
            if i in s.of and j in s.of:
                s.of[i].append((j, m[:, 0], m[:, 1], q))
                s.of[j].append((i, m[:, 1], m[:, 0], q))
        s.pose = {i: (s.S[i]["c"], s.S[i]["R"]) for i in s.ids}
        for i in s.ids:
            s.trace(i)

    def trace(s, i):
        c, R = s.pose[i]
        s.X[i] = s.H(c, s.ray[i] @ R)

    def seen(s, j, only=None):
        """what the neighbours know about the points of photo j: places, rays, how sure, from which photo"""
        X, r, w, f = [], [], [], []
        for n, (i, a, b, q) in enumerate(s.of[j]):
            if only is not None and i not in only:
                continue
            x = s.X[i][b]
            ok = np.isfinite(x[:, 0])
            if ok.sum() < 6:
                continue
            X.append(x[ok])
            r.append(s.ray[j][a[ok]])
            w.append(np.clip((0.88 - q[ok]) / 0.3, 0.05, 1))
            f.append(np.full(ok.sum(), n))
        if not X:
            return None
        return np.concatenate(X), np.concatenate(r), np.concatenate(w), np.concatenate(f)

    def agree(s, j, only=None, tol=0.008):
        """with how many neighbours a photo's pose agrees, and how well"""
        v = s.seen(j, only)
        if v is None:
            return [], 0, 0
        X, r, w, f = v
        e = off(*s.pose[j], X, r) < tol
        n = np.bincount(f, minlength=len(s.of[j]))
        g = np.bincount(f, e, minlength=len(s.of[j]))
        good = [s.of[j][k][0] for k in np.flatnonzero((g >= 14) & (g > 0.33 * n))]
        return good, int(g.sum()), len(X)


if __name__ == "__main__":
    t = time.time()
    N = Net()
    print(len(N.ids), "photos in the net,", len(N.P), "pairs", round(time.time() - t, 1), "s")
    a = {i: N.agree(i) for i in N.ids}
    n = np.array([len(a[i][0]) for i in N.ids])
    print("agree with how many others:", np.bincount(n)[:14])
    sc = np.array([N.S[i]["score"] for i in N.ids])
    for lo, hi in ((0, 0.01), (0.01, 0.2), (0.2, 0.24), (0.24, 0.28), (0.28, 0.32), (0.32, 0.6)):
        k = (sc >= lo) & (sc < hi)
        print("edges %.2f-%.2f: %d photos, agree with others %.0f %%" % (lo, hi, k.sum(), 100 * (n[k] > 0).mean() if k.any() else 0))
