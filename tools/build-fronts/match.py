"""Which photos show the same things: pairs of neighbouring photos and their shared points: pairs.pkl {(i, j): (k, 2) numbers of points}"""

from photos import *
import sys, json, pickle, time, os, numpy as np, cv2
from multiprocessing import Pool

cv2.setNumThreads(1)
_c = {}


def load(i):
    if i not in _c:
        if len(_c) > 60:
            _c.pop(next(iter(_c)))
        z = np.load(WORK + f"sift/{i}.npz")
        d = z["d"].astype(np.float32)
        _c[i] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    return _c[i]


def one(a):
    i, j = a
    A, B = load(i), load(j)
    if len(A) < 50 or len(B) < 50:
        return a, None
    D = A @ B.T
    k = D.argmax(1)
    n = np.arange(len(A))
    best = D[n, k].copy()
    D[n, k] = -1
    second = D.max(1)
    D[n, k] = best
    back = D.argmax(0)
    q = np.sqrt(np.maximum(1 - best, 0) / np.maximum(1 - second, 1e-6))
    ok = (q < 0.84) & (back[k] == n)
    return a, (np.c_[n[ok], k[ok]].astype(np.int32), q[ok].astype(np.float32)) if ok.sum() >= 12 else None


if __name__ == "__main__":
    from starts import starts

    S = starts()
    ids = [i for i in S if os.path.exists(WORK + f"sift/{i}.npz")]
    C = np.array([S[i]["c"][:2] for i in ids])
    F = np.array([S[i]["R"][2, :2] for i in ids])
    F /= np.linalg.norm(F, axis=1)[:, None] + 1e-9
    seq = np.array([S[i]["seq"] for i in ids])
    ball = np.array([S[i]["cam"]["projection_type"] in ("spherical", "equirectangular") for i in ids])
    pairs = set()
    for a in range(len(ids)):
        d = np.linalg.norm(C - C[a], axis=1)
        f = F @ F[a]
        ok = (d < 38) & ((f > 0.2) | ball | ball[a])
        ok[a] = False
        cost = d + 8 * (1 - f) * (~(ball | ball[a]))
        k = np.flatnonzero(ok)
        k = k[np.argsort(cost[k])]
        for l in (k[seq[k] == seq[a]][:7], k[seq[k] != seq[a]][:14]):
            for b in l:
                pairs.add((min(a, b), max(a, b)))
    pairs = sorted((ids[a], ids[b]) for a, b in pairs)
    print(len(ids), "photos", len(pairs), "pairs", flush=True)
    t = time.time()
    out = {}
    n_ = 0
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for a, m in p.imap_unordered(one, pairs, chunksize=24):
            if m is not None:
                out[a] = m
            n_ += 1
            if n_ % 400 == 0:
                print(n_, round(time.time() - t), "s", flush=True)
    pickle.dump(out, open(WORK + "pairs.pkl", "wb"))
    n = np.array([len(v[0]) for v in out.values()])
    print(len(out), "pairs share something; points", np.percentile(n, (10, 50, 90)), round(time.time() - t), "s")
