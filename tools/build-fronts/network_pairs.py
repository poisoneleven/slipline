"""The network's points for the drives that matter, and what neighbours share: lgp/<photo>.npz, lgpairs.pkl {(i,j): ((k,2) point numbers, sure)}"""

from photos import *
import sys, os, time, json, pickle, numpy as np
from multiprocessing import Pool
from network import *
from starts import starts


def ex(i):
    f = WORK + f"lgp/{i}.npz"
    if not os.path.exists(f):
        k, d, s = points(i, side=832, most=1300)
        np.savez(f, uv=k, d=(d * 127).round().astype(np.int8), size=s)
    return i


_c = {}


def load(i):
    if i not in _c:
        if len(_c) > 24:
            _c.pop(next(iter(_c)))
        z = np.load(WORK + f"lgp/{i}.npz")
        d = z["d"].astype(np.float32)
        _c[i] = (z["uv"], d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6), tuple(z["size"]))
    return _c[i]


def pr(a):
    i, j = a
    A, B = load(i), load(j)
    if len(A[0]) < 40 or len(B[0]) < 40:
        return a, None
    m, s = same(A, B)
    return a, ((m.astype(np.int32), s.astype(np.float32)) if len(m) >= 10 else None)


if __name__ == "__main__":
    os.makedirs(WORK + "lgp", exist_ok=True)
    t = time.time()
    P = {q["id"]: q for q in json.load(open(WORK + "photos.json"))}
    S = starts()
    J = pickle.load(open(WORK + "joint.pkl", "rb"))["pose"]
    ids = [i for i in S if S[i]["seq"][:4] in NAMES]
    from scipy.spatial import cKDTree

    lap = np.load(WORK + "route.npz")["p"]
    T = cKDTree(lap)
    at = {i: T.query((J[i][0] if i in J else S[i]["c"])[:2]) for i in ids}
    ids = [i for i in ids if at[i][0] < 24]
    ids.sort(key=lambda i: (S[i]["seq"], P[i]["captured_at"]))
    print(len(ids), "photos", flush=True)
    with Pool(4) as p:
        for n, i in enumerate(p.imap_unordered(ex, ids, chunksize=2)):
            if n % 80 == 79:
                print(n + 1, round(time.time() - t), "s", flush=True)
        c = {i: (J[i][0] if i in J else S[i]["c"])[:2] for i in ids}
        ahead = {i: (J[i][1] if i in J else S[i]["R"])[2, :2] for i in ids}
        todo = set()
        for a, i in enumerate(ids):
            for b in (1, 2, 3):
                if a + b < len(ids) and S[ids[a + b]]["seq"] == S[i]["seq"] and np.linalg.norm(c[i] - c[ids[a + b]]) < 40:
                    todo.add((i, ids[a + b]))
            # other drives: near, and looking about the same way
            l = [j for j in ids if S[j]["seq"] != S[i]["seq"] and np.linalg.norm(c[i] - c[j]) < 24]
            v = ahead[i] / (np.linalg.norm(ahead[i]) + 1e-9)
            l = [j for j in l if ahead[j] @ v / (np.linalg.norm(ahead[j]) + 1e-9) > 0.45]
            l.sort(key=lambda j: np.linalg.norm(c[i] - c[j]))
            for j in l[:4]:
                todo.add((min(i, j), max(i, j)))
        todo = sorted(todo, key=lambda a: (ids.index(a[0])))
        print(len(todo), "pairs", round(time.time() - t), "s", flush=True)
        out = {}
        for n, (a, m) in enumerate(p.imap(pr, todo, chunksize=6)):
            if m:
                out[a] = m
            if n % 200 == 199:
                print(n + 1, round(time.time() - t), "s", flush=True)
                pickle.dump(out, open(WORK + "lgpairs.pkl", "wb"))
    pickle.dump(out, open(WORK + "lgpairs.pkl", "wb"))
    print("done", len(out), "pairs share something, points", np.percentile([len(m) for m, _ in out.values()], (10, 50, 90)), round(time.time() - t), "s")
