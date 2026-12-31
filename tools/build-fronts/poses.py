"""The pose of every photo. Starts: the photo's own fits to the survey, the fit of its whole cloud, and what its neighbours in the drive needed; each is snapped to the picture, the best is kept, and handed on to the neighbours until nothing gets better. poses1.pkl"""

from photos import *
import sys, pickle, time, os, json, numpy as np
from cam import *
from snap import Photo, snap, SIZE
from icp2 import *
import icp2
from scipy.spatial.transform import Rotation as Rot
from multiprocessing import Pool

O = pickle.load(open(WORK + "clouds.pkl", "rb"))
O.sort(key=lambda o: -len(o[1]))
B = pickle.load(open(WORK + "walls1.pkl", "rb"))
CEN = np.array([b[0].centroid.coords[0] for b in B])
fits, where = pickle.load(open(WORK + "fits1.pkl", "rb")) if os.path.exists(WORK + "fits1.pkl") else ({}, {})
_S = {}


def scene(c):
    k = (int(c[0] // 60), int(c[1] // 60))
    if k not in _S:
        if len(_S) > 6:
            _S.pop(next(iter(_S)))
        m = (np.array(k) + 0.5) * 60
        near = [b for b, q in zip(B, CEN) if np.abs(q - m).max() < 130]
        _S[k] = (near, Scene(near)) if near else (near, None)
    return _S[k]


def work(a):
    """a photo and its starts (centre, rotation) -> the best pose"""
    i, cam, starts = a
    best = None
    t = time.time()
    ph = None
    for tag, C, R in starts:
        near, S = scene(C)
        if S is None:
            continue
        if ph is None:
            ph = Photo(i, cam)
        E, K = edges(near, C)
        if not len(E):
            continue
        try:
            r = snap(ph, E, K, S, C, R, cam)
        except Exception as e:
            r = None
        if r and np.linalg.norm(r[4][:2]) < 5 and (best is None or r[2] > best[2]):
            best = (r[0], r[1], r[2], r[3], tag)
    return i, best


def main():
    t0 = time.time()
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
    F = WORK + "poses1.pkl"
    st = pickle.load(open(F, "rb")) if os.path.exists(F) else dict(best={}, done=set())
    shots = {}
    order = {}
    NEAR = set(json.load(open(WORK + "near1.json")))
    for k, Q, col, sh in O:
        for s in sh:
            if s["id"] and s["id"] not in shots and s["id"] in NEAR:
                shots[s["id"]] = s
    P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
    seq = {}
    for i in shots:
        seq.setdefault((shots[i]["cluster"], P[i]["sequence"]), []).append(i)
    for l in seq.values():
        l.sort(key=lambda i: P[i]["captured_at"])
    nb = {}
    for l in seq.values():
        for a, i in enumerate(l):
            nb[i] = [l[b] for b in (a - 1, a + 1, a - 2, a + 2) if 0 <= b < len(l)]

    def first(i):
        s = shots[i]
        out = []
        for j, (c0, p, f, m) in enumerate(fits.get(i, [])[:3]):
            out.append(("own%d" % j, c0 + p[:3], s["R"] @ Rot.from_rotvec(p[3:6]).as_matrix().T))
        return out

    def handed(i, j):
        """what the neighbour j needed, applied to i"""
        si, sj = shots[i], shots[j]
        C, R = st["best"][j][:2]
        T = R.T @ sj["R"]
        return ("from " + j, C + T @ (si["c"] - sj["c"]), si["R"] @ T.T)

    with Pool(4) as pool:
        for turn in range(6):
            jobs = []
            for i in shots:
                a = [] if ("first", i) in st["done"] else first(i)
                for j in nb[i]:
                    if (
                        j in st["best"]
                        and st["best"][j][2] > 0.26
                        and (i not in st["best"] or st["best"][j][2] > st["best"][i][2] - 0.06)
                        and (i, j, round(st["best"][j][2], 3)) not in st["done"]
                    ):
                        a.append(handed(i, j))
                        st["done"].add((i, j, round(st["best"][j][2], 3)))
                if a:
                    jobs.append((i, shots[i]["cam"], a))
                    st["done"].add(("first", i))
            if not jobs:
                break
            jobs.sort(key=lambda j: (j[2][0][1][0] // 60, j[2][0][1][1] // 60))
            n = 0
            for i, b in pool.imap_unordered(work, jobs, chunksize=3):
                if b and (i not in st["best"] or b[2] > st["best"][i][2] + 0.004):
                    st["best"][i] = b
                    n += 1
            v = np.array([b[2] for b in st["best"].values()])
            print(
                "round",
                turn,
                len(jobs),
                "photos tried,",
                n,
                "better; poses",
                len(v),
                "scores",
                np.percentile(v, (10, 25, 50, 75, 90)).round(3),
                round(time.time() - t0),
                "s",
                flush=True,
            )
            pickle.dump(st, open(F, "wb"))
            if time.time() - t0 > limit:
                break


if __name__ == "__main__":
    main()
