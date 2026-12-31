"""How bright and how tinted each photo is, by what it shows of the road (asphalt is grey and about as dark everywhere). tone.pkl {photo: ...}"""

from photos import *
import sys, pickle, json, time, numpy as np, cv2, masks
from multiprocessing import Pool

cv2.setNumThreads(1)


def one(i):
    a = cv2.imread(WORK + f"img/{i}.jpg", cv2.IMREAD_REDUCED_COLOR_8 | cv2.IMREAD_IGNORE_ORIENTATION).astype(np.float32)
    h, w = a.shape[:2]
    l = (a / 255) ** 2.2
    ar = masks.areas(i)
    out = {}
    for n, k in (
        ("road", ("construction--flat--road",)),
        ("walk", ("construction--flat--sidewalk",)),
        ("house", ("construction--structure--building",)),
        ("sky", ("nature--sky",)),
        ("green", ("nature--vegetation", "nature--terrain")),
    ):
        m = masks.mask(i, w, h, k, ar)
        if n in ("road", "walk"):
            m &= ~masks.mask(i, w, h, ("object", "marking", "human", "void--ego", "void--car"), ar)
        m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        out[n] = (float(m.mean()), np.percentile(l[m], (20, 50, 80, 95), axis=0) if m.sum() > 60 else None)
    return i, out


if __name__ == "__main__":
    ids = json.load(open(WORK + "near2.json"))
    t = time.time()
    with Pool(4) as p:
        T = dict(p.imap_unordered(one, ids, chunksize=8))
    pickle.dump(T, open(WORK + "tone.pkl", "wb"))
    print(len(T), round(time.time() - t, 1), "s")
    P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
    import collections

    by = collections.defaultdict(list)
    for i in ids:
        by[P[i]["sequence"][:4]].append(i)
    y = np.array([0.07, 0.72, 0.21])
    for q, l in sorted(by.items(), key=lambda x: -len(x[1]))[:10]:
        for n in ("road", "walk", "house", "sky"):
            v = [T[i][n][1] for i in l if T[i][n][1] is not None and T[i][n][0] > 0.02]
            if v:
                v = np.array(v)
                L = v[:, 1] @ y
                H = v[:, 3] @ y
                print(
                    q,
                    "%-5s" % n,
                    len(v),
                    "brightness 10/50/90 %%: %.3f %.3f %.3f" % tuple(np.percentile(L, (10, 50, 90))),
                    "bright end %.2f %.2f %.2f" % tuple(np.percentile(H, (10, 50, 90))),
                    "red/green %.2f blue/green %.2f" % (np.median(v[:, 1, 2] / v[:, 1, 1]), np.median(v[:, 1, 0] / v[:, 1, 1])),
                )
