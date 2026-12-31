"""Where each photo near the lap was taken, as far as known so far: {photo: c, R (world to camera), cam, seq, score, how}"""

from photos import *
import json, pickle, os, sys, numpy as np


def starts():
    P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
    near = set(json.load(open(WORK + "near2.json")))
    O = pickle.load(open(WORK + "clouds.pkl", "rb"))
    H = np.load(WORK + "dgm1.npy")
    z = np.load(WORK + "surf1.npz")
    X0, Y0 = float(z["x0"]), float(z["y0"])
    out = {}
    seqs = {}
    g = lambda c: H[int(np.clip(round(c[0] - X0), 0, H.shape[0] - 1)), int(np.clip(round(c[1] - Y0), 0, H.shape[1] - 1))]
    for k, Q, col, sh in sorted(O, key=lambda o: -len(o[1])):
        for s in sh:
            i = s["id"]
            if i and i in near and i not in out:
                c = s["c"].copy()
                c[2] = g(c) + 1.6
                out[i] = dict(c=c, R=s["R"], cam=s["cam"], seq=P[i]["sequence"], score=0.0, how="cloud", cluster=k)
    f = WORK + "poses1.pkl"
    if os.path.exists(f):
        for i, b in pickle.load(open(f, "rb"))["best"].items():
            if i in out:
                out[i].update(c=b[0], R=b[1], score=b[2], how="edges")
    f = WORK + "fits1.pkl"
    if os.path.exists(f):
        from scipy.spatial.transform import Rotation as Rot

        for i, v in pickle.load(open(f, "rb"))[0].items():
            if i in out and out[i]["how"] == "cloud" and v:
                c0, p, q, m = v[0]
                out[i].update(c=c0 + p[:3], R=out[i]["R"] @ Rot.from_rotvec(p[3:6]).as_matrix().T, how="points")
    return out


if __name__ == "__main__":
    import collections

    S = starts()
    print(len(S), collections.Counter(v["how"] for v in S.values()))
    print(collections.Counter(v["seq"][:6] for v in S.values()).most_common(12))
