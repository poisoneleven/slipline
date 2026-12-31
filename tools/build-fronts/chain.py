"""Along a drive the corrections change slowly. Of each photo's candidates the ones are taken that go together best (Viterbi), then each pose is evened out with its neighbours'. chain.pkl {photo: c, R, dev (m, how far its own fit is from the neighbours'), n, seq, cluster}"""

from photos import *
import json, pickle, sys, collections, numpy as np
from scipy.spatial.transform import Rotation as Rot

fits, where = pickle.load(open(WORK + (sys.argv[1] if len(sys.argv) > 1 else "fits1.pkl"), "rb"))
P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
seq = collections.defaultdict(list)
for i, v in fits.items():
    if v:
        seq[(P[i]["sequence"], where[i][0])].append(i)


def cand(i, v):
    c0, p, f, m = v
    s = where[i][1]
    Q = Rot.from_rotvec(p[3:6]).as_matrix()
    return dict(c=c0 + p[:3], Q=Q, k=float(np.exp(p[6])), R=s["R"] @ Q.T, w=max(f[0] / m, 0.02), yaw=p[5])


def hand(a, i, j):
    """where the photo i would be if a is right for the photo j"""
    d = where[i][1]["c"] - where[j][1]["c"]
    return a["c"] + a["k"] * a["Q"] @ d


def cost(a, b, i, j):
    d = np.linalg.norm(where[i][1]["c"][:2] - where[j][1]["c"][:2])
    e = np.linalg.norm((hand(a, i, j) - b["c"])[:2])
    r = np.degrees(np.linalg.norm(Rot.from_matrix(a["Q"].T @ b["Q"]).as_rotvec()))
    return min(e / (0.2 + 0.06 * d), 5) + min(r / (0.8 + 0.1 * d), 3) + 0.5 * min(abs(np.log(a["k"] / b["k"])) / (0.01 + 0.002 * d), 2)


out = {}
rows = []
for (q, k), l in sorted(seq.items(), key=lambda x: -len(x[1])):
    l.sort(key=lambda i: P[i]["captured_at"])
    C = [[cand(i, v) for v in fits[i]] for i in l]
    best = [np.array([-14 * c["w"] for c in C[0]])]
    back = []
    for a in range(1, len(l)):
        T = np.array([[cost(x, y, l[a], l[a - 1]) for x in C[a - 1]] for y in C[a]])
        t = T + best[-1]
        back.append(t.argmin(1))
        best.append(t.min(1) - np.array([14 * c["w"] for c in C[a]]))
    s = [int(best[-1].argmin())]
    for b in back[::-1]:
        s.append(int(b[s[-1]]))
    s = s[::-1]
    got = [C[a][s[a]] for a in range(len(l))]
    at = np.array([where[i][1]["c"] for i in l])
    for a, i in enumerate(l):
        d = np.linalg.norm(at[:, :2] - at[a, :2], axis=1)
        near = [b for b in np.argsort(d)[:13] if d[b] < 32]
        H = np.array([hand(got[b], i, l[b]) for b in near])
        w = np.array([got[b]["w"] * np.exp(-((d[b] / 14) ** 2)) for b in near])
        m = H[0].copy()
        for _ in range(12):
            r = np.linalg.norm((H - m)[:, :2], axis=1)
            g = w / (1 + (r / 0.35) ** 2)
            m = (H * g[:, None]).sum(0) / g.sum()
        r = np.linalg.norm((H - m)[:, :2], axis=1)
        g = w / (1 + (r / 0.35) ** 2)
        Q = Rot.from_matrix([got[b]["Q"] for b in near]).mean(g).as_matrix()
        others = [b for b in range(len(near)) if near[b] != a]
        dev = float(np.linalg.norm((np.average(H[others], axis=0, weights=g[others]) - got[a]["c"])[:2])) if len(others) > 1 else 9.0
        out[i] = dict(
            c=m,
            R=where[i][1]["R"] @ Q.T,
            dev=dev,
            n=len(near),
            seq=q,
            cluster=k,
            own=got[a]["c"],
            spread=float(np.sqrt((g * r * r).sum() / g.sum())),
            k=got[a]["k"],
        )
        rows.append(dev)
    if len(l) > 8:
        v = np.array([out[i]["dev"] for i in l])
        print(
            q[:6],
            str(k)[-5:],
            len(l),
            "photos; first choice taken %.0f %%; own fit against neighbours, m:" % (100 * np.mean(np.array(s) == 0)),
            np.percentile(v, (25, 50, 75, 90)).round(2),
            "size",
            np.percentile([g["k"] for g in got], (10, 50, 90)).round(3),
        )
r = np.array(rows)
print(len(out), "photos; all:", np.percentile(r, (10, 25, 50, 75, 90)).round(2))
pickle.dump(out, open(WORK + "chain.pkl", "wb"))
best = pickle.load(open(WORK + "poses1.pkl", "rb"))["best"]
e = np.array([np.linalg.norm((best[i][0] - out[i]["c"])[:2]) for i in best if i in out])
s = np.array([best[i][2] for i in best if i in out])
print(
    "edges against chain (m):",
    np.percentile(e, (10, 25, 50, 75, 90)).round(2),
    "with good edges",
    np.percentile(e[s > 0.3], (10, 25, 50, 75, 90)).round(2),
    (s > 0.3).sum(),
)
