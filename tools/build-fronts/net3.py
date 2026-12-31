"""All photos, one lens for each phone, points of both methods. Groups grow out of what is known. joint3.pkl"""

from photos import *
from joint2 import *
import warnings

warnings.filterwarnings("ignore")
LENS = {d["name"][:4]: dict(d["lens"]) for d in DRIVES if d.get("lens")}
FISH = [d["name"][:4] for d in DRIVES if not d.get("lens")]


class NetAll(Net):
    def __init__(s, use=None):
        s.S = starts()
        if use:
            s.S = {i: v for i, v in s.S.items() if v["seq"][:4] in use}
        A = pickle.load(open(WORK + "pairs.pkl", "rb"))
        L = pickle.load(open(WORK + "lgpairs.pkl", "rb")) if os.path.exists(WORK + "lgpairs.pkl") else {}
        s.B = pickle.load(open(WORK + "walls1.pkl", "rb"))
        s.H = Hits(s.B)
        s.uv = {}
        s.ray = {}
        s.X = {}
        off_ = {}
        fish = [v["cam"] for v in s.S.values() if v["seq"][:4] in FISH]
        F = {k: float(np.median([c[k] for c in fish])) for k in ("focal", "k1", "k2")} if fish else {}
        s.ids = sorted({i for p in list(A) + list(L) for i in p} & set(s.S))
        for i in s.ids:
            q = s.S[i]["seq"][:4]
            c = s.S[i]["cam"] = dict(s.S[i]["cam"])
            if q in LENS:
                c.update(LENS[q])
            elif q in FISH:
                c.update(F)
            u = np.load(WORK + f"sift/{i}.npz")["uv"].astype(np.float32) if os.path.exists(WORK + f"sift/{i}.npz") else np.zeros((0, 2), np.float32)
            off_[i] = len(u)
            f = WORK + f"lgp/{i}.npz"
            if os.path.exists(f):
                u = np.concatenate([u, np.load(f)["uv"].astype(np.float32)])
            s.uv[i] = u
            s.ray[i] = rays_of(c, u)
        s.P = {}
        s.of = {i: [] for i in s.ids}
        for i, j in set(A) | set(L):
            if i not in s.of or j not in s.of:
                continue
            m, q = [], []
            if (i, j) in A:
                a, b = A[(i, j)]
                k = b < 0.8
                m.append(a[k])
                q.append(b[k])
            if (i, j) in L:
                a, b = L[(i, j)]
                m.append(a + np.array([off_[i], off_[j]]))
                q.append(0.88 - 0.3 * b)
            m, q = np.concatenate(m), np.concatenate(q)
            if len(m) < 10:
                continue
            s.P[(i, j)] = (m, q)
        for (i, j), (m, q) in s.P.items():
            s.of[i].append((j, m[:, 0], m[:, 1], q))
            s.of[j].append((i, m[:, 1], m[:, 0], q))
        s.pose = {i: (s.S[i]["c"], s.S[i]["R"]) for i in s.ids}
        for i in s.ids:
            s.trace(i)


if __name__ == "__main__":
    t = time.time()
    N = NetAll(NAMES)
    n = np.array([len(m) for m, _ in N.P.values()])
    print(len(N.ids), "photos", len(N.P), "pairs, points", np.percentile(n, (10, 50, 90)), round(time.time() - t, 1), "s")
