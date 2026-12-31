"""Like joint.py, and the focal length of each group of photos (one phone, one drive) is worked out along with the poses"""

from photos import *
from joint import *


@nb.njit(cache=True)
def build2(I, J, ri, rj, di, dj, X, n, t, w, c, R, gr, s, H, b, stat, M6):
    m = len(I)
    for q in range(m):
        if t[q] <= 0:
            continue
        i = I[q]
        j = J[q]
        r = rj[q]
        dx = X[q] - c[j]
        Rj = R[j]
        y = Rj @ dx
        L = np.sqrt((y * y).sum())
        d = y / L
        dot = (d * r).sum()
        if dot <= 0:
            stat[q] = 9.0
            continue
        a = np.array([0.0, 0.0, 1.0]) if abs(r[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = np.cross(a, r)
        t1 /= np.sqrt((t1 * t1).sum())
        t2 = np.cross(r, t1)
        e1 = (t1 * d).sum()
        e2 = (t2 * d).sum()
        ee = e1 * e1 + e2 * e2
        stat[q] = np.sqrt(ee)
        u = 1 + ee / (s * s)
        W = w[q] / (u * u)
        if W < 1e-4 * w[q]:
            continue
        Ri = R[i]
        D = ri[q] @ Ri
        nn = n[q]
        nD = (nn * D).sum()
        gi = M6 + gr[i]
        gj = M6 + gr[j]
        for k in range(2):
            e = e1 if k == 0 else e2
            tk = t1 if k == 0 else t2
            g = (tk - d * e) / L
            gR = g @ Rj
            gP = gR - nn * ((gR * D).sum() / nD)
            h = Ri @ gP
            J_ = np.zeros(14)
            ix = np.zeros(14, np.int64)
            J_[:3] = gP
            J_[3:6] = t[q] * np.cross(h, ri[q])
            J_[6:9] = -gR
            J_[9:12] = np.cross(y, g)
            J_[12] = t[q] * (h * di[q]).sum()
            J_[13] = -(tk * dj[q]).sum()
            for z in range(6):
                ix[z] = 6 * i + z
                ix[6 + z] = 6 * j + z
            ix[12] = gi
            ix[13] = gj
            for a_ in range(14):
                b[ix[a_]] -= W * J_[a_] * e
                for b_ in range(14):
                    H[ix[a_], ix[b_]] += W * J_[a_] * J_[b_]


class Joint2(Joint):
    def group(s, name):
        """name(photo) -> group; the focal lengths start as they are"""
        N = s.N
        s.names = sorted({name(i) for i in N.ids})
        s.gr = np.array([s.names.index(name(i)) for i in N.ids])
        s.df = np.zeros(len(s.names))
        s.name = name

    def rays(s, i):
        N = s.N
        cam = dict(N.S[i]["cam"])
        f0 = cam.get("focal", cam.get("focal_x", 0.85))
        if "focal" in cam:
            cam["focal"] = f0 * (1 + 1e-3)
        r = N.ray[i]
        return (rays_of(cam, N.uv[i]) - r) / 1e-3

    def solve2(s, only, sig=(0.02, 0.012, 0.008, 0.005, 0.004), n=3, sf=0.1, say=None):
        N = s.N
        M_ = len(N.ids)
        G_ = len(s.names)
        c = np.array([N.pose[i][0] for i in N.ids])
        R = np.array([N.pose[i][1] for i in N.ids])
        act = np.array(sorted(s.nr[i] for i in only))
        used = sorted({s.gr[k] for k in act})
        idx = np.r_[(act[:, None] * 6 + np.arange(6)).ravel(), 6 * M_ + np.array(used)]
        if not hasattr(N, "uv"):
            N.uv = {i: np.load(WORK + f"sift/{i}.npz")["uv"] for i in N.ids}
        for sg in sig:
            for _ in range(n):
                dr = {i: s.rays(i) for i in only}
                I, J, ri, rj, w, pr = s.matches(only)
                di, dj = [], []
                for (i, j), (m, q) in N.P.items():
                    if i in only and j in only:
                        for x, y, u, v in ((i, j, 0, 1), (j, i, 1, 0)):
                            di.append(dr[x][m[:, u]])
                            dj.append(dr[y][m[:, v]])
                di, dj = np.concatenate(di), np.concatenate(dj)
                X, nn, t = s.hit(I, ri, c, R)
                H = np.zeros((6 * M_ + G_, 6 * M_ + G_))
                b = np.zeros(6 * M_ + G_)
                st = np.full(len(I), 9.0)
                build2(I, J, ri, rj, di, dj, X, nn, t, w, c, R, s.gr, sg, H, b, st, 6 * M_)
                f = 30 * sg * sg
                for i in only:
                    p = s.nr[i]
                    a = np.arange(6 * p, 6 * p + 3)
                    if i in s.anchor:
                        c0, R0, sc, sr = s.anchor[i]
                        g = f / sc**2
                        H[a, a] += g
                        b[a] += g * (c0 - c[p])
                        v = Rot.from_matrix(R[p] @ R0.T).as_rotvec()
                        g = f / sr**2
                        H[a + 3, a + 3] += g
                        b[a + 3] -= g * v
                    else:
                        H[a, a] += f / 4.0
                        H[a + 3, a + 3] += f / 0.2**2
                for g in used:
                    H[6 * M_ + g, 6 * M_ + g] += f / sf**2
                    b[6 * M_ + g] -= f / sf**2 * s.df[g]
                x = np.linalg.solve(H[np.ix_(idx, idx)], b[idx])
                xf = np.clip(x[6 * len(act) :], -0.05, 0.05)
                x = x[: 6 * len(act)].reshape(-1, 6)
                x[:, :3] = np.clip(x[:, :3], -1, 1)
                x[:, 3:] = np.clip(x[:, 3:], -0.15, 0.15)
                c[act] += x[:, :3]
                R[act] = np.einsum("nab,nbc->nac", Rot.from_rotvec(x[:, 3:]).as_matrix(), R[act])
                for g, v in zip(used, xf):
                    s.df[g] = (1 + s.df[g]) * (1 + v) - 1
                for i in only:
                    v = dict(zip(used, xf))[s.gr[s.nr[i]]]
                    cam = N.S[i]["cam"] = dict(N.S[i]["cam"])
                    cam["focal"] = cam.get("focal", 0.85) * (1 + v)
                    N.ray[i] = rays_of(cam, N.uv[i])
            if say:
                say(
                    "  %.3f rad" % sg,
                    "fits: %.1f %% within 0.006" % (100 * (st[t > 0] < 0.006).mean()),
                    "median of those %.4f" % np.median(st[(t > 0) & (st < 0.006)]),
                    "last step %.3f m, focal %.4f" % (np.abs(x[:, :3]).max(), np.abs(xf).max()),
                )
        for i in only:
            N.pose[i] = (c[s.nr[i]].copy(), R[s.nr[i]].copy())
            N.trace(i)
        q = {i: dict(links=0, others=[], err=[]) for i in only}
        p = 0
        for x, y, k in pr:
            e = st[p : p + k]
            v = t[p : p + k] > 0
            p += k
            g = e[v] < 0.006
            if g.sum() >= 12 and g.mean() > 0.3:
                q[y]["links"] += int(g.sum())
                q[y]["others"].append(x)
                q[y]["err"].append(np.median(e[v][g]))
        s.q = q
        return q


if __name__ == "__main__":
    t0 = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - t0), *a, flush=True)
    N = Net()
    G = Joint2(N)
    J = pickle.load(open(WORK + "joint.pkl", "rb"))
    sn = pickle.load(open(WORK + "snap2.pkl", "rb"))
    for i, (c, R) in J["pose"].items():
        N.pose[i] = (c, R)
        N.trace(i)
        G.know.add(i)
    for i, v in sn.items():
        if i in G.know:
            good = v["score"] > 0.2
            G.anchor[i] = ((v["c"] + v["c0"]) / 2 if good else v["c0"], v["R"] if good else v["R0"], 0.4, np.radians(3))
    G.group(lambda i: N.S[i]["seq"][:4] + " " + str(N.S[i]["cluster"])[-5:])
    f0 = {g: N.S[i]["cam"]["focal"] for i in G.know for g in [G.name(i)] if "focal" in N.S[i]["cam"]}
    G.solve2(G.know, say=say, sf=0.2)
    k = collections.Counter(G.name(i) for i in G.know)
    for g, n in k.most_common():
        print(g, n, "photos: focal %.3f -> %.3f" % (f0.get(g, 0), f0.get(g, 0) * (1 + G.df[G.names.index(g)])))
