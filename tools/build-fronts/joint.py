"""The poses of all photos in one go. A point that two photos share lies on a wall or roof of the survey, where the line of sight of the one ends; there the other one must see it, too. All poses are solved together (robust Gauss-Newton), held in place by what the edges of the houses said. Photos that aren't known yet are placed by three points and join in. joint.pkl {photo: c, R, links, others, err, how}"""

from photos import *
import sys, pickle, time, json, collections, numpy as np, numba as nb
from net import *


@nb.njit(cache=True)
def build(I, J, ri, rj, X, n, t, w, c, R, s, H, b, stat):
    """normal equations; H (N,N) blocks are kept in a dict-like list of pairs: here dense 6N x 6N"""
    m = len(I)
    t1 = np.zeros(3)
    t2 = np.zeros(3)
    for q in range(m):
        if t[q] <= 0:
            continue
        i = I[q]
        j = J[q]
        r = rj[q]
        # y in j's camera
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
        for k in range(2):
            e = e1 if k == 0 else e2
            tk = t1 if k == 0 else t2
            g = (tk - d * e) / L
            gR = g @ Rj
            Jj = np.zeros(6)
            Ji = np.zeros(6)
            Jj[:3] = -gR
            Jj[3:] = np.cross(y, g)
            gP = gR - nn * ((gR * D).sum() / nD)
            Ji[:3] = gP
            h = Ri @ gP
            Ji[3:] = t[q] * np.cross(h, ri[q])
            for a_ in range(6):
                b[i, a_] -= W * Ji[a_] * e
                b[j, a_] -= W * Jj[a_] * e
                for b_ in range(6):
                    H[6 * i + a_, 6 * i + b_] += W * Ji[a_] * Ji[b_]
                    H[6 * j + a_, 6 * j + b_] += W * Jj[a_] * Jj[b_]
                    v = W * Ji[a_] * Jj[b_]
                    H[6 * i + a_, 6 * j + b_] += v
                    H[6 * j + b_, 6 * i + a_] += v


class Joint:
    def __init__(s, N):
        s.N = N
        s.nr = {i: k for k, i in enumerate(N.ids)}
        s.anchor = {}
        s.know = set()

    def matches(s, only):
        """all matches among some photos, both ways: ray of i, seen by j"""
        I, J, a, b, w, pr = [], [], [], [], [], []
        for (i, j), (m, q) in s.N.P.items():
            if i in only and j in only:
                W = np.clip((0.88 - q) / 0.3, 0.05, 1)
                k = len(m)
                W = W * min(1, 60 / k) ** 0.5  # many points of one pair don't count for more and more
                for x, y, u, v in ((i, j, 0, 1), (j, i, 1, 0)):
                    I.append(np.full(k, s.nr[x]))
                    J.append(np.full(k, s.nr[y]))
                    a.append(s.N.ray[x][m[:, u]])
                    b.append(s.N.ray[y][m[:, v]])
                    w.append(W)
                    pr.append((x, y, k))
        return np.concatenate(I), np.concatenate(J), np.concatenate(a), np.concatenate(b), np.concatenate(w), pr

    def hit(s, I, ri, c, R):
        o = c[I]
        D = np.einsum("na,nab->nb", ri, R[I])
        H = s.N.H
        r = H.sc.scene.run(o.astype(np.float32), D.astype(np.float32), output=True)
        k = r["primID"]
        t = r["tfar"].astype(float)
        ok = (k >= 0) & (t < 70) & (t > 1.5)
        k = np.maximum(k, 0)
        n = H.n[k]
        ok &= -(n * D).sum(1) > 0.15
        t = np.where(ok, t, -1.0)
        return o + D * np.maximum(t, 0)[:, None], n, t

    def solve(s, only, sig=(0.02, 0.012, 0.008, 0.005, 0.004), n=3, say=None):
        N = s.N
        M_ = len(N.ids)
        c = np.array([N.pose[i][0] for i in N.ids])
        R = np.array([N.pose[i][1] for i in N.ids])
        I, J, ri, rj, w, pr = s.matches(only)
        act = np.array(sorted(s.nr[i] for i in only))
        at = np.zeros(M_, bool)
        at[act] = True
        idx = (act[:, None] * 6 + np.arange(6)).ravel()
        for k, sg in enumerate(sig):
            for _ in range(n):
                X, nn, t = s.hit(I, ri, c, R)
                H = np.zeros((6 * M_, 6 * M_))
                b = np.zeros((M_, 6))
                st = np.full(len(I), 9.0)
                build(I, J, ri, rj, X, nn, t, w, c, R, sg, H, b, st)
                f = 30 * sg * sg  # neighbouring points err together: the anchors count for as much as thirty of them
                for i in only:
                    p = s.nr[i]
                    if i in s.anchor:
                        c0, R0, sc, sr = s.anchor[i]
                        g = f / sc**2
                        H[range(6 * p, 6 * p + 3), range(6 * p, 6 * p + 3)] += g
                        b[p, :3] += g * (c0 - c[p])
                        v = Rot.from_matrix(R[p] @ R0.T).as_rotvec()
                        g = f / sr**2
                        H[range(6 * p + 3, 6 * p + 6), range(6 * p + 3, 6 * p + 6)] += g
                        b[p, 3:] -= g * v
                    else:
                        H[range(6 * p, 6 * p + 3), range(6 * p, 6 * p + 3)] += f / 4.0
                        H[range(6 * p + 3, 6 * p + 6), range(6 * p + 3, 6 * p + 6)] += f / 0.2**2
                x = np.linalg.solve(H[np.ix_(idx, idx)], b[act].ravel()).reshape(-1, 6)
                x[:, :3] = np.clip(x[:, :3], -1, 1)
                x[:, 3:] = np.clip(x[:, 3:], -0.15, 0.15)
                c[act] += x[:, :3]
                R[act] = np.einsum("nab,nbc->nac", Rot.from_rotvec(x[:, 3:]).as_matrix(), R[act])
            if say:
                say(
                    "  %.3f rad: last step %.3f m" % (sg, np.abs(x[:, :3]).max()),
                    "fits: %.0f %% of the points within 0.006" % (100 * (st[t > 0] < 0.006).mean()),
                    "median of those %.4f" % np.median(st[(t > 0) & (st < 0.006)]),
                )
        for i in only:
            N.pose[i] = (c[s.nr[i]].copy(), R[s.nr[i]].copy())
            N.trace(i)
        # what each photo is worth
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
    G = Joint(N)
    sn = pickle.load(open(WORK + "snap2.pkl", "rb"))
    say(len(N.ids), "photos", len(N.P), "pairs")
    for i, v in sn.items():
        if i in N.S:
            good = v["score"] > 0.2
            N.pose[i] = ((v["c"] + v["c0"]) / 2 if good else v["c0"], v["R"] if good else v["R0"])
            G.anchor[i] = (N.pose[i][0], N.pose[i][1], 0.18 if good else 0.3, np.radians(0.6 if good else 1.2))
            N.trace(i)
            G.know.add(i)
    G.know = {i for i in G.know if any(j in G.know for j, *_ in N.of[i])}
    say(len(G.know), "photos are known")
    q = G.solve(G.know, say=say)
    lone = [i for i in G.know if not q[i]["others"]]
    say("without any that agree:", len(lone))
    d = np.array([np.linalg.norm((N.pose[i][0] - G.anchor[i][0])[:2]) for i in G.know])
    say("moved from the anchors, m", np.percentile(d, (10, 50, 90, 99)).round(2))
    x = collections.Counter(tuple(sorted((N.S[i]["seq"][:6], N.S[j]["seq"][:6]))) for i in G.know for j in q[i]["others"])
    say("links between drives", [(k, v) for k, v in x.most_common(12)])
    pickle.dump(dict(pose={i: N.pose[i] for i in G.know}, q=q), open(WORK + "joint0.pkl", "wb"))
