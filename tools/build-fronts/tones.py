"""The brightness and tint of all photos made equal: what two photos show of the same wall must have the same colour. gains.pkl {photo: (3,) BGR}"""

from photos import *
import sys
from compose import *
from multiprocessing import Pool
import collections


def one(a):
    k, b, w = a
    wall = Wall(B[b][1]["walls"][w])
    out = []
    near = [ids[n] for n in np.flatnonzero((np.linalg.norm(C - wall.mid, axis=1) < 38) & ((C - wall.mid) @ wall.n > 0.8))]
    near = sorted(near, key=lambda i: np.linalg.norm(PO[i][0] - wall.mid))[:14]
    L = []
    for i in near:
        s, res, co, _ = seen(wall, PO[i], S, 5)
        if s < 0.15 or co < 0.15 or res < 8:
            continue
        l = look(
            wall,
            i,
            PO[i],
            S,
            min(10, 160 / max(wall.L, wall.H)),
            max(8, round(wall.L * min(10, 160 / max(wall.L, wall.H)))),
            max(8, round(wall.H * min(10, 160 / max(wall.L, wall.H)))),
        )
        if l is None:
            continue
        im, ok, sg, r = l
        if ok.sum() < 80:
            continue
        L.append((i, LIN[im], ok))
    for x in range(len(L)):
        for y in range(x + 1, len(L)):
            m = L[x][2] & L[y][2]
            if m.sum() < 80:
                continue
            p, q = np.maximum(L[x][1][m], 2e-3), np.maximum(L[y][1][m], 2e-3)
            d = np.log(p) - np.log(q)
            s = (np.percentile(d, 75, 0) - np.percentile(d, 25, 0)).max()
            out.append((L[x][0], L[y][0], np.median(d, 0), float(m.sum() / (0.02 + s * s))))
    return out


if __name__ == "__main__":
    t = time.time()
    J = pickle.load(open(WORK + sys.argv[1], "rb"))
    B = pickle.load(open(WORK + "walls1.pkl", "rb"))
    W = pickle.load(open(WORK + "which.pkl", "rb"))
    PO = {i: (c, R, J["cam"][i]) for i, (c, R) in J["pose"].items()}
    ids = list(PO)
    C = np.array([PO[i][0] for i in ids])
    S = Scene(B)
    l = [(k, w[0], w[1]) for k, w in enumerate(W) if w[4] < 26 and w[6] > 3.5 and w[7] > 3]
    print(len(l), "walls", len(ids), "photos")
    with Pool(4) as p:
        E = [e for o in p.imap_unordered(one, l, chunksize=8) for e in o]
    print(len(E), "comparisons %.0f s" % (time.time() - t))
    T = pickle.load(open(WORK + "tone.pkl", "rb"))
    n = len(ids)
    nr = {i: k for k, i in enumerate(ids)}
    g = np.zeros((n, 3))
    q = np.array([J["seq"][i][:4] for i in ids])
    us = sorted(set(q))
    G = len(us)
    I = np.array([nr[e[0]] for e in E])
    K_ = np.array([nr[e[1]] for e in E])
    D = np.array([e[2] for e in E])
    w0 = np.array([min(e[3], 400.0) for e in E]) / 100
    x = np.zeros((n + G, 3))
    for it in range(12):  # x: log gain of each photo, then of each drive; gain * what it shows = the same
        A = np.zeros((n + G, n + G))
        b = np.zeros((n + G, 3))
        e = x[I] - x[K_] + D
        w = w0 / (1 + (np.abs(e).max(1) / 0.12) ** 2) ** 2
        np.add.at(A, (I, I), w)
        np.add.at(A, (K_, K_), w)
        np.add.at(A, (I, K_), -w)
        np.add.at(A, (K_, I), -w)
        np.add.at(b, I, -w[:, None] * D)
        np.add.at(b, K_, w[:, None] * D)
        for k in range(n):
            a = n + us.index(q[k])
            v = 0.6
            A[k, k] += v
            A[a, a] += v
            A[k, a] -= v
            A[a, k] -= v
        a = n + us.index(BRIGHT[0])
        A[a, a] += 1e4
        b[a] += 1e4 * np.log(BRIGHT[1])
        A[np.arange(n, n + G), np.arange(n, n + G)] += 1e-3
        x = np.linalg.solve(A, b)
    e = np.abs(x[I] - x[K_] + D).max(1)
    print("drives, gain BGR", {u: np.exp(x[n + k]).round(2).tolist() for k, u in enumerate(us)})
    print("photos of a drive differ by", {u: np.round(np.exp(np.std(x[:n][q == u], 0)).mean(), 2) for u in us})
    print("left over between photos of the same wall: median %.2f, 90 %% %.2f" % tuple(np.exp(np.percentile(e, (50, 90)))))
    pickle.dump({i: np.exp(x[k]).astype(np.float32) for i, k in nr.items()}, open(WORK + "gains.pkl", "wb"))
    print("%.0f s" % (time.time() - t))
