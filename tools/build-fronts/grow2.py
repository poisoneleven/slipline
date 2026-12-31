"""From the photos that are known outwards to all others. joint.pkl"""

from photos import *
from joint import *
import warnings

warnings.filterwarnings("ignore")
G = None


def place(a):
    j, know, guess = a
    N = G.N
    v = N.seen(j, know)
    if v is None:
        return j, None
    X, r, w, f = v
    rng = np.random.default_rng(int(j) % 2**32)
    if len(X) < 15:
        return j, None
    s, c, R = ransac(X, r, w, rng, n=400, tol=0.012, guess=guess)
    if c is None:
        return j, None
    c, R = refine(c, R, X, r, w, (0.012, 0.006, 0.004, 0.003))
    e = off(c, R, X, r)
    ok = e < 0.007
    L = len(N.of[j])
    n = np.bincount(f, minlength=L)
    g = np.bincount(f, ok, minlength=L)
    good = [N.of[j][k][0] for k in np.flatnonzero((g >= 10) & (g > 0.25 * n))]
    # how well is it held: the spread of the points that fit, as seen from the camera
    y = r[ok]
    spread = float(np.degrees(np.arccos(np.clip((y @ y.mean(0) / np.linalg.norm(y.mean(0))), -1, 1)).max())) if ok.sum() > 3 else 0
    return j, (c, R, int(ok.sum()), len(X), good, spread)


if __name__ == "__main__":
    t0 = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - t0), *a, flush=True)
    N = Net()
    G = Joint(N)
    sn = pickle.load(open(WORK + "snap2.pkl", "rb"))
    H0 = np.load(WORK + "dgm1.npy")
    z = np.load(WORK + "surf1.npz")
    X0, Y0 = float(z["x0"]), float(z["y0"])
    high = lambda c: c[2] - H0[int(np.clip(round(c[0] - X0), 0, H0.shape[0] - 1)), int(np.clip(round(c[1] - Y0), 0, H0.shape[1] - 1))]
    for i, v in sn.items():
        if i in N.S:
            good = v["score"] > 0.2
            N.pose[i] = ((v["c"] + v["c0"]) / 2 if good else v["c0"], v["R"] if good else v["R0"])
            G.anchor[i] = (N.pose[i][0], N.pose[i][1], 0.18 if good else 0.3, np.radians(0.6 if good else 1.2))
            N.trace(i)
            G.know.add(i)
    q = G.solve(G.know, sig=(0.012, 0.006, 0.004), n=2)
    G.know = {i for i in G.know if q[i]["links"] >= 20}
    say(len(G.know), "known and confirmed")
    lone = set(sn) & set(N.S) - G.know
    first = {i: (N.S[i]["c"].copy(), N.S[i]["R"].copy()) for i in N.ids}
    by = collections.defaultdict(list)
    for i in N.ids:
        by[N.S[i]["cluster"]].append(i)
    raw = {}  # poses inside the clouds, as they were
    for k, Q, col, sh in pickle.load(open(WORK + "clouds.pkl", "rb")):
        for s in sh:
            if s["id"] in N.S and k == N.S[s["id"]]["cluster"]:
                raw[s["id"]] = (s["c"], s["R"])

    def hints(i):
        l = [j for j in by[N.S[i]["cluster"]] if j in G.know and j in raw and i in raw]
        l.sort(key=lambda j: np.linalg.norm(raw[i][0] - raw[j][0]))
        out = [N.pose[i]]
        for j in l[:3]:
            c, R = N.pose[j]
            T = R.T @ raw[j][1]
            out.append((c + T @ (raw[i][0] - raw[j][0]), raw[i][1] @ T.T))
        return out

    for turn in range(12):
        todo = [(j, frozenset(G.know), hints(j)) for j in N.ids if j not in G.know and any(i in G.know for i, *_ in N.of[j])]
        new = []
        with Pool(4) as p:
            got = dict(p.imap_unordered(place, todo, chunksize=3))
        for j, g in got.items():
            if g is None:
                continue
            c, R, n, m, who, sp = g
            lv = np.degrees(np.arccos(np.clip(-R[1, 2], -1, 1)))
            if n >= 20 and len(who) >= 1 and n > 0.2 * m and sp > 8 and 0.4 < high(c) < 4.5 and lv < 15 and np.linalg.norm(c[:2] - first[j][0][:2]) < 16:
                N.pose[j] = (c, R)
                N.trace(j)
                new.append(j)
        G.know |= set(new)
        q = G.solve(G.know, sig=(0.008, 0.005), n=2)
        bad = {i for i in G.know if q[i]["links"] < 16}
        G.know -= bad
        say("round", turn, ":", len(todo), "tried,", len(new), "placed,", len(bad), "dropped,", len(G.know), "known")
        if len(new) <= len(bad) + 1:
            break
    q = G.solve(G.know, sig=(0.006, 0.004, 0.003), n=3, say=say)
    seqs = collections.Counter(N.S[i]["seq"][:6] for i in G.know)
    al = collections.Counter(N.S[i]["seq"][:6] for i in N.ids)
    say("known by drive", [(k, seqs[k], "of", v) for k, v in al.most_common(12)])
    pickle.dump(
        dict(pose={i: N.pose[i] for i in G.know}, q=q, cam={i: N.S[i]["cam"] for i in N.ids}, seq={i: N.S[i]["seq"] for i in N.ids}),
        open(WORK + "joint.pkl", "wb"),
    )
    say("written")
