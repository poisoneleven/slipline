"""Everything together, with one lens per phone and the network's points. joint3.pkl"""

from photos import *
from net3 import *
import grow2, sys
from grow2 import place

if __name__ == "__main__":
    t0 = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - t0), *a, flush=True)
    N = NetAll(NAMES)
    G = Joint2(N)
    grow2.G = G
    J = pickle.load(open(WORK + (sys.argv[1] if len(sys.argv) > 1 else "joint.pkl"), "rb"))
    sn = pickle.load(open(WORK + "snap2.pkl", "rb"))
    H0 = np.load(WORK + "dgm1.npy")
    z = np.load(WORK + "surf1.npz")
    X0, Y0 = float(z["x0"]), float(z["y0"])
    say(len(N.ids), "photos,", len(N.P), "pairs")
    high = lambda c: c[2] - H0[int(np.clip(round(c[0] - X0), 0, H0.shape[0] - 1)), int(np.clip(round(c[1] - Y0), 0, H0.shape[1] - 1))]
    doubtful = {d["name"][:4]: d["clouds"] for d in DRIVES if d.get("clouds")}  # of these drives only some clouds are any good
    for i, (c, R) in J["pose"].items():
        if i not in N.S:
            continue
        q = N.S[i]["seq"][:4]
        f = N.S[i]["cam"]
        if q in doubtful and len(sys.argv) < 2 and str(N.S[i]["cluster"])[-5:] not in doubtful[q]:
            continue
        N.pose[i] = (c, R)
        N.trace(i)
        G.know.add(i)
    for i, v in sn.items():
        if i in N.S and i in G.know:
            good = v["score"] > 0.2
            G.anchor[i] = ((v["c"] + v["c0"]) / 2 if good else v["c0"], v["R"] if good else v["R0"], 0.45 if N.S[i]["seq"][:4] in LENS else 0.2, np.radians(2))
    G.know = {i for i in G.know if any(j in G.know for j, *_ in N.of[i])}
    q = G.solve(G.know, sig=(0.02, 0.01, 0.006, 0.004), n=3, say=say)
    G.know = {i for i in G.know if q[i]["links"] >= 20}
    say(len(G.know), "known and confirmed", collections.Counter(N.S[i]["seq"][:4] for i in G.know))
    first = {i: (N.S[i]["c"].copy(), N.S[i]["R"].copy()) for i in N.ids}
    gps = {}
    raw = {}
    by = collections.defaultdict(list)
    P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
    for i in N.ids:
        by[N.S[i]["cluster"]].append(i)
    for k, Q, col, sh in pickle.load(open(WORK + "clouds.pkl", "rb")):
        for s in sh:
            if s["id"] in N.S and k == N.S[s["id"]]["cluster"]:
                raw[s["id"]] = (s["c"], s["R"])
    drive = collections.defaultdict(list)
    for i in N.ids:
        drive[N.S[i]["seq"]].append(i)
    for l in drive.values():
        l.sort(key=lambda i: P[i]["captured_at"])
    nr = {i: (q, n) for q, l in drive.items() for n, i in enumerate(l)}

    def hints(i):
        l = [j for j in by[N.S[i]["cluster"]] if j in G.know and j in raw and i in raw]
        l.sort(key=lambda j: np.linalg.norm(raw[i][0] - raw[j][0]))
        out = [N.pose[i]]
        for j in l[:3]:
            c, R = N.pose[j]
            T = R.T @ raw[j][1]
            out.append((c + T @ (raw[i][0] - raw[j][0]), raw[i][1] @ T.T))
        q, n = nr[i]
        l = drive[q]
        for m in (n - 1, n + 1, n - 2, n + 2):
            if 0 <= m < len(l) and l[m] in G.know and i in raw and l[m] in raw:
                c, R = N.pose[l[m]]
                d = raw[i][0] - raw[l[m]][0]
                d[2] = 0
                out.append((c + d, raw[i][1]))
                out.append((c + d, R))
        return out

    tried = {}
    for turn in range(40):
        todo = []
        for j in N.ids:
            if j in G.know:
                continue
            k = frozenset(i for i, *_ in N.of[j] if i in G.know)
            if k and tried.get(j) != k:
                tried[j] = k
                todo.append((j, frozenset(G.know), hints(j)))
        if not todo:
            break
        with Pool(4) as p:
            got = dict(p.imap_unordered(place, todo, chunksize=2))
        new = []
        for j, g in got.items():
            if g is None:
                continue
            c, R, n, m, who, sp = g
            lv = np.degrees(np.arccos(np.clip(-R[1, 2], -1, 1)))
            if n >= 22 and len(who) >= 1 and n > 0.22 * m and sp > 10 and 0.5 < high(c) < 4.2 and lv < 13 and np.linalg.norm(c[:2] - first[j][0][:2]) < 14:
                N.pose[j] = (c, R)
                N.trace(j)
                new.append(j)
        G.know |= set(new)
        part = {i for i in G.know if N.S[i]["seq"][:4] in {N.S[j]["seq"][:4] for j in new}} if new else set()
        if new:
            q = G.solve(G.know, sig=(0.008, 0.005), n=2)
        bad = {i for i in G.know if q.get(i, dict(links=0))["links"] < 16}
        G.know -= bad
        say("round", turn, ":", len(todo), "tried,", len(new), "placed,", len(bad), "dropped,", len(G.know), "known")
        if not new:
            break
    G.group(lambda i: N.S[i]["seq"][:4])
    f0 = {N.S[i]["seq"][:4]: N.S[i]["cam"].get("focal") for i in G.know}
    q = G.solve2(G.know, sig=(0.006, 0.004, 0.003), n=2, sf=0.05, say=say)
    print({g: (round(f0[g], 3), round(f0[g] * (1 + G.df[G.names.index(g)]), 4)) for g in f0})
    al = collections.Counter(N.S[i]["seq"][:6] for i in N.ids)
    sq = collections.Counter(N.S[i]["seq"][:6] for i in G.know)
    say("known", [(k, sq[k], "of", v) for k, v in al.most_common(12)])
    pickle.dump(
        dict(pose={i: N.pose[i] for i in G.know}, q=q, cam={i: N.S[i]["cam"] for i in N.ids}, seq={i: N.S[i]["seq"] for i in N.ids}),
        open(WORK + "joint3.pkl", "wb"),
    )
    say("written")
