"""The last joint solution of all photos that have a place; those that don't sit well are dropped"""

from photos import *
from tie import *

if __name__ == "__main__":
    t0 = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - t0), *a, flush=True)
    J = pickle.load(open(WORK + sys.argv[1], "rb"))
    N = NetAll(NAMES)
    G = Joint(N)
    sn = pickle.load(open(WORK + "snap2.pkl", "rb"))
    for (i, j), (m, q) in list(N.P.items()):
        if N.S[i]["seq"] == N.S[j]["seq"]:
            u, v = N.uv[i][m[:, 0]], N.uv[j][m[:, 1]]
            k = np.linalg.norm(u - v, axis=1) > 45
            if k.sum() < 8:
                del N.P[(i, j)]
            else:
                N.P[(i, j)] = (m[k], q[k])
    for i, (c, R) in J["pose"].items():
        if i in N.S:
            N.pose[i] = (c, R)
            N.trace(i)
            G.know.add(i)
            G.anchor[i] = (c.copy(), R.copy(), 0.6, np.radians(2))
    N.of = {i: [] for i in N.ids}
    for (i, j), (m, q) in N.P.items():
        N.of[i].append((j, m[:, 0], m[:, 1], q))
        N.of[j].append((i, m[:, 1], m[:, 0], q))
    for r in range(3):
        q = G.solve(G.know, sig=(0.012, 0.006, 0.004) if r == 0 else (0.005, 0.0035), n=3, say=say)
        bad = {i for i in G.know if q[i]["links"] < 20 or not q[i]["others"]}
        G.know -= bad
        say(len(bad), "dropped", len(G.know), "known")
        if len(bad) < 3:
            break
    P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
    al = collections.Counter(N.S[i]["seq"][:6] for i in N.ids)
    sq = collections.Counter(N.S[i]["seq"][:6] for i in G.know)
    say("known", [(k, sq[k], "of", v) for k, v in al.most_common(12)])
    e = np.array([np.median(q[i]["err"]) for i in G.know if q[i]["err"]])
    say("typical error on the walls, rad", np.percentile(e, (10, 50, 90)).round(4))
    pickle.dump(
        dict(pose={i: N.pose[i] for i in G.know}, q=q, cam={i: N.S[i]["cam"] for i in N.ids}, seq={i: N.S[i]["seq"] for i in N.ids}),
        open(WORK + sys.argv[2], "wb"),
    )
    say("written")
