"""The photos of the drives that go together, pulled onto the edges of the houses, a little only. snap2.pkl {photo: c, R, score, moved, dev}"""

from photos import *
import pickle, time, json, collections, numpy as np
from poses import *  # scene, Photo, snap, edges


def work2(a):
    i, cam, C, R = a
    near, S = scene(C)
    if S is None:
        return i, None
    ph = Photo(i, cam)
    E, K = edges(near, C)
    if not len(E):
        return i, None
    try:
        r = snap(ph, E, K, S, C, R, cam, rounds=((3.0, 20, 6), (1.5, 12, 7), (0.9, 7, 8)), prior=(0.4, 0.4, 0.3, 1.2, 1.2, 1.2))
    except np.linalg.LinAlgError:
        return i, None
    return i, r


if __name__ == "__main__":
    t = time.time()
    ch = pickle.load(open(WORK + "chain.pkl", "rb"))
    d = collections.defaultdict(list)
    for i, v in ch.items():
        d[(v["seq"], v["cluster"])].append((i, v))
    ok = [i for l in d.values() if len(l) > 2 and np.median([v["dev"] for _, v in l]) < 0.26 for i, v in l if v["spread"] < 0.3 and v["n"] > 2]
    print(len(ok), "photos", flush=True)
    jobs = [(i, where[i][1]["cam"], ch[i]["c"], ch[i]["R"]) for i in ok]
    jobs.sort(key=lambda j: (j[2][0] // 60, j[2][1] // 60))
    out = {}
    with Pool(4) as p:
        for i, r in p.imap_unordered(work2, jobs, chunksize=3):
            if r:
                out[i] = dict(c=r[0], R=r[1], score=r[2], moved=r[4], c0=ch[i]["c"], R0=ch[i]["R"], seq=ch[i]["seq"], cluster=ch[i]["cluster"])
    pickle.dump(out, open(WORK + "snap2.pkl", "wb"))
    s = np.array([o["score"] for o in out.values()])
    m = np.array([np.linalg.norm(o["moved"][:2]) for o in out.values()])
    print(
        len(out),
        "snapped; score",
        np.percentile(s, (10, 25, 50, 75, 90)).round(3),
        "moved m",
        np.percentile(m, (10, 25, 50, 75, 90)).round(2),
        round(time.time() - t),
        "s",
    )
