"""All walls along the lap out of the photos. fronts/<building>_<wall>.png and fronts.pkl"""

from photos import *
import sys, time, os
from compose import *
from multiprocessing import Pool

F = WORK + "fronts/"
DROP, SOFT, PATCH = {}, {}, {}
if os.path.exists(BYHAND):
    exec(open(BYHAND).read())


def one(w):
    b, k = w[0], w[1]
    wall = Wall(B[b][1]["walls"][k])
    near = [ids[n] for n in np.flatnonzero((np.linalg.norm(C - wall.mid, axis=1) < 45) & ((C - wall.mid) @ wall.n > 0.5))]
    try:
        r = compose(wall, PO, J["seq"], S, near)
        if r is None:
            return (b, k), None
        g = GA[r["ref"]]
        r["lin"] = r["lin"] * g
        up = upright(r)
        raw = r["ok"].copy()
        r = fill(r, DROP.get((b, k), ()), SOFT.get((b, k), ()))
        if (b, k) in PATCH:
            r = patch(r, PATCH[(b, k)])
        if not np.isfinite(r["out"]).all():
            return (b, k), None
    except Exception as e:
        return (b, k), repr(e)
    x = r["out"]
    x = np.where(x > 0.7, 0.7 + 0.22 * np.tanh((x - 0.7) / 0.22), x)
    cv2.imwrite(F + f"{b}_{k}.png", (255 * np.clip(x, 0, 1) ** (1 / 2.2) + 0.5).astype(np.uint8))
    cv2.imwrite(F + f"{b}_{k}.m.png", (raw * 255).astype(np.uint8))
    return (b, k), dict(
        metre=w[3],
        dist=w[4],
        L=wall.L,
        H=wall.H,
        share=r["share"],
        seen=r["seen"],
        upright=up,
        ppm=r["ppm"],
        info=r["info"],
        ref=r["ref"],
        plaster=r["plaster"],
        eaves=r["eaves"],
        copied=r["copied"],
    )


if __name__ == "__main__":
    t = time.time()
    os.makedirs(F, exist_ok=True)
    J = pickle.load(open(WORK + "joint4.pkl", "rb"))
    GA = pickle.load(open(WORK + "gains.pkl", "rb"))
    B = pickle.load(open(WORK + "walls1.pkl", "rb"))
    W = pickle.load(open(WORK + "which.pkl", "rb"))
    PO = {i: (c, R, J["cam"][i]) for i, (c, R) in J["pose"].items()}
    ids = list(PO)
    C = np.array([PO[i][0] for i in ids])
    S = Scene(B)
    lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 99999)
    l = [w for w in W if lo <= w[3] < hi and w[4] < 36 and w[6] > 2.2 and w[7] > 2.2 and w[6] * w[7] > 7]
    l = [w for w in l if (np.linalg.norm(C - B[w[0]][1]["walls"][w[1]].mean(0), axis=1) < 45).any()]
    l.sort(key=lambda w: w[3])
    print(len(l), "walls")
    with Pool(4) as p:
        O = dict(p.imap_unordered(one, l, chunksize=6))
    err = collections.Counter(v for v in O.values() if isinstance(v, str)) if "collections" in globals() else [v for v in O.values() if isinstance(v, str)]
    O = {k: v for k, v in O.items() if isinstance(v, dict)}
    print(len(O), "with photos", "%.0f s" % (time.time() - t), err[:5] if isinstance(err, list) else err)
    old = pickle.load(open(WORK + "fronts.pkl", "rb")) if len(sys.argv) > 2 and os.path.exists(WORK + "fronts.pkl") else {}
    old.update(O)
    pickle.dump(old, open(WORK + "fronts.pkl", "wb"))
    s = np.array([v["share"] for v in O.values()])
    print("share shown by photos", np.percentile(s, (10, 25, 50, 75, 90)).round(2))
