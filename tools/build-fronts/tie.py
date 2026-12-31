"""Places the photos that have no known neighbour. Along a drive every photo is tied to the next ones by what both see (whatever it is: the lines of sight must meet), its GPS place is off by an error that changes slowly; so the drive becomes a chain of the right shape. Then the chain is pulled onto the survey's walls together with everything that is known."""

from photos import *
from net3 import *


@nb.njit(cache=True)
def epi(I, J, ri, rj, w, c, R, s, H, b, stat):
    for q in range(len(I)):
        i = I[q]
        j = J[q]
        Ri = R[i]
        Rj = R[j]
        a = ri[q] @ Ri
        g = rj[q] @ Rj
        B = c[j] - c[i]
        m = np.cross(B, a)
        L = np.sqrt((m * m).sum())
        BB = np.sqrt((B * B).sum())
        if L < 0.08 * BB or BB < 0.3:
            stat[q] = -1
            continue
        n = m / L
        e = (g * n).sum()
        stat[q] = abs(e)
        u = 1 + e * e / (s * s)
        W = w[q] / (u * u)
        if W < 1e-4 * w[q]:
            continue
        h = (g - n * e) / L
        ah = np.cross(a, h)
        va = np.cross(h, B)
        J_ = np.zeros(12)
        J_[:3] = -ah
        J_[3:6] = np.cross(Ri @ va, ri[q])
        J_[6:9] = ah
        J_[9:12] = np.cross(Rj @ n, rj[q])
        for x in range(12):
            ix = 6 * i + x if x < 6 else 6 * j + x - 6
            b[ix // 6, ix % 6] -= W * J_[x] * e
            for y in range(12):
                iy = 6 * i + y if y < 6 else 6 * j + y - 6
                H[ix, iy] += W * J_[x] * J_[y]


yaw = lambda R: np.arctan2(R[2, 1], R[2, 0])


def upright(y, up=0.0, roll=0.0):
    f = np.array([np.cos(y), np.sin(y), 0])
    R = np.stack([np.array([f[1], -f[0], 0]), np.array([0, 0, -1.0]), f])
    cb, sb = np.cos(-up), np.sin(-up)
    cc, sc = np.cos(roll), np.sin(roll)
    return np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]) @ (np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]]) @ R)


class Tie:
    def __init__(s, N, known, say):
        s.N = N
        s.say = say
        s.G = Joint(N)
        s.nr = s.G.nr
        s.known = set(known)
        s.P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
        H0 = np.load(WORK + "dgm1.npy")
        z = np.load(WORK + "surf1.npz")
        X0, Y0 = float(z["x0"]), float(z["y0"])
        s.g = lambda c: H0[int(np.clip(round(c[0] - X0), 0, H0.shape[0] - 1)), int(np.clip(round(c[1] - Y0), 0, H0.shape[1] - 1))]
        O = {}
        for k, Q, col, sh in pickle.load(open(WORK + "clouds.pkl", "rb")):
            for x in sh:
                if x["id"] in N.S and x["id"] not in O and N.S[x["id"]]["cluster"] == k:
                    O[x["id"]] = x
        s.gps = {i: np.array(O[i]["c"], float) for i in N.ids}
        s.ang = {i: yaw(np.array(O[i]["R"], float)) for i in N.ids}
        s.drives = collections.defaultdict(list)
        for i in N.ids:
            s.drives[N.S[i]["seq"]].append(i)
        for l in s.drives.values():
            l.sort(key=lambda i: s.P[i]["captured_at"])
        s.when = {i: s.P[i]["captured_at"] / 1000 for i in N.ids}

    def start(s, todo):
        """where to begin: the service's places and directions, put right by what is known of its errors before and after"""
        s.prior = {}
        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
        for q, l in s.drives.items():
            k = [i for i in l if i in s.known]
            if len(k) < 3:
                continue
            t = np.array([s.when[i] for i in k])
            o = np.array([s.N.pose[i][0] - s.gps[i] for i in k])
            hi = np.median([s.N.pose[i][0][2] - s.g(s.N.pose[i][0]) for i in k])
            Rk = [s.N.pose[i][1] for i in k]
            a = np.array([wrap(yaw(R) - s.ang[i]) for R, i in zip(Rk, k)])
            up = np.median([np.arcsin(R[2, 2]) for R in Rk])
            ro = np.median([np.arctan2(R[0, 2], -R[1, 2]) for R in Rk])
            med = lambda v: np.array([np.median(v[max(0, n - 3) : n + 4], 0) for n in range(len(v))])
            o, a = med(o), med(a)
            mo, ma = np.median(o, 0), np.median(a)
            for i in l:
                if i in s.known or i not in todo:
                    continue
                # far from anything known the usual error is the best guess
                d = np.abs(t - s.when[i])
                f = np.exp(-d / 25.0)
                f0 = 0.15
                c = s.gps[i] + ((f[:, None] * o).sum(0) + f0 * mo) / (f.sum() + f0)
                y = s.ang[i] + ((f * a).sum() + f0 * ma) / (f.sum() + f0)
                c[2] = s.g(c) + hi
                s.prior[i] = (c, upright(y, up, ro))
                s.N.pose[i] = (c.copy(), s.prior[i][1].copy())

    def solve(s, todo, sig, walls, n=3, hold=0.05, sa=2.5, sd=0.5, sr=3.5):
        N = s.N
        act_ = s.known | set(todo)
        nr = s.nr
        M_ = len(N.ids)
        c = np.array([N.pose[i][0] for i in N.ids])
        R = np.array([N.pose[i][1] for i in N.ids])
        act = np.array(sorted(nr[i] for i in act_))
        idx = (act[:, None] * 6 + np.arange(6)).ravel()
        I, J, a, b_, w = [], [], [], [], []
        for (i, j), (m, q) in N.P.items():
            if i in act_ and j in act_ and (i in todo or j in todo):
                k = len(m)
                W = np.clip((0.88 - q) / 0.3, 0.05, 1) * min(1, 60 / k) ** 0.5
                I.append(np.full(k, nr[i]))
                J.append(np.full(k, nr[j]))
                a.append(N.ray[i][m[:, 0]])
                b_.append(N.ray[j][m[:, 1]])
                w.append(W)
        I, J, a, b_, w = [np.concatenate(x) for x in (I, J, a, b_, w)]
        Iw, Jw, rw, sw, ww, pr = s.G.matches(act_)
        for sg in sig:
            for _ in range(n):
                H = np.zeros((6 * M_, 6 * M_))
                b = np.zeros((M_, 6))
                st = np.full(len(I), 9.0)
                epi(I, J, a, b_, w, c, R, sg, H, b, st)
                f = 30 * sg * sg
                if walls:
                    X, nn, t = s.G.hit(Iw, rw, c, R)
                    sw_ = np.full(len(Iw), 9.0)
                    build(Iw, Jw, rw, sw, X, nn, t, ww * walls, c, R, sg, H, b, sw_)
                for i in act_:
                    p = nr[i]
                    A = np.arange(6 * p, 6 * p + 3)
                    B = A + 3
                    if i in todo:
                        c0, R0 = s.prior[i]
                        sc = np.array([sa, sa, 0.25])
                        g = f / sc**2
                        H[A, A] += g
                        b[p, :3] += g * (c0 - c[p])
                        v = Rot.from_matrix(R[p] @ R0.T).as_rotvec()
                        g = f / np.radians(sr) ** 2
                        H[B, B] += g
                        b[p, 3:] -= g * v
                    else:
                        c0, R0 = s.fix[i]
                        g = f / hold**2
                        H[A, A] += g
                        b[p, :3] += g * (c0 - c[p])
                        v = Rot.from_matrix(R[p] @ R0.T).as_rotvec()
                        g = f / np.radians(hold * 4) ** 2
                        H[B, B] += g
                        b[p, 3:] -= g * v
                for l in s.drives.values():
                    for i, j in zip(l[:-1], l[1:]):
                        if (i in todo or j in todo) and i in act_ and j in act_:
                            dt = abs(s.when[j] - s.when[i])
                            if dt > 12:
                                continue
                            g = f / (sd * max(dt, 0.5) ** 0.5) ** 2
                            A, B = np.arange(6 * nr[i], 6 * nr[i] + 3), np.arange(6 * nr[j], 6 * nr[j] + 3)
                            e = (c[nr[j]] - s.gps[j]) - (c[nr[i]] - s.gps[i])
                            H[A, A] += g
                            H[B, B] += g
                            H[A, B] -= g
                            H[B, A] -= g
                            b[nr[j], :3] -= g * e
                            b[nr[i], :3] += g * e
                x = np.linalg.solve(H[np.ix_(idx, idx)], b[act].ravel()).reshape(-1, 6)
                x[:, :3] = np.clip(x[:, :3], -1.5, 1.5)
                x[:, 3:] = np.clip(x[:, 3:], -0.15, 0.15)
                c[act] += x[:, :3]
                R[act] = np.einsum("nab,nbc->nac", Rot.from_rotvec(x[:, 3:]).as_matrix(), R[act])
            v = st >= 0
            s.say(
                "  %.3f rad" % sg,
                "lines that meet: %.0f %%, median of those %.4f" % (100 * (st[v] < 0.006).mean(), np.median(st[v & (st < 0.006)])),
                "" if not walls else "on the walls: %.0f %%" % (100 * (sw_[t > 0] < 0.006).mean()),
                "last step %.2f m" % np.abs(x[:, :3]).max(),
            )
        for i in act_:
            N.pose[i] = (c[nr[i]].copy(), R[nr[i]].copy())
            N.trace(i)
        s.meet = {}
        p = 0
        for i, k in zip(I, st):
            pass
        s.ep = (I, J, st)
        if walls:
            q = {i: dict(links=0, others=[], err=[], all=0) for i in act_}
            p = 0
            for x, y, k in pr:
                e = sw_[p : p + k]
                v = t[p : p + k] > 0
                p += k
                g = e[v] < 0.007
                q[y]["all"] += int(v.sum())
                if g.sum() >= 12 and g.mean() > 0.3:
                    q[y]["links"] += int(g.sum())
                    q[y]["others"].append(x)
                    q[y]["err"].append(np.median(e[v][g]))
            s.q = q


if __name__ == "__main__":
    t0 = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - t0), *a, flush=True)
    J = pickle.load(open(WORK + sys.argv[1], "rb"))
    N = NetAll(NAMES)
    bad = set()
    for i, (c, R) in J["pose"].items():
        if i in N.S:
            N.pose[i] = (c, R)
            N.trace(i)
    # a reflection in the vehicle's window stays where it is while the street goes by
    for (i, j), (m, q) in list(N.P.items()):
        if N.S[i]["seq"] == N.S[j]["seq"]:
            u, v = N.uv[i][m[:, 0]], N.uv[j][m[:, 1]]
            k = np.linalg.norm(u - v, axis=1) > 45
            if k.sum() < len(k):
                N.P[(i, j)] = (m[k], q[k])
            if k.sum() < 8:
                del N.P[(i, j)]
    N.of = {i: [] for i in N.ids}
    for (i, j), (m, q) in N.P.items():
        N.of[i].append((j, m[:, 0], m[:, 1], q))
        N.of[j].append((i, m[:, 1], m[:, 0], q))
    known = [i for i in J["pose"] if i in N.S]
    T0 = json.load(open(WORK + "photos.json"))
    when = {p["id"]: p["captured_at"] for p in T0}
    order = {}
    for d in DRIVES:  # stretches where the places had collapsed
        l = sorted([i for i in N.ids if N.S[i]["seq"].startswith(d["name"][:4])], key=when.get)
        if d.get("collapsed"):
            order.update({i: n for n, i in enumerate(l)})
            known = [i for i in known if not (i in l and any(a <= order[i] <= b for a, b in d["collapsed"]))]
    T = Tie(N, known, say)
    hold = [i for i in known if i in order and int(sys.argv[3]) <= order[i] <= int(sys.argv[4])] if len(sys.argv) > 4 else []
    T.fix = {i: (N.pose[i][0].copy(), N.pose[i][1].copy()) for i in known}
    truth = {i: T.fix[i] for i in hold}
    T.known -= set(hold)
    todo = {i for i in N.ids if i not in T.known and any(i in l and len([k for k in l if k in T.known]) >= 3 for l in T.drives.values())}
    say(len(N.ids), "photos", len(T.known), "known", len(todo), "to find", len(N.P), "pairs")
    T.start(todo)
    todo &= set(T.prior)

    def test(what):
        if truth:
            e = np.array(
                [
                    (np.linalg.norm((N.pose[i][0] - c)[:2]), np.degrees(np.arccos(np.clip((np.trace(N.pose[i][1] @ R.T) - 1) / 2, -1, 1))))
                    for i, (c, R) in truth.items()
                ]
            )
            say(
                what,
                "against",
                len(e),
                "hidden known ones: off by %.2f m, %.1f deg (median), 90 %%: %.2f m, %.1f deg" % (*np.median(e, 0), *np.percentile(e, 90, 0)),
            )

    test("start")
    T.solve(todo, (0.05, 0.02, 0.01, 0.005), 0.0)
    test("chain")
    T.solve(todo, (0.05, 0.03, 0.02, 0.012, 0.008, 0.006, 0.004), 1.0, n=4, sa=4.0, sd=0.7)
    test("walls")
    good = {i for i in todo if T.q[i]["links"] >= 20 and len(T.q[i]["others"]) >= 1}
    say(len(good), "of", len(todo), "sit well on the walls", collections.Counter(N.S[i]["seq"][:4] for i in good))
    pickle.dump(
        dict(
            pose={i: N.pose[i] for i in T.known | good},
            all={i: N.pose[i] for i in T.known | todo},
            q=T.q,
            cam={i: N.S[i]["cam"] for i in N.ids},
            seq={i: N.S[i]["seq"] for i in N.ids},
        ),
        open(WORK + sys.argv[2], "wb"),
    )
    say("written")
