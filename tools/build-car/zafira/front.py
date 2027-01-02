# details of the front: lamps, grille with the maker's sign, lower grille, intakes with fog lamps, number plate
from cutbody import *
from onbody import *

SIGN = unit(np.array([0.925, 0, 0.38]))  # the sign on the grille leans back like the grille


def glassF(P, edge=1.0):
    "the lamp's cover: flush with the bonnet and the wing, a little lower towards the bumper, bevelled along its outline"
    low_ = 0.0060 * (1 - ss(P[:, 2] - zf(P), 0.0, 0.050)) * (way(P) > -0.235)
    return U(P) + low_ + 0.0010 + edge * 0.0040 * (1 - ss(np.abs(sdf(V45f(P), lampO)), 0.003, 0.016))


def on45(F, s, z, off=0.0):
    "points on the front corner, given as seen from 45 degrees; off = how far in front of the surface"
    s, z = np.asarray(s, float).ravel(), np.asarray(z, float).ravel()
    at = lambda t: np.stack([(t - s) * D45, (t + s) * D45, z], 1)
    t = bis(lambda t: F(at(t)), np.full(len(s), 0.35), np.full(len(s), 1.35))
    return at(t + off)


def lamp(K):
    inn = inset(lampO, 0.0055)
    _, T, V = lensmesh(glassF, inn, "f", (0.004, 0.012), 0.026)
    K.add("LampGlass", V, facing(V, T, M.normals(glassF, V)[T[:, 0]]), M.normals(glassF, V), mirror=True)
    # black seal around it, then the bright edge of the lamp
    o = resample(lampO, 150, closed=True)
    i = np.array([sg.LineString(np.r_[inn, inn[:1]]).interpolate(sg.LineString(np.r_[inn, inn[:1]]).project(sg.Point(q))).coords[0] for q in o])
    A, B = on45(glassF, o[:, 0], o[:, 1], -0.0010), on45(glassF, i[:, 0], i[:, 1], 0.0002)
    n = M.normals(glassF, 0.5 * (A + B))
    out = A - A.mean(0)
    for b, face in ((B, n), (A - n * 0.012, out)):
        W = np.concatenate([A, b])
        T = grid(2, len(o), False, True)
        K.add("Trim", W, facing(W, T, face[T[:, 0] % len(o)]), mirror=True, angle=60)
    # ---- housing: a bowl behind the glass, silver
    O = B[:, 1:]
    O = O if sg.Polygon(O).exterior.is_ccw else O[::-1]
    P, T = patch(resample(O, 110, closed=True), 0.024, lines=[(resample(inset(O, 0.013), 60, closed=True), True)], minang=20)
    d = np.maximum(-sdf(P, O), 0)
    top = O[np.argsort(O[:, 0])]
    top = top[top[:, 1] > np.interp(top[:, 0], [0.436, 0.735], [0.645, 0.70])]  # its upper edge
    u = np.maximum(np.interp(P[:, 0], top[:, 0], top[:, 1]) - P[:, 1], 0)
    xl = bis(lambda x: glassF(np.stack([x, P[:, 0], P[:, 1]], 1), 0.0), np.full(len(P), 0.20), np.full(len(P), 1.0))
    deep = 0.0005 + 0.195 * np.minimum((1 - (1 - np.clip(d / 0.013, 0, 1)) ** 2) * 1.0, 0.10 + 0.90 * (1 - (1 - np.clip(u / 0.050, 0, 1)) ** 2))
    near = np.hypot(P[:, 0] - 0.514, P[:, 1] - 0.685) - 0.048  # room for the inner reflector
    deep = np.maximum(deep, 0.150 * (1 - ss(near, 0.004, 0.020)) * ss(d, 0.0, 0.007))
    V = np.stack([xl - deep, P[:, 0], P[:, 1]], 1)
    K.add("LampBody", V, facing(V, T, np.broadcast_to([1.0, 0, 0], (len(T), 3))), mirror=True, angle=70)

    # ---- two round reflectors, standing in it like short tubes
    def tube_(c, R, ax, deep, back, on=False):
        lip = 0.0050
        V, T = disc(c, ax, [(R, -back), (R, -0.0030), (R - 0.0008, -0.0008), (R - 0.0025, 0), (R - lip, -0.0012), (R - lip - 0.0008, -0.0040)], 36)
        under = lambda P: glassF(P, 0.0) + 0.0040  # it ends below the glass
        V, T, _ = split(V, T, under, snap=0.1)
        V, T = compact(V, T[side(V, T, under)])
        K.add("Chrome", V, T, mirror=True, angle=45)
        r = R - lip - 0.0008
        bowl = [(r * k, -0.0040 - deep * (1 - k * k)) for k in np.linspace(1, 0, 7)]
        for mat, p in (("Chrome", bowl[:2]), ("BeamRim", bowl[1:3]), ("Beam", bowl[2:])) if on else (("Chrome", bowl),):
            K.add(mat, *disc(c, ax, p, 36), mirror=True, angle=80)
        ax = unit(np.array(ax))
        b = np.array(c) - ax * (deep - 0.012)
        K.add("LampGlow", *disc(b, ax, [(0.0070, -0.012), (0.0070, 0.006), (0.0052, 0.010), (0, 0.0115)], 12), mirror=True, angle=60)
        K.add("Chrome", *disc(b + ax * 0.012, ax, [(0.0092, -0.002), (0.0092, 0.003), (0.006, 0.006), (0, 0.0065)], 14), mirror=True, angle=60)

    tube_((0.6000, 0.5140, 0.6850), 0.0480, (1, 0.02, 0), 0.040, 0.110)
    tube_((0.4980, 0.6520, 0.7160), 0.0600, (1, 0.05, 0), 0.048, 0.110, on=True)  # the dipped beam
    # indicator in the upper outer corner
    c, ax = np.array([0.3960, 0.6770, 0.8150]), unit(np.array([0.80, 0.58, 0.16]))
    K.add("Chrome", *disc(c, ax, [(0.0275, -0.030), (0.0275, 0.002), (0.0262, 0.003), (0.0245, 0.000), (0.0215, -0.016)], 26), mirror=True, angle=50)
    K.add("Amber", *disc(c, ax, [(0.0215, -0.016), (0.0210, -0.006), (0.0172, 0.002), (0.0100, 0.0062), (0, 0.0078)], 20), mirror=True, angle=70)


def bar(K, F, zlo, zhi, y1, depth, n=33, bulge=0.0050, off=-0.010, mat="Chrome"):
    "a broad, slightly rounded bright bar across the front, between two curves"
    y = np.linspace(-y1, y1, n)
    t = np.array([0, 0.045, 0.14, 0.34, 0.60, 0.84, 0.955, 1.0])
    b = np.array([-0.0065, -0.0016, 0, 0, 0, 0, -0.0016, -0.0065]) + bulge * (1 - (2 * t - 1) ** 2)
    a, c = zlo(np.abs(y)), zhi(np.abs(y))
    z = a[:, None] + (c - a)[:, None] * t
    Y = np.repeat(y[:, None], len(t), 1)
    x = xf(F, Y, z) + off + b
    G = np.stack([x, Y, z], -1)
    G = np.concatenate([G[:, :1] - [depth, 0, 0], G, G[:, -1:] - [depth, 0, 0]], 1)
    V = G.reshape(-1, 3)
    T = grid(n, G.shape[1])
    m = np.repeat(G.mean(1), G.shape[1], 0) - [0.02, 0, 0]
    K.add(mat, V, facing(V, T, V[T].mean(1) - m[T].mean(1)), angle=50)


def slat(K, F, z, y0, y1, off, n=25, h=0.0034, mat="Chrome", depth=0.024):
    "a thin bar: z(y) is its height"
    y = np.linspace(y0, y1, n)
    zz = z(y)
    p = np.stack([xf(F, y, zz) + off, y, zz], 1)
    sec = np.array([(-h * 0.8, -depth), (h * 0.8, -depth), (h, -0.004), (h * 0.62, 0), (-h * 0.62, 0), (-h, -0.004)])
    K.add(mat, *sweep(p, sec, (1, 0, 0)), angle=40)


def pocket(K, outline, F, depth, n=130):
    "a dark hole behind an opening in the front: outline (y, z) of both halves"
    p = resample(outline, n, closed=True)
    p = p if sg.Polygon(p).exterior.is_ccw else p[::-1]
    x = xf(F, p[:, 0], p[:, 1])
    a = np.stack([x - 0.0010, p[:, 0], p[:, 1]], 1)
    V = np.concatenate([a, a - [depth, 0, 0]])
    c = np.r_[0, p.mean(0)]
    T = grid(2, n, False, True)
    K.add("Under", V, facing(V, T, (c - V[T].mean(1)) * [0, 1, 1]), angle=60)
    P, T = patch(p, 0.12)
    V = np.stack([xf(F, P[:, 0], P[:, 1]) - depth, P[:, 0], P[:, 1]], 1)
    K.add("Under", V, facing(V, T, np.broadcast_to([1.0, 0, 0], (len(T), 3))), angle=60)


def grille(K):
    hole = np.array(sg.Polygon(grO).intersection(sg.box(-1, 0, 1, 0.7445)).exterior.coords)[:-1]
    G = lambda P: U(P)
    pocket(K, hole, G, 0.060)
    lo = lambda y: np.interp(y, [0, 0.12, 0.20, 0.31, 0.42, 0.46], [0.6725, 0.6738, 0.6768, 0.6828, 0.6872, 0.6885])
    hi = lambda y: np.interp(y, [0, 0.16, 0.30, 0.44, 0.46], [0.7260, 0.7260, 0.7252, 0.7215, 0.7210])
    bar(K, G, lambda y: smooth(np.stack([y, lo(y)], 1), 1)[:, 1], hi, 0.4435, 0.030)
    slat(K, G, lambda y: 0.6455 + 0.15 * y**2, -0.418, 0.418, -0.013)
    slat(K, G, lambda y: 0.6145 + 0.20 * y**2, -0.386, 0.386, -0.013)
    # bright frame below: from one end of the bar around to the other
    p = resample(grO, 260, closed=True)
    k = p[:, 1] < lo(np.abs(p[:, 0])) + 0.004
    s = int(np.flatnonzero(k & ~np.roll(k, 1))[0])
    p = np.roll(p, -s, 0)[: k.sum()]
    q = p + unit(np.array([[0, 0.72]]) - p) * 0.0040  # just inside the edge
    q = resample(q, 64)
    P = np.stack([xf(G, q[:, 0], q[:, 1]) - 0.0035, q[:, 0], q[:, 1]], 1)
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    sec = np.stack([0.0048 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.7, 0.0048 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.7], 1)
    K.add("Chrome", *sweep(P, sec, M.normals(G, P)), angle=60)
    # the maker's sign
    c, n = np.array([0.8110, 0, 0.6705]), SIGN
    up = np.array([-n[2], 0, n[0]])
    at = lambda u, v, d: c + np.outer(u, (0, 1.0, 0)) + np.outer(v, up) + np.outer(d, n)
    for V, T in ring_and_flash(at, 0.0670, 0.0088, 0.0030, 0.034, 56, 3, 0.010):
        K.add("Chrome", V, T, angle=40)
    K.add("GlossBlack", *disc(c - n * 0.020, n, [(0.0600, 0.0), (0, 0.0)], 40))


def lower(K):
    pocket(K, lowO, bB, 0.055, 120)
    for a, b in ((0.3700, 0.09), (0.3400, 0.09), (0.3095, 0.11)):
        y = np.linspace(0, 0.36, 400)
        ok = sdf(np.stack([y, a + b * y**2], 1), lowO) < -0.004
        slat(K, bB, lambda y: a + b * y**2, -y[ok].max(), y[ok].max(), -0.012, 23, 0.0029)
    p = resample(lowO, 240, closed=True)
    k = p[:, 1] < 0.4080
    s = int(np.flatnonzero(k & ~np.roll(k, 1))[0])
    p = np.roll(p, -s, 0)[: k.sum()]
    q = resample(p + unit(np.array([[0, 0.42]]) - p) * 0.0036, 52)
    P = np.stack([xf(bB, q[:, 0], q[:, 1]) - 0.0020, q[:, 0], q[:, 1]], 1)
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    sec = np.stack([0.0040 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.7, 0.0042 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.7], 1)
    e = np.interp(np.arange(52), [0, 7, 44, 51], [0.45, 1, 1, 0.45])
    K.add("Chrome", *sweep(P, sec, M.normals(bB, P), scale=e), angle=60)


MOUTH = (-0.0129, 0.3925, 0.0625, 0.0470)  # oval around the fog lamp, seen at 45 degrees: middle and half axes
FOG, RF = np.array([0.6080, 0.6360, 0.3900]), 0.0340  # the lamp itself: middle, radius


def intakes(K):
    o = resample(fogO, 90, closed=True)
    A = on45(fb, o[:, 0], o[:, 1], -0.0010)
    B = A - np.array([0.120, 0.030, 0])
    V = np.concatenate([A, B])
    T = grid(2, len(o), False, True)
    K.add("Under", V, facing(V, T, A.mean(0) - V[T].mean(1)), angle=60, mirror=True)
    P, T = patch(o, None)
    V = on45(fb, P[:, 0], P[:, 1], 0) - np.array([0.120, 0.030, 0])
    K.add("Under", V, facing(V, T, np.broadcast_to([1.0, 1.0, 0], (len(T), 3))), angle=60, mirror=True)
    # honeycomb: the edges of six-sided cells as narrow flat strips
    a, w = 0.0092, 0.0011
    E = set()
    H = {}
    for i in range(-14, 15):
        for j in range(-10, 11):
            c = np.array([o[:, 0].mean() + 1.5 * a * i, o[:, 1].mean() + np.sqrt(3) * a * (j + 0.5 * (i % 2))])
            r = [c + a * np.array([np.cos(k * np.pi / 3), np.sin(k * np.pi / 3)]) for k in range(6)]
            key = [tuple(np.round(q / 1e-5).astype(int)) for q in r]
            for k in range(6):
                H[key[k]] = r[k]
                E.add(tuple(sorted((key[k], key[(k + 1) % 6]))))
    region = sg.Polygon(o).buffer(-0.0008)
    t_ = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    oval = lambda k: np.stack([MOUTH[0] + MOUTH[2] * k * np.cos(t_), MOUTH[1] + MOUTH[3] * k * np.sin(t_)], 1)
    region = region.difference(sg.Polygon(oval(0.985)))
    Q, F = [], []
    for p, q in E:
        l = sg.LineString([H[p], H[q]]).intersection(region)
        for g in getattr(l, "geoms", [l]):
            if g.length < 0.0015:
                continue
            e = np.array(g.coords)[[0, -1]]
            t = unit((e[1] - e[0])[None])[0]
            v = np.array([-t[1], t[0]]) * w
            F.append(np.array([(0, 1, 2), (0, 2, 3)]) + 4 * len(Q))
            Q.append(np.array([e[0] - v, e[1] - v, e[1] + v, e[0] + v]))
    Q = np.concatenate(Q)
    F = np.concatenate(F)
    V = on45(fb, Q[:, 0], Q[:, 1], -0.0140)
    n = np.tile(unit(np.array([1.0, 1.0, 0])), (len(V), 1))
    K.add("Trim", V, facing(V, F, n[F[:, 0]]), n, mirror=True)
    # bright edge along the bottom, from the inner corner up to the outer tip
    p = resample(fogO, 200, closed=True)
    i = int(np.argmax(p[:, 0]))
    q = np.roll(p, -i, 0)
    j = int(np.argmin(q[:, 0] + 0.6 * q[:, 1]))
    q = q[: j + 1] if q[: j + 1, 1].mean() < q[j:, 1].mean() else q[j:][::-1]
    q = resample(q, 30)
    P = on45(fb, q[:, 0], q[:, 1], -0.0004)
    a = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    e = np.interp(np.arange(30), [0, 3, 22, 29], [0.3, 1, 1, 0.3])
    K.add("Chrome", *sweep(P, np.stack([0.0022 * np.cos(a), 0.0022 * np.sin(a)], 1), M.normals(fb, P), scale=e), angle=70, mirror=True)
    # fog lamp
    ax = unit(np.array([1.0, 0.06, 0.0]))
    ring = lambda k, off: on45(fb, *oval(k).T, off)
    l = unit(np.cross([0, 0, 1.0], ax))
    # the round lamp's edge, starting at the same place as the oval
    end = lambda R, f: FOG + ax * f + R * (np.cos(t_)[:, None] * l + np.sin(t_)[:, None] * np.array([0, 0, 1.0]))
    R = [ring(1.0, -0.0220), ring(1.0, -0.0095), ring(0.975, -0.0070), ring(0.945, -0.0080), end(RF + 0.0040, 0.0030), end(RF, 0.0)]
    V = np.concatenate(R)
    T = grid(len(R), len(t_), False, True)
    inside = np.array([-0.5, -0.5, 0])  # the outer wall faces outwards, everything else to the front
    c = V[T].mean(1)
    m = on45(fb, [MOUTH[0]], [MOUTH[1]], -0.008)[0]
    wall = T.min(1) < len(t_)
    K.add("Trim", V, facing(V, T, np.where(wall[:, None], c - m, m + ax * 0.15 - c)), mirror=True, angle=50)
    r = RF
    K.add("Chrome", *disc(FOG, ax, [(r * k, -0.004 - 0.028 * (1 - k * k)) for k in np.linspace(1, 0, 6)], 30), mirror=True, angle=80)
    K.add("LampGlow", *disc(FOG - ax * 0.020, ax, [(0.0055, -0.01), (0.0055, 0.0), (0.0035, 0.003), (0, 0.004)], 10), mirror=True, angle=60)
    K.add("LampGlass", *disc(FOG, ax, [(r * k, -0.001 + 0.0055 * (1 - k * k)) for k in np.linspace(1, 0, 4)], 30), mirror=True, angle=80)


def build(K, PT):
    lamp(K)
    grille(K)
    lower(K)
    intakes(K)
    # ---- number plate
    z = 0.4545
    x = float(xf(bB, 0.0, z))
    v, t = rbox((0.011, 0.532, 0.124), 0.0035, 1)
    K.add("Trim", v + [x + 0.0020, 0, z], t)
    plate(K, (x + 0.0092, 0, z), (1, 0, 0.004))
    # cover of the towing eye (right side only)
    o = rounded([(0.438, 0.4495), (0.5590, 0.4955), (0.5605, 0.4330), (0.4657, 0.4035)], [0.003, 0.004, 0.012, 0.012], 3)
    p = resample(o, 48, closed=True)
    P = np.stack([xf(bB, p[:, 0], p[:, 1]), p[:, 0], p[:, 1]], 1)
    n = M.normals(bB, P)
    V, T = sweep(P + n * 0.0002, np.array([(-0.0009, -0.001), (0.0009, -0.001), (0.0009, 0.0002), (-0.0009, 0.0002)]), n, closed=True)
    K.add("Under", V * [1, -1, 1], T[:, ::-1], angle=30)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_front.pkl", "wb"))
