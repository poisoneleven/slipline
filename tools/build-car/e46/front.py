# details of the front: lamps, kidneys, intakes with fog lamps, number plate, the maker's sign on the bonnet
from cutbody import *
from onbody import *


def glassF(P, edge=1.0):
    "the lamp's cover: flush with the body, bevelled along its outline"
    return U(P) + 0.0008 + edge * 0.0034 * (1 - ss(np.abs(sdf(V45f(P), lampO)), 0.003, 0.014))


def on45(F, s, z, off=0.0):
    "points on the front corner, given as seen from 45 degrees; off = how far in front of the surface"
    s, z = np.asarray(s, float).ravel(), np.asarray(z, float).ravel()
    at = lambda t: np.stack([(t - s) * D45, (t + s) * D45, z], 1)
    t = bis(lambda t: F(at(t)), np.full(len(s), 0.35), np.full(len(s), 1.35))
    return at(t + off)


ccw = lambda p: p if sg.Polygon(p).exterior.is_ccw else p[::-1]
P1, P2 = np.array([0.5285, 0.4438, 0.6276]), np.array([0.5113, 0.5927, 0.6275])  # middles of the two round lamps, measured in two photographs
TURN = 0.128  # here the indicator begins (way across the corner)


def lamp(K):
    inn = inset(lampO, 0.0050)
    _, T, V = lensmesh(glassF, inn, "f", (0.004, 0.011), 0.026)
    N = M.normals(glassF, V)
    K.add("LampGlass", V, facing(V, T, N[T[:, 0]]), N, mirror=True)
    # black seal around it
    o = resample(lampO, 150, closed=True)
    ln = sg.LineString(np.r_[inn, inn[:1]])
    i = np.array([ln.interpolate(ln.project(sg.Point(q))).coords[0] for q in o])
    w = o + unit(o - i) * 0.0022  # its outer edge lies just below the paint
    A, B = on45(glassF, w[:, 0], w[:, 1], -0.0026), on45(glassF, i[:, 0], i[:, 1], 0.0004)
    n = M.normals(glassF, 0.5 * (A + B))
    for b, face in ((B, n), (A - n * 0.014, A - A.mean(0))):
        W = np.concatenate([A, b])
        T = grid(2, len(o), False, True)
        K.add("Trim", W, facing(W, T, face[T[:, 0] % len(o)]), mirror=True, angle=60)
    # ---- dark housing: a bowl behind the glass, seen at 45 degrees like the outline
    O = ccw(i)
    rings_ = [(resample(inset(O, 0.012), 90, closed=True), True)]
    holes = []
    for c, r in ((P1, 0.0480), (P2, 0.0510)):  # round holes for the lamps
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        q = np.stack([(c[1] + r * np.cos(a) - c[0]) * D45, c[2] + r * np.sin(a)], 1)
        holes.append((q, np.array([(c[1] - c[0]) * D45, c[2]])))
    P, T = patch(resample(O, 130, closed=True), 0.022, lines=rings_, holes=holes, minang=20)
    d = np.maximum(-sdf(P, O), 0)
    G = on45(glassF, P[:, 0], P[:, 1])
    # its bottom is a plane just behind the bright rings; towards the inner end it rises to the glass
    e = np.array([0.0125, 0, 0])
    k = (P2 - e - P1 + e)[0] / (P2 - P1)[1]
    back = (((P1 - e)[0] - k * P1[1]) / D45 + P[:, 0] * (1 + k)) / (1 - k)  # position on the line of sight at 45 degrees
    full = (G[:, 0] + G[:, 1]) * D45 - back
    deep = np.minimum(full, np.interp(P[:, 0], [-0.225, -0.170, -0.112], [0.012, 0.030, 0.120]))
    deep = np.where(P[:, 0] > TURN - 0.022, deep + (0.018 - deep) * ss(P[:, 0], TURN - 0.022, TURN + 0.004), deep)  # flatter behind the indicator
    deep = 0.0003 + np.maximum(deep, 0.004) * (1 - (1 - np.clip(d / 0.022, 0, 1)) ** 2)
    V = G - np.outer(deep, [D45, D45, 0])
    K.add("LampBody", V, facing(V, T, np.broadcast_to([D45, D45, 0], (len(T), 3))), mirror=True, angle=60)
    # ---- the two round lamps: a bright ring standing in the housing, a lens in it
    for c, r, lens, dome, ax in ((P1, 0.0480, 0.0420, 0.0110, (1, 0.10, 0.03)), (P2, 0.0510, 0.0335, 0.0150, (1, 0.12, 0.03))):
        V, T = disc(c, ax, [(r + 0.0005, -0.060), (r + 0.0005, 0.0000), (r - 0.0006, 0.0022), (r - 0.0030, 0.0030), (r - 0.0050, 0.0014), (lens + 0.0040, -0.0150), (lens + 0.0010, -0.0175), (lens, -0.0140)], 40)
        under = lambda P: glassF(P, 0.0) + 0.0035
        V, T, _ = split(V, T, under, snap=0.1)
        V, T = compact(V, T[side(V, T, under)])
        K.add("Chrome", V, T, mirror=True, angle=40)
        on = c is P2  # of the two the outer one is the dipped beam
        edge = np.linspace(1, 0.84, 3) if on else np.linspace(1, 0, 6)
        K.add("Projector", *disc(c, ax, [(lens * k, -0.0145 + dome * (1 - k * k)) for k in edge], 32), mirror=True, angle=80)
        ax_ = unit(np.array(ax, float))
        if on:
            for mat, ks in (("BeamRim", (0.84, 0.78, 0.72)), ("Beam", (0.72, 0.48, 0.24, 0))):
                K.add(mat, *disc(c, ax, [(lens * k, -0.0145 + dome * (1 - k * k)) for k in ks], 32), mirror=True, angle=80)
            continue
        K.add("LampGlow", *disc(np.array(c) - ax_ * 0.0143, ax, [(lens * 0.34 * k, dome * (1 - (0.34 * k) ** 2) + 0.0006) for k in (1, 0.6, 0)], 16), mirror=True, angle=80)
    # ---- indicator: a clear reflector with upright flutes, an amber bulb behind it
    R = sg.Polygon(inset(O, 0.0065)).intersection(sg.Polygon([(TURN, 0.50), (0.4, 0.50), (0.4, 0.75), (TURN - 0.012, 0.75)]))
    w0, w1 = R.bounds[0], R.bounds[2]
    per, m = 0.0082, 4
    s = np.arange(w0 + 0.001, w1 - 0.0006, per / m)
    lo, hi = [], []
    for v in s:
        l = R.intersection(sg.LineString([(v, 0.4), (v, 0.8)]))
        lo.append(l.bounds[1]), hi.append(l.bounds[3])
    lo, hi = np.array(lo), np.array(hi)
    t = np.linspace(0, 1, 5)
    Z = lo[:, None] + (hi - lo)[:, None] * t
    S = np.repeat(s[:, None], len(t), 1)
    dp = 0.0125 + 0.0024 * np.cos(2 * np.pi * (s - w0) / per)
    dp = dp[:, None] * (0.55 + 0.45 * np.sin(np.pi * t)) * np.interp(hi - lo, [0, 0.03], [0.35, 1])[:, None]
    V = on45(glassF, S.ravel(), Z.ravel())
    V = V - M.normals(lambda q: glassF(q, 0.0), V) * dp.ravel()[:, None]
    T = grid(len(s), len(t))
    K.add("Chrome", V, facing(V, T, np.broadcast_to([D45, D45, 0], (len(T), 3))), mirror=True, angle=60)
    c = on45(glassF, [0.176], [0.648])[0]
    ax = unit(np.array([0.80, 0.62, 0.05]))
    K.add("Amber", *disc(c - ax * 0.0125, ax, [(0.0075, -0.004), (0.0072, 0.002), (0.0052, 0.0042), (0, 0.0052)], 12), mirror=True, angle=70)


def offring(p, d):
    "the closed outline p moved inwards by d"
    t = unit(np.roll(p, -1, 0) - np.roll(p, 1, 0))
    return p + np.stack([-t[:, 1], t[:, 0]], 1) * d


def pocket(K, outline, F, depth, n=130, x0=0.0010, mirror=False):
    "a dark hole behind an opening in the front, outline given as (y, z)"
    p = offring(ccw(resample(outline, n, closed=True)), -0.0015)  # starts just below the paint
    x = xf(F, p[:, 0], p[:, 1]) - 0.0012
    a = np.stack([x - x0, p[:, 0], p[:, 1]], 1)
    V = np.concatenate([a, a - [depth, 0, 0]])
    c = np.r_[0, p.mean(0)]
    T = grid(2, n, False, True)
    K.add("Under", V, facing(V, T, (c - V[T].mean(1)) * [0, 1, 1]), angle=60, mirror=mirror)
    P, T = patch(p, 0.12)
    V = np.stack([xf(F, P[:, 0], P[:, 1]) - depth, P[:, 0], P[:, 1]], 1)
    K.add("Under", V, facing(V, T, np.broadcast_to([1.0, 0, 0], (len(T), 3))), angle=60, mirror=mirror)


KF = lambda P: U(P, True) - flare(P)  # the surface the kidneys sit in


def kidneys(K):
    o = ccw(resample(kidO, 80, closed=True))
    prof = ((-0.0018, -0.0060), (-0.0016, -0.0020), (0.0012, 0.0040), (0.0028, 0.0072), (0.0060, 0.0092), (0.0100, 0.0088), (0.0132, 0.0060), (0.0146, 0.0020), (0.0150, -0.0300))
    R = []
    for d, h in prof:
        q = offring(o, d)
        x = xf(KF, q[:, 0], q[:, 1])
        P = np.stack([x, q[:, 0], q[:, 1]], 1)
        n = unit(M.normals(KF, P) * [1, 0.4, 0.6])
        R.append(P + n * h)
    V = np.concatenate(R)
    T = grid(len(R), len(o), False, True)
    m = np.concatenate([0.5 * (R[3] + R[6]) - [0.012, 0, 0]] * len(R))
    K.add("Chrome", V, facing(V, T, V[T].mean(1) - m[T].mean(1)), angle=50, mirror=True)
    inner = offring(o, 0.0149)
    pocket(K, inner, KF, 0.075, 90, 0.0295, True)
    # upright black bars, rounded at the front
    S = sg.Polygon(inner)
    y0, _, y1, _ = S.bounds
    for y in np.linspace(y0, y1, 13)[1:-1]:
        l = S.intersection(sg.LineString([(y, 0.4), (y, 0.8)])).bounds
        z = np.linspace(l[1] - 0.001, l[3] + 0.001, 7)
        P = np.stack([xf(KF, 0 * z + y, z), 0 * z + y, z], 1)
        n = unit(M.normals(KF, P) * [1, 0, 1])
        P = P + n * (0.0015 + 0.0030 * np.sin(np.pi * np.linspace(0, 1, 7)))[:, None]
        K.add("GlossBlack", *sweep(P, np.array([(-0.0019, -0.030), (0.0019, -0.030), (0.0022, -0.0012), (-0.0022, -0.0012)]), n, caps=False), angle=30, mirror=True)
        K.add("GlossBlack", *sweep(P, np.array([(-0.0022, -0.0014), (0.0022, -0.0014), (0.0013, 0.0004), (-0.0013, 0.0004)]), n, caps=False), angle=30, mirror=True)


def mesh_(K, region, F, back, a, wide, w=0.0013, mirror=False, view=None):
    "a grille of six-sided cells: the edges of the cells as narrow flat strips with a short side wall below"
    x0, y0, x1, y1 = region.bounds
    E, H = set(), {}
    for i in range(int(-(x1 - x0) / a / wide) - 2, int((x1 - x0) / a / wide) + 3):
        for j in range(-14, 15):
            c = np.array([0.5 * (x0 + x1) + 1.5 * a * wide * i, 0.5 * (y0 + y1) + np.sqrt(3) * a * (j + 0.5 * (i % 2))])
            r = [c + a * np.array([wide * np.cos(k * np.pi / 3), np.sin(k * np.pi / 3)]) for k in range(6)]
            key = [tuple(np.round(q / 1e-5).astype(int)) for q in r]
            for k in range(6):
                H[key[k]] = r[k]
                E.add(tuple(sorted((key[k], key[(k + 1) % 6]))))
    Q, T, N, k = [], [], [], 0
    for p, q in sorted(E):
        l = sg.LineString([H[p], H[q]]).intersection(region)
        for g in getattr(l, "geoms", [l]):
            if g.length < 0.0015:
                continue
            e = np.array(g.coords)[[0, -1]]
            t = unit((e[1] - e[0])[None])[0]
            v = np.array([-t[1], t[0]]) * w
            up = v if v[1] > 0 else -v  # the wall that is seen from above
            P = np.array([e[0] - v, e[1] - v, e[1] + v, e[0] + v])
            Q.append((P, np.array([e[0] + up, e[1] + up])))
    P = np.concatenate([q[0] for q in Q])
    W = np.concatenate([q[1] for q in Q])
    V = np.stack([xf(F, P[:, 0], P[:, 1]) - back, P[:, 0], P[:, 1]], 1)
    B = np.stack([xf(F, W[:, 0], W[:, 1]) - back, W[:, 0], W[:, 1]], 1)
    T = np.concatenate([np.array([(0, 1, 2), (0, 2, 3)]) + 4 * i for i in range(len(Q))])
    K.add("Trim", V, facing(V, T, np.broadcast_to([1.0, 0, 0], (len(T), 3))), np.tile(unit(np.array([1.0, 0, 0.35])), (len(V), 1)), mirror=mirror)
    m = len(B)
    B = np.concatenate([B, B - [0.0085, 0, 0]])
    T = np.concatenate([np.array([(0, 1, m + 1), (0, m + 1, m)]) + 2 * i for i in range(len(Q))])
    K.add("Trim", B, facing(B, T, np.broadcast_to([0, 0, 1.0], (len(T), 3))), np.tile([0, 0, 1.0], (len(B), 1)), mirror=mirror)


def intake(K):
    pocket(K, intO, fbU, 0.085, 150)
    mesh_(K, sg.Polygon(intO).buffer(0.001), fbU, 0.0150, 0.0092, 1.30)


FOG = np.array([0.5350, 0.5787, 0.3164])  # middle of the fog lamp


def fog(K):
    o = ccw(resample(fogO, 110, closed=True))
    w = offring(o, -0.0018)  # starts just below the paint
    A = on45(fbU, w[:, 0], w[:, 1], -0.0024)
    i = offring(o, 0.0035)
    # a painted wall runs straight back into the bumper: deep at the inner end, short at the outer end, where the lamp sits
    B = on45(fbU, i[:, 0], i[:, 1]) - np.outer(np.interp(o[:, 0], [-0.13, -0.02, 0.05, 0.09], [0.050, 0.046, 0.030, 0.012]), [1, 0, 0])
    m = on45(fbU, [o[:, 0].mean()], [o[:, 1].mean()], 0.02)[0]
    V = np.concatenate([A, B])
    T = grid(2, len(o), False, True)
    K.add("Paint", V, facing(V, T, m - V[T].mean(1)), angle=40, mirror=True)
    C = np.stack([np.minimum(B[:, 0] - 0.004, 0.462), B[:, 1], B[:, 2]], 1)
    V = np.concatenate([B, C])
    K.add("Under", V, facing(V, T, m - V[T].mean(1)), angle=50, mirror=True)
    T = fill(C[:, 1:])
    K.add("Under", C, facing(C, T, np.broadcast_to([1.0, 0, 0], (len(T), 3))), angle=60, mirror=True)
    # the lamp: turned a little outwards, in a black ring
    ax = unit(np.array([0.84, 0.54, 0.0]))
    l = unit(np.cross([0, 0, 1.0], ax))
    wide = lambda V: V + np.outer((V - FOG) @ l, l) * 0.12  # a little wider than high
    r = 0.0375
    V, T = disc(FOG, ax, [(r + 0.0085, -0.050), (r + 0.0085, -0.0020), (r + 0.0065, 0.0005), (r + 0.0030, 0.0010), (r + 0.0018, -0.0010)], 36)
    K.add("Trim", wide(V), T, mirror=True, angle=45)
    V, T = disc(FOG, ax, [(r + 0.0020, -0.0012), (r + 0.0012, 0.0010), (r - 0.0004, 0.0010), (r - 0.0014, -0.0040)], 36)
    K.add("Chrome", wide(V), T, mirror=True, angle=45)
    V, T = disc(FOG, ax, [((r - 0.001) * k, -0.004 - 0.030 * (1 - k * k)) for k in np.linspace(1, 0, 6)], 30)
    K.add("Chrome", wide(V), T, mirror=True, angle=80)
    K.add("LampGlow", *disc(FOG - ax * 0.022, ax, [(0.0060, -0.012), (0.0060, 0.0), (0.0040, 0.0035), (0, 0.0048)], 10), mirror=True, angle=60)
    V, T = disc(FOG, ax, [(r * k, -0.0005 + 0.0060 * (1 - k * k)) for k in np.linspace(1, 0, 4)], 30)
    K.add("LampGlass", wide(V), T, mirror=True, angle=80)


SIGN = np.array([0.5866, 0, 0.0])  # the maker's sign on the bonnet


def build(K, PT):
    lamp(K)
    kidneys(K)
    intake(K)
    fog(K)
    # ---- number plate
    c = np.array([0.7370, 0, 0.4300])
    v, t = rbox((0.0110, 0.532, 0.124), 0.0035, 1)
    K.add("Trim", v + c - [0.0062, 0, 0], t)
    plate(K, c, (1, 0, 0.004))
    # ---- the maker's sign
    S = SIGN + [0, 0, float(zt(U, SIGN[0], 0.0))]
    n = M.normals(lambda P: U(P, True), S[None])[0]
    up = np.array([-n[2], 0, n[0]])  # towards the windscreen
    at = lambda u, v, d: S + np.outer(u, (0, 1.0, 0)) + np.outer(v, up) + np.outer(d, n)
    for mat, V, T in roundel(at, 0.0410):
        K.add(mat, V, T, angle=40)
    # ---- cover of the towing eye (right side only)
    q = resample(np.array(rounded([(0.3330, 0.4240), (0.3770, 0.4240), (0.3770, 0.4580), (0.3330, 0.4580)], 0.008, 4)), 44, closed=True)
    P = np.stack([xf(fbU, q[:, 0], q[:, 1]), q[:, 0], q[:, 1]], 1)
    n = M.normals(fbU, P)
    V, T = sweep(P + n * 0.0002, np.array([(-0.0008, -0.001), (0.0008, -0.001), (0.0008, 0.0002), (-0.0008, 0.0002)]), n, closed=True)
    K.add("Under", V * [1, -1, 1], T[:, ::-1], angle=30)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_front.pkl", "wb"))
