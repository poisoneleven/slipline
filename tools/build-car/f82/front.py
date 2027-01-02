# details of the front: lamps with their rings, kidneys, the three intakes, number plate, the maker's sign
import shapely
from cutbody import *
from onbody import *


def glassF(P, edge=1.0):
    "the lamp's cover: flush with the body, bevelled along its outline"
    return U(P) + 0.0008 + edge * 0.0034 * (1 - ss(np.abs(sdf(V45f(P), lampO)), 0.003, 0.014))


def on45(F, s, z, off=0.0):
    "points on the front corner, given as seen from 45 degrees; off = how far in front of the surface"
    s, z = np.broadcast_arrays(np.asarray(s, float), np.asarray(z, float))
    s, z = s.ravel(), z.ravel()
    at = lambda t: np.stack([(t - s) * D45, (t + s) * D45, z], 1)
    t = bis(lambda t: F(at(t)), np.full(len(s), 0.35), np.full(len(s), 1.35))
    return at(t + off)


ccw = lambda p: p if sg.Polygon(p).exterior.is_ccw else p[::-1]
P1, P2 = np.array([0.5610, 0.5560, 0.6045]), np.array([0.4700, 0.6840, 0.6190])  # middles of the two rings, measured in two photographs
OUT = np.array([0.832, 0.555, 0.0])  # the way the lamp looks


def strip(K, mat, A, B, f, angle=40, mirror=True):
    "a surface between two rows of points, facing f"
    V = np.concatenate([A, B])
    T = grid(2, len(A))
    f = np.asarray(f, float)
    K.add(mat, V, facing(V, T, np.broadcast_to(f, (len(T), 3)) if f.ndim == 1 else f[T[:, 0] % len(A)]), angle=angle, mirror=mirror)


def lamp(K):
    inn = inset(lampO, 0.0045)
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
    P, T = patch(resample(O, 130, closed=True), 0.022, lines=[(resample(inset(O, 0.0045), 110, closed=True), True), (resample(inset(O, 0.011), 90, closed=True), True)], minang=20)
    d = np.maximum(-sdf(P, O), 0)
    G = on45(glassF, P[:, 0], P[:, 1])
    deep = np.interp(P[:, 0], [-0.17, -0.12, -0.075, 0.215, 0.26, 0.40], [0.010, 0.030, 0.076, 0.078, 0.040, 0.012])
    deep = 0.0003 + deep * (1 - (1 - np.clip(d / 0.0115, 0, 1)) ** 2)
    K.add("LampBody", G - np.outer(deep, [D45, D45, 0]), facing(G, T, np.broadcast_to([D45, D45, 0], (len(T), 3))), mirror=True, angle=60)
    # ---- the two rings: bright tubes, flat above and below, each around a lens in a black frame
    l = unit(np.cross([0, 0, 1.0], OUT))
    up = np.array([0, 0, 1.0])
    a = np.linspace(0, 2 * np.pi, 56, endpoint=False)
    sq = lambda v, p: np.sign(v) * np.abs(v) ** p
    for c, tilt, on in ((P1, 0.10, False), (P2, 0.10, True)):
        o = np.stack([0.0500 * sq(np.cos(a), 0.86), 0.0435 * sq(np.sin(a), 0.74)], 1)
        o[:, 0] += tilt * o[:, 1]
        at = lambda q, x: c + np.outer(q[:, 0], l) + np.outer(q[:, 1], up) + np.outer(np.broadcast_to(x, len(q)), OUT)
        prof = [(1.00, -0.004), (1.00, 0.0025), (0.945, 0.0048), (0.885, 0.0025), (0.870, -0.004)]
        for mat, rows in (("BeamRim", prof),):
            V = np.concatenate([at(o * k, x) for k, x in rows])
            T = grid(len(rows), len(a), False, True)
            m = np.concatenate([at(o * 0.935, -0.006)] * len(rows))
            K.add(mat, V, facing(V, T, V[T].mean(1) - m[T].mean(1)), mirror=True, angle=60)
        rows = [(1.03, -0.040), (1.03, 0.000), (1.00, 0.001)]
        V = np.concatenate([at(o * k, x) for k, x in rows])
        T = grid(len(rows), len(a), False, True)
        K.add("GlossBlack", V, facing(V, T, V[T].mean(1) - c), mirror=True, angle=40)
        rows = [(0.872, 0.0), (0.80, -0.0125), (0.62, -0.0200)]
        V = np.concatenate([at(o * k, x) for k, x in rows])
        T = grid(len(rows), len(a), False, True)
        K.add("Chrome", V, facing(V, T, np.broadcast_to(OUT, (len(T), 3))), mirror=True, angle=30)
        # the lens in its middle; of the two lamps the outer one is the dipped beam
        bulge = lambda v: -0.0195 + 0.010 * (1 - (v / 0.64) ** 2)
        for mat, k in (("Projector", (0.64, 0.52)), ("BeamRim", (0.52, 0.36)), ("Beam", (0.36, 0.18, 0.0))) if on else (("Projector", (0.64, 0.45, 0.25, 0.0)),):
            V = np.concatenate([at(o * v, bulge(v)) for v in k])
            T = grid(len(k), len(a), False, True)
            K.add(mat, V, facing(V, T, np.broadcast_to(OUT, (len(T), 3))), mirror=True, angle=80)
    # ---- the brow: a bright shelf along the upper edge that cuts the tops of the rings, with a narrow light in it
    s = np.linspace(-0.120, 0.315, 44)
    top = np.array([sg.LineString([(v, 0.4), (v, 0.9)]).intersection(sg.Polygon(O)).bounds[3] for v in s])
    top = smooth(np.stack([s, top], 1), 3)[:, 1]
    w = np.interp(s, [-0.120, -0.07, 0.00, 0.20, 0.27, 0.315], [0.004, 0.011, 0.0165, 0.0165, 0.011, 0.003])  # its width
    rows = [(-1.0, 0.050), (-1.0, 0.0165), (-0.92, 0.0155), (-0.35, 0.0220), (0.0, 0.0300)]
    R = [on45(glassF, s, top - 0.0085 + k * w, -dd * np.interp(w, [0.003, 0.0165], [0.45, 1.0])) for k, dd in rows]
    V = np.concatenate(R)
    T = grid(len(R), len(s))
    K.add("Chrome", V, facing(V, T, V[T].mean(1) - np.concatenate([on45(glassF, s, top - 0.006, -0.070)] * len(R))[T].mean(1)), mirror=True, angle=40)
    R = [on45(glassF, s, top - 0.0085 - k * w, -dd * np.interp(w, [0.003, 0.0165], [0.45, 1.0])) for k, dd in ((0.90, 0.0152), (0.78, 0.0135), (0.62, 0.0168))]
    strip(K, "LampGlow", R[0], R[1], (D45, D45, -0.3))
    strip(K, "LampGlow", R[1], R[2], (D45, D45, 0.6))
    # ---- bright strip along the lower edge
    s = np.linspace(-0.150, 0.262, 44)
    bot = np.array([sg.LineString([(v, 0.4), (v, 0.9)]).intersection(sg.Polygon(O)).bounds[1] for v in s])
    bot = smooth(np.stack([s, bot], 1), 2)[:, 1]
    w = np.interp(s, [-0.150, -0.11, -0.05, 0.20, 0.262], [0.002, 0.0085, 0.0060, 0.0060, 0.002])
    strip(K, "Chrome", on45(glassF, s, bot + 0.0012, -0.0050), on45(glassF, s, bot + 0.0012 + w, -0.0150), (D45, D45, 1.0))
    # ---- between ring and outer end: bright slats, above them the amber reflector
    for k, (z0, s0, s1) in enumerate(((0.6130, 0.226, 0.272), (0.6260, 0.226, 0.286), (0.6390, 0.226, 0.299), (0.6520, 0.226, 0.309), (0.6640, 0.226, 0.298))):
        s = np.linspace(s0, s1, 7)
        A, B = on45(glassF, s, 0 * s + z0, -0.012), on45(glassF, s, 0 * s + z0 + 0.0042, -0.030)
        strip(K, "Chrome", A, B, (D45, D45, 0.8))
        strip(K, "Chrome", A, A - [0.012, 0.012, 0.003], (D45, D45, -2.0))
    q = closed(A_((0.300, 0.6630), (0.332, 0.6740), (0.352, 0.6860), (0.344, 0.6900), (0.318, 0.6880), (0.296, 0.6780)), 0.002, 40)
    P, T = patch(q, 0.012)
    V = on45(glassF, P[:, 0], P[:, 1], -0.0095)
    K.add("Amber", V, facing(V, T, np.broadcast_to([D45, D45, 0], (len(T), 3))), mirror=True, angle=60)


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
    # ---- bright frame: narrow above, below and inside, outwards a field that reaches the lamp
    o = ccw(resample(kidO, 110, closed=True))
    ln = sg.LineString(np.r_[kidI, kidI[:1]])
    i = np.array([ln.interpolate(ln.project(sg.Point(q))).coords[0] for q in o])
    i = smooth(i, 3, closed=True)
    w = np.linalg.norm(i - o, axis=1)[:, None]
    n2 = unit(i - o)
    R = []
    for f, d, h in ((0, -0.0018, -0.0060), (0, -0.0014, -0.0016), (0, 0.0012, 0.0028), (0, 0.0030, 0.0046), (1, -0.0030, 0.0040), (1, -0.0012, 0.0022), (1, 0.0, -0.0010), (1, 0.0004, -0.0300)):
        q = o + n2 * (f * w + d)
        P = np.stack([xf(KF, q[:, 0], q[:, 1]), q[:, 0], q[:, 1]], 1)
        R.append(P + unit(M.normals(KF, P) * [1, 0.4, 0.6]) * h)
    V = np.concatenate(R)
    T = grid(len(R), len(o), False, True)
    m = np.concatenate([0.5 * (R[2] + R[5]) - [0.014, 0, 0]] * len(R))
    K.add("Chrome", V, facing(V, T, V[T].mean(1) - m[T].mean(1)), angle=50, mirror=True)
    pocket(K, i, KF, 0.080, 90, 0.0285, True)
    # ---- upright black double bars
    S = sg.Polygon(i).buffer(0.0003)
    y0, _, y1, _ = S.bounds
    for yc in np.linspace(y0, y1, 9)[1:-1]:
        for y in (yc - 0.0062, yc + 0.0062):
            l = S.intersection(sg.LineString([(y, 0.4), (y, 0.8)])).bounds
            z = np.linspace(l[1], l[3], 7)
            P = np.stack([xf(KF, 0 * z + y, z), 0 * z + y, z], 1)
            n = unit(M.normals(KF, P) * [1, 0, 1])
            P = P + n * (-0.0050 + 0.0050 * np.sin(np.pi * np.linspace(0, 1, 7)))[:, None]
            K.add("GlossBlack", *sweep(P, np.array([(-0.0019, -0.036), (0.0019, -0.036), (0.0023, -0.0012), (0.0012, 0.0004), (-0.0012, 0.0004), (-0.0023, -0.0012)]), n, caps=False), angle=30, mirror=True)


def mesh_(K, region, F, back, a, wide, w=0.0013, mirror=False):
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
    Q = []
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
    "the middle one: a painted edge that runs in, behind it the grille"
    o = ccw(resample(intO, 200, closed=True))
    i = offring(o, 0.0060)
    A = np.stack([xf(body, o[:, 0], o[:, 1]), o[:, 0], o[:, 1]], 1) - [0.0006, 0, 0]
    B = np.stack([xf(body, i[:, 0], i[:, 1]) - 0.0220, i[:, 0], i[:, 1]], 1)
    V = np.concatenate([A, B])
    T = grid(2, len(o), False, True)
    c = np.r_[0.74, o.mean(0)]
    K.add("Paint", V, facing(V, T, (c - V[T].mean(1)) * [0, 1, 3]), angle=40)
    pocket(K, i, body, 0.100, 150, 0.0215)
    mesh_(K, sg.Polygon(i).buffer(0.001), body, 0.0280, 0.0100, 1.30)


# the outer intake in front of each wheel, as seen from 45 degrees (way across the corner, height): the winglet's lower edge, the lip's
# front edge, the front edge of the blade
WING = A_((-0.2520, 0.3065), (-0.2400, 0.3100), (-0.1950, 0.3270), (-0.1560, 0.3300), (-0.1170, 0.3320), (-0.0600, 0.3370), (-0.0035, 0.3440), (0.0330, 0.3530), (0.0650, 0.3680), (0.0950, 0.3900), (0.1180, 0.4045))
LIP = A_((-0.1900, 0.2290), (-0.1760, 0.2170), (-0.1485, 0.2000), (-0.1117, 0.1830), (-0.0600, 0.1785), (-0.0099, 0.1780), (0.0400, 0.1790), (0.0742, 0.1830), (0.0900, 0.1930), (0.1000, 0.2120))
BLADE = A_((0.1420, 0.3950), (0.1470, 0.3700), (0.1290, 0.3170), (0.1080, 0.2400), (0.1000, 0.2120), (0.0960, 0.1650))  # its front edge; towards the wheel it runs back to
BACK_ = A_((0.5360, 0.7640, 0.3950), (0.5290, 0.7640, 0.3700), (0.5110, 0.7600, 0.3170), (0.4870, 0.7530, 0.2400), (0.4750, 0.7480, 0.2120), (0.4520, 0.7350, 0.1650))


def side_intake(K):
    F = body
    flat = lambda P: F(np.stack([P[:, 0], P[:, 1], np.maximum(P[:, 2], 0.310)], 1))  # upright, also where the bumper below it comes forward
    at = lambda q, d: on45(lambda P: F(P) + np.resize(d, len(P)), q[:, 0], q[:, 1])  # d below the paint
    edge = resample(outO, 220, closed=True)
    # ---- the painted wall along the upper and the inner edge
    up = edge[(edge[:, 1] > 0.214) & ~((edge[:, 0] > 0.17) & (edge[:, 1] < 0.34))]
    j = np.argmax(np.linalg.norm(np.diff(np.r_[up, up[:1]], axis=0), axis=1)) + 1
    up = np.roll(up, -j, 0)
    c = np.array([0.0, 0.30])
    A, B = at(up, 0.0006), at(up + unit(c - up) * 0.004, 0.0300)
    strip(K, "Paint", A, B, np.r_[0.60, 0.62, 0.30] - A)
    strip(K, "Under", B, B - [0.06, 0.05, 0], np.r_[0.60, 0.62, 0.30] - A)
    # ---- the winglet in the upper part: its lower edge is flush with the paint, upwards it lies deeper
    w = curve(WING, 1, 40)
    top = np.array([sg.LineString([(s, 0.30), (s, 0.60)]).intersection(sg.Polygon(outO)).bounds[3] for s in w[:, 0].clip(-0.232, 0.116)])
    top = np.stack([w[:, 0], np.maximum(top + 0.001, w[:, 1] + 0.0005)], 1)
    rows = [w * (1 - k) + top * k for k in (0, 0.02, 0.10, 0.4, 0.7, 1.0)]
    deep = [0.0042, 0.0016, 0.0034, 0.0115, 0.0200, 0.0290]
    G = [at(q, d) for q, d in zip(rows, deep)]
    V = np.concatenate(G)
    T = grid(len(G), len(w))
    K.add("Paint", V, facing(V, T, np.broadcast_to([D45, D45, 0.2], (len(T), 3))), angle=50, mirror=True)
    L_ = at(w + [0, 0.006], 0.060)
    strip(K, "Paint", G[0], L_, (0.1, 0.1, -1.0))
    # ---- the lip below: a sharp front edge, from there up and back to the grille
    l = curve(LIP, 1, 40)
    k = np.linspace(0, 1, len(l))
    low = at(l, np.interp(k, [0, 0.10], [0.0040, 0.0]))
    y, z = (np.interp(k, [0, 0.12, 0.25, 0.50, 0.75, 1.0], v) for v in ([0.452, 0.487, 0.517, 0.575, 0.641, 0.722], [0.288, 0.256, 0.234, 0.222, 0.217, 0.222]))
    high = np.stack([xf(flat, y, z) - 0.0610, y, z], 1)
    mid_ = 0.5 * (low + high) + np.outer(np.sin(np.pi * k), [0.006, 0.006, -0.006])
    V = np.concatenate([low - [0.0012, 0.0012, -0.0012], low * 0.90 + high * 0.10 + [0, 0, 0.0016], mid_, high])
    T = grid(4, len(l))
    K.add("Paint", V, facing(V, T, np.broadcast_to([0.4, 0.4, 1.0], (len(T), 3))), angle=40, mirror=True)
    strip(K, "Paint", low - [0.0012, 0.0012, -0.0012], low - [0.045, 0.040, 0.004], (0.2, 0.2, -1.0))
    # ---- inner wall: from the bar beside the middle intake to the grille
    s = edge[(edge[:, 0] < -0.17) & (edge[:, 1] < 0.312) & (edge[:, 1] > 0.214)]
    s = resample(s[np.argsort(s[:, 1])], 12)
    A = at(s, 0.0008)
    q = np.linspace(0, 1, len(s))[:, None]
    B = np.array([0.655, 0.470, 0.285]) * (1 - q) + np.array([0.650, 0.500, 0.345]) * q
    strip(K, "Paint", A, B, (0.9, 0.3, 0.1), angle=180)
    # ---- the blade: an upright fin whose face runs back towards the wheel, beside it the slot for the air around it
    z = np.linspace(0.166, 0.392, 16)
    A = on45(lambda P: F(P) + 0.0045, np.interp(z, BLADE[::-1, 1], smooth(BLADE[::-1, :1], 1)[:, 0] if False else BLADE[::-1, 0]), z)
    A[:, :2] = smooth(A, 3)[:, :2]
    B = np.stack([np.interp(z, BACK_[::-1, 2], BACK_[::-1, 0]), np.interp(z, BACK_[::-1, 2], BACK_[::-1, 1]), z], 1)
    R = [A - [0.035, 0.0, 0], A - [0.002, 0.0015, 0], A + [0, 0.0012, 0], 0.5 * (A + B) + [0.003, 0.003, 0], B]
    V = np.concatenate(R)
    T = grid(len(R), len(z))
    f = np.array([1.0, 0.25, 0])
    K.add("Paint", V, facing(V, T, np.where((np.arange(len(T)) < 2 * (len(z) - 1))[:, None], [0.0, -1.0, 0], f)), angle=45, mirror=True)
    strip(K, "Under", B, B - [0.10, -0.01, 0], (0.2, 1.0, 0))
    e = edge[(edge[:, 0] > 0.17) & (edge[:, 1] < 0.345) & (edge[:, 1] > 0.15)]
    e = e[np.argsort(e[:, 1])]
    C = at(e, 0.0006)
    strip(K, "Paint", C, C - [0.022, 0.006, 0], (0.3, -1.0, 0))
    strip(K, "Under", C - [0.022, 0.006, 0], C - [0.140, 0.010, 0], (0.3, -1.0, 0))
    # ---- grille and a dark back wall
    R = sg.Polygon([(0.450, 0.275), (0.487, 0.238), (0.520, 0.215), (0.575, 0.203), (0.641, 0.198), (0.712, 0.203), (0.722, 0.300), (0.742, 0.365), (0.745, 0.400), (0.640, 0.408), (0.520, 0.396), (0.460, 0.370)])
    mesh_(K, R, flat, 0.0620, 0.0100, 1.30, mirror=True)
    q = resample(np.array(R.buffer(0.03).exterior.coords)[:-1], 60, closed=True)
    P, T = patch(ccw(q), 0.05)
    V = np.stack([xf(flat, P[:, 0], P[:, 1]) - 0.085, P[:, 0], P[:, 1]], 1)
    K.add("Under", V, facing(V, T, np.broadcast_to([1.0, 0, 0], (len(T), 3))), angle=60, mirror=True)


SIGN = 0.6960  # height of the maker's sign above the kidneys
PLATE = np.array([0.7905, 0, 0.4320])
BEND = 0.42  # the plate follows the bumper's bend a little: so much further back at the distance y, times y squared


def bent(K, c):
    "number plate with its holder, bent like the bumper behind it"
    o = np.asarray(rounded([(-0.26, -0.055), (0.26, -0.055), (0.26, 0.055), (-0.26, 0.055)], 0.007, 4), float)
    P, T = patch(resample(o, 110, closed=True), 0.05)
    at = lambda q, d: np.stack([c[0] - BEND * q[:, 0] ** 2 + d, q[:, 0], c[2] + q[:, 1]], 1)
    N = unit(np.stack([0 * P[:, 0] + 1, 2 * BEND * P[:, 0], 0 * P[:, 0]], 1))
    V = at(P, 0.0)
    K.add("Plate", V, facing(V, T, N[T[:, 0]]), N, uv=np.stack([P[:, 0] / 0.52 + 0.5, 0.5 - P[:, 1] / 0.11], 1))
    q = ccw(resample(np.asarray(rounded([(-0.266, -0.061), (0.266, -0.061), (0.266, 0.061), (-0.266, 0.061)], 0.009, 4), float), 110, closed=True))
    i = offring(q, 0.0035)
    back = np.stack([np.minimum(xf(body, q[:, 0], q[:, 1] + c[2]) - 0.003, at(q, -0.006)[:, 0]), q[:, 0], q[:, 1] + c[2]], 1)
    R = [at(i, -0.0010), at(i, 0.0014), at(q, 0.0004), back]
    V = np.concatenate(R)
    T = grid(len(R), len(q), False, True)
    m = np.concatenate([at(i * 0.97, -0.004)] * len(R))
    K.add("Trim", V, facing(V, T, V[T].mean(1) - m[T].mean(1)), angle=40)


def build(K, PT):
    lamp(K)
    kidneys(K)
    intake(K)
    side_intake(K)
    bent(K, PLATE)
    # ---- the maker's sign
    S = np.array([float(xf(U, 0.0, SIGN)), 0, SIGN])
    n = M.normals(lambda P: U(P, True), S[None])[0]
    up = np.array([-n[2], 0, n[0]])  # towards the windscreen
    at = lambda u, v, d: S + np.outer(u, (0, 1.0, 0)) + np.outer(v, up) + np.outer(np.where(np.asarray(d) < 0, 4.0, 1.0) * d, n)
    for mat, V, T in roundel(at, 0.0410):
        K.add(mat, V, T, angle=40)
    # ---- cover of the towing eye (right side only) and parking sensors
    ring = lambda c, r, m: np.stack([c[0] + r * np.cos(np.linspace(0, 2 * np.pi, m, endpoint=False)), c[1] + r * np.sin(np.linspace(0, 2 * np.pi, m, endpoint=False))], 1)
    q = ring((0.4020, 0.4530), 0.0260, 40)
    P = np.stack([xf(body, q[:, 0], q[:, 1]), q[:, 0], q[:, 1]], 1)
    n = M.normals(body, P)
    V, T = sweep(P + n * 0.0002, np.array([(-0.0007, -0.001), (0.0007, -0.001), (0.0007, 0.0002), (-0.0007, 0.0002)]), n, closed=True)
    K.add("Under", V * [1, -1, 1], T[:, ::-1], angle=30)
    for c, mat in (((0.7440, 0.3220, 0.3720), "Paint"), ((0.5360, 0.7970, 0.4770), "Paint"), ((0.3620, 0.9050, 0.4740), "Trim")):
        S = M.project_on(body, np.array([c]), 6)
        n = M.normals(body, S)[0]
        K.add("Under", *disc(S[0], n, [(0.0112, -0.001), (0.0110, 0.0004), (0.0094, 0.0005)], 18), angle=60, mirror=True)
        K.add(mat, *disc(S[0], n, [(0.0094, 0.0001), (0.0090, 0.0010), (0.0060, 0.0014), (0, 0.0015)], 18), angle=50, mirror=True)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_front.pkl", "wb"))
