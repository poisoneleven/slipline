# details of the sides and the top: glass, black trim around it, mirrors, handles, rub strips, wipers, fuel flap
from rear import *
from screen import DEEP, PANEL, panel


def gapx(k, z):  # where a door gap runs at a given height
    g = L[k]
    g = g[np.argsort(g[:, 2])]
    return float(np.interp(z, g[:, 2], g[:, 0]))


ccw = lambda q: q if (q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)).sum() > 0 else q[::-1]
strip = lambda x: np.interp(-x, [0.35, 0.5, 1.1, 1.47, 2.0, 2.42], [0.5290, 0.5345, 0.5535, 0.5625, 0.5720, 0.5790])  # middle of the rub strips
# ---- the mirror's own axes: a outwards along its glass, b forwards, c up. Place and angle were fitted to four photographs, its shape to
# the outlines and the fold in seven (about 2 mm off)
SWEEP = np.radians(15.1)
C0 = np.array([-0.9263, 0.7986, 0.9675])
MU, MF = np.array([-np.sin(SWEEP), np.cos(SWEEP), 0]), np.array([np.cos(SWEEP), np.sin(SWEEP), 0])
loc = lambda P: (P - C0) @ np.stack([MU, MF, [0, 0, 1.0]]).T
MIR = SH["mirror"]
ramp = lambda t, w: 0.5 * (t + np.sqrt(t * t + w * w))  # 0 below, t above, soft in between


def face(a, c):  # how far forward its face lies: less towards the outer end and the top, and a little bulged
    f = MIR["face"]
    return f[0] - f[1] * a - f[2] * c - f[3] * (a - 0.075) ** 2 - f[4] * c * c


lip = lambda a: MIR["lip"][0] + MIR["lip"][1] * a  # height of the ledge's edge
ahead = lambda a: face(a, lip(a)) + MIR["ledge"][0] * (ramp(MIR["ledge"][1] - a, 0.02) / MIR["ledge"][1]) ** 1.4  # how far forward it lies


base = lambda a: MIR["bottom"][0] + MIR["bottom"][1] * np.clip(a, -0.06, 0.2)  # its underside, which rises towards the ledge's edge:
low_ = lambda a, b: base(a) + MIR["bottom"][2] * (ramp(b - (ahead(a) - 0.052), 0.015) / 0.052) ** 1.3


def rmax(a, b, r):  # like max, the edge between both rounded with a radius
    return np.minimum(np.maximum(a, b), -r) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0))


def house(P):
    "the shell: a face, four sides that run back to the rim, and along the lower half a ledge that ends in a nose towards the pillar"
    a, b, c = loc(P).T
    f = np.clip(b, -0.01, 0.13)
    out = a - MIR["out"][0] + MIR["out"][1] * (ramp(f - 0.012, 0.012) / 0.045) ** 1.6
    inn = ss(b, 0, 0.08) * (MIR["inner"][0] + MIR["inner"][1] * c) - a
    top = c - MIR["top"][0] + MIR["top"][1] * ramp(b - 0.02, 0.015)
    low = low_(a, f) - c
    main = smax(smax(out, inn, 0.01), smax(top, low, 0.01), 0.044)
    main = smax((b - face(a, c)) / np.hypot(1, MIR["face"][1]), main, 0.018 + 0.022 * ss(c, -0.005, 0.045))
    nose = smax((b - ahead(a)) / 1.06, (c - lip(a) + 0.32 * (b - ahead(a)) - 0.004) / 1.05, 0.014)
    nose = smax(nose, low, 0.022)
    nose = smax(nose, smax((MIR["nose"][0] - MIR["nose"][1] * b - a) / 1.12, a - MIR["ledge"][1] + 0.01, 0.01), 0.022)
    return smin(main, nose, 0.018)


def foot(P):  # its black foot: a small prow between the nose and the door
    x, y, z = P.T
    prow = rmax(x + 0.7790, 0.577 * (x + 0.779) - 0.817 * (z - 0.928), 0.012)
    return rmax(rmax(np.maximum(prow, -0.905 - x), y - 0.7930, 0.006), np.maximum(0.8955 - z, z - 0.9360), 0.005)


def mirror(K):
    F1 = lambda P: rmax(house(P), -loc(P)[:, 1], 0.0030)
    V0, T0 = M.iso(F1, (-1.01, 0.725, 0.880), (-0.74, 1.015, 1.045), 0.0031, 3)
    well = lambda P: np.where(loc(P)[:, 1] < 0.004, -house(P) - 0.0080, -0.01)  # the hollow for the glass is built below
    V0, T0, _ = split(V0, T0, well, snap=0.2)
    V0, T0 = compact(V0, T0[side(V0, T0, well)])
    dark = lambda P: np.minimum(loc(P)[:, 1] - 0.0210, loc(P)[:, 2] - base(loc(P)[:, 0]) - 0.0035)  # rim and underside stay black
    V, T = M.iso(foot, (-0.92, 0.755, 0.885), (-0.76, 0.805, 0.945), 0.0040, 3)
    V, T, n = simplify(V, T, M.normals(foot, V), eps=0.0010, maxlen=0.06, angle=45)
    K.add("Trim", V, T, M.normals(foot, V), mirror=True)
    for h, mat in ((lambda P: dark(P), "Paint"), (lambda P: dark(P) - 0.005, "Trim")):  # the black part runs on a little below the painted one
        V, T, k = split(V0, T0, h, snap=0.2, proj=lambda P: M.project_on(F1, P, 1))
        sel = side(V, T, h) == (mat == "Trim")
        v, t = compact(V, T[sel])
        v, t = tidy(v, t)
        v, t, n = simplify(v, t, M.normals(F1, v), eps=0.0004 if mat == "Paint" else 0.0010, maxlen=0.04 if mat == "Paint" else 0.09, angle=20 if mat == "Paint" else 45)
        n = M.normals(F1, v)
        if mat == "Paint":
            v, t, n = refine(F1, v, t, n, 2.0, 0.007, 3)
        d = 0.0009 + 0.0022 * ss(dark(v), -0.0035, -0.0005) if mat == "Trim" else 0 * dark(v)
        K.add(mat, v - n * d[:, None], t, n, mirror=True)
    for a in 0.005 + 0.0203 * np.arange(5):  # five little ridges on its top edge keep the wind quiet
        u, w = [q.ravel() for q in np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 7), indexing="ij")]
        P = C0 + MU * (a + 0.0048 * w)[:, None] + MF * (0.037 + 0.0135 * u)[:, None]
        P = P + np.array([0, 0, 1.0]) * bis(lambda t: house(P + np.array([0, 0, 1.0]) * t[:, None]), np.zeros(63), np.full(63, 0.09))[:, None]
        V = P + M.normals(house, P) * (0.0028 * np.sqrt(np.maximum(1 - u * u, 0)) * np.cos(w * np.pi / 2) ** 1.3 - 0.0004)[:, None]
        T = grid(9, 7)
        K.add("Paint", V, facing(V, T, np.array([0, 0, 1.0])), angle=180, mirror=True)
    # the rim's inner edge, the hollow and its glass
    m = 52
    q = np.linspace(0, 2 * np.pi, m, endpoint=False)
    d = MU * np.cos(q)[:, None] + np.array([0, 0, 1.0]) * np.sin(q)[:, None] * 0.65
    ring = lambda b, h: (lambda o: o + d * bis(lambda t: house(o + d * t[:, None]) + h, np.zeros(m), np.full(m, 0.30))[:, None])(C0 + MU * 0.090 + MF * b)
    R = [ring(b, h) for b, h in ((0.0001, 0.0076), (0.0001, 0.0088), (0.0005, 0.0096), (0.0014, 0.0100), (0.0085, 0.0100))]
    V, T = np.concatenate(R), grid(len(R), m, False, True)
    n = np.concatenate([np.tile(-MF, (2 * m, 1)), np.tile(-MF, (m, 1)) - unit(d), np.tile(-unit(d), (2, 1))])
    K.add("Trim", V, facing(V, T, n[T].mean(1)), angle=50, mirror=True)
    o = C0 + MU * 0.090 + MF * 0.0075
    G = np.concatenate([[o], ring(0.0075, 0.0095)])
    T = np.array([(0, 1 + (i + 1) % m, 1 + i) for i in range(m)])
    K.add("MirrorGlass", G, facing(G, T, np.broadcast_to(-MF, (m, 3))), mirror=True)
    # the black triangle in the corner of the window
    tri = sg.Polygon(dloI).buffer(-0.0008).intersection(sg.Polygon([(-0.60, 0.80), (-0.870, 0.80), (-0.9030, 0.945), (-0.9220, 0.992), (-0.9445, 1.050), (-0.60, 1.10)]))
    tri = tri.buffer(-0.004).buffer(0.004)
    onside(ccw(resample(np.array(tri.exterior.coords)[:-1], 80, closed=True)), body, 0.0030, "Trim", K, size=0.04, edge=0.0022, depth=0.010)


def handle(K):
    "a grip that rises from a pointed end and a fixed piece with the lock behind it"
    plain = lambda p: U(p, True) - flare(p)
    zc = lambda x: np.interp(-x, [1.695, 1.948], [0.8262, 0.8325])
    up_ = [(-1, -0.4), (-0.97, 0.30), (-0.80, 0.76), (-0.45, 0.97), (0, 1.03), (0.45, 0.97), (0.80, 0.76), (0.97, 0.30), (1, -0.4), (0.8, -1), (-0.8, -1)]
    for part, (xs, hh, out, th) in dict(
        grip=(
            [1.6950, 1.6965, 1.7010, 1.7100, 1.7250, 1.7450, 1.7700, 1.7950, 1.8200, 1.8450, 1.8620, 1.8695, 1.8705],
            [0.0025, 0.0060, 0.0092, 0.0122, 0.0140, 0.0150, 0.0156, 0.0162, 0.0168, 0.0175, 0.0180, 0.0178, 0.0165],
            [0.0035, 0.0040, 0.0060, 0.0110, 0.0175, 0.0235, 0.0275, 0.0292, 0.0298, 0.0298, 0.0296, 0.0295, 0.0295],
            [0.0025, 0.0040, 0.0052, 0.0062, 0.0070, 0.0076, 0.0080, 0.0082, 0.0083, 0.0083, 0.0082, 0.0074, 0.0060],
        ),
        lock=(
            [1.8725, 1.8735, 1.8800, 1.8950, 1.9150, 1.9320, 1.9420, 1.9470, 1.9480],
            [0.0170, 0.0188, 0.0204, 0.0212, 0.0214, 0.0206, 0.0186, 0.0150, 0.0125],
            [0.0295, 0.0295, 0.0296, 0.0296, 0.0288, 0.0262, 0.0215, 0.0150, 0.0120],
            [0.0060, 0.0074, 0.0082, 0.0083, 0.0083, 0.0083, 0.0080, 0.0070, 0.0050],
        ),
    ).items():
        x, hh, out, th = -np.array(xs), np.array(hh), np.array(out), np.array(th)
        V, n = surf(plain, x, zc(x), 0.0)
        up = unit(np.array([0, 0, 1.0]) - n * n[:, 2:])
        a = np.array(up_)
        G = V[:, None] + n[:, None] * (out[:, None] + th[:, None] * a[:, 1])[..., None] + up[:, None] * (hh[:, None] * a[:, 0])[..., None]
        if part == "lock":  # stands on the door
            k = a[:, 1] < -0.3
            G[:, k] = V[:, None] - n[:, None] * 0.003 + up[:, None] * (hh[:, None] * a[k, 0] * 1.04)[..., None]
        W = G.reshape(-1, 3)
        T = grid(len(x), len(a), False, True)
        mid_ = np.repeat((V + n * (out if part == "grip" else 0.5 * out)[:, None])[:, None], len(a), 1).reshape(-1, 3)
        K.add("Paint", W, facing(W, T, W[T].mean(1) - mid_[T].mean(1)), angle=48, mirror=True)
        for e, sg_ in ((0, 1.0), (len(x) - 1, -1.0)):  # its ends
            E = np.concatenate([[G[e].mean(0)], G[e]])
            T = np.array([(0, 1 + i, 1 + (i + 1) % len(a)) for i in range(len(a))])
            K.add("Paint", E, facing(E, T, np.broadcast_to([sg_, 0, 0], (len(T), 3))), mirror=True)
    P, n = surf(plain, np.array([-1.9130]), zc(np.array([-1.9130])) + 0.001, 0.0366)
    K.add("Chrome", *disc(P[0], n[0], [(0.0088, -0.004), (0.0088, 0.0016), (0.0074, 0.0024), (0.0050, 0.0012), (0, 0.0012)], 18), mirror=True, angle=40)
    # black rubber below both ends
    for x0, x1, h0, h1 in ((-1.6900, -1.7480, 0.0075, 0.0190), (-1.8660, -1.9530, 0.0235, 0.0165)):
        q = rounded([(x0, zc(x0) - h0), (x0, zc(x0) + h0), (x1, zc(x1) + h1), (x1, zc(x1) - h1)], [0.006, 0.006, 0.010, 0.010], 4)
        onside(ccw(np.array(q)), plain, 0.0014, "Trim", K, size=0.03, edge=0.0008, depth=0.006)


def rubs(K):
    "strips along the sides, painted like the body; they are cut at the door's gaps"
    h = 0.0122
    ga, gb = gapx("gapA", 0.53), gapx("gapB", 0.57)
    x_ = lambda a, b: np.linspace(a, b, max(int(abs(a - b) / 0.09), 2))
    for a, b, ra, rb in ((-0.3180, ga + 0.0028, 1, 0), (ga - 0.0028, gb + 0.0030, 0, 0), (gb - 0.0030, -2.4420, 0, 1)):
        x = x_(a - 0.020 * ra, b + 0.016 * rb)
        q = [(t, strip(t) + h) for t in x] + ([(b + 0.002, strip(b) + h * 0.55), (b, strip(b)), (b + 0.002, strip(b) - h * 0.55)] if rb else []) + [(t, strip(t) - h) for t in x[::-1]]
        q += [(a - 0.008, strip(a) - h * 0.80), (a, strip(a) - h * 0.30), (a - 0.003, strip(a) + h * 0.25), (a - 0.010, strip(a) + h * 0.75)] if ra else []
        P, T = patch(ccw(np.array(q)), 0.060)
        V, n = surf(body, P[:, 0], P[:, 1], 0.0090)
        K.add("Paint", *withrim((V, facing(V, T, n[T[:, 0]]), n), r=0.0046, depth=0.0115), mirror=True)


def repeater(K):
    q = np.array(rounded([(-0.2010, 0.7443), (-0.2590, 0.7195), (-0.3265, 0.7520)], [0.0050, 0.0110, 0.0040], 5))
    q = ccw(q)
    onside(q, body, 0.0008, "Trim", K, size=0.03, edge=0.0004, depth=0.004)
    c = q.mean(0)
    i = inset(q, 0.0016)
    onside(ccw(i), body, 0.0016, "Chrome", K, size=0.03, edge=0.0006, depth=0.003)
    onside(ccw(inset(q, 0.0019)), body, 0.0034, "LampGlass", K, size=0.03, edge=0.0014, depth=0.003)


def wipers(K):
    "parked one above the other, both towards the car's right; places measured in a photograph from above"

    def top(x, y, up):  # above the panel below the windscreen, or above the glass
        t = np.clip((bonnet(y) - x) / PANEL, 0, 1)
        z = np.where(t < 1, np.maximum(panel(t, y)[1], WS.z(np.minimum(x, bonnet(y) - 0.7 * PANEL), y)), WS.z(x, y))
        n = WS.lay(np.stack([np.minimum(x, bonnet(y) - PANEL), y], 1))[1]
        return np.stack([x, y, z], 1) + n * np.reshape(up, (-1, 1) if np.ndim(up) else ()), n

    blade = np.array([(-0.0062, 0.004), (-0.0012, 0.004), (-0.0010, -0.0068), (0.0010, -0.0068), (0.0012, 0.004), (0.0062, 0.004), (0.0042, 0.0088), (-0.0042, 0.0088)])
    for (x0, y0), (x1, y1), ax in (((-0.5080, 0.4250), (-0.4420, -0.1500), (-0.4800, 0.4950)), ((-0.4270, -0.1200), (-0.6280, -0.6650), (-0.4400, -0.0560))):
        t = np.linspace(0, 1, 17)
        x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        P, n = top(x, y, 0.0074)
        for _ in range(3):  # a blade bends evenly
            P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
        K.add("Trim", *sweep(P, blade, n), angle=40)
        A, a = top(np.array([ax[0]]), np.array([ax[1]]), 0.004)
        s = np.linspace(0, 1, 11)
        mx, my = x0 + (x1 - x0) * 0.52, y0 + (y1 - y0) * 0.52  # the arm reaches the middle of its blade
        bend = 0.016 * np.sin(np.pi * s)
        E, m_ = top(ax[0] + (mx - ax[0]) * s + bend, ax[1] + (my - ax[1]) * s, 0.0135 + 0.010 * np.sin(np.pi * s))
        for _ in range(3):
            E[1:-1] = 0.25 * E[:-2] + 0.5 * E[1:-1] + 0.25 * E[2:]
        E[0] = A[0] + a[0] * 0.008
        K.add("Trim", *sweep(E, np.array([(-0.0085, -0.003), (0.0085, -0.003), (0.0062, 0.0045), (-0.0062, 0.0045)]), m_, scale=np.linspace(1.35, 0.7, 11)), angle=40)
        K.add("Trim", *disc(A[0], a[0], [(0.016, -0.02), (0.016, 0.007), (0.011, 0.013), (0, 0.014)], 16), angle=40)


def grille(K):
    "slots in the bonnet in front of the windscreen, in two rows, with the two nozzles of the washers"

    def top(x, y, d):
        P = np.stack([x, y, zt(body, x, y)], 1)
        return P + M.normals(body, P) * d

    mid_ = lambda y: -0.2990 - 0.17 * y**2
    V = []
    for x0, x1 in ((-0.0150, -0.0015), (0.0015, 0.0150)):
        y = np.arange(-0.322, 0.3221, 0.0184)
        y = y[np.abs(np.abs(y) - 0.232) > 0.013]
        for a, b, sh in ((x0, -0.0040, 0.0), (x0, 0.0036, 0.0), (x1, 0.0036, 0.0048), (x1, -0.0040, 0.0048)):  # slanted
            q = y + b + sh * np.sign(y)
            V.append(top(mid_(y) + a, q, 0.0004))
    V = np.concatenate([np.stack(V[:4], 1), np.stack(V[4:], 1)]).reshape(-1, 3)
    k = np.arange(len(V) // 4)[:, None] * 4
    T = np.concatenate([k + [0, 1, 2], k + [0, 2, 3]])
    K.add("Under", V, facing(V, T, np.broadcast_to([0, 0, 1.0], (len(T), 3))), angle=20)
    v, t = rbox((0.017, 0.026, 0.009), 0.0038, 1)
    for y in (-0.232, 0.232):
        K.add("Trim", v + top(np.array([mid_(y) - 0.001]), np.array([y]), 0.0022)[0], t, angle=60)


def build(K, PT):
    # ---- windows
    K.add("GlossBlack", *withrim(moved(PT["ring"], -0.0015), r=0.0012, depth=0.008, skip=lambda p: np.abs(sdf(XZ(p), dlo)) < 0.003), mirror=True)
    K.add("Trim", *moved(PT["rubber"], -0.0046), mirror=True)
    K.add("Glass", *moved(PT["glassF"], -0.0050), mirror=True)
    K.add("GlossBlack", *withrim(moved(PT["pillar"], -0.0028), r=0.0008, depth=0.004), mirror=True)
    K.add("GlossBlack", *withrim(moved(PT["qborder"], -0.0020), r=0.0012, depth=0.005, skip=lambda p: np.abs(sdf(XZ(p), gQ)) < 0.003), mirror=True)
    K.add("Glass", *moved(PT["glassQ"], -0.0020), mirror=True)
    for b, g in (("wsborder", "wsglass"), ("rsborder", "rsglass")):
        K.add("GlossBlack", *moved(PT[b], -DEEP), mirror=True)
        K.add("Glass", *moved(PT[g], -DEEP), mirror=True)
    for k in ("wsseal", "rsseal"):
        K.add("Under", *PT[k][:2], angle=30, mirror=True)
    K.add("Trim", *PT["wspanel"][:2], angle=50, mirror=True)
    mirror(K)
    handle(K)
    rubs(K)
    repeater(K)
    grille(K)
    wipers(K)
    # ---- fuel flap (right side only)
    q = np.array(rounded([(-2.9640, 0.6740), (-3.1330, 0.6745), (-3.1470, 0.7970), (-2.9690, 0.7960)], [0.026, 0.022, 0.024, 0.024], 7))
    P, n = surf(body, q[:, 0], q[:, 1], 0.0003)
    V, T = sweep(P, np.array([(-0.0017, -0.001), (0.0017, -0.001), (0.0017, 0.0002), (-0.0017, 0.0002)]), n, closed=True)
    K.add("Under", V * [1, -1, 1], T[:, ::-1], angle=30)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_side.pkl", "wb"))
