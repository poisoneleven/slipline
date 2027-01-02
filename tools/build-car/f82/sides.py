# details of the sides and the top: glass, black trim around it, the mirrors on their two arms, handles, the bar in the air outlet,
# wipers, aerial, fuel flap
from rear import *
from screen import DEEP, PANEL, panel

ccw = lambda q: q if (q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)).sum() > 0 else q[::-1]
plain = lambda p: U(p, True) - flare(p)  # the side without its small hollows

# ---- the mirror: measured in four photographs from the front, from the side and from behind
TILT = np.radians(7.3)
C0 = np.array([-1.0960, 0.9390, 0.9950])  # middle of its glass
MU, MF = np.array([-np.sin(TILT), np.cos(TILT), 0]), np.array([np.cos(TILT), np.sin(TILT), 0])
back = lambda P: (P - C0) @ MF  # how far in front of the glass


def rmax(a, b, r):  # like max, the edge between both rounded with a radius
    return np.minimum(np.maximum(a, b), -r) + np.hypot(np.maximum(a + r, 0), np.maximum(b + r, 0))


def house(P):
    "one round shell over front, top and outer end, a flat underside; towards the door an upper and a lower arm with an opening between them"
    x, y, z = P.T
    x = x - 0.030 * (1 - ss(y, 0.74, 0.87)) * ss(z, 0.97, 1.05)  # the upper arm reaches forward
    o = np.maximum(y - 0.790, 0)
    front = (x + 0.9270 + 0.150 * (z - 0.918) + 0.62 * o * o) / 1.012
    top = z - 1.0770 + 0.045 * np.maximum(y - 0.740, 0) + 0.10 * np.maximum(-1.02 - x, 0)
    out = y - 1.0130 + 0.05 * np.abs(z - 0.985)
    R, n = np.array([0.062, 0.050, 0.064])[:, None], 2.3
    q = np.stack([front, top, out]) / R + 1
    f = (np.where(q.max(0) > 0, (np.maximum(q, 0) ** n).sum(0) ** (1 / n), q.max(0)) - 1) * 0.056
    f = rmax(f, 0.9180 + 0.055 * np.maximum(y - 0.905, 0) + 0.05 * np.maximum(-1.03 - x, 0) - z, 0.016)
    h = (np.maximum(np.abs(y - 0.730) / 0.1160, 1e-4) ** 2.5 + np.maximum(np.abs(z - 1.0120) / 0.0490, 1e-4) ** 2.5) ** (1 / 2.5)
    f = rmax(f, (1 - h) * 0.060, 0.008)  # the opening
    a, b = -0.9960 - x, 0.8600 - y  # behind the arms
    return rmax(f, -rmax(-a, -b, 0.030), 0.010)


_edge = PchipInterpolator([0.72, 0.800, 0.840, 0.858, 0.880, 0.905, 0.930, 0.955, 1.03], [1.0200, 1.0120, 0.9890, 0.9720, 0.9670, 0.9730, 0.9850, 0.9915, 0.9925])
SPLIT = lambda P: P[:, 2] - _edge(np.clip(P[:, 1], 0.72, 1.03))  # painted above, with the upper arm; black below, with the lower one


def mirror(K):
    F1 = lambda P: rmax(house(P), -back(P), 0.0035)
    V0, T0 = M.iso(F1, (-1.125, 0.725, 0.910), (-0.890, 1.022, 1.088), 0.0027, 3)
    well = lambda P: np.where((back(P) < 0.004) & (P[:, 1] > 0.86), -house(P) - 0.0070, -0.01)  # the hollow for the glass is built below
    V0, T0, _ = split(V0, T0, well, snap=0.2)
    V0, T0 = compact(V0, T0[side(V0, T0, well)])
    for h, mat in ((SPLIT, "Paint"), (lambda P: SPLIT(P) - 0.004, "GlossBlack")):  # the black part runs on a little below the painted one
        V, T, k = split(V0, T0, h, snap=0.2, proj=lambda P: M.project_on(F1, P, 1))
        sel = side(V, T, h) == (mat != "Paint")
        v, t = compact(V, T[sel])
        v, t = tidy(v, t)
        v, t, n = simplify(v, t, M.normals(F1, v), eps=0.0003 if mat == "Paint" else 0.0006, maxlen=0.03 if mat == "Paint" else 0.06, angle=20 if mat == "Paint" else 35)
        n = M.normals(F1, v)
        if mat == "Paint":
            v, t, n = refine(F1, v, t, n, 2.0, 0.007, 3)
        d = 0.0026 * ss(SPLIT(v), -0.0040, 0.0) if mat != "Paint" else 0 * SPLIT(v)
        K.add(mat, v - n * d[:, None], t, n, mirror=True)
    # the rim's inner edge, the hollow and its glass
    m = 52
    q = np.linspace(0, 2 * np.pi, m, endpoint=False)
    d = MU * np.cos(q)[:, None] + np.array([0, 0, 1.0]) * np.sin(q)[:, None]
    ring = lambda b, h: (lambda o: o + d * bis(lambda t: house(o + d * t[:, None]) + h, np.zeros(m), np.full(m, 0.20))[:, None])(C0 + MF * b)
    R = [ring(b, h) for b, h in ((0.0001, 0.0066), (0.0001, 0.0078), (0.0005, 0.0086), (0.0014, 0.0090), (0.0075, 0.0090))]
    V, T = np.concatenate(R), grid(len(R), m, False, True)
    n = np.concatenate([np.tile(-MF, (2 * m, 1)), np.tile(-MF, (m, 1)) - unit(d), np.tile(-unit(d), (2, 1))])
    K.add("Trim", V, facing(V, T, n[T].mean(1)), angle=50, mirror=True)
    G = np.concatenate([[C0 + MF * 0.0065], ring(0.0065, 0.0085)])
    T = np.array([(0, 1 + (i + 1) % m, 1 + i) for i in range(m)])
    K.add("MirrorGlass", G, facing(G, T, np.broadcast_to(-MF, (m, 3))), mirror=True)
    # the black triangle in the corner of the window
    tri = sg.Polygon(dloI).buffer(-0.0008).intersection(sg.Polygon([(-0.60, 0.80), (-0.9150, 0.80), (-0.9250, 0.9400), (-0.9600, 1.1200), (-0.60, 1.20)]))
    tri = tri.buffer(-0.004).buffer(0.004)
    onside(ccw(resample(np.array(tri.exterior.coords)[:-1], 80, closed=True)), body, 0.0030, "GlossBlack", K, size=0.04, edge=0.0022, depth=0.010)


def handle(K):
    "a grip that rises from a pointed end and a fixed piece with the lock behind it, in front of a small hollow"
    zc = lambda x: np.interp(-x, [1.693, 1.943], [0.8490, 0.8660])
    up_ = [(-1, -0.4), (-0.97, 0.30), (-0.80, 0.76), (-0.45, 0.97), (0, 1.03), (0.45, 0.97), (0.80, 0.76), (0.97, 0.30), (1, -0.4), (0.8, -1), (-0.8, -1)]
    for part, (xs, hh, out, th) in dict(
        grip=(
            [1.6900, 1.6915, 1.6960, 1.7050, 1.7210, 1.7430, 1.7700, 1.7980, 1.8260, 1.8540, 1.8800, 1.8910, 1.8925],
            [0.0030, 0.0068, 0.0104, 0.0138, 0.0160, 0.0172, 0.0182, 0.0190, 0.0198, 0.0204, 0.0208, 0.0206, 0.0190],
            [0.0035, 0.0040, 0.0060, 0.0110, 0.0175, 0.0235, 0.0275, 0.0292, 0.0298, 0.0298, 0.0296, 0.0295, 0.0295],
            [0.0025, 0.0040, 0.0052, 0.0062, 0.0070, 0.0076, 0.0080, 0.0082, 0.0083, 0.0083, 0.0082, 0.0074, 0.0060],
        ),
        lock=(
            [1.8945, 1.8955, 1.9010, 1.9110, 1.9220, 1.9320, 1.9395, 1.9440, 1.9450],
            [0.0190, 0.0206, 0.0212, 0.0214, 0.0210, 0.0198, 0.0174, 0.0138, 0.0115],
            [0.0295, 0.0295, 0.0296, 0.0294, 0.0284, 0.0258, 0.0212, 0.0150, 0.0120],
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
    # black rubber below both ends
    for x0, x1, h0, h1 in ((-1.6850, -1.7440, 0.0085, 0.0215), (-1.8890, -1.9500, 0.0235, 0.0170)):
        q = rounded([(x0, zc(x0) - h0), (x0, zc(x0) + h0), (x1, zc(x1) + h1), (x1, zc(x1) - h1)], [0.006, 0.006, 0.010, 0.010], 4)
        onside(ccw(np.array(q)), plain, 0.0014, "Trim", K, size=0.03, edge=0.0008, depth=0.006)


def bar_(K):
    "the bar that reaches out of the air outlet over the wing: bright edges around a dark field"
    x = -np.r_[0.3785, 0.3930, 0.4200, 0.4500, 0.4800, 0.5100, 0.5340, 0.5530, 0.5630, 0.5690, 0.5722, 0.5732]
    zc = lambda x: np.interp(-x, [0.366, 0.573], [0.6440, 0.6560])
    h = 0.0116 * np.sqrt(np.clip(1 - (np.maximum(-x - 0.5530, 0) / 0.0206) ** 2, 0.0025, 1))
    V, n = surf(plain, x, zc(x), 0.0)
    up = unit(np.array([0, 0, 1.0]) - n * n[:, 2:])
    sec = np.array([(-1.0, -0.012), (-1.0, 0.0010), (-0.93, 0.0026), (-0.72, 0.0030), (0.72, 0.0030), (0.93, 0.0026), (1.0, 0.0010), (1.0, -0.012)])
    G = V[:, None] + n[:, None] * sec[:, 1][None, :, None] + up[:, None] * (h[:, None] * sec[:, 0])[..., None]
    W = G.reshape(-1, 3)
    T = grid(len(x), len(sec))
    mid_ = np.repeat((V - n * 0.008)[:, None], len(sec), 1).reshape(-1, 3)
    K.add("Chrome", W, facing(W, T, W[T].mean(1) - mid_[T].mean(1)), angle=40, mirror=True)
    k = h - 0.0034
    s = k > 0.001
    V, n, up, k = V[s], n[s], up[s], k[s]
    G = np.stack([V + n * 0.0034 - up * k[:, None], V + n * 0.0038, V + n * 0.0034 + up * k[:, None]], 1).reshape(-1, 3)
    T = grid(len(k), 3)
    K.add("GlossBlack", G, facing(G, T, np.repeat(n, 3, 0)[T[:, 0]]), angle=60, mirror=True)


def wipers(K):
    "parked one above the other, both towards the car's right"

    def top(x, y, up):  # above the panel below the windscreen, or above the glass
        t = np.clip((bonnet(y) - x) / PANEL, 0, 1)
        z = np.where(t < 1, np.maximum(panel(t, y)[1], WS.z(np.minimum(x, bonnet(y) - 0.7 * PANEL), y)), WS.z(x, y))
        n = WS.lay(np.stack([np.minimum(x, bonnet(y) - PANEL), y], 1))[1]
        return np.stack([x, y, z], 1) + n * np.reshape(up, (-1, 1) if np.ndim(up) else ()), n

    at = lambda dx, y: (float(bonnet(np.array([y]))[0]) + dx, y)  # measured from the bonnet's edge
    blade = np.array([(-0.0062, 0.004), (-0.0012, 0.004), (-0.0010, -0.0068), (0.0010, -0.0068), (0.0012, 0.004), (0.0062, 0.004), (0.0042, 0.0088), (-0.0042, 0.0088)])
    for (x0, y0), (x1, y1), ax in ((at(-0.0700, 0.4350), at(-0.0370, -0.1700), at(-0.0280, 0.5050)), (at(-0.0250, -0.1400), at(-0.0880, -0.6400), at(-0.0380, -0.0700))):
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


def aerial(K):
    "a shark's fin on the roof: a wide foot, a thin blade whose front rises in a curve and whose back falls in a hollow one"
    t = np.array([0.0, 0.03, 0.08, 0.16, 0.27, 0.40, 0.53, 0.65, 0.74, 0.79, 0.82, 0.86, 0.91, 0.96, 1.0])
    top = PchipInterpolator([0, 0.08, 0.20, 0.40, 0.60, 0.74, 0.795, 0.83, 0.88, 0.94, 1.0], [0.0015, 0.0105, 0.0235, 0.0410, 0.0535, 0.0595, 0.0600, 0.0500, 0.0360, 0.0225, 0.0110])(t)
    foot_ = PchipInterpolator([0, 0.05, 0.15, 0.35, 0.60, 0.85, 0.95, 1.0], [0.0015, 0.0100, 0.0190, 0.0275, 0.0305, 0.0265, 0.0190, 0.0090])(t)
    h = np.array([0.0, 0.06, 0.14, 0.26, 0.42, 0.60, 0.78, 0.90, 0.97, 1.0])
    half = (0.20 + 0.80 * (1 - h) ** 2.0) * np.sqrt(1 - h**8)
    h, half = np.r_[h, h[-2::-1]], np.r_[half, -half[-2::-1]]
    X = np.repeat(-2.3950 - 0.2050 * t[:, None], len(h), 1)
    Y = foot_[:, None] * half
    Z = zt(body, X.ravel(), Y.ravel()).reshape(X.shape) - 0.0015 + (top[:, None] + 0.0015) * h
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    m = np.stack([X, 0 * Y, np.repeat(Z[:, :1], len(h), 1)], -1).reshape(-1, 3)
    T = grid(len(t), len(h))
    K.add("GlossBlack", V, facing(V, T, V[T].mean(1) - m[T].mean(1)), angle=50)


def frame(K):
    """the dark frame around the side windows: a strip that begins at the paint's edge and ends below the glass. Along the bottom it
    stands out as far as the door does, and a rubber lip closes the ledge between its upper edge and the glass"""
    pane = lambda P: smax(H(P), 0.87 - P[:, 2], 0.045)  # the glass's surface, which goes on below the frame
    near = sg.Polygon(dloI).exterior
    keep = [0]
    way = np.unwrap(np.arctan2(*(np.roll(dlo, -1, 0) - dlo).T[::-1]))
    for i in range(1, len(dlo)):  # points close to each other only where the outline bends
        if abs(way[i] - way[keep[-1]]) > np.radians(3.0) or np.linalg.norm(dlo[i] - dlo[keep[-1]]) > 0.055:
            keep.append(i)
    p = dlo[keep]
    q = np.array([np.array(near.interpolate(near.project(sg.Point(a))).coords[0]) for a in p])
    s = np.array([0.0, 0.10, 0.34, 0.56, 0.66, 0.74, 0.84, 0.94, 1.0])
    X = p[:, None] + (q - p)[:, None] * s[None, :, None]
    Y = ys(pane, *X.reshape(-1, 2).T).reshape(len(p), len(s))
    e = np.maximum(ys(body, *p.T) - Y[:, 0], 0)
    Y = Y + e[:, None] * (1 - ss(s, 0.60, 0.96)) - np.array([0.0035, 0.0012, 0.0010, 0.0010, 0.0012, 0.0015, 0.0020, 0.0028, 0.0090])
    V = np.stack([X[..., 0], Y, X[..., 1]], -1)
    n, m = len(p), len(s)
    T = grid(n, m, True, False)
    V = V.reshape(-1, 3)
    T = facing(V, T, np.broadcast_to([0.0, 1.0, 0.35], (len(T), 3)))
    lip = (T % m).min(1) >= 3
    lip &= e[T // m].mean(1) > 0.006
    K.add("GlossBlack", V, T[~lip], angle=42, mirror=True)
    K.add("Trim", V, T[lip], angle=60, mirror=True)


def build(K, PT):
    # ---- windows
    frame(K)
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
    bar_(K)
    wipers(K)
    aerial(K)
    # ---- fuel flap (right side only)
    q = np.array(rounded([(-2.8290, 0.9580), (-3.0560, 0.9550), (-3.0750, 0.8280), (-2.8360, 0.8240)], [0.034, 0.034, 0.030, 0.036], 8))
    q = resample(q, step=0.005, closed=True)  # close together, because it runs over a crease
    P, n = surf(body, q[:, 0], q[:, 1], 0.0003)
    V, T = sweep(P, np.array([(-0.0015, -0.001), (0.0015, -0.001), (0.0015, 0.0002), (-0.0015, 0.0002)]), n, closed=True)
    K.add("Under", V * [1, -1, 1], T[:, ::-1], angle=30)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_side.pkl", "wb"))
