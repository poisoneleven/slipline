# details of the rear: lamps, bright bar with the lettering, sign, number plate, third brake light, wiper
from front import *

TS0, TS1 = float(tailO[:, 0].min()) - 0.003, float(tailO[:, 0].max()) + 0.003  # the lamp's picture covers this field, seen at 45 degrees
TZ0, TZ1 = float(tailO[:, 1].min()) - 0.003, float(tailO[:, 1].max()) + 0.003


def glassR(P):
    "the lamp's cover: flush with the body, bevelled along its outline"
    return U(P) - 0.0005 + 0.0050 * (1 - ss(np.abs(sdf(V45r(P), tailO)), 0.002, 0.014))


# letters as strokes on a grid 1 high; every stroke is a line, widths are given apart
LETTERS = {
    "Z": (0.95, [[(0.05, 1), (0.90, 1), (0.05, 0), (0.92, 0)]]),
    "A": (1.00, [[(0.02, 0), (0.50, 1), (0.98, 0)], [(0.22, 0.32), (0.78, 0.32)]]),
    "F": (0.85, [[(0.08, 0), (0.08, 1), (0.85, 1)], [(0.08, 0.52), (0.72, 0.52)]]),
    "I": (0.25, [[(0.12, 0), (0.12, 1)]]),
    "R": (0.95, [[(0.08, 0), (0.08, 1), (0.62, 1), (0.82, 0.90), (0.86, 0.75), (0.82, 0.58), (0.62, 0.48), (0.08, 0.48)], [(0.52, 0.48), (0.90, 0)]]),
    "1": (0.55, [[(0.05, 0.74), (0.36, 1), (0.36, 0)]]),
    ".": (0.28, [[(0.13, 0.0), (0.13, 0.10)]]),
    "6": (0.90, [[(0.74, 1.0), (0.40, 0.72), (0.14, 0.42), (0.10, 0.24), (0.20, 0.06), (0.45, 0.0), (0.70, 0.05), (0.82, 0.24), (0.80, 0.42), (0.62, 0.55), (0.40, 0.55), (0.20, 0.44)]]),
}


def lettering(K, text, at, height, gap=0.22, wide=1.0, stroke=0.15, rise=0.0016, foot=0.004, mat="Chrome"):
    "raised letters. at(u, v, d): u to the viewer's right from the first letter's left edge, v up, d out of the surface. -> total width"
    u0 = 0
    for ch in text:
        w, L_ = LETTERS[ch]
        for l in L_:
            g = sg.LineString([(p[0] * wide, p[1]) for p in l]).buffer(stroke / 2, cap_style=2, join_style=2, mitre_limit=2.2)
            g = max(g.geoms, key=lambda a: a.area) if hasattr(g, "geoms") else g
            p = np.array(sg.polygon.orient(g, 1.0).exterior.coords)[:-1] * height
            if len(g.interiors):  # a closed bow: cut it open
                h = np.array(g.interiors[0].coords)[:-1] * height
                P, T = patch(p, None, holes=[(h, np.array(sg.Polygon(h).representative_point().coords[0]))])
                rings_ = [p, h if sg.Polygon(h).exterior.is_ccw is False else h[::-1]]
            else:
                P, T = p, fill(p)
                rings_ = [p]
            V = at(u0 + P[:, 0], P[:, 1], np.full(len(P), rise))
            up = (at(np.zeros(1), np.zeros(1), np.ones(1)) - at(np.zeros(1), np.zeros(1), np.zeros(1)))[0]
            K.add(mat, V, facing(V, T, np.broadcast_to(up, (len(T), 3))), angle=20)
            for q in rings_:
                n = len(q)
                W = np.concatenate([at(u0 + q[:, 0], q[:, 1], np.full(n, rise)), at(u0 + q[:, 0], q[:, 1], np.full(n, -foot))])
                T2 = grid(2, n, False, True)
                e = np.roll(q, -1, 0) - q
                o = np.stack([e[:, 1], -e[:, 0]], 1)
                o3 = at(o[:, 0], o[:, 1], np.zeros(n)) - at(np.zeros(1), np.zeros(1), np.zeros(1))
                k = T2 % n
                K.add(mat, W, facing(W, T2, o3[np.where(k.max(1) - k.min(1) > 1, n - 1, k.min(1))]), angle=20)
        u0 += (w * wide + gap) * height
    return u0 - gap * height


BAR = lambda y: (0.7675 + 0 * y, 0.8260 - 0.0012 * (np.abs(y) / 0.57) ** 2)  # lower and upper edge of the bright bar


def build(K, PT):
    # ---- tail lamps
    inn = inset(tailO, 0.0045)
    s, T, V = lensmesh(glassR, inn, "r", (0.0035, 0.0100), 0.030)
    N = M.normals(glassR, V)
    uv = np.stack([(s[:, 0] - TS0) / (TS1 - TS0), (TZ1 - s[:, 1]) / (TZ1 - TZ0)], 1)
    K.add("TailLight", V, facing(V, T, N[T[:, 0]]), N, uv=uv, mirror=True)
    o = resample(tailO, 130, closed=True)
    ln = sg.LineString(np.r_[inn, inn[:1]])
    i = np.array([ln.interpolate(ln.project(sg.Point(q))).coords[0] for q in o])
    ray = lambda s, z, off: on45r(glassR, s, z, off)
    A, B = ray(o[:, 0], o[:, 1], -0.0005), ray(i[:, 0], i[:, 1], 0.0)
    n = M.normals(glassR, 0.5 * (A + B))
    for b, face in ((B, n), (A - n * 0.014, A - A.mean(0))):
        W = np.concatenate([A, b])
        T = grid(2, len(o), False, True)
        K.add("Trim", W, facing(W, T, face[T[:, 0] % len(o)]), mirror=True, angle=60)
    # ---- bright bar across the tailgate: a rounded shelf above, an upright face with the lettering below
    F = lambda P: U(P, True) - keel(np.abs(P[:, 1]), np.full(len(P), 0.90))
    y = np.r_[0.5700, 0.5685, 0.560, np.linspace(0.52, 0, 14)]
    y = np.concatenate([y, -y[::-1][1:]])
    lo, hi = BAR(y)
    t = np.array([0.0, 0.03, 0.10, 0.58, 0.70, 0.80, 0.89, 0.96, 1.0])
    d = np.array([-0.0010, 0.0060, 0.0085, 0.0100, 0.0094, 0.0076, 0.0050, 0.0020, -0.0010])
    e = np.interp(np.abs(y), [0.560, 0.5685, 0.5700], [1, 0.75, 0.0])
    z = lo[:, None] + (hi - lo)[:, None] * t
    Y = np.repeat(y[:, None], len(t), 1)
    x = xb(F, Y, z) - d * e[:, None]
    G = np.stack([x, Y, z], -1)
    V = G.reshape(-1, 3)
    T = grid(len(y), len(t))
    K.add("Chrome", V, facing(V, T, np.broadcast_to([-1.0, 0, 0.05], (len(T), 3))), angle=45)
    # lettering on it: the name on the left, the engine on the right
    zl = 0.7870

    def on_bar(y0):
        def at(u, v, d):
            yy = y0 - np.asarray(u, float)
            zz = zl + np.asarray(v, float)
            k = np.interp((zz - BAR(yy)[0]) / (BAR(yy)[1] - BAR(yy)[0]), t[1:5], [0.0060, 0.0085, 0.0100, 0.0094])
            return np.stack([xb(F, yy, zz) - k - np.asarray(d, float), yy, zz], 1)

        return at

    w = lettering(K, "ZAFIRA", on_bar(0.5270), 0.0195, gap=0.24, wide=1.02, mat="Silver")
    print("name %.3f m wide" % w)
    lettering(K, "1.6", on_bar(-0.4600), 0.0195, gap=0.18, wide=0.95, mat="Silver")
    # the maker's sign above it
    zc = 0.9770
    c = np.array([float(xb(F, 0.0, zc)), 0, zc])
    n = M.normals(F, np.array([[c[0], 0.09, zc]]))[0] * [1, 0, 1]
    n = unit(n[None])[0]
    up = np.array([n[2], 0, -n[0]])
    at = lambda u, v, d: c + n * 0.0005 + np.outer(-np.asarray(u, float), (0, 1.0, 0)) + np.outer(v, up) + np.outer(d, n)
    for V, T in ring_and_flash(at, 0.0620, 0.0075, 0.0055, 0.0060, 48, 2, 0.006):
        K.add("Chrome", V, T, angle=40)
    # ---- number plate in its hollow, with two lamps above it
    zp = 0.6830
    x0 = float(xb(U, 0.0, zp))
    P = np.array([[float(xb(U, yy, zz)), yy, zz] for yy in (0.0, 0.25) for zz in (zp - 0.055, zp + 0.055)])
    tilt = (P[1, 0] - P[0, 0]) / 0.11
    n = unit(np.array([[-1.0, 0, tilt]]))[0]
    print("plate at x %.4f, tilt %.3f, side %.4f" % (x0, tilt, P[2:, 0].mean()))
    xp = min(x0, P[:, 0].min())
    v, t_ = rbox((0.008, 0.532, 0.124), 0.0030, 1)
    B_ = np.stack([-n, (0, -1.0, 0), np.cross(-n, (0, -1.0, 0))])
    v = v @ B_
    K.add("Trim", v + [xp - 0.0030, 0, zp], t_ if np.linalg.det(B_) > 0 else t_[:, ::-1])
    plate(K, np.array([xp - 0.0030, 0, zp]) + n * 0.0056, n)
    for yy in (0.105,):
        v, t_ = rbox((0.020, 0.052, 0.008), 0.003, 1)
        K.add("LampGlass", v + [float(xb(U, yy, 0.758)) - 0.008, yy, 0.7655], t_, mirror=True)
    # ---- third brake light in the edge of the roof
    q = np.array([(0.1150, 1.5335), (0.1155, 1.5560), (0.1235, 1.5650), (-0.1235, 1.5650), (-0.1155, 1.5560), (-0.1150, 1.5335)])
    q = rounded(q, [0.004, 0.004, 0.002, 0.002, 0.004, 0.004], 3)
    W = lambda p, off: np.stack([xb2(p[:, 0], p[:, 1]) - off, p[:, 0], p[:, 1]], 1)
    p = resample(q, 60, closed=True)
    P, T = patch(p, 0.022)
    V = W(P, 0.0014)
    K.add("TailLight", V, facing(V, T, np.broadcast_to([-1.0, 0, 0.5], (len(T), 3))), uv=np.tile([0.50, 0.045], (len(V), 1)), angle=60)
    a, b = W(p, 0.0014), W(p, -0.004)
    V = np.concatenate([a, b])
    T = grid(2, len(p), False, True)
    m = V.mean(0)
    K.add("Trim", V, facing(V, T, V[T].mean(1) - m), angle=60)
    # washer nozzle beside it
    P = np.array([[0.0, -0.1480, 1.5390]])
    P[0, 0] = xb2(P[:, 1], P[:, 2])[0]
    n = M.normals(U, P)[0]
    K.add("Trim", *disc(P[0], n, [(0.0085, -0.003), (0.0085, 0.003), (0.0055, 0.009), (0, 0.010)], 14), angle=50)
    # ---- wiper at rest above the lower edge of the screen: arm, blade and the cap over its axle
    y = np.linspace(0.468, -0.030, 13)
    z = np.interp(y, [-0.03, 0.10, 0.30, 0.468], [1.1550, 1.1560, 1.1620, 1.1700])
    P = np.stack([xb2(y, z), y, z], 1)
    n = M.normals(U, P)
    K.add("Trim", *sweep(P + n * 0.0060, np.array([(-0.0060, 0.004), (-0.0014, 0.004), (-0.0010, -0.0055), (0.0010, -0.0055), (0.0014, 0.004), (0.0060, 0.004), (0.0045, 0.0085), (-0.0045, 0.0085)]), n), angle=40)
    y = np.array([-0.012, 0.030, 0.090, 0.160, 0.225])
    z = np.array([1.1290, 1.1340, 1.1420, 1.1500, 1.1570])
    P = np.stack([xb2(y, z), y, z], 1)
    n = M.normals(U, P)
    h = np.array([0.0165, 0.0175, 0.0165, 0.0150, 0.0135])
    w = np.array([1.35, 1.15, 0.85, 0.62, 0.45])
    V, T = sweep(P + n * h[:, None], np.array([(-0.0110, -0.005), (0.0110, -0.005), (0.0085, 0.006), (-0.0085, 0.006)]), n, scale=w)
    K.add("Trim", V, T, angle=40)
    c = P[0] + np.array([0, -0.004, 0])
    K.add("Trim", *disc(c, n[0], [(0.0200, -0.004), (0.0200, 0.014), (0.0150, 0.021), (0, 0.024)], 20), angle=50)
    # exhaust: a small bent-down pipe under the left side
    p = np.array([(-3.20, 0.500, 0.262), (-3.36, 0.505, 0.262), (-3.420, 0.506, 0.258), (-3.455, 0.507, 0.240)])
    V, T = tube(resample(smooth(p, 1), 8), 0.0235, 16, caps=False)
    K.add("Alu", V, T, angle=60)
    V2, T2 = tube(resample(smooth(p, 1), 8), 0.0212, 16, caps=False)
    K.add("Under", V2, T2[:, ::-1], angle=60)


def xb2(y, z):
    "the rear face of the cabin, up to the edge of the roof"
    y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
    return bis(lambda x: U(np.stack([x, y.ravel(), z.ravel()], 1)), np.full(y.size, -2.40), np.full(y.size, -3.85)).reshape(y.shape)


def on45r(F, s, z, off=0.0):
    "points on the rear corner, given as seen from 45 degrees behind"
    s, z = np.asarray(s, float).ravel(), np.asarray(z, float).ravel()
    at = lambda t: np.stack([(s - t) * D45, (s + t) * D45 + 0 * z, z], 1)  # x + |y| = s * sqrt(2)
    t = bis(lambda t: F(at(t)), np.full(len(s), 1.6), np.full(len(s), 3.6))
    return at(t + off)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    print("lamp picture covers", TS0, TS1, TZ0, TZ1)
    pickle.dump(K, open("k_rear.pkl", "wb"))
