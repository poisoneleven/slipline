# details of the sides and the top: glass, bright strips, mirrors, handles, rub strips, roof rails, wipers, aerial
from front import *


def gapx(k, z):  # where a door gap runs at a given height
    g = L[k]
    g = g[np.argsort(g[:, 2])]
    return float(np.interp(z, g[:, 2], g[:, 0]))


def side_strip(x):  # upper and lower edge of the strips along the doors
    t = np.interp(x, [-2.20, -1.442, -1.169, -0.493], [0.6535, 0.6260, 0.6125, 0.5810])
    return t, t - np.interp(x, [-2.20, -0.493], [0.0655, 0.0620])


def build(K, PT):
    # ---- windows
    K.add("Trim", *withrim(moved(PT["frame"], -0.0020), r=0.0009, depth=0.009, skip=lambda p: np.abs(sdf(XZ(p), dlo)) < 0.003), mirror=True)
    for g in ("glassP", "glassF", "glassR", "glassS", "glassQ"):
        K.add("Glass", *moved(PT[g], -0.0050), mirror=True)
    for b, g in (("wsborder", "wsglass"), ("rsborder", "rsglass")):
        K.add("GlossBlack", *moved(PT[b], -0.0022), mirror=True)
        K.add("Glass", *moved(PT[g], -0.0024), mirror=True)
    # bright strip below the windows, one piece on every door
    zb = lambda x: belt(x) + 0.0042
    ed = [float(dlo[:, 0].max()) - 0.018]
    for k in ("gapA", "gapB", "gapC"):
        g = gapx(k, float(belt(gapx(k, 1.03))) - 0.004)
        ed += [g + 0.0022, g - 0.0022]
    ed.append(float(dlo[dlo[:, 1] < belt(dlo[:, 0]) + 0.03][:, 0].min()) + 0.012)
    print("bright strip", np.round(ed, 3))
    a = np.array([(-0.0074, -0.002), (0.0074, -0.002), (0.0066, 0.0016), (0.0034, 0.0034), (-0.0034, 0.0034), (-0.0066, 0.0016)])
    for x0, x1 in zip(ed[::2], ed[1::2]):
        x = np.linspace(x0, x1, max(int((x0 - x1) / 0.10), 1) + 2)
        path, n = surf(body, x, zb(x), 0.0004)
        K.add("Chrome", *sweep(path, a, n), angle=50, mirror=True)
    # ---- mirror: a shell that tapers outwards, painted above, black below
    c0 = np.array([-0.726, 0.8965, 1.0780])
    u = unit(np.array([-0.26, 0.965, 0.0]))
    w = np.array([0, 0, 1.0])
    f = np.cross(u, w)
    f = f if f[0] > 0 else -f
    B = np.stack([u, f, w])
    loc = lambda P: (P - c0) @ B.T

    def house(P):
        q = loc(P)
        a, b, c = q[:, 0], q[:, 1], q[:, 2]
        out = np.clip((a + 0.12) / 0.235, 0, 0.995)
        front = 0.118 * np.sqrt(1 - out**2.4) - 0.62 * smax(c + 0.030, 0 * c, 0.022)  # the front face leans back
        top = 0.0660 - 0.075 * np.clip(a + 0.080, 0, None)
        r = smax(smax(b - front, c - top, 0.050), -0.0600 + 0.10 * np.clip(a + 0.12, 0, None) - c, 0.026)
        return smax(smax(r, a - 0.1010, 0.050), -0.1215 - a, 0.024)

    F1 = lambda P: smax(house(P), -0.006 - loc(P)[:, 1], 0.010)
    V, T = M.iso(F1, (-0.85, 0.72, 0.98), (-0.52, 1.04, 1.18), 0.0042, 3)
    low = lambda P: P[:, 2] - (1.0300 + 0.020 * np.clip((loc(P)[:, 0] + 0.12) / 0.22, 0, 1.1))
    V0, T0 = V, T
    for h, mat in ((low, "Paint"), (lambda P: low(P) - 0.006, "Trim")):  # the black part runs on a little behind the painted one
        V, T, k = split(V0, T0, h, snap=0.2, proj=lambda P: M.project_on(F1, P, 1))
        sel = side(V, T, h) == (mat == "Trim")
        v, t = compact(V, T[sel])
        v, t = tidy(v, t)
        v, t, n = simplify(v, t, M.normals(F1, v), eps=0.00035 if mat == "Paint" else 0.0010, maxlen=0.05, angle=16 if mat == "Paint" else 34)
        n = M.normals(F1, v)
        d = 0.0009 + 0.0024 * ss(low(v), -0.0035, -0.0005) if mat == "Trim" else 0 * low(v)
        K.add(mat, v - n * d[:, None], t, n, mirror=True)
    # mirror glass: the outline of the shell at the back, a little further in
    an = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    o = c0 + u * (-0.012)
    pts = []
    for q in an:
        d = u * np.cos(q) + w * np.sin(q) * 0.60
        r = bis(lambda t: house(o + d * t[:, None]), [0.0], [0.25])[0]
        pts.append(o + d * (r - 0.0115))
    G = np.array(pts) - f * 0.0072
    T = np.array([(0, 1 + (i + 1) % 40, 1 + i) for i in range(40)])
    G = np.concatenate([[G.mean(0)], G])
    K.add("MirrorGlass", G, facing(G, T, np.broadcast_to(-f, (40, 3))), mirror=True)
    # its foot, and the plate on the door that carries it
    m = 0.5 * (1.0215 + 1.1050)
    a = np.array([(np.sign(np.cos(q)) * abs(np.cos(q)) ** 0.45, np.sign(np.sin(q)) * abs(np.sin(q)) ** 0.45) for q in np.linspace(0, 2 * np.pi, 17)[:-1]])
    P = np.array([(-0.654, 0.735, m), (-0.652, 0.770, m), (-0.650, 0.792, m), (-0.650, 0.806, m)])
    V, T = sweep(P, a * [0.034, 0.0410], (0, 0, 1), scale=np.array([1.06, 1.0, 0.98, 0.90]))
    K.add("Trim", V, T, angle=50, mirror=True)
    q = rounded([(-0.548, 0.9950), (-0.6235, 1.1690), (-0.6790, 1.1710), (-0.6480, 1.0030)], [0.004, 0.004, 0.006, 0.004], 3)
    onside(np.array(q), body, 0.0030, "Trim", K, size=0.05, edge=0.0015, depth=0.008)
    # ---- door handles: a bar that bridges the bowl, held at both ends
    for x0, x1, z0, z1, lock in ((-1.166, -1.394, 0.8515, 0.8600, True), (-2.194, -2.424, 0.9040, 0.9105, False)):
        t = lambda x: (x - x0) / (x1 - x0)
        zc = lambda x: z0 + (z1 - z0) * t(x)
        plain = lambda p: U(p, True) - flare(p)
        x = np.concatenate([x0 - np.array([0, 0.0015, 0.006, 0.014, 0.026]), np.linspace(x0 - 0.045, x1 + 0.03, 9), x1 + np.array([0.016, 0.006, 0.0015, 0])])
        hh = np.interp(-x, -np.array([x0, x0 - 0.0015, x0 - 0.006, x0 - 0.014, x0 - 0.026, x0 - 0.045, x1 + 0.016, x1 + 0.006, x1 + 0.0015, x1]), [0.0050, 0.0085, 0.0120, 0.0152, 0.0182, 0.0212, 0.0250, 0.0245, 0.0225, 0.0190])
        th = np.interp(-x, -np.array([x0, x0 - 0.0015, x0 - 0.006, x0 - 0.030, x1 + 0.010, x1 + 0.0015, x1]), [0.0020, 0.0040, 0.0058, 0.0075, 0.0080, 0.0060, 0.0030])
        V, n = surf(plain, x, zc(x), 0.0)
        out = 0.0110 + 0.0215 * np.sin(np.pi * np.clip(t(x), 0, 1)) ** 0.7
        up = unit(np.array([0, 0, 1.0]) - n * n[:, 2:])
        a = np.array([(-1, -0.4), (-0.97, 0.35), (-0.80, 0.80), (-0.45, 1.0), (0, 1.06), (0.45, 1.0), (0.80, 0.80), (0.97, 0.35), (1, -0.4), (0.8, -1), (-0.8, -1)])
        G = V[:, None] + n[:, None] * (out[:, None] + th[:, None] * a[:, 1])[..., None] + up[:, None] * (hh[:, None] * a[:, 0])[..., None]
        W = G.reshape(-1, 3)
        T = grid(len(x), len(a), False, True)
        T = facing(W, T, W[T].mean(1) - np.repeat((V + n * out[:, None])[:, None], len(a), 1).reshape(-1, 3)[T].mean(1))
        K.add("Paint", W, T, angle=48, mirror=True)
        for e, sg_ in ((0, 1.0), (len(x) - 1, -1.0)):  # its ends
            E = np.concatenate([[G[e].mean(0)], G[e]])
            T = np.array([(0, 1 + i, 1 + (i + 1) % len(a)) for i in range(len(a))])
            K.add("Paint", E, facing(E, T, np.broadcast_to([sg_, 0, 0], (len(T), 3))), mirror=True)
        # the holders at both ends
        for xx, wx, hx in ((x0 - 0.023, 0.014, 0.0100), (x1 + 0.018, 0.014, 0.0165)):
            q = rounded([(xx + wx, zc(xx) - hx), (xx + wx, zc(xx) + hx), (xx - wx, zc(xx) + hx), (xx - wx, zc(xx) - hx)], 0.006, 3)
            onside(np.array(q), plain, 0.0100, "Paint", K, size=0.03, edge=0.001, depth=0.012)
        if lock:
            P, n = surf(plain, np.array([x1 + 0.019]), np.array([zc(x1 + 0.019)]), 0.0190)
            K.add("Chrome", *disc(P[0], n[0], [(0.0080, -0.004), (0.0080, 0.0018), (0.0066, 0.0028), (0.0044, 0.0016), (0, 0.0016)], 14), mirror=True, angle=40)
    # ---- strips along the doors, painted like the body
    gb = gapx("gapB", 0.60)
    e0, e1 = side_strip(-0.500)
    t = lambda x: side_strip(x)[0]
    b = lambda x: side_strip(x)[1]
    front = [(-0.494, t(-0.494) - 0.006), (-0.494, b(-0.494) + 0.006), (-0.520, b(-0.520))] + [(x, b(x)) for x in np.linspace(-0.60, gb + 0.09, 7)] + [(gb + 0.0025, b(gb)), (gb + 0.0025, t(gb))] + [(x, t(x)) for x in np.linspace(gb + 0.09, -0.60, 7)] + [(-0.530, t(-0.530))]
    rear = [(gb - 0.0025, t(gb)), (gb - 0.0025, b(gb))] + [(x, b(x)) for x in np.linspace(gb - 0.09, -2.10, 6)] + [(-2.186, b(-2.186)), (-2.206, b(-2.206) + 0.013), (-2.231, t(-2.231) - 0.018), (-2.222, t(-2.222))] + [(x, t(x)) for x in np.linspace(-2.13, gb - 0.09, 6)]
    for q, r in ((front, [0.020, 0.020, 0.02] + [0] * 7 + [0.004, 0.004] + [0] * 7 + [0.03]), (rear, [0.004, 0.004] + [0] * 6 + [0.012, 0.012, 0.012, 0.008] + [0] * 6)):
        q = np.array(rounded(q, r, 4))
        q = q if np.cross(q, np.roll(q, -1, 0)).sum() > 0 else q[::-1]
        P, T = patch(q, 0.060)
        V, n = surf(body, P[:, 0], P[:, 1], 0.0085)
        K.add("Paint", *withrim((V, facing(V, T, n[T[:, 0]]), n), r=0.0045, depth=0.011), mirror=True)
    # ---- lamps on the front wings
    q = rounded([(-0.338, 0.8670), (-0.3965, 0.8680), (-0.3955, 0.8430), (-0.3515, 0.8395)], [0.004, 0.003, 0.004, 0.006], 3)
    q = np.array(q)
    q = q if np.cross(q, np.roll(q, -1, 0)).sum() > 0 else q[::-1]
    onside(q, body, 0.0022, "Chrome", K, size=0.03, edge=0.0010, depth=0.005)
    c = q.mean(0)
    onside(c + (q - c) * [0.80, 0.72], body, 0.0042, "LampGlass", K, size=0.03, edge=0.0014, depth=0.003)
    # ---- roof rails
    x = np.r_[-0.930, -0.955, np.linspace(-1.00, -2.90, 24), -2.955, -2.995, -3.018, -3.030]
    y = np.interp(x, [-3.03, -2.9, -2.4, -1.9, -1.4, -1.1, -0.93], [0.482, 0.492, 0.503, 0.520, 0.532, 0.545, 0.556])
    h = 0.0350 * ss(-x, 0.90, 1.32) * (1 - ss(-x, 2.915, 3.035)) - 0.004
    P = np.stack([x, y, zt(U, x, y) + h], 1)
    n = unit(M.normals(U, P) * [0.3, 0.45, 1.0])
    sec = np.array([(-0.0165, -0.0085), (0.0165, -0.0085), (0.0180, 0.0010), (0.0130, 0.0075), (0.0040, 0.0100), (-0.0060, 0.0100), (-0.0140, 0.0065), (-0.0180, -0.0010)])
    w_ = np.interp(x, [-3.030, -2.99, -2.90, -1.15, -0.99, -0.93], [0.35, 0.80, 1.0, 1.0, 0.80, 0.30])
    V, T = sweep(P, sec, n, scale=w_)
    K.add("Alu", V, T, angle=50, mirror=True)
    # what they stand on: body colour, with a dark gap right below the rail
    for mat, a0, a1, wd in (("Paint", -0.004, -0.0042, 0.0135), ("Trim", -0.0045, 0.0005, 0.0110)):
        k = slice(3, -2)
        lo = P[k] * [1, 1, 0] + np.stack([0 * x[k], 0 * x[k], zt(U, x[k], y[k])], 1)
        hi = P[k] - n[k] * 0.0085
        o = unit(np.cross(np.gradient(P[k], axis=0), n[k]))
        o = np.where(o[:, 1:2] < 0, -o, o)
        for s_ in (1, -1):
            A = lo + o * (wd + 0.004 * (mat == "Paint")) * s_ + n[k] * a0
            B_ = hi + o * wd * s_ + n[k] * a1
            C_ = hi + n[k] * a1
            B_[[0, -1]], C_[[0, -1]] = A[[0, -1]], lo[[0, -1]]
            W = np.concatenate([A, B_, C_])
            T = grid(3, len(A))
            row, col = T.min(1) // len(A), T.min(1) % len(A)
            K.add(mat, W, facing(W, T, np.where(row[:, None] == 0, o[col] * s_, n[k][col])), angle=40, mirror=True)
    # ---- wipers: they are parked against each other, with their axles at the sides
    upper = lambda P: P[:, 2] - SF["U"]["T"](P[:, 0], P[:, 1])  # the windscreen, running on below the bonnet's edge
    fs = lambda y, z: xf(upper, y, z, -1.25, 0.10)
    cz = lambda y: np.polyval([0.125, -0.108, 1.047], np.asarray(y, float) ** 2)
    for sgn, d0, d1 in ((1.0, 0.004, 0.013), (-1.0, 0.004, 0.026)):
        y = np.linspace(0.400, -0.165, 15) * sgn
        z = cz(y) + np.linspace(d0, d1, 15)
        P = np.stack([fs(y, z), y, z], 1)
        n = M.normals(upper, P)
        K.add("Trim", *sweep(P + n * 0.0078, np.array([(-0.0060, 0.004), (-0.0012, 0.004), (-0.0010, -0.0068), (0.0010, -0.0068), (0.0012, 0.004), (0.0060, 0.004), (0.0042, 0.0088), (-0.0042, 0.0088)]), n), angle=40)
        py = 0.470 * sgn
        A = np.array([float(fs(np.array([py]), cz(np.array([py])) - 0.002)[0]) + 0.004, py, float(cz(py)) - 0.004])
        e = P[6] + n[6] * 0.019
        m_ = 0.5 * (A + e) + n[6] * 0.012
        K.add("Trim", *sweep(resample(np.array([A, 0.5 * (A + m_), m_, e]), 8), np.array([(-0.0085, -0.003), (0.0085, -0.003), (0.0062, 0.0045), (-0.0062, 0.0045)]), n[6], scale=np.linspace(1.35, 0.7, 8)), angle=40)
        K.add("Trim", *disc(A, (0.45, 0, 1), [(0.016, -0.02), (0.016, 0.007), (0.011, 0.013), (0, 0.014)], 16), angle=40)
    # ---- aerial: a black foot that leans back, and its rod
    z = float(zt(U, -2.945, 0.0))
    P = np.array([(-2.938, 0, z - 0.004), (-2.948, 0, z + 0.010), (-2.966, 0, z + 0.034), (-2.990, 0, z + 0.066)])
    a = np.array([(-0.013, -0.024), (0.013, -0.024), (0.0135, 0.004), (0.0065, 0.030), (-0.0065, 0.030), (-0.0135, 0.004)])
    V, T = sweep(P, a, (1, 0, 0), scale=np.array([1.15, 1.0, 0.62, 0.32]))
    K.add("Trim", V, T, angle=50)
    K.add("Trim", *tube([(-2.984, 0, z + 0.058), (-3.030, 0, z + 0.120), (-3.082, 0, z + 0.192)], 0.0034, 7), angle=60)
    # ---- fuel flap (right side only): its gap and the dimple for the finger
    c, r = np.array([-2.9495, 0.892]), np.array([0.0800, 0.0775])
    q = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    P, n = surf(body, c[0] + r[0] * np.cos(q), c[1] + r[1] * np.sin(q), 0.0003)
    V, T = sweep(P, np.array([(-0.0017, -0.001), (0.0017, -0.001), (0.0017, 0.0002), (-0.0017, 0.0002)]), n, closed=True)
    K.add("Under", V * [1, -1, 1], T[:, ::-1], angle=30)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_side.pkl", "wb"))
