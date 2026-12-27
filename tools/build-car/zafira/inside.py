# cabin: seven seats, dashboard with the silver centre console, steering wheel, trim of doors and boot, roof lining.
# Where the seats stand was measured through the side windows of a photograph, the rest is laid out after photographs of the cabin.
from front import *
from screen import on_pane, panel, lay, half

upper = lambda P: U(P, True)


def sbox(P, c, s, r, R=None):  # rounded box, distance
    q = P - np.array(c, float)
    q = q @ R if R is not None else q
    d = np.abs(q) - (np.array(s, float) / 2 - r)
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - r


def solid(K, mat, F, lo, hi, h, eps=0.0028, mirror=False, angle=40):
    V, T = M.iso(F, lo, hi, h, 2)
    V, T = tidy(V, T)
    v, t, n = simplify(V, T, M.normals(F, V), eps=eps, maxlen=0.35, angle=angle)
    K.add(mat, v, t, M.normals(F, v), mirror=mirror)


def box(K, mat, c, s, r, tilt=0.0, seg=1, angle=50, mirror=False):
    v, t = rbox(s, r, seg)
    K.add(mat, v @ rot("y", tilt).T + np.array(c, float), t, angle=angle, mirror=mirror)


def chair(y, w, cushion, back, tilt, side=0.0):
    "one seat as a distance: cushion = (x, z, length, height), back = (x and z of its middle, thickness, height)"
    cx, cz, cl, ch = cushion
    bx, bz, bt, bh = back
    B, C = rot("y", -tilt), rot("y", 5)

    def F(P):
        b = sbox(P, (bx, y, bz), (bt, w, bh), 0.050, B)
        if side:
            for s in (-1, 1):
                b = smin(b, sbox(P, (bx + side, y + s * (w / 2 - 0.045), bz - 0.05), (bt, 0.080, bh * 0.72), 0.036, B), 0.045)
        return smin(b, sbox(P, (cx, y, cz), (cl, w, ch), 0.055, C), 0.060)

    return F


def headrest(y, x, z, size, tilt, down):
    B = rot("y", -tilt)
    q = B @ np.array([0, 0, 1.0])

    def F(P):
        d = sbox(P, (x, y, z), size, 0.040, B)
        for s in (-0.055, 0.055):
            c = np.array([x, y + s, z]) - q * (size[2] / 2 + down / 2 - 0.01)
            d = np.minimum(d, sbox(P, c, (0.013, 0.013, down), 0.006, B))
        return d

    return F


def on_face(poly, s0, off=0.0):
    "outline (y, way down the console's face) put on that face, off = how far in front of it"
    p = np.asarray(poly, float)
    return FACE0 + p[:, 1:] * FACED + np.array([0, 1.0, 0]) * p[:, :1] + FACEN * (off + s0)


FACE0 = np.array([-0.592, 0.0, 1.052])  # upper end of the console's face
FACED = unit(np.array([-0.128, 0, -0.430]))  # the way down
FACEN = np.array([FACED[2], 0, -FACED[0]])  # towards the seats


def plate_on(K, mat, poly, off, depth, edge=0.0015):
    "a flat part with a small bevel on the console's face"
    poly = np.asarray(poly, float)
    n = len(poly)
    c = poly.mean(0)
    import shapely.geometry as sg

    q = np.array(sg.Polygon(poly).buffer(-edge, join_style=2).exterior.coords)[:-1]
    q = q[np.linalg.norm(poly[:, None] - q[None], axis=2).argmin(1)]
    V = np.concatenate([on_face(poly, off - depth), on_face(poly, off - edge), on_face(q, off)])
    G = grid(3, n, False, True)
    f = fill(q if sg.Polygon(q).exterior.is_ccw else q[::-1])
    f = f if sg.Polygon(q).exterior.is_ccw else n - 1 - f
    m = V[G].mean(1) - on_face(c[None], off - depth / 2)[0]
    T = np.concatenate([facing(V, G, m), facing(V, f + 2 * n, np.broadcast_to(FACEN, (len(f), 3)))])
    K.add(mat, V, T, angle=35)


def knob(K, y, s, r, h, ring=True):
    c = on_face([(y, s)], 0.0)[0]
    K.add("Trim", *disc(c, FACEN, [(r, -0.002), (r * 0.94, h - 0.002), (r * 0.86, h), (0, h)], 16), angle=40)
    if ring:
        K.add("Alu", *disc(c, FACEN, [(r * 1.22, -0.002), (r * 1.18, 0.0030), (r * 1.0, 0.0030)], 16), angle=40)


def build(K, PT):
    # ---- seats: two, three, two
    solid(K, "Interior", chair(0.37, 0.50, (-1.075, 0.560, 0.55, 0.18), (-1.392, 0.835, 0.13, 0.62), 16, 0.030), (-1.60, 0.08, 0.42), (-0.76, 0.66, 1.20), 0.024, mirror=True)
    solid(K, "Interior", headrest(0.37, -1.530, 1.215, (0.105, 0.265, 0.185), 12, 0.10), (-1.62, 0.21, 1.02), (-1.43, 0.53, 1.34), 0.0145, mirror=True)
    row2 = [chair(y, 0.425, (-1.950, 0.575, 0.50, 0.17), (-2.292, 0.865, 0.125, 0.64), 19) for y in (-0.44, 0.0, 0.44)]
    solid(K, "Interior", lambda P: np.min([F(P) for F in row2], 0), (-2.50, -0.70, 0.42), (-1.66, 0.70, 1.24), 0.028)
    for y in (-0.44, 0.0, 0.44):
        solid(K, "Interior", headrest(y, -2.455, 1.238, (0.095, 0.25, 0.160), 14, 0.09), (-2.54, y - 0.15, 1.05), (-2.36, y + 0.15, 1.35), 0.0155)
    solid(K, "Interior", chair(0.232, 0.42, (-2.690, 0.570, 0.45, 0.14), (-2.985, 0.820, 0.105, 0.46), 16), (-3.14, 0.0, 0.46), (-2.42, 0.47, 1.10), 0.026, mirror=True)
    solid(K, "Interior", headrest(0.232, -3.080, 1.122, (0.085, 0.24, 0.150), 12, 0.08), (-3.16, 0.09, 0.96), (-3.00, 0.38, 1.23), 0.0155, mirror=True)
    # ---- doors, sides of the boot and floor: one trough from the pedals to the tailgate
    x = np.array([-0.16, -0.45, -0.80, -1.20, -1.60, -2.00, -2.20, -2.27, -2.34, -2.55, -2.80, -3.05, -3.20, -3.36])
    zb = belt(x) + 0.008
    yb = ys(upper, x, zb) - 0.015
    a = ss(-x, 2.19, 2.35)  # beside the wheel arches
    row = lambda y0, z0, y1, z1: np.stack([x, y0 * (1 - a) + y1 * a, z0 * (1 - a) + z1 * a], 1)
    o = 0 * x
    G = np.stack(
        [
            np.stack([x, yb + 0.0115, zb + 0.002], 1),
            np.stack([x, yb, zb + 0.002], 1),
            np.stack([x, yb - 0.045, zb - 0.004], 1),
            np.stack([x, yb - 0.062, zb - 0.055], 1),
            row(yb - 0.090, o + 0.80, yb - 0.075, o + 0.87),
            row(yb - 0.066, o + 0.74, o + 0.464, o + 0.80),
            row(yb - 0.075, o + 0.40, o + 0.452, o + 0.50),
            row(o, o + 0.37, o, o + 0.49),
        ],
        0,
    )
    V = G.reshape(-1, 3)
    T = grid(8, len(x))
    m = V[T].mean(1)
    K.add("Interior", V, facing(V, T, np.array([-1.7, 0, 0.95]) * [0, 1, 1] + m * [1, 0, 0] - m), angle=48, mirror=True)
    # inside of the tailgate, up to the rear screen, and the wall in front of the pedals
    y = np.linspace(-0.70, 0.70, 11)
    zz = np.array([0.48, 0.80, 1.02, 1.088])
    X = np.stack([xb(upper, y, 0 * y + z_) + d for z_, d in zip(zz, (0.070, 0.055, 0.050, 0.014))], 0)
    V = np.stack([X, np.broadcast_to(y, X.shape), np.broadcast_to(zz[:, None], X.shape)], -1).reshape(-1, 3)
    T = grid(4, 11)
    K.add("Interior", V, facing(V, T, np.broadcast_to([1.0, 0, 0.2], (len(T), 3))), angle=50)
    V = np.array([(-0.40, -0.76, 0.36), (-0.40, 0.76, 0.36), (-0.40, 0.76, 0.93), (-0.40, -0.76, 0.93)])
    K.add("Interior", V, facing(V, np.array([(0, 1, 2), (0, 2, 3)]), np.broadcast_to([-1.0, 0, 0], (2, 3))))
    # ---- dashboard
    y = np.linspace(-0.735, 0.735, 17)
    q = np.abs(y) * 0.62 / 0.735  # in front it is only as wide as the glass
    cz = np.minimum(panel(on_pane(q, 1.03), q) - 0.012, 1.014)  # it begins behind the foot of the windscreen
    cx = on_pane(q, cz + 0.016)
    prof = np.array([(-0.17, 1.010), (-0.32, 1.019), (-0.46, 1.014), (-0.555, 0.996), (-0.618, 0.962), (-0.645, 0.915), (-0.646, 0.868), (-0.640, 0.836), (-0.622, 0.745), (-0.598, 0.640), (-0.545, 0.560), (-0.40, 0.520)])
    e = np.abs(y / 0.735) ** 4  # it falls a little towards the doors
    R = [np.stack([cx, q * np.sign(y), cz], 1)] + [np.stack([0 * y + px, y, pz - 0.030 * e * np.clip((pz - 0.60) / 0.4, 0, 1)], 1) for px, pz in prof]
    V = np.concatenate(R)
    T = grid(len(R), 17)
    m = V[T].mean(1)
    K.add("Interior", V, facing(V, T, m - [-0.20, 0, 0.72] * np.array([1, 0, 1]) - m * [0, 1, 0]), angle=50)
    # silver strips: above the glove box and beside the steering wheel
    for y0, y1 in ((-0.700, -0.185), (0.575, 0.700)):
        k = np.linspace(y0, y1, 7)
        V = np.concatenate([np.stack([0 * k + px, k, 0 * k + pz], 1) for px, pz in ((-0.6440, 0.873), (-0.6545, 0.869), (-0.6530, 0.838), (-0.6400, 0.834))])
        T = grid(4, 7)
        K.add("Alu", V, facing(V, T, np.broadcast_to([-1.0, 0, 0.05], (len(T), 3))), angle=35)
    # hood over the instruments, the instruments with their bright rings
    solid(K, "Interior", lambda P: np.maximum(sbox(P, (-0.500, 0.37, 1.012), (0.27, 0.41, 0.115), 0.050, rot("y", 7)), -sbox(P, (-0.660, 0.37, 0.985), (0.16, 0.345, 0.110), 0.045, rot("y", 7))), (-0.67, 0.13, 0.93), (-0.33, 0.61, 1.10), 0.018)
    box(K, "GlossBlack", (-0.592, 0.37, 0.982), (0.012, 0.325, 0.100), 0.005, 8)
    q = unit(np.array([-1.0, 0, 0.14]))
    for yy, r in ((0.462, 0.047), (0.37, 0.026), (0.278, 0.047)):
        K.add("Chrome", *disc(np.array([-0.598, yy, 0.984 + (0.012 if r < 0.03 else 0)]), q, [(r, -0.002), (r, 0.004), (r - 0.0035, 0.005), (r - 0.005, 0.000)], 20), angle=40)
    # ---- centre console: silver frame, hood with the display, four vents, radio, three knobs for the heating
    outline = [(0.108, 0.420), (0.128, 0.225), (0.158, 0.165), (0.164, 0.090), (0.150, 0.0), (0.110, -0.022), (-0.110, -0.022), (-0.150, 0.0), (-0.164, 0.090), (-0.158, 0.165), (-0.128, 0.225), (-0.108, 0.420)]
    fr = rounded(np.array(outline), [0.012, 0.05, 0.03, 0.03, 0.02, 0.01, 0.01, 0.02, 0.03, 0.03, 0.05, 0.012], 3)
    plate_on(K, "Alu", fr, 0.028, 0.105, 0.005)
    rect = lambda y0, y1, s0, s1, r=0.006: rounded(np.array([(y0, s0), (y1, s0), (y1, s1), (y0, s1)]), r, 2)
    plate_on(K, "Trim", rect(-0.100, 0.100, -0.012, 0.100, 0.016), 0.0290, 0.004, 0.001)
    plate_on(K, "GlossBlack", rect(-0.056, 0.056, 0.018, 0.084), 0.0300, 0.004, 0.001)
    for s in (-1, 1):
        plate_on(K, "Trim", rect(*sorted((s * 0.112, s * 0.152)), 0.038, 0.112, 0.008), 0.0300, 0.004, 0.0015)
        plate_on(K, "Trim", rect(*sorted((s * 0.112, s * 0.146)), 0.000, 0.028, 0.006), 0.0300, 0.004, 0.0015)
        for i in range(4):  # louvres
            plate_on(K, "Alu" if i == 1 else "Interior", rect(*sorted((s * 0.115, s * 0.149)), 0.048 + 0.016 * i, 0.053 + 0.016 * i, 0.001), 0.0325, 0.003, 0.0008)
    plate_on(K, "Trim", rounded(np.array([(-0.112, 0.168), (0.112, 0.168), (0.094, 0.402), (-0.094, 0.402)]), 0.006, 2), 0.0290, 0.004, 0.001)
    plate_on(K, "Under", rect(-0.075, 0.075, 0.262, 0.266, 0.001), 0.0294, 0.002, 0.0003)
    keep = globals()["FACE0"].copy()
    FACE0[:] = keep + FACEN * 0.029
    knob(K, 0.0, 0.222, 0.0215, 0.016)
    knob(K, 0.0, 0.350, 0.0200, 0.018)
    for s in (-1, 1):
        knob(K, s * 0.060, 0.350, 0.0165, 0.015, False)
    FACE0[:] = keep
    solid(K, "Interior", lambda P: np.maximum(sbox(P, (-0.440, 0, 1.030), (0.34, 0.285, 0.125), 0.055, rot("y", 5)), -sbox(P, (-0.655, 0, 1.000), (0.16, 0.205, 0.130), 0.03, rot("y", 5))), (-0.68, -0.17, 0.94), (-0.24, 0.17, 1.12), 0.018)
    # ---- tunnel, gear lever with its boot
    solid(
        K,
        "Interior",
        lambda P: smin(sbox(P, (-0.800, 0, 0.545), (0.40, 0.215, 0.22), 0.040, rot("y", -14)), sbox(P, (-1.250, 0, 0.440), (0.75, 0.185, 0.20), 0.040), 0.060),
        (-1.66, -0.14, 0.32),
        (-0.55, 0.14, 0.74),
        0.026,
    )
    n = rot("y", -14) @ np.array([0, 0, 1.0])
    c = np.array([-0.845, 0, 0.545]) + n * 0.110
    v, t = rbox((0.175, 0.118, 0.010), 0.004, 1)
    K.add("Alu", v @ rot("y", -14).T + c, t, angle=40)
    K.add("Interior", *disc(c, n, [(0.050, 0.002), (0.046, 0.022), (0.030, 0.050), (0.014, 0.072), (0.010, 0.080)], 12), angle=60)
    K.add("Interior", *disc(c, n, [(0.009, 0.078), (0.011, 0.105), (0.020, 0.118), (0.0245, 0.140), (0.021, 0.158), (0.013, 0.166)], 14), angle=70)
    K.add("Chrome", *disc(c, n, [(0.0205, 0.1585), (0.013, 0.1675), (0, 0.169)], 14), angle=60)
    # ---- steering wheel with the maker's sign
    c = np.array([-0.900, 0.37, 0.945])
    ax = unit(np.array([-0.880, 0, 0.470]))
    up = unit(np.array([0, 0, 1.0]) - ax * ax[2])
    r = np.cross(up, ax)  # to the driver's right
    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    p = c + 0.183 * (np.cos(th)[:, None] * r + np.sin(th)[:, None] * up)
    a = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    K.add("Interior", *sweep(p, np.stack([0.0165 * np.cos(a), 0.0140 * np.sin(a)], 1), ax, closed=True), angle=70)
    for d, mat in ((10, "Alu"), (170, "Alu"), (270, "Trim")):
        q = np.radians(d)
        w = np.cos(q) * r + np.sin(q) * up
        K.add("Interior", *sweep(np.array([c - ax * 0.024, c - ax * 0.010 + 0.178 * w]), np.array([(-0.030, -0.006), (0.030, -0.006), (0.026, 0.006), (-0.026, 0.006)]), ax), angle=40)
        K.add(mat, *sweep(np.array([c - ax * 0.012 + 0.085 * w, c - ax * 0.008 + 0.166 * w]), np.array([(-0.0225, -0.004), (0.0225, -0.004), (0.0200, 0.0055), (-0.0200, 0.0055)]), ax), angle=40)
    K.add("Interior", *disc(c - ax * 0.028, ax, [(0.086, -0.018), (0.084, 0.010), (0.070, 0.022), (0.040, 0.029), (0, 0.031)], 20), angle=60)
    dome = lambda q: np.interp(q, [0, 0.040, 0.070], [0.031, 0.029, 0.022]) - 0.028
    for V, T in ring_and_flash(lambda u, v, d: c + u[:, None] * r + v[:, None] * up + (dome(np.hypot(u, v)) + d)[:, None] * ax, 0.0290, 0.0042, 0.0020, 0.0010, 24, 1):
        K.add("Chrome", V, T, angle=50)
    K.add("Interior", *tube([c - ax * 0.03, c - ax * 0.24], 0.034, 10))
    # ---- roof lining and pillars: the body pushed inwards, only where it can be seen
    F = lambda P: upper(P) + 0.011
    V, T = M.iso(F, (-3.62, -0.03, 0.92), (-0.14, 0.84, 1.62), 0.030, 2)  # it ends at the foot of the pillars
    g = lambda P: P[:, 1]
    V, T, k = split(V, T, g)
    T = T[~side(V, T, g)]
    win = [
        (XZ, dlo, -0.009, lambda P: (np.abs(P[:, 1]) > 0.35) & (P[:, 0] > -3.12)),
        (XY2, wsO, -0.008, lambda P: P[:, 0] > -1.10),
        (around, rsO, -0.008, lambda P: P[:, 0] < -3.03),
    ]
    for f, o_, m_, ok in win:
        h = lambda P: np.where(ok(P) & (P[:, 2] > 0.95), sdf(f(P), o_) - m_, 0.5)
        V, T, k = split(V, T, h, lock=k, snap=0.15)
        T = T[~side(V, T, h)]
    h = lambda P: P[:, 2] - belt(P[:, 0]) - 0.004
    V, T, k = split(V, T, h, lock=k, snap=0.2)
    T = T[~side(V, T, h)]
    v, t = compact(V, T)
    v, t = tidy(v, t)
    v, t, n = simplify(v, t, M.normals(F, v), eps=0.0022, maxlen=0.4, angle=40)
    K.add("Lining", v, t[:, ::-1], -M.normals(F, v), mirror=True)
    V, T, N = PT["frame"]
    K.add("Interior", V - N * 0.012, T[:, ::-1], -N, mirror=True)  # inner side of the window frames
    for b in ("wsborder", "rsborder"):
        V, T, N = PT[b]
        K.add("Under", V - N * 0.0065, T[:, ::-1], -N, mirror=True)  # and of the black borders of the screens
    # ---- inner mirror and sun visors
    f = lay([[-0.785, 0]], -0.009)[0][0]  # its foot, behind the black tab at the top of the glass
    box(K, "Trim", f - [0.075, 0, 0.062], (0.026, 0.245, 0.070), 0.011, -8, 2, 60)
    K.add("Trim", *tube([f, f - [0.030, 0, 0.022], f - [0.070, 0, 0.050]], 0.008, 6))
    front = half(L["wscreentop"])
    y = np.linspace(0.165, 0.525, 12)
    x = np.interp(y, front[:, 1], front[:, 0]) - 0.014
    o = rounded(np.concatenate([np.stack([x, y], 1), [(-1.085, 0.525), (-1.070, 0.165)]]), [0.02] + [0] * 10 + [0.02, 0.03, 0.03], 5)
    P, T = patch(o, 0.07)
    V = np.stack([P[:, 0], P[:, 1], zt(upper, P[:, 0], P[:, 1])], 1)
    N = M.normals(upper, V)
    K.add("Lining", *withrim((V - N * 0.030, facing(V, T, -N[T].mean(1)), -N), r=0.004, depth=0.014), mirror=True)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_in.pkl", "wb"))
