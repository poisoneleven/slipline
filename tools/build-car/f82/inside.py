# cabin: four seats, dashboard with its free-standing screen, steering wheel, trim of doors and sides, shelf, dark roof lining.
# Where the headrests and the steering wheel stand was measured through the side windows of a photograph, the rest is laid out
# by hand after the car's known layout: only its outlines show through the dark glass.
from front import *
from screen import WS, RS, PANEL, bonnet, body, wsG, rsG
from cabin import *

dloI = np.asarray(dloI)
_low = dloI[dloI[:, 1] < np.interp(-dloI[:, 0], [0.7, 0.9, 1.6, 2.83], [0.920, 0.934, 0.967, 1.006])]
_low = _low[np.argsort(-_low[:, 0])]
belt = lambda x: np.interp(-np.asarray(x, float), -_low[:, 0], _low[:, 1])  # lower edge of the side windows
rect = lambda y0, y1, s0, s1, r=0.004: rounded(np.array([(y0, s0), (y1, s0), (y1, s1), (y0, s1)]), r, 2)
small = lambda y0, y1, s0, s1: np.array([(y0, s0), (y1, s0), (y1, s1), (y0, s1)])
FACE = Face((-1.062, 0.0, 0.915), (-0.085, 0, -0.375))  # the middle of the dashboard, from the vents down to the gear lever


def strip(K, mat, rows, y0, y1, n, angle=35):
    "a bar across the car: its section as (x, z), from above to below"
    k = np.linspace(y0, y1, n)
    V = np.concatenate([np.stack([0 * k + px, k, 0 * k + pz], 1) for px, pz in rows])
    T = grid(len(rows), n)
    K.add(mat, V, facing(V, T, np.broadcast_to([-1.0, 0, 0.05], (len(T), 3))), angle=angle)


def seats(K):
    "sport seats in one piece: wide side pads, the shoulders narrow towards the headrest, which is a part of the back"
    low = chair(0.375, 0.50, (-1.365, 0.420, 0.56, 0.18), (-1.712, 0.715, 0.13, 0.58), 21, 0.050)
    B = rot("y", -19)
    head = lambda P: sbox(P, (-1.866, 0.375, 1.075), (0.095, 0.250, 0.235), 0.045, B)
    neck = lambda P: sbox(P, (-1.820, 0.375, 0.985), (0.085, 0.330, 0.140), 0.040, B)
    solid(K, "Interior", lambda P: smin(smin(low(P), neck(P), 0.050), head(P), 0.045), (-1.98, 0.08, 0.30), (-1.04, 0.67, 1.22), 0.025, eps=0.0034, mirror=True)
    B = rot("y", -21)  # the lit sign below the headrest is a small bright field here
    v, t = rbox((0.006, 0.048, 0.020), 0.002, 1)
    K.add("Silver", v @ B.T + [-1.7745, 0.375, 1.004], t, angle=45, mirror=True)
    # two places in the back
    back = [chair(y, 0.57, (-2.190, 0.440, 0.50, 0.17), (-2.475, 0.740, 0.13, 0.56), 25) for y in (-0.320, 0.320)]
    pad = lambda P: sbox(P, (-2.465, 0, 0.705), (0.105, 0.20, 0.52), 0.035, rot("y", -25))
    solid(K, "Interior", lambda P: np.minimum(np.min([F(P) for F in back], 0), pad(P)), (-2.73, -0.63, 0.32), (-1.90, 0.63, 1.08), 0.029, eps=0.0036)
    solid(K, "Interior", headrest(0.320, -2.625, 1.078, (0.080, 0.245, 0.115), 16, 0.07), (-2.71, 0.16, 0.95), (-2.54, 0.47, 1.16), 0.0165, eps=0.0030, mirror=True)


def shell(K):
    "doors, sides and floor: one trough from the pedals to the shelf; the shelf; the wall in front of the pedals"
    x = np.array([-0.54, -0.71, -0.92, -1.04, -1.38, -1.68, -1.80, -2.02, -2.22, -2.48, -2.77])
    zb = np.minimum(belt(x) + 0.006, np.interp(-x, [0.54, 0.71, 0.80, 0.92], [0.790, 0.850, 0.880, 1.0]))  # below the windscreen's corner
    yb = ys(body, x, zb) - 0.015
    a = np.interp(-x, [0.92, 1.04, 1.68, 1.80], [0, 1, 1, 0])  # the arm rests of the doors
    b = ss(-x, 1.98, 2.18)  # beside the back seats the trim stands further in
    row = lambda y_, z_: np.stack([x, y_, 0 * x + z_], 1)
    G = [row(yb + 0.0115, zb + 0.002), row(yb, zb + 0.002), row(yb - 0.046, zb - 0.004), row(yb - 0.060, zb - 0.050)]
    G += [row(yb - 0.082 - 0.02 * b, 0.760), row(yb - 0.080 - 0.060 * a - 0.03 * b, 0.705), row(yb - 0.082 - 0.055 * a - 0.04 * b, 0.655), row(yb - 0.070 - 0.06 * b, 0.600), row(yb - 0.095 - 0.08 * b, 0.320), row(0 * x, 0.290)]
    V = np.concatenate(G)
    T = grid(len(G), len(x))
    m = V[T].mean(1)
    K.add("Interior", V, facing(V, T, np.array([0, 0, 0.90]) - m * [0, 1, 1]), angle=48, mirror=True)
    v, t = rbox((0.110, 0.012, 0.022), 0.005, 1)
    K.add("Alu", v + [-1.125, float(ys(body, np.array([-1.125]), np.array([0.83]))[0]) - 0.086, 0.822], t, angle=50, mirror=True)
    # ---- shelf
    y = np.linspace(-0.62, 0.62, 9)
    e = (np.abs(y) / 0.62) ** 4
    xs = [np.full(9, -2.640), np.full(9, -2.690), np.full(9, -2.96), -3.240 + 0.10 * e]
    zs = [0.915 + 0 * y, 0.996 + 0 * y, 1.014 - 0.010 * e, np.minimum(RS.z(xs[3], y) - 0.032, 1.046)]
    V = np.concatenate([np.stack([a_, y, b_], 1) for a_, b_ in zip(xs, zs)])
    T = grid(4, 9)
    K.add("Interior", V, facing(V, T, np.broadcast_to([0.3, 0, 1.0], (len(T), 3))), angle=50)
    for x_, z_, d in ((-0.69, 0.86, -1.0), (-2.700, 0.985, 1.0)):  # in front of the pedals; behind the back seats
        V = np.array([(x_, -0.72, 0.28), (x_, 0.72, 0.28), (x_, 0.72, z_), (x_, -0.72, z_)])
        K.add("Interior", V, facing(V, np.array([(0, 1, 2), (0, 2, 3)]), np.broadcast_to([d, 0, 0], (2, 3))))


def dashboard(K):
    y = np.linspace(-0.700, 0.700, 17)
    q = np.sign(y) * np.minimum(np.abs(y), 0.630) * (1 - 0.02 * np.abs(y))  # in front it is only as wide as the glass
    x0 = bonnet(np.abs(q)) - PANEL - 0.012
    e = np.abs(y / 0.700) ** 4  # it falls towards the doors
    R = [np.stack([x0, q, WS.z(x0, q) - 0.016], 1)]
    top = [(-0.715, 0.946, 0.052), (-0.865, 0.953, 0.040), (-0.980, 0.947, 0.036), (-1.030, 0.932, 0.031), (-1.058, 0.902, 0.024), (-1.066, 0.858, 0.012)]
    R += [np.stack([0 * y + px, y, pz - c * e], 1) for px, pz, c in top]
    R += [np.stack([0 * y + px, y, 0 * y + pz], 1) for px, pz in ((-1.060, 0.828), (-1.066, 0.792), (-1.054, 0.725), (-1.020, 0.645), (-0.955, 0.580), (-0.775, 0.540))]
    V = np.concatenate(R)
    T = grid(len(R), 17)
    m = V[T].mean(1)
    K.add("Interior", V, facing(V, T, (m - [-0.70, 0, 0.72]) * [1, 0, 1]), angle=50)
    bar = [(-1.061, 0.8420), (-1.0735, 0.8370), (-1.0760, 0.7980), (-1.066, 0.7920)]
    strip(K, "Carbon", bar, -0.690, -0.150, 7)
    strip(K, "Carbon", bar, 0.585, 0.690, 3)
    for s in (-1, 1):  # vents at the doors
        v, t = rbox((0.020, 0.098, 0.052), 0.008, 1)
        K.add("Trim", v + [-1.062, s * 0.632, 0.862], t, angle=45)
    # ---- hood over the instruments: four dials with bright rings
    B = rot("y", 6)
    solid(K, "Interior", lambda P: np.maximum(sbox(P, (-0.985, 0.37, 0.952), (0.24, 0.430, 0.128), 0.060, B), -sbox(P, (-1.120, 0.37, 0.936), (0.19, 0.372, 0.114), 0.050, B)), (-1.13, 0.12, 0.85), (-0.84, 0.62, 1.04), 0.019, eps=0.0030)
    box(K, "GlossBlack", (-1.028, 0.37, 0.935), (0.012, 0.340, 0.098), 0.005, 8)
    n = unit(np.array([-1.0, 0, 0.14]))
    for d, r in ((-0.054, 0.0435), (0.054, 0.0435), (-0.133, 0.0270), (0.133, 0.0270)):
        c = np.array([-1.0345, 0.37 + d, 0.938 - (0.012 if r < 0.03 else 0)])
        K.add("Chrome", *disc(c, n, [(r, -0.002), (r, 0.0035), (r - 0.0022, 0.0040), (r - 0.0040, 0.0000)], 18), angle=40)
        K.add("LampBody", *disc(c + n * 0.0025, n, [(r * 0.10, 0.0), (0, 0.001)], 6), angle=40)
    # ---- the screen stands free above the middle
    box(K, "GlossBlack", (-1.010, 0.0, 0.996), (0.014, 0.262, 0.104), 0.005, -7)
    box(K, "Interior", (-0.990, 0.0, 0.962), (0.030, 0.120, 0.060), 0.008, -7)
    # ---- the middle: vents, bright strip, radio, heating, trays and switches
    P = FACE.plate
    P(K, "Interior", rounded(np.array([(-0.140, 0.0), (0.140, 0.0), (0.146, 0.100), (0.146, 0.290), (0.122, 0.430), (-0.122, 0.430), (-0.146, 0.290), (-0.146, 0.100)]), [0.02, 0.02, 0.03, 0.05, 0.02, 0.02, 0.05, 0.03], 2), 0.0150, 0.090, 0.004)
    P(K, "Trim", rect(-0.119, 0.119, 0.008, 0.082, 0.006), 0.0190, 0.006)
    for s in (-1, 1):
        a, b = sorted((s * 0.006, s * 0.106))
        P(K, "Under", rect(a, b, 0.014, 0.076), 0.0196, 0.002, 0.0004)
        for i in range(4):
            P(K, "Interior", small(a + 0.002, b - 0.002, 0.0195 + 0.0145 * i, 0.0245 + 0.0145 * i), 0.0225, 0.004, 0.0010)
        P(K, "Trim", small(s * 0.056 - 0.004, s * 0.056 + 0.004, 0.030, 0.062), 0.0240, 0.005, 0.0010)
    P(K, "Alu", rect(-0.146, 0.146, 0.092, 0.118, 0.003), 0.0185, 0.006, 0.0025)
    P(K, "Trim", rect(-0.108, 0.108, 0.126, 0.178, 0.004), 0.0185, 0.006)
    P(K, "GlossBlack", rect(-0.050, 0.074, 0.132, 0.147, 0.002), 0.0190, 0.003, 0.0006)
    P(K, "Trim", rect(-0.108, 0.108, 0.182, 0.236, 0.004), 0.0185, 0.006)
    P(K, "GlossBlack", rect(-0.034, 0.034, 0.190, 0.206, 0.002), 0.0190, 0.003, 0.0006)
    top = FACE.raised(0.0190)
    top.knob(K, 0.092, 0.140, 0.0075, 0.010, False)
    for s0, ks in ((0.153, np.linspace(-0.080, 0.080, 7)), (0.214, np.linspace(-0.066, 0.066, 6))):
        for k in ks:
            P(K, "Interior", small(k - 0.0095, k + 0.0095, s0, s0 + 0.0090), 0.0205, 0.003, 0.0010)
    P(K, "Trim", rect(-0.104, 0.104, 0.246, 0.304, 0.005), 0.0185, 0.006)
    P(K, "Under", small(-0.104, 0.104, 0.308, 0.312), 0.0160, 0.002, 0.0003)
    P(K, "Trim", rect(-0.100, 0.100, 0.316, 0.336, 0.004), 0.0185, 0.006)
    P(K, "Trim", rect(-0.096, 0.096, 0.344, 0.414, 0.005), 0.0175, 0.006)


def tunnel(K):
    B = rot("y", -5)
    solid(
        K,
        "Interior",
        lambda P: smin(smin(sbox(P, (-1.245, 0, 0.455), (0.44, 0.235, 0.17), 0.030, B), sbox(P, (-1.740, 0, 0.405), (0.84, 0.200, 0.18), 0.035), 0.04), sbox(P, (-1.690, 0, 0.560), (0.32, 0.160, 0.115), 0.028, rot("y", 3)), 0.02),
        (-2.18, -0.14, 0.28),
        (-1.00, 0.14, 0.65),
        0.027,
        eps=0.0034,
    )
    n = B @ np.array([0, 0, 1.0])
    c = np.array([-1.290, 0, 0.455]) + n * 0.0855
    v, t = rbox((0.200, 0.150, 0.010), 0.004, 1)
    K.add("Carbon", v @ B.T + c, t, angle=40)
    K.add("Interior", *disc(c, n, [(0.055, 0.003), (0.050, 0.022), (0.031, 0.052), (0.014, 0.074), (0.010, 0.082)], 12), angle=60)
    K.add("Trim", *disc(c, n, [(0.0085, 0.080), (0.0105, 0.108), (0.0190, 0.124), (0.0225, 0.142), (0.0195, 0.158), (0.0110, 0.165), (0, 0.166)], 12), angle=70)
    # handbrake, on the driver's side of the arm rest
    p = np.array([(-1.440, 0.062, 0.480), (-1.515, 0.062, 0.522), (-1.625, 0.062, 0.556)])
    K.add("Interior", *tube(p, 0.0135, 8), angle=60)


def steering(K):
    c = np.array([-1.206, 0.37, 0.873])
    ax = unit(np.array([-0.893, 0, 0.451]))
    up = unit(np.array([0, 0, 1.0]) - ax * ax[2])
    r = np.cross(up, ax)  # to the driver's right
    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    p = c + 0.183 * (np.cos(th)[:, None] * r + np.sin(th)[:, None] * up)
    a = np.linspace(0, 2 * np.pi, 7, endpoint=False)
    K.add("Interior", *sweep(p, np.stack([0.0175 * np.cos(a), 0.0155 * np.sin(a)], 1), ax, closed=True), angle=70)
    for d, w0, w1 in ((-4, 0.030, 0.019), (184, 0.030, 0.019), (270, 0.044, 0.030)):  # three spokes, wide at the hub
        q = np.radians(d)
        w, k = np.cos(q) * r + np.sin(q) * up, -np.sin(q) * r + np.cos(q) * up
        V = np.array([c + w * s_ + k * (e * b_) + ax * h for s_, b_, l0, l1 in ((0.050, w0, -0.034, -0.006), (0.110, 0.6 * w1 + 0.4 * w0, -0.026, -0.002), (0.176, w1, -0.008, 0.007)) for e, h in ((-1, l0), (1, l0), (0.86, l1), (-0.86, l1))])
        T = grid(3, 4, False, True)
        K.add("Interior", V, facing(V, T, V[T].mean(1) - V.reshape(3, 4, 3).mean(1)[np.minimum(T.min(1) // 4, 2)]), angle=40)
        if d != 270:  # the switches on the upper spokes
            v, t = rbox((0.050, 0.034, 0.007), 0.0025, 1)
            K.add("Trim", c + w * 0.104 + ax * 0.0005 + v[:, :1] * w + v[:, 1:2] * k + v[:, 2:] * ax, t if np.dot(np.cross(w, k), ax) > 0 else t[:, ::-1], angle=45)
    K.add("Interior", *disc(c - ax * 0.024, ax, [(0.078, -0.020), (0.077, 0.006), (0.066, 0.018), (0.040, 0.0245), (0, 0.0265)], 20), angle=60)
    dome = lambda q: np.interp(q, [0, 0.040], [0.0265, 0.0245]) - 0.024
    for mat, V, T in roundel(lambda u, v, d: c + np.reshape(u, (-1, 1)) * r + np.reshape(v, (-1, 1)) * up + np.reshape(dome(np.hypot(u, v)) + d, (-1, 1)) * ax, 0.0225, 16):
        K.add(mat, V, T, angle=40)
    K.add("Interior", *tube([c - ax * 0.03, c - ax * 0.18], 0.036, 10))
    for s in (-1, 1):  # levers behind the wheel
        K.add("Trim", *tube([c - ax * 0.075 + s * r * 0.03, c - ax * 0.062 + s * r * 0.150 + up * 0.012], 0.0065, 6), angle=60)


def lining(K, PT):
    "roof lining and pillars: the body pushed inwards, only where it can be seen; inner sides of the frames"
    F = lambda P: body(P) + 0.012
    V, T = M.iso(F, (-3.43, -0.03, 0.88), (-0.52, 0.90, 1.42), 0.030, 2)
    g = lambda P: P[:, 1]
    V, T, k = split(V, T, g)
    T = T[~side(V, T, g)]
    win = [
        (XZ, dlo, -0.009, lambda P: np.abs(P[:, 1]) > 0.42),
        (XY2, wsO, -0.008, lambda P: P[:, 0] > -1.42),
        (XY2, rsO, -0.008, lambda P: P[:, 0] < -2.50),
    ]
    for f, o_, m_, ok in win:
        h = lambda P: np.where(ok(P) & (P[:, 2] > 0.89), sdf(f(P), o_) - m_, 0.5)
        V, T, k = split(V, T, h, lock=k, snap=0.15)
        T = T[~side(V, T, h)]
    h = lambda P: P[:, 2] - np.where(P[:, 0] > -2.80, belt(P[:, 0]) + 0.004, np.interp(-P[:, 0], [2.80, 3.30], [1.006, 1.030]))
    V, T, k = split(V, T, h, lock=k, snap=0.2)
    T = T[~side(V, T, h)]
    v, t = compact(V, T)
    v, t = tidy(v, t)
    v, t, n = simplify(v, t, M.normals(F, v), eps=0.0024, maxlen=0.4, angle=40)
    K.add("Interior", v, t[:, ::-1], -M.normals(F, v), mirror=True)
    # around the side windows, with the pillar between them
    o = np.array(sg.Polygon(dlo).buffer(0.010).exterior.coords)[:-1]
    o, holes = resample(o, 70, closed=True), [resample(np.asarray(q), n, closed=True) for q, n in ((gF, 54), (gQ, 40))]
    P, T = patch(o, 0.15, holes=[(q, np.array(sg.Polygon(q).representative_point().coords[0])) for q in holes])
    V, N = surf(body, P[:, 0], P[:, 1], -0.0125)
    K.add("Interior", V, facing(V, T, -N[T].mean(1)), -N, mirror=True)
    for S, inner in ((WS, wsG), (RS, rsG)):  # and around the screens
        o, i = resample(S.O, 90, closed=True), inner.exterior
        i = np.array([i.interpolate(i.project(sg.Point(q))).coords[0][:2] for q in o])
        A, N = S.lay(o, -0.0105)
        V = np.concatenate([A, S.lay(i, -0.0105)[0]])
        T = grid(2, len(o), False, True)
        K.add("Under", V, facing(V, T, -N[T[:, 0] % len(o)]), angle=60)
    # ---- inner mirror and sun visors
    f = WS.lay(np.array([[-1.165, 0.0]]), -0.009)[0][0]
    box(K, "Trim", f - [0.072, 0, 0.052], (0.026, 0.236, 0.066), 0.011, -8, 2, 60)
    v, t = f - [0.0862, 0, 0.0540], np.array([(0, 1, 2), (0, 2, 3)])
    n = unit(np.array([-1.0, 0, -0.14]))
    u = np.array([-n[2], 0, n[0]])
    q = np.array([v + [0, y_, 0] + u * z_ for y_, z_ in ((-0.105, -0.026), (0.105, -0.026), (0.105, 0.026), (-0.105, 0.026))])
    K.add("MirrorGlass", q, facing(q, t, np.broadcast_to(n, (2, 3))), angle=20)
    K.add("Trim", *tube([f, f - [0.028, 0, 0.020], f - [0.068, 0, 0.044]], 0.008, 6))
    y = np.linspace(0.155, 0.520, 8)
    x = np.interp(y, *np.array([(b, a) for a, b in sorted(((p[0], p[1]) for p in wsO if p[1] > 0 and p[0] < -1.17), key=lambda t: t[1])]).T) - 0.012
    o = rounded(np.concatenate([np.stack([x, y], 1), [(-1.480, 0.520), (-1.455, 0.155)]]), [0.02] + [0] * 6 + [0.02, 0.03, 0.03], 4)
    P, T = patch(o, 0.09)
    V = np.stack([P[:, 0], P[:, 1], zt(body, P[:, 0], P[:, 1])], 1)
    N = M.normals(body, V)
    K.add("Interior", *withrim((V - N * 0.030, facing(V, T, -N[T].mean(1)), -N), r=0.004, depth=0.014), mirror=True)


def build(K, PT):
    seats(K)
    shell(K)
    dashboard(K)
    tunnel(K)
    steering(K)
    lining(K, PT)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    n = 0
    for f in (seats, shell, dashboard, tunnel, steering, lambda K: lining(K, PT)):
        f(K)
        m = sum(K.count().values())
        print(getattr(f, "__name__", ""), m - n, end="; ")
        n = m
    print(K.count(), n)
    pickle.dump(K, open("k_in.pkl", "wb"))
