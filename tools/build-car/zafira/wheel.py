# one wheel in its own frame: x forward, y outwards, z up, origin at the hub. 205/55 R16 on a steel rim with the 1.6's silver
# cover: five broad spokes, deep openings between them, a pocket for each bolt. Measured in two photographs, straightened with
# the cameras found for them.
import sys, pickle
from turned import *

R0 = 0.3160
# section (radius, y): bead, bulged side wall, rounded shoulder
WALL = [
    (0.2175, -0.0880),
    (0.2235, -0.0925),
    (0.2310, -0.0955),
    (0.2360, -0.0982),
    (0.2510, -0.1012),
    (0.2670, -0.1025),
    (0.2820, -0.1015),
    (0.2945, -0.0977),
    (0.3040, -0.0915),
    (0.3105, -0.0840),
]
CROWN = lambda y: 0.3160 - 0.42 * y * y
TREAD = 0.0745
GROOVES = [(g, 0.0050, 0.0038, 0.0066) for g in (-0.0440, -0.0150, 0.0150, 0.0440)]

LIP = 0.0905  # y of the cover's outer edge
RC = 0.2205  # its radius: it covers the flange of the rim
P5 = 2 * np.pi / 5
DEEP = 0.030


def ss(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def level(P):
    "height of the cover's face: it rises from the cap to the outer ends of the spokes and falls to the edge; spokes are crowned"
    r = np.hypot(P[:, 0], P[:, 1])
    a = np.arctan2(P[:, 0], P[:, 1])  # from the top, where a spoke is
    h = -0.0042 + 0.0125 * ss(r, 0.045, 0.200) - 0.0083 * ss(r, 0.2015, 0.2175)
    return LIP + h - 0.0075 * ss(r, 0.070, 0.150) * (1 - ss(r, 0.195, 0.212)) * (1 - np.cos(5 * a)) / 2


# half an opening: degrees away from its middle line and radius, from the end at the cap to the outer corner
FACE = [(0, 0.0950), (9.5, 0.0975), (16.5, 0.1060), (21.5, 0.1210), (24.8, 0.1400), (26.4, 0.1600), (27.2, 0.1800), (27.9, 0.1960), (28.6, 0.2090)]
FLOOR = [(0, 0.1200), (7.0, 0.1225), (13.0, 0.1310), (17.8, 0.1450), (20.8, 0.1630), (22.4, 0.1800), (23.2, 0.1930), (23.8, 0.2030)]


def window(half, corner, n=48):
    "outline of an opening, around the line that points up; starts at its end near the cap"
    from scipy.interpolate import splev, splprep

    a, r = np.radians([q[0] for q in half]), np.array([q[1] for q in half])
    p = np.stack([r * np.sin(a), r * np.cos(a)], 1)
    k, _ = splprep(np.concatenate([p[:0:-1] * [-1, 1], p]).T, s=0)
    q = np.stack(splev(np.linspace(0, 1, 120), k), 1)
    b = np.linspace(a[-1], -a[-1], 9)[1:-1]
    q = np.concatenate([q, r[-1] * np.stack([np.sin(b), np.cos(b)], 1)])
    rad = np.zeros(len(q))
    rad[[0, 119]] = corner
    # the corner needs long neighbours to be rounded
    keep = np.ones(len(q), bool)
    keep[1:9] = keep[111:119] = False
    keep[[120, -1]] = False
    q = resample(rounded(q[keep], rad[keep], 6), 600, closed=True)
    return resample(np.roll(q, -int(np.argmin(np.hypot(q[:, 0] * 3, q[:, 1]))), 0), n, closed=True)


def turned_by(p, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c], 1)


def grown(p, d):
    "the outline moved outwards by d"
    import shapely.geometry as sg

    q = np.array(sg.Polygon(p).buffer(d, join_style=1, quad_segs=8).exterior.coords)[:-1]
    q = q if sg.Polygon(q).exterior.is_ccw == sg.Polygon(p).exterior.is_ccw else q[::-1]
    i = np.argmin(np.hypot(*(q - p[0]).T))
    return resample(np.roll(q, -i, 0), len(p), closed=True)


def lift(p, y):
    return np.stack([p[:, 0], np.broadcast_to(y, len(p)), p[:, 1]], 1)


def bands(rings):
    "strips between closed rows of the same number of points"
    m = len(rings[0])
    return np.concatenate(rings), grid(len(rings), m, False, True)


def circle(r, n, c=(0, 0)):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.sin(a), c[1] + r * np.cos(a)], 1)


def weld(L):
    V = np.concatenate([v for v, _ in L])
    n = np.r_[0, np.cumsum([len(v) for v, _ in L])]
    T = np.concatenate([t + k for (_, t), k in zip(L, n)])
    _, i, inv = np.unique(np.round(V / 2e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    T = inv.reshape(-1)[T]
    ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])
    return V[i], T[ok]


def turnpart(K, mat, prof, n, angle, inner=False, at=(0, 0)):
    V, T = revolve(prof, n, "y")
    a = V[T]
    d = np.gradient(np.asarray(prof, float), axis=0)
    c = a.mean(1)
    # outwards: away from the axis and from the inside of the profile, which runs from the outside in
    f = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    j = np.minimum(T.min(1) % len(prof), len(prof) - 2)
    e = np.diff(np.asarray(prof, float), axis=0)[j]
    rad = unit(c * [1, 0, 1])
    want = rad * e[:, 1:] + np.array([0, 1.0, 0]) * -e[:, :1]
    want = -want if inner else want
    bad = (f * want).sum(1) < 0
    T = T.copy()
    T[bad] = T[bad][:, ::-1]
    K.add(mat, V + [at[0], 0, at[1]], T, angle=angle)


def build(K):
    sec = tyre(K, WALL, CROWN, TREAD, GROOVES, 48)
    print("section of the tyre %.4f m, side wall %.4f" % (sec, np.linalg.norm(np.diff(WALL, axis=0), axis=1).sum()))
    # ---- the cover: face, rounded edges and walls of the openings, pockets of the bolts
    W0 = window(FACE, 0.0060)
    W1 = window(FLOOR, 0.0080)
    pocket = rounded([(-0.0142, 0.0445), (0.0142, 0.0445), (0.0132, 0.0720), (0.0085, 0.0985), (-0.0085, 0.0985), (-0.0132, 0.0720)], [0.007, 0.007, 0.04, 0.006, 0.006, 0.04], 3)
    pocket = resample(np.roll(pocket, 0, 0), 26, closed=True)
    parts, holes, L = [], [], []
    for i in range(5):
        a = (i + 0.5) * P5
        w0, w1 = turned_by(W0, a), turned_by(W1, a)
        g1, g2 = turned_by(grown(W0, 0.0042), a), turned_by(grown(W0, 0.0014), a)
        rows = [lift(g1, level(g1)), lift(g2, level(g2) - 0.0006), lift(w0, level(w0) - 0.0030)]
        y0 = level(w0) - 0.0030
        y1 = LIP - DEEP
        for t, s in ((0.30, 0.22), (0.66, 0.58), (1.0, 1.0)):
            p = w0 + (w1 - w0) * s
            rows.append(lift(p, y0 + (y1 - y0) * t))
        V, T = bands(rows)
        m = V[T].mean(1)
        c = lift(turned_by(np.array([[0, 0.160]]), a), 0.0)[0]
        inn = (c - m) * [1, 0, 1]
        L.append((V, facing(V, T, unit(inn) * 0.8 + [0, 0.35, 0])))
        holes.append((g1, turned_by(np.array([[0, 0.160]]), a)[0]))
        # bolt pocket
        b = i * P5
        q0, q1, q2 = (turned_by(p, b) for p in (grown(pocket, 0.0022), pocket, grown(pocket, -0.0016)))
        rr = np.hypot(q2[:, 0], q2[:, 1])
        down = np.interp(rr, [0.046, 0.066, 0.098], [0.0150, 0.0130, 0.0035])
        rows = [lift(q0, level(q0)), lift(q1, level(q1) - 0.0014), lift(q2, level(q2) - down)]
        V, T = bands(rows)
        m = V[T].mean(1)
        c = turned_by(np.array([[0, 0.068]]), b)[0]
        L.append((V, facing(V, T, unit((np.array([c[0], 0, c[1]]) - m) * [1, 0, 1]) * 0.8 + [0, 0.35, 0])))
        holes.append((q0, c))
        # its floor, with the hole for the bolt
        hc = turned_by(np.array([[0, 0.0580]]), b)[0]
        co = circle(0.0088, 14, hc)
        P, T = patch(q2, None, holes=[(co, hc)])
        r = np.hypot(P[:, 0], P[:, 1])
        V = lift(P, level(P) - np.interp(r, [0.046, 0.066, 0.098], [0.0150, 0.0130, 0.0035]))
        K.add("Silver", V, outward(V, T), angle=40)
        yb = LIP - 0.0185
        turnpart(K, "Under", [(0.0088, yb + 0.0030), (0.0086, yb - 0.012), (0, yb - 0.012)], 14, 35, inner=True, at=hc)
        turnpart(K, "Trim", [(0.0074, yb - 0.012), (0.0074, yb - 0.0025), (0.0060, yb - 0.0006), (0, yb - 0.0002)], 6, 25, at=hc)
    out, cap = circle(0.2160, 75), circle(0.0372, 30)
    P, T = patch(out, 0.021, holes=holes + [(cap, (0, 0))])
    V = lift(P, level(P))
    L.append((V, outward(V, T)))
    # outer edge
    rows = [lift(out, level(out))] + [lift(circle(r, 75), LIP + y) for r, y in ((0.2188, -0.0008), (0.2203, -0.0026), (0.2207, -0.0060), (0.2200, -0.0120))]
    V, T = bands(rows)
    m = V[T].mean(1)
    L.append((V, facing(V, T, unit(m * [1, 0, 1]) + [0, 0.6, 0])))
    V, T = weld(L)
    K.add("Silver", V, T, angle=44)
    # ---- cap with the maker's sign, set in a groove
    y = LIP - 0.0042
    turnpart(K, "Silver", [(0.0372, y), (0.0367, y - 0.0012), (0.0361, y - 0.0012), (0.0357, y + 0.0002), (0.0345, y + 0.0014), (0.0290, y + 0.0028), (0.0150, y + 0.0038), (0, y + 0.0040)], 30, 40)
    dome = lambda r: np.interp(r, [0, 0.0150, 0.0290, 0.0345], [y + 0.0040, y + 0.0038, y + 0.0028, y + 0.0014])
    for V, T in ring_and_flash(lambda u, v, d: np.stack([-u, dome(np.hypot(u, v)) + d, v], 1), 0.0200, 0.0032, 0.0016, 0.0008, 30, 2):
        K.add("Chrome", V, T, angle=50)
    # ---- behind the cover: the black steel wheel, and the rim as seen from the inside
    yb = LIP - DEEP - 0.006
    turnpart(K, "Under", [(0.2100, yb + 0.004), (0.1900, yb - 0.004), (0.1500, yb + 0.002), (0.1000, yb - 0.006), (0.0500, yb)], 30, 60)
    turnpart(K, "Trim", [(0.2215, -0.0930), (0.2185, -0.0900), (0.2080, -0.0760), (0.2010, -0.0560), (0.1800, -0.0300), (0.1790, 0.0100), (0.1950, 0.0350)], 40, 40, inner=True)
    turnpart(K, "Trim", [(0.1950, 0.0350), (0.1700, 0.0400), (0.1300, 0.0250), (0.0800, 0.0300), (0.0750, 0.0000), (0.0350, -0.0050), (0, -0.0050)], 30, 40, inner=True)
    return sec


def brake(K, front=True):
    R = 0.140 if front else 0.132
    turnpart(K, "Disc", [(R, -0.0240), (R, -0.0020), (0.0700, -0.0020), (0.0680, 0.0200), (0.0300, 0.0200)], 24, 35)
    turnpart(K, "Disc", [(R, -0.0240), (0.0700, -0.0240), (0.0680, -0.0300), (0.0300, -0.0300)], 24, 35, inner=True)


def caliper(K, front=True):
    "a plain sliding caliper; the cover hides nearly all of it"
    R = 0.140 if front else 0.132
    a = np.radians(80 if front else -80)
    V, T = rbox((0.036, 0.074, 0.120 if front else 0.092), 0.010, 1)
    c, s = np.cos(a - np.pi / 2), np.sin(a - np.pi / 2)
    V = V + [R - 0.012, -0.014, 0]
    V = np.stack([V[:, 0] * c + V[:, 2] * s, V[:, 1], -V[:, 0] * s + V[:, 2] * c], 1)
    K.add("Alu", V, T, angle=30)


if __name__ == "__main__":
    out = {}
    for nm, fr in (("F", True), ("R", False)):
        if fr:
            s = Kit()
            build(s)
            out["spin"] = s
        d = Kit()
        brake(d, fr)
        c = Kit()
        caliper(c, fr)
        out["disc" + nm] = d
        out["cal" + nm] = c
    for k, v in out.items():
        print(k, v.count(), sum(v.count().values()))
    pickle.dump(out, open("k_wheel.pkl", "wb"))
