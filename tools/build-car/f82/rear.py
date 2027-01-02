# details of the rear: lamps, the boot lid's hollow with the number plate, signs, reflectors, diffuser with its fins, four tail pipes
from front import *
from screen import RS, rs_top

TS0, TS1 = -2.3930, -1.8380  # the lamps' picture covers this field, seen at 45 degrees
TZ0, TZ1 = 0.7380, 0.9300
LEDS = (560, 401)  # a bright place of that picture of 1024 x 512, for the third brake light


def glassR(P):
    "the lamps' covers: flush with the body, bevelled along their outlines"
    q = V45r(P)
    d = np.minimum(np.abs(sdf(q, tailO)), np.abs(sdf(q, tailI)))
    return body(P) - 0.0005 + 0.0045 * (1 - ss(d, 0.002, 0.013))


def on45r(F, s, z, off=0.0):
    "points on the rear corner, given as seen from 45 degrees behind"
    s, z = np.asarray(s, float).ravel(), np.asarray(z, float).ravel()
    at = lambda t: np.stack([(s - t) * D45, (s + t) * D45 + 0 * z, z], 1)  # x + |y| = s * sqrt(2)
    t = bis(lambda t: F(at(t)), np.full(len(s), 2.2), np.full(len(s), 3.7))
    return at(t + off)


def lamps(K):
    for outline in (tailO, tailI):
        inn = inset(outline, 0.0045)
        s, T, V = lensmesh(glassR, inn, "r", (0.0035, 0.0100), 0.030)
        N = M.normals(glassR, V)
        uv = np.stack([(s[:, 0] - TS0) / (TS1 - TS0), (TZ1 - s[:, 1]) / (TZ1 - TZ0)], 1)
        K.add("TailLight", V, facing(V, T, N[T[:, 0]]), N, uv=uv, mirror=True)
        o = resample(outline, 130, closed=True)
        ln = sg.LineString(np.r_[inn, inn[:1]])
        i = np.array([ln.interpolate(ln.project(sg.Point(q))).coords[0] for q in o])
        w = o + unit(o - i) * 0.0018  # the seal's outer edge lies just below the paint
        A, B = on45r(glassR, w[:, 0], w[:, 1], -0.0024), on45r(glassR, i[:, 0], i[:, 1], 0.0002)
        n = M.normals(body, A)
        for b, face in ((B, n), (A - n * 0.014, A - A.mean(0))):
            W = np.concatenate([A, b])
            T = grid(2, len(o), False, True)
            K.add("Trim", W, facing(W, T, face[T[:, 0] % len(o)]), mirror=True, angle=60)
    P, T = patch(resample(tailU, 90, closed=True), 0.09)  # dark wall behind both
    V = on45r(body, P[:, 0], P[:, 1], -0.0135)
    K.add("Under", V, facing(V, T, np.broadcast_to([-D45, D45, 0], (len(T), 3))), mirror=True, angle=60)


_rim = recO[recO[:, 1] > 0.6720]  # the hollow's upper edge and its sides; below it runs out into the lid's lower edge
_rim = np.roll(_rim, -1 - int(np.argmax(np.linalg.norm(np.diff(np.r_[_rim, _rim[:1]], axis=0), axis=1))), 0)
RIM = sg.LineString(_rim)


def FLOOR(y, z):
    "the hollow for the number plate: a flat bottom, hollow-ground walls, a shelf below"
    y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
    x = xb(body, y, z)
    mid_ = xb(body, 0 * y, z)
    flat = np.interp(z, [0.700, 0.857], [-3.7740, -3.7540]) + 0.50 * (x - mid_)
    k = ss(z, 0.6640, 0.7040)
    d = shapely.distance(shapely.points(y.ravel(), z.ravel()), RIM).reshape(y.shape)
    w = 1 - (1 - np.clip(d / 0.024, 0, 1)) ** 2
    return x + np.maximum(flat - x, 0) * k * w


def field(F, P, T, out=0.0):
    "a surface x = F(y, z) seen from behind: places, triangles, directions"
    e = 0.0006
    V = np.stack([F(P[:, 0], P[:, 1]) - out, P[:, 0], P[:, 1]], 1)
    N = unit(np.stack([0 * P[:, 0] - 1, (F(P[:, 0] + e, P[:, 1]) - F(P[:, 0] - e, P[:, 1])) / (2 * e), (F(P[:, 0], P[:, 1] + e) - F(P[:, 0], P[:, 1] - e)) / (2 * e)], 1))
    return V, facing(V, T, N[T].sum(1)), N


bar = lambda w, h, r=0.49, n=70: resample(np.asarray(rounded([(-w, -h), (w, -h), (w, h), (-w, h)], 2 * h * r, 5), float), n, closed=True)


def lid(K):
    # ---- hollow for the number plate, all painted
    o = ccw(resample(recO, 170, closed=True))
    lines = [(resample(inset(o, d), 130, closed=True), True) for d in (0.004, 0.010, 0.018, 0.027)]
    for z in (0.7010, 0.7080, 0.7150):  # where the shelf goes over into the flat bottom
        q = np.array(sg.LineString([(-1, z), (1, z)]).intersection(sg.Polygon(inset(o, 0.032))).coords)
        lines.append((resample(q, 24), False))
    P, T = patch(o, 0.030, lines=lines, minang=12)
    i = P + 0.0006 * unit(np.array([0, 0.76]) - P)  # directions right at the edge are those of the wall
    V, T, N = field(FLOOR, P, T)
    N = field(FLOOR, i, T)[2]
    K.add("Paint", V, T, N)
    w = offring(o, -0.0016)  # under the paint around it, so that no crack shows
    A, B = (np.stack([xb(body, q[:, 0], q[:, 1]) + d, q[:, 0], q[:, 1]], 1) for q, d in ((o, 0.0), (w, 0.0010)))
    strip_ = np.concatenate([A, B])
    t = grid(2, len(o), False, True)
    K.add("Paint", strip_, facing(strip_, t, np.broadcast_to([-1.0, 0, 0], (len(t), 3))), angle=60)
    q, t = patch(bar(0.2350, 0.0030) + [0, 0.6800], 0.05)
    V, T, N = field(FLOOR, q, t, 0.0007)
    K.add("Under", V, T, N)
    # ---- number plate
    zp = 0.7570
    x0, x1 = (float(FLOOR(0.0, z_)) for z_ in (zp - 0.045, zp + 0.055))
    n = unit(np.array([[-1.0, 0, (x1 - x0) / 0.10]]))[0]
    c = np.array([0.5 * (x0 + x1) - 0.0060, 0, zp])
    v, t_ = rbox((0.0100, 0.532, 0.124), 0.0032, 1)
    B_ = np.stack([-n, (0, -1.0, 0), np.cross(-n, (0, -1.0, 0))])
    v = v @ B_
    K.add("Trim", v + c, t_ if np.linalg.det(B_) > 0 else t_[:, ::-1])
    plate(K, c + n * 0.0058, n)
    # ---- the maker's sign
    r, zs = 0.0420, 0.9300
    u, v = (r * np.outer((0.35, 0.7, 1.0), f(np.linspace(0, 2 * np.pi, 24, endpoint=False))).ravel() for f in (np.cos, np.sin))
    P = np.stack([xb(body, u, zs + v), u, zs + v], 1)
    b, c = np.polyfit(v, P[:, 0], 1)  # flat on the lid's face, which bends a little there
    n = unit(np.array([[-1.0, 0, b]]))[0]
    S = np.array([c, 0, zs])
    S = S + n * ((P - S) @ n).max()  # nothing of the paint stands above its foot
    up = np.array([n[2], 0, -n[0]])
    at = lambda u, v, d: S + np.outer(-np.asarray(u, float), (0, 1.0, 0)) + np.outer(v, up) + np.outer(np.where(np.asarray(d) < 0, 4.0, 1.0) * d, n)
    for mat, V, T in roundel(at, r):
        K.add(mat, V, T, angle=40)

    # ---- lettering on the right: three slanting stripes, M and 4
    def on_lid(y0, z0):
        def at(u, v, d):
            yy, zz = y0 - np.asarray(u, float), z0 + np.asarray(v, float)
            return np.stack([xb(body, yy, zz) - np.asarray(d, float), yy, zz], 1)

        return at

    h, at = 0.0260, on_lid(-0.3320, 0.8840)
    for i, mat in enumerate(("BadgeSky", "BadgeBlue", "BadgeRed")):
        u0 = 0.0066 * i
        q = np.array([(u0, 0.0), (u0 + 0.0066, 0.0), (u0 + 0.0066 + 0.0104, h), (u0 + 0.0104, h)])
        q = resample(q, 24, closed=True)
        V = np.concatenate([at(q[:, 0], q[:, 1], 0 * q[:, 0] + d) for d in (-0.002, 0.0022)])
        K.add(mat, V, facing(V, grid(2, 24, False, True), (V[grid(2, 24, False, True)].mean(1) - V.mean(0))), angle=30)
        V = V[24:]
        K.add(mat, V, facing(V, fill(q), np.broadcast_to([-1.0, 0, 0], (len(fill(q)), 3))), angle=60)
    lettering(K, LETTERS, "M4", on_lid(-0.3320 - 0.0225, 0.8840), h, gap=0.16, stroke=0.20, rise=0.0024, foot=0.002)


# letters for the lettering, see kit.py: slanting
_lean = lambda *p: [(x + 0.40 * y, y) for x, y in p]
LETTERS = {
    "M": (1.62, [_lean((0.10, 0.0), (0.10, 0.90), (0.66, 0.16), (1.22, 0.90), (1.22, 0.0))]),
    "4": (1.30, [_lean((0.84, 0.0), (0.84, 0.92), (0.10, 0.27), (1.10, 0.27))]),
}

EDGE = lambda y: np.interp(np.abs(y), [0, 0.150, 0.250, 0.330, 0.370, 0.400, 0.430, 0.455, 0.478, 0.500], [0.3820, 0.3800, 0.3775, 0.3730, 0.3680, 0.3590, 0.3390, 0.3170, 0.2960, 0.2700])  # lower edge of the painted bumper, like insO
PIPES = (0.3570, 0.2590)


def diffuser(K):
    y = np.r_[-np.array([0.4740, 0.4640, 0.4550, 0.4300, 0.4000, 0.3700, 0.3300]), np.linspace(-0.28, 0.28, 15)]
    y = np.r_[y, -y[:7][::-1]]
    z = EDGE(y)
    x = xb(bumper, y, z)
    # ---- a rounded painted edge, then the black part: first a hollow above the pipes, in the middle a slope with fins
    A = np.stack([x, y, z], 1)
    B, C, D = A + [0.0010, 0, -0.0030], A + [0.0060, 0, -0.0052], A + [0.0260, 0, -0.0030]
    V = np.concatenate([A, B, C])
    T = grid(3, len(y))
    K.add("Paint", V, facing(V, T, np.broadcast_to([-0.6, 0, -1.0], (len(T), 3))), angle=80)
    strip(K, "Trim", C, D, (-0.3, 0, -1.0), mirror=False)
    k = np.abs(y) < 0.4400
    y, z, D = y[k], z[k], D[k]
    E = np.stack([np.minimum(D[:, 0] + 0.085, -3.690), y, z - 0.012], 1)
    strip(K, "Trim", D, E, (-0.3, 0, -1.0), mirror=False)
    F_ = np.stack([E[:, 0] + 0.010, y, np.interp(np.abs(y), [0.30, 0.43], [0.212, 0.285])], 1)
    strip(K, "Under", E, F_, (-1.0, 0, 0), mirror=False)
    # the middle part
    w = 0.2050
    yy = np.linspace(-w, w, 13)
    rows = [(0.014, -0.006), (0.017, -0.030), (0.040, -0.085), (0.082, -0.146), (0.090, -0.150)]
    xm = xb(bumper, yy, EDGE(yy))
    R = [np.stack([xm + dx, yy, EDGE(yy) + dz], 1) for dx, dz in rows]
    V = np.concatenate(R)
    T = grid(len(R), len(yy))
    K.add("Trim", V, facing(V, T, np.broadcast_to([-1.0, 0, -0.3], (len(T), 3))), angle=40)
    for s in (0, -1):  # its two sides
        q = np.array([r[s] for r in R])
        b = q * [0, 1, 1] + [-3.692, 0, 0]
        V = np.concatenate([q, b])
        T = grid(2, len(q))
        K.add("Trim", V, facing(V, T, np.broadcast_to([0, 1.0 if s else -1.0, 0], (len(T), 3))), angle=40)
    for yf in (0.0580, 0.1560):  # fins, deeper towards the front
        for sg_ in (1, -1):
            x0 = float(xb(bumper, yf, EDGE(yf)))
            p = np.array([(x0 + 0.010, EDGE(yf) - 0.034), (x0 + 0.018, 0.2860), (x0 + 0.030, 0.2420), (x0 + 0.040, 0.2340), (x0 + 0.120, 0.2160), (x0 + 0.150, 0.2400), (x0 + 0.060, 0.3100)])
            o = resample(p, 40, closed=True)
            V = np.concatenate([np.stack([o[:, 0], 0 * o[:, 0] + sg_ * yf + d, o[:, 1]], 1) for d in (-0.0035, 0.0035)])
            T = grid(2, 40, False, True)
            K.add("Trim", V, facing(V, T, (V[T].mean(1) - V.mean(0)) * [1, 0, 1]), angle=30)
            t = fill(ccw(o))
            for d in (-0.0035, 0.0035):
                v = np.stack([o[:, 0], 0 * o[:, 0] + sg_ * yf + d, o[:, 1]], 1)
                t = fill(o) if sg.Polygon(o).exterior.is_ccw else fill(o[::-1])
                v = v if sg.Polygon(o).exterior.is_ccw else v[::-1]
                K.add("Trim", v, facing(v, t, np.broadcast_to([0, np.sign(d), 0], (len(t), 3))), angle=30)
    # ---- four tail pipes
    ax = unit(np.array([-1.0, 0, -0.030]))
    for yp in PIPES:
        c = np.array([-3.8260 if yp > 0.3 else -3.8320, yp, 0.2930])
        r = 0.0400
        K.add("Chrome", *disc(c, ax, [(r - 0.0010, -0.130), (r, -0.060), (r + 0.0008, -0.0040), (r + 0.0002, 0.0), (r - 0.0022, 0.0), (r - 0.0032, -0.0040), (r - 0.0036, -0.050)], 36), angle=40, mirror=True)
        K.add("Under", *disc(c, ax, [(r - 0.0036, -0.050), (r - 0.0050, -0.170), (0, -0.171)], 24), angle=60, mirror=True)


def corners(K):
    F = lambda P: bumper(P) + hollow_(P)
    # ---- reflectors
    o = ccw(resample(np.asarray(rounded([(0.6950, 0.4625), (0.4870, 0.4675), (0.5020, 0.4475), (0.6930, 0.4435)], 0.003, 3), float), 90, closed=True))
    P, T = patch(o, 0.030)
    at = lambda q, d: (lambda V: V + M.normals(F, V) * d)(np.stack([xb(F, q[:, 0], q[:, 1]), q[:, 0], q[:, 1]], 1))
    V = at(P, 0.0022)
    K.add("Reflector", V, facing(V, T, np.broadcast_to([-1.0, 0.3, 0], (len(T), 3))), angle=60, mirror=True)
    strip_ = np.concatenate([at(o, 0.0022), at(o, -0.0010)])
    T = grid(2, len(o), False, True)
    K.add("Reflector", strip_, facing(strip_, T, (strip_[T].mean(1) - strip_.mean(0)) * [0, 1, 1]), angle=40, mirror=True)
    # ---- parking sensors and the cover of the towing eye
    for c in ((-3.7190, 0.6840, 0.5670), (-3.8560, 0.3210, 0.5810)):
        for s in (1, -1):
            S = M.project_on(bumper, np.array([c]), 6)
            n = M.normals(bumper, S)[0] * [1, s, 1]
            S = S[0] * [1, s, 1]
            K.add("Under", *disc(S, n, [(0.0112, -0.001), (0.0110, 0.0004), (0.0094, 0.0005)], 18), angle=60)
            K.add("Paint", *disc(S, n, [(0.0094, 0.0001), (0.0090, 0.0010), (0.0060, 0.0014), (0, 0.0015)], 18), angle=50)
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    q = np.array([0.3000, 0.5080]) + 0.0260 * np.stack([np.cos(a), np.sin(a)], 1)
    P = np.stack([xb(bumper, q[:, 0], q[:, 1]), q[:, 0], q[:, 1]], 1)
    n = M.normals(bumper, P)
    V, T = sweep(P + n * 0.0002, np.array([(-0.0007, -0.001), (0.0007, -0.001), (0.0007, 0.0002), (-0.0007, 0.0002)]), n, closed=True)
    K.add("Under", V * [1, -1, 1], T[:, ::-1], angle=30)


def third(K):
    "third brake light: behind the glass at the upper edge of the rear window, just below its dark border"
    y = np.linspace(-0.135, 0.135, 7)
    row = lambda d, w, off: RS.lay(np.stack([rs_top(y * w) - d, y * w], 1), off)[0]
    V = np.concatenate([row(0.052, 1, -0.009), row(0.066, 1, -0.009)])
    T = grid(2, len(y))
    out = np.broadcast_to([-0.5, 0, 1.0], (len(T), 3))
    K.add("TailLight", V, facing(V, T, out), uv=np.tile(np.array(LEDS) / [1024, 512], (len(V), 1)), angle=40)
    V = np.concatenate([row(0.048, 1.04, -0.030), row(0.048, 1.04, -0.0095), row(0.071, 1.04, -0.0095), row(0.071, 1.04, -0.030)])
    T = grid(4, len(y))
    m = V[T].mean(1)
    K.add("Trim", V, facing(V, T, m - RS.lay(np.stack([rs_top(m[:, 1]) - 0.060, m[:, 1]], 1), -0.022)[0]), angle=40)


def build(K, PT):
    lamps(K)
    third(K)
    lid(K)
    diffuser(K)
    corners(K)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_rear.pkl", "wb"))
