# details of the rear: lamps, spoiler lip, grip strip above the number plate's hollow, sign, lettering, lock, black insert, exhaust
from front import *

TS0, TS1 = -2.3100, -1.8800  # the lamps' picture covers this field, seen at 45 degrees
TZ0, TZ1 = 0.6890, 0.9040
LEDS = (490, 342)  # a bright place of that picture of 1024 x 512, for the third brake light


def glassR(P):
    "the lamps' covers: flush with the body, bevelled along their outlines"
    q = V45r(P)
    d = np.minimum(np.abs(sdf(q, tailO)), np.abs(sdf(q, tailI)))
    return U(P) - 0.0005 + 0.0045 * (1 - ss(d, 0.002, 0.013))


def on45r(F, s, z, off=0.0):
    "points on the rear corner, given as seen from 45 degrees behind"
    s, z = np.asarray(s, float).ravel(), np.asarray(z, float).ravel()
    at = lambda t: np.stack([(s - t) * D45, (s + t) * D45 + 0 * z, z], 1)  # x + |y| = s * sqrt(2)
    t = bis(lambda t: F(at(t)), np.full(len(s), 1.6), np.full(len(s), 3.6))
    return at(t + off)


def lamps(K):
    for outline in (tailO, tailI):
        inn = inset(outline, 0.0045)
        s, T, V = lensmesh(glassR, inn, "r", (0.0035, 0.0100), 0.030)
        N = M.normals(glassR, V)
        uv = np.stack([(s[:, 0] - TS0) / (TS1 - TS0), (TZ1 - s[:, 1]) / (TZ1 - TZ0)], 1)
        K.add("TailLight", V, facing(V, T, N[T[:, 0]]), N, uv=uv, mirror=True)
        o = resample(outline, 120, closed=True)
        ln = sg.LineString(np.r_[inn, inn[:1]])
        i = np.array([ln.interpolate(ln.project(sg.Point(q))).coords[0] for q in o])
        w = o + unit(o - i) * 0.0018  # the seal's outer edge lies just below the paint
        A, B = on45r(glassR, w[:, 0], w[:, 1], -0.0024), on45r(glassR, i[:, 0], i[:, 1], 0.0002)
        n = M.normals(lambda P: U(P, True), A)
        for b, face in ((B, n), (A - n * 0.014, A - A.mean(0))):
            W = np.concatenate([A, b])
            T = grid(2, len(o), False, True)
            K.add("Trim", W, facing(W, T, face[T[:, 0] % len(o)]), mirror=True, angle=60)
    P, T = patch(resample(tailU, 90, closed=True), 0.09)  # dark wall behind both
    V = on45r(U, P[:, 0], P[:, 1], -0.0135)
    K.add("Under", V, facing(V, T, np.broadcast_to([-D45, D45, 0], (len(T), 3))), mirror=True, angle=60)


ends = lambda y, a, b: np.sqrt(np.clip((b - np.abs(y)) / (b - a), 0, 1) * (2 - np.clip((b - np.abs(y)) / (b - a), 0, 1)))  # 1 up to a, round to 0 at b


_gap = PchipInterpolator([3.050, 3.068, 3.085, 3.104, 3.150, 3.194, 3.284, 3.373, 3.463, 3.492, 3.513, 3.535, 3.560], [0.6440, 0.6448, 0.6410, 0.6365, 0.6325, 0.6305, 0.6262, 0.6208, 0.6135, 0.6070, 0.5985, 0.5885, 0.5830])
BOOT = np.stack([-np.linspace(3.050, 3.560, 60), _gap(np.linspace(3.050, 3.560, 60))], 1)  # the gap beside the lid: it goes on from the window's edge


def lip(K):
    "the small spoiler lip: it grows out of the lid's rear edge over the full width and ends at the gaps on both sides"

    def edge(y):  # where lid and face would meet without a rounding
        x = xb(U, y, 0 * y + 0.9700)
        for _ in range(8):
            x = 0.5 * (x + back_x(lid_z(x, y), y))
        return x

    E = 0.5800  # half as wide as the lid at its rear edge
    t = np.r_[1, 0.9965, 0.990, 0.978, 0.960, 0.930, np.linspace(0.888, 0, 16)]
    t = np.r_[t, -t[::-1][1:]]
    e = 0.45 + 0.55 * ss((1 - np.abs(t)) * E, 0, 0.055)  # lower at its ends
    top = np.array([(0.085, -0.0007), (0.066, 0.0003), (0.050, 0.0008), (0.036, 0.0016), (0.024, 0.0028), (0.013, 0.0044), (0.004, 0.0060), (-0.0030, 0.0072), (-0.0062, 0.0074), (-0.0083, 0.0064), (-0.0093, 0.0044), (-0.0094, 0.0018)])
    low = np.array([(-0.0094, 0.0018), (-0.0083, -0.0045), (-0.0070, -0.0100), (-0.0064, -0.0118), (-0.0054, -0.0128)])
    x0 = float(edge(np.array([E]))[0])
    G, N = [], []
    for dx, h in top:
        y = t * (E if dx < 0.006 else float(_gap(-(x0 + dx))) - 0.0020)
        x = edge(y) + max(dx, 0)
        G.append(np.stack([x + (dx * e if dx < 0 else 0), y, lid_z(x, y) + h * (e if h > 0 else 1)], 1))
        N.append(unit(np.stack([-(lid_z(x + 1e-3, y) - lid_z(x - 1e-3, y)) / 2e-3, -(lid_z(x, y + 1e-3) - lid_z(x, y - 1e-3)) / 2e-3, 0 * y + 1], 1)))
    G, F = np.stack(G, 1), np.stack(N, 1)
    N = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1))
    N = unit(N * np.sign((N * [-0.3, 0, 1]).sum(-1, keepdims=True)))
    N[:, :2] = F[:, :2]  # it leaves the lid with the lid's own reflections
    N[:, 2] = unit(N[:, 1] + N[:, 3])
    T = grid(len(t), len(top))
    K.add("Paint", G.reshape(-1, 3), facing(G.reshape(-1, 3), T, N.reshape(-1, 3)[T[:, 0]]), N.reshape(-1, 3))
    y = t * E
    x = edge(y)
    z = lid_z(x, y)
    zu = z - 0.0135 * e
    B = [np.stack([x + dx * e, y, z + h * e], 1) for dx, h in low] + [np.stack([xb(U, y, zu) + 0.003, y, zu], 1)]
    B = np.stack(B, 1)
    T = grid(len(t), B.shape[1])
    V = B.reshape(-1, 3)
    K.add("Paint", V, facing(V, T, np.broadcast_to([-1.0, 0, -0.5], (len(T), 3))), angle=30)
    for i in (0, len(t) - 1):  # its two ends
        q = np.concatenate([G[i], B[i, 1:]])
        inn = np.concatenate([np.stack([G[i, :, 0], G[i, :, 1], zt(U, G[i, :, 0].clip(x[i] + 0.012), G[i, :, 1]) - 0.004], 1), np.stack([xb(U, B[i, 1:, 1], B[i, 1:, 2]) + 0.004, B[i, 1:, 1], B[i, 1:, 2]], 1)])
        V = np.concatenate([q, inn])
        T = grid(2, len(q))
        K.add("Paint", V, facing(V, T, np.broadcast_to([0, np.sign(t[i]), 0], (len(T), 3))), angle=30)


GT = lambda y: np.interp(np.abs(y), [0, 0.05, 0.10, 0.15, 0.20, 0.2425, 0.28, 0.315, 0.345, 0.365, 0.376, 0.3815], [0.8783, 0.8781, 0.8774, 0.8760, 0.8742, 0.8718, 0.8692, 0.8656, 0.8612, 0.8565, 0.8515, 0.8460])
GB = lambda y: np.interp(np.abs(y), [0, 0.340, 0.366, 0.376, 0.3815], [0.8372, 0.8375, 0.8388, 0.8415, 0.8455])
FLOOR = lambda y, z: xb(U, y, z) + 0.008 + 0.55 * (xb(U, 0 * np.asarray(y) + 0.290, z) - xb(U, y, z))  # bottom of the hollow: flatter than the lid


def lid(K):
    # ---- hollow for the number plate: sloping walls and a flat bottom, all painted
    o = ccw(resample(recO, 150, closed=True))
    a, b, c = o, offring(o, 0.0016), inset(o, 0.0125)
    ln = sg.LineString(np.r_[c, c[:1]])
    c = np.array([ln.interpolate(ln.project(sg.Point(q))).coords[0] for q in b])
    G = [np.stack([xb(U, a[:, 0], a[:, 1]), a[:, 0], a[:, 1]], 1), np.stack([xb(U, b[:, 0], b[:, 1]) + 0.0016, b[:, 0], b[:, 1]], 1), np.stack([FLOOR(c[:, 0], c[:, 1]), c[:, 0], c[:, 1]], 1)]
    V = np.concatenate(G)
    T = grid(3, len(o), False, True)
    f = np.concatenate([np.zeros((len(o), 1)), np.array([0, 0.755]) - o], 1) - [0.3, 0, 0]
    K.add("Paint", V, facing(V, T, f[T[:, 0] % len(o)]), angle=46)
    P, T = patch(resample(inset(o, 0.0110), 110, closed=True), 0.055)  # reaches a little below the walls
    V = np.stack([FLOOR(P[:, 0], P[:, 1]), P[:, 0], P[:, 1]], 1)
    K.add("Paint", V, facing(V, T, np.broadcast_to([-1.0, 0, 0], (len(T), 3))), angle=60)
    # ---- grip strip above it: rounded on top, a sharp lower edge, dark below
    y = np.r_[0.3815, 0.3795, 0.376, 0.370, 0.360, 0.345, 0.325, np.linspace(0.30, 0, 11)]
    y = np.r_[y, -y[::-1][1:]]
    e = ends(y, 0.345, 0.3815)
    t = np.array([1.0, 0.95, 0.84, 0.66, 0.44, 0.22, 0.07, 0.0])
    d = np.array([-0.0012, 0.0045, 0.0092, 0.0126, 0.0146, 0.0152, 0.0144, 0.0120])
    lo, hi = GB(y), GT(y)
    z = lo[:, None] + (hi - lo)[:, None] * t
    Y = np.repeat(y[:, None], len(t), 1)
    X = xb(U, Y, z) - (d + 0.0012) * e[:, None] + 0.0012
    V = np.stack([X, Y, z], -1).reshape(-1, 3)
    T = grid(len(y), len(t))
    K.add("Paint", V, facing(V, T, np.broadcast_to([-1.0, 0, 0.1], (len(T), 3))), angle=50)
    A = np.stack([X[:, -1], y, lo], 1)
    B = np.stack([xb(U, y, lo) + 0.020, y, lo + 0.0010], 1)
    V = np.concatenate([A, B])
    T = grid(2, len(y))
    K.add("Paint", V, facing(V, T, np.broadcast_to([0, 0, -1.0], (len(T), 3))), angle=50)
    # ---- number plate in the hollow
    zp = 0.7600
    x0, x1 = (float(FLOOR(0.0, z_)) for z_ in (zp - 0.055, zp + 0.055))
    n = unit(np.array([[-1.0, 0, (x1 - x0) / 0.11]]))[0]
    c = np.array([0.5 * (x0 + x1) - 0.0060, 0, zp])
    v, t_ = rbox((0.0100, 0.532, 0.124), 0.0032, 1)
    B_ = np.stack([-n, (0, -1.0, 0), np.cross(-n, (0, -1.0, 0))])
    v = v @ B_
    K.add("Trim", v + c, t_ if np.linalg.det(B_) > 0 else t_[:, ::-1])
    plate(K, c + n * 0.0058, n)
    # ---- the maker's sign
    u, v = (0.0390 * np.outer((0.35, 0.7, 1.0), f(np.linspace(0, 2 * np.pi, 24, endpoint=False))).ravel() for f in (np.cos, np.sin))
    P = np.stack([xb(U, u, 0.9290 + v), u, 0.9290 + v], 1)
    b, c = np.polyfit(v, P[:, 0], 1)  # flat on the lid's face, which bends a little there
    n = unit(np.array([[-1.0, 0, b]]))[0]
    S = np.array([c, 0, 0.9290])
    S = S + n * ((P - S) @ n).max()  # nothing of the paint stands above its foot
    up = np.array([n[2], 0, -n[0]])
    at = lambda u, v, d: S + np.outer(-np.asarray(u, float), (0, 1.0, 0)) + np.outer(v, up) + np.outer(np.where(np.asarray(d) < 0, 4.0, 1.0) * d, n)
    for mat, V, T in roundel(at, 0.0390):
        K.add(mat, V, T, angle=40)

    # ---- lettering on the right
    def on_lid(y0, z0):
        def at(u, v, d):
            yy, zz = y0 - np.asarray(u, float), z0 + np.asarray(v, float)
            return np.stack([xb(U, yy, zz) - np.asarray(d, float), yy, zz], 1)

        return at

    lettering(K, LETTERS, "330 Ci", on_lid(-0.3270, 0.8745), 0.0212, gap=0.15, stroke=0.21, rise=0.0024, foot=0.002)
    # ---- lock beside the lamp
    c = np.array([float(xb(U, -0.3370, 0.7905)), -0.3370, 0.7905])
    n = M.normals(lambda P: U(P * [1, -1, 1], True), c[None])[0] * [1, 1, 1]
    K.add("Trim", *disc(c, n, [(0.0198, -0.002), (0.0198, 0.0012), (0.0180, 0.0028), (0.0140, 0.0026), (0.0126, 0.0008)], 26), angle=45)
    K.add("Chrome", *disc(c, n, [(0.0128, 0.0006), (0.0122, 0.0022), (0.0110, 0.0026), (0, 0.0026)], 22), angle=45)
    v, t_ = rbox((0.0010, 0.0022, 0.0095), 0.0003, 1)
    K.add("Under", v + c + n * 0.0028, t_)


# letters for the lettering, see kit.py: wide and square
LETTERS = {
    "3": (1.98, [[(0.06, 0.895), (1.66, 0.895), (1.87, 0.77), (1.87, 0.63), (1.68, 0.50), (1.87, 0.37), (1.87, 0.23), (1.66, 0.105), (0.06, 0.105)], [(0.46, 0.50), (1.72, 0.50)]]),
    "0": (1.98, [[(0.32, 0.105), (0.105, 0.24), (0.105, 0.76), (0.32, 0.895), (1.66, 0.895), (1.875, 0.76), (1.875, 0.24), (1.66, 0.105), (0.32, 0.105), (0.105, 0.24)]]),
    " ": (0.62, []),
    "C": (1.88, [[(1.775, 0.66), (1.775, 0.76), (1.56, 0.895), (0.32, 0.895), (0.105, 0.76), (0.105, 0.24), (0.32, 0.105), (1.56, 0.105), (1.775, 0.24), (1.775, 0.34)]]),
    "i": (0.30, [[(0.15, 0.0), (0.15, 0.62)], [(0.15, 0.80), (0.15, 1.0)]]),
}

BLADE = np.array([(-0.4793, 0.3123, 0.0), (-0.4730, 0.3170, 0.45), (-0.4593, 0.3215, 0.78), (-0.4360, 0.3225, 0.95), (-0.4000, 0.3226, 1.0), (-0.2800, 0.3222, 1.0), (0.0, 0.3221, 1.0), (0.1363, 0.3220, 1.0), (0.2600, 0.3218, 1.0), (0.3348, 0.3212, 0.92), (0.3700, 0.3200, 0.72), (0.3900, 0.3188, 0.42), (0.4000, 0.3175, 0.0)])  # y, height, size
BAY = np.array([(0.3900, 0.1900), (0.3965, 0.2650), (0.4040, 0.2920), (0.4180, 0.3080), (0.4380, 0.3145), (0.4700, 0.3155), (0.5050, 0.3150), (0.5400, 0.3120), (0.5620, 0.3010), (0.5740, 0.2800), (0.5800, 0.2500), (0.5820, 0.1900)])  # room for the exhaust, left side only


def skirt_(K, PT):
    # ---- black insert, a little deeper than the paint; on the left there is room for the exhaust
    F = lambda P: rbL(P) + 0.0060
    V, T, _ = PT["rinsert"]
    V = np.stack([xb(F, V[:, 1], V[:, 2]), V[:, 1], V[:, 2]], 1)
    N = M.normals(F, V)
    K.add("Trim", V * [1, -1, 1], T[:, ::-1], N * [1, -1, 1])
    b = resample(smooth(BAY, 1), 60)
    poly = np.r_[b, [[0.60, 0.15], [0.37, 0.15]]]
    g = lambda P: sdf(YZ(P), poly)
    v, t, _ = split(V, T, g, snap=0.1)
    v, t = compact(v, t[~side(v, t, g)])
    K.add("Trim", v, t, M.normals(F, v))
    b = b[b[:, 1] > 0.2835]
    b = np.r_[[[np.interp(0.2835, BAY[:4, 1], BAY[:4, 0]), 0.2835]], b, [[np.interp(0.2835, BAY[:-4:-1, 1], BAY[:-4:-1, 0]), 0.2835]]]
    A = np.stack([xb(F, b[:, 0], b[:, 1]), b[:, 0], b[:, 1]], 1)
    B = A * [0, 1, 1] - [3.36, 0, 0]
    W = np.concatenate([A, B])
    m = np.array([-3.5, 0.485, 0.286])
    for T, f in ((grid(2, len(b)), None), (np.array([(0, len(b) - 1, len(b)), (len(b) - 1, 2 * len(b) - 1, len(b))]), (0, 0, 1.0)), (fill(b) + len(b), (-1.0, 0, 0))):  # arch, floor, back
        K.add("Under", W, facing(W, T, m - W[T].mean(1) if f is None else np.broadcast_to(f, (len(T), 3))), angle=50)
    # ---- the fin across it
    y = np.r_[np.linspace(-0.4793, -0.40, 9), np.linspace(-0.33, 0.28, 9), np.linspace(0.33, 0.40, 8)]
    zc, e = np.interp(y, BLADE[:, 0], BLADE[:, 1]), np.interp(y, BLADE[:, 0], BLADE[:, 2])
    prof = [(0.0192, -0.004), (0.0186, 0.0010), (0.0080, 0.0125), (0.0062, 0.0130), (0.0052, 0.0118), (0.0040, -0.0010), (-0.0080, -0.0010), (-0.0092, 0.0060), (-0.0110, 0.0085), (-0.0186, 0.0010), (-0.0192, -0.004)]
    R = [np.stack([xb(F, y, zc + dz * e) - d * np.where(d > 0, e, 1), y, zc + dz * e], 1) for dz, d in prof]
    V = np.stack(R, 1).reshape(-1, 3)
    T = grid(len(y), len(prof))
    a = V[T]
    fn = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    K.add("Trim", V, T if fn[:, 0].sum() < 0 else T[:, ::-1], angle=35)
    # ---- the two tail pipes
    ax = unit(np.array([-1.0, 0, -0.035]))
    for yy in (0.4360, 0.5040):
        c = np.array([float(xb(rbL, 0.470, 0.300)) - 0.018, yy, 0.2730])  # they end just within the edge of the bumper
        K.add("Chrome", *disc(c, ax, [(0.0318, -0.090), (0.0328, -0.012), (0.0330, -0.0030), (0.0322, 0.0), (0.0308, -0.0004), (0.0300, -0.0040), (0.0298, -0.034)], 32), angle=45)
        K.add("Under", *disc(c, ax, [(0.0290, -0.250), (0.0290, -0.088), (0.0318, -0.088)], 20), angle=45)
        K.add("Under", *disc(c, ax, [(0.0298, -0.034), (0.0290, -0.170), (0, -0.171)], 24), angle=60)
    # ---- parking sensors and the cover of the towing eye
    for yy, zz in ((0.625, 0.5610), (0.246, 0.5600), (-0.216, 0.5575), (-0.648, 0.5520)):
        S = np.array([[float(xb(rbU, abs(yy), zz)), abs(yy), zz]])
        n = M.normals(rbU, S)[0] * [1, np.sign(yy), 1]
        S = S[0] * [1, np.sign(yy), 1]
        K.add("Under", *disc(S, n, [(0.0112, -0.001), (0.0110, 0.0004), (0.0094, 0.0005)], 18), angle=60)
        K.add("Paint", *disc(S, n, [(0.0094, 0.0001), (0.0090, 0.0010), (0.0060, 0.0014), (0, 0.0015)], 18), angle=50)
    q = resample(np.array(rounded([(0.3890, 0.4260), (0.4360, 0.4260), (0.4360, 0.4670), (0.3890, 0.4670)], 0.013, 4)), 40, closed=True)
    P = np.stack([xb(rbU, q[:, 0], q[:, 1]), q[:, 0], q[:, 1]], 1)
    n = M.normals(rbU, P)
    V, T = sweep(P + n * 0.0002, np.array([(-0.0008, -0.001), (0.0008, -0.001), (0.0008, 0.0002), (-0.0008, 0.0002)]), n, closed=True)
    K.add("Under", V * [1, -1, 1], T[:, ::-1], angle=30)


def third(K):
    "third brake light: on the shelf, behind the foot of the rear window"
    v, t = rbox((0.075, 0.236, 0.044), 0.008, 1)
    K.add("Trim", v + [-3.0290, 0, 1.0250], t)
    v, t = rbox((0.006, 0.206, 0.020), 0.0025, 1)
    K.add("TailLight", v + [-3.0665, 0, 1.0300], t, uv=np.tile(np.array(LEDS) / [1024, 512], (len(v), 1)), angle=40)


def build(K, PT):
    lamps(K)
    lip(K)
    lid(K)
    skirt_(K, PT)
    third(K)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_rear.pkl", "wb"))
