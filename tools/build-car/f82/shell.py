# painted panels with rounded edges, black strips below, the carbon roof, wheel wells and floor
from cutbody import *
from onbody import *

PANELS = ("paint", "bowls", "rpaint", "rhollow", "rwing", "sill")


def noedge(p):
    "no edge strip on the centre line, on crisp edges, where one painted part goes on in the next, and where other parts cover the edge"
    x, y, z = p[:, 0], np.abs(p[:, 1]), p[:, 2]
    e = 0.0022
    bowl = (y > 0.6) & (np.abs(np.hypot((x - BOWL[0]) / BOWL[2], (z - BOWL[1]) / BOWL[3]) - 1.02) * 0.05 < e)
    kidney = (x > 0.4) & (z > 0.48) & (y < 0.45) & (np.abs(sdf(YZ(p), kidO)) < e)
    hollow = (x < -3.4) & (z > 0.60) & (z < 0.90) & (np.abs(sdf(YZ(p), recO)) < e)
    intake = (x > 0.2) & (y > 0.3) & (z < 0.48) & (np.abs(sdf(V45f(p), outO)) < e)
    corner = (x < -3.3) & (z < 0.52) & (np.abs(sdf(YZ(p), holO)) < e * 1.5)
    slot = (x < -3.3) & (z < 0.52) & (y > 0.43) & (y < 0.72) & (np.abs(z - SLOT + 0.012) < 0.0005)
    shelf_ = (x < -3.7) & (y < 0.45) & (z > 0.60) & (z < 0.68)
    middle = (x > 0.6) & (z < 0.48) & (y < 0.52) & (np.abs(sdf(YZ(p), intO)) < e)
    return mid(p) | on_crisp(p).any(1) | bowl | kidney | hollow | intake | corner | slot | shelf_ | middle


def noround(p):
    "a rounded edge around the windows would only be a line of specks: there is a black frame or seal"
    x, y, z = p[:, 0], np.abs(p[:, 1]), p[:, 2]
    e = 0.0022
    front = (x > -1.40) & (x < -0.3) & (z > 0.84) & (np.abs(sdf(XY2(p), wsO)) < e)
    rear = (x < -2.5) & (x > -3.45) & (z > 0.94) & (np.abs(sdf(XY2(p), rsO)) < e)
    win = (y > 0.35) & (z > 0.86) & (x < -0.6) & (x > -2.95) & (np.abs(sdf(XZ(p), dlo)) < e)
    roof = (x < -1.1) & (x > -2.8) & (z > 1.2) & (np.abs(sdf(XY2(p), roofO)) < e)
    return noedge(p) | front | rear | win | roof


def build(K, PT):
    for k in PANELS:
        p = PT[k]
        K.add("Paint", *p, mirror=True)
        V, T, N, _ = walls(p, noround)
        if len(T):
            K.add("Under", V, T, N, mirror=True)
        if k == "paint":  # around the windows, where the edge isn't rounded, they begin right at the paint
            V, T, N, _ = walls(p, lambda q: noedge(q) | ~noround(q), r=0.0, depth=0.009)
            K.add("Under", V, T, N, mirror=True)
    K.add("Carbon", *PT["roof"], mirror=True)
    V, T, N = PT["seam"]
    K.add("Trim", V - N * 0.0012, T, N, mirror=True)
    # ---- dark strips behind the gap above the rear bumper, one from each side
    for part, d in (("rpaint", 0.011), ("paint", 0.009)):
        A, B, _, OA, OB = edges(PT[part], lambda p: ~((p[:, 0] < -2.9) & (p[:, 2] > 0.57) & (np.abs(p[:, 2] - tailline(p)) < 0.012)))
        V, _, N = PT[part]
        G = np.concatenate([V[A] - N[A] * d - OA * 0.002, V[B] - N[B] * d - OB * 0.002, V[B] - N[B] * d + OB * 0.016, V[A] - N[A] * d + OA * 0.016])
        m = len(A)
        i = np.arange(m)
        T = np.concatenate([np.stack([i, i + m, i + 2 * m], 1), np.stack([i, i + 2 * m, i + 3 * m], 1)])
        K.add("Under", G, facing(G, T, np.concatenate([N[A], N[A]])), angle=60, mirror=True)
    y = np.r_[np.linspace(0, 0.40, 9), np.linspace(0.42, 0.56, 12)]  # and a dark band further in, which ends every look through it
    z = foot(y)
    q = np.stack([-np.gradient(z, y), np.ones(len(y))], 1)
    q /= np.linalg.norm(q, axis=1)[:, None]
    G = []
    for s in (-0.030, 0.0, 0.030):
        a, b = np.maximum(y + q[:, 0] * s, 0), z + q[:, 1] * s
        G.append(np.stack([xb(body, a, np.maximum(b, 0.655)) + 0.026, a, b], 1))
    V, T = np.concatenate(G), grid(3, len(y))
    K.add("Under", V, facing(V, T, np.broadcast_to([-1.0, 0, 0], (len(T), 3))), mirror=True)
    # ---- walls of the hollows at the rear bumper's corners
    o = resample(holO, 150, closed=True)
    x = xb(bumper, o[:, 0], o[:, 1])
    A = np.stack([x, o[:, 0], o[:, 1]], 1)
    low = o[:, 1] < SLOT - 0.012
    d = np.where(low, hollow_(A, True), hollow_(A))
    n = M.normals(bumper, A)
    B = A - n * (d + 0.0012)[:, None]
    V = np.concatenate([A, B])
    T = grid(2, len(o), False, True)
    c = np.array([-3.72, 0.60, 0.39])
    K.add("Paint", V, facing(V, T, c - V[T].mean(1)), angle=40, mirror=True)
    # the dark slot between face and wing
    y = np.linspace(0.445, 0.7185, 20)
    G = []
    for z, k, e in ((SLOT - 0.012, True, 0.001), (SLOT - 0.012, True, 0.030), (SLOT + 0.004, False, 0.030), (SLOT + 0.004, False, 0.0005)):
        P = np.stack([xb(bumper, y, 0 * y + z), y, 0 * y + z], 1)
        G.append(P - M.normals(bumper, P) * (hollow_(P, k) + e)[:, None])
    for a, b, f in ((0, 1, (0, 0, 1.0)), (1, 2, (-1.0, 0, 0)), (2, 3, (0, 0, -1.0))):
        V = np.concatenate([G[a], G[b]])
        T = grid(2, len(y))
        K.add("Under", V, facing(V, T, np.broadcast_to(f, (len(T), 3))), mirror=True)
    # ---- air outlet in the front wing: a dark pocket behind the slot
    o = resample(ventO, 90, closed=True)
    A = np.stack([o[:, 0], ys(body, o[:, 0], o[:, 1]) + 0.0002, o[:, 1]], 1)
    B = A - [0, 0.040, 0]
    V = np.concatenate([A, B])
    T = grid(2, len(o), False, True)
    c = np.r_[A.mean(0)]
    K.add("Under", V, facing(V, T, c - V[T].mean(1)), mirror=True)
    T = fill(ccw_(o))
    K.add("Under", B, facing(B, T, np.broadcast_to([0, 1.0, 0], (len(T), 3))), mirror=True)
    # ---- the ends of the sill
    S = PT["sill"][0].reshape(15, -1, 3)
    for e, d in ((S[:, 0], -1.0), (S[:, -1], 1.0)):
        e = e - [0.0015 * d, 0, 0]
        V = np.concatenate([e, [[e[-1, 0], 0.70, e[-1, 2]], [e[0, 0], 0.70, e[0, 2]]]])
        T = fill(V[:, 1:])
        K.add("Under", V, facing(V, T, np.broadcast_to([d, 0, 0], (len(T), 3))), mirror=True)
    # ---- wheel wells: they follow the arch, closed towards the middle
    for w, c, A, yi, a0, a1, zl in ((0, WF, AF, 0.470, -104, 112, 0.172), (1, WR, AR, 0.470, -106, 104, 0.240)):
        a = np.radians(np.linspace(a0, a1, 36))
        r = np.polyval(A, np.clip(a, -1.9, 1.9)) + 0.0036
        x, z = c[0] + r * np.sin(a), c[1] + r * np.cos(a)
        sl = (x < -0.2) & (x > -2.6) & (z < zseam(x) + 0.003)  # beside the sill panel
        r = np.where(sl, r - 0.0065, r)
        x, z = c[0] + r * np.sin(a), np.maximum(c[1] + r * np.cos(a), np.where(sl, zseam(x) - 0.112, zl))
        out = ys(lambda P: U(P), x, z)
        s = bis(lambda y: sill(np.stack([x, y, np.clip(z, zseam(x) - 0.108, zseam(x) - 0.010)], 1)), 0 * x + 0.70, 0 * x + 0.99)
        out = np.where(sl, s + 0.004, out)
        out = np.where(out < 0.6, 0.80, out)
        ring = lambda y, s=1.0: np.stack([c[0] + (x - c[0]) * s, 0 * x + y, c[1] + (z - c[1]) * s], 1)
        G = np.concatenate([ring(out - 0.0030, 1 - 0.0024 / 0.36), ring(out - 0.0110), ring(yi + 0.02), ring(yi, 0.95), np.stack([c[0] + (x - c[0]) * 0.95, 0 * x + yi, 0 * x + zl], 1)])
        T = grid(5, len(a))
        m = np.array([c[0], 0.62, c[1] - 0.05])
        K.add("Under", G, facing(G, T, m - G[T].mean(1)), angle=50, mirror=True)
    # ---- floor
    y = np.array([0, 0.22, 0.42, 0.56, 0.66, 0.74])
    fx = np.r_[xf(body, y[:5], 0 * y[:5] + 0.235) - 0.030, 0.36]
    rx = np.r_[xb(bumper, y[:5], 0 * y[:5] + 0.310) + 0.110, -3.20]
    for x, x0, zz in ((fx, 0.36, 0.178), (rx, -3.20, 0.290)):
        V = np.concatenate([np.stack([x, y, 0 * y + zz], 1), np.stack([0 * y + x0, y, 0 * y + zz], 1)])
        T = grid(2, len(y))[: 2 * len(y)]
        K.add("Under", V, facing(V, T, np.broadcast_to([0, 0, -1.0], (len(T), 3))), mirror=True)
    for x0, x1, y1, zz in ((-0.36, -2.42, 0.760, 0.175), (0.36, -0.36, 0.470, 0.178), (-2.42, -3.20, 0.470, 0.240)):
        K.add("Under", np.array([(x0, 0, zz), (x0, y1, zz), (x1, y1, zz), (x1, 0, zz)]), [(0, 2, 1), (0, 3, 2)], mirror=True)


ccw_ = lambda p: p if sg.Polygon(p).exterior.is_ccw else p[::-1]

if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_shell.pkl", "wb"))
