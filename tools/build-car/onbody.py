# puts parts onto the body of a car: views, points on its surface, raised plates, turned parts, screens, edge strips.
# F is always a function that is negative inside the car
from geo import *
from kit import *
import mesh as M

D45 = 1 / np.sqrt(2)
BACK = -3.85  # behind every car; a longer one sets its own value, see f82/cutbody.py


def V45f(P):
    return np.stack([(np.abs(P[:, 1]) - P[:, 0]) * D45, P[:, 2]], 1)  # view from the front left / rear left


def V45r(P):
    return np.stack([(np.abs(P[:, 1]) + P[:, 0]) * D45, P[:, 2]], 1)


XZ = lambda P: P[:, [0, 2]]
YZ = lambda P: np.stack([np.abs(P[:, 1]), P[:, 2]], 1)
XY = lambda P: np.stack([P[:, 0], np.abs(P[:, 1])], 1)
XY2 = lambda P: P[:, [0, 1]]


def yz2(P):
    return np.stack([np.abs(P[:, 1]), P[:, 2]], 1)


def xf(F, y, z, lo=0.25, hi=1.05):
    y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
    sh = y.shape
    y = y.ravel()
    z = z.ravel()
    return bis(lambda x: F(np.stack([x, y, z], 1)), np.full(len(y), lo), np.full(len(y), hi)).reshape(sh)


def xb(F, y, z):
    return xf(F, y, z, -2.95, BACK)


def ys(F, x, z):
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    sh = x.shape
    x = x.ravel()
    z = z.ravel()
    return bis(lambda y: F(np.stack([x, y, z], 1)), np.full(len(x), 0.2), np.full(len(x), 1.2)).reshape(sh)


def zt(F, x, y):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    sh = x.shape
    x = x.ravel()
    y = y.ravel()
    return bis(lambda z: F(np.stack([x, y, z], 1)), np.full(len(x), 0.45), np.full(len(x), 1.6)).reshape(sh)


mid = lambda p: np.abs(p[:, 1]) < 1e-5


def moved(p, d):
    V, T, N = p
    return V + N * np.reshape(d, (-1, 1) if np.ndim(d) else ()), T, N


def disc(c, ax, prof, n=28):  # turned part: profile (radius, forward) around axis ax through c
    V, T = revolve(prof, n, "x")
    ax = unit(np.array(ax, float))
    up = np.array([0, 0, 1.0])
    l = unit(np.cross(up, ax))
    u = np.cross(ax, l)
    return V @ np.stack([ax, l, u]) + np.array(c), T


def normalsF(F, P):
    return M.normals(F, P)


def plate(K, c, n):
    n = unit(np.array(n, float))
    up = unit(np.array([0, 0, 1.0]) - n * n[2])
    r = np.cross(up, n)
    o = rounded([(-0.26, -0.055), (0.26, -0.055), (0.26, 0.055), (-0.26, 0.055)], 0.007, 4)
    V = np.array(c) + o[:, :1] * r + o[:, 1:] * up
    T = fill(o)
    m = len(o)
    K.add("Plate", V, T, np.tile(n, (m, 1)), uv=np.stack([o[:, 0] / 0.52 + 0.5, 0.5 - o[:, 1] / 0.11], 1))
    K.add("Trim", np.concatenate([V, V - n * 0.004]), grid(2, m, False, True)[:, ::-1], angle=50)


def surf(F, x, z, off=0.0):  # points on the side of the car
    y = ys(F, x, z)
    P = np.stack([x, y, z], 1)
    n = M.normals(F, P)
    return P + n * off, n


def onside(poly, F, off, mat, K, size=0.012, edge=0.0012, depth=0.006, **k):
    "raised plate: 2D outline (x,z) laid onto the side of the car"
    P, T = patch(poly, size)
    V, n = surf(F, P[:, 0], P[:, 1], off)
    a = V[T]
    fn = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    T = T[:, ::-1] if (fn * n[T[:, 0]]).sum() < 0 else T
    K.add(mat, *withrim((V, T, n), r=edge, depth=depth), mirror=True, **k)


# windscreen and rear screen seen from above (x,|y|): smooth curves through the measured points, centre top -> side -> corner -> centre bottom
def screen(top, sd, bot, r):
    ev = lambda a: np.polynomial.Polynomial(
        np.linalg.lstsq(np.stack([a[:, 1] ** 0, a[:, 1] ** 2, a[:, 1] ** 4], 1), a[:, 0], rcond=None)[0]
    )
    ft, fb_ = ev(top), ev(bot)
    c = np.polyfit(sd[:, 0], sd[:, 1], 4)
    y = lambda x: np.polyval(c, x)

    def corner(f, x):
        for _ in range(40):
            x = f(y(x) ** 2)
        return x, y(x)

    a, b = corner(ft, sd[0, 0]), corner(fb_, sd[-1, 0])
    t = np.linspace(0, 1, 40)
    T = np.stack([ft((t * a[1]) ** 2), t * a[1]], 1)
    S_ = np.stack([a[0] + (b[0] - a[0]) * t, y(a[0] + (b[0] - a[0]) * t)], 1)
    B_ = np.stack([fb_(((1 - t) * b[1]) ** 2), (1 - t) * b[1]], 1)
    o = np.concatenate([T, S_[1:], B_[1:]])
    import shapely.geometry as sg

    p = sg.Polygon(np.concatenate([o, (o * [1, -1])[::-1][1:-1]])).buffer(0)
    p = p.buffer(-r, quad_segs=10).buffer(r, quad_segs=10)
    q = np.array(p.exterior.coords)[:-1]
    return q, np.array([a, b])


def edges(p, skip):
    "border edges of a panel that get an edge strip: vertex a, vertex b, triangle, corner and the outward frame at both ends"
    V, T, N = p
    n = len(V)
    key = {}
    for c in range(3):
        for t, (a, b) in enumerate(zip(T[:, c].tolist(), T[:, (c + 1) % 3].tolist())):
            key[(a, b)] = (t, c)
    A = []
    B = []
    R = []
    OA = []
    OB = []
    for L_ in loops(T):
        cl = L_[0] == L_[-1]
        i = np.array(L_[:-1] if cl else L_)
        if len(i) < 3:
            continue
        P = V[i]
        o = edgeframes(P, N[i], cl)
        o[mid(P)] *= [1, 0, 1]  # both halves of the car meet there
        sk = skip(P)
        m = len(i)
        for k in range(m if cl else m - 1):
            j = (k + 1) % m
            if sk[k] and sk[j]:
                continue
            A.append(i[k])
            B.append(i[j])
            R.append(key[(i[k], i[j])])
            OA.append(o[k])
            OB.append(o[j])
    i = lambda a, *n: np.array(a, np.int64).reshape(-1, *n)
    return i(A), i(B), i(R, 2), np.reshape(OA, (-1, 3)), np.reshape(OB, (-1, 3))


def walls(p, noedge, r=0.0014, depth=0.013):
    V, T, N = p
    A, B, R, OA, OB = edges(p, noedge)
    q = [V[A] + OA * r - N[A] * r, V[B] + OB * r - N[B] * r, V[B] + OB * r - N[B] * depth, V[A] + OA * r - N[A] * depth]
    m = len(A)
    G = np.concatenate(q)
    M_ = np.concatenate([unit(OA), unit(OB), unit(OB), unit(OA)])
    i = np.arange(m)
    T2 = np.concatenate([np.stack([i + m, i, i + 3 * m], 1), np.stack([i + m, i + 3 * m, i + 2 * m], 1)])
    a = G[T2]
    ok = (np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * M_[T2[:, 0]]).sum(1) > 0
    T2[~ok] = T2[~ok][:, ::-1]
    return G, T2, M_, None


def rounds(p, noedge, r=0.0014):
    "rounded edge strip; returns also (triangle, corner) of every edge so that it can take over the texture position"
    V, T, N = p
    A, B, R, OA, OB = edges(p, noedge)
    m = len(A)
    G = np.concatenate([V[A], V[B], V[B] + OB * r - N[B] * r, V[A] + OA * r - N[A] * r])
    M_ = np.concatenate([N[A], N[B], unit(OB + 0.25 * N[B]), unit(OA + 0.25 * N[A])])
    i = np.arange(m)
    T2 = np.concatenate([np.stack([i, i + 2 * m, i + m], 1), np.stack([i, i + 3 * m, i + 2 * m], 1)])
    a = G[T2]
    ok = (np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * M_[T2].sum(1)).sum(1) > 0
    T2[~ok] = T2[~ok][:, ::-1]
    return G, T2, M_, R
