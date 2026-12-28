# building kit for the detail parts: edges, sweeps, lofts, boxes, tubes, turned parts; collected per material
import numpy as np, triangle as _tri
from geo import *


def crease(V, T, angle=38.0):
    "vertex normals that keep edges sharper than angle -> V,T,N"
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    fn = np.cross(b - a, c - a)
    ar = np.linalg.norm(fn, axis=1)
    fu = fn / np.maximum(ar, 1e-15)[:, None]
    co = np.cos(np.radians(angle))
    cv = T.ravel()
    cf = np.repeat(np.arange(len(T)), 3)
    o = np.argsort(cv, kind="stable")
    cv = cv[o]
    cf2 = cf[o]
    st = np.r_[0, np.flatnonzero(np.diff(cv)) + 1, len(cv)]
    N = np.empty((len(T) * 3, 3))
    e = [unit(b - a), unit(c - b), unit(a - c)]
    an = np.stack(
        [
            np.arccos(np.clip((e[0] * -e[2]).sum(1), -1, 1)),
            np.arccos(np.clip((e[1] * -e[0]).sum(1), -1, 1)),
            np.arccos(np.clip((e[2] * -e[1]).sum(1), -1, 1)),
        ],
        1,
    ).ravel()[o]
    for i in range(len(st) - 1):
        s, t = st[i], st[i + 1]
        F = fu[cf2[s:t]]
        W = (F @ F.T > co) * (an[s:t])[None]
        N[o[s:t]] = W @ F
    N = unit(N)
    K = np.round(np.concatenate([V[T.ravel()] / 1e-6, N / 2e-3], 1)).astype(np.int64)
    _, i, inv = np.unique(K, axis=0, return_index=True, return_inverse=True)
    return V[T.ravel()][i], inv.reshape(-1).reshape(T.shape), N[i]


class Kit:
    def __init__(s):
        s.P = {}

    def add(s, mat, V, T, N=None, uv=None, angle=38.0, mirror=False, flip=False):
        V = np.asarray(V, float)
        T = np.asarray(T, np.int64).reshape(-1, 3)
        if flip:
            T = T[:, ::-1]
            N = None if N is None else -N
        if N is None:
            if uv is None:
                V, T, N = crease(V, T, angle)
            else:
                V0 = V
                V, T2, N = crease(V, T, angle)
                from scipy.spatial import cKDTree

                uv = uv[cKDTree(V0).query(V)[1]]
                T = T2
        s.P.setdefault(mat, []).append((V, T, N, uv, mirror))

    def merged(s):
        out = {}
        for m, L in s.P.items():
            n = 0
            Vs = []
            Ts = []
            Ns = []
            Us = []
            has = any(l[3] is not None for l in L)
            L = [
                q
                for l in L
                for q in ([l, (l[0] * [1, -1, 1], l[1][:, ::-1], l[2] * [1, -1, 1], l[3], False)] if l[4] else [l])
            ]
            for V, T, N, uv, _ in L:
                Vs.append(V)
                Ts.append(T + n)
                Ns.append(N)
                Us.append(np.zeros((len(V), 2)) if uv is None else uv)
                n += len(V)
            out[m] = (np.concatenate(Vs), np.concatenate(Ts), np.concatenate(Ns), np.concatenate(Us) if has else None)
        return out

    def count(s):
        return {m: sum(len(l[1]) * (2 if l[4] else 1) for l in L) for m, L in s.P.items()}


# ---------- edges
def edgeframes(P, N, closed):
    "outward direction (away from the panel) for a border line that runs with the panel on its left; with mitre"
    d = np.roll(P, -1, 0) - P
    if not closed:
        d[-1] = d[-2]
    t = unit(d)
    o = unit(np.cross(t, N))
    op = np.roll(o, 1, 0)
    if not closed:
        op[0] = o[0]
    m = unit(o + op)
    c = np.clip((m * o).sum(1), 0.55, 1)
    return m / c[:, None]


def rim(V, T, N, r=0.0012, depth=0.012, skip=None, dirn=None, back=None):
    "rounded edge and wall along all borders of a panel -> V,T,N of the added strip. dirn: fixed direction for the wall"
    oV = []
    oT = []
    oN = []
    n = 0
    for L in loops(T):
        cl = L[0] == L[-1]
        idx = L[:-1] if cl else L
        P = V[idx]
        Q = N[idx]
        if len(idx) < 3:
            continue
        if skip is not None:
            sk = skip(P)
            if sk.all():
                continue
            if sk.any() and cl:  # open the loop at the skipped part
                e = sk & np.roll(sk, -1)
                k = int(np.flatnonzero(e)[0])
                idx = np.roll(idx, -(k + 1))
                P = V[idx]
                Q = N[idx]
                sk = skip(P)
                e = sk & np.roll(sk, -1)
                keep = np.ones(len(idx), bool)
                # cut into runs of edges that are not skipped
                runs = []
                cur = [0]
                for i in range(len(idx) - 1):
                    if e[i]:
                        if len(cur) > 1:
                            runs.append(cur)
                        cur = [i + 1]
                    else:
                        cur.append(i + 1)
                if len(cur) > 1:
                    runs.append(cur)
            else:
                runs = [list(range(len(idx)))]
            cl = cl and not sk.any()
        else:
            runs = [list(range(len(idx)))]
        for run in runs:
            p = P[run]
            q = Q[run]
            o = edgeframes(p, q, cl)
            m = len(p)
            dn = -q if dirn is None else np.broadcast_to(np.asarray(dirn, float), q.shape)
            ou = unit(o)
            R = [(p, q), (p + o * r - q * r, ou), (p + o * r + dn * depth, ou)]
            A = np.concatenate([a for a, _ in R])
            B = np.concatenate([b for _, b in R])
            i = np.arange(m if cl else m - 1)
            j = (i + 1) % m
            t = []
            for k in range(len(R) - 1):
                t += [
                    np.stack([i + k * m, i + (k + 1) * m, j + k * m], 1),
                    np.stack([j + k * m, i + (k + 1) * m, j + (k + 1) * m], 1),
                ]
            oV.append(A)
            oN.append(B)
            oT.append(np.concatenate(t) + n)
            n += len(A)
    if not oV:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3))
    return np.concatenate(oV), np.concatenate(oT), np.concatenate(oN)


def withrim(p, **k):
    V, T, N = p
    a, b, c = rim(V, T, N, **k)
    return np.concatenate([V, a]), np.concatenate([T, b + len(V)]), np.concatenate([N, c])


# ---------- sweeps and lofts
def grid(nu, nv, cu=False, cv=False):
    i, j = np.meshgrid(np.arange(nu if cu else nu - 1), np.arange(nv if cv else nv - 1), indexing="ij")
    i = i.ravel()
    j = j.ravel()
    a = i * nv + j
    b = ((i + 1) % nu) * nv + j
    c = ((i + 1) % nu) * nv + (j + 1) % nv
    d = i * nv + (j + 1) % nv
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def fill(poly):
    "triangles of a simple 2D polygon (counter-clockwise)"
    poly = np.asarray(poly, float)
    n = len(poly)
    s = np.stack([np.arange(n), (np.arange(n) + 1) % n], 1)
    t = _tri.triangulate(dict(vertices=poly, segments=s), "pQ")["triangles"]
    a = poly[t]
    ar = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    t[ar < 0] = t[ar < 0][:, ::-1]
    return t


def sweep(path, sec, nrm, closed=False, caps=True, scale=None):
    "section (a across, b along nrm; counter-clockwise seen against the path) along a path"
    path = np.asarray(path, float)
    m = len(sec)
    n = len(path)
    d = np.gradient(path, axis=0) if not closed else np.roll(path, -1, 0) - np.roll(path, 1, 0)
    t = unit(d)
    nn = np.broadcast_to(np.asarray(nrm, float), path.shape)
    nn = unit(nn - t * (nn * t).sum(1)[:, None])
    b = np.cross(nn, t)
    s = np.ones(n) if scale is None else np.asarray(scale, float)
    V = (
        path[:, None]
        + (s[:, None] * sec[:, 0])[..., None] * b[:, None]
        + (s[:, None] * sec[:, 1])[..., None] * nn[:, None]
    ).reshape(-1, 3)
    T = grid(n, m, closed, True)
    if caps and not closed:
        f = fill(sec)
        T = np.concatenate([T, f, f[:, ::-1] + (n - 1) * m])
    # make sure triangles face outwards
    c = V.reshape(n, m, 3).mean(1)
    k = T[: (2 * (n if closed else n - 1) * m)]
    a = V[k]
    fn = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    ref = a.mean(1) - c[(k[:, 0] // m)]
    if (fn * ref).sum() < 0:
        T = T[:, ::-1]
    return V, T


BADGES = True  # the makers' signs are trademarks: set this to False before the game is sold or put in a store


def four_rings(at, width, height, band, rise, foot, n=36, seg=3):
    """the maker's sign: four rings in a row, each passing over its neighbour at one crossing and under it at the other.
    at(u, v, d) gives the point u across, v up and d out of the surface; band = width of a ring, rise = its height above the
    surface, foot = how far it reaches into it. -> list of (V, T), one per ring"""
    if not BADGES:
        return []
    r = (height - band) / 2
    step = (width - height) / 3
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = np.linspace(0, np.pi, 2 * seg + 1)
    sec = np.stack([-band / 2 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8, rise * (0.35 + 0.65 * np.sin(t))], 1)
    sec = np.concatenate([[(-band / 2, -foot)], sec, [(band / 2, -foot)]])
    c = np.arccos(step / 2 / r)  # where the rings cross
    lift = np.zeros(n)
    for m, s in ((c, 1), (np.pi - c, -1), (np.pi + c, 1), (-c, -1)):  # over, under, over, under
        q = np.abs((a - m + np.pi) % (2 * np.pi) - np.pi) / 0.42
        lift += s * np.where(q < 1, np.cos(np.pi / 2 * np.minimum(q, 1)) ** 2, 0)
    out = []
    for i in range(4):
        R = r + sec[:, 0]
        u = (i - 1.5) * step + np.cos(a)[:, None] * R
        v = np.sin(a)[:, None] * R
        d = sec[:, 1] + np.where(sec[:, 1] > 0, 1, 0) * 0.24 * rise * lift[:, None]
        V = at(u.ravel(), v.ravel(), d.ravel())
        T = grid(n, len(sec), True, False)
        q = V[T]  # triangles face away from the middle of the band
        mid = at((i - 1.5) * step + np.repeat(np.cos(a), len(sec)) * r, np.repeat(np.sin(a), len(sec)) * r, np.full(len(V), -foot))
        if (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * (q.mean(1) - mid[T].mean(1))).sum() < 0:
            T = T[:, ::-1]
        out.append((V, T))
    return out


def facing(V, T, out):
    "turns the triangles so that they face along the vectors out (one per triangle, or one for all)"
    a = V[T]
    bad = (np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) * out).sum(1) < 0
    T = T.copy()
    T[bad] = T[bad][:, ::-1]
    return T


# half of the flash, in ring radii: across (to the right for the viewer) and up; the other half is the same turned by 180 degrees
FLASH = np.array([(-1.30, 0.085), (-1.30, -0.015), (-0.13, -0.035), (-0.50, -0.215)])


def ring_and_flash(at, radius, band, rise, foot, n=48, seg=3, back=None):
    """the other maker's sign: a ring with a flash through it. at(u, v, d) as above, with u to the viewer's right; radius = outer
    radius of the ring; back = how far the flash reaches back. -> list of (V, T)"""
    if not BADGES:
        return []
    out = []
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = np.linspace(0, np.pi, 2 * seg + 1)
    sec = np.stack([-band / 2 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.6, rise * (0.55 + 0.45 * np.sin(t) ** 0.7)], 1)
    sec = np.concatenate([[(-band / 2, -foot)], sec, [(band / 2, -foot)]])
    r = radius - band / 2
    put = lambda R, d: at((np.cos(a)[:, None] * R).ravel(), (np.sin(a)[:, None] * R).ravel(), np.broadcast_to(d, (n, len(sec))).ravel())
    V = put(r + sec[:, 0], sec[:, 1])
    T = grid(n, len(sec), True, False)
    m = put(0 * sec[:, 0] + r, 0 * sec[:, 1] - foot)
    out.append((V, facing(V, T, V[T].mean(1) - m[T].mean(1))))
    # the flash: a bevelled bar, a little higher than the ring
    p = np.concatenate([FLASH, -FLASH]) * radius
    import shapely.geometry as sg

    back = foot if back is None else back
    b = 0.030 * radius
    q = np.array(sg.Polygon(p).buffer(-b, join_style=2, mitre_limit=8).exterior.coords)[:-1]
    q = q[np.abs(p[:, None] - q[None]).sum(-1).argmin(1)]  # the same corners, a bevel further in
    h = rise * 1.30
    k = len(p)
    W = np.concatenate([at(p[:, 0], p[:, 1], np.full(k, -back)), at(p[:, 0], p[:, 1], np.full(k, h - 0.7 * b)), at(q[:, 0], q[:, 1], np.full(k, h))])
    up = at(np.zeros(1), np.zeros(1), np.ones(1) * h)[0] - at(np.zeros(1), np.zeros(1), np.zeros(1))[0]
    c = at(np.zeros(1), np.zeros(1), np.zeros(1))[0]
    P = sg.Polygon(p)
    e = np.roll(p, -1, 0) - p
    o = np.stack([e[:, 1], -e[:, 0]], 1) * (1 if P.exterior.is_ccw else -1)  # outwards, across every edge
    o = at(o[:, 0], o[:, 1], np.zeros(k)) - c
    G = grid(3, k, False, True)
    g = G % k
    G = facing(W, G, o[np.where(g.max(1) - g.min(1) > 1, k - 1, g.min(1))])
    F = fill(q if sg.Polygon(q).exterior.is_ccw else q[::-1])
    F = F if sg.Polygon(q).exterior.is_ccw else k - 1 - F
    F = facing(W, F + 2 * k, np.broadcast_to(up, (len(F), 3)))
    out.append((W, np.concatenate([G, F])))
    return out


# letters of the third maker's sign as strokes on a grid 1 high: width, lines
_ROUND = {
    "B": (0.78, [[(0.10, 0.0), (0.10, 1.0)], [(0.10, 1.0), (0.50, 1.0), (0.68, 0.90), (0.68, 0.64), (0.50, 0.54), (0.10, 0.54)], [(0.50, 0.54), (0.74, 0.42), (0.74, 0.12), (0.52, 0.0), (0.10, 0.0)]]),
    "M": (1.05, [[(0.10, 0.0), (0.10, 1.0), (0.525, 0.12), (0.95, 1.0), (0.95, 0.0)]]),
    "W": (1.30, [[(0.05, 1.0), (0.35, 0.0), (0.65, 0.92), (0.95, 0.0), (1.25, 1.0)]]),
}


def roundel(at, radius, n=56):
    """the third maker's sign: a black ring with letters around four quarters in blue and white, bright edges. at(u, v, d) as
    above. -> list of (material, V, T)"""
    if not BADGES:
        return []
    import shapely.geometry as sg

    out = []
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    up = at(np.zeros(1), np.zeros(1), np.ones(1))[0] - at(np.zeros(1), np.zeros(1), np.zeros(1))[0]

    def turned(mat, prof, a=a, closed=True):  # rings given as (radius, height)
        R = np.array(prof, float) * [radius, 1]
        V = at((np.cos(a)[:, None] * R[:, 0]).ravel(), (np.sin(a)[:, None] * R[:, 0]).ravel(), np.tile(R[:, 1], len(a)))
        T = grid(len(a), len(R), closed, False)
        m = at((np.cos(a)[:, None] * R[:, 0].mean() + 0 * R[:, 0]).ravel(), (np.sin(a)[:, None] * R[:, 0].mean() + 0 * R[:, 0]).ravel(), np.full(len(V), R[:, 1].min() - 0.02))
        out.append((mat, V, facing(V, T, V[T].mean(1) - m[T].mean(1))))

    k = radius / 0.041
    turned("Chrome", [(1.0, -0.0030), (1.0, 0.0022 * k), (0.985, 0.0031 * k), (0.962, 0.0031 * k), (0.945, 0.0020 * k)])
    turned("GlossBlack", [(0.947, 0.0021 * k), (0.80, 0.0026 * k), (0.575, 0.0030 * k)])
    turned("Chrome", [(0.580, 0.0029 * k), (0.572, 0.0036 * k), (0.552, 0.0036 * k), (0.545, 0.0029 * k)])
    for i, mat in enumerate(("BadgeWhite", "BadgeBlue") * 2):  # from the viewer's right side, turning left
        q = np.linspace(0, np.pi / 2, n // 4 + 1) + i * np.pi / 2
        u, v = np.r_[0, 0.548 * np.cos(q)] * radius, np.r_[0, 0.548 * np.sin(q)] * radius
        V = at(u, v, np.r_[0.0034 * k, np.full(len(q), 0.0030 * k)])
        T = np.array([(0, 1 + j, 2 + j) for j in range(len(q) - 1)])
        out.append((mat, V, facing(V, T, np.broadcast_to(up, (len(T), 3)))))
    h, r0 = 0.250, 0.638  # height of the letters, radius of their feet
    for ch, mid_ in zip("BMW", np.radians((139, 90, 41))):
        w, L_ = _ROUND[ch]
        w0 = w * h * 0.86
        for l in L_:
            g = sg.LineString([(p[0] * h * 0.86 - w0 / 2, p[1] * h) for p in l]).buffer(0.0285, cap_style=2, join_style=2, mitre_limit=2.0)
            p = np.array(sg.polygon.orient(max(g.geoms, key=lambda x: x.area) if hasattr(g, "geoms") else g, 1.0).exterior.coords)[:-1]
            if len(g.interiors):
                continue
            R = r0 + p[:, 1]
            t = mid_ - p[:, 0] / (r0 + h / 2)
            V = at(R * np.cos(t) * radius, R * np.sin(t) * radius, np.full(len(p), 0.0033 * k))
            T = fill(p)
            out.append(("BadgeWhite", V, facing(V, T, np.broadcast_to(up, (len(T), 3)))))
    return out


def lettering(K, letters, text, at, height, gap=0.22, wide=1.0, stroke=0.15, rise=0.0016, foot=0.004, mat="Chrome"):
    """raised letters. at(u, v, d): u to the viewer's right from the first letter's left edge, v up, d out of the surface.
    letters: for each one its width and its strokes on a grid 1 high. -> total width"""
    import shapely.geometry as sg

    u0 = 0
    for ch in text:
        w, L_ = letters[ch]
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


def loft(A, B, closed=True):
    n = len(A)
    return np.concatenate([A, B]), grid(2, n, False, closed)


def tube(path, r, n=8, caps=True):
    path = np.asarray(path, float)
    t = unit(np.gradient(path, axis=0))
    u = np.array([0, 0, 1.0]) if abs(t[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return sweep(path, np.stack([np.cos(a), np.sin(a)], 1) * r, u, caps=caps)


def revolve(prof, n=48, axis="y", a0=0.0, a1=2 * np.pi):
    "profile (radius, along axis) turned around the axis"
    prof = np.asarray(prof, float)
    full = abs(a1 - a0 - 2 * np.pi) < 1e-9
    a = np.linspace(a0, a1, n, endpoint=not full)
    r = prof[:, 0][None]
    h = np.broadcast_to(prof[:, 1][None], (n, len(prof)))
    X = r * np.cos(a)[:, None]
    Z = r * np.sin(a)[:, None]
    V = {"y": np.stack([X, h, Z], -1), "x": np.stack([h, X, Z], -1), "z": np.stack([X, Z, h], -1)}[axis].reshape(-1, 3)
    T = grid(n, len(prof), full, False)
    return V, (T if axis == "z" else T[:, ::-1]) if axis != "x" else T


def rbox(size, r=0.01, seg=2):
    "box with rounded edges, centred"
    s = np.asarray(size, float) / 2
    r = min(r, s.min() * 0.999)
    k = seg + 1
    a = np.linspace(0, np.pi / 2, k)
    V = []
    T = []
    n = 0
    m = 2 * k
    u = lambda h: np.concatenate([-(h - r) - r * np.cos(a), (h - r) + r * np.sin(a)])  # positions per axis run

    # cube-sphere style: take a subdivided cube, push onto rounded box
    def face(ax, sg):
        nonlocal n
        o = [i for i in range(3) if i != ax]
        tt = np.linspace(-1, 1, 2)
        cs = []
        for i in o:
            q = r * np.tan(np.linspace(0, np.pi / 4, k))
            cs.append(np.concatenate([-(s[i] - r) - q[::-1], (s[i] - r) + q]))
        A, B = np.meshgrid(cs[0], cs[1], indexing="ij")
        P = np.zeros(A.shape + (3,))
        P[..., o[0]] = A
        P[..., o[1]] = B
        P[..., ax] = sg * s[ax]
        P = P.reshape(-1, 3)
        c = np.clip(P, -(s - r), s - r)
        P = c + unit(P - c) * r
        t = grid(len(cs[0]), len(cs[1]))
        a_ = P[t]
        fn = np.cross(a_[:, 1] - a_[:, 0], a_[:, 2] - a_[:, 0])
        if fn[:, ax].sum() * sg < 0:
            t = t[:, ::-1]
        V.append(P)
        T.append(t + n)
        n += len(P)

    for ax in range(3):
        for sg in (-1, 1):
            face(ax, sg)
    V = np.concatenate(V)
    T = np.concatenate(T)
    return tidy(V, T)


def rot(ax, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[ax]


def patch(outline, size, holes=(), lines=(), pts=None, minang=25):
    "quality triangulation of a 2D outline (with inner lines that become edges) -> points, triangles"
    O = [np.asarray(outline, float)]
    seg = [np.stack([np.arange(len(O[0])), (np.arange(len(O[0])) + 1) % len(O[0])], 1)]
    n = len(O[0])
    hol = []
    for h, inside in holes:
        h = np.asarray(h, float)
        O.append(h)
        seg.append(np.stack([np.arange(len(h)), (np.arange(len(h)) + 1) % len(h)], 1) + n)
        n += len(h)
        hol.append(inside)
    for l, cl in lines:
        l = np.asarray(l, float)
        O.append(l)
        k = np.arange(len(l) if cl else len(l) - 1)
        seg.append(np.stack([k, (k + 1) % len(l)], 1) + n)
        n += len(l)
    if pts is not None and len(pts):
        O.append(np.asarray(pts, float))
    d = dict(vertices=np.concatenate(O), segments=np.concatenate(seg))
    if hol:
        d["holes"] = np.array(hol)
    r = _tri.triangulate(d, f"pq{minang}a{size*size*.55:.9f}Q" if size else "pQ")
    P = r["vertices"]
    T = r["triangles"].astype(np.int64)
    a = P[T]
    T[np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) < 0] = T[np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]) < 0][
        :, ::-1
    ]
    return P, T


def lensmesh(F, outline, kind, insets, size, span=(-1.0, 3.6)):
    "clean mesh of a lamp cover: 2D outline seen at 45 degrees (kind f/r), extra edges at the given insets, points solved onto F=0"
    import shapely.geometry as sg

    pg = sg.Polygon(outline)
    lines = []
    for i in insets:
        q = np.array(pg.buffer(-i, join_style=1).exterior.coords)[:-1]
        lines.append((resample(q, step=size * 0.8, closed=True), True))
    P, T = patch(resample(outline, step=size * 0.55, closed=True), size, lines=lines, minang=22)
    D = 1 / np.sqrt(2)
    pt = lambda t: (
        np.stack([(t - P[:, 0]) * D, (t + P[:, 0]) * D, P[:, 1]], 1)
        if kind == "f"
        else np.stack([(P[:, 0] - t) * D, (P[:, 0] + t) * D, P[:, 1]], 1)
    )
    c = (0.35, 1.5) if kind == "f" else (1.8, 3.2)
    t = bis(lambda t: F(pt(t)), np.full(len(P), c[0]), np.full(len(P), c[1]))
    return P, T, pt(t)


def bis(F, lo, hi, it=34):
    "root of F between lo (inside) and hi (outside), arrays"
    a = np.array(lo, float)
    b = np.array(hi, float)
    for _ in range(it):
        m = 0.5 * (a + b)
        f = F(m) < 0
        a = np.where(f, m, a)
        b = np.where(f, b, m)
    return 0.5 * (a + b)
