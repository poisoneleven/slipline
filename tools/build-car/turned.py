# what the wheels of all cars share. A wheel in its own frame: x forward, y outwards, z up, origin at the hub
from kit import *


def polar(r, a, y):
    return np.stack([r * np.sin(a), np.broadcast_to(y, np.shape(a * np.ones_like(r))), r * np.cos(a)], -1)


def outward(V, T, up=1):
    a = V[T]
    return T if np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])[:, 1].sum() * up > 0 else T[:, ::-1]


def tyre(K, side, crown, tread, grooves, n=60):
    """side: the inner side wall as (radius, y), from the bead to the shoulder; crown: radius of the tread at y; tread: half
    its width; grooves: (y, half width at the top, half width at the bottom, depth). -> length of the section"""
    side = np.array(side, float)
    tr = [(crown(-tread), -tread)]
    for g, w, v, d in grooves:
        tr += [(crown(g - w), g - w), (crown(g) - d, g - v), (crown(g) - d, g + v), (crown(g + w), g + w)]
    tr += [(crown(tread), tread)]
    pr = np.concatenate([side, np.array(tr), side[::-1] * [1, -1]])
    m = len(pr)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]
    # split the section at sharp edges so the grooves stay crisp
    d = unit(np.diff(pr, axis=0))
    nr = np.stack([d[:, 1], -d[:, 0]], 1)
    nr = nr if (nr * (pr[:-1] - [0.27, 0])).sum() > 0 else -nr
    rows = []
    nn = []
    ss_ = []
    seg = []
    k = 0
    for i in range(m):
        a = nr[i - 1] if i > 0 else nr[0]
        b = nr[i] if i < m - 1 else nr[-1]
        if (a * b).sum() < 0.80:
            rows += [pr[i], pr[i]]
            nn += [a, b]
            ss_ += [s[i]] * 2
            k += 2
        else:
            rows.append(pr[i])
            nn.append(unit(a + b))
            ss_.append(s[i])
            k += 1
        if i < m - 1:
            seg.append(k - 1)
    R = np.array(rows)
    Q = np.array(nn)
    M_ = len(R)
    a = np.linspace(0, 2 * np.pi, n + 1)
    turn = lambda A: np.stack(
        [
            A[:, 0][None] * np.cos(a)[:, None],
            np.broadcast_to(A[:, 1][None], (n + 1, M_)),
            A[:, 0][None] * np.sin(a)[:, None],
        ],
        -1,
    ).reshape(-1, 3)
    V = turn(R)
    N = turn(Q)
    T = []
    for g in seg:
        i = np.arange(n)
        A = i * M_ + g
        B = (i + 1) * M_ + g
        T += [np.stack([A, B, B + 1], 1), np.stack([A, B + 1, A + 1], 1)]
    T = np.concatenate(T)
    f = V[T]
    fn = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
    T = T if (fn * N[T[:, 0]]).sum() > 0 else T[:, ::-1]
    K.add(
        "Tire",
        V,
        T,
        N,
        uv=np.stack([np.repeat(np.linspace(0, 1, n + 1), M_), np.tile(np.array(ss_) / s[-1], n + 1)], 1),
    )
    return s[-1]


# ---- rim faces laid out in the plane (x, z), y is their height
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
