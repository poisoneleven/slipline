# windscreen and rear window: each is a pane of its own with one calm surface, laid through the edge of its opening in the body
import shapely.geometry as sg
from surfaces import *
from onbody import zt
from kit import patch, grid, facing

GAP, DEEP, SEAL = 0.0035, 0.0020, 0.0055  # dark gap around the glass; how far glass and seal lie below the paint


# height of a pane above (x, y) with q = x - xm and w = y * y: the powers of (q, w), see surfaces.py, and their factors. Fitted to the
# edges of the openings under one condition: the glass bends the same way everywhere, so that it mirrors without waves


def soft(p, r):
    return p.buffer(-r, quad_segs=12).buffer(r, quad_segs=12)


def flip(h):  # (x, y) of the left half -> closed outline
    return np.concatenate([h, (h * [1, -1])[::-1]])


def left(p, step, front):  # its left half as an open line over the side, from the middle in front to the middle behind (or back)
    q = np.array(p.intersection(sg.box(-5, 0, 2, 2)).exterior.coords)[:-1]
    q = q if sg.Polygon(q).exterior.is_ccw else q[::-1]
    m = np.flatnonzero(np.abs(q[:, 1]) < 1e-9)
    f, r = m[q[m, 0].argmax()], m[q[m, 0].argmin()]
    q = np.roll(q, -f, 0)[: (r - f) % len(q) + 1]
    q[[0, -1], 1] = 0
    q = np.array(sg.LineString(q).simplify(0.0001).coords)
    n = np.maximum(np.ceil(np.linalg.norm(np.diff(q, axis=0), axis=1) / step), 1).astype(int)
    q = np.concatenate([q[j] + (q[j + 1] - q[j]) * np.arange(k)[:, None] / k for j, k in enumerate(n)] + [q[-1:]])
    return q if front else q[::-1]


# ---- the openings, seen from above: across the top, down the side, along the bottom
_y = lambda a, b, n=26: np.linspace(a, b, n)
ws_top = lambda y: -1.1890 - 0.075 * (np.clip(np.abs(y) - 0.25, 0, None) / 0.28) ** 2.6
bonnet = lambda y: -0.4000 - 0.17 * np.abs(y) ** 2 - 0.69 * np.abs(y) ** 6  # the bonnet's rear edge
rs_top = lambda y: -2.5060 + 0 * y
rs_low = lambda y: -3.2000 + 0.19 * y**2 + 0.756 * y**6
_side = L["wscreenside"][:, :2]
_ws = np.polyfit(_side[:, 0], _side[:, 1], 3)
_rs = (-0.0932, -0.7077, -0.6485)  # measured, see the lower corners: there it meets rs_low


def opening(top, side, low, r_top, r_low):
    def corner(f, x):
        for _ in range(60):
            x = 0.5 * x + 0.5 * f(np.polyval(side, x))
        return x

    a, b = corner(top, -1.2 if top is ws_top else -2.5), corner(low, -0.6 if top is ws_top else -3.1)
    x = np.linspace(a, b, 40)
    ya, yb = np.polyval(side, a), np.polyval(side, b)
    h = np.concatenate([np.stack([top(_y(0, ya)), _y(0, ya)], 1), np.stack([x, np.polyval(side, x)], 1)[1:-1], np.stack([low(_y(yb, 0)), _y(yb, 0)], 1)])
    p = sg.Polygon(flip(h)).buffer(0)
    m = 0.5 * (a + b)
    halves = [soft(p, r).intersection(k) for r, k in ((r_top, sg.box(m, -2, m + (2 if a > m else -2), 2)), (r_low, sg.box(m, -2, m + (2 if b > m else -2), 2)))]
    p = halves[0].union(halves[1]).buffer(1e-6).buffer(-1e-6)
    q = np.array(p.exterior.coords)[:-1]
    return p, q if sg.Polygon(q).exterior.is_ccw else q[::-1], np.array([(a, ya), (b, yb)])


_wsP, wsO, wsC = opening(ws_top, _ws, bonnet, 0.022, 0.004)
_rsP, rsO, rsC = opening(rs_top, _rs, rs_low, 0.020, 0.024)


class Pane:
    def __init__(s, name, P, O, xm, c):
        s.name, s.P, s.O, s.xm, s.c = name, P, O, xm, c

    def z(s, x, y):
        q, w = np.asarray(x, float) - s.xm, np.asarray(y, float) ** 2
        return sum(c * q**i * w**j for c, (i, j) in zip(s.c, POWERS))

    def lay(s, P, off=0.0):
        "points (x, y) laid onto the glass and moved along its normal"
        x, y = np.asarray(P, float).T
        q, w = x - s.xm, y * y
        gx = sum(c * i * q ** max(i - 1, 0) * w**j for c, (i, j) in zip(s.c, POWERS) if i)
        gy = sum(c * q**i * 2 * j * y * w ** max(j - 1, 0) for c, (i, j) in zip(s.c, POWERS) if j)
        n = unit(np.stack([-gx, -gy, 0 * x + 1], 1))
        return np.stack([x, y, s.z(x, y)], 1) + n * np.reshape(off, (-1, 1) if np.ndim(off) else ()), n

    def cut(s, y, z, lo, hi):
        "where the glass has a given height, between x = lo and x = hi"
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
        a, b = np.full(y.shape, lo), np.full(y.shape, hi)
        up = s.z(a, y) > z
        for _ in range(40):
            m = 0.5 * (a + b)
            k = (s.z(m, y) > z) == up
            a, b = np.where(k, m, a), np.where(k, b, m)
        return a


WS = Pane("windscreen", _wsP, wsO, -0.90, (1.187, -0.488, -0.050, -0.110, -0.453, -0.285, 1.186, -1.017))
RS = Pane("rear window", _rsP, rsO, RSX, RSC)

# ---- the body meets the glass: around the openings its surface is lifted or lowered by the few millimetres that are missing
_X, _Y, _STEP, _FADE, _FAR = -3.40, 0.0, 0.004, 0.062, 0.35  # _FAR: towards the roof, where a short dip would mirror as a bright band


def _lift():
    from scipy.ndimage import gaussian_filter, spline_filter
    from scipy.spatial import cKDTree

    gx, gy = np.meshgrid(np.arange(_X, -0.30, _STEP), np.arange(_Y, 0.92, _STEP), indexing="ij")
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    out = np.zeros(len(G))
    for S in (WS, RS):
        e = resample(S.O, 1400, closed=True)
        d = S.z(e[:, 0], e[:, 1]) - zt(upper, e[:, 0], np.abs(e[:, 1]))
        if S is WS:  # its lower edge is the bonnet
            d = d * ss(-e[:, 0], 0.615, 0.70)
        else:  # its lower edge lies on the boot lid by itself
            d = d * (1 - ss(-e[:, 0], 2.90, 3.05) * (1 - ss(np.abs(e[:, 1]), 0.57, 0.64)))
        k = 9
        d = np.convolve(np.r_[d[-k:], d, d[:k]], np.ones(2 * k + 1) / (2 * k + 1), "valid")
        r, i = cKDTree(e).query(G)
        inside = sdf(G, S.O) < 0
        roof = (G[:, 0] - e[i][:, 0]) * (1 if S is RS else -1) / np.maximum(r, 1e-6)  # 1: straight on to the roof, 0: sideways
        out += d[i] * np.where(inside, 1, 1 - ss(r, 0.0, _FADE + (_FAR - _FADE) * ss(roof, 0.3, 0.9))) * (np.abs(G[:, 0] - S.xm) < 0.92)
    return spline_filter(gaussian_filter(out.reshape(gx.shape), 1.5, mode="nearest"), mode="nearest")  # bends smoothly: paint mirrors every step


_LIFT = _lift()


def lift(x, y):
    from scipy.ndimage import map_coordinates

    return map_coordinates(_LIFT, [(x - _X) / _STEP, (np.abs(y) - _Y) / _STEP], order=3, mode="nearest", prefilter=False)


def body(P):
    k = (P[:, 2] > 0.84) & (P[:, 0] < -0.55) & (P[:, 0] > -3.35)
    if not k.any():
        return upper(P)
    Q = P.copy()
    Q[k, 2] -= lift(P[k, 0], P[k, 1])
    return upper(Q)


# ---- the black panel between bonnet and windscreen: it lies over the glass's lower edge
PANEL = 0.062  # how far it reaches back from the bonnet


def edge_z(y):
    return zt(U, bonnet(y), np.abs(y))


def panel(t, y):
    "height of the panel; t runs from 0 at the bonnet to 1 on the glass"
    x = bonnet(y) - PANEL * t
    a, b = edge_z(y) - 0.0150, WS.z(bonnet(y) - PANEL, y) + 0.0035
    return x, a + (b - a) * t


# ---- the clear parts inside the black borders
def border(P, top, side, low, xt, xl, r):
    "the opening made smaller: by top, side and low along its three edges"
    c = 0.5 * (xt + xl)
    s = 1 if xt > xl else -1
    k = P.buffer(-side, join_style=2)
    y = np.linspace(-0.8, 0.8, 81)
    f, g = (ws_top, bonnet) if P is _wsP else (rs_top, rs_low)
    k = k.intersection(sg.Polygon(np.concatenate([np.stack([f(y) - s * top, y], 1), np.stack([g(y) + s * low, y], 1)[::-1]])).buffer(0))
    return soft(k, r)


wsG = border(_wsP, 0.040, 0.034, PANEL + 0.030, -1.19, -0.40, 0.030)
_tab = soft(sg.box(-1.25, -0.045, -1.088, 0.045), 0.018)  # the mirror is glued to this
wsG = soft(wsG.difference(_tab), 0.012)
rsG = border(_rsP, 0.038, 0.040, 0.042, -2.506, -3.205, 0.030)


def parts():
    "borders, clear glass, seals and the panel, left half; everything on the panes' own surfaces"
    out = {}
    for k, S, G, n0, n1, ns in (("ws", WS, wsG, "wsborder", "wsglass", "wsseal"), ("rs", RS, rsG, "rsborder", "rsglass", "rsseal")):
        E = S.P.buffer(-GAP, quad_segs=8)
        if k == "ws":  # the glass ends below the panel
            y = np.linspace(-0.8, 0.8, 81)
            E = E.intersection(sg.Polygon(np.concatenate([np.stack([bonnet(y) - 0.70 * PANEL, y], 1), [(-2, 0.8), (-2, -0.8)]])).buffer(0))
        o, i = left(E, 0.024, True), left(G, 0.024, True)
        c = np.linspace(o[-1, 0], o[0, 0], 20)[1:-1]
        c = c[(np.abs(c - i[0, 0]) > 0.012) & (np.abs(c - i[-1, 0]) > 0.012)]
        P, T = patch(np.concatenate([o, np.stack([c, 0 * c], 1)]), 0.085, lines=[(i, False)], minang=20)
        P[np.abs(P[:, 1]) < 1e-9, 1] = 0
        V, N = S.lay(P)
        T = facing(V, T, N[T].mean(1))
        m = sdf(P[T].mean(1), i) < 0
        for name, s in ((n0, ~m), (n1, m)):
            j = np.unique(T[s])
            q = np.zeros(len(V), int)
            q[j] = np.arange(len(j))
            out[name] = V[j], q[T[s]], N[j]
        # the seal closes the gap: from the glass's edge down, then outwards below the paint
        e = o
        d = np.gradient(e, axis=0)
        d = unit(np.stack([d[:, 1], -d[:, 0]], 1))
        d[[0, -1], 1] = 0
        d = unit(d)
        rows = [S.lay(e, -DEEP)[0], S.lay(e, -SEAL)[0], S.lay(e + d * (GAP + 0.0015), -SEAL)[0]]
        W, T = np.concatenate(rows), grid(3, len(e))
        n = S.lay(e)[1]
        row, col = T.min(1) // len(e), T.min(1) % len(e)
        want = np.where(row[:, None] == 0, np.concatenate([d, 0 * d[:, :1]], 1)[col], n[col])
        out[ns] = W, facing(W, T, want), None
    y = np.linspace(0, 0.735, 30)
    R = [np.stack([bonnet(y) + 0.012, y, edge_z(y) - 0.0165], 1)] + [np.stack([*np.array([panel(t, y)[0], y]), panel(t, y)[1]], 1) for t in (0.0, 0.5, 1.0)]
    x, z = panel(1.0, y)
    R.append(np.stack([x - 0.001, y, z - 0.008], 1))  # its rear edge, down to the glass
    Q, T = np.concatenate(R), grid(5, len(y))
    out["wspanel"] = Q, facing(Q, T, np.broadcast_to([-0.3, 0, 1.0], (len(T), 3))), None
    return out


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=170)
    for S in (WS, RS):
        e = resample(S.O, 90, closed=True)
        e = e[(e[:, 1] >= 0) & (e[:, 0] < -0.72)]
        d = S.z(e[:, 0], e[:, 1])
        print(S.name, "above its opening's edge, mm:", (1e3 * (d - zt(upper, e[:, 0], e[:, 1]))).round(1)[::3], "after the lift:", (1e3 * (d - zt(body, e[:, 0], e[:, 1]))).round(1)[::3])
    print("corners", wsC.round(3).tolist(), rsC.round(3).tolist())
    y = np.linspace(0, 0.7, 8)
    print("bonnet edge", bonnet(y), edge_z(y))
    print("panel ends ", panel(1.0, y)[1], "glass", WS.z(bonnet(y) - PANEL, y))
    x = np.linspace(-1.25, -0.45, 9)
    for k in (0, 0.3, 0.5):
        print("windscreen at y", k, WS.z(x, 0 * x + k))
    for k, (v, t, n) in parts().items():
        print(k, len(v), "points", len(t), "triangles", v.min(0), v.max(0))
