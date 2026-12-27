# the windscreen: a pane of its own with one calm surface, set into the opening of the body. Its edges, its bow and the
# printed black border were measured in seven photographs at once ("pane", "clear" and three of the lines in shape.json)
import shapely.geometry as sg
from surfaces import *
from kit import patch, grid, facing

_P, _C = SH["pane"], SH["clear"]
GAP, DEEP, SEAL = 0.0035, 0.0022, 0.0050  # dark gap around the glass; how far glass and seal lie below the paint


def pane(x, y):  # height of the glass
    u, v = (x - _P["x0"]) / _P["xs"], np.abs(y) / _P["ys"]
    return sum(c * u**i * v ** (2 * j) for i, j, c in _P["c"])


def lay(P, off=0.0):
    "points (x, y) laid onto the glass and moved along its normal"
    x, y = np.asarray(P, float).T
    u, v = (x - _P["x0"]) / _P["xs"], y / _P["ys"]
    gx = sum(c * i * u ** max(i - 1, 0) * v ** (2 * j) for i, j, c in _P["c"]) / _P["xs"]
    gy = sum(c * 2 * j * u**i * v ** max(2 * j - 1, 0) for i, j, c in _P["c"]) / _P["ys"]
    n = unit(np.stack([-gx, -gy, 0 * x + 1], 1))
    return np.stack([x, y, pane(x, y)], 1) + n * np.reshape(off, (-1, 1) if np.ndim(off) else ()), n


def on_pane(y, z):  # where the glass has a given height
    y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
    a, b = np.full(y.shape, -0.9), np.full(y.shape, 0.12)
    for _ in range(40):
        m = 0.5 * (a + b)
        k = pane(m, y) > z
        a, b = np.where(k, m, a), np.where(k, b, m)
    return a


flip = lambda h: np.concatenate([h, (h * [1, -1])[::-1]])  # (x, y) of the left half -> closed outline
half = lambda p: p[p[:, 1] >= -1e-6][:, :2] * [1, 1]


def soft(p, r):
    return p.buffer(-r, quad_segs=12).buffer(r, quad_segs=12)


# ---- the opening in the body, seen from above: across the top, down the side, along the bonnet's rear edge
_t = half(L["wscreentop"])
_t = _t[np.argsort(_t[:, 1])]
_b = L["cowl"][np.argsort(L["cowl"][:, 1])]
_b = _b[_b[:, 1] >= -1e-6]
_open = sg.Polygon(flip(np.concatenate([_t, L["wscreenside"][1:-1, :2], _b[::-1, :2]]))).buffer(0)
_open = soft(_open, 0.020).union(_open.intersection(sg.box(-0.6, -1, 1, 1))).buffer(0)
wsO = np.array(_open.exterior.coords)[:-1]


# ---- the black panel between bonnet and glass; the glass runs on below it
def cowl(y):  # the bonnet's rear edge: x and height
    return np.interp(np.abs(y), _b[:, 1], _b[:, 0]), np.interp(np.abs(y), _b[:, 1], _b[:, 2])


def panel(x, y):
    a, z = cowl(y)
    return z - 0.0120 - 0.05 * np.clip(a - x, 0, None) - 0.10 * np.clip(x - a, 0, None)


def _low(y):  # where the glass comes out from under the panel
    a = cowl(y)[0]
    lo, hi = a - 0.35, a.copy()
    for _ in range(40):
        m = 0.5 * (lo + hi)
        k = pane(m, y) > panel(m, y)
        lo, hi = np.where(k, m, lo), np.where(k, hi, m)
    return lo


# ---- the glass (left half) with the clear part inside the black border
_y = np.linspace(-0.75, 0.75, 121)
_x = np.minimum(_low(_y), cowl(_y)[0]) + 0.012
_glass = _open.buffer(-GAP, quad_segs=8).intersection(sg.Polygon(np.concatenate([np.stack([_x, _y], 1), [(-2, 0.75), (-2, -0.75)]]))).buffer(0)
_u = np.linspace(-1.05, 0.10, 90)
_w = np.polyval(_C["side"], _u)
_v = np.linspace(-0.75, 0.75, 121)
_clear = sg.Polygon(np.concatenate([np.stack([_u, _w], 1), np.stack([_u, -_w], 1)[::-1]]))
_clear = _clear.intersection(sg.Polygon(np.concatenate([np.stack([np.polyval(_C["low"][::-1], _v**2), _v], 1), np.stack([np.polyval(_C["top"][::-1], _v**2), _v], 1)[::-1]])))
_u = np.linspace(-0.95, -0.750, 80)
_w = 0.038 + 0.080 * np.exp(-np.clip(_u + 0.848, 0, None) / 0.014)
_tab = soft(sg.Polygon(np.concatenate([np.stack([_u, _w], 1), np.stack([_u, -_w], 1)[::-1]])), 0.012)  # the mirror is glued to this
_clear = soft(_clear, 0.032).difference(_tab)


def left(p, step):  # its left half as an open line from the middle in front to the middle behind, both points on y = 0
    q = np.array(p.intersection(sg.box(-2, 0, 1, 1)).exterior.coords)[:-1]
    q = q if sg.Polygon(q).exterior.is_ccw else q[::-1]
    m = np.flatnonzero(np.abs(q[:, 1]) < 1e-9)
    f, r = m[q[m, 0].argmax()], m[q[m, 0].argmin()]
    q = np.roll(q, -f, 0)[: (r - f) % len(q) + 1]
    q[[0, -1], 1] = 0
    q = np.array(sg.LineString(q).simplify(0.0001).coords)  # dense in the corners, up to step long elsewhere
    n = np.maximum(np.ceil(np.linalg.norm(np.diff(q, axis=0), axis=1) / step), 1).astype(int)
    return np.concatenate([q[j] + (q[j + 1] - q[j]) * np.arange(k)[:, None] / k for j, k in enumerate(n)] + [q[-1:]])


def parts():
    "border, clear glass and seal, all on the pane's own surface, left half"
    o, i = left(_glass, 0.024), left(_clear, 0.024)
    c = np.linspace(o[-1, 0], o[0, 0], 40)[1:-1]
    c = c[(np.abs(c - i[0, 0]) > 0.012) & (np.abs(c - i[-1, 0]) > 0.012)]  # its middle line; there it meets the other half
    P, T = patch(np.concatenate([o, np.stack([c, 0 * c], 1)]), 0.040, lines=[(i, False)], minang=24)
    P[np.abs(P[:, 1]) < 1e-9, 1] = 0
    V, N = lay(P)
    T = facing(V, T, N[T].mean(1))
    k = sdf(P[T].mean(1), np.concatenate([i, i[:1]])[:-1]) < 0
    out = {}
    for name, s in (("wsborder", ~k), ("wsglass", k)):
        j = np.unique(T[s])
        m = np.zeros(len(V), int)
        m[j] = np.arange(len(j))
        out[name] = V[j], m[T[s]], N[j]
    # the seal closes the gap: from the glass's edge down, then outwards below the paint
    e = o[1:-1] if o[0, 1] else o
    d = np.gradient(e, axis=0)
    d = unit(np.stack([d[:, 1], -d[:, 0]], 1))
    d[[0, -1], 1] = 0
    rows = [lay(e, -DEEP)[0], lay(e, -SEAL)[0], lay(e + unit(d) * (GAP + 0.0015), -SEAL)[0]]
    S, T = np.concatenate(rows), grid(3, len(e))
    n = lay(e)[1]
    row, col = T.min(1) // len(e), T.min(1) % len(e)
    want = np.where(row[:, None] == 0, np.concatenate([unit(d), 0 * d[:, :1]], 1)[col], n[col])
    out["wsseal"] = S, facing(S, T, want), None
    # the panel in front of the glass
    y = np.linspace(0, 0.655, 28)
    a, z = cowl(y)
    b = np.minimum(_low(y), a) - 0.020
    R = [np.stack([x, y, panel(x, y)], 1) for x in (a + 0.012, a, a + (b - a) * 0.35, a + (b - a) * 0.70, b)]
    Q, T = np.concatenate(R), grid(5, len(y))
    out["wspanel"] = Q, facing(Q, T, np.broadcast_to([0, 0, 1.0], (len(T), 3))), None
    return out


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=170)
    y = np.linspace(0, 0.64, 9)
    print("opening", len(wsO), "points; bonnet edge", cowl(y)[0], "glass begins", _low(y), "clear from", np.polyval(_C["low"][::-1], y**2))
    for k, (v, t, n) in parts().items():
        print(k, len(v), "points", len(t), "triangles", v.min(0), v.max(0))
