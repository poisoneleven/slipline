# meshes the outer panels and cuts them along the measured lines -> parts.pkl (left half, y >= 0)
import sys, time, pickle
import shapely.geometry as sg
import onbody
from surfaces import *
from surfaces import _crease as crease_, _step as step_
from onbody import *
from kit import crease
import screen as glass_
from screen import wsO, rsO, body, WS, RS, bonnet

H_ = float(sys.argv[1]) if len(sys.argv) > 1 else 0.012
onbody.BACK = -4.05


def closed(p, r=0.0, n=120):
    "a closed outline with evenly spaced points; r rounds its corners"
    g = sg.Polygon(p).buffer(0)
    if r:
        g = g.buffer(-r, quad_segs=8).buffer(2 * r, quad_segs=8).buffer(-r, quad_segs=8)
    q = np.array(g.exterior.coords)[:-1]
    return resample(q if sg.Polygon(q).exterior.is_ccw else q[::-1], n, closed=True)


def inset(p, d, n=None):
    q = np.array(sg.Polygon(p).buffer(-d, join_style=1, quad_segs=6).exterior.coords)[:-1]
    q = q if sg.Polygon(q).exterior.is_ccw else q[::-1]
    return q if n is None else resample(q, n, closed=True)


both = lambda half: np.concatenate([half, (half * [-1, 1])[::-1]])  # (y, z) of the left half -> closed outline
curve = lambda p, it=2, n=200: smooth(resample(np.asarray(p, float), n), it * 12, closed=False)
A_ = lambda *p: np.array(p, float)
_big = lambda g: max(g.geoms, key=lambda a: a.area) if hasattr(g, "geoms") else g
_poly = lambda g: np.array(_big(g).exterior.coords)[:-1]
calm = lambda p, it, n=170: smooth(resample(np.asarray(p, float), n, closed=True), it, closed=True)

# ---- lamps, seen at 45 degrees: (way across the corner, height)
lampO = closed(calm(V45f(L["lamp"][:-1]), 8), 0.003, 150)
_o = sg.Polygon(calm(V45r(L["taillight"][:-1]), 8, 220)).buffer(0)
_g = L["bootgap"][(L["bootgap"][:, 1] > 0.52) & (L["bootgap"][:, 2] > 0.70)]
GAP45 = np.polyfit(_g[:, 2], V45r(_g)[:, 0], 2)  # the gap beside the boot lid runs through them
_z = np.linspace(0.68, 1.0, 20)
_half = lambda a, b: sg.Polygon(np.concatenate([np.stack([np.polyval(GAP45, _z) + a, _z], 1), np.stack([np.polyval(GAP45, _z) + b, _z], 1)[::-1]])).buffer(0)
tailO = closed(_poly(_o.intersection(_half(0.0024, 0.8))), 0.004, 170)
tailI = closed(_poly(_o.intersection(_half(-0.8, -0.0024))), 0.004, 120)
tailU = closed(_poly(_o), 0.0, 260)  # both in one opening: between them there is only a dark gap
# ---- hollow for the number plate in the boot lid, seen from behind (y, z)
_r = A_((0.0, 0.8570), (0.2900, 0.8550), (0.3120, 0.8480), (0.3200, 0.8100), (0.3280, 0.7700), (0.3380, 0.7350), (0.3540, 0.7060), (0.3770, 0.6840), (0.4040, 0.6705), (0.3900, 0.6660), (0.0, 0.6660))
recO = closed(both(_r[::-1]), 0.004, 260)
# ---- kidneys, seen from the front (y, z): the frame's outer edge and, inside it, the bars; outwards the frame widens into a field of
# chrome that reaches the lamp
kidO = closed(calm(L["kidney"][:-1, 1:], 8), 0.003, 150)
_y = A_((0.50, 0.290), (0.52, 0.306), (0.55, 0.3255), (0.58, 0.3390), (0.61, 0.3480), (0.64, 0.3540), (0.68, 0.3590))
kidI = closed(_poly(sg.Polygon(kidO).buffer(-0.0075).intersection(sg.Polygon([(0, 0.4), *_y[:, ::-1], (0, 0.8)]))), 0.010, 150)
# ---- side windows, seen from the side: the dark band and what is in it
# (their outline, dlo, stands in surfaces.py)


def _inner():
    d = resample(dlo, 420, closed=True)
    t = unit(np.roll(d, -1, 0) - np.roll(d, 1, 0))
    n = np.stack([-t[:, 1], t[:, 0]], 1)  # inwards
    low = n[:, 1] > 0.6  # along the bottom
    w = np.where(low, 0.011, np.interp(-d[:, 0], [0.7, 1.95, 2.15, 2.60, 2.75, 2.9], [0.016, 0.017, 0.022, 0.025, 0.033, 0.034]))
    k = np.ones(15) / 15
    w = np.convolve(np.r_[w[-7:], w, w[:7]], k, "valid")
    return closed(_poly(sg.Polygon(d + n * w[:, None]).buffer(0)), 0.008, 360)


dloI = _inner()
gapg = lambda z: np.interp(z, [0.90, 0.96, 1.10, 1.22, 1.34], [-2.0880, -2.0720, -2.0350, -2.0030, -1.9710])  # rear edge of the door's glass
_z = np.linspace(0.86, 1.36, 30)
_cutx = lambda a, b: sg.Polygon(np.concatenate([np.stack([gapg(_z) + a, _z], 1), np.stack([gapg(_z) + b, _z], 1)[::-1]])).buffer(0)
_in = sg.Polygon(dloI)
gF = closed(_poly(_in.intersection(_cutx(0.0022, 1.6))), 0.004, 200)  # the door's glass
pillar = closed(_poly(_in.intersection(_cutx(-0.0270, -0.0022))), 0.0015, 90)  # the strip on the pillar behind it
gB = closed(_poly(_in.intersection(_cutx(-1.2, -0.0295))), 0.010, 200)  # the rear side window with its black border
_q = _in.buffer(-0.015).intersection(_cutx(-1.2, -0.105))
gQ = closed(_poly(_q), 0.022, 150)  # its clear part
# ---- the roof is a dark panel of carbon between two painted rails; seen from above (x, y)
SEAM = A_((-1.2200, 0.5400), (-1.3200, 0.5460), (-1.5000, 0.5500), (-1.8000, 0.5540), (-2.1000, 0.5570), (-2.4000, 0.5595), (-2.6200, 0.5600))
_s = curve(SEAM, 1, 60)
roofO = closed(_poly(sg.Polygon(np.concatenate([_s, (_s * [1, -1])[::-1]])).difference(sg.Polygon(wsO).buffer(0.0035)).difference(sg.Polygon(rsO).buffer(0.0035))), 0.004, 400)
_w = np.interp(-_s[:, 0], [1.28, 1.34, 2.52, 2.58], [0.0075, 0.0075, 0.0075, 0.0075])
_s2 = _s - np.stack([0 * _w, _w], 1)
roofI = closed(_poly(sg.Polygon(roofO).intersection(sg.Polygon(np.concatenate([_s2, (_s2 * [1, -1])[::-1]])))), 0.0, 400)  # the panel itself between two black seams
# ---- intakes: the middle one seen from the front, the outer one at 45 degrees; it is open at the bottom, see front.py
_i = A_((0.0, 0.3580), (0.158, 0.3545), (0.256, 0.3470), (0.300, 0.3425), (0.322, 0.3390), (0.338, 0.3310), (0.350, 0.3170), (0.365, 0.2980), (0.380, 0.2760), (0.395, 0.2500), (0.406, 0.2290), (0.4125, 0.2145), (0.411, 0.2060), (0.400, 0.2015), (0.365, 0.1965), (0.304, 0.1900), (0.222, 0.1860), (0.140, 0.1855), (0.0, 0.1860))
intO = closed(calm(both(_i[::-1]), 3, 300), 0.006, 240)
outO = A_((-0.2405, 0.3120), (-0.2280, 0.3330), (-0.2035, 0.3660), (-0.1780, 0.3830), (-0.1470, 0.3915), (-0.1170, 0.3960), (-0.0445, 0.4020), (0.0, 0.4040), (0.0600, 0.4050), (0.1000, 0.4040), (0.1300, 0.3990), (0.1490, 0.3870), (0.1640, 0.3695), (0.1760, 0.3470), (0.1870, 0.3110), (0.1950, 0.2780), (0.2035, 0.2350), (0.2170, 0.1680), (0.2290, 0.1200), (-0.1500, 0.1200), (-0.1660, 0.1850), (-0.1790, 0.2130), (-0.1900, 0.2340), (-0.2050, 0.2570), (-0.2220, 0.2850))
outO = closed(outO, 0.005, 220)
# ---- air outlet in the front wing: a slanting slot behind its edge, seen from the side
_v = resample(VENT, 40)
_w = np.interp(_v[:, 1], [0.546, 0.552, 0.561, 0.581, 0.605, 0.651, 0.675, 0.704, 0.729], [0, 0.0120, 0.0240, 0.0275, 0.0285, 0.0300, 0.0320, 0.0305, 0.0255])  # how wide it is, measured in the same photograph
ventO = closed(np.concatenate([_v + [0.0006, 0], (_v - np.stack([_w, 0 * _w], 1))[::-1]]), 0.002, 150)
# ---- rear bumper, seen from behind (y, z): the black diffuser in the middle, the hollows at the corners
_v = A_((0.0, 0.3820), (0.150, 0.3800), (0.250, 0.3775), (0.330, 0.3730), (0.370, 0.3680), (0.400, 0.3590), (0.430, 0.3390), (0.455, 0.3170), (0.478, 0.2960), (0.500, 0.2700), (0.505, 0.20))
insO = closed(both(np.concatenate([_v, [(0.0, 0.18)]])[::-1]), 0.0, 260)
holO = A_((0.7120, 0.3100), (0.7180, 0.3440), (0.7170, 0.3930), (0.7085, 0.4340), (0.6945, 0.4600), (0.6720, 0.4730), (0.6270, 0.4800), (0.5480, 0.4815), (0.4870, 0.4800), (0.4520, 0.4750), (0.4350, 0.4600), (0.4380, 0.4300), (0.4520, 0.3900), (0.4680, 0.3600), (0.4850, 0.3350), (0.5030, 0.3130), (0.5300, 0.3050), (0.6050, 0.3020), (0.6700, 0.3000), (0.7000, 0.3000))
holO = closed(calm(holO, 2), 0.006, 200)
holI = A_((0.5150, 0.290), (0.5030, 0.3130), (0.4850, 0.3350), (0.4680, 0.3600), (0.4520, 0.3900), (0.4380, 0.4300), (0.4350, 0.4600), (0.440, 0.480))  # towards the middle they fade out
SLOT = 0.3640  # height of the dark slot in them, above the wing at their foot


def hollow_(P, wing=False):  # how far they lie back: deeper towards the bottom, where a wing comes back out
    y, z = np.abs(P[:, 1]), P[:, 2]
    d = np.interp(z, [0.298, 0.310, SLOT], [0.001, 0.004, 0.039]) if wing else np.interp(z, [0.33, 0.480], [0.034, 0.013])
    return d * ss(y - np.interp(z, holI[:, 1], holI[:, 0]), 0.0, 0.085)


def tailline(P):  # height of the gap above the rear bumper: below the boot lid, then over the angle around the tail
    t = np.degrees(polar(P, False)[1])
    return np.where(np.abs(P[:, 1]) < 0.60, foot(P[:, 1]), TL(np.clip(t, 30, 86)))


def slope(P, front):  # the bumper's slope below lamps and boot lid: 0 at its top, 1 at its crease
    t = polar(P, front)[1]
    lo, hi = (f(t) for f in step_["front" if front else "rear"])
    return (hi - P[:, 2]) / (hi - lo)


TL = PchipInterpolator([30, 45, 48, 50.6, 52.3, 54.2, 57.8, 63.7, 69.9, 76.3, 86], [0.7445, 0.7445, 0.7510, 0.7540, 0.7395, 0.7235, 0.7050, 0.6800, 0.6560, 0.6320, 0.5960])
low_f = lambda P: np.interp(polar(P, True)[1], [0, 0.30, 0.40, 0.46, 0.50, 0.54, 0.62, 0.90, 0.97, 1.12, 1.5], [0.1590, 0.1610, 0.1690, 0.1790, 0.1940, 0.2110, 0.2150, 0.1680, 0.1680, 0.1640, 0.1620])  # lower edges of both bumpers
low_r = lambda P: np.interp(polar(P, False)[1], [0, 0.45, 0.62, 0.76, 0.84, 1.0, 1.2, 1.5], [0.300, 0.2920, 0.2920, 0.2920, 0.2850, 0.2420, 0.2360, 0.2340])

# ---- crisp edges, as functions that are 0 on them, and how far from them the surface is itself again: the boot lid's lip, the lower edge
# of the air outlet, both creases along the side, the edge of the bonnet's dome. They are kept as lines when the mesh is thinned out, and each side has its own normals
def _lip(P):  # where the lid's face meets its top, and beside the lid the wing's side its top
    return np.where(np.abs(P[:, 1]) < 0.589, face(P[:, 1], P[:, 2]) - P[:, 0], flanks(P)[0] - flare(P)) - P[:, 2] + deck(P[:, 0], P[:, 1])


_else = lambda ok, v: np.where(ok, v, 0.5)
_flank = lambda P, a, b: (P[:, 0] < -a) & (P[:, 0] > -b) & (np.abs(P[:, 1]) > 0.6) & (P[:, 2] > 0.70) & (P[:, 2] < 0.95)
CRISP = (
    (lambda P: _else((P[:, 0] < -3.55) & (np.abs(P[:, 1]) < 0.655) & (P[:, 2] > 0.95), _lip(P)), 0.0120),
    (lambda P: _else((P[:, 0] < -0.455) & (P[:, 0] > -0.670) & (np.abs(P[:, 1]) > 0.8) & (P[:, 2] > 0.49) & (P[:, 2] < 0.60), P[:, 2] - ventlow(P[:, 0])), 0.0030),
    (lambda P: _else(_flank(P, 0.346, 3.42), P[:, 2] - crestline(P[:, 0])), 0.0035),
    (lambda P: _else(_flank(P, 0.60, 3.42), P[:, 2] - footline(P[:, 0])), 0.0035),
    (lambda P: _else((P[:, 0] > -0.60) & (P[:, 0] < 0.20) & (P[:, 2] > 0.80) & (np.abs(P[:, 1]) < 0.45), ridge(P[:, 0], P[:, 1])), 0.0030),
)


def on_crisp(P, e=0.0012):
    "which crisp edges do these points lie on?"
    return np.stack([np.abs(g(P)) < e for g, _ in CRISP], 1)


def tip(F, g, P, it=6):
    "moves points to where the surface F and the line g = 0 meet, which is the tip of a crisp edge"
    P = P.copy()
    for _ in range(it):
        n, d, f, v = M.grad(F, P), M.grad(g, P), F(P), g(P)
        a, b, c = (n * n).sum(1), (n * d).sum(1), (d * d).sum(1)
        q = a * c - b * b
        ok = q > 0.02
        q = np.where(ok, q, 1)
        s, t = (b * v - c * f) / q, (b * f - a * v) / q
        h = np.where(ok[:, None], n * s[:, None] + d * t[:, None], -n * (f / np.maximum(a, 0.01))[:, None])
        P += h * np.minimum(1, 0.006 / np.maximum(np.linalg.norm(h, axis=1), 1e-9))[:, None]
    return P


def onto(F, V, near=0.0010):
    "moves corners that lie almost on a crisp edge exactly onto it"
    V = V.copy()
    for g, _ in CRISP:
        k = np.flatnonzero(np.abs(g(V)) < near)
        if len(k):
            p = tip(F, g, V[k], 4)
            ok = (np.linalg.norm(p - V[k], axis=1) < 4 * near) & (np.abs(g(p)) < 1e-4)
            V[k[ok]] = p[ok] * np.where(np.abs(V[k[ok]][:, 1:2]) < 1e-6, [1, 0, 1], [1, 1, 1])
    return V


def sided(F, P, side=None):
    "normals as if the narrow roundings of the crisp edges weren't there. side: for points right on an edge, which side they belong to (1, -1)"
    Q = P.copy()
    for i, (g, off) in enumerate(CRISP):
        k = np.abs(g(P)) < 3 * off
        if not k.any():
            continue
        p, v = P[k], g(P[k])
        d, n = M.grad(g, p), M.normals(F, p)
        l = np.maximum(np.linalg.norm(d - n * (d * n).sum(1)[:, None], axis=1), 0.3)  # v / l: distance from the edge
        t = np.where(v > 0, 1, -1) if side is None else np.where(side[k, i] != 0, side[k, i], np.where(v > 0, 1, -1))
        goal, q = np.where(np.abs(v / l) < off, t * off * l, v), p
        for a in (0.25, 0.5, 0.75, 1.0):  # along the surface, step by step: right on the edge its normal says nothing about either side
            q = tip(F, lambda X: g(X) - (v + a * (goal - v)), q, 3)
        Q[k] += q - p
    N = M.normals(F, P)
    k = np.abs(Q - P).max(1) > 0
    N[k] = M.normals(F, M.project_on(F, Q[k], 3))
    return N, k


def two_sided(F, V, T):
    "doubles the corners on crisp edges, so that each side has its own normals -> V, T, normals, where they are such"
    k = on_crisp(V)
    E, count = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_counts=True)
    rim = np.zeros(len(V), bool)
    rim[E[count == 1]] = True
    for i, (g, _) in enumerate(CRISP):  # where an edge ends within the panel, its last corner stays one
        a = E[k[E].all(1)[:, i]]
        a = a[np.abs(g(V[a].mean(1))) < 0.0012]
        k[:, i] &= np.bincount(a.ravel(), minlength=len(V)) + rim >= 2
    c = V[T].mean(1)
    code = np.zeros(T.shape, np.int64)
    for i, (g, _) in enumerate(CRISP):
        code = code * 3 + np.where(g(c) > 0, 1, 2)[:, None] * k[T][..., i]
    m = 3 ** len(CRISP)
    u, inv = np.unique(T * m + code, return_inverse=True)
    V, code = V[u // m], u % m
    q = np.stack([code // 3**i % 3 for i in range(len(CRISP))][::-1], 1)
    return V, inv.reshape(T.shape), *sided(F, V, np.array([0, 1, -1])[q])


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=180)
    t0 = time.time()
    PARTS = {}

    def cut(V, T, K, g, F, snap=0.22):
        return split(V, T, g, lock=K, proj=lambda P: M.project_on(F, P, 1), snap=snap)

    def cutaway(V, T, K, g, F):  # removes g<0
        V, T, K = cut(V, T, K, g, F)
        return V, T[~side(V, T, g)], K

    def inwards(v, t):  # points on the border moved a little into the part, so that its normals are its own
        c = np.zeros_like(v)
        k = np.zeros(len(v))
        for i in range(3):
            np.add.at(c, t[:, i], v[t].mean(1))
            np.add.at(k, t[:, i], 1)
        d = c / np.maximum(k, 1)[:, None] - v
        b = np.unique(np.concatenate([np.array(l) for l in loops(t)]))
        p = v.copy()
        p[b] += d[b] * np.minimum(0.0016 / np.maximum(np.linalg.norm(d[b], axis=1), 1e-9), 0.5)[:, None]
        return p

    def pieces(V, T, least):
        "without its separate pieces of fewer triangles: hollows inside the body, crumbs beside a cut"
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        l = connected_components(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (len(V),) * 2), False)[1][T[:, 0]]
        return compact(V, T[np.bincount(l)[l] >= least])

    def take(name, F, V, T, sel, eps=0.00035, maxlen=0.14, angle=16.0, smooth_=0, crisp=False):
        if not sel.any():
            print("empty", name)
            return
        v, t = compact(V, T[sel])
        v, t = pieces(*tidy(v, t), 20)
        n = sided(F, v)[0] if crisp else M.normals(F, v)
        a = len(t)
        v, t, n = simplify(v, t, n, eps=eps, maxlen=maxlen, angle=angle, crisp=on_crisp(v, 0.0002) if crisp else None)
        if crisp:
            v, t = tidy(onto(F, v), t)
        n = M.normals(F, inwards(v, t))
        if crisp:
            v, t, m, hit = two_sided(F, v, t)
            b = M.normals(F, inwards(v, t))
            n = np.where(hit[:, None], m, b)
        if smooth_:
            v, t, n = refine(F, v, t, n, smooth_, 0.020, 4)
        PARTS[name] = (v, t, n)
        print("  %-12s %6d -> %5d triangles" % (name, a, len(t)))

    where = lambda ok, v: np.where(ok, v, 0.5)
    fr = lambda P: (P[:, 0] > 0.2) & (P[:, 1] > 0.25)
    re = lambda P: (P[:, 0] < -3.2) & (P[:, 1] > 0.25)
    gLamp = lambda P: where(fr(P) & (P[:, 2] > 0.48), sdf(V45f(P), lampO))
    gTail = lambda P: where(re(P) & (P[:, 2] > 0.68), sdf(V45r(P), tailU))
    gRec = lambda P: where((P[:, 0] < -3.4) & (P[:, 2] > 0.60), sdf(YZ(P), recO))
    gKid = lambda P: where((P[:, 0] > 0.4) & (P[:, 2] > 0.48), sdf(YZ(P), kidO))
    gInt = lambda P: where((P[:, 0] > 0.5) & (P[:, 2] < 0.48), sdf(YZ(P), intO))
    gOut = lambda P: where(fr(P) & (P[:, 2] < 0.48), sdf(V45f(P), outO))
    gVent = lambda P: where((P[:, 1] > 0.6) & (P[:, 0] > -1), sdf(XZ(P), ventO))
    # --- body with the front bumper: one skin, the gaps in it are drawn
    V, T = M.iso(body, (-4.02, -0.03, 0.14), (0.84, 0.98, 1.44), H_, 2)
    V, T = pieces(V, T, len(T) // 2)
    a = len(T)
    V, T, _ = refine(body, V, T, M.normals(body, V), 2.5, 0.0045, 2, bend=5)  # finer where the surface bends sharply
    print("mesh", a, len(T), "%.1fs" % (time.time() - t0))
    # along crisp edges the triangles lie in rows, and so they do on the slope below the dome, along the bonnet's crease and on the bumper
    K = None
    edge_ = lambda k, P: P[:, 0] - ex(k, P[:, 1]) + P[:, 2] - ez(k, P[:, 1])
    top = lambda P: (P[:, 0] > -0.60) & (P[:, 0] < 0.60) & (P[:, 2] > 0.66) & (P[:, 1] < 0.66)
    for g, _ in CRISP:
        V, T, K = split(V, T, g, lock=K, proj=lambda P: tip(body, g, P), snap=0.3, reach=0.3)
    for g in (
        lambda P: where(top(P), ridge(P[:, 0], P[:, 1]) + 0.02),
        lambda P: where(top(P), ridge(P[:, 0], P[:, 1]) + 0.06),
        *((lambda P, d=d: where(top(P) & (np.abs(P[:, 1]) > 0.22), np.abs(P[:, 1]) - crease_(np.clip(P[:, 0], -0.62, 0.62)) - d)) for d in (-0.012, 0.0, 0.012)),
        *((lambda P, d=d: where((P[:, 0] > 0.15) & (P[:, 2] > 0.44) & (P[:, 2] < 0.62) & (polar(P, True)[1] < 1.15), 0.02 * (slope(P, True) - d))) for d in (0.0, 0.5, 0.75, 1.0, 1.25, 1.5)),
    ):
        V, T, K = cut(V, T, K, g, body)
    K = None
    for g in (
        lambda P: P[:, 1],
        lambda P: arch(P, 0),
        lambda P: arch(P, 1),
        lambda P: np.where(P[:, 0] > 0.1, P[:, 2] - low_f(P), 0.5),
        lambda P: np.where(P[:, 0] < -2.85, P[:, 2] - tailline(P) - 0.0016, 0.5),
        lambda P: np.where(P[:, 0] < 0.1, P[:, 2] - zseam(P[:, 0]) - 0.0020, 0.5),
        gLamp,
        gTail,
        gRec,
        gKid,
        gInt,
        gOut,
        gVent,
    ):
        V, T, K = cutaway(V, T, K, g, body)
    print("outer cuts", len(T), "%.1fs" % (time.time() - t0))
    at = lambda P: (P[:, 1] > 0.35) & (P[:, 2] > 0.86) & (P[:, 0] < -0.6) & (P[:, 0] > -2.95)
    cuts = dict(
        dlo=lambda P: where(at(P), sdf(XZ(P), dlo)),
        dloI=lambda P: where(at(P), sdf(XZ(P), dloI)),
        ws=lambda P: where((P[:, 0] > -1.40) & (P[:, 0] < -0.3) & (P[:, 2] > 0.84), sdf(XY2(P), wsO)),
        rs=lambda P: where((P[:, 0] > -3.45) & (P[:, 0] < -2.5) & (P[:, 2] > 0.94), sdf(XY2(P), rsO)),
        roof=lambda P: where((P[:, 0] > -2.80) & (P[:, 0] < -1.1) & (P[:, 2] > 1.2), sdf(XY2(P), roofO)),
        roofI=lambda P: where((P[:, 0] > -2.80) & (P[:, 0] < -1.1) & (P[:, 2] > 1.2), sdf(XY2(P), roofI)),
        bowl=lambda P: where(P[:, 1] > 0.6, (np.hypot((P[:, 0] - BOWL[0]) / BOWL[2], (P[:, 2] - BOWL[1]) / BOWL[3]) - 1.02) * 0.05),
        gF=lambda P: where(at(P), sdf(XZ(P), gF)),
        pillar=lambda P: where(at(P), sdf(XZ(P), pillar)),
        gB=lambda P: where(at(P), sdf(XZ(P), gB)),
        gQ=lambda P: where(at(P), sdf(XZ(P), gQ)),
    )
    for k, g in cuts.items():
        V, T, K = cut(V, T, K, g, body)
    print("inner cuts", len(T), "%.1fs" % (time.time() - t0))
    I = {k: side(V, T, g) for k, g in cuts.items()}
    c = V[T].mean(1)  # the narrow strips in front of and behind the roof panel are black like its seams
    strip = (c[:, 2] > 1.2) & (c[:, 1] < np.interp(-c[:, 0], -SEAM[:, 0], SEAM[:, 1])) & ((sdf(XY2(c), wsO) < 0.016) | (sdf(XY2(c), rsO) < 0.016)) & ~(I["ws"] | I["rs"] | I["roof"])
    take("paint", body, V, T, ~(I["dlo"] | I["ws"] | I["rs"] | I["bowl"] | I["roof"] | strip), 0.00030, 0.12, 12.0, 1.0, crisp=True)
    take("roof", body, V, T, I["roof"] & I["roofI"], 0.00020, 0.075, 6.0, 1.0)
    take("seam", body, V, T, (I["roof"] & ~I["roofI"]) | strip, 0.0004, 0.16, 16.0)
    take("bowls", body, V, T, I["bowl"], 0.00015, 0.022, 8.0)
    take("rubber", body, V, T, I["dloI"] & ~(I["gF"] | I["pillar"] | I["gB"]))
    take("glassF", body, V, T, I["gF"], smooth_=0.7)
    take("pillar", body, V, T, I["pillar"], smooth_=1.0)
    take("qborder", body, V, T, I["gB"] & ~I["gQ"], 0.0005, 0.14, 22.0, 1.0)
    take("glassQ", body, V, T, I["gQ"], smooth_=0.7)
    PARTS.update(glass_.parts())  # windscreen and rear window are panes of their own
    # --- rear bumper
    V, T = M.iso(bumper, (-4.02, -0.03, 0.20), (-2.80, 0.98, 0.80), H_ * 0.75, 2)
    V, T, _ = refine(bumper, V, T, M.normals(bumper, V), 2.5, 0.0045, 1, bend=5)
    K = None
    for d in (-0.012, -0.004, 0.004, 0.014):
        V, T, K = cut(V, T, K, lambda P: where((P[:, 0] < -3.7) & (np.abs(P[:, 1]) < 0.52) & (P[:, 2] > 0.55), edge_("shelf", P) - d), bumper)
    for d in (0.0, 0.6, 1.0, 1.4):
        V, T, K = cut(V, T, K, lambda P: where((P[:, 0] < -3.1) & (P[:, 1] > 0.45) & (P[:, 2] > 0.50) & (polar(P, False)[1] < 1.1), 0.02 * (slope(P, False) - d)), bumper)
    K = None
    under = lambda P: where(P[:, 1] < 0.445, (ex("bot", P[:, 1]) + 0.014) - P[:, 0])  # what lies below the boot lid
    gHol = lambda P: where(P[:, 0] < -3.3, sdf(YZ(P), holO))
    gIns = lambda P: where(P[:, 0] < -3.3, sdf(YZ(P), insO))
    for g in (lambda P: P[:, 1], lambda P: arch(P, 1), lambda P: -2.83 - P[:, 0], lambda P: where(P[:, 1] > 0.50, tailline(P) - 0.0016 - P[:, 2]), under, lambda P: P[:, 2] - low_r(P), gTail, gIns, gHol):
        V, T, K = cutaway(V, T, K, g, bumper)
    take("rpaint", bumper, V, T, np.ones(len(T), bool), 0.00032, 0.14, 14.0, 1.4)
    for name, wing in (("rhollow", False), ("rwing", True)):
        Fh = lambda P: bumper(P) + hollow_(P, wing)
        V, T = M.iso(Fh, (-4.02, 0.38, 0.26), (-3.40, 0.80, 0.52), H_ * 0.6, 2)
        V, T, K = cutaway(V, T, None, lambda P: -gHol(P), Fh)
        V, T, K = cutaway(V, T, K, lambda P: (SLOT - P[:, 2]) if wing else P[:, 2] - SLOT + 0.012, Fh)
        take(name, Fh, V, T, np.ones(len(T), bool), 0.00030, 0.10, 12.0, 1.2)
    # --- sill: rows along the car, each at an even angle around the profile's middle
    a = np.radians([88, 70, 50, 34, 20, 8, -3, -14, -26, -38, -50, -62, -74, -90, -118])
    t = np.r_[0, 0.012, 0.03, 0.06, 0.10, np.linspace(0.16, 0.84, 9), 0.90, 0.94, 0.97, 0.988, 1]

    def on_sill(x, a):
        y0, z0 = SF["V"]["W"](x, 0 * x + 0.30) - 0.075, zseam(x) - 0.058
        at = lambda r: np.stack([x, y0 + r * np.cos(a), z0 + r * np.sin(a)], 1)
        P = at(bis(lambda r: sill(at(r)), 0 * x, 0 * x + 0.30))
        P[:, 2] = np.minimum(P[:, 2], zseam(x) + 0.004)
        return P

    A, TT_ = np.meshgrid(a, t, indexing="ij")
    A, TT_ = A.ravel(), TT_.ravel()
    ends = []
    for k, x in ((1, -2.45), (0, -0.36)):
        x = np.full(len(A), x)
        for _ in range(12):
            P = on_sill(x, A)
            r = np.polyval((AF, AR)[k], np.clip(np.arctan2(x - (WF, WR)[k][0], P[:, 2] - (WF, WR)[k][1]), -1.9, 1.9))
            q = np.sqrt(np.maximum(r**2 - (P[:, 2] - (WF, WR)[k][1]) ** 2, 1e-6))
            x = (WF, WR)[k][0] + (q if k else -q)
        ends.append(x)
    V = on_sill(ends[0] + (ends[1] - ends[0]) * TT_, A)
    T = grid(len(a), len(t))
    N = M.normals(sill, V)
    PARTS["sill"] = V, facing(V, T, N[T].sum(1)), N
    print("  sill", len(T), "triangles", V.min(0), V.max(0))
    print("all parts", sum(len(p[1]) for p in PARTS.values()), "triangles (one half) %.1fs" % (time.time() - t0))
    pickle.dump(PARTS, open("parts.pkl", "wb"))
