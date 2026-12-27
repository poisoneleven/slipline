# meshes the outer panels and cuts them along the measured lines -> parts.pkl (left half, y >= 0)
import sys, time, pickle
import shapely.geometry as sg
from surfaces import *
from onbody import *

H_ = float(sys.argv[1]) if len(sys.argv) > 1 else 0.012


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
# ---- lamps, seen at 45 degrees
lampO = closed(V45f(L["lampo"]), 0.0035, 150)
tailO = closed(V45r(L["tailo"]), 0.0035, 150)
# ---- side windows, seen from the side: the dark band, and the panes in it
_t = XZ(L["dlotop"])
_b = XZ(L["dlobot"])
_t = _t[(_t[:, 0] < -0.235) & (_t[:, 0] > -3.05)]
_b = _b[(_b[:, 0] < -0.27) & (_b[:, 0] > -2.98)]
dlo = closed(
    np.concatenate([[(-0.2135, 1.012), (-0.196, 0.976), (-0.213, 0.9475)], _b, [(-3.069, 1.1185), (-3.092, 1.136), (-3.085, 1.158)], _t[::-1]]), 0.0, 260
)
_in = inset(dlo, 0.0065)
_band = sg.Polygon(_in).intersection(sg.box(-4, 0, 1, 2)).buffer(0)
_glass = _band.difference(sg.LineString([(x, belt(x) - 0.001) for x in np.linspace(0.3, -3.6, 60)]).buffer(0.0115))  # above the bright strip


def pane(front, rear, r=0.010):  # part of the band between two slanted lines, each given as (x at z=1.1, x at z=1.5)
    q = lambda e, z: e[0] + (e[1] - e[0]) * (z - 1.1) / 0.4
    k = sg.Polygon([(q(front, 0.8), 0.8), (q(front, 1.7), 1.7), (q(rear, 1.7), 1.7), (q(rear, 0.8), 0.8)])
    g = _glass.intersection(k)
    g = max(g.geoms, key=lambda a: a.area) if hasattr(g, "geoms") else g
    return closed(np.array(g.exterior.coords)[:-1], r, 90)


gP = pane((0.2, 0.2), (-0.566, -0.650))
gF = pane((-0.655, -0.775), (-1.387, -1.450))
gR = pane((-1.567, -1.592), (-2.229, -2.271))
gS = pane((-2.246, -2.288), (-2.398, -2.368))
gQ = pane((-2.494, -2.436), (-3.4, -3.4))
PANES = dict(P=gP, F=gF, R=gR, S=gS, Q=gQ)
# ---- windscreen, seen from above
_c = L["cowl"][np.abs(L["cowl"][:, 1]) < 0.53]
_s = L["wscreenside"]
wsO, wsC = screen(
    L["wscreentop"],
    np.concatenate([_s[_s[:, 0] < -0.25], [(-0.2225, 0.641, 1.05), (-0.147, 0.639, 1.03), (-0.112, 0.636, 1.02)]]),
    np.concatenate([_c, [(-0.105, 0.574, 1.02), (-0.112, 0.634, 1.02)] * 5]),
    0.016,
)
_g = sg.Polygon(wsO).buffer(-0.026, quad_segs=8)
wsI = np.array(max(_g.intersection(_g.buffer(0)).geoms, key=lambda a: a.area).exterior.coords if hasattr(_g, "geoms") else _g.exterior.coords)[:-1]


# ---- rear screen: it wraps around the corners, so it is measured on the unrolled surface (way around the corner, height)
def around(P):
    z = np.clip(P[:, 2], 0.9, 1.56)
    return np.stack([np.abs(P[:, 1]) + 0.6 * np.maximum(P[:, 0] - SF["U"]["XR"](z, 0 * z), 0), P[:, 2]], 1)


rsO = closed(both(np.array([(0.0, 1.5217), (0.065, 1.5215), (0.121, 1.5209), (0.212, 1.5192), (0.323, 1.5162), (0.440, 1.5115), (0.562, 1.5050), (0.614, 1.5010), (0.6735, 1.4965), (0.6838, 1.470), (0.6937, 1.440), (0.7071, 1.400), (0.7241, 1.350), (0.7422, 1.300), (0.7606, 1.250), (0.7794, 1.200), (0.7964, 1.150), (0.8055, 1.1230), (0.782, 1.1220), (0.731, 1.1200), (0.644, 1.1175), (0.576, 1.1152), (0.483, 1.1115), (0.393, 1.1073), (0.306, 1.1034), (0.220, 1.0998), (0.130, 1.0975), (0.066, 1.0948), (0.0, 1.0930)])[::-1]), 0.006, 260)
rsI = closed(both(np.array([(0.0, 1.482), (0.30, 1.477), (0.546, 1.466), (0.600, 1.36), (0.649, 1.25), (0.687, 1.162), (0.50, 1.152), (0.25, 1.143), (0.0, 1.139)])[::-1]), 0.030, 200)
# ---- front: grille and intakes
_g = L["grille"][:, 1:]
_low = _g[_g[:, 1] < 0.632]  # its lower edge is flat in the middle and rises evenly towards the lamps
_w = np.polynomial.Polynomial(np.linalg.lstsq(np.stack([_low[:, 0] ** 0, _low[:, 0] ** 2, _low[:, 0] ** 4, _low[:, 0] ** 6], 1), np.maximum(_low[:, 1], 0.5775), rcond=None)[0])
_y = np.linspace(0, _low[:, 0].max(), 14)
grO = closed(both(np.concatenate([np.stack([_y, _w(_y**2)], 1), _g[_g[:, 1] >= 0.632], [(0.470, 0.760), (0.475, 0.80)]])), 0.0, 200)
fogO = closed(smooth(V45f(L["intake"]), 1, closed=True), 0.004, 90)
lowO = closed(both(np.array([(0.0, 0.2745), (0.066, 0.2755), (0.134, 0.2795), (0.198, 0.2855), (0.245, 0.297), (0.2745, 0.323), (0.306, 0.368), (0.339, 0.4075), (0.334, 0.4165), (0.0, 0.4165)])), 0.007, 150)
# ---- rear: black strip at the bottom
_v = PchipInterpolator([0.0, 0.50, 0.560, 0.585, 0.602, 0.618, 0.636, 0.70, 1.2], [0.3835, 0.3835, 0.3822, 0.3780, 0.3690, 0.3520, 0.3270, 0.22, 0.10])  # it ends at the corner
low = lambda y: np.interp(np.abs(y), [0, 0.5, 0.66, 0.74, 0.86], [0.297, 0.292, 0.276, 0.272, 0.268])  # lower edge of the rear bumper
# rub pad on the corner of the bumper: straight above, rounded in front, running out to a point beside the tailgate
padO = rounded([(-1.7455, 0.6170), (-1.7505, 0.6860), (-1.7950, 0.6875), (-1.8700, 0.6885), (-1.9450, 0.6880), (-2.0260, 0.6850), (-2.0800, 0.6115), (-2.0200, 0.6150), (-1.9200, 0.6175), (-1.8155, 0.6180)], [0.014, 0.016, 0, 0, 0, 0.070, 0.004, 0, 0, 0], 12)
padO = resample(padO if sg.Polygon(padO).exterior.is_ccw else padO[::-1], 130, closed=True)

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

    def take(name, F, V, T, sel, eps=0.00035, maxlen=0.14, angle=16.0):
        if not sel.any():
            print("empty", name)
            return
        v, t = compact(V, T[sel])
        v, t = tidy(v, t)
        n = M.normals(F, v)
        a = len(t)
        v, t, n = simplify(v, t, n, eps=eps, maxlen=maxlen, angle=angle)
        PARTS[name] = (v, t, M.normals(F, inwards(v, t)))
        print("  %-12s %6d -> %5d triangles" % (name, a, len(t)))

    where = lambda ok, v: np.where(ok, v, 0.5)
    fr = lambda P: (P[:, 0] > 0.2) & (P[:, 1] > 0.25)
    re = lambda P: (P[:, 0] < -3.0) & (P[:, 1] > 0.35)
    gLamp = lambda P: where(fr(P), sdf(V45f(P), lampO))
    gTail = lambda P: where(re(P), sdf(V45r(P), tailO))
    # --- upper body
    V, T = M.iso(body, (-3.62, -0.03, 0.29), (0.95, 0.95, 1.68), H_, 2)
    print("mesh", len(T), "%.1fs" % (time.time() - t0))
    K = None
    for g in (
        lambda P: P[:, 1],
        lambda P: arch(P, 0),
        lambda P: arch(P, 1),
        lambda P: under_fb(P, 0.0045),
        lambda P: under_rb(P, 0.0045),
        lambda P: P[:, 2] - zsill(P[:, 0]) - 0.0045,
        gLamp,
        gTail,
    ):
        V, T, K = cutaway(V, T, K, g, body)
    print("outer cuts", len(T), "%.1fs" % (time.time() - t0))
    at = lambda P: (P[:, 1] > 0.35) & (P[:, 2] > 0.88) & (P[:, 0] < -0.15) & (P[:, 0] > -3.12)
    gWs = lambda P: where((P[:, 0] > -1.2) & (P[:, 0] < 0.15) & (P[:, 2] > 0.90), sdf(XY2(P), wsO))
    gRs = lambda P, o: where((P[:, 0] < -3.04) & (P[:, 2] > 1.0), sdf(around(P), o))
    wsin = lambda P: np.maximum(sdf(XY2(P), wsI), P[:, 0] - np.interp(np.abs(P[:, 1]), [0, 0.3, 0.5, 0.65], [0.030, -0.022, -0.098, -0.165]))
    cuts = dict(dlo=lambda P: where(at(P), sdf(XZ(P), dlo)), ws=gWs, wsG=lambda P: where((P[:, 0] > -1.2) & (P[:, 0] < 0.15) & (P[:, 2] > 0.90), wsin(P)), rs=lambda P: gRs(P, rsO), rsG=lambda P: gRs(P, rsI))
    side_ = lambda P, w: where((P[:, 1] > 0.55) & (P[:, 2] < 0.84), band(P, w))
    cuts["bF"] = lambda P: side_(P, 0)
    cuts["bR"] = lambda P: side_(P, 1)
    bowl = lambda P: where(P[:, 1] > 0.6, np.min([np.hypot(P[:, 0] - x, P[:, 2] - z) for x, z in BOWLS], 0) - 0.072)
    cuts["bowl"] = bowl
    cuts["hollow"] = lambda P: where((P[:, 0] < -3.2) & (P[:, 2] < 0.90), np.maximum(sdf(YZ(P), HOLLOW) - 0.005, P[:, 2] - 0.80))
    for k, o in PANES.items():
        cuts["g" + k] = lambda P, o=o: where(at(P), sdf(XZ(P), o))
    for k, g in cuts.items():
        V, T, K = cut(V, T, K, g, body)
    print("inner cuts", len(T), "%.1fs" % (time.time() - t0))
    I = {k: side(V, T, g) for k, g in cuts.items()}
    glass = np.any([I["g" + k] for k in PANES], 0)
    take("paint", body, V, T, ~(I["dlo"] | I["ws"] | I["rs"] | I["bF"] | I["bR"] | I["bowl"] | I["hollow"]))
    take("paintF", body, V, T, I["bF"])
    take("paintR", body, V, T, I["bR"])
    take("bowls", body, V, T, I["bowl"], 0.00015, 0.022, 8.0)
    take("hollow", body, V, T, I["hollow"], 0.00018, 0.05, 9.0)
    take("frame", body, V, T, I["dlo"] & ~glass)
    for k in PANES:
        take("glass" + k, body, V, T, I["g" + k])
    take("wsborder", body, V, T, I["ws"] & ~I["wsG"])
    take("wsglass", body, V, T, I["wsG"])
    take("rsborder", body, V, T, I["rs"] & ~I["rsG"])
    take("rsglass", body, V, T, I["rsG"])
    # --- front bumper with the grille's surround
    V, T = M.iso(fb, (0.12, -0.03, 0.15), (1.02, 0.95, 0.80), H_ * 0.85, 2)
    K = None
    gGr = lambda P: where(P[:, 0] > 0.5, sdf(YZ(P), grO))
    gFog = lambda P: where((P[:, 0] > 0.4) & (P[:, 1] > 0.3), sdf(V45f(P), fogO))
    gLow = lambda P: where(P[:, 0] > 0.6, sdf(YZ(P), lowO))
    for g in (
        lambda P: P[:, 1],
        lambda P: arch(P, 0),
        gLamp,
        gGr,
        lambda P: ZB - 0.0005 - P[:, 2],
        lambda P: np.where(P[:, 2] > 0.50, np.maximum(bB(P) + 0.026, np.where(P[:, 1] < 0.50, U(P) + 0.030, -1)), 0.1),
        lambda P: where((P[:, 2] > 0.50) & (way(P) > 0.125), -top_fb(P) - 0.0005),
        lambda P: P[:, 2] - 0.180,
    ):
        V, T, K = cutaway(V, T, K, g, fb)
    cb = dict(fog=gFog, low=gLow, lip=lambda P: P[:, 2] - 0.226)
    for k, g in cb.items():
        V, T, K = cut(V, T, K, g, fb)
    I = {k: side(V, T, g) for k, g in cb.items()}
    take("fpaint", fb, V, T, ~(I["fog"] | I["low"] | I["lip"]))
    take("flip", fb, V, T, I["lip"], 0.0005)
    take("fogholder", fb, V, T, I["fog"], 0.0005)
    take("lowhole", fb, V, T, I["low"], 0.0005)
    # --- rear bumper
    V, T = M.iso(rb, (-3.70, -0.03, 0.22), (-2.80, 0.95, 0.80), H_ * 0.85, 2)
    K = None
    for g in (
        lambda P: P[:, 1],
        lambda P: arch(P, 1),
        gTail,
        lambda P: np.where(P[:, 0] < -3.2, -bevel(P), 0.5),
        lambda P: where(P[:, 1] > 0.585, 0.0020 - edge_rb(P)),
        lambda P: np.where(P[:, 2] > 0.48, U(P) - flare(P) + 0.012, 0.1),
        lambda P: P[:, 2] - low(P[:, 1]),
    ):
        V, T, K = cutaway(V, T, K, g, rb)
    cb = dict(strip=lambda P: where(P[:, 0] < -3.2, P[:, 2] - _v(np.abs(P[:, 1]))), bR=lambda P: side_(P, 1))
    cb["pad"] = lambda P: where((P[:, 0] < -2.95) & (P[:, 2] > 0.5) & (P[:, 1] > 0.3), sdf(V45r(P), padO))
    for k, g in cb.items():
        V, T, K = cut(V, T, K, g, rb)
    I = {k: side(V, T, g) for k, g in cb.items()}
    pad = I["pad"]
    # the slope between its edge and the tailgate, as a strip between two clean lines
    k = max(loops(T), key=lambda l: (np.abs(bevel(V[l])) < 1e-3).sum())
    k = np.array(k)
    on = np.abs(bevel(V[k])) < 2e-3
    e = V[k[on]]
    e = e[np.argsort(np.arctan2(e[:, 1], 0.95 - e[:, 2]))]
    e = e[np.concatenate([[True], np.linalg.norm(np.diff(e, axis=0), axis=1) > 1e-4])]
    n_ = 90
    e = resample(e, n_)
    g = sg.LineString(NICHE)
    q = np.array([g.interpolate(g.project(sg.Point(p[1], p[2]))).coords[0] for p in e])
    x = xb(lambda P: U(P, True) + 0.004, q[:, 0], q[:, 1])
    a = np.stack([x, q[:, 0], q[:, 1]], 1)
    e[0, 1] = a[0, 1] = 0
    print("bevel from", e[0], e[-1], "to", a[0], a[-1])
    V_ = np.concatenate([e, a])
    T_ = grid(2, n_)
    fn = np.cross(V_[T_[:, 1]] - V_[T_[:, 0]], V_[T_[:, 2]] - V_[T_[:, 0]]).sum(0)
    T_ = T_ if fn[0] < 0 else T_[:, ::-1]
    from kit import crease

    PARTS["bevel"] = crease(V_, T_, 40)
    # the bottom of the gap between bumper and tailgate
    c = np.gradient(a[:, 1:], axis=0)
    c = np.stack([-c[:, 1], c[:, 0]], 1) / np.linalg.norm(c, axis=1)[:, None]
    c = c * np.sign((c * ([0, 0.75] - a[:, 1:])).sum(1))[:, None]
    c[0, 0] = 0
    b = a + np.concatenate([np.full((n_, 1), 0.0125), 0.0105 * c], 1)
    V_ = np.concatenate([a, b])
    T_ = T_ if np.cross(V_[T_[0, 1]] - V_[T_[0, 0]], V_[T_[0, 2]] - V_[T_[0, 0]])[0] < 0 else T_[:, ::-1]
    PARTS["gapback"] = V_, T_, np.tile([-1.0, 0, 0], (len(V_), 1))
    take("rpaint", rb, V, T, ~(I["strip"] | pad | I["bR"]), angle=13.0)
    take("rpaintR", rb, V, T, I["bR"])
    take("rstrip", rb, V, T, I["strip"], 0.0005)
    v = PARTS["rstrip"][0]  # its corner in the middle must meet the paint
    i = np.flatnonzero(np.abs(v[:, 1]) < 1e-6)
    i = i[v[i, 2].argmax()]
    v[i] = M.project_on(rb, np.array([[v[i, 0], 0, _v(0.0)]]), 2)[0]
    take("rpad", rb, V, T, pad)
    # --- sill
    V, T = M.iso(sill, (-2.55, 0.58, 0.17), (-0.15, 0.86, 0.38), H_ * 0.8, 2)
    K = None
    for g in (lambda P: P[:, 1] - 0.68, lambda P: arch(P, 0), lambda P: arch(P, 1)):
        V, T, K = cutaway(V, T, K, g, sill)
    take("sill", sill, V, T, np.ones(len(T), bool), 0.0009, 0.6, 30.0)
    print("all parts", sum(len(p[1]) for p in PARTS.values()), "triangles (one half) %.1fs" % (time.time() - t0))
    pickle.dump(PARTS, open("parts.pkl", "wb"))
