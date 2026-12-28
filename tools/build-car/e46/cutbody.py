# meshes the outer panels and cuts them along the measured lines -> parts.pkl (left half, y >= 0)
import sys, time, pickle
import shapely.geometry as sg
from surfaces import *
from onbody import *
from kit import crease
import screen as glass_
from screen import wsO, rsO, body, WS, RS, bonnet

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
curve = lambda p, it=2, n=200: smooth(resample(np.asarray(p, float), n), it * 12, closed=False)
A_ = lambda *p: np.array(p, float)

# ---- lamps, seen at 45 degrees: (way across the corner, height)
lampO = A_((-0.2277, 0.572), (-0.2234, 0.596), (-0.2072, 0.624), (-0.1895, 0.649), (-0.1662, 0.671), (-0.1393, 0.685), (-0.1089, 0.692), (-0.0509, 0.6965), (0.0200, 0.6975), (0.0933, 0.6965), (0.1513, 0.694), (0.2143, 0.688), (0.2475, 0.682), (0.2708, 0.668), (0.2740, 0.649), (0.2496, 0.629), (0.2206, 0.613), (0.1930, 0.600), (0.1655, 0.587), (0.1344, 0.5745), (0.1032, 0.565), (0.0714, 0.560), (0.0156, 0.558), (-0.0085, 0.5645), (-0.0325, 0.5745), (-0.0560, 0.5775), (-0.0912, 0.5770), (-0.1980, 0.5715))
lampO = closed(smooth(resample(lampO, 170, closed=True), 10, closed=True), 0.004, 150)
# measured in a photograph laid flat, 1024 x 512; the gap between the two parts is a straight slanting line
_t = lambda *p: A_(*p) * (0.430 / 1024, -0.215 / 512) + (-2.3100, 0.9040)
_c = lambda y, d: (311.5 - 0.4467 * (y - 300) + d, y)
_o = _t(_c(36, 5), (470, 27.5), (530, 25), (600, 29), (700, 46), (780, 84), (850, 140), (915, 210), (970, 300), (997, 375), (1003, 420), (990, 455), (955, 477), (880, 487), (700, 491), (500, 492), (300, 494), _c(494, 5))
_i = _t(_c(496, -5), (120, 497), (62, 494), (30, 482), (14, 455), (17, 405), (38, 335), (65, 275), (97, 228), (130, 202), (165, 193.5), (230, 191), _c(192, -5))
tailO = closed(smooth(resample(_o, 200), 14), 0.0040, 170)
tailI = closed(smooth(resample(_i, 150), 12), 0.0040, 120)
_g = sg.Polygon(tailO).buffer(0.004).union(sg.Polygon(tailI).buffer(0.004)).buffer(-0.004)
tailU = closed(np.array(_g.exterior.coords)[:-1], 0.0, 260)  # both in one opening: between them there is only a dark gap
# ---- hollow for the number plate in the boot lid, seen from behind (y, z)
_r = A_((0.0, 0.8420), (0.3122, 0.8420), (0.3005, 0.7750), (0.2835, 0.7110), (0.2740, 0.6880), (0.2520, 0.6755), (0.2300, 0.6732), (0.0, 0.6728))
# ---- kidneys, seen from the front (y, z)
kidO = A_((0.0145, 0.575), (0.0145, 0.660), (0.0220, 0.692), (0.0450, 0.705), (0.100, 0.7095), (0.180, 0.711), (0.250, 0.7085), (0.290, 0.7025), (0.312, 0.691), (0.3185, 0.672), (0.316, 0.645), (0.303, 0.607), (0.282, 0.578), (0.255, 0.560), (0.220, 0.550), (0.170, 0.544), (0.110, 0.5405), (0.060, 0.5405), (0.034, 0.546), (0.0195, 0.557))
kidO = closed(smooth(resample(kidO, 170, closed=True), 14, closed=True), 0.0, 150)
recO = closed(both(_r[::-1]), 0.006, 220)
# ---- side windows, seen from the side: the dark band and what is in it
TOP = A_((-0.6860, 0.8925), (-0.7200, 0.9185), (-0.7600, 0.9490), (-0.8050, 0.9825), (-0.8500, 1.0120), (-0.9000, 1.0395), (-0.950, 1.0670), (-1.050, 1.1236), (-1.150, 1.1782), (-1.250, 1.2289), (-1.350, 1.2680), (-1.450, 1.2895), (-1.550, 1.2988), (-1.650, 1.3046), (-1.750, 1.3074), (-1.850, 1.3068), (-1.950, 1.3033), (-2.050, 1.2972), (-2.150, 1.2875), (-2.250, 1.2720), (-2.350, 1.2462), (-2.450, 1.2110), (-2.550, 1.1680), (-2.650, 1.1140), (-2.711, 1.0730))
REAR_ = A_((-2.7380, 1.0420), (-2.7430, 1.0100), (-2.7330, 0.9750), (-2.7120, 0.9490))
BOT = A_((-2.690, 0.9445), (-2.550, 0.9470), (-2.400, 0.9450), (-2.250, 0.9420), (-2.100, 0.9385), (-1.950, 0.9348), (-1.800, 0.9316), (-1.650, 0.9280), (-1.500, 0.9232), (-1.350, 0.9170), (-1.200, 0.9105), (-1.050, 0.9035), (-0.900, 0.8975), (-0.780, 0.8945), (-0.705, 0.8930))


def _side():
    o = np.concatenate([curve(TOP[1:], 2), curve(np.concatenate([TOP[-1:], REAR_, BOT[:1]]), 1, 40), curve(BOT, 2, 90)])
    o = np.concatenate([TOP[:1], curve(TOP[:2], 0, 8)[1:-1], o])
    return closed(o, 0.0035, 420)


dlo = _side()
_c = sg.Polygon(dlo)
# the trim around the windows gets broader towards the back: 18 mm over the door, 28 mm behind it, 43 mm at the corner, 10 mm below
_x = np.linspace(-0.6, -2.9, 60)
_w = np.interp(-_x, [0.6, 1.93, 2.10, 2.50, 2.62, 2.9], [0.018, 0.018, 0.027, 0.029, 0.040, 0.040])


def _inner():
    d = resample(dlo, 420, closed=True)
    t = unit(np.roll(d, -1, 0) - np.roll(d, 1, 0))
    n = np.stack([-t[:, 1], t[:, 0]], 1)  # inwards
    low = n[:, 1] > 0.6  # along the bottom
    w = np.where(low, 0.010, np.interp(-d[:, 0], -_x, _w))
    w = np.where((d[:, 0] < -2.60) & (d[:, 1] < 1.06) & ~low, np.interp(d[:, 1], [0.945, 0.985, 1.06], [0.014, 0.030, 0.043]), w)
    k = np.ones(15) / 15
    w = np.convolve(np.r_[w[-7:], w, w[:7]], k, "valid")
    q = sg.Polygon(d + n * w[:, None]).buffer(0)
    q = max(q.geoms, key=lambda a: a.area) if hasattr(q, "geoms") else q
    return closed(np.array(q.exterior.coords)[:-1], 0.008, 360)


dloI = _inner()
GAPG = L["gapG"][np.argsort(L["gapG"][:, 2])][:, [0, 2]]
gapg = lambda z: np.interp(z, GAPG[:, 1], np.polyval(np.polyfit(GAPG[:, 1], GAPG[:, 0], 2), GAPG[:, 1]))  # rear edge of the door's glass
gapg_ = np.polyfit(GAPG[:, 1], GAPG[:, 0], 2)
gapg = lambda z: np.polyval(gapg_, z)
_z = np.linspace(0.86, 1.34, 30)
_cutx = lambda a, b: sg.Polygon(np.concatenate([np.stack([gapg(_z) + a, _z], 1), np.stack([gapg(_z) + b, _z], 1)[::-1]])).buffer(0)
_big = lambda g: max(g.geoms, key=lambda a: a.area) if hasattr(g, "geoms") else g
_poly = lambda g: np.array(_big(g).exterior.coords)[:-1]
_in = sg.Polygon(dloI)
gF = closed(_poly(_in.intersection(_cutx(0.0022, 1.6))), 0.004, 200)  # the door's glass
pillar = closed(_poly(_in.intersection(_cutx(-0.0290, -0.0022))), 0.0015, 90)  # the strip on the pillar behind it
gB = closed(_poly(_in.intersection(_cutx(-1.2, -0.0315))), 0.010, 200)  # the rear side window with its black border
_cl = lambda z: gapg(z) - 0.0315 - np.interp(z, [0.95, 1.00, 1.25, 1.34], [0.140, 0.138, 0.098, 0.090])
_q = _in.buffer(-0.017).intersection(sg.Polygon(np.concatenate([np.stack([_cl(_z), _z], 1), [(-3.2, 1.34), (-3.2, 0.86)]])).buffer(0))
_q = _q.intersection(sg.Polygon([(-1.8, 0.982), (-2.4, 0.990), (-2.700, 0.990), (-2.700, 1.05), (-2.45, 1.4), (-1.8, 1.4)]))
gQ = closed(_poly(_q), 0.022, 150)  # its clear part
# ---- fog lamp's recess seen at 45 degrees; the big intake seen from the front
fogO = A_((-0.1384, 0.2620), (-0.0901, 0.2616), (-0.0435, 0.2619), (-0.0047, 0.2628), (0.0349, 0.2652), (0.0640, 0.2760), (0.0825, 0.2925), (0.0880, 0.3110), (0.0805, 0.3310), (0.0603, 0.3510), (0.0200, 0.3680), (-0.0364, 0.3735), (-0.0917, 0.3722), (-0.1270, 0.3690), (-0.1372, 0.3380))
_f = resample(np.concatenate([fogO[-3:], fogO[:-3]]), 160, closed=True)
_s = smooth(_f, 9, closed=True)
_t = np.clip(1 - np.hypot(_f[:, 0] + 0.138, _f[:, 1] - 0.262) / 0.03, 0, 1)[:, None]  # its lower inner corner stays sharp
fogO = closed(_f * _t + _s * (1 - _t), 0.0025, 130)
_i = A_((0.0, 0.4070), (0.120, 0.4060), (0.220, 0.4040), (0.300, 0.4005), (0.335, 0.3950), (0.352, 0.3800), (0.3555, 0.3550), (0.350, 0.3100), (0.340, 0.2800), (0.318, 0.2630), (0.280, 0.2560), (0.200, 0.2545), (0.0, 0.2540))
intO = closed(both(_i[::-1]), 0.012, 200)
# ---- rear bumper: the black part at the bottom, seen from behind (y, z)
_v = A_((0.0, 0.3870), (0.200, 0.3875), (0.400, 0.3882), (0.530, 0.3885), (0.575, 0.3850), (0.606, 0.3720), (0.628, 0.3450), (0.645, 0.3140), (0.662, 0.2820), (0.672, 0.2550), (0.690, 0.20))
insO = closed(both(np.concatenate([_v, [(0.0, 0.18)]])[::-1]), 0.0, 240)
# ---- its hollow for the number plate and the strip above it are details of the boot lid: see rear.py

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

    def take(name, F, V, T, sel, eps=0.00035, maxlen=0.14, angle=16.0, smooth_=0):
        if not sel.any():
            print("empty", name)
            return
        v, t = compact(V, T[sel])
        v, t = tidy(v, t)
        n = M.normals(F, v)
        a = len(t)
        v, t, n = simplify(v, t, n, eps=eps, maxlen=maxlen, angle=angle)
        n = M.normals(F, inwards(v, t))
        if smooth_:
            v, t, n = refine(F, v, t, n, smooth_, 0.020, 4)
        PARTS[name] = (v, t, n)
        print("  %-12s %6d -> %5d triangles" % (name, a, len(t)))

    where = lambda ok, v: np.where(ok, v, 0.5)
    fr = lambda P: (P[:, 0] > 0.2) & (P[:, 1] > 0.25)
    re = lambda P: (P[:, 0] < -3.0) & (P[:, 1] > 0.35)
    gLamp = lambda P: where(fr(P), sdf(V45f(P), lampO))
    gTail = lambda P: where(re(P), sdf(V45r(P), tailU))
    gRec = lambda P: where((P[:, 0] < -3.3) & (P[:, 2] > 0.62), sdf(YZ(P), recO))
    gKid = lambda P: where((P[:, 0] > 0.4) & (P[:, 2] > 0.48), sdf(YZ(P), kidO))
    # --- upper body
    V, T = M.iso(body, (-3.70, -0.03, 0.25), (0.80, 0.98, 1.42), H_, 2)
    print("mesh", len(T), "%.1fs" % (time.time() - t0))
    K = None
    for g in (
        lambda P: P[:, 1],
        lambda P: arch(P, 0),
        lambda P: arch(P, 1),
        lambda P: np.where(P[:, 0] > 0.1, P[:, 2] - zf(P) - 0.0045, 0.5),
        lambda P: np.where(P[:, 0] < -2.8, P[:, 2] - zr(P) - 0.0045, 0.5),
        lambda P: P[:, 2] - zseam(P[:, 0]) - 0.0040,
        gLamp,
        gTail,
        gRec,
        gKid,
    ):
        V, T, K = cutaway(V, T, K, g, body)
    print("outer cuts", len(T), "%.1fs" % (time.time() - t0))
    at = lambda P: (P[:, 1] > 0.35) & (P[:, 2] > 0.86) & (P[:, 0] < -0.6) & (P[:, 0] > -2.85)
    cuts = dict(
        dlo=lambda P: where(at(P), sdf(XZ(P), dlo)),
        dloI=lambda P: where(at(P), sdf(XZ(P), dloI)),
        ws=lambda P: where((P[:, 0] > -1.35) & (P[:, 0] < -0.3) & (P[:, 2] > 0.80), sdf(XY2(P), wsO)),
        rs=lambda P: where((P[:, 0] > -3.30) & (P[:, 0] < -2.4) & (P[:, 2] > 0.90), sdf(XY2(P), rsO)),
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
    take("paint", body, V, T, ~(I["dlo"] | I["ws"] | I["rs"] | I["bowl"]), 0.00030, 0.12, 12.0, 1.0)
    take("bowls", body, V, T, I["bowl"], 0.00015, 0.022, 8.0)
    take("ring", body, V, T, I["dlo"] & ~I["dloI"], 0.0005, 0.14, 22.0, 1.5)
    take("rubber", body, V, T, I["dloI"] & ~(I["gF"] | I["pillar"] | I["gB"]))
    take("glassF", body, V, T, I["gF"], smooth_=0.7)
    take("pillar", body, V, T, I["pillar"], smooth_=1.0)
    take("qborder", body, V, T, I["gB"] & ~I["gQ"], 0.0005, 0.14, 22.0, 1.0)
    take("glassQ", body, V, T, I["gQ"], smooth_=0.7)
    PARTS.update(glass_.parts())  # windscreen and rear window are panes of their own
    # --- front bumper
    def around_(F, c, sg_, phi, height):
        "points on F at the angles phi around an upright line through x = c, at the heights height(P); 0 = middle of the car"
        z = 0 * phi + 0.33
        for _ in range(7):
            at = lambda r: np.stack([c + sg_ * r * np.cos(phi), r * np.sin(phi), z], 1)
            P = at(bis(lambda r: F(at(r)), 0 * phi + 0.10, 0 * phi + 1.35))
            z = height(P)
        return P

    def step(name, FU, FL, c, sg_, which, line, y0, n):
        "the step below a bumper's sharp edge: from the edge down to where the lower part starts"
        rows = []
        for F, h in ((FU, 0.0), (FU, -0.0016), (FL, -UNDER)):
            f = lambda phi: around_(F, c, sg_, phi, lambda P: line(P) + h)
            end = bis(lambda q: -arch(f(q), which), np.array([0.5]), np.array([1.5]))[0]
            start = bis(lambda q: f(q)[:, 1] - y0, np.array([0.0]), np.array([1.4]))[0] if y0 else 0.0
            rows.append(f(np.linspace(start, end, n)))
        rows[1] -= M.normals(FU, rows[1]) * 0.0022
        V = np.concatenate(rows)
        T = grid(3, n)
        PARTS[name] = crease(V, facing(V, T, V[T].mean(1) * [1, 1, 0] - [c, 0, 0]), 50)

    VT = lambda F, lo, hi, cuts_, h=0.70: (*_run(M.iso(F, lo, hi, H_ * h, 2), F, cuts_),)

    def _run(m, F, cuts_):
        V, T = m
        K = None
        for g in cuts_:
            V, T, K = cutaway(V, T, K, g, F)
        return V, T, K

    gFog = lambda P: where((P[:, 0] > 0.3) & (P[:, 1] > 0.3), sdf(V45f(P), fogO))
    gInt = lambda P: where(P[:, 0] > 0.5, sdf(YZ(P), intO))
    shelf_ = lambda P: np.where(P[:, 2] > 0.48, np.maximum(bB(P) + 0.030, U(P, True) + 0.016), 0.1)
    V, T, K = VT(fbU, (0.10, -0.03, 0.19), (0.86, 0.98, 0.60), (lambda P: P[:, 1], lambda P: arch(P, 0), band, shelf_, lambda P: P[:, 0] - 0.16))
    cb = dict(fog=gFog, low=gInt)
    for k, g in cb.items():
        V, T, K = cut(V, T, K, g, fbU)
    I = {k: side(V, T, g) for k, g in cb.items()}
    take("fpaint", fbU, V, T, ~(I["fog"] | I["low"]), 0.00032, 0.14, 14.0, 1.6)
    take("fogholder", fbU, V, T, I["fog"], 0.0005)
    take("lowhole", fbU, V, T, I["low"], 0.0005)
    V, T, K = VT(fbL, (0.10, 0.36, 0.13), (0.86, 0.98, 0.31), (lambda P: P[:, 1] - FLAP, lambda P: arch(P, 0), lambda P: -band(P) - UNDER, lambda P: P[:, 2] - low_fb(P), lambda P: P[:, 0] - 0.16), 0.5)
    take("fpaintL", fbL, V, T, np.ones(len(T), bool), 0.00035, 0.14, 14.0)
    step("fstep", fbU, fbL, 0.10, 1, 0, lambda P: P[:, 2] - band(P), FLAP, 40)
    # the end of the flap towards the middle
    z = np.linspace(0.1665, float(np.interp(way(np.array([[0.69, FLAP, 0]])), *BAND.T)[0]) - UNDER, 12)
    A = np.stack([xf(fbL, 0 * z + FLAP + 1e-4, z), 0 * z + FLAP, z], 1)
    V = np.concatenate([A, A - [0.050, 0, 0]])
    T = grid(2, 12)
    PARTS["fend"] = V, facing(V, T, np.broadcast_to([0, -1.0, 0], (len(T), 3))), np.tile([0, -1.0, 0], (len(V), 1))
    # --- the bottom of the gaps above both bumpers: a strip behind the edge of the body
    for name, F, c, sg_, which, line in (("fgap", U, 0.10, 1, 0, zf), ("rgap", U, -2.90, -1, 1, zr)):
        G = lambda P: F(P, True) + 0.0135
        rows = []
        for h in (0.022, -0.012):
            f = lambda phi: around_(G, c, sg_, phi, lambda P: line(P) + h)
            end = bis(lambda q: -arch(f(q), which), np.array([0.5]), np.array([1.5]))[0]
            rows.append(f(np.linspace(0, end, 40)))
        V = np.concatenate(rows)
        T = grid(2, 40)
        PARTS[name] = V, facing(V, T, V[T].mean(1) * [1, 1, 0] - [c, 0, 0]), None
        PARTS[name] = crease(*PARTS[name][:2], 60)
    # --- rear bumper
    shelf_ = lambda P: np.where(P[:, 2] > 0.56, np.maximum(bQ(P) + 0.040, U(P, True) + 0.016), 0.1)
    ends_ = (lambda P: P[:, 1], lambda P: arch(P, 1), lambda P: -2.83 - P[:, 0])
    V, T, K = VT(rbU, (-3.86, -0.03, 0.31), (-2.75, 0.98, 0.70), (*ends_, edge_d, shelf_))
    take("rpaint", rbU, V, T, np.ones(len(T), bool), 0.00032, 0.14, 14.0, 1.6)
    gIns = lambda P: where(P[:, 0] < -3.2, sdf(YZ(P), insO))
    V, T, K = VT(rbL, (-3.86, -0.03, 0.19), (-2.75, 0.98, 0.43), (*ends_, lambda P: -edge_d(P) - UNDER, lambda P: P[:, 2] - low_rb(P)))
    V, T, K = cut(V, T, K, gIns, rbL)
    I = side(V, T, gIns)
    take("rpaintL", rbL, V, T, ~I, 0.00035, 0.14, 14.0)
    take("rinsert", rbL, V, T, I, 0.0005)
    step("rstep", rbU, rbL, -2.90, -1, 1, lambda P: P[:, 2] - edge_d(P), 0, 60)
    # --- sill: rows along the car, each at an even angle around the profile's middle
    a = np.radians([88, 70, 50, 34, 20, 8, -3, -14, -26, -38, -50, -62, -74, -90, -118])
    t = np.r_[0, 0.012, 0.03, 0.06, 0.10, np.linspace(0.16, 0.84, 9), 0.90, 0.94, 0.97, 0.988, 1]

    def on_sill(x, a):
        y0, z0 = SF["U"]["W"](x, 0 * x + 0.30) - 0.075, zseam(x) - 0.058
        at = lambda r: np.stack([x, y0 + r * np.cos(a), z0 + r * np.sin(a)], 1)
        P = at(bis(lambda r: sill(at(r)), 0 * x, 0 * x + 0.30))
        P[:, 2] = np.minimum(P[:, 2], zseam(x) + 0.004)
        return P

    A, TT_ = np.meshgrid(a, t, indexing="ij")
    A, TT_ = A.ravel(), TT_.ravel()
    ends = []
    for k, x in ((1, -2.40), (0, -0.33)):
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
