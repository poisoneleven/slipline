# the M4 coupé's outer shape as smooth implicit functions (negative = inside), built from shape.json
# car frame everywhere in this folder: x forward from the front axle, y to the left, z up from the ground, metres
import json, os, numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from geo import *
from splines import *

HERE = os.path.dirname(os.path.abspath(__file__))
SH = json.load(open(os.path.join(HERE, "shape.json")))
L = {k: np.array(v) for k, v in SH["lines"].items()}
PT = {k: np.array(v) for k, v in SH["points"].items()}
WB = 2.812


class Poly:  # a low polynomial, the same left and right: it cannot make waves, so that reflections run over it calmly
    def __init__(s, d):
        s.u0, s.us, s.vs, s.terms, s.c = d["u0"], d["us"], d["vs"], d["terms"], d["c"]

    def __call__(s, u, v):
        a, b = (np.asarray(u, float) - s.u0) / s.us, (np.asarray(v, float) / s.vs) ** 2
        return sum(c * a**i * b**j for c, (i, j) in zip(s.c, s.terms))


class Side:  # the side windows: one even bend along the car and one over the height
    def __init__(s, d):
        s.d = d

    def __call__(s, x, z):
        d = s.d
        u, v = (np.asarray(x, float) - d["x0"]) / d["xs"], (np.asarray(z, float) - d["z0"]) / d["zs"]
        return sum(c * u**i * v**j for c, (i, j) in zip(d["c"], d["terms"]))


SF = {m: {n: (Side if "xs" in d else Poly if "terms" in d else Spline)(d) for n, d in g.items()} for m, g in SH["surf"].items()}


# ---- wheel arches: radius over angle around the wheel centre, fitted to the measured edges
WF = np.array([0.0, 0.326])
WR = np.array([-WB, 0.326])
AF, AR = (np.array(SH["arch"][k])[::-1] for k in ("front", "rear"))


def arch(P, which):  # distance to the arch edge in side view (negative = inside the opening)
    c, w = ((WF, AF), (WR, AR))[which]
    dx = P[:, 0] - c[0]
    dz = P[:, 2] - c[1]
    return np.hypot(dx, dz) - np.polyval(w, np.clip(np.arctan2(dx, dz), -1.9, 1.9))


def s3(t, a, b):
    q = np.clip((t - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


def flare(P):  # the wide, soft swell around the arches
    o = 0.0
    for k, (h, w) in enumerate(((0.020, 0.21), (0.028, 0.29))):
        t = np.clip(arch(P, k) / w, 0, 1)
        o = o + h * (1 - t * t * t * (10 - 15 * t + 6 * t * t))  # begins without a jump in its bend, which would kink reflections
    return o * s3(np.abs(P[:, 1]), 0.45, 0.65)


# ---- small hollows in the sides, seen from there (x, z): behind the door handle and the air outlet in the front wing
BOWL = (-1.8270, 0.8570, 0.0780, 0.0450)  # middle and half axes


def dent(P):
    r = ((P[:, 0] - BOWL[0]) / BOWL[2]) ** 2 + ((P[:, 2] - BOWL[1]) / BOWL[3]) ** 2
    return 0.0215 * np.clip(1 - r, 0, 1) ** 1.35 * (np.abs(P[:, 1]) > 0.6)


VENT = np.array([(-0.3415, 0.7285), (-0.3460, 0.7100), (-0.3520, 0.6900), (-0.3625, 0.6670), (-0.3760, 0.6450), (-0.3900, 0.6245), (-0.4070, 0.5990), (-0.4265, 0.5740), (-0.4480, 0.5550), (-0.4750, 0.5460)])  # its front edge
_vent = PchipInterpolator(VENT[::-1, 1], VENT[::-1, 0])


_ventlow = PchipInterpolator([0.440, 0.476, 0.523, 0.576, 0.700], [0.5600, 0.5465, 0.5335, 0.5280, 0.5260])
ventlow = lambda x: _ventlow(np.clip(-x, 0.440, 0.700))  # its lower edge: a fine line that runs back from the slot's foot


def vent(P):  # behind the opening the wing lies deeper and comes back out towards the door; above it ends at the upper crease, below at a finer line
    x, z = P[:, 0], P[:, 2]
    t = _vent(np.clip(z, 0.546, 0.728)) - x
    up = crestline(x)
    v = (1 - np.clip(1 - (up - z) / 0.022, 0, 1) ** 2) * (1 - np.clip(1 - (z - ventlow(x)) / 0.075, 0, 1) ** 2)
    return 0.021 * ss(t, 0.0, 0.016) * (1 - ss(t, 0.03, 0.235)) * v * (np.abs(P[:, 1]) > 0.6)


# ---- two creases run along the side, from the air outlet through the door's handle to the tail lamp: a crisp one above, a softer
# one below, and between them a band that leans outwards. Their courses are the same within 2 mm in four straightened photographs
SIDE = np.array(
    # x, height of the upper crease, height of the lower one, how much the band leans against the rest (as a slope)
    [(0.30, 0.716, 0.712, 0), (0.346, 0.727, 0.722, 0), (0.383, 0.736, 0.730, 0), (0.459, 0.7480, 0.7410, 0), (0.60, 0.7665, 0.7530, 0.09), (0.83, 0.7895, 0.7655, 0.18), (1.057, 0.8085, 0.7755, 0.18), (1.283, 0.8255, 0.7836, 0.17), (1.51, 0.8405, 0.7900, 0.17), (1.737, 0.8530, 0.7960, 0.17),
     (1.963, 0.8632, 0.8036, 0.17), (2.077, 0.8677, 0.8090, 0.17), (2.19, 0.8720, 0.8160, 0.18), (2.303, 0.8765, 0.8262, 0.19), (2.417, 0.8808, 0.8400, 0.21), (2.53, 0.8848, 0.8565, 0.24), (2.643, 0.8882, 0.8705, 0.27), (2.734, 0.8910, 0.8790, 0.29),
     (2.825, 0.8936, 0.8833, 0.30), (3.074, 0.8980, 0.8890, 0.28), (3.25, 0.9000, 0.8912, 0.22), (3.42, 0.9012, 0.8925, 0)]
).T
_upper, _lower, _lean = (PchipInterpolator(SIDE[0], q) for q in SIDE[1:])
crestline, footline = (lambda x, f=f: f(np.clip(-x, 0.30, 3.42)) for f in (_upper, _lower))


def swage(P):
    "how far the side stands out (or in) there: out at the upper crease, in at the lower one, so that its mean place stays the measured one"
    x, z = P[:, 0], P[:, 2]
    k = _lean(np.clip(-x, 0.30, 3.42))
    a, b = crestline(x), footline(x)
    u = 0.5 * k * (a - b)
    band = 0.5 * k * (2 * z - a - b)
    r = smin(u * np.clip(1 - (z - a) / 0.085, 0, 2) ** 2, band, 0.0005)
    r = smax(r, -u * np.clip(1 - (b - z) / 0.115, 0, 2) ** 2, 0.0005)
    return np.where((np.abs(P[:, 1]) > 0.6) & (z > 0.60) & (z < 1.01), r, 0)


# ---- nose and tail are measured as distances from two upright axes, so that they run round the corners without a seam
AXF, AXR = -0.05, -2.85


def polar(P, front):
    x = P[:, 0] - AXF if front else AXR - P[:, 0]
    y = np.abs(P[:, 1])
    return np.hypot(x, y), np.clip(np.arctan2(y, x), 0, 1.95)


_step = {k: [CubicSpline(SH["steps"]["angle"], v) for v in SH["steps"][k]] for k in ("front", "rear")}


def step(P, t, front):
    "the bumpers stand out below lamps and boot lid: 0 above the slope, 1 below its crease"
    lo, hi = (f(t) for f in _step["front" if front else "rear"])
    q = np.maximum((hi - P[:, 2]) / (hi - lo), 0)
    a, b = (55, 70) if front else (46, 64)
    return smin(q, 1 + 0 * q, 0.35) * (1 - ss(t, np.radians(a), np.radians(b)))  # a slope down to a softly rounded crease


# ---- bonnet: the power dome has a flat top with a crisp edge; in front and at its sides a slope runs out softly.
# Beside it a fine crease runs from the kidney's outer corner to the windscreen's corner
CREST = np.array([(0.080, 0), (0.080, 0.06), (0.076, 0.11), (0.064, 0.15), (0.040, 0.180), (0.005, 0.202), (-0.045, 0.216), (-0.10, 0.228), (-0.20, 0.246), (-0.27, 0.262), (-0.40, 0.30), (-0.55, 0.35)])
CREASE = np.array([(-0.62, 0.580), (-0.45, 0.566), (-0.302, 0.552), (-0.128, 0.535), (0.04, 0.512), (0.177, 0.473), (0.30, 0.418), (0.416, 0.352), (0.52, 0.290), (0.62, 0.235)])
DOME, SLOPE, SOFT = 0.040, 0.15, 0.001
CREST = smooth(resample(np.concatenate([(CREST * [1, -1])[::-1][:-1], CREST]), 481), 60)  # without corners, which would show in reflections
_crease = CubicSpline(CREASE[:, 0], CREASE[:, 1])


def ridge(x, y):
    "distance from the dome's edge, positive on its flat top"
    y = np.abs(y)
    c = CREST[240:]
    d = np.abs(sdf(np.stack([x, y], 1), CREST, False))
    return np.where(y < np.interp(-x, -c[:, 0], c[:, 1], left=-1), d, -d)


def dome(x, y):
    d = ridge(x, y)
    q = np.clip(1 + d / SLOPE, 0, 1)
    g = np.where(d <= -SOFT, q * q, np.where(d < SOFT, 1 - (SOFT - d) ** 2 / (2 * SOFT * SLOPE), 1))
    return DOME * np.minimum(g, 1) * (1 - ss(-x, -0.02, 0.62))  # towards the windscreen the bonnet around it rises to the same height


def crease(x, y):
    d = np.abs(y) - _crease(np.clip(x, -0.62, 0.62))
    a = np.sqrt(d * d + 0.006**2) - 0.006
    return 0.0045 * np.exp(-a / np.where(d < 0, 0.16, 0.075)) * ss(x, -0.62, -0.35) * (1 - ss(x, 0.42, 0.62))


# how high the shoulder below the side windows begins: one even curve, found so that the body meets the windows' measured lower edge
_shoulder = CubicSpline([0.95, 1.45, 1.95, 2.45, 2.75, 3.05, 3.25], [1.0322, 0.9814, 0.9827, 0.9454, 0.9696, 0.9741, 0.9428], bc_type="natural")


# the boot lid's lip sinks towards the gaps beside it, and the top bends down to it over the last 9 cm: how much, and where the edge is
_droop = PchipInterpolator([0.40, 0.44, 0.48, 0.52, 0.56, 0.585, 0.62, 0.68, 0.74, 0.81], [0, 0.0026, 0.0062, 0.0104, 0.0150, 0.0176, 0.0175, 0.0110, 0.0035, 0])
_brink = PchipInterpolator([0.40, 0.44, 0.48, 0.52, 0.56, 0.585, 0.62, 0.66, 0.70, 0.75, 0.81], [-3.7329, -3.7183, -3.7017, -3.6830, -3.6600, -3.6420, -3.6153, -3.5800, -3.5350, -3.4650, -3.3700])


def deck(x, y):  # what the body is on top: bonnet, shoulder along the cabin, boot lid
    t = ss(-x, 0.95, 2.5)
    z = (1 - t) * SF["V"]["B"](x, y) + t * SF["V"]["R"](x, y)
    q, v = np.clip(-x, 0.7, 3.4), np.abs(y)
    w = ss(q, 0.75, 1.05) * (1 - ss(q, 3.05, 3.40)) * ss(v, 0.54, 0.64)
    z = z + w * (_shoulder(q) - (0.15 + 0.65 * ss(q, 1.4, 3.1)) * (v - 0.78) - z)
    k = (x > -0.75) & (x < 0.75) & (np.abs(y) < 0.9)
    z[k] += dome(x[k], y[k]) + crease(x[k], y[k])
    k = (x < -3.40) & (v > 0.40)
    z[k] -= _droop(np.minimum(v[k], 0.80)) * np.clip(1 - (x[k] - _brink(np.minimum(v[k], 0.80))) / 0.090, 0, 1.3) ** 2
    return z


def radius(x, tf, tr):  # of the edge between the sides and the top, over the angle around nose and tail
    a = ss(-x, 1.0, 2.4)
    return (1 - a) * (0.045 + 0.085 * ss(tf, 0.30, 0.95)) + a * (0.004 + 0.016 * ss(tr, 0.70, 0.80) + 0.148 * ss(tr, 0.73, 0.98))  # the boot lid's lip is crisp, its edge fades out on the wing


def flanks(P):  # nose, sides and tail, without the top -> how far outside them, angle around the nose and around the tail
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["V"]
    a, b = ss(x, -0.25, 0.15), ss(-x, 2.65, 3.05)
    rf, tf = polar(P, True)
    rr, tr = polar(P, False)
    side = (1 - a - b) * (y - s["W"](x, z))
    side = side + a * (rf - s["PF"](z, tf) - step(P, tf, True) * s["BF"](0 * tf, tf))
    side = side + b * (rr - s["PR"](z, tr) - step(P, tr, False) * s["BR"](0 * tr, tr))
    return side, tf, tr


def U(P, plain=False):
    side, tf, tr = flanks(P)
    f = smax(side, P[:, 2] - deck(P[:, 0], P[:, 1]), radius(P[:, 0], tf, tr))
    return f if plain else f - flare(P) + dent(P) + vent(P) - swage(P)


# ---- sill: a narrow hollow below the door, then an edge that stands out, rounded below
def zseam(x):  # the door's lower edge
    return np.interp(-x, [0.30, 0.42, 0.65, 0.83, 1.03, 1.45, 1.84, 2.24, 2.45, 2.60], [0.270, 0.274, 0.282, 0.288, 0.293, 0.301, 0.311, 0.325, 0.333, 0.338])


_sill = PchipInterpolator([-0.150, -0.126, -0.116, -0.105, -0.094, -0.082, -0.066, -0.048, -0.030, -0.014, 0.0, 0.05], [-0.060, -0.012, 0.0030, 0.0100, 0.0120, 0.0105, 0.0030, -0.0055, -0.0095, -0.0080, -0.0045, -0.0045])


def sill(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    d = (z - zseam(x)) * 0.118 / (zseam(x) - np.interp(-x, [0.4, 2.45], [0.160, 0.180]))
    side = y - SF["V"]["W"](x, 0 * x + 0.300) - flare(P) - _sill(np.clip(d, -0.150, 0.05))
    return smax(side, -0.124 - d, 0.016)


# ---- boot lid: its edges were solved from photographs, x and z over y; the face between them is a simple hollow
def ex(k, y):
    a, w = SH["rear"][k], np.minimum(np.abs(y), 0.60) ** 2
    return a[0] + (a[1] + (a[2] + a[3] * w) * w) * w


def ez(k, y):
    a, w = SH["rear"][k], np.minimum(np.abs(y), 0.60) ** 2
    return a[4] + (a[5] + (a[6] + a[7] * w) * w) * w


_g = L["bootgap"][np.argsort(L["bootgap"][:, 2])]
_gz = np.linspace(0.62, 1.0, 20)
_gy = np.interp(np.maximum(_gz, 0.672), _g[:, 2], _g[:, 1])  # below that the gap runs across the car


def face(y, z):  # x of the boot lid's rear face
    y = np.abs(y)
    zb, zl, zt_ = ez("bot", y), ez("low", y), ez("lip", y)
    t = (z - zb) / (zl - zb)
    lower = ex("bot", y) + (ex("low", y) - ex("bot", y)) * t - 0.032 * np.clip(t * (1 - t), -0.3, 1)
    lower = lower - 1.5 * (zl - zb) * np.maximum(t - 1.12, 0)  # above its upper end it makes way for the sweep up to the lip
    q = (z - zl) / (zt_ - zl)
    deep = 0.048 * np.maximum(1 - (y / 0.64) ** 2, 0)
    upper = ex("low", y) + (ex("lip", y) - ex("low", y)) * q + deep * hollow(np.clip(q, -3.0, 1.3))
    return smax(lower, upper, 0.010) + _meet(np.clip(y, 0.40, 0.60)) * ss(z, 0.88, 0.95)


# towards the gap the lip comes forward a little, so that it meets the edge of the wing beside it
_meet = PchipInterpolator([0.40, 0.44, 0.48, 0.52, 0.56, 0.585, 0.60], [0, 0.0015, 0.0019, 0.0036, 0.0070, 0.0103, 0.0127])


hollow = PchipInterpolator([-3.0, -1.0, 0.0, 0.2, 0.41, 0.6, 0.78, 0.9, 1.0, 1.3], [-15.0, -5.0, 0.0, 0.70, 1.0, 0.93, 0.62, 0.30, 0.0, -0.9])


def lid(P, f):
    "carves the boot lid's face into the body f"
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    k = (x < -3.4) & (y < 0.66) & (z > 0.55) & (z < 1.12)
    if not k.any():
        return f
    f = f.copy()
    x, y, z = x[k], y[k], z[k]
    w = ss(y, np.interp(z, _gz, _gy) - 0.085, np.interp(z, _gz, _gy) - 0.010 + 0.014 * ss(z, 0.93, 0.97))
    low = z - ez("shelf", y) + 0.035  # the lid's face runs straight down past the gap; the bumper below it is a part of its own
    g = smax(z - deck(x, y), smin(face(y, z) - x, low, 0.014), 0.0012)
    f[k] += (1 - w) * (g - f[k]) * ss(-x, 3.40, 3.46)  # without a step where the lid ends
    return f


# ---- cabin: side glass S, roof R (an even dome, from its outline in four photographs and the car's height), and two even panes of
# glass, so that they mirror without waves
def pane(k, z, y):
    t = z - SH["panes"][k]["zm"]
    q = np.asarray(y, float) ** 2
    c = SH["panes"][k]["c"]
    return c[0] + c[1] * t + c[2] * t * t + (c[3] + c[4] * t + c[5] * q) * q


def H(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    xr = np.clip(x, -2.60, -1.20)
    t = np.maximum(-x - 2.85, 0)
    a = y - SF["H"]["S"](x, z) + 0.75 * t**3 / (t + 0.2)  # the rear pillar runs inwards to the lower corner of the rear window
    b = z - SF["H"]["R"](xr, y) + 0.25 * np.abs(x - xr)
    c = (x - pane("front", z, y)) * 0.55
    d = (pane("rear", z, y) - x) * 0.45
    kr = 0.06 + 0.04 * ss(-x, 1.25, 1.75) + 0.03 * ss(-x, 1.9, 2.35)  # the roof rounds softly into the sides
    k = 0.020 + 0.030 * ss(y, 0.42, 0.56)  # but its edges towards both windows are tight: the panes lie almost flush in it
    return smax(smax(smax(a, b, kr), c, k), d, k)


# the side windows, seen from the side: the outline of their dark frame
def _frame():
    import shapely.geometry as sg

    p = lambda q, it, n: smooth(resample(q[:, [0, 2]], n), it * 12, closed=False)
    g = sg.Polygon(np.concatenate([L["dlotop"][:1, [0, 2]], p(L["dlotop"][1:], 1, 260), p(L["dlobot"][::-1], 2, 120)])).buffer(0)
    g = g.buffer(-0.0035, quad_segs=8).buffer(0.0070, quad_segs=8).buffer(-0.0035, quad_segs=8)
    q = np.array(g.exterior.coords)[:-1]
    return resample(q if sg.Polygon(q).exterior.is_ccw else q[::-1], 420, closed=True)


dlo = _frame()


def window(P):
    "0 outside the side windows, 1 behind the strip of their frame: there the glass goes on below the shoulder as one even pane"
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    w = np.zeros(len(P))
    k = (y > 0.35) & (x > -2.95) & (x < -0.65) & (z > 0.86) & (z < 1.36)
    if k.any():
        w[k] = ss(-sdf(P[k][:, [0, 2]], dlo), 0.0, 0.011)
    return w


def upper(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    # the rear pillar flows into the shoulder and around the window's lower corner into the wing; only the glass meets the lid at an angle
    k = 0.003 + 0.117 * ss(x + 3.24, 0.0, 0.42) * ss(-x, 1.7, 2.5) + 0.024 * (1 - ss(-x, 1.7, 2.5))
    k = smax(k, 0.003 + 0.027 * ss(y, 0.590, 0.690), 0.008)
    h = smax(H(P), 0.87 + 0.09 * ss(-x, 3.27, 3.57) - z, 0.045)
    f = smin(lid(P, U(P)), h, k)
    return f + (h - f) * window(P)


def body(P):
    return upper(P)


_ramp = PchipInterpolator([0.0, 0.20, 0.34, 0.405, 0.440, 0.468, 0.492, 0.512, 0.532, 0.553, 0.575, 0.65], [0.6490, 0.6460, 0.6430, 0.6420, 0.6455, 0.6555, 0.6715, 0.6920, 0.7155, 0.7360, 0.7440, 0.7445])


def foot(y):  # height of the gap below the boot lid and, at its sides, of the slanting gap up to the lamps
    return _ramp(np.clip(np.abs(y), 0, 0.65))


def shelf(y):  # how high the rear bumper reaches: a shelf below the boot lid, at its sides a ramp up to the lamps
    y = np.abs(y)
    return smax(ez("shelf", y), foot(y) - 0.0016 + 0.03 * ss(y, 0.53, 0.60), 0.004)


def bumper(P):  # the rear bumper is a part of its own, so that the corner between shelf and boot lid is sharp
    return smax(U(P), (P[:, 2] - shelf(P[:, 1])) * np.where(np.abs(P[:, 1]) < 0.43, 1, 0.7), 0.005)
