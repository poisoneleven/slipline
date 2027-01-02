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


SF = {m: {n: (Poly if "terms" in d else Spline)(d) for n, d in g.items()} for m, g in SH["surf"].items()}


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
    for k, (h, w) in enumerate(((0.020, 0.17), (0.028, 0.22))):
        t = np.clip(arch(P, k) / w, 0, 1)
        o = o + h * (1 - t) ** 2 * (1 + 2 * t)
    return o * s3(np.abs(P[:, 1]), 0.45, 0.65)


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


# ---- bonnet: the power dome has a flat top with a fairly crisp edge; in front and at its sides a slope runs out softly.
# Beside it a fine crease runs from the kidney's outer corner to the windscreen's corner
CREST = np.array([(0.030, 0), (0.026, 0.05), (0.012, 0.095), (-0.020, 0.128), (-0.070, 0.143), (-0.15, 0.152), (-0.23, 0.166), (-0.32, 0.19), (-0.42, 0.222), (-0.55, 0.27)])
CREASE = np.array([(-0.62, 0.580), (-0.45, 0.566), (-0.302, 0.552), (-0.128, 0.535), (0.04, 0.512), (0.177, 0.473), (0.30, 0.418), (0.416, 0.352), (0.52, 0.290), (0.62, 0.235)])
DOME, SLOPE, SOFT = 0.014, 0.17, 0.012
CREST = smooth(resample(np.concatenate([(CREST * [1, -1])[::-1][:-1], CREST]), 481), 60)  # without corners, which would show in reflections
_crease = CubicSpline(CREASE[:, 0], CREASE[:, 1])


def dome(x, y):
    y = np.abs(y)
    c = CREST[240:]
    d = np.abs(sdf(np.stack([x, y], 1), CREST, False))
    d = np.where(y < np.interp(-x, -c[:, 0], c[:, 1], left=-1), d, -d)  # positive on the flat top
    q = np.clip(1 + d / SLOPE, 0, 1)
    g = np.where(d <= -SOFT, q * q, np.where(d < SOFT, 1 - (SOFT - d) ** 2 / (2 * SOFT * SLOPE), 1))
    return DOME * np.minimum(g, 1) * (1 - ss(-x, 0.24, 0.50))


def crease(x, y):
    d = np.abs(y) - _crease(np.clip(x, -0.62, 0.62))
    a = np.sqrt(d * d + 0.006**2) - 0.006
    return 0.0045 * np.exp(-a / np.where(d < 0, 0.16, 0.075)) * ss(x, -0.62, -0.35) * (1 - ss(x, 0.42, 0.62))


def deck(x, y):  # what the body is on top; inside the cabin the bonnet goes over into the boot lid
    t = ss(-x, 0.95, 2.5)
    z = (1 - t) * SF["V"]["B"](x, y) + t * SF["V"]["R"](x, y)
    k = (x > -0.75) & (x < 0.75) & (np.abs(y) < 0.9)
    z[k] += dome(x[k], y[k]) + crease(x[k], y[k])
    return z


def radius(x, tf, tr):  # of the edge between the sides and the top, over the angle around nose and tail
    return np.where(x > -1.4, 0.045 + 0.085 * ss(tf, 0.30, 0.95), 0.018 + 0.15 * ss(tr, 0.60, 0.92))  # the boot lid's lip is crisp, its edge fades out on the wing


def U(P, plain=False):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["V"]
    a, b = ss(x, -0.25, 0.15), ss(-x, 2.65, 3.05)
    rf, tf = polar(P, True)
    rr, tr = polar(P, False)
    side = (1 - a - b) * (y - s["W"](x, z))
    side = side + a * (rf - s["PF"](z, tf) - step(P, tf, True) * s["BF"](0 * tf, tf))
    side = side + b * (rr - s["PR"](z, tr) - step(P, tr, False) * s["BR"](0 * tr, tr))
    f = smax(side, z - deck(x, y), radius(x, tf, tr))
    return f if plain else f - flare(P)


# ---- boot lid: its edges were solved from photographs, x and z over y; the face between them is a simple hollow
def ex(k, y):
    a, w = SH["rear"][k], np.minimum(np.abs(y), 0.60) ** 2
    return a[0] + (a[1] + (a[2] + a[3] * w) * w) * w


def ez(k, y):
    a, w = SH["rear"][k], np.minimum(np.abs(y), 0.60) ** 2
    return a[4] + (a[5] + (a[6] + a[7] * w) * w) * w


_g = L["bootgap"][np.argsort(L["bootgap"][:, 2])]
_gz = np.linspace(0.62, 1.0, 20)
_gy = np.interp(_gz, _g[:, 2], _g[:, 1])


def face(y, z):  # x of the boot lid's rear face
    y = np.abs(y)
    zb, zl, zt_ = ez("bot", y), ez("low", y), ez("lip", y)
    t = (z - zb) / (zl - zb)
    lower = ex("bot", y) + (ex("low", y) - ex("bot", y)) * t - 0.032 * np.clip(t * (1 - t), -0.3, 1)
    q = (z - zl) / (zt_ - zl)
    deep = 0.048 * np.maximum(1 - (y / 0.64) ** 2, 0)
    upper = ex("low", y) + (ex("lip", y) - ex("low", y)) * q + deep * hollow(np.clip(q, -3.0, 1.3))
    return smax(lower, upper, 0.010)


hollow = PchipInterpolator([-3.0, -1.0, 0.0, 0.2, 0.41, 0.6, 0.78, 0.9, 1.0, 1.3], [-15.0, -5.0, 0.0, 0.70, 1.0, 0.93, 0.62, 0.30, 0.0, -0.9])


def lid(P, f):
    "carves the boot lid's face into the body f"
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    k = (x < -3.4) & (y < 0.66) & (z > 0.55) & (z < 1.12)
    if not k.any():
        return f
    f = f.copy()
    x, y, z, g = x[k], y[k], z[k], f[k]
    w = ss(y, np.interp(z, _gz, _gy) - 0.085, np.interp(z, _gz, _gy) - 0.010)
    c = (1 - w) * (face(y, z) - x) + w * g
    f[k] = smax(g, smin(c, z - ez("shelf", y), 0.014), 0.006)
    return f


# ---- cabin: side glass S, roof R, and two even panes of glass, so that they mirror without waves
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
    kr = 0.06 + 0.04 * ss(-x, 1.25, 1.75) + 0.03 * ss(-x, 1.9, 2.35)
    return smax(smax(smax(a, c, 0.05), d, 0.05), b, kr)


def upper(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    # the rear pillar flows into the shoulder and around the window's lower corner into the wing; only the glass meets the lid at an angle
    k = 0.003 + 0.117 * ss(x + 3.24, 0.0, 0.42) * ss(-x, 1.7, 2.5) + 0.024 * (1 - ss(-x, 1.7, 2.5))
    k = smax(k, 0.003 + 0.027 * ss(y, 0.590, 0.690), 0.008)
    return smin(lid(P, U(P)), smax(H(P), 0.87 + 0.09 * ss(-x, 3.27, 3.57) - z, 0.045), k)


def body(P):
    return upper(P)
