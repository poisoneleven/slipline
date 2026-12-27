# the Zafira's outer shape as smooth implicit functions (negative = inside), built from shape.json
# car frame everywhere in this folder: x forward from the front axle, y to the left, z up from the ground, metres
import json, os, numpy as np
from scipy.interpolate import PchipInterpolator
from geo import *
from splines import *

HERE = os.path.dirname(os.path.abspath(__file__))
SH = json.load(open(os.path.join(HERE, "shape.json")))
L = {k: np.array(v) for k, v in SH["lines"].items()}
PT = {k: np.array(v) for k, v in SH["points"].items()}
SF = {m: {n: Spline(d) for n, d in g.items()} for m, g in SH["surf"].items()}


def belt(x):  # height of the line below the side windows
    return np.polyval(SH["belt"], np.clip(x, -3.6, 1.0))


# ---- upper body and cabin in one: flank W, bonnet D, windscreen and roof T, front XF, back XR
FOLD = L["fold"][np.argsort(L["fold"][:, 0])]


def fold(x, y, z):  # the bonnet's raised middle, with a soft crease from the grille's corner to the windscreen
    d = y - np.interp(x, FOLD[:, 0], FOLD[:, 1])
    return 0.0040 * (1 - ss(d, -0.014, 0.046)) * ss(x, 0.02, 0.50) * ss(z, 0.70, 0.76)


def keel(y, z):  # the tailgate comes to a soft point in the middle
    return 0.006 * np.clip(1 - y / 0.26, 0, 1) ** 2 * ss(z, 0.74, 0.86) * (1 - ss(z, 1.08, 1.16))


def dent(x, y, z):  # bowls behind the door handles
    r = 0
    for c, zc in BOWLS:
        q = np.clip(1 - ((x - c) ** 2 + (z - zc) ** 2) / 0.071**2, 0, 1)
        r = r + 0.0235 * q**1.7  # the rim is soft
    return r * (y > 0.6)


BOWLS = ((-1.271, 0.857), (-2.303, 0.912))
# hollow around the rear number plate, from the bright bar down; outline (y, z)
HOLLOW = rounded([(0.392, 0.860), (0.345, 0.594), (-0.345, 0.594), (-0.392, 0.860)], [0, 0.045, 0.045, 0], 8)


def hollow(x, y, z):
    k = x < -3.2
    d = np.full(x.shape, 1.0)
    d[k] = sdf(np.stack([y[k], z[k]], 1), HOLLOW)
    return 0.024 * (1 - ss(d, -0.036, 0.003)) * (1 - ss(z, 0.785, 0.812))  # it ends behind the bright bar


def U(P, plain=False):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["U"]
    a = y - s["W"](x, z - belt(x) + 1.05)
    b = z - smax(s["D"](x, y), s["T"](x, y), 0.018)
    c = x - s["XF"](z, y)
    d = s["XR"](z, y) - x
    kb = 0.13 - 0.03 * ss(-x, -0.15, 0.25) - 0.03 * ss(-x, 1.2, 1.9) - 0.045 * ss(-x, 2.85, 3.05)
    a = smax(a, c, 0.25 + 0.30 * ss(z, 0.30, 0.46))
    lip = ss(z, 1.27, 1.51)  # the roof ends in a crisp edge above the rear screen
    f = smax(smax(a, b, kb), d, 0.24 - 0.16 * ss(z, 1.03, 1.15) - 0.050 * lip)
    return f if plain else f - fold(x, y, z) + dent(x, y, z) + hollow(x, y, z) - keel(y, z) * (x < -3.2)


# ---- wheel arches: radius over angle around the wheel centre, fitted to the measured edges
WF = np.array([0.0, 0.306])
WR = np.array([-2.703, 0.306])


def _polar(pts, c, n=4, w=None):
    d = np.asarray(pts, float)[:, [0, -1]] - c
    a = np.arctan2(d[:, 0], d[:, 1])
    r = np.hypot(d[:, 0], d[:, 1])
    return np.polyfit(a, r, n), a.min(), a.max()


def _radius(q, a):
    return np.polyval(q[0], np.clip(a, q[1], q[2]))


def _at(P, c):
    dx = P[:, 0] - c[0]
    dz = P[:, 2] - c[1]
    return np.hypot(dx, dz), np.arctan2(dx, dz)


AF = _polar(np.concatenate([L["farch"], L["fbumparch"]]), WF, 7)
AR = _polar(np.concatenate([L["rarch"], L["rbumparch"]]), WR, 7)
# the crease from which the arches stand out; its lower ends run down to the sill and to the edge of the bumper
CF = _polar(np.concatenate([L["fflare"], [(0.440, 0.8, 0.33), (0.440, 0.8, 0.26), (-0.408, 0.8, 0.50), (-0.428, 0.8, 0.40), (-0.432, 0.8, 0.33)]]), WF, 6)
CR = _polar(np.concatenate([L["rflare"], [(-2.292, 0.8, 0.52), (-2.276, 0.8, 0.42), (-2.272, 0.8, 0.34), (-3.085, 0.8, 0.560), (-3.12, 0.8, 0.45)]]), WR, 6)


def arch(P, which):  # distance to the arch edge in side view (negative = inside the opening)
    r, a = _at(P, (WF, WR)[which])
    return r - _radius((AF, AR)[which], a)


def band(P, which):  # distance to the crease around a wheel arch (negative = between crease and edge)
    r, a = _at(P, (WF, WR)[which])
    return r - _radius((CF, CR)[which], a)


_D = np.radians


def flare(P):  # how far the arches stand out: from nothing at the crease to the full width at the edge
    out = 0
    for c, A, C, h in ((WF, AF, CF, 0.021), (WR, AR, CR, 0.0085)):
        r, a = _at(P, c)
        ra, rc = _radius(A, a), _radius(C, a)
        t = np.clip((rc - r) / np.maximum(rc - ra, 0.02), 0, 1.15)
        if h > 0.01:  # the front crease fades out towards the ground, before and behind the wheel
            t = t ** (1 + 0.9 * ss(a, _D(54), _D(92)) + 0.9 * ss(-a, _D(48), _D(78)))
        out = out + h * t
    return out * ss(np.abs(P[:, 1]), 0.45, 0.62) * (1 - ss(P[:, 2], 0.84, 0.90))


# ---- front bumper with the grille's surround
_S = ([-0.62, -0.40, -0.31, -0.26, -0.235, -0.129, -0.043, 0.059, 0.140, 0.157, 0.399], [0.570, 0.576, 0.600, 0.617, 0.621, 0.630, 0.642, 0.656, 0.664, 0.660, 0.546])
_t = np.linspace(_S[0][0], _S[0][-1], 600)
_S = _t, np.convolve(np.pad(PchipInterpolator(*_S)(_t), 20, "edge"), np.hanning(43)[1:-1] / np.hanning(43).sum(), "valid")  # without kinks
ZB = 0.7425  # the bonnet ends here, above the grille


def way(P):  # across the corner, as seen from the front left
    return (np.abs(P[:, 1]) - P[:, 0]) / np.sqrt(2)


def zf(P):  # height of its upper edge: along the lamp, then down to the wheel arch
    return np.interp(way(P), *_S)


def shelf(P, z0, u):
    return P[:, 2] - (z0 - 0.002) + 0.50 * np.clip(u, -0.03, 0)


def bB(P):  # low down it tucks in a little
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["B"]
    q = smax(z, 0.250, 0.05)
    u = q - z
    return smax(y - s["W"](x, q) + 0.22 * u, x - s["X"](q, y) + 0.45 * u, 0.26)


def horn(P):  # between grille and lamp the bumper reaches up to the bonnet
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    return np.maximum(np.maximum(U(P), z - ZB), np.maximum(y - np.interp(z, [0.60, 0.62, 0.74], [0.440, 0.446, 0.486]), 0.45 - x))


def fb(P):
    x, u = P[:, 0], U(P)
    # beside the lamp the skin runs on above its edge, where it is cut off
    f = smax(np.maximum(bB(P), 0.14 - x), shelf(P, zf(P) + 0.030 * ss(way(P), 0.125, 0.170), u), 0.012 + 0.060 * ss(x, 0.40, 0.62))
    return smin(f, horn(P), 0.035) - flare(P)


# ---- rear bumper: its back stands out behind the tailgate, which sinks into a niche with a bevelled edge
_G = np.array([(0.0, 0.5155), (0.207, 0.5165), (0.407, 0.520), (0.470, 0.527), (0.515, 0.545), (0.540, 0.575), (0.556, 0.640), (0.577, 0.745), (0.585, 0.90)])
_G = smooth(resample(_G, 300), 160)
NICHE = np.concatenate([_G, (_G * [-1, 1])[::-1][:-1]])
_XG = L["rbumpgap"][np.argsort(L["rbumpgap"][:, 2])]
_XG = np.concatenate([[(-2.90, 0, 0.500), (-2.955, 0, 0.5375)], _XG, [(-3.180, 0, 0.775)]])
_XG = _XG[:, 2], _XG[:, 0]  # front edge of its sides, over the height


def bQ(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["Q"]
    q = smax(z, 0.300, 0.05)
    u = q - z
    return smax(y - s["W"](x, q) + 0.10 * u, s["X"](q, y) - x + 0.38 * u, 0.26)


def rb(P):
    x, z = P[:, 0], P[:, 2]
    e = 0.030 * np.maximum(ss(x, -3.24, -3.18), ss(P[:, 1], 0.560, 0.580))  # the skin runs on beyond its edge, where it is cut off
    f = smax(np.maximum(bQ(P), (x - np.interp(z, *_XG)) * 0.8 - e), shelf(P, 0.7655 + e, U(P, True)), 0.012 + 0.030 * ss(-x, 3.20, 3.36))
    return f - flare(P) * (x > -3.2)


def body(P):
    return U(P) - flare(P)


def top_fb(P):  # its upper edge
    return shelf(P, zf(P), U(P))


def edge_rb(P):  # its upper and front edge
    return np.maximum((P[:, 0] - np.interp(P[:, 2], *_XG)) * 0.8, shelf(P, 0.7655, U(P, True)))


def under_fb(P, gap):  # negative where the bumper takes over from the body
    return np.where(P[:, 0] > 0.14, np.minimum(horn(P), top_fb(P)) - gap, 0.5)


def niche(P):  # distance to the outline of the tailgate's lower part (negative = tailgate)
    s = np.full(len(P), 1.0)
    k = (P[:, 0] < -3.2) & (P[:, 2] > 0.36)
    s[k] = sdf(np.stack([P[k, 1], P[k, 2]], 1), NICHE)
    return s


def bevel(P):  # the slope from the bumper's edge down to the tailgate (negative = kept)
    return 0.32 * (U(P, True) - 0.002 - 2.9 * niche(P))


def under_rb(P, gap):
    e = edge_rb(P)
    e = np.where(np.abs(P[:, 1]) < 0.60, np.maximum(e, -niche(P)), e)
    return np.where(P[:, 0] < -2.8, e - gap, 0.5)


# ---- sill panel between the wheels
def zsill(x):  # lower edge of the doors
    return 0.3185 - 0.0135 * x


def sill(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    u = (y - 0.727) / 0.0870
    v = (z - (zsill(x) - 0.060)) / 0.0575
    r = (np.abs(u) ** 3.4 + np.abs(v) ** 3.4) ** (1 / 3.4)
    return (r - 1) * 0.055
