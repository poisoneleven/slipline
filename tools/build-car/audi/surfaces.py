# the car's outer shape as smooth implicit functions (negative = inside), built from shape.json
# car frame everywhere in this folder: x forward from the front axle, y to the left, z up, metres
# car frame: x forward from the front axle, y left, z up from the ground, metres (standard ride height)
import json, os, numpy as np
from geo import *
from splines import *

HERE = os.path.dirname(os.path.abspath(__file__))
SH = json.load(open(os.path.join(HERE, "shape.json")))
L = {k: np.array(v) for k, v in SH["lines"].items()}


SF = {m: {n: Spline(d) for n, d in g.items()} for m, g in SH["surf"].items()}


from raised import *


# ---- upper body and cabin
def U(P, plain=False):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["U"]
    a = y - s["W"](x, z)
    b = z - s["D"](x, y)
    c = x - s["XF"](z, y)
    d = s["XR"](z, y) - x
    kf = 0.09 + 0.06 * np.maximum(1 - ss(x, 0.35, 0.75), ss(y, 0.45, 0.75))
    kb = kf + (0.10 - kf) * ss(-x, 0.9, 2.4) - 0.04 * ss(-x, 2.9, 3.35)
    kd = 0.2 - 0.14 * ss(z, 0.80, 0.95)
    f = smax(smax(smax(a, c, 0.2), d, kd), b, kb)
    return f if plain else f - bulge(x, y, z)


# ---- rear screen
# The measured glass is bowed: at equal height its middle lies 18 to 23 cm behind its edges. The game's camera looks down on
# the car, and from there that reads as a bent window. The owner wants it straight, so this one is an even, shallower bow;
# the difference is shared, the middle comes forward and the edges go back by 4 cm each.
RS_Y = 0.55  # half width at which the bow is given


def _rs(y):  # measured line at one width as a parabola over the height
    z = np.linspace(1.03, 1.32, 15)
    return np.polyfit(z - 1.175, SF["H"]["RS"](z, np.full(15, y)), 2)


RS_MID = 0.5 * (_rs(0.0) + _rs(RS_Y))


def rearscreen(z, y):
    bow = 0.1245 - 0.144 * (z - 1.175)
    return np.polyval(RS_MID, z - 1.175) + bow * ((y / RS_Y) ** 2 - 0.5)


def H(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["H"]
    a = y - s["S"](x, z)
    b = z - s["R"](x, y)
    c = (x - s["WS"](z, y)) * 0.55
    d = (rearscreen(z, y) - x) * 0.45
    kr = np.where(x > -1.7, 0.13 - 0.01 * ss(-x, 1.05, 1.5), 0.12 + 0.02 * ss(-x, 1.9, 2.35))
    return smax(smax(smax(a, c, 0.055), d, 0.09), b, kr)


def upper(P):
    x, y = P[:, 0], np.abs(P[:, 1])
    zc = 0.86 + 0.13 * ss(-x, 1.6, 2.9)
    # the pillar flows into the shoulder; the glass meets the boot lid at an angle
    k = 0.03 + 0.09 * ss(-x, 2.50, 3.00) * (1 - ss(-x, 3.10, 3.35)) * ss(y, 0.40, 0.62)
    return smin(U(P), np.maximum(H(P), zc - P[:, 2]), k)


# ---- bumpers
def zf(P):
    return np.interp(P[:, 0], [0.262, 0.50], [0.5985, 0.589]) - (1 - ss(np.abs(P[:, 1]), 0.30, 0.42)) * 0.026


def zr(P):
    return 0.6245 - 0.004 * ss(np.abs(P[:, 1]), 0.3, 0.8)


def shelf(P, z0):
    return P[:, 2] - (z0 - 0.002) + 0.50 * np.maximum(U(P, True), -0.03)


def bB(P):  # below z0 the panels run on straight and tuck in a little
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["B"]
    q = smax(z, 0.268, 0.05)
    u = q - z
    return smax(y - s["W"](x, q) + 0.22 * u, x - s["X"](q, y) + 0.45 * u, 0.26)


def bQ(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["Q"]
    q = smax(z, 0.368, 0.05)
    u = q - z
    return smax(y - s["W"](x, q) + 0.10 * u, s["X"](q, y) - x + 0.38 * u, 0.27)


def fbump(P):
    return smax(np.maximum(bB(P), 0.14 - P[:, 0]), shelf(P, zf(P)), 0.012 + 0.075 * ss(P[:, 0], 0.26, 0.60))


def rbump(P):
    return smax(np.maximum(bQ(P), P[:, 0] + 2.70), shelf(P, zr(P)), 0.012 + 0.075 * ss(-P[:, 0], 2.80, 3.20))


# ---- wheel arches: radius over angle around the wheel centre, fitted to the measured edges
WF = np.array([0.0, 0.300])
WR = np.array([-2.617, 0.300])


def _arch(pts, c):
    d = pts[:, [0, 2]] - c
    a = np.arctan2(d[:, 0], d[:, 1])
    r = np.hypot(d[:, 0], d[:, 1])
    k = np.abs(a) < 1.75
    A = np.stack([np.ones(k.sum()), a[k], a[k] ** 2, a[k] ** 3, a[k] ** 4], 1)
    w = np.linalg.lstsq(A, r[k], rcond=None)[0]
    print("arch fit error max %.1f mm" % (1e3 * np.abs(A @ w - r[k]).max()))
    return w


AF = _arch(np.concatenate([L["farch"], L["fbumparch"]]), WF)
AR = _arch(np.concatenate([L["rarch"], L["rbumparch"]]), WR)


def arch(P, which):  # distance to the arch edge in side view (negative = inside the opening)
    c, w = ((WF, AF), (WR, AR))[which]
    dx = P[:, 0] - c[0]
    dz = P[:, 2] - c[1]
    a = np.clip(np.arctan2(dx, dz), -1.75, 1.75)
    return np.hypot(dx, dz) - (w[0] + w[1] * a + w[2] * a * a + w[3] * a**3 + w[4] * a**4)


def lip(P):  # slightly raised edge around the arches
    d = np.minimum(arch(P, 0), arch(P, 1))
    return (
        0.0045
        * np.exp(-((np.maximum(d, 0) / 0.030) ** 2))
        * ss(np.abs(P[:, 1]), 0.55, 0.70)
        * (1 - ss(P[:, 2], 0.72, 0.80))
    )


def body(P):
    return upper(P) - lip(P)


def fb(P):
    return fbump(P) - lip(P)


def rb(P):
    return rbump(P) - lip(P)


# ---- sill panel between the wheels
def sill(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    u = (y - 0.735) / 0.0885
    v = (z - 0.262) / 0.068
    r = (np.abs(u) ** 3.6 + np.abs(v) ** 3.6) ** (1 / 3.6)
    return (r - 1) * 0.066
