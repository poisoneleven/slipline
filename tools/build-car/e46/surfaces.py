# the E46 coupé's outer shape as smooth implicit functions (negative = inside), built from shape.json
# car frame everywhere in this folder: x forward from the front axle, y to the left, z up from the ground, metres
import json, os, numpy as np
from scipy.interpolate import PchipInterpolator
from geo import *
from splines import *

HERE = os.path.dirname(os.path.abspath(__file__))
SH = json.load(open(os.path.join(HERE, "shape.json")))
L = {k: np.array(v) for k, v in SH["lines"].items()}
SF = {m: {n: Spline(d) for n, d in g.items()} for m, g in SH["surf"].items()}
WB = 2.725


# ---- wheel arches: radius over angle around the wheel centre, fitted to the measured edges
WF = np.array([0.0, 0.318])
WR = np.array([-WB, 0.318])
AF, AR = (np.array(SH["arch"][k])[::-1] for k in ("front", "rear"))


def arch(P, which):  # distance to the arch edge in side view (negative = inside the opening)
    c, w = ((WF, AF), (WR, AR))[which]
    dx = P[:, 0] - c[0]
    dz = P[:, 2] - c[1]
    return np.hypot(dx, dz) - np.polyval(w, np.clip(np.arctan2(dx, dz), -1.9, 1.9))


def s3(t, a, b):
    q = np.clip((t - a) / (b - a), 0, 1)
    return q * q * (3 - 2 * q)


def flare(P):  # the soft swell around the arches
    o = 0.0
    for k, (h, w) in enumerate(((0.012, 0.14), (0.016, 0.15))):
        t = np.clip(arch(P, k) / w, 0, 1)
        o = o + h * (1 - t) ** 2 * (1 + 2 * t)
    return o * s3(np.abs(P[:, 1]), 0.45, 0.65)


# ---- bonnet: a fine crease from the kidney's outer corner to the windscreen's corner; the middle lies a little higher
RIDGE = np.array([(-0.62, 0.560), (-0.40, 0.527), (-0.30, 0.514), (-0.20, 0.502), (-0.10, 0.488), (0.0, 0.474), (0.1, 0.460), (0.2, 0.443), (0.3, 0.420), (0.4, 0.392), (0.5, 0.362), (0.6, 0.332), (0.68, 0.310)])


def ridge(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    d = y - np.interp(x, RIDGE[:, 0], RIDGE[:, 1])
    a = np.sqrt(d * d + 0.006**2) - 0.006
    return 0.0055 * np.exp(-a / np.where(d < 0, 0.20, 0.075)) * s3(x, -0.72, -0.45) * s3(z, 0.66, 0.74)


def skirt(P):  # low down the doors swing out a little, and in again above the sill
    z = P[:, 2] - zseam(P[:, 0]) + 0.290
    o = 0.0060 * (1 - s3(z, 0.317, 0.372)) - 0.0050 * (1 - s3(z, 0.286, 0.316))
    return o * s3(np.minimum(arch(P, 0), arch(P, 1)), 0.0, 0.12) * s3(np.abs(P[:, 1]), 0.45, 0.65) * (P[:, 0] < 0) * (P[:, 0] > -WB)


BOWL = (-1.8130, 0.8260, 0.0660, 0.0450)  # behind the door handle, seen from the side: middle and half axes


def dent(P):
    r = ((P[:, 0] - BOWL[0]) / BOWL[2]) ** 2 + ((P[:, 2] - BOWL[1]) / BOWL[3]) ** 2
    return 0.0215 * np.clip(1 - r, 0, 1) ** 1.35 * (np.abs(P[:, 1]) > 0.6)


# ---- the back: boot lid, its face and the bumper's face are simple formulas, not free surfaces. Across the car each of them only
# ever bends further away, so that reflections run over them without a wave. Fitted to the gaps around the lid, the lamps, the lower
# edge of the rear window and the outline in photographs taken from the side
bow = lambda y, a, b: (0.5 * a + 0.25 * b * y * y) * y * y  # an arc that gets tighter towards the side


def lid_z(x, y):  # the boot lid and the wings beside it
    t, w = -3.205 - x, y * y
    return 1.0395 - 0.085 * t - 0.013 * t * t - 0.045 * w - (0.35 - 0.33 * t) * w**3


_back = PchipInterpolator([0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.96, 0.99, 1.02], [-3.6480, -3.6460, -3.6450, -3.6420, -3.6370, -3.6310, -3.6250, -3.6215, -3.6220, -3.6265, -3.6360, -3.6470])


def back_x(z, y):  # the face below its edge: almost upright
    return _back(np.clip(z, 0.50, 1.02)) + bow(y, 0.24, 0.80 + 0.4 * ss(z, 0.80, 1.0))


def deck(x, y):  # what the body is on top; behind the side windows it goes over into the boot lid
    t = ss(-x, 2.70, 3.10)
    return (1 - t) * SF["U"]["D"](x, y) + t * lid_z(np.minimum(x, -2.6), y)


# ---- upper body: flank W, top, front XF, back
def U(P, plain=False):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["U"]
    a = y - s["W"](x, z)
    b = z - deck(x, y)
    c = x - s["XF"](z, y)
    d = back_x(z, y) - x
    kf = 0.09 + 0.06 * np.maximum(1 - ss(x, 0.35, 0.75), ss(y, 0.45, 0.75))
    kb = kf + (0.10 - kf) * ss(-x, 0.9, 2.4)
    kc = 0.17 - 0.09 * ss(z, 0.80, 0.98)  # the corner between flank and back
    f = smax(smax(a, c, 0.15), smax(b, d, 0.05), kb + (kc - kb) * ss(d - b, -0.05, 0.05))
    return f if plain else f - flare(P) - ridge(P) - skirt(P) + dent(P)


# ---- cabin: side glass S, roof R, and two even panes of glass, so that they mirror without waves
def pane(k, z, y):
    t = z - SH["panes"][k]["zm"]
    q = np.asarray(y, float) ** 2
    c = SH["panes"][k]["c"]
    return c[0] + c[1] * t + c[2] * t * t + (c[3] + c[4] * t + c[5] * q) * q


RSX, RSC = -2.85, (1.1815, 0.4016, -0.0101, -0.0300, 0.0206, -0.2713, -0.1422, -0.4124, -0.0612, 0.8752)
POWERS = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 1), (0, 3), (1, 3))  # of q = x - xm and w = y * y


def rear_glass(x, y):  # height of the rear window
    q, w = np.asarray(x, float) - RSX, np.asarray(y, float) ** 2
    return sum(c * q**i * w**j for c, (i, j) in zip(RSC, POWERS))


def H(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    xr = np.clip(x, -2.60, -1.14)
    a = y - SF["H"]["S"](x, z)
    q = 0.990 - z  # behind the side windows it draws in below the shoulder, so that nothing of it shows on the flank
    a = a + 0.85 * 0.5 * (q + np.sqrt(q * q + 0.022**2)) * ss(-x, 2.50, 2.95)
    b = z - SF["H"]["R"](xr, y) + 0.25 * np.abs(x - xr)
    c = (x - pane("front", z, y)) * 0.55
    d = (z - rear_glass(smin(np.maximum(x, -3.6), 0 * x - 2.17, 0.25), np.minimum(y, 0.72))) * 0.92  # a soft limit: the roof runs on without a bend
    kr = 0.06 + 0.04 * ss(-x, 1.25, 1.75) + 0.03 * ss(-x, 1.9, 2.35)
    return smax(smax(smax(a, c, 0.05), d, 0.05), b, kr)


def upper(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    # the rear pillar flows into the shoulder and around the window's lower corner into the wing; only the glass meets the lid at an angle
    k = 0.003 + 0.117 * ss(x + 3.12, 0.0, 0.42) * ss(-x, 1.6, 2.4) + 0.024 * (1 - ss(-x, 1.6, 2.4))
    k = smax(k, 0.003 + 0.027 * ss(y, 0.590, 0.690), 0.008)
    return smin(U(P), smax(H(P), 0.86 + 0.09 * ss(-x, 3.15, 3.45) - z, 0.045), k)


def body(P):
    return upper(P)


# ---- front bumper of the M Sport package: a smooth skin with a shelf on top and two lips below
def way(P):  # across the corner, as seen from the front left
    return (np.abs(P[:, 1]) - P[:, 0]) / np.sqrt(2)


def zf(P):  # height of its upper edge
    return 0.5375 - 0.0135 * (1 - ss(np.abs(P[:, 1]), 0.22, 0.34))


def shelf(P, z0, slope):
    return P[:, 2] - (z0 - 0.002) + slope * np.maximum(U(P, True), -0.03)


def bB(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["B"]
    return smax(y - s["W"](x, z), x - s["X"](z, y), 0.15)


# lower edge of the band below the intake; it climbs behind the fog lamp and runs on as an edge along the side: (way, z)
BAND = np.array([(-0.45, 0.224), (-0.305, 0.224), (-0.209, 0.226), (-0.126, 0.230), (-0.046, 0.238), (0.018, 0.250), (0.057, 0.264), (0.085, 0.279), (0.110, 0.287), (0.149, 0.289), (0.222, 0.291), (0.314, 0.293), (0.40, 0.294)])
_w = np.linspace(-0.45, 0.40, 300)
BAND = np.stack([_w, smooth(np.interp(_w, *BAND.T)[:, None], 120)[:, 0]], 1)


def band(P):  # height above the band's lower edge
    return P[:, 2] - np.interp(way(P), *BAND.T)


UNDER = 0.0130  # below its sharp edge the skin steps back within this height


def lips(P):  # how far the band stands out above its lower edge: in front a wedge, along the side a sharp edge
    w, d = way(P), band(P)
    lip = np.where(d > 0.036, 1 - s3(d, 0.036, 0.092), s3(d, 0.002, 0.034))
    t = ss(w, 0.00, 0.12)
    return 0.036 * lip * (1 - t) + 0.011 * np.clip(1 - d / 0.070, 0, 1.2) ** 2 * t


FLAP = 0.409  # the flap below the corner starts here


def flap(P):  # how far it stands out
    z, w = P[:, 2], way(P)
    h = z - low_fb(P)
    return (0.030 - 0.017 * ss(w, 0.00, 0.24)) * s3(-z, -0.230, -0.198) * (1 - 0.45 * np.clip(1 - h / 0.018, 0, 1) ** 2)


def low_fb(P):  # its lower edge
    y = np.abs(P[:, 1])
    return np.where(y < FLAP, np.interp(way(P), *BAND.T), 0.1665 + 0.014 * ss(way(P), 0.12, 0.32))


def fbump(P):
    x = P[:, 0]
    return smax(np.maximum(bB(P), 0.14 - x), shelf(P, zf(P), 0.25), 0.014 + 0.045 * ss(x, 0.29, 0.42))


def fbU(P):  # above the edge
    return fbump(P) - flare(P) - lips(P)


def fbL(P):  # below it
    return fbump(P) - flare(P) - flap(P)


def fb(P):
    return np.where(band(P) > -0.5 * UNDER, fbU(P), fbL(P))


# ---- rear bumper
ZR = np.array([(-2.90, 0.606), (-2.93, 0.608), (-2.98, 0.6128), (-3.03, 0.6158), (-3.09, 0.6182), (-3.20, 0.6222), (-3.31, 0.6277), (-3.43, 0.6328), (-3.53, 0.6340), (-3.62, 0.6320), (-3.70, 0.6305)])


def zr(P):
    return np.interp(-P[:, 0], -ZR[:, 0], ZR[:, 1])


def bQ(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    s = SF["Q"]
    q = smax(z, 0.300, 0.05)
    u = q - z
    return smax(y - s["W"](x, q) + 0.18 * u, s["X"](q, 0 * y) + 0.008 + bow(y, 0.50, 0.0) - x + 0.30 * u, 0.24)


EDGE = np.array([(-2.90, 0.350), (-3.064, 0.359), (-3.26, 0.377), (-3.431, 0.391), (-3.532, 0.400), (-3.62, 0.4025), (-3.76, 0.403)])  # the edge that runs around it at half height
LOW_R = np.array([(-3.05, 0.300), (-3.115, 0.262), (-3.140, 0.240), (-3.170, 0.2275), (-3.22, 0.2245), (-3.375, 0.237), (-3.488, 0.254), (-3.565, 0.277), (-3.62, 0.280), (-3.80, 0.280)])  # its lower edge


def edge_d(P):  # height above it
    return P[:, 2] - np.interp(-P[:, 0], *(EDGE * [-1, 1]).T)


def edge(P):  # how far the skin stands out above it
    return np.clip(1 - edge_d(P) / 0.048, 0, 1.25) ** 1.6 * (0.003 + 0.010 * ss(-P[:, 0], 3.02, 3.32))


def low_rb(P):
    return np.interp(-P[:, 0], *(LOW_R * [-1, 1]).T)


def rbump(P):
    x = P[:, 0]
    return smax(np.maximum(bQ(P), x + 2.80), shelf(P, zr(P), 0.28), 0.014 + 0.040 * ss(-x, 2.94, 3.08))


def rbU(P):
    return rbump(P) - flare(P) - edge(P)


def rbL(P):
    return rbump(P) - flare(P)


def rb(P):
    return np.where(edge_d(P) > -0.5 * UNDER, rbU(P), rbL(P))


# ---- sill of the M Sport package: hollow at the top, below it a rounded edge that stands out
def zseam(x):  # its upper edge
    return np.interp(-x, [0.35, 0.50, 1.09, 1.75, 2.35], [0.280, 0.2825, 0.2905, 0.2955, 0.3000])


_sill = PchipInterpolator([-0.140, -0.122, -0.113, -0.104, -0.094, -0.084, -0.070, -0.056, -0.044, -0.020, 0.0, 0.05], [-0.030, -0.006, 0.0050, 0.0105, 0.0125, 0.0115, 0.0060, 0.0, -0.0025, -0.0040, -0.0045, -0.0045])


def sill(P):
    x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]
    d = z - zseam(x)
    side = y - SF["U"]["W"](x, 0 * x + 0.300) - flare(P) - _sill(np.clip(d, -0.140, 0.05))
    return smax(side, -0.121 - d, 0.016)
