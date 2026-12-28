# the BMW's own part of the assembly: its numbers, the lines drawn into its paint, the picture of its tail lamps
import os
from rear import *
from textures import st, img, srgb

ID = "bmw-e46"
WB = 2.725  # wheelbase
REAR = float(os.environ.get("CGF", 0.46))  # share of the wheelbase from the front axle back to the centre of mass
ZW = 0.3186  # height of the wheel centres
TF, TR = 0.7355, 0.7400  # half tracks
LOWF, LOWR = 0.0, 0.0  # the body was measured on cars with the sports suspension, it already stands as low as it should
TYRE = (0.3954, "225/40 R18", 0.0837, 0.3186, 0.0915)  # section, side wall, radius, half the tread: see wheel.py


def on_side(p, n=90, F=body):
    "a line given as (x, z), put on the side of the car"
    p = smooth(resample(np.asarray(p, float), n), 2)
    return np.stack([p[:, 0], ys(F, p[:, 0], p[:, 1]), p[:, 1]], 1)


def on_top(p, n=90):
    "a line given as (x, y), put on the body from above"
    p = smooth(resample(np.asarray(p, float), n), 2)
    return np.stack([p[:, 0], p[:, 1], zt(body, p[:, 0], p[:, 1])], 1)


on = lambda p, n=24: M.project_on(body, resample(np.array(p, float), n), 3)
ROOF = [(-1.262, 0.542), (-1.33, 0.522), (-1.42, 0.499), (-1.54, 0.476), (-1.664, 0.466), (-1.739, 0.462), (-1.822, 0.463), (-1.904, 0.466), (-1.978, 0.472), (-2.045, 0.477), (-2.115, 0.483), (-2.181, 0.489), (-2.249, 0.496), (-2.322, 0.503), (-2.40, 0.510), (-2.50, 0.520)]
BOOT = [(-3.090, 0.668), (-3.14, 0.656), (-3.18, 0.647), (-3.22, 0.635), (-3.26, 0.629), (-3.30, 0.626), (-3.34, 0.623), (-3.38, 0.619), (-3.42, 0.615), (-3.46, 0.609), (-3.50, 0.605), (-3.54, 0.596), (-3.565, 0.587)]
CREASE = [(-0.268, 0.7545), (-0.30, 0.7618), (-0.50, 0.7738), (-0.70, 0.7836), (-0.90, 0.793), (-1.10, 0.8019), (-1.30, 0.8096), (-1.50, 0.8166), (-1.70, 0.8207), (-1.955, 0.8290), (-2.15, 0.8337), (-2.35, 0.8384), (-2.55, 0.8427), (-2.75, 0.8459), (-2.95, 0.849), (-3.15, 0.8505), (-3.35, 0.8525)]


# the big panels are divided for the paint picture by the direction they are seen from, away from the lines drawn there
VIEWS = dict(paint=[(0, 1, 0.18), (0, 0.05, 1), (1, 0, 0.35), (-1, 0, 0.12)], fpaint=[(1, 0.25, 0.1), (0.25, 1, 0.1), (0, 0, 1)], rpaint=[(-1, 0.25, 0.1), (-0.25, 1, 0.1), (0, 0, 1)])


def drawn():
    a, b = (L[k][:, [0, 2]] for k in ("gapA", "gapB"))
    return np.concatenate([on_side(CREASE, 1500), on_side(a, 300), on_side(b, 300), on_top(L["bonnetgap"][:, :2], 700), on_top(BOOT, 300), on_top(ROOF, 700)])


def marks(shade, Q, part, near, px):
    "panel gaps, seams and the crease along the side, drawn into the brightness of the paint. Q: place of every pixel, px: its size"
    upper_ = part <= 1  # the body; 2 is the front bumper, 6 the rear one
    a, b = L["gapA"][:, [0, 2]], L["gapB"][:, [0, 2]]
    x = np.linspace(-1.775, -0.665, 14)
    low = np.stack([x, np.interp(-x, [0.50, 1.09, 1.75], [0.296, 0.303, 0.309])], 1)
    door = [on_side(np.concatenate([[(-0.716, 0.904)], a, [(-0.660, 0.279)]])), on_side(np.concatenate([[(-1.924, 0.950)], b[:-1], low]), 200)]
    bonnet_ = on_top(np.concatenate([[(0.492, 0.673)], L["bonnetgap"][:, :2], [(-0.660, 0.748), (-0.685, 0.752)]]), 160)
    side_ = on_top(BOOT)
    y, z = L["bootgap"][:, 1], L["bootgap"][:, 2]
    p = smooth(resample(np.concatenate([[(0.584, 0.968)], np.stack([y, z], 1)[1:-1], [(-0.02, 0.6565)]]), 160), 2)
    rear_ = np.stack([xb(body, p[:, 0], p[:, 1]), p[:, 0], p[:, 1]], 1)
    lamp = [on([(0.640, 0.322, 0.575), (0.631, 0.303, 0.571), (0.628, 0.296, 0.563), (0.636, 0.289, 0.546), (0.652, 0.280, 0.522)]), on([(0.434, 0.752, 0.610), (0.438, 0.756, 0.532)])]
    d = near(*door, bonnet_, side_, rear_, *lamp)
    line = np.clip(0.5 - (d - 0.0017) / (1.3 * px), 0, 1) * upper_
    halo = np.exp(-((d / 0.0070) ** 2)) * upper_
    # fine seams: beside the roof, between wing and pillar, around the cover of the headlamp washer
    w = np.array([(0.602, 0.4530, 0.5740), (0.6025, 0.4535, 0.5400), (0.5895, 0.500, 0.5385), (0.574, 0.5430, 0.5390), (0.5705, 0.5515, 0.5450), (0.5695, 0.5535, 0.5540), (0.5700, 0.5510, 0.5640), (0.5740, 0.5410, 0.5690), (0.5895, 0.498, 0.5715), (0.602, 0.4530, 0.5740)])
    d = near(on_top(ROOF, 120), on_side([(-0.622, 0.893), (-0.690, 0.893)], 8), on(w, 70))
    seam = np.clip(0.5 - (d - 0.0008) / (1.4 * px), 0, 1) * upper_
    # the narrow slits in both bumpers
    y = np.linspace(0.300, 0.806, 50)
    z = np.interp(y, [0.305, 0.446, 0.66, 0.804], [0.475, 0.472, 0.468, 0.467])
    f = np.stack([xf(fbU, y, z), y, z], 1)
    x = np.linspace(-3.075, -3.590, 50)
    z = np.interp(-x, [3.07, 3.32, 3.56, 3.60], [0.555, 0.570, 0.585, 0.587])
    r = np.stack([x, ys(rbU, x, z), z], 1)
    slit = np.clip(0.5 - (near(f) - 0.0010) / (1.3 * px), 0, 1) * (part == 2) + np.clip(0.5 - (near(r) - 0.0010) / (1.3 * px), 0, 1) * (part == 6)
    # the crease from the repeater through the door's handle to the tail lamp: a sharp valley, softer towards the back
    d = near(on_side(CREASE, 200))
    k = np.interp(-Q[:, 0], [0.26, 0.31, 1.95, 2.4, 3.3, 3.42], [0, 1, 1, 0.70, 0.45, 0]) * upper_
    crease_ = k * (0.42 * np.exp(-((d / 0.0021) ** 2)) + 0.10 * np.exp(-((d / 0.0080) ** 2)))
    return np.clip(shade * ((1 - 0.16 * halo) * (1 - 0.90 * line) * (1 - 0.48 * seam) * (1 - 0.78 * slit) * (1 - crease_)), 0, 1)


def tail(W=1024, H=512):
    """the tail lamps, seen at 45 degrees: outside a band of small lamps for the indicator above a red field with round
    light-emitting diodes, the reflector around the corner; inside a red frame around the dark window of the reversing lamp.
    All places are given on this field of 1024 x 512 and were read off a photograph that was straightened to it."""
    u, v = np.meshgrid((np.arange(W) + 0.5) / W * 1024, (np.arange(H) + 0.5) / H * 512)
    P = np.stack([u.ravel(), v.ravel()], 1)
    poly = lambda p, r=0.0: sdf(P, rounded(np.array(p, float), r, 6)).reshape(u.shape)
    inn = lambda d, w=1.6: np.clip(0.5 - d / w, 0, 1)[..., None]
    lin = lambda *c: np.array(c, float)
    mix = lambda a, b, t: a * (1 - t) + b * t
    spot = lambda x, y, r: np.hypot(u - x, v - y) - r
    along = lambda pts, t: np.interp(t, [q[1] for q in pts], [q[0] for q in pts])  # x of a line at the height t
    prism = 0.5 + 0.5 * np.cos(2 * np.pi * u / 6.0) * np.cos(2 * np.pi * v / 6.0)
    inner_ = along([(438, 30), (398, 118), (372, 185), (290, 370), (238, 490)], v)  # the slanted edge towards the other lamp
    split_ = along([(668, 40), (690, 90), (712, 150), (724, 200), (742, 270), (758, 320), (790, 400), (808, 490)], v)
    # ---- outer lamp: red all over
    A = np.broadcast_to(lin(0.330, 0.0040, 0.0100), u.shape + (3,)) * (0.88 + 0.12 * prism)[..., None]
    edge = inner_ + np.interp(v, [40, 205, 300], [22, 24, 34])
    # the band of the indicator and the dark band below it
    band_ = inn(np.maximum(np.maximum(edge - u, u - split_ + 8), np.maximum(70 - v, v - 207)), 3)
    up = np.broadcast_to(lin(0.052, 0.0075, 0.0085), u.shape + (3,)) * (0.85 + 0.15 * prism)[..., None]
    small = np.full(u.shape, 99.0)
    for i, y in enumerate((92, 117, 142, 167, 192)):
        for x in np.arange(388 + 11 * (i % 2), 730, 34.0):
            small = np.minimum(small, spot(x - 0.42 * (y - 142), y, 8.5))
    up = mix(up, lin(0.190, 0.0130, 0.0110), inn(small, 6))
    up = mix(up, lin(0.38, 0.036, 0.022), inn(small + 5.0, 5) * 0.6)
    A = mix(A, up, band_)
    dark = inn(np.maximum(np.maximum(edge + 8 - u, u - split_ + 6), np.maximum(212 - v, v - np.interp(u, [380, 430, 470, 560, 640, 740], [300, 262, 250, 262, 288, 306]))), 7)
    A = mix(A, lin(0.040, 0.0060, 0.0085), 0.92 * dark)
    for y, w in ((58, 9), (209.5, 2.2)):  # bright bars above and below the band
        A = mix(A, lin(0.46, 0.040, 0.030), 0.75 * inn(np.maximum(np.abs(v - y) - w, np.maximum(inner_ + 14 - u, u - split_ + 6)), 3))
    A = mix(A, lin(0.47, 0.030, 0.030), 0.70 * inn(np.maximum(np.abs(u - inner_ - 17) - 5.5, np.maximum(50 - v, v - 300)), 3))
    # the field with the big round diodes in columns, the first one bent
    big = np.full(u.shape, 99.0)
    rows = (274, 308, 342, 376, 410)
    for x in (490, 548, 606, 664, 712):
        for y in rows[(0 if x < 640 else 1) :]:
            big = np.minimum(big, spot(x, y, 13.5))
    for x, y in ((452, 252), (440, 286), (432, 320), (430, 354), (433, 388), (439, 420)):
        big = np.minimum(big, spot(x, y, 11.5))
    low = inn(np.maximum(np.maximum(inner_ + 30 - u, u - split_ + 6), np.maximum(222 - v, v - 440)), 6)
    red = lin(0.430, 0.0040, 0.0125) * (0.86 + 0.14 * np.cos(2 * np.pi * (u - 490) / 58.0))[..., None]
    A = mix(A, red, low * (1 - dark))
    A = mix(A, lin(0.120, 0.0022, 0.0046), 0.85 * inn(big, 7) * low)
    A = mix(A, lin(0.56, 0.030, 0.034), 0.45 * inn(np.abs(big + 0.5) - 1.8, 5) * low)
    A = mix(A, lin(0.40, 0.012, 0.016), 0.55 * inn(big + 8.5, 6) * low)
    A = mix(A, lin(0.150, 0.0030, 0.0065), 0.85 * inn(np.maximum(np.abs(v - 465) - 22, u - split_ + 4), 6))
    # around the corner: indicator at the side on top, red reflector with fine ribs, the bulb behind it
    cor = inn(split_ + 7 - u, 3)
    ribs = (0.86 + 0.14 * np.cos(2 * np.pi * v / 11.0))[..., None]
    A = mix(A, lin(0.400, 0.0038, 0.0110) * ribs, cor)
    A = mix(A, lin(0.560, 0.0520, 0.0100) * ribs, cor * inn(v - 206, 6) * np.clip((u - split_) / 60, 0, 1)[..., None])
    A = mix(A, lin(0.070, 0.0030, 0.0050), 0.85 * inn((np.hypot((u - 848) / 0.80, v - 372) - 46), 16) * cor)
    A = mix(A, lin(0.52, 0.20, 0.18), 0.60 * inn(np.abs(u - split_) - np.interp(v, [40, 300, 350, 490], [6, 5, 4, 8]), 4))
    # ---- inner lamp: red frame, dark window with two bars, a mark at its lower end
    B = np.broadcast_to(lin(0.300, 0.0065, 0.0160), u.shape + (3,)) * (0.88 + 0.12 * prism)[..., None]
    win = poly([(122, 236), (292, 236), (192, 460), (44, 460), (58, 400), (92, 300)], [22, 12, 12, 18, 40, 40])
    w = np.broadcast_to(lin(0.050, 0.0230, 0.0250), u.shape + (3,)) * (0.80 + 0.20 * prism)[..., None]
    w = mix(w, lin(0.150, 0.0130, 0.0240), 0.8 * inn(v - 266, 5))
    for y in (270, 331):
        w = mix(w, lin(0.32, 0.060, 0.070), 0.7 * inn(np.abs(v - y) - 2.2, 3))
    w = mix(w, lin(0.36, 0.090, 0.095), 0.7 * inn(poly([(84, 432), (128, 408), (144, 408), (142, 430)], 5), 5))
    B = mix(B, w, inn(win, 3))
    B = mix(B, lin(0.46, 0.028, 0.040), 0.6 * inn(np.abs(win - 3) - 2.2, 3))
    A = np.where((u < inner_ - 8)[..., None], B, A)
    # darker towards the seals
    S = np.stack([TS0 + P[:, 0] / 1024 * (TS1 - TS0), TZ1 - P[:, 1] / 512 * (TZ1 - TZ0)], 1)
    d = np.minimum(sdf(S, tailO), sdf(S, tailI)).reshape(u.shape)
    A = A * np.clip(0.35 + (-d - 0.003) / 0.0060, 0.35, 1)[..., None]
    # ---- light: every diode of the red field, a glow around them, a little in the bands beside
    k = low[..., 0]
    g = k * (0.24 + 1.35 * np.exp(-np.clip(big + 13, 0, None) ** 2 / 70.0) + 0.25 * np.exp(-np.clip(big, 0, None) ** 2 / 200.0))
    g = g + 0.10 * band_[..., 0] * inn(small, 6)[..., 0] + 0.10 * cor[..., 0] * inn(np.hypot((u - 848) / 0.8, v - 372) - 90, 60)[..., 0]
    g = g + 0.10 * inn(np.maximum(win - 26, 6 - win), 8)[..., 0] * (u < inner_ - 8)
    E = np.stack([g, g * 0.010, g * 0.016], -1)
    return img(srgb(A)), img(srgb(E))
