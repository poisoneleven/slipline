# the M4's own part of the assembly: its numbers, the lines drawn into its paint, the picture of its tail lamps
import os
from rear import *
from textures import st, img, srgb

ID = "bmw-f82"
BEAM = (0.86, 0.94, 1.0)  # light of its dipped headlamps (linear): white light-emitting diodes; see src/cars/cars.ts
REAR = float(os.environ.get("CGF", 0.48))  # share of the wheelbase from the front axle back to the centre of mass
ZW = dict(F=0.3275, R=0.3330)  # heights of the wheel centres
TF, TR = 0.7895, 0.7950  # half tracks
LOWF, LOWR = 0.0, 0.0  # the body was measured on M4s as they come from the factory: it stands as low as it should
MIDDLE = -WB / 2
ROUGH = dict(Under=3, Trim=1.6, Tire=1.6, DarkRim=1.6, Interior=1.5)  # how much simpler these may be while driving than elsewhere
TYRE = (0.4292, "255/35 R19", 0.0836, 0.3275, 0.1085)  # section, side wall, radius, half the tread: see wheel.py


def on_side(p, n=90, F=body):
    "a line given as (x, z), put on the side of the car"
    p = smooth(resample(np.asarray(p, float), n), 2)
    return np.stack([p[:, 0], ys(F, p[:, 0], p[:, 1]), p[:, 1]], 1)


def on_top(p, n=90):
    "a line given as (x, y), put on the body from above"
    p = smooth(resample(np.asarray(p, float), n), 2)
    return np.stack([p[:, 0], p[:, 1], zt(body, p[:, 0], p[:, 1])], 1)


on = lambda p, n=24: M.project_on(body, resample(np.array(p, float), n), 3)
# gaps, as they were measured: the door's front and rear edge; the bonnet from the nose along the lamp and over the wing to the
# windscreen's corner; the boot lid beside the rear window; the front bumper between lamp and wheel arch
FRONT, BACK_ = L["gapA"][:, [0, 2]], L["gapB"][:, [0, 2]]
DOOR = [np.concatenate([[(-0.7190, 0.9080)], FRONT[1:], [(-0.6390, 0.2800)]]), np.concatenate([[(-1.9680, 0.9700)], BACK_[1:], [(-1.8600, 0.3100)]])]
_h = L["hoodfront"][L["hoodfront"][:, 1] > 0]
BONNET = np.concatenate([[(float(np.interp(0, L["hoodfront"][::-1, 1], L["hoodfront"][::-1, 0])), -0.02)], _h[::-1][:, :2], [(0.4650, 0.7140)], L["bonnetgap"][1:, :2], [(-0.6100, 0.7650)]])
CORNER = on45r(body, np.polyval(GAP45, [0.9775]), np.array([0.9775]))[0]  # the boot lid's corner at the end of its lip
BOOT = np.concatenate([[(-3.2640, 0.5760)], L["bootside"][1:-2, :2], [(-3.5720, 0.6204), (-3.5950, 0.6155), (-3.6150, 0.6060), CORNER[:2] + [0.0030, 0]]])
VIEWS = dict(paint=[(0, 1, 0.18), (0, 0.05, 1), (1, 0, 0.35), (-1, 0, 0.12)], rpaint=[(-1, 0.25, 0.1), (-0.25, 1, 0.1), (0, 0, 1)])


def beside(n=90):
    "the gap beside the boot lid on top, as far as the lid's corner"
    p = on_top(BOOT, n)
    p = p[p[:, 2] > 0.95]
    return np.concatenate([p, p[-1] + (CORNER - p[-1]) * np.linspace(0, 1, 9)[1:, None]])


def down():
    "the gap from the boot lid's corner down to the tail lamps, which it runs through"
    z = np.linspace(CORNER[2], 0.895, 40)
    return on45r(body, np.polyval(GAP45, z), z)


def drawn():
    a, b = (on_side(d, 300) for d in DOOR)
    return np.concatenate([a, b, on_top(BONNET, 900), beside(300), down(), M.project_on(body, resample(L["fbumpgap"], 60), 3)])


def marks(shade, Q, part, near, px):
    "panel gaps, seams and the small covers, drawn into the brightness of the paint. Q: place of every pixel, px: its size"
    upper_ = part <= 1  # the body with the front bumper; 2 is the rear one
    wing = M.project_on(body, smooth(resample(L["fbumpgap"], 60), 4), 3)
    d = near(*(on_side(p, 160) for p in DOOR), on_top(BONNET, 220), beside(), down(), wing)
    line = np.clip(0.5 - (d - 0.0017) / (1.3 * px), 0, 1) * upper_
    halo = np.exp(-((d / 0.0070) ** 2)) * upper_
    # fine seams: between wing and pillar at the windscreen's corner, around the cover of the headlamp washer
    c = [PT[k] for k in ("WCa", "WCb", "WCc", "WCd", "WCa")]
    c = np.array(sg.Polygon([p[1:] for p in c[:-1]]).buffer(-0.004).buffer(0.004).exterior.coords)
    washer = np.stack([xf(body, c[:, 0], c[:, 1]), c[:, 0], c[:, 1]], 1)
    d = near(on([PT["BHr"], PT["A0"]], 12), washer)
    seam = np.clip(0.5 - (d - 0.0008) / (1.4 * px), 0, 1) * upper_
    return np.clip(shade * ((1 - 0.16 * halo) * (1 - 0.90 * line) * (1 - 0.48 * seam)), 0, 1)


def tail(W=1024, H=512):
    """the tail lamps, seen at 45 degrees: two bars of light run through both of them, the lower one turns up around the corner;
    above them the indicator's round chamber and a smooth reflector, in the inner lamp the clear window of the reversing light.
    All places are given on this field of 1024 x 512 and were read off three photographs that were straightened to it."""
    u, v = np.meshgrid((np.arange(W) + 0.5) / W * 1024, (np.arange(H) + 0.5) / H * 512)
    P = np.stack([u.ravel(), v.ravel()], 1)
    poly = lambda p, r=0.0: sdf(P, rounded(np.array(p, float), r, 8)).reshape(u.shape)
    path = lambda p, n=90: np.abs(sdf(P, smooth(resample(np.array(p, float), n), 6), False)).reshape(u.shape)
    inn = lambda d, w=1.6: np.clip(0.5 - d / w, 0, 1)[..., None]
    lin = lambda *c: np.array(c, float)
    mix = lambda a, b, t: a * (1 - t) + b * t
    ribs = lambda step, depth: (1 - depth + depth * np.cos(2 * np.pi * u / step))[..., None]
    z = TZ1 - v / 512 * (TZ1 - TZ0)
    split = (np.polyval(GAP45, z) - TS0) / (TS1 - TS0) * 1024  # the gap between the two lamps
    prism = (0.94 + 0.06 * np.cos(2 * np.pi * u / 7.0) * np.cos(2 * np.pi * v / 7.0))[..., None]
    # ---- outer lamp: smoky red
    A = np.broadcast_to(lin(0.205, 0.0030, 0.0070), u.shape + (3,)) * prism
    smooth_ = poly([(770, 10), (1040, 10), (1040, 214), (752, 214), (792, 150), (790, 90)], [5, 5, 5, 5, 60, 40])
    A = mix(A, lin(0.400, 0.0100, 0.0170) * (1.15 - 0.55 * np.clip((v - 30) / 180, 0, 1))[..., None], inn(smooth_, 14))
    # the chamber of the indicator: a round lamp, strips of fine ribs above and below it
    ch = poly([(424, 84), (560, 56), (690, 52), (776, 104), (776, 170), (742, 206), (404, 206)], [18, 60, 80, 60, 50, 30, 16])
    A = mix(A, lin(0.270, 0.0044, 0.0095), inn(ch, 4))
    for y0, y1, x0, x1 in ((76, 108, 446, 672), (160, 194, 424, 654)):
        A = mix(A, lin(0.410, 0.0130, 0.0160) * ribs(10.5, 0.30), 0.85 * inn(np.maximum(np.maximum(x0 - u, u - x1), np.maximum(y0 - v, v - y1)), 8) * inn(ch + 6, 4))
    ball = np.hypot(u - 676, (v - 146) * 1.05)
    A = mix(A, lin(0.095, 0.0030, 0.0050), 0.80 * inn(ball - 26, 14))
    A = mix(A, lin(0.480, 0.0600, 0.0500), 0.45 * inn(np.hypot(u - 668, v - 138) - 7, 9))
    A = mix(A, lin(0.520, 0.0300, 0.0300), 0.65 * inn(np.abs(ch + 2) - 2.4, 4))
    # the bright line across, and below it dark windows with prisms
    d = np.maximum(np.maximum(split + 14 - u, u - 1000), 222 - v)
    win = np.maximum(d, v - 462)
    A = mix(A, lin(0.060, 0.0030, 0.0050), 0.90 * inn(np.maximum(win, u - np.interp(v, [222, 330, 400, 462], [790, 770, 760, 800])), 14))
    for y0, y1, x0, x1 in ((226, 286, 432, 640), (330, 382, 420, 650), (420, 452, 400, 520)):
        q = np.maximum(np.maximum(x0 - u, u - x1), np.maximum(y0 - v, v - y1))
        A = mix(A, lin(0.235, 0.0052, 0.0080) * ribs(17.0, 0.42), 0.75 * inn(q, 30))
    # around the corner: two fields of reflectors with a line between them
    for p, c in (([(800, 232), (984, 222), (958, 300), (868, 332), (800, 318)], 1.0), ([(905, 300), (965, 292), (900, 415), (830, 448), (800, 440), (868, 388)], 0.82)):
        A = mix(A, lin(0.340, 0.0062, 0.0115) * c * (0.90 + 0.10 * np.cos(2 * np.pi * (u + v) / 9.0))[..., None], inn(poly(p, 10), 6))
    A = mix(A, lin(0.500, 0.0200, 0.0240), 0.85 * inn(path([(404, 211), (620, 212), (860, 211), (992, 203)]) - 3.2, 4))
    # the bars of light: the upper one rises at its end, the lower one turns up around the corner
    one = path([(372, 308), (540, 309), (676, 309), (712, 302), (748, 276), (772, 246)])
    two = path([(352, 400), (560, 401), (742, 401), (812, 386), (856, 346), (880, 290), (890, 236)])
    for b, w in ((one, 15), (two, 15)):
        A = mix(A, lin(0.090, 0.0025, 0.0045), 0.85 * inn(b - w - 5, 5))
        A = mix(A, lin(0.520, 0.0130, 0.0200), inn(b - w, 4))
        A = mix(A, lin(0.640, 0.0480, 0.0480), 0.60 * inn(b - w * 0.34, 9))
    A = mix(A, lin(0.430, 0.0150, 0.0190), 0.75 * inn(path([(352, 466), (560, 468), (716, 464), (800, 446)]) - 3.0, 4))
    # ---- inner lamp: smoke above, the bright line, the reversing light, the bars, a slanting bright end
    B = np.broadcast_to(lin(0.052, 0.0036, 0.0058), u.shape + (3,)) * prism
    end = poly([(22, 236), (66, 236), (98, 330), (148, 462), (112, 470), (70, 420)], [10, 8, 20, 10, 16, 20])
    B = mix(B, lin(0.390, 0.0180, 0.0150), inn(end, 7))
    for y0, y1, x0, x1 in ((330, 380, 120, 322), (418, 452, 150, 306)):
        q = np.maximum(np.maximum(x0 - u, u - x1), np.maximum(y0 - v, v - y1))
        B = mix(B, lin(0.150, 0.0045, 0.0065) * ribs(17.0, 0.35), 0.70 * inn(q, 24))
    for p, w in (([(24, 232), (120, 226), (250, 219), (352, 210)], 8.5), ([(76, 308), (200, 308), (340, 308)], 14), ([(100, 400), (200, 400), (320, 400)], 14)):
        b = path(p)
        B = mix(B, lin(0.090, 0.0025, 0.0045), 0.85 * inn(b - w - 5, 5))
        B = mix(B, lin(0.520, 0.0130, 0.0200), inn(b - w, 4))
        B = mix(B, lin(0.640, 0.0480, 0.0480), 0.60 * inn(b - w * 0.34, 9))
    B = mix(B, lin(0.430, 0.0150, 0.0190), 0.75 * inn(path([(130, 462), (300, 464)]) - 3.0, 4))
    rv = poly([(64, 250), (244, 237), (228, 286), (86, 288)], 5)
    B = mix(B, lin(0.60, 0.60, 0.61), inn(rv, 3))
    B = mix(B, lin(0.235, 0.238, 0.240) * ribs(9.0, 0.30), inn(rv + 7, 3))
    B = mix(B, lin(0.70, 0.71, 0.72), 0.35 * inn(np.hypot((u - 150) / 2.4, v - 260) - 9, 9) * inn(rv + 8, 3))
    A = np.where((u < split)[..., None], B, A)
    # darker towards the seals
    S = np.stack([TS0 + P[:, 0] / 1024 * (TS1 - TS0), TZ1 - P[:, 1] / 512 * (TZ1 - TZ0)], 1)
    d = np.minimum(sdf(S, tailO), sdf(S, tailI)).reshape(u.shape)
    A = A * np.clip(0.30 + (-d - 0.0025) / 0.0062, 0.30, 1)[..., None]
    # ---- light: the two bars through both lamps, a glow around them
    b = np.minimum(one, two)
    inner_ = np.minimum(path([(76, 308), (200, 308), (340, 308)]), path([(100, 400), (200, 400), (320, 400)]))
    b = np.where(u < split, inner_, b) - 13
    g = 1.25 * inn(b, 6)[..., 0] + 0.30 * np.exp(-np.clip(b, 0, None) / 11.0) + 0.05 * inn(ch, 20)[..., 0] * (u > split)
    g = g * np.clip((-d - 0.0020) / 0.0040, 0, 1)
    E = np.stack([g, g * 0.010, g * 0.016], -1)
    return img(srgb(A)), img(srgb(E))
