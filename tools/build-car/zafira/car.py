# the Opel's own part of the assembly: its numbers, the lines drawn into its paint, the picture of its tail lamps
import os
from rear import *
from textures import st, img, srgb

ID = "zafira-b"
BEAM = (1.0, 0.855, 0.637)  # light of its dipped headlamps (linear): yellowish, halogen; see src/cars/cars.ts
WB = 2.703  # wheelbase
REAR = float(os.environ.get("CGF", 0.46))  # share of the wheelbase from the front axle back to the centre of mass
ZW = 0.3160  # height of the wheel centres
TF, TR = 0.7440, 0.7550  # half tracks
LOWF, LOWR = -0.010, -0.010  # measured on standing tyres, which are pressed flat by a centimetre; in the game they are round
TYRE = (0.4170, "205/55 R16", 0.1000, 0.3160, 0.0745)  # section, side wall, radius, half the tread: see wheel.py

# the gap around the door frames, from the front window's lower corner over both doors to the rear pillar (x, z)
FRAME = [(-0.608, 1.212), (-0.614, 1.236), (-0.624, 1.266), (-0.642, 1.300), (-0.670, 1.327), (-0.714, 1.354), (-0.802, 1.397), (-0.925, 1.443), (-1.050, 1.474), (-1.170, 1.498), (-1.330, 1.517), (-1.520, 1.5315), (-1.710, 1.5405), (-1.900, 1.5435), (-2.100, 1.5440), (-2.290, 1.5415), (-2.360, 1.5370), (-2.400, 1.5260), (-2.424, 1.5020), (-2.433, 1.4700)]


def side_line(p, n=90):
    "a line given as (x, z), put on the side of the body"
    p = smooth(resample(np.asarray(p, float), n), 2)
    return np.stack([p[:, 0], ys(body, p[:, 0], p[:, 1]), p[:, 1]], 1)


def gap(k, top, low):
    "a door gap: the measured line, drawn on to the windows and to the sill"
    g = L[k][np.argsort(-L[k][:, 2])][:, [0, 2]]
    a, b = g[0] - g[2], g[-1] - g[-4]
    ends = lambda p, d, z: p + d * (z - p[1]) / d[1]
    return side_line(np.concatenate([[ends(g[0], a, top)], g, [ends(g[-1], b, low)]]))


def marks(shade, Q, part, near, px):
    "panel gaps and the seam of the roof, drawn into the brightness of the paint. Q: place of every pixel, px: its size"
    onbody = part <= 3
    A = [gap("gapA", 0.972, 0.330), gap("gapB", 1.052, 0.332), gap("gapC", 1.108, 0.346)]
    frame = side_line(FRAME, 120)
    between = side_line(np.array([(-1.5245, 1.5320), (-1.5220, 1.480)]), 12)
    b = L["bonnetgap"]
    b = np.concatenate([[(0.392, 0.647, 0.868)], b, [PT["WSB"] - [0, 0.003, 0]]])
    b[:, 2] = zt(body, b[:, 0], b[:, 1])
    wing = L["gapP"][:, [0, 2]]
    wing = np.stack([np.linspace(-0.224, -0.243, 12), np.interp(np.linspace(0, 1, 12), np.linspace(0, 1, len(wing)), wing[:, 1])], 1)
    top = np.array([(-3.0666, 0.5852, 1.4956), (-3.048, 0.5736, 1.5306), (-3.034, 0.5480, 1.5520), (-2.985, 0.4950, 1.5605), (-2.9426, 0.4397, 1.5650), (-2.865, 0.3600, 1.58), (-2.812, 0.2900, 1.59), (-2.796, 0.2300, 1.59), (-2.797, 0.1200, 1.59), (-2.800, -0.02, 1.59)])
    top = M.project_on(body, smooth(resample(top, 80), 2), 3)
    d = near(*A, frame, between, b, side_line(wing, 20), top)
    line = np.clip(0.5 - (d - 0.0018) / (1.3 * px), 0, 1) * onbody
    halo = np.exp(-((d / 0.0075) ** 2)) * onbody
    # the roof's seam beside the rails, a fine shallow line
    x = np.linspace(-1.02, -2.98, 60)
    y = np.interp(-x, [1.02, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 2.98], [0.578, 0.566, 0.569, 0.578, 0.571, 0.540, 0.536, 0.536, 0.530, 0.518])
    seam = np.clip(0.5 - (near(np.stack([x, y, zt(body, x, y)], 1)) - 0.0010) / (1.4 * px), 0, 1) * onbody
    # a fine groove around the corners of the rear bumper, in line with the black strip's upper edge
    x = np.linspace(-3.085, -3.415, 40)
    z = PchipInterpolator([3.06, 3.15, 3.25, 3.34, 3.43], [0.3755, 0.389, 0.3985, 0.4025, 0.403])(-x)
    d = near(np.stack([x, ys(rb, x, z), z], 1))
    seam = np.maximum(seam, 0.7 * np.exp(-((d / 0.0026) ** 2)) * (Q[:, 0] < -3.0) * ss(-Q[:, 0], 3.08, 3.15) * (1 - ss(-Q[:, 0], 3.32, 3.415)))
    return np.clip(shade * ((1 - 0.16 * halo) * (1 - 0.90 * line) * (1 - 0.38 * seam)), 0, 1)


def tail(W=1024, H=960):
    """the tail lamp, seen at 45 degrees: red on top with a round reflector, two clear fields with louvres in the red, a clear
    strip with the reversing lamp below. All places are given on a field of 760 x 720, measured in four photographs."""
    u, v = np.meshgrid((np.arange(W) + 0.5) / W * 760, (np.arange(H) + 0.5) / H * 720)
    P = np.stack([u.ravel(), v.ravel()], 1)
    poly = lambda p, r=0.0: sdf(P, rounded(np.array(p, float), r, 6)).reshape(u.shape)
    inn = lambda d, w=1.6: np.clip(0.5 - d / w, 0, 1)[..., None]
    lin = lambda *c: np.array(c, float)
    mix = lambda a, b, t: a * (1 - t) + b * t
    wave = lambda x, p, s=1.0: np.clip(0.5 + s * np.cos(2 * np.pi * x / p), 0, 1)[..., None]
    circle = lambda x, y, r: np.hypot(u - x, v - y) - r
    prism = 0.5 + 0.5 * np.cos(2 * np.pi * u / 7.0) * np.cos(2 * np.pi * v / 7.0)
    red = lin(0.400, 0.0050, 0.0075)
    A = np.broadcast_to(red, u.shape + (3,)) * (0.90 + 0.10 * prism)[..., None]
    # ---- upper part: brighter, with reflector, bulb and louvres behind
    edge = v - np.interp(u, [0, 500, 520, 760], [201, 201, 190, 193])
    up = lin(0.640, 0.0080, 0.0230) * (0.93 + 0.07 * prism)[..., None]
    refl = poly([(146, 188), (160, 112), (204, 48), (428, 44), (474, 96), (506, 186)], 14)
    k = inn(refl, 3)
    up = up * (1 - 0.26 * k)
    up = up * (1 - 0.30 * inn(poly([(206, 94), (418, 94), (420, 160), (202, 160)], 8), 3))
    lou = inn(poly([(424, 56), (442, 58), (482, 112), (508, 184), (428, 184)], 3), 2)
    up = up * (1 - lou * (0.62 * (1 - wave(v, 11.5, 0.9)) - 0.16))
    up = up * (1 - 0.35 * inn(np.abs(poly([(424, 56), (442, 58), (482, 112), (508, 184), (428, 184)], 3)) - 1.6, 2))
    up = up * (1 + 0.30 * inn(poly([(262, 52), (404, 52), (404, 84), (262, 84)], 6), 4) * wave(u, 9, 0.8))
    up = up * (1 - 0.45 * inn(circle(252, 72, 13), 6)) * (1 - 0.34 * inn(circle(188, 164, 15), 9))
    up = up * (1 - 0.72 * inn(circle(381, 126, 20), 3)) * (1 + 0.5 * inn(np.abs(circle(381, 126, 23)) - 1.5, 2))
    up = up * (1 - 0.30 * inn(np.abs(refl) - 1.4, 2))
    up = up * (1 + 0.40 * inn(poly([(520, 40), (600, 100), (628, 176), (532, 176)], 20), 60))
    A = mix(A, up, inn(edge))
    A = A * (1 - 0.45 * inn(np.abs(edge) - 1.4, 2) * (u > 505)[..., None])

    # ---- the two clear fields
    def field(d, inside, silver=3.6):
        f = mix(A, inside, inn(d))
        rim = mix(lin(0.62, 0.60, 0.61), lin(0.95, 0.94, 0.94), (0.5 + 0.5 * np.sin(u / 47 + v / 31))[..., None])
        return mix(f, rim, inn(np.abs(d + silver * 0.6) - silver * 0.62))

    def louvres(x0, y0, period, right):
        "horizontal fins: bright upper sides, dark gaps"
        q = ((v - y0) / period) % 1.0
        b = np.clip(np.minimum(q, 0.52 - q) / 0.09, 0, 1)[..., None]
        c = lin(0.045, 0.043, 0.047) + b * (lin(0.80, 0.80, 0.79) * (0.72 + 0.28 * np.sin((u - x0) / 23.0))[..., None])
        return c + inn(right, 12) * lin(0.42, 0.41, 0.41)

    d1 = poly([(150, 214), (492, 219), (545, 250), (588, 369), (111, 362)], [16, 30, 30, 9, 14])
    g = mix(lin(0.100, 0.070, 0.082), lin(0.235, 0.215, 0.225), np.clip((u - 120) / 300, 0, 1)[..., None]) * (0.75 + 0.5 * prism)[..., None]
    g = mix(g, lin(0.46, 0.44, 0.46), 0.85 * inn(poly([(118, 356), (128, 304), (196, 304), (236, 330), (150, 356)], 5), 10))
    g = mix(g, lin(0.150, 0.012, 0.020), 0.75 * inn(poly([(142, 232), (188, 232), (186, 290), (134, 290)], 8), 8))
    g = mix(g, lin(0.75, 0.74, 0.75), 0.9 * inn(poly([(262, 232), (332, 232), (326, 249), (268, 249)], 3), 3) * wave(u, 12, 1.2))
    g = mix(g, lin(0.62, 0.61, 0.62), 0.8 * inn(poly([(346, 232), (420, 232), (420, 250), (352, 250)], 3), 3) * wave(u - v * 0.5, 10, 1.0))
    g = mix(g, lin(0.60, 0.58, 0.60), 0.8 * inn(poly([(246, 326), (404, 326), (404, 357), (258, 357)], 3), 3) * wave(u + (v - 340) ** 2 / 30, 15, 1.1))
    red1 = lin(0.235, 0.0100, 0.0190) * (0.80 + 0.20 * wave(u, 11, 0.5)) * (1 + 0.35 * np.clip((u - 230) / 180, 0, 1))[..., None]
    g = mix(g, red1, inn(poly([(230, 262), (412, 257), (414, 312), (232, 320)], 4), 3))
    g = mix(g, lin(0.120, 0.115, 0.125), 0.8 * inn(poly([(414, 224), (437, 224), (440, 364), (414, 364)], 2), 3))
    g = mix(g, louvres(437, 231, 14.6, poly([(552, 262), (590, 262), (600, 369), (572, 369)], 4)), inn(437 - u, 2))
    A = field(d1, g)
    d2 = poly([(112, 379), (599, 391), (634, 523), (622, 543), (103, 531), (86, 508)], [10, 10, 8, 10, 14, 10])
    g = mix(lin(0.150, 0.0095, 0.0170), lin(0.250, 0.0110, 0.0190), (0.5 + 0.5 * np.sin(u / 29) * np.sin(v / 17 + 1))[..., None]) * (0.70 + 0.6 * prism)[..., None]
    g = mix(g, lin(0.300, 0.255, 0.270), 0.65 * inn(poly([(84, 540), (92, 470), (132, 496), (170, 540)], 6), 14))
    g = mix(g, lin(0.700, 0.120, 0.120), 0.75 * inn(poly([(256, 396), (406, 398), (404, 416), (262, 414)], 4), 6) * wave(u + v, 31, 0.9))
    g = mix(g, lin(0.360, 0.0160, 0.0240), 0.8 * inn(poly([(236, 428), (350, 426), (350, 496), (228, 494)], 5), 5))
    g = mix(g, lin(0.560, 0.200, 0.210), 0.7 * inn(poly([(180, 506), (398, 510), (398, 526), (172, 522)], 4), 5) * wave(u, 23, 0.8))
    g = mix(g, lin(0.022, 0.0030, 0.0045), inn(circle(375, 445, 25), 5))
    g = mix(g, lin(0.022, 0.0040, 0.0055), 0.8 * inn(circle(166, 478, 19), 9))
    g = mix(g, lin(0.350, 0.335, 0.350), 0.9 * inn(poly([(411, 384), (442, 384), (444, 536), (416, 536)], 2), 4) * (0.55 + 0.45 * wave(v, 46, 0.6)))
    g = mix(g, louvres(442, 402, 14.1, poly([(588, 400), (612, 400), (640, 540), (604, 540)], 4)), inn(442 - u, 2))
    A = field(d2, g)
    # ---- the clear strip at the bottom
    line = np.interp(u, [0, 40, 740, 760], [584, 585, 606, 607]) - v
    f = np.broadcast_to(lin(0.360, 0.352, 0.360), u.shape + (3,)) * (0.92 + 0.08 * np.cos(u / 60))[..., None]
    f = mix(f, lin(0.80, 0.79, 0.79), inn(np.abs(line + 13) - 7, 6))
    f = mix(f, lin(0.09, 0.088, 0.092), 0.85 * inn(np.abs(line + 25) - 2.0, 3))
    rev = poly([(47, 616), (416, 619), (412, 681), (49, 680)], 3)
    dark = np.broadcast_to(lin(0.0100, 0.0100, 0.0110), u.shape + (3,)) + 0.012 * (0.5 + 0.5 * np.cos(2 * np.pi * u / 6))[..., None]
    dia = np.clip(0.5 + 1.1 * np.cos(2 * np.pi * (u + 0.9 * v) / 21) * np.cos(2 * np.pi * (u - 1.5 * v) / 21), 0, 1)[..., None]
    dark = mix(dark, lin(0.44, 0.43, 0.44), 0.85 * inn(poly([(62, 682), (112, 628), (262, 622), (150, 682)], 3), 14) * dia)
    f = mix(f, dark, inn(rev))
    out = poly([(416, 622), (727, 630), (733, 688), (412, 681)], 3)
    fins = mix(lin(0.085, 0.084, 0.088), lin(0.66, 0.65, 0.65), wave(v - (u - 416) * 0.024, 10.4, 0.8))
    fins = mix(fins, lin(0.82, 0.81, 0.81), 0.85 * inn(np.abs(u - 638) - 5.5, 4))
    f = mix(f, fins, inn(out))
    A = mix(A, f, inn(line))
    # darker towards the seal
    d = sdf(np.stack([TS0 + P[:, 0] / 760 * (TS1 - TS0), TZ1 - P[:, 1] / 720 * (TZ1 - TZ0)], 1), tailO).reshape(u.shape)
    A = A * np.clip(0.40 + (-d) / 0.0085, 0.40, 1)[..., None]
    # ---- light: the upper part around its bulb, a little of it in the lower field; the third brake light takes its light from here
    g = 0.46 + 0.95 * np.exp(-((circle(381, 126, 0) / 150) ** 2)) + 0.35 * np.exp(-((circle(250, 110, 0) / 90) ** 2))
    g = g * (0.80 + 0.20 * prism) * inn(edge + 3)[..., 0] * (1 - 0.25 * k[..., 0] * inn(np.abs(refl) - 2, 3)[..., 0])
    g = g + inn(d2 + 8)[..., 0] * (u < 408) * 0.62 * np.exp(-((circle(290, 460, 0) / 110) ** 2)) * (0.75 + 0.25 * prism)
    E = np.stack([g, g * 0.010, g * 0.016], -1)
    return img(srgb(A)), img(srgb(E))
