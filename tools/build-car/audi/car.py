# the Audi's own part of the assembly: its numbers, the lines drawn into its paint, the picture of its tail lamps
import os
from rear import *
from textures import st, img, srgb

ID = "osprey-95"
BEAM = (0.80, 0.91, 1.0)  # light of its dipped headlamps (linear): bluish white, xenon; see src/cars/cars.ts
WB = 2.617  # wheelbase
REAR = float(os.environ.get("CGF", 0.46))  # share of the wheelbase from the front axle back to the centre of mass
ZW = 0.3160  # height of the wheel centres
TF, TR = 0.7370, 0.7310  # half tracks
LOWF, LOWR = 0.042, 0.030  # how much the body sits lower than on the standard car, front and rear
TYRE = (0.40, "225/40 R18")


def onsurf(l):
    l = smooth(resample(l, 90), 2)
    return M.project_on(body, l * [1, 1, 1], 3)


def marks(shade, Q, part, near, px):
    "panel gaps, creases and door handle bowls, drawn into the brightness of the paint. Q: place of every pixel, px: its size"
    onbody = part == 0
    yl = lambda y, z: np.stack([xb(U, y, z), y, z], 1)
    bg = L["bootgap"]
    bg = bg[bg[:, 1] >= -0.02]
    bg = np.concatenate(
        [[[rsC[1][0] + 0.004, rsC[1][1] - 0.004, bg[0, 2] + 0.004]], bg[bg[:, 0] < rsC[1][0] - 0.06]]
    )  # starts at the corner of the rear screen
    d = near(onsurf(L["gapA"]), onsurf(L["gapB"]), onsurf(L["gapC"]), onsurf(L["bonnetgap"]), onsurf(bg))
    line = np.clip(0.5 - (d - 0.0017) / (1.3 * px), 0, 1) * onbody
    halo = np.exp(-((d / 0.0075) ** 2)) * onbody
    yy = np.linspace(0, 0.530, 40)
    cr = [yl(yy, 0.8895 - 0.0 * yy)]
    yy2 = np.linspace(0, 0.478, 40)
    cr.append(yl(yy2, 0.6845 + 0 * yy2))
    keep = (np.abs(Q[:, 1]) > 0.322) | (Q[:, 2] < 0.70)
    crease_ = np.clip(0.5 - (near(*cr) - 0.0010) / (1.5 * px), 0, 1) * onbody * keep * (Q[:, 0] < -3.3)
    # seam under the tail lamp, bowls under the door handles
    ds = near(yl(np.full(12, 0.700), np.linspace(0.682, 0.628, 12)))
    seam = np.clip(0.5 - (ds - 0.0009) / (1.4 * px), 0, 1) * onbody * (Q[:, 0] < -3)
    bowl = np.zeros(len(Q))
    rimb = np.zeros(len(Q))
    for x0, z0 in ((-1.392, 0.8045), (-2.262, 0.8305)):
        u = (Q[:, 0] - x0) / 0.050
        w = (Q[:, 2] - z0) / 0.0265
        r = (np.abs(u) ** 2.6 + np.abs(np.minimum(w, 0.4)) ** 2.6) ** (1 / 2.6)
        ins = np.clip((1 - r) / 0.10, 0, 1) * onbody * (np.abs(Q[:, 1]) > 0.7) * (w < 1.1)
        bowl = np.maximum(bowl, ins * (0.30 + 0.42 * np.clip(w + 0.45, 0, 1)))
        rimb = np.maximum(rimb, np.exp(-(((r - 1.02) / 0.055) ** 2)) * (w < -0.15) * onbody * (np.abs(Q[:, 1]) > 0.7))
    shade = shade * ((1 - 0.16 * halo) * (1 - 0.90 * line) * (1 - 0.42 * crease_) * (1 - 0.55 * seam) * (1 - bowl))
    return np.clip(shade + 0.05 * rimb, 0, 1)


def tail(W=1024, H=512):
    # tail lamp as seen at 45 degrees: amber strip on top, red below, clear field at the inner bottom
    S0, S1, Z0, Z1, outline = TS0, TS1, TZ0, TZ1, tailO
    s = S0 + (np.arange(W) + 0.5) / W * (S1 - S0)
    z = Z1 - (np.arange(H) + 0.5) / H * (Z1 - Z0)
    S, Z = np.meshgrid(s, z)
    d = sdf(np.stack([S.ravel(), Z.ravel()], 1), outline).reshape(S.shape)
    px = (S1 - S0) / W
    D = 1 / np.sqrt(2)
    cv = lambda p: (p[1] + p[0]) * D
    # measured corners (x,y,z) of the fields
    wf = [(-3.391, 0.669), (-3.437, 0.588), (-3.444, 0.582), (-3.402, 0.664)]
    wz = [0.7535, 0.7535, 0.6985, 0.6985]
    white = rounded([(cv(p), q) for p, q in zip(wf, wz)], 0.004, 4)
    amb = 0.8225
    col = lambda zz: np.interp(
        zz,
        [0.695, 0.756, 0.822, 0.88],
        [(-3.398 + 0.667) * D, (-3.384 + 0.676) * D, (-3.339 + 0.688) * D, (-3.327 + 0.685) * D],
    )
    dw = sdf(np.stack([S.ravel(), Z.ravel()], 1), white).reshape(S.shape)
    A = np.zeros((H, W, 3))
    E = np.zeros((H, W, 3))
    lin = lambda *c: np.array(c, float)
    prism = 0.5 + 0.5 * np.cos(2 * np.pi * S / 0.0046)
    pr2 = 0.5 + 0.5 * np.cos(2 * np.pi * Z / 0.0046)
    inner = st(col(Z) - S, px)  # 1 = inner column (towards the plate)
    red = lin(0.42, 0.008, 0.012) * (0.72 + 0.28 * prism * pr2)[..., None] * (1 - 0.28 * inner[..., None])
    # two round reflectors shine through the outer column
    for cs, cz, R in (((-3.293 + 0.705) * D, 0.757, 0.043),):
        r = np.hypot(S - cs, Z - cz) / R
        red = red * (1 + 0.55 * np.exp(-((r / 0.75) ** 4))[..., None] * (0.6 + 0.4 * np.cos(9 * r)[..., None]))
    a = st(amb - Z, px)[..., None]
    am = lin(0.60, 0.135, 0.012) * (0.75 + 0.25 * prism)[..., None] * (1 + 0.35 * inner[..., None])
    A = red * (1 - a) + am * a
    w = st(dw, px)[..., None]
    wh = lin(0.56, 0.55, 0.55) * (0.62 + 0.38 * pr2)[..., None]
    A = A * (1 - w) + wh * w
    ln = (
        np.exp(-(((Z - amb) / 0.0011) ** 2))
        + np.exp(-((dw / 0.0011) ** 2))
        + 0.8 * np.exp(-(((S - col(Z)) / 0.0009) ** 2)) * (dw > 0)
    )
    A *= (1 - 0.72 * np.clip(ln, 0, 1))[..., None]
    A *= np.clip(0.45 + (-d) / 0.012, 0.45, 1)[..., None]
    g = np.zeros_like(S)
    r = np.hypot((S - (-3.300 + 0.700) * D) / 0.050, (Z - 0.757) / 0.050)
    g += np.exp(-(r**2) * 0.9) * 0.9 + 0.28
    g *= 0.75 + 0.25 * prism * pr2
    g *= st(Z - amb + 0.002, px) * (1 - st(dw - 0.002, px))
    E[..., 0] = g
    E[..., 1] = g * 0.010
    E[..., 2] = g * 0.014
    return img(srgb(A)), img(srgb(E))
