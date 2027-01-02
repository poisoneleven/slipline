# the wheels in their own frame: x forward, y outwards, z up, origin at the hub. In front 255/35 R19, behind 275/35 R19, both on
# the M rim with five pairs of slim spokes. Its lines were measured in photographs that were straightened to a view from the side:
# the outer half of every spoke is one wide face, halfway in it steps down to a shoulder; the hub lies more than six centimetres deep
import sys, pickle
from turned import *

SIZES = dict(
    # height of the centre (the loaded radius), half the tread, rim's outer edge, tyre's widest point
    F=dict(R=0.3275, tread=0.1085, lip=0.1225, wide=0.1305),
    R=dict(R=0.3330, tread=0.1185, lip=0.1335, wide=0.1415),
)
RIM = 0.2588  # radius of the rim's edge
HUB = 0.0640  # so much deeper lies the hub's face
S = np.radians(72)

_r = np.array([0.0580, 0.0700, 0.0850, 0.1000, 0.1150, 0.1270, 0.1390, 0.1500, 0.1700, 0.1900, 0.2100, 0.2240, 0.2350, 0.2420, 0.2475])
_in = np.array([0.0070, 0.0098, 0.0132, 0.0157, 0.0174, 0.0184, 0.0191, 0.0195, 0.0199, 0.0200, 0.0198, 0.0192, 0.0178, 0.0155, 0.0110])
_out = np.array([0.0215, 0.0240, 0.0272, 0.0300, 0.0324, 0.0340, 0.0372, 0.0386, 0.0406, 0.0424, 0.0444, 0.0468, 0.0504, 0.0550, 0.0630])
_mid = np.array([0.0140, 0.0172, 0.0212, 0.0240, 0.0260, 0.0272, 0.0330, 0.0350, 0.0372, 0.0392, 0.0412, 0.0436, 0.0472, 0.0518, 0.0598])
_low = np.array([0.0060, 0.0085, 0.0100, 0.0102, 0.0100, 0.0094, 0.0008, 0, 0, 0, 0, 0, 0, 0, 0])  # the shoulder's depth


def level(r, lip):
    "height of the spokes' faces: from the deep hub up to the rim's edge"
    return lip - 0.0022 - HUB * np.clip(1 - (r - 0.060) / 0.1875, 0, 1.02) ** 1.22


def spoke(K, a, s, lip):
    "one spoke of the pair around the angle a, s = 1 or -1"
    h = level(_r, lip)
    sec = [
        (_in, h - 0.030),
        (_in, h - 0.0020),
        (_in + 0.0016, h),
        (_mid - 0.0010, h),
        (_mid + 0.0008, h - _low - 0.0002),
        (_out - 0.0018, h - _low - 0.0004),
        (_out, h - _low - 0.0026),
        (_out + 0.0020, h - 0.036),
    ]
    G = np.stack([np.stack([w * s, y, _r], 1) for w, y in sec], 1)
    m = len(sec)
    p = turned_by(G.reshape(-1, 3)[:, [0, 2]], a)
    V = np.stack([p[:, 0], G.reshape(-1, 3)[:, 1], p[:, 1]], 1)
    T = grid(len(_r), m)
    c = np.repeat(np.stack([(_in + _out) / 2 * s, h - 0.022, _r], 1), m, 0)
    q = turned_by(c[:, [0, 2]], a)
    c = np.stack([q[:, 0], c[:, 1], q[:, 1]], 1)
    K.add("DarkRim", V, facing(V, T, V[T].mean(1) - c[T].mean(1)), angle=32)


def build(K, size):
    lip, R, wide, tread = size["lip"], size["R"], size["wide"], size["tread"]
    k = (R - 0.2522) / (0.3186 - 0.2395)
    rr = lambda r: 0.2522 + (r - 0.2395) * k
    wall = [(rr(r), -(wide - y)) for r, y in ((0.2395, 0.0125), (0.2470, 0.0078), (0.2590, 0.0016), (0.2770, 0.0), (0.2960, 0.0046), (0.3085, 0.0122), (0.3136, wide - tread - 0.0045))]
    crown = lambda y: R - 0.16 * y * y
    sec = tyre(K, wall, crown, tread, [(g, 0.0058, 0.0046, 0.0066) for g in (-0.58 * tread, -0.20 * tread, 0.20 * tread, 0.58 * tread)], 40)
    # ---- rim: edge, the narrow ring that carries the spokes, the well behind them
    turnpart(K, "DarkRim", [(0.2545, lip - 0.0130), (RIM, lip - 0.0110), (RIM, lip - 0.0030), (RIM - 0.0022, lip - 0.0002), (0.2520, lip), (0.2478, lip - 0.0016), (0.2464, lip - 0.0042)], 60, 35)
    turnpart(K, "DarkRim", [(0.2464, lip - 0.0042), (0.2412, lip - 0.0260), (0.2330, lip - 0.0600), (0.2285, -0.0150), (0.2330, -0.0800), (0.2540, -lip + 0.004)], 40, 40)
    for i in range(5):
        for s in (1, -1):
            spoke(K, i * S, s, lip)
    # ---- hub: a flat star whose tips run into the pairs of spokes
    y = float(level(np.array([0.060]), lip)[0])
    n = 50
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    d = np.abs((a + S / 2) % S - S / 2)
    o = 0.0720 + 0.0150 * np.interp(np.degrees(d), [10, 15, 20, 25, 30], [1, 0.84, 0.5, 0.16, 0])
    ring = lambda r, h: np.stack([r * np.sin(a), 0 * a + h, r * np.cos(a)], 1)
    V = np.concatenate([ring(o - 0.006, y - 0.034), ring(o, y - 0.0075), ring(o - 0.0022, y - 0.0046), ring(0 * a + 0.0420, y - 0.0016), ring(0 * a + 0.0350, y - 0.0010)])
    T = grid(5, n, False, True)
    K.add("DarkRim", V, facing(V, T, unit(V[T].mean(1) * [1, 0, 1]) + [0, 0.9, 0]), angle=38)
    for i in range(5):  # bolts between the spokes of every pair
        c = turned_by(np.array([[0, 0.0600]]), i * S)[0]
        V = lift(circle(0.0148, 14, c), y - 0.0020)
        K.add("Under", V, outward(V, np.array([(0, j, j + 1) for j in range(1, 13)])))
        turnpart(K, "Disc", [(0.0108, y - 0.0040), (0.0100, y + 0.0018), (0.0078, y + 0.0030), (0, y + 0.0032)], 6, 25, at=c)
    # ---- cap with the maker's sign
    signs = roundel(lambda u, v, d: np.stack([-u, 0 * u + y + 0.0042 + d, v], 1), 0.0335, 24) if BADGES else []
    turnpart(K, "GlossBlack", [(0.0350, y - 0.002), (0.0346, y + 0.0034), (0.0335, y + 0.0042), (0, y + 0.0042)] if not signs else [(0.0350, y - 0.002), (0.0346, y + 0.0034), (0.0320, y + 0.0042)], 24, 40)
    for mat, V, T in signs:
        K.add(mat, V, T, angle=40)
    P, T = patch(circle(0.2270, 20), 0.5)  # seen from the inside only: keeps the view into the rim dark
    V = lift(P, np.full(len(P), 0.0380))
    K.add("Under", V, outward(V, T, -1))
    return sec


def brake(K, front=True):
    "a large drilled disc around a dark bell"
    R, y = (0.1900, 0.0180) if front else (0.1850, 0.0180)
    turnpart(K, "Disc", [(R, y - 0.0300), (R, y), (0.1160, y), (0.1130, y - 0.0040)], 40, 35)
    turnpart(K, "GlossBlack", [(0.1130, y - 0.0040), (0.1050, y - 0.0030), (0.1020, y + 0.0200), (0.0330, y + 0.0240)], 28, 35)
    turnpart(K, "Disc", [(R, y - 0.0300), (0.1100, y - 0.0300), (0.0300, y - 0.0360)], 32, 35, inner=True)
    L = []
    for i in range(14):  # the holes lie on slanting lines
        for j, r in enumerate((0.130, 0.147, 0.164, 0.179)):
            f = 2 * np.pi * i / 14 + 0.085 * j
            c = circle(0.0036, 5, (r * np.sin(f), r * np.cos(f)))
            L.append(lift(c, y + 0.0003))
    V = np.concatenate(L)
    T = np.concatenate([np.array([(0, 1, 2), (0, 2, 3), (0, 3, 4)]) + 5 * i for i in range(len(L))])
    K.add("Under", V, outward(V, T))


def caliper(K, front=True):
    "fixed calipers, painted blue: in front behind the axle with four pistons, at the back before it, smaller"
    R = 0.1900 if front else 0.1850
    ce, w = np.radians(-88 if front else 88), np.radians(33 if front else 25)
    y0, y1 = -0.050, 0.0500 if front else 0.0460
    ri, ro = R - 0.072, R + 0.0170
    sec = rounded([(ri, y0), (ro, y0), (ro, y1 - 0.007), (ri + 0.016, y1), (ri, y1 - 0.004)], [0.006, 0.012, 0.014, 0.010, 0.006], 2)
    st = [(-w, 0.80), (-w + 0.045, 0.95), (-w * 0.52, 1.0), (-w * 0.44, 1.05), (-w * 0.08, 1.05), (0, 0.98), (w * 0.08, 1.05), (w * 0.44, 1.05), (w * 0.52, 1.0), (w - 0.045, 0.95), (w, 0.80)]
    c0 = np.array([(ri + ro) / 2, (y0 + y1) / 2])
    G = np.stack([polar(c0[0] + (sec[:, 0] - c0[0]) * min(k, 1.0), 0 * sec[:, 0] + ce + an, c0[1] + (sec[:, 1] - c0[1]) * k) for an, k in st], 0)
    m = len(sec)
    V = G.reshape(-1, 3)
    T = grid(len(st), m, False, True)
    T = facing(V, T, V[T].mean(1) - G.mean(1)[np.minimum(T.min(1) // m, len(st) - 1)])
    f = fill(sec) if np.cross(np.r_[sec[1] - sec[0], 0], np.r_[sec[2] - sec[1], 0])[2] > 0 else fill(sec[::-1])
    for e, k in ((0, 1), (len(st) - 1, len(st) - 2)):
        q = f + e * m
        T = np.concatenate([T, facing(V, q, np.broadcast_to(G[e].mean(0) - G[k].mean(0), (len(q), 3)))])
    K.add("CaliperBlue", V, T, angle=32)


if __name__ == "__main__":
    out = {}
    for nm, fr in (("F", True), ("R", False)):
        s = Kit()
        print("section of the tyre %.4f m" % build(s, SIZES[nm]))
        d, c = Kit(), Kit()
        brake(d, fr)
        caliper(c, fr)
        out.update({"spin" + nm: s, "disc" + nm: d, "cal" + nm: c})
    for k, v in out.items():
        print(k, v.count(), sum(v.count().values()))
    pickle.dump(out, open("k_wheel.pkl", "wb"))
