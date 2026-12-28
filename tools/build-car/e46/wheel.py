# one wheel in its own frame: x forward, y outwards, z up, origin at the hub. 225/40 R18 on the M rim "style 135": ten spokes,
# each with a groove down its middle, every second one in line with a bolt. Its lines were measured in two photographs that
# were straightened and averaged over the ten repeats of the pattern.
import sys, pickle
from turned import *

# section (radius, y): bead, bulged side wall, shoulder
WALL = [(0.2395, -0.1040), (0.2470, -0.1085), (0.2590, -0.1148), (0.2770, -0.1164), (0.2960, -0.1118), (0.3085, -0.1040), (0.3136, -0.0965)]
CROWN = lambda y: 0.3186 - 0.21 * y * y
TREAD = 0.0915
GROOVES = [(g, 0.0056, 0.0044, 0.0066) for g in (-0.0430, 0.0, 0.0430)]

LIP = 0.1085  # y of the rim's outer edge
HUB = 0.0285  # the hub lies this much deeper
S = np.radians(36)
HALF = S / 2


def level(P):
    "height of the face: the spokes rise from the hub to the edge; both ribs of a spoke fall a little to the outside"
    r, a = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 0], P[:, 1])
    d = r * np.abs(np.sin((a + HALF) % S - HALF))  # away from the middle of the nearest spoke
    t = np.clip((r - 0.078) / 0.155, 0, 1)
    k = np.clip((r - 0.085) / 0.02, 0, 1) * np.clip((0.236 - r) / 0.02, 0, 1)
    return LIP - 0.0015 - HUB * (1 - t) ** 1.10 - 0.0016 * k * np.clip((d - 0.0085) / 0.008, 0, 1.6) ** 2


def outline(first, along, corner, rim):
    "half an opening around the line that points up, its spokes 18 degrees to both sides: points on that line, then (place along the spoke, distance from its middle), (radius, distance) at the corner, radius of the outer edge"
    s, c = np.sin(HALF), np.cos(HALF)
    p = [np.array(q) for q in first] + [np.array([r * s - w * c, r * c + w * s]) for r, w in along]
    for r, w in corner:
        f = HALF - np.arcsin(w / r)
        p.append(r * np.array([np.sin(f), np.cos(f)]))
    f = 0.48 * np.arctan2(*p[-1])
    p.append(rim * np.array([np.sin(f), np.cos(f)]))
    p = np.array(p)
    return np.concatenate([p, [(0, rim)], (p * [-1, 1])[:0:-1]])


TOP = outline([(0, 0.0862), (0.0034, 0.0885)], [(0.1010, 0.0193), (0.1160, 0.0170), (0.1400, 0.0155), (0.1700, 0.0154), (0.1950, 0.0173), (0.2160, 0.0214)], [(0.2312, 0.0288), (0.2347, 0.0340), (0.2360, 0.0405)], 0.2360)
LOW = outline([(0, 0.1165), (0.0074, 0.1182)], [(0.1230, 0.0247), (0.1310, 0.0228), (0.1470, 0.0218), (0.1730, 0.0218), (0.1930, 0.0231), (0.2085, 0.0263)], [(0.2180, 0.0322), (0.2215, 0.0370), (0.2230, 0.0425)], 0.2230)


def slot(r0, r1, w0, w1, e0, e1):
    "the groove along a spoke that points up: from r0 to r1, half as wide as w0 and w1, its ends rounded over e0 and e1"
    q = [(w0 * np.sin(a), r0 + e0 * (1 - np.cos(a))) for a in np.radians([0, 45, 90])] + [(0.5 * (w0 + w1), 0.5 * (r0 + r1))]
    q += [(w1 * np.cos(a), r1 - e1 * (1 - np.sin(a))) for a in np.radians([0, 50])] + [(0, r1)]
    q = np.array(q)
    return np.concatenate([q, (q * [-1, 1])[-2:0:-1]])


def build(K):
    sec = tyre(K, WALL, CROWN, TREAD, GROOVES, 40)
    L, holes = [], []

    def ring(rows, a, at, up):  # the wall of a hole; at: a point inside
        V, T = bands(rows)
        c = turned_by(np.array([at]), a)[0]
        m = V[T].mean(1)
        L.append((V, facing(V, T, unit((np.array([c[0], 0, c[1]]) - m) * [1, 0, 1]) + [0, up, 0])))

    G0, G1 = slot(0.0985, 0.2290, 0.0076, 0.0066, 0.0075, 0.0060), slot(0.1040, 0.2215, 0.0046, 0.0042, 0.0045, 0.0045)
    for i in range(10):
        # ---- opening: rounded edge, sloping flank, wall
        a = (i + 0.5) * S
        g, w0, w1 = turned_by(grown_(TOP, 0.0017), a), turned_by(TOP, a), turned_by(LOW, a)
        ring([lift(g, level(g)), lift(w0, level(w0) - 0.0016), lift(w1, level(w0) - 0.0210), lift(w1, LIP - 0.0480)], a, (0, 0.170), 0.5)
        holes.append((g, turned_by(np.array([[0, 0.170]]), a)[0]))
        # ---- groove, its floor lies in the dark
        a = i * S
        g, w0, w1 = turned_by(grown_(G0, 0.0011), a), turned_by(G0, a), turned_by(G1, a)
        ring([lift(g, level(g)), lift(w0, level(w0) - 0.0011), lift(w1, level(w1) - 0.0105)], a, (0, 0.165), 0.5)
        holes.append((g, turned_by(np.array([[0, 0.165]]), a)[0]))
        T = fill(w1) if np.cross(np.r_[w1[1] - w1[0], 0], np.r_[w1[2] - w1[1], 0])[2] > 0 else fill(w1[::-1])
        V = lift(w1, level(w1) - 0.0105)
        K.add("Trim", V, outward(V, T))
        if i % 2:  # small bores between the bolts
            c = turned_by(np.array([[0, 0.0600]]), a)[0]
            p = circle(0.0036, 6, c)
            V = lift(p, level(p) + 0.0002)
            K.add("Under", V, outward(V, np.array([(0, k, k + 1) for k in range(1, 5)])))
            continue
        # ---- bolt
        c = turned_by(np.array([[0, 0.0600]]), a)[0]
        q = [circle(r, 14, c) for r in (0.0163, 0.0151, 0.0146)]
        y = float(level(c[None])[0])
        ring([lift(q[0], y), lift(q[1], y - 0.0012), lift(q[2], y - 0.0190)], a, (0, 0.0600), 0.5)
        holes.append((q[0], c))
        V = lift(q[2], y - 0.0190)
        K.add("Under", V, outward(V, np.array([(0, k, k + 1) for k in range(1, 13)])))
        turnpart(K, "Disc", [(0.0100, y - 0.0190), (0.0088, y - 0.0140), (0.0084, y - 0.0055), (0, y - 0.0042)], 6, 25, at=c)
    # ---- face and outer edge
    out, cap = circle(0.2395, 60), circle(0.0348, 24)
    P, T = patch(out, 0.060, holes=holes + [(cap, (0, 0))])
    V = lift(P, level(P))
    L.append((V, outward(V, T)))
    V, T = bands([lift(out, level(out))] + [lift(circle(r, 60), LIP + y) for r, y in ((0.2445, 0.0000), (0.2466, -0.0024), (0.2466, -0.0100))])
    L.append((V, facing(V, T, unit(V[T].mean(1) * [1, 0, 1]) + [0, 0.6, 0])))
    V, T = weld(L)
    K.add("Rim", V, T, angle=38)
    # ---- the rim behind the spokes
    turnpart(K, "Rim", [(0.2300, LIP - 0.0350), (0.2165, LIP - 0.0600), (0.2140, -0.0400), (0.2180, -0.0720), (0.2400, -0.1060)], 40, 40, inner=True)
    P, T = patch(circle(0.2150, 20), 0.5)  # seen from the inside only: keeps the view into the rim dark
    V = lift(P, np.full(len(P), 0.0400))
    K.add("Under", V, outward(V, T, -1))
    # ---- cap with the maker's sign
    y = LIP - 0.0015 - HUB
    signs = roundel(lambda u, v, d: np.stack([-u, 0 * u + y + 0.0020 + d, v], 1), 0.0335, 24) if BADGES else []
    turnpart(K, "GlossBlack", [(0.0348, y), (0.0344, y + 0.0014), (0.0335, y + 0.0020), (0, y + 0.0020)] if not signs else [(0.0348, y), (0.0344, y + 0.0014), (0.0320, y + 0.0020)], 24, 40)
    for mat, V, T in signs:
        K.add(mat, V, T, angle=40)
    return sec


def grown_(p, d):
    "the outline moved outwards by d, point by point"
    q = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    n = unit(np.stack([q[:, 1], -q[:, 0]], 1))
    n = n if (n * (p - p.mean(0))).sum() > 0 else -n
    return p + n * d


def brake(K, front=True):
    R = 0.1625 if front else 0.1600
    y = 0.0150
    turnpart(K, "Disc", [(R, y - 0.0220), (R, y), (0.0980, y), (0.0950, y - 0.0030), (0.0860, y - 0.0030), (0.0860, y + 0.0260), (0.0330, y + 0.0280)], 32, 35)
    turnpart(K, "Disc", [(R, y - 0.0220), (0.0880, y - 0.0220), (0.0300, y - 0.0300)], 24, 35, inner=True)


def caliper(K, front=True):
    "a sliding caliper behind the axle: the bridge over the disc and the pad's holder"
    R = 0.1625 if front else 0.1600
    ce, w = np.radians(-90 if front else -84), np.radians(29 if front else 23)
    y0, y1 = -0.052, 0.0370
    ri, ro = R - 0.060, R + 0.0150
    sec = rounded([(ri, y0), (ro, y0), (ro, y1 - 0.004), (ri, y1)], [0.006, 0.012, 0.014, 0.010], 2)
    st = [(-w, 0.82), (-w + 0.05, 0.97)] + [(q, 1.0) for q in np.linspace(-w * 0.55, w * 0.55, 4)] + [(w - 0.05, 0.97), (w, 0.82)]
    c0 = np.array([(ri + ro) / 2, (y0 + y1) / 2])
    G = np.stack([polar(c0[0] + (sec[:, 0] - c0[0]) * k, 0 * sec[:, 0] + ce + an, c0[1] + (sec[:, 1] - c0[1]) * k) for an, k in st], 0)
    m = len(sec)
    V = G.reshape(-1, 3)
    T = grid(len(st), m, False, True)
    T = facing(V, T, V[T].mean(1) - G.mean(1)[np.minimum(T.min(1) // m, len(st) - 1)])
    f = fill(sec) if np.cross(np.r_[sec[1] - sec[0], 0], np.r_[sec[2] - sec[1], 0])[2] > 0 else fill(sec[::-1])
    for e, k in ((0, 1), (len(st) - 1, len(st) - 2)):
        q = f + e * m
        T = np.concatenate([T, facing(V, q, np.broadcast_to(G[e].mean(0) - G[k].mean(0), (len(q), 3)))])
    K.add("Alu", V, T, angle=32)


if __name__ == "__main__":
    out = {}
    for nm, fr in (("F", True), ("R", False)):
        if fr:
            s = Kit()
            print("section of the tyre %.4f m, side wall %.4f" % (build(s), np.linalg.norm(np.diff(WALL, axis=0), axis=1).sum()))
            out["spin"] = s
        d = Kit()
        brake(d, fr)
        c = Kit()
        caliper(c, fr)
        out["disc" + nm] = d
        out["cal" + nm] = c
    for k, v in out.items():
        print(k, v.count(), sum(v.count().values()))
    pickle.dump(out, open("k_wheel.pkl", "wb"))
