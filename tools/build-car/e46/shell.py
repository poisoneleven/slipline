# painted panels with rounded edges, black strips below, wheel wells and floor
from cutbody import *
from onbody import *

PANELS = ("paint", "bowls", "fpaint", "fstep", "fpaintL", "fend", "rpaint", "rstep", "rpaintL", "sill")


def noedge(p):
    "no edge strip on the centre line, where one painted part goes on in the next, and where other parts cover the edge"
    x, y, z = p[:, 0], np.abs(p[:, 1]), p[:, 2]
    e = 0.0022
    bowl = (y > 0.6) & (np.abs(np.hypot((x - BOWL[0]) / BOWL[2], (z - BOWL[1]) / BOWL[3]) - 1.02) * 0.05 < e)
    front = (x > 0.1) & (z < 0.32) & ((np.abs(band(p)) < e) | (np.abs(band(p) + UNDER) < e)) & (y > FLAP - 0.002)
    end = (x > 0.55) & (z < 0.23) & (np.abs(y - FLAP) < 0.0015)
    rear = (x < -2.75) & (z < 0.43) & ((np.abs(edge_d(p)) < e) | (np.abs(edge_d(p) + UNDER) < e))
    steps = (x > 0.1) & (z < 0.32) & (band(p) < 0.0005) & (band(p) > -UNDER - 0.0005) | (x < -2.75) & (z < 0.43) & (edge_d(p) < 0.0005) & (edge_d(p) > -UNDER - 0.0005)
    kidney = (x > 0.4) & (z > 0.5) & (y < 0.33) & (np.abs(sdf(YZ(p), kidO)) < e)
    hollow = (x < -3.3) & (z > 0.62) & (z < 0.87) & (np.abs(sdf(YZ(p), recO)) < e)
    return mid(p) | bowl | front | end | rear | steps | kidney | hollow


def noround(p):
    "a rounded edge around the windows would only be a line of specks: there is a black frame or seal"
    x, y, z = p[:, 0], np.abs(p[:, 1]), p[:, 2]
    e = 0.0022
    front = (x > -1.35) & (x < -0.3) & (z > 0.80) & (np.abs(sdf(XY2(p), wsO)) < e)
    rear = (x < -2.4) & (x > -3.3) & (z > 0.90) & (np.abs(sdf(XY2(p), rsO)) < e)
    win = (y > 0.35) & (z > 0.86) & (x < -0.6) & (x > -2.85) & (np.abs(sdf(XZ(p), dlo)) < e)
    return noedge(p) | front | rear | win


def build(K, PT):
    for k in PANELS:
        p = PT[k]
        K.add("Paint", *p, mirror=True)
        V, T, N, _ = walls(p, noround)
        K.add("Under", V, T, N, mirror=True)
        if k == "paint":  # around the windows, where the edge isn't rounded, they begin right at the paint
            V, T, N, _ = walls(p, lambda q: noedge(q) | ~noround(q), r=0.0, depth=0.009)
            K.add("Under", V, T, N, mirror=True)
    for k in ("fgap", "rgap"):
        K.add("Under", *PT[k], mirror=True)
    # ---- the ends of the sill
    S = PT["sill"][0].reshape(15, -1, 3)
    for e, d in ((S[:, 0], -1.0), (S[:, -1], 1.0)):
        e = e - [0.0015 * d, 0, 0]
        V = np.concatenate([e, [[e[-1, 0], 0.70, e[-1, 2]], [e[0, 0], 0.70, e[0, 2]]]])
        T = fill(V[:, 1:])
        K.add("Under", V, facing(V, T, np.broadcast_to([d, 0, 0], (len(T), 3))), mirror=True)
    # ---- wheel wells: they follow the arch, closed towards the middle
    for w, c, A, yi, a0, a1, zl in ((0, WF, AF, 0.440, -104, 112, 0.190), (1, WR, AR, 0.455, -106, 100, 0.225)):
        a = np.radians(np.linspace(a0, a1, 36))
        r = np.polyval(A, np.clip(a, -1.9, 1.9)) + 0.0045
        x, z = c[0] + r * np.sin(a), c[1] + r * np.cos(a)
        sl = (x < -0.2) & (x > -2.5) & (z < zseam(x) + 0.003)  # beside the sill panel
        r = np.where(sl, r - 0.0065, r)
        x, z = c[0] + r * np.sin(a), np.maximum(c[1] + r * np.cos(a), np.where(sl, zseam(x) - 0.112, zl))
        q = np.stack([x, 0 * x + 0.5, z], 1)
        low = (x > c[0]) & (z < zf(q + [0, 0.35, 0])) if w == 0 else (x < c[0]) & (z < zr(q + [0, 0.35, 0]))  # beside the bumper
        out = np.zeros(len(a))
        for F, k in ((body, ~low), (fb if w == 0 else rb, low)):
            out = np.where(k & (F(q) < 0), ys(F, x, z), out)
        s = bis(lambda y: sill(np.stack([x, y, np.clip(z, zseam(x) - 0.108, zseam(x) - 0.010)], 1)), 0 * x + 0.70, 0 * x + 0.97)
        out = np.where(sl, s + 0.004, out)
        out = np.where(out < 0.6, 0.80, out) - 0.012
        ring = lambda y, s=1.0: np.stack([c[0] + (x - c[0]) * s, 0 * x + y, c[1] + (z - c[1]) * s], 1)
        G = np.concatenate([ring(out), ring(yi + 0.02), ring(yi, 0.95), np.stack([c[0] + (x - c[0]) * 0.95, 0 * x + yi, 0 * x + zl], 1)])
        T = grid(4, len(a))
        m = np.array([c[0], 0.62, c[1] - 0.05])
        K.add("Under", G, facing(G, T, m - G[T].mean(1)), angle=50, mirror=True)
    # ---- floor
    y = np.array([0, 0.22, 0.42, 0.56, 0.66, 0.70])
    fx = np.r_[xf(fbU, y[:5], 0 * y[:5] + 0.245) - 0.022, 0.36]
    rx = np.r_[xb(rbL, y[:5], 0 * y[:5] + 0.290) + 0.022, -3.05]
    for x, x0, zz in ((fx, 0.36, 0.205), (rx, -3.05, 0.285)):
        V = np.concatenate([np.stack([x, y, 0 * y + zz], 1), np.stack([0 * y + x0, y, 0 * y + zz], 1)])
        T = grid(2, len(y))[: 2 * len(y)]
        K.add("Under", V, facing(V, T, np.broadcast_to([0, 0, -1.0], (len(T), 3))), mirror=True)
    for x0, x1, y1, zz in ((-0.36, -2.35, 0.735, 0.185), (0.36, -0.36, 0.440, 0.205), (-2.35, -3.05, 0.455, 0.235)):
        K.add("Under", np.array([(x0, 0, zz), (x0, y1, zz), (x1, y1, zz), (x1, 0, zz)]), [(0, 2, 1), (0, 3, 2)], mirror=True)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_shell.pkl", "wb"))
