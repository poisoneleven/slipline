# painted panels with rounded edges, black strips below, wheel wells and floor
from cutbody import *
from onbody import *
from surfaces import _radius

PANELS = ("paint", "paintF", "paintR", "bowls", "hollow", "fpaint", "rpaint", "rpaintR", "rpad", "bevel", "sill")


def noedge(p):
    "no edge strip on the centre line, where one painted part goes on in the next, and where other parts cover the edge"
    x, y, z = p[:, 0], np.abs(p[:, 1]), p[:, 2]
    e = 0.0022
    win = (y > 0.35) & (z > 0.88) & (x < -0.15) & (x > -3.12) & (np.abs(sdf(XZ(p), dlo)) < e)
    low_ = (y > 0.55) & (z < 0.845)
    crease_ = low_ & ((np.abs(band(p, 0)) < e) | (np.abs(band(p, 1)) < e))
    bowl = (y > 0.6) & np.any([np.abs(np.hypot(x - a, z - b) - 0.072) < e for a, b in BOWLS], 0)
    plate_ = (x < -3.2) & (z < 0.83) & (np.abs(np.maximum(sdf(YZ(p), HOLLOW) - 0.005, z - 0.80)) < e)
    grille = (x > 0.55) & (np.abs(sdf(YZ(p), grO)) < e)
    pad = (x < -2.95) & (z > 0.5) & (y > 0.3) & (np.abs(sdf(V45r(p), padO)) < e) & (rb(p) < 0.002)
    step = (x < -3.3) & (z > 0.4) & (y < 0.60) & (np.abs(bevel(p)) < 0.0030) & (np.abs(U(p)) > 0.0010)
    return mid(p) | win | crease_ | bowl | plate_ | grille | pad | step


def noround(p):
    "a rounded edge around the screens would only be a line of specks: there is a black seal"
    x, z = p[:, 0], p[:, 2]
    e = 0.0022
    front = (x > -1.2) & (x < 0.15) & (z > 0.90) & (np.abs(sdf(XY2(p), wsO)) < e)
    rear = (x < -3.04) & (z > 1.0) & (np.abs(sdf(around(p), rsO)) < e)
    return noedge(p) | front | rear


def panel(PT, k):
    return moved(PT[k], 0.0040) if k == "rpad" else PT[k]  # the rub pads stand out from the bumper


def build(K, PT):
    for k in PANELS:
        p = panel(PT, k)
        K.add("Paint", *p, mirror=True)
        V, T, N, _ = walls(p, noedge)
        K.add("Under", V, T, N, mirror=True)
    K.add("Trim", *withrim(moved(PT["flip"], -0.0040), r=0.0012, depth=0.016, skip=mid), mirror=True)
    K.add("Trim", *withrim(PT["rstrip"], r=0.0012, depth=0.016, skip=mid), mirror=True)
    K.add("Under", *PT["gapback"], mirror=True)
    # ---- wheel wells: they follow the arch, closed towards the middle
    for w, c, A, yi, a0, a1, zl in ((0, WF, AF, 0.450, -104, 104, 0.200), (1, WR, AR, 0.475, -98, 100, 0.215)):
        a = np.radians(np.linspace(a0, a1, 34))
        r = _radius(A, a) + 0.0045
        x, z = c[0] + r * np.sin(a), c[1] + r * np.cos(a)
        sl = (x < -0.2) & (x > -2.5) & (z < zsill(x) + 0.003)  # beside the sill panel
        r = np.where(sl, r - 0.0065, r)
        x, z = c[0] + r * np.sin(a), np.maximum(c[1] + r * np.cos(a), np.where(sl, zsill(x) - 0.112, zl))
        out = np.zeros(len(a))
        for F in (body, fb if w == 0 else rb):
            q = np.stack([x, 0 * x + 0.5, z], 1)
            out = np.maximum(out, np.where(F(q) < 0, ys(F, x, z), 0))
        s = bis(lambda y: sill(np.stack([x, y, np.clip(z, zsill(x) - 0.108, zsill(x) - 0.010)], 1)), 0 * x + 0.727, 0 * x + 0.90)
        out = np.where(sl, s + 0.006, out)
        out = np.where(out < 0.6, 0.80, out) - 0.012
        ring = lambda y, s=1.0: np.stack([c[0] + (x - c[0]) * s, 0 * x + y, c[1] + (z - c[1]) * s], 1)
        G = np.concatenate([ring(out), ring(yi + 0.02), ring(yi, 0.95), np.stack([c[0] + (x - c[0]) * 0.95, 0 * x + yi, 0 * x + zl], 1)])
        T = grid(4, len(a))
        m = np.array([c[0], 0.62, c[1] - 0.05])
        K.add("Under", G, facing(G, T, m - G[T].mean(1)), angle=50, mirror=True)
    # ---- floor
    y = np.array([0, 0.22, 0.42, 0.56, 0.66, 0.70])
    fx = np.r_[xf(fb, y[:5], 0 * y[:5] + 0.205) - 0.020, 0.36]
    rx = np.r_[xb(rb, y[:5], 0 * y[:5] + 0.310) + 0.020, -3.03]
    for x, x0, zz in ((fx, 0.36, 0.200), (rx, -3.03, 0.292)):
        V = np.concatenate([np.stack([x, y, 0 * y + zz], 1), np.stack([0 * y + x0, y, 0 * y + zz], 1)])
        T = grid(2, len(y))[: 2 * len(y)]
        K.add("Under", V, facing(V, T, np.broadcast_to([0, 0, -1.0], (len(T), 3))), mirror=True)
    for x0, x1, y1, zz in ((-0.38, -2.31, 0.735, 0.205), (0.38, -0.38, 0.450, 0.205), (-2.31, -3.04, 0.475, 0.240)):
        K.add("Under", np.array([(x0, 0, zz), (x0, y1, zz), (x1, y1, zz), (x1, 0, zz)]), [(0, 2, 1), (0, 3, 2)], mirror=True)


if __name__ == "__main__":
    PT = pickle.load(open("parts.pkl", "rb"))
    K = Kit()
    build(K, PT)
    print(K.count(), sum(K.count().values()))
    pickle.dump(K, open("k_shell.pkl", "wb"))
