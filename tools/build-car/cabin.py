# what the cabins of all cars share: soft shapes given by a distance, and parts laid out on a slanting panel
from onbody import *
from splines import smin


def sbox(P, c, s, r, R=None):  # rounded box, distance
    q = P - np.array(c, float)
    q = q @ R if R is not None else q
    d = np.abs(q) - (np.array(s, float) / 2 - r)
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - r


def solid(K, mat, F, lo, hi, h, eps=0.0028, mirror=False, angle=40):
    V, T = M.iso(F, lo, hi, h, 2)
    V, T = tidy(V, T)
    v, t, n = simplify(V, T, M.normals(F, V), eps=eps, maxlen=0.35, angle=angle)
    K.add(mat, v, t, M.normals(F, v), mirror=mirror)


def box(K, mat, c, s, r, tilt=0.0, seg=1, angle=50, mirror=False):
    v, t = rbox(s, r, seg)
    K.add(mat, v @ rot("y", tilt).T + np.array(c, float), t, angle=angle, mirror=mirror)


def chair(y, w, cushion, back, tilt, side=0.0):
    "one seat as a distance: cushion = (x, z, length, height), back = (x and z of its middle, thickness, height)"
    cx, cz, cl, ch = cushion
    bx, bz, bt, bh = back
    B, C = rot("y", -tilt), rot("y", 5)

    def F(P):
        b = sbox(P, (bx, y, bz), (bt, w, bh), 0.050, B)
        if side:
            for s in (-1, 1):
                b = smin(b, sbox(P, (bx + side, y + s * (w / 2 - 0.045), bz - 0.05), (bt, 0.080, bh * 0.72), 0.036, B), 0.045)
        return smin(b, sbox(P, (cx, y, cz), (cl, w, ch), 0.055, C), 0.060)

    return F


def headrest(y, x, z, size, tilt, down):
    B = rot("y", -tilt)
    q = B @ np.array([0, 0, 1.0])

    def F(P):
        d = sbox(P, (x, y, z), size, 0.040, B)
        for s in (-0.055, 0.055):
            c = np.array([x, y + s, z]) - q * (size[2] / 2 + down / 2 - 0.01)
            d = np.minimum(d, sbox(P, c, (0.013, 0.013, down), 0.006, B))
        return d

    return F


class Face:
    "a flat, slanting panel such as the centre console: o = upper end, d = the way down; outlines on it are (y, way down)"

    def __init__(s, o, d):
        s.o, s.d = np.array(o, float), unit(np.array(d, float))
        s.n = np.array([s.d[2], 0, -s.d[0]])  # towards the seats

    def raised(s, h):
        return Face(s.o + s.n * h, s.d)

    def at(s, poly, off=0.0):
        p = np.asarray(poly, float)
        return s.o + p[:, 1:] * s.d + np.array([0, 1.0, 0]) * p[:, :1] + s.n * off

    def plate(s, K, mat, poly, off, depth, edge=0.0015):
        "a flat part with a small bevel, off = how far its front lies above the panel"
        import shapely.geometry as sg

        poly = np.asarray(poly, float)
        n = len(poly)
        c = poly.mean(0)
        q = np.array(sg.Polygon(poly).buffer(-edge, join_style=2).exterior.coords)[:-1]
        q = q[np.linalg.norm(poly[:, None] - q[None], axis=2).argmin(1)]
        V = np.concatenate([s.at(poly, off - depth), s.at(poly, off - edge), s.at(q, off)])
        G = grid(3, n, False, True)
        f = fill(q if sg.Polygon(q).exterior.is_ccw else q[::-1])
        f = f if sg.Polygon(q).exterior.is_ccw else n - 1 - f
        m = V[G].mean(1) - s.at(c[None], off - depth / 2)[0]
        T = np.concatenate([facing(V, G, m), facing(V, f + 2 * n, np.broadcast_to(s.n, (len(f), 3)))])
        K.add(mat, V, T, angle=35)

    def knob(s, K, y, way, r, h, ring=True):
        c = s.at([(y, way)])[0]
        K.add("Trim", *disc(c, s.n, [(r, -0.002), (r * 0.94, h - 0.002), (r * 0.86, h), (0, h)], 16), angle=40)
        if ring:
            K.add("Alu", *disc(c, s.n, [(r * 1.22, -0.002), (r * 1.18, 0.0030), (r * 1.0, 0.0030)], 16), angle=40)
