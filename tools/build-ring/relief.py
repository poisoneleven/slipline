"""How high the track lies, and the ground to its left and right.

The terrain model knows nothing of bridges: there the heights come from the surface model, which does.

    relief.py            writes work/relief.npz
"""
import numpy as np
import shapely.geometry as sg
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

from survey import WORK, features, frame, height

SIDE = 14.5  # so far from its middle the ground beside the track is part of its ribbon (m)
ACROSS = np.arange(-30, 31) * 0.5  # places across the track where its height is known (m, left is positive)
RING = (11900, 12050)  # the Karussell: its bank keeps its own shape (metres of the lap; found by its place)


def wrapped(v, sigma):
    return gaussian_filter1d(v, sigma, axis=0, mode="wrap")


def spans(p, z, line):
    """Where the track goes over a bridge: the terrain drops away under it."""
    n, out = len(p), []
    for g, q in features("infrastructure"):
        if q.get("class") != "bridge" or g.geom_type != "Polygon" or line.distance(g) > 3:
            continue
        s = int(round(line.project(g.centroid)))
        i = np.arange(s - 45, s + 46) % n
        step = np.flatnonzero(np.abs(np.gradient(z[i])) > 0.16)
        if len(step) and np.abs(np.gradient(z[i])).max() > 0.4:
            out.append((s - 45 + step[0] - 4, s - 45 + step[-1] + 4))
    return sorted(out)


def main():
    c = np.load(WORK + "/course.npz")
    p, k, half = c["p"], c["k"], c["half"]
    n = len(p)
    _, left = frame(p)
    line = sg.LineString(np.vstack([p, p[:1]]))
    x, y = p[:, None, 0] + left[:, None, 0] * ACROSS, p[:, None, 1] + left[:, None, 1] * ACROSS
    H, top = height("dgm1", x, y).astype(float), height("dom1", x, y).astype(float)
    bridges = spans(p, H[:, 30], line)
    on = np.zeros(n, bool)
    for a, b in bridges:
        i = np.arange(a, b + 1) % n
        on[i] = True
        deck = np.median(top[i][:, 26:35], 1)
        ends = np.interp(np.arange(len(i)), [0, len(i) - 1], [H[i[0], 30], H[i[-1], 30]])
        deck = np.where(np.abs(deck - ends) < 0.8, deck, ends)  # something else is above the road: a gantry, trees
        slope = np.polyfit(np.r_[np.arange(-14, 0), np.arange(len(i), len(i) + 14)], np.r_[H[np.arange(a - 14, a) % n][:, 24:37] @ ACROSS[24:37], H[np.arange(b + 1, b + 15) % n][:, 24:37] @ ACROSS[24:37]] / (ACROSS[24:37] ** 2).sum(), 1)
        H[i] = gaussian_filter1d(deck, 3, mode="nearest")[:, None] + np.polyval(slope, np.arange(len(i)))[:, None] * ACROSS
    # the ribbon ends where another part of the track, the inside of a bend or the edge of a bridge comes first
    tree, reach = cKDTree(p), np.full((2, n), SIDE)
    for j, side in enumerate((1, -1)):
        for r in (4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0):
            q = p + left * side * r
            d, i = tree.query(q, k=8)
            away = np.abs((i - np.arange(n)[:, None] + n / 2) % n - n / 2)
            other = np.where(away > 70, d, np.inf).min(1)
            own = tree.query(q)[0] < r - 0.9  # beyond the middle of a bend
            reach[j] = np.where((other < r) | own, np.minimum(reach[j], r * 0.5 + np.where(own, r * 0.30, 0)), reach[j])
        reach[j] = np.where(on, np.minimum(reach[j], half + 1.3), reach[j])
        low = minimum_filter1d(reach[j], 5, mode="wrap")
        reach[j] = np.minimum(low, np.where(on, low, wrapped(low, 3)))
    # smooth along the track; across it the asphalt is even
    z = wrapped(H[:, 30], 3.0)
    rel = H - H[:, 30:31]
    rel = wrapped(rel, 2.2)
    rel = gaussian_filter1d(rel, 0.9, axis=1, mode="nearest")
    rel -= rel[:, 30:31]
    inside = np.abs(ACROSS)[None] <= half[:, None] + 0.25
    fit = np.zeros((n, 2))
    for i in range(n):
        u = ACROSS[inside[i]]
        fit[i] = np.linalg.lstsq(np.stack([u, u * u], 1), rel[i, inside[i]], rcond=None)[0]
    fit = wrapped(fit, 5.0)
    even = fit[:, :1] * ACROSS + fit[:, 1:] * ACROSS**2
    ring = np.zeros(n)
    s = np.arange(n)
    a = int(np.argmin(np.linalg.norm(p - (356830, 5581992.5), axis=1)))
    b = int(np.argmin(np.linalg.norm(p - (356850, 5581960), axis=1)))
    ring = np.clip(np.minimum((s - a) / 15, (b - s) / 15), 0, 1)[:, None]
    blend = np.clip((np.abs(ACROSS)[None] - half[:, None]) / 1.2, 0, 1) * (1 - ring) + ring
    prof = even * (1 - blend) + rel * blend
    # nothing steeper than a bank right beside the asphalt
    np.savez(WORK + "/relief.npz", z=z, profile=prof.astype(np.float32), reach=reach.astype(np.float32), bridges=np.array(bridges), ring=np.array([a, b]))
    g = np.gradient(z)
    print("heights %.1f to %.1f m, steepest %.1f %% up, %.1f %% down; bridges at %s; Karussell %d to %d" % (z.min(), z.max(), 100 * g.max(), -100 * g.min(), bridges, a, b))
    j = np.flatnonzero(np.abs(g) > 0.14)
    print("steeper than 14 %:", [(int(v[0]), int(v[-1]), round(float(100 * g[v][np.abs(g[v]).argmax()]), 1)) for v in np.split(j, np.flatnonzero(np.diff(j) > 5) + 1) if len(v)])
    bank = np.degrees(np.arctan(fit[:, 0]))
    print("leans %.1f degrees at most outside the Karussell; ribbon %.1f m wide on average to each side, %.1f at least" % (np.abs(bank[ring[:, 0] == 0]).max(), reach.mean(), reach.min()))


if __name__ == "__main__":
    main()
