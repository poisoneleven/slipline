"""Where the guard rails stand beside every metre of the track, as the free map has them.

    rails.py             writes work/rails.npz: off (2, n: left, right; metres from the middle, nan where there is none)
"""
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d, median_filter

from survey import WORK, frame, parts, features, rails

FAR = 13.5   # farther ones belong to something else (m from the middle)
CLOSE = 0.75  # at least this far from the asphalt (m)


def across(p, left, half, lines):
    """Metres from the middle of the track to the first line on each side."""
    n = len(p)
    out = np.full((2, n), np.nan)
    tree = shapely.STRtree(lines)
    for j, side in enumerate((1, -1)):
        a, b = p + left * (side * (half - 0.6))[:, None], p + left * side * FAR
        way = shapely.linestrings(np.stack([a, b], 1))
        i, k = tree.query(way, predicate="intersects")
        hit = shapely.intersection(way[i], np.asarray(lines, object)[k])
        d = shapely.distance(hit, shapely.points(p[i]))
        best = np.full(n, np.inf)
        np.minimum.at(best, i, d)
        out[j] = np.where(np.isfinite(best), best, np.nan)
    return out


def pieces(ok, least, closed=True):
    """The runs of True in a row that closes, as (first, length), without the ones shorter than least."""
    n = len(ok)
    if ok.all():
        return [(0, n)]
    k = int(np.argmin(ok))
    r = np.roll(ok, -k)
    e = np.flatnonzero(np.diff(np.r_[0, r.astype(int), 0]))
    return [((a + k) % n, b - a) for a, b in e.reshape(-1, 2) if b - a >= least]


def main():
    z = np.load(WORK + "/course.npz")
    p, half = z["p"], z["half"]
    n = len(p)
    _, left = frame(p)
    raw = across(p, left, half, rails())
    out = np.full((2, n), np.nan)
    for j in (0, 1):
        v = raw[j]
        jump = np.abs(np.diff(np.r_[v, v[0]])) > 0.6  # where one rail ends and the next begins
        some = np.isfinite(v) & ~jump
        for a, m in pieces(some, 5):
            i = np.arange(a, a + m) % n
            w = np.maximum(v[i], half[i] + CLOSE)
            w = median_filter(w, min(9, m | 1), mode="nearest")
            out[j, i] = np.maximum(gaussian_filter1d(w, 2.0, mode="nearest"), half[i] + CLOSE)
    for j in (0, 1):  # gaps that are only a joint between two rails
        for a, m in pieces(~np.isfinite(out[j]), 1):
            i = np.arange(a - 1, a + m + 1) % n
            if m <= 6 and abs(out[j, i[-1]] - out[j, i[0]]) < 1.2:
                out[j, i] = np.linspace(out[j, i[0]], out[j, i[-1]], m + 2)
    np.savez(WORK + "/rails.npz", off=out)
    for j, name in enumerate(("left", "right")):
        ok = np.isfinite(out[j])
        gap = pieces(~ok, 1)
        print("%s: rails along %.1f km (%d pieces), %.1f m from the asphalt on average (%.1f to %.1f); longest gaps %s" % (
            name, ok.sum() / 1000, len(pieces(ok, 1)), (out[j] - half)[ok].mean(), *np.percentile((out[j] - half)[ok], (2, 98)), sorted(gap, key=lambda g: -g[1])[:8]))


if __name__ == "__main__":
    main()
