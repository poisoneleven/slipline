"""Where the guard rails stand beside every metre of the track, and the walls of tyres in front of them.

The free map knows which rails there are, to within a metre; the aerial photo shows them as thin bright lines, and that is where
they are put. In the photo tyres stand out by their pattern: the hole of a stack every 0.6 m. That finds the walls and follows
them; where they begin and end, and the way through the shade of trees, is read off by eye.

    rails.py             writes work/rails.npz: off (2, n: left, right; metres from the middle, nan where there is none),
                         tyres (per metre of a wall of tyres: side, metre of the lap, metres from the middle)
"""
import multiprocessing

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter

from survey import WORK, frame, photo, rails

FAR = 21.0   # farther ones belong to something else (m from the middle)
OUTSIDE = 14.0  # beyond this nothing is drivable, so rails behind large gravel traps move in to here
CLOSE = 0.75  # at least this far from the asphalt (m)
TYRES = [  # side (0 left, 1 right), and places the wall passes: metre of the lap, metres from the middle
    (0, [(992, 6.3), (1010, 6.0), (1066, 4.9)]), (0, [(2248, 9.4), (2253, 7.8), (2297, 7.3), (2320, 10.6), (2382, 11.6), (2454, 7.9)]), (0, [(13552, 6.9), (13616, 7.0)]),
    (0, [(15300, 10.7), (15315, 10.2), (15345, 14.4), (15412, 14.9), (15438, 15.2)]), (0, [(20542, 10.9), (20589, 9.6)]),
    (1, [(1303, 7.0), (1357, 6.6)]), (1, [(5969, 8.7), (5990, 10.7), (6008, 12.2), (6068, 13.7)]),
    (1, [(6090, 15.8), (6110, 16.2), (6160, 14.4), (6225, 9.9)]), (1, [(7411, 7.7), (7430, 10.9), (7434.5, 9.4)])]
ASIDE = np.arange(1.5, 21.0, 0.1)  # the photo beside the track: metres from the middle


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


def beside(job):
    """How bright the photo is beside a stretch of the track: (metres * 10, ASIDE), looking to one side."""
    p, left, side, a, b = job
    s = np.arange(a * 10, b * 10) / 10
    i, t, n = np.floor(s).astype(int), (s % 1)[:, None], len(p)
    q, d = p[i % n] * (1 - t) + p[(i + 1) % n] * t, left[i % n] * (1 - t) + left[(i + 1) % n] * t
    q = q[:, None] + d[:, None] * (side * ASIDE)[None, :, None]
    return np.nan_to_num(photo(q[..., 0], q[..., 1])).mean(-1).astype(np.float32)


def shining(job):
    """Per metre: how much a place looks like a thin bright line that runs along the track."""
    l = np.log(gaussian_filter1d(beside(job), 2.0, axis=0)[::2] + 10)
    l = gaussian_filter1d(l, 0.8, axis=1)
    r = np.clip(np.minimum(l - np.roll(l, 5, 1), l - np.roll(l, -5, 1)), 0, 0.5)
    r[:, :5] = r[:, -5:] = 0
    best = np.zeros_like(r)
    for slope in np.arange(-4, 5) * 0.07:
        line = np.zeros_like(r)
        for q in range(-7, 8):
            v = q * 2 * slope
            f = int(np.floor(v))
            row = np.roll(r, -q, 0)
            line += np.roll(row, -f, 1) * (1 - v + f) + np.roll(row, -f - 1, 1) * (v - f)
        best = np.maximum(best, line / 15)
    return best[::5]


def follow(bright, near):
    """The way along the bright line through a stretch, close to where the map has the rail."""
    cost = 0.05 * (ASIDE[None] - near[:, None]) ** 2 - bright
    cost[np.abs(ASIDE[None] - near[:, None]) > 1.9] = 9
    at = cheapest(cost, 0.02)
    return ASIDE[at], bright[np.arange(len(at)), at]


def cheapest(cost, turn):
    """The cheapest way through a table, row by row, up to four columns to the side for each row; turn: what a column costs."""
    m, w = cost.shape
    total, back = cost[0].copy(), np.zeros((m, w), np.int8)
    steps = np.arange(-4, 5)
    for i in range(1, m):
        moved = np.full((len(steps), w), 99.0)
        for q, k in enumerate(steps):  # it was k columns further out a metre ago
            a, b = max(0, -k), min(w, w - k)
            moved[q, a:b] = total[a + k : b + k] + turn * abs(k)
        j = moved.argmin(0)
        back[i], total = steps[j], moved[j, np.arange(w)] + cost[i]
    at = np.zeros(m, int)
    at[-1] = total.argmin()
    for i in range(m - 1, 0, -1):
        at[i - 1] = at[i] + back[i, at[i]]
    return at


def stacks(job):
    """Per metre: how strong the pattern of tyre stacks is, and how far from the middle."""
    p, left, side, a, b = job
    l = beside((p, left, side, a - 8, b + 8))
    l -= gaussian_filter(l, (5, 2))
    all_ = np.sqrt(gaussian_filter(l * l, (15, 3))) + 1.5
    s, best = np.arange(len(l)) / 10, 0
    for period in (0.52, 0.57, 0.62, 0.67, 0.72):
        w = l * np.exp(2j * np.pi * s / period)[:, None]
        w = w.reshape(-1, 10, w.shape[1]).mean(1)
        e = sum(gaussian_filter1d(q, 1.5, axis=0) ** 2 for q in (w.real, w.imag))
        best = np.maximum(best, np.sqrt(gaussian_filter1d(e, 2.0, axis=1)))
    return np.where(best > 1.6, best / all_[5::10], 0)[8:-8]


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
    # the photo knows better
    walls = []
    with multiprocessing.Pool(4) as pool:
        for j, (name, side) in enumerate((("left", 1), ("right", -1))):
            jobs = [(p, left, side, a, min(a + 500, n)) for a in range(0, n, 500)]
            bright, tyres = np.concatenate(pool.map(shining, jobs)), np.concatenate(pool.map(stacks, jobs))
            all_ = []
            for a, m in pieces(np.isfinite(out[j]), 1):
                i = np.arange(a, a + m) % n
                at, b = follow(bright[i], out[j, i])
                sure = np.clip((gaussian_filter1d(b, 4, mode="nearest") - 0.05) / 0.08, 0.001, 1)
                close, far = (lambda v: gaussian_filter1d(v, 3, mode="nearest")), (lambda v: gaussian_filter1d(v, 40, mode="nearest"))
                by, k = (at - out[j, i]) * sure, close(sure)
                by = close(by) / k * k + far(by) / far(sure) * (1 - k)  # where nothing is seen, as much as next to it
                out[j, i] = np.clip(out[j, i] + by, half[i] + CLOSE, np.maximum(OUTSIDE, half[i] + CLOSE))
                all_.append(np.abs(by))
            all_ = np.concatenate(all_)
            print("%s: moved by %.2f m on average, at most %.1f m" % (name, all_.mean(), all_.max()))
            q = np.where(ASIDE[None] > half[:, None] + 0.9, tyres, 0)
            for side_, way in TYRES:
                if side_ != j:
                    continue
                m, u = np.array(way, float).T
                a, b = int(np.floor(m[0])), int(np.ceil(m[-1]))
                i = np.arange(a, b + 1)
                cost = np.where(np.abs(ASIDE[None] - np.interp(i, m, u)[:, None]) < 2.6, -tyres[i], 9)
                for t, v in way:
                    cost[int(round(t)) - a] += 2 * np.abs(ASIDE - v)
                at = gaussian_filter1d(ASIDE[cheapest(cost, 0.03)], 1.5, mode="nearest")
                walls.append(np.c_[np.full(len(i), j), i, at])
                # the rail stands behind them: two rows of stacks are 1.2 m deep
                wide = np.arange(a - 14, b + 15)
                k = np.clip(np.minimum(wide - a + 13, b + 13 - wide) / 12.0, 0, 1)
                k = k * k * (3 - 2 * k)
                old = np.where(np.isfinite(out[j, wide]), out[j, wide], np.interp(wide, i, at) + 0.8)
                out[j, wide] = np.clip(old * (1 - k) + (np.interp(wide, i, at) + 0.8) * k, half[wide] + CLOSE, OUTSIDE)
    print("tyres:", ", ".join("%s %d-%d" % (("left", "right")[int(w[0, 0])], w[0, 1], w[-1, 1]) for w in walls))
    np.savez(WORK + "/rails.npz", off=out, tyres=np.concatenate(walls))
    for j, name in enumerate(("left", "right")):
        ok = np.isfinite(out[j])
        gap = pieces(~ok, 1)
        print("%s: rails along %.1f km (%d pieces), %.1f m from the asphalt on average (%.1f to %.1f); longest gaps %s" % (
            name, ok.sum() / 1000, len(pieces(ok, 1)), (out[j] - half)[ok].mean(), *np.percentile((out[j] - half)[ok], (2, 98)), sorted(gap, key=lambda g: -g[1])[:8]))


if __name__ == "__main__":
    main()
