"""The trees along the track, where they really stand and as tall as they are: the state's surface model minus its terrain model,
and their colours from the aerial photo.

Every top of the canopy is a tree. Where a closed canopy shows no tops, trees are filled in as densely as such a wood grows.

    forest.py            writes work/forest.npz: x, y, z, tall, crown, needles (1: a spruce), colour, metre, off (m from the
                         middle, to the left: more than 0)
"""
import multiprocessing

import numba as nb
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, grey_opening, maximum_filter
from scipy.spatial import cKDTree

from survey import WORK, _heights, features, frame, height, photo

REACH = 48.0
LEAST = 1.3   # lower things are grass (m)
TALLEST = 36.0
RIM = 12


def grid(kind, x0, y0, w, h):
    """Heights of w x h metres, [north][east]."""
    out = np.full((h, w), np.nan, np.float32)
    for n in range(y0 // 1000, (y0 + h - 1) // 1000 + 1):
        for e in range(x0 // 1000, (x0 + w - 1) // 1000 + 1):
            t = _heights(kind, e, n)
            if t is None:
                continue
            a, b = max(y0, n * 1000), min(y0 + h, n * 1000 + 1000)
            c, d = max(x0, e * 1000), min(x0 + w, e * 1000 + 1000)
            out[a - y0 : b - y0, c - x0 : d - x0] = t[a - n * 1000 : b - n * 1000, c - e * 1000 : d - e * 1000]
    return out


@nb.njit(cache=True)
def fill(h, taken, order, least):
    """Cells of a canopy that lie too far from all trees so far, one after another."""
    w = h.shape[1]
    out = []
    for q in order:
        i, j = q // w, q % w
        r = min(max(0.15 * h[i, j] + 1.3, 1.9), 5.2)
        k = int(r) + 1
        free = True
        for a in range(max(i - k, 0), min(i + k + 1, h.shape[0])):
            for b in range(max(j - k, 0), min(j + k + 1, w)):
                if taken[a, b] and (a - i) ** 2 + (b - j) ** 2 < r * r:
                    free = False
                    break
            if not free:
                break
        if free:
            taken[i, j] = True
            out.append((i, j))
    return np.array(out, np.int64).reshape(-1, 2) if out else np.zeros((0, 2), np.int64)


def tile(job):
    e, n, p, built = job
    x0, y0, size = e - RIM, n - RIM, 500 + 2 * RIM
    h = np.nan_to_num(grid("dom1", x0, y0, size, size) - grid("dgm1", x0, y0, size, size), nan=0.0)
    h[(h < 0) | (h > 60)] = 0
    y, x = np.mgrid[0:size, 0:size] + 0.5
    x, y = x + x0, y + y0
    near = cKDTree(p)
    far, who = near.query(np.c_[x.ravel(), y.ravel()], distance_upper_bound=REACH + 12)
    h[(far > REACH + 10).reshape(h.shape)] = 0
    if len(built):
        k = np.flatnonzero(h.ravel() > 1)
        t = shapely.STRtree(built)
        on = np.unique(t.query(shapely.points(x.ravel()[k], y.ravel()[k]), predicate="dwithin", distance=1.2)[0])
        h.ravel()[k[on]] = 0
    h = grey_opening(h, size=(2, 2))  # without wires, posts and fences
    soft = gaussian_filter(h, 0.7)
    rows = []
    for w in (3, 5, 7, 9):  # the taller a tree, the farther away is the next one
        want = np.clip(2 * np.round((np.clip(1.5 + 0.34 * soft, 3, 9) - 1) / 2) + 1, 3, 9)
        rows.append(np.argwhere((want == w) & (soft == maximum_filter(soft, size=w)) & (soft > 0.7 * LEAST) & (h > LEAST)))
    at = np.concatenate(rows)
    if not len(at):
        return None
    taken = np.zeros(h.shape, bool)
    taken[at[:, 0], at[:, 1]] = True
    low = -maximum_filter(-h, size=3)  # the canopy, without its rims
    wood = np.flatnonzero((low > 2.0).ravel())
    more = fill(soft, taken, np.random.default_rng(e * 7 + n).permutation(wood), LEAST)
    tops = len(at)
    at = np.concatenate([at, more])
    tall = np.minimum(h[at[:, 0], at[:, 1]], TALLEST)
    leaf = np.argwhere(h > 1.0)
    d, o = cKDTree(at).query(leaf)
    mine = (h[leaf[:, 0], leaf[:, 1]] > 0.45 * tall[o]) & (d < 0.6 * tall[o] + 1.5)
    crown = 2 * np.sqrt(np.bincount(o[mine], minlength=len(at)) / np.pi)
    X, Y = at[:, 1] + 0.5 + x0, at[:, 0] + 0.5 + y0
    top = np.arange(len(at)) < tops
    ok = (X >= e) & (X < e + 500) & (Y >= n) & (Y < n + 500) & ((crown > 1.0) | ~top)
    X, Y, tall, crown, top = (v[ok] for v in (X, Y, tall, crown, top))
    # what the photo shows of the crown: its colour in the sun, and how jagged it looks
    r = np.arange(-8, 9) * 0.2
    u, v = np.meshgrid(r, r)
    c = photo(X[:, None] + u.ravel(), Y[:, None] + v.ravel())
    light = c.mean(-1)
    w = np.where(np.isfinite(light), np.clip((light - 40) / 25, 0, 1), 0)
    colour = (np.nan_to_num(c) * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-3)[:, None]
    jagged = np.nan_to_num(light).std(1) / np.maximum(np.nan_to_num(light).mean(1), 1)
    return np.c_[X, Y, tall, crown, jagged, colour, w.mean(1), top]


def main():
    z, rails = np.load(WORK + "/course.npz"), np.load(WORK + "/rails.npz")["off"]
    p, half = z["p"], z["half"]
    _, left = frame(p)
    built = [g for g, _ in features("building")] + [g.buffer(3) for g, q in features("infrastructure") if q.get("class") in ("bridge", "viewpoint", "power_tower")]
    built = np.array(built, object)
    tree = shapely.STRtree(built)
    cells = sorted({(int(a) // 500 * 500, int(b) // 500 * 500) for a, b in (p[:, None] + np.array([(i, j) for i in (-48, 0, 48) for j in (-48, 0, 48)])[None]).reshape(-1, 2)})
    jobs = []
    for e, n in cells:
        box = shapely.box(e - 80, n - 80, e + 580, n + 580)
        k = (p[:, 0] > e - 80) & (p[:, 0] < e + 580) & (p[:, 1] > n - 80) & (p[:, 1] < n + 580)
        jobs.append((e, n, p[k], built[tree.query(box)]))
    with multiprocessing.get_context("fork").Pool(4) as pool:
        t = np.concatenate([r for r in pool.imap_unordered(tile, jobs, chunksize=2) if r is not None])
    x, y, tall, crown, jagged, colour, sunny, top = t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 5:8], t[:, 8], t[:, 9] > 0.5
    d, i = cKDTree(p).query(np.c_[x, y])
    off = ((np.c_[x, y] - p[i]) * left[i]).sum(1)
    side = np.where(off > 0, 0, 1)
    # nothing grows on the road or in front of a rail
    rail = np.where(np.isfinite(rails[side, i]), rails[side, i] + 0.9, half[i] + 2.2)
    keep = (d < REACH) & (d > half[i] - 0.5)
    short = np.maximum(rail + np.minimum(crown * 0.18, 1.2) - d, 0)
    keep &= (short < 4.0) & ~((d < rail) & (tall < 2.6))  # signs, posts and cars on the verge
    x, y = x + left[i, 0] * np.sign(off) * short, y + left[i, 1] * np.sign(off) * short
    d = d + short
    x, y, tall, crown, jagged, colour, sunny, top, i, off, d = (v[keep] for v in (x, y, tall, crown, jagged, colour, sunny, top, i, off, d))
    # needles or leaves: spruces are slim and jagged; a wood is mostly of one kind, so the neighbours have a say
    score = np.where(top, np.clip((0.44 - crown / tall) / 0.10, -1.5, 1.5), 0) + np.where(sunny > 0.2, np.clip((jagged - 0.25) / 0.05, -1.5, 1.5), 0)
    big = tall > 7
    near, who = cKDTree(np.c_[x, y][big]).query(np.c_[x, y], k=9, distance_upper_bound=16)
    known = np.isfinite(near)
    around = (np.r_[score[big], 0][np.where(known, who, big.sum())] * known).sum(1) / np.maximum(known.sum(1), 1)
    needles = (0.45 * score + around + np.random.default_rng(5).normal(0, 0.25, len(x)) > 0) & (tall > 3)
    order = np.argsort(i, kind="stable")
    save = dict(x=x, y=y, z=height("dgm1", x, y), tall=tall, crown=crown, needles=needles, top=top, colour=colour, sunny=sunny, metre=i, off=np.sign(off) * d)
    np.savez(WORK + "/forest.npz", **{k: v[order].astype(np.float64 if k in "xy" else np.float32) for k, v in save.items()})
    print("%d trees and bushes within %.0f m of the middle (%d within 25 m, %d within 15 m); %d taller than 6 m, these %.0f m tall on average" % (
        len(x), REACH, (d < 25).sum(), (d < 15).sum(), (tall > 6).sum(), tall[tall > 6].mean()))
    print("%.0f %% of the tall ones are tops of the canopy, %.0f %% have needles; colours %s with needles, %s with leaves" % (
        100 * top[tall > 6].mean(), 100 * needles[tall > 6].mean(), *(colour[(needles == k) & (sunny > 0.3) & (tall > 6)].mean(0).round() for k in (True, False))))


if __name__ == "__main__":
    main()
