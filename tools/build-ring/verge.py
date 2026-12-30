"""What the ground on and beside the track is made of, and its colours, read from the aerial photo.

Only places in the sun without a tree above them say anything; the rest is filled in from there, mostly along the track.

    verge.py             writes work/verge.npz, one row per metre, one column every half metre across (to the left: more):
                         grass (tint), bare (0 grass … 1 no grass), warm (0 asphalt, 1 gravel), light (of asphalt, 1 = usual)
"""
import multiprocessing

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from survey import WORK, frame, height, photo

ACROSS = np.arange(-30, 31) * 0.5
FINE = 0.25


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def read(job):
    """Means over places of 1 m x 0.5 m: colour, and how much of each can be trusted."""
    p, left, half = job
    u = (np.arange(len(ACROSS) * 2) + 0.5) * FINE + ACROSS[0] - 0.25
    x, y = p[:, None, 0] + left[:, None, 0] * u, p[:, None, 1] + left[:, None, 1] * u
    c = photo(x, y)
    cover = height("dom1", x, y) - height("dgm1", x, y)
    L = c.mean(-1)
    ok = np.isfinite(L) & (cover < 0.8) & (L > 66)
    c = np.where(ok[..., None], np.nan_to_num(c), 0.0)
    s = (len(p) // 4, 4, len(ACROSS), 2)
    n = ok.reshape(s).sum((1, 3))
    return c.reshape(*s, 3).sum((1, 3)) / np.maximum(n, 1)[..., None], n / 8.0


def fill(v, w, *steps):
    """v where w says it is known; elsewhere means of the places around, first of near ones, then of ever farther ones."""
    many = v.ndim == 3
    v = v if many else v[..., None]
    out, have = np.zeros_like(v), np.zeros(w.shape)
    for along, across in steps:
        blur = lambda a: gaussian_filter1d(gaussian_filter1d(a, along, axis=0, mode="wrap"), across, axis=1, mode="nearest")
        b = blur(w)
        new = np.stack([blur(v[..., j] * w) for j in range(v.shape[-1])], -1) / np.maximum(b, 1e-6)[..., None]
        k = np.clip(b * 6, 0, 1) * (1 - have)
        out += new * k[..., None]
        have += k
    out /= np.maximum(have, 1e-6)[..., None]
    return out if many else out[..., 0]


def main():
    z = np.load(WORK + "/course.npz")
    p, half = z["p"], z["half"]
    n = len(p)
    _, left = frame(p)
    f = (np.arange(n * 4) + 0.5) / 4 - 0.5
    i, t = np.floor(f).astype(int), (f % 1)[:, None]
    q, l = p[i % n] * (1 - t) + p[(i + 1) % n] * t, left[i % n] * (1 - t) + left[(i + 1) % n] * t
    cut = [slice(a * 4, min(a + 700, n) * 4) for a in range(0, n, 700)]
    with multiprocessing.get_context("fork").Pool(4) as pool:
        parts = pool.map(read, [(q[c], l[c], None) for c in cut], chunksize=2)
    c, w = np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
    L, s = c.mean(-1), c.sum(-1) + 6
    green, warm = (2 * c[..., 1] - c[..., 0] - c[..., 2]) / s, (c[..., 0] - c[..., 2]) / s
    aside = np.abs(ACROSS)[None] - half[:, None]
    # ---- beside the asphalt
    beside = w * np.clip(aside / 0.5, 0, 1)
    bare = sigmoid((0.030 - green) / 0.007)
    rail = (L > 186) & (green < 0.03) & (aside > 0.9) & (warm < 0.05)  # guard rails shine
    known = beside * ~rail
    bare = fill(bare, known, (0.8, 0.6), (4, 1.2), (30, 2.0), (200, 4.0))
    earth = known * (sigmoid((0.05 - green) / 0.01))
    warmth = fill(np.clip((warm + 0.004) / 0.075, 0, 1), earth, (1.5, 1.0), (12, 2.0), (120, 5.0))
    lawn = known * sigmoid((green - 0.045) / 0.01)
    grass = fill(c, lawn, (2.5, 1.0), (15, 2.0), (120, 4.0), (900, 9.0))
    ground = fill(L, earth, (1.5, 1.0), (12, 2.0), (120, 5.0))
    # ---- the asphalt
    on = w * np.clip((-aside - 0.35) / 0.3, 0, 1) * (L < 185)
    mean = (L * on).sum() / on.sum()
    asphalt = fill(L / mean, on, (0.8, 0.5), (6, 0.8), (40, 1.5), (300, 4.0))
    np.savez(WORK + "/verge.npz", grass=grass.astype(np.float32), bare=bare.astype(np.float32), warm=warmth.astype(np.float32), ground=ground.astype(np.float32), light=asphalt.astype(np.float32))
    near = (aside > 0.3) & (aside < 4)
    print("asphalt %.0f bright on average, %.2f to %.2f of that; beside it %.0f %% known, %.0f %% without grass; grass is %s on average" % (
        mean, *np.percentile(asphalt[aside < -0.5], (2, 98)), 100 * (known > 0.3)[near].mean(), 100 * (bare > 0.5)[near].mean(), grass[near].mean(0).round()))


if __name__ == "__main__":
    main()
