"""The land around the track in cells of 4 m: how high it lies, how much of it is wood and how tall, and its colours in the sun.

    land.py              writes work/land.npz: x0, y0 (corner), z, wood (share), tall (m), ground and leaf (colours), known
"""
import glob
import multiprocessing
import os
import re

import numpy as np

from survey import WORK

CELL = 4


def height_tile(e, n):
    """Terrain and surface, rows from south to north as survey.py keeps them."""
    a = os.path.join(WORK, "geo", "%s", "%s_32_%d_%d_1_rp_2025.npy")
    f, g = a % ("dgm1", "dgm1", e, n), a % ("dom1", "dom1", e, n)
    if not (os.path.exists(f) and os.path.exists(g)):
        return None
    low, top = np.load(f), np.load(g)
    return low, top


def tile(job):
    """One photo tile of 2 km or one height tile of 1 km, whichever is there."""
    e, n, kind = job
    if kind == "height":
        t = height_tile(e, n)
        if t is None:
            return None
        low, top = (np.nan_to_num(v.astype(np.float32), nan=0.0) for v in t)
        s = (250, 4, 250, 4)
        h = np.clip(top - low, 0, 45)
        wood = (h > 3.0).reshape(s)
        tall = np.where(wood, h.reshape(s), 0).sum((1, 3)) / np.maximum(wood.sum((1, 3)), 1)
        return e, n, low.reshape(s).mean((1, 3)), wood.mean((1, 3)), tall
    f = os.path.join(WORK, "geo", "dop20rgb", "dop20rgb_32_%d_%d_2_rp_2023.npy" % (e, n))
    photo = np.load(f, mmap_mode="r")
    k = photo.shape[0]
    assert k == 10000, photo.shape
    out = np.zeros((500, 500, 6), np.float32)
    part = np.zeros((500, 500, 2), np.float32)
    H = np.zeros((2000, 2000), np.float32)
    for i in (0, 1):
        for j in (0, 1):
            t = height_tile(e + i, n + j)
            if t is not None:
                H[j * 1000 : (j + 1) * 1000, i * 1000 : (i + 1) * 1000] = np.nan_to_num(np.clip(t[1] - t[0], 0, 45))
    for r in range(0, 500, 50):  # rows from south to north
        a = np.asarray(photo[k - (r + 50) * 20 : k - r * 20])[::-1][:, :, :3].astype(np.float32)[::2, ::2]  # every other pixel is enough
        L = a.mean(-1)
        h = np.kron(H[r * 4 : (r + 50) * 4], np.ones((5, 5), np.float32))[::2, ::2]
        for m, ok in enumerate(((L > 66) & (h < 1.0), (L > 48) & (h > 3.0))):
            s = (50, 10, 500, 10)
            c = ok.reshape(s).sum((1, 3))
            part[r : r + 50, :, m] = c / 100.0
            for q in range(3):
                out[r : r + 50, :, m * 3 + q] = np.where(ok, a[..., q], 0).reshape(s).sum((1, 3)) / np.maximum(c, 1)
    return e, n, out, part


def main():
    number = lambda f: tuple(int(v) for v in re.search(r"_32_(\d+)_(\d+)_", f).groups())
    high = sorted({number(f) for f in glob.glob(WORK + "/geo/dgm1/*.npy")})
    pics = sorted({number(f) for f in glob.glob(WORK + "/geo/dop20rgb/*.npy")})
    e0, n0 = min(e for e, _ in high + pics), min(n for _, n in high + pics)
    e1, n1 = max([e + 1 for e, _ in high] + [e + 2 for e, _ in pics]), max([n + 1 for _, n in high] + [n + 2 for _, n in pics])
    w, h = (e1 - e0) * 250, (n1 - n0) * 250
    z, wood, tall = (np.full((h, w), np.nan, np.float32) for _ in range(3))
    colour, part = np.zeros((h, w, 6), np.float32), np.zeros((h, w, 2), np.float32)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for r in pool.imap_unordered(tile, [(e, n, "photo") for e, n in pics] + [(e, n, "height") for e, n in high], chunksize=1):
            if r is None:
                continue
            i, j = (r[0] - e0) * 250, (r[1] - n0) * 250
            if len(r) == 5:
                z[j : j + 250, i : i + 250], wood[j : j + 250, i : i + 250], tall[j : j + 250, i : i + 250] = r[2:]
            else:
                colour[j : j + 500, i : i + 500], part[j : j + 500, i : i + 500] = r[2:]
    np.savez(WORK + "/land.npz", x0=e0 * 1000, y0=n0 * 1000, z=z, wood=wood, tall=tall, ground=colour[..., :3], leaf=colour[..., 3:], known=part)
    ok = np.isfinite(z)
    print("%d x %d cells, heights known for %.0f %%, %.0f %% of that wood, %.0f m tall on average; colours known for %.0f %%" % (
        w, h, 100 * ok.mean(), 100 * (wood[ok] > 0.5).mean(), tall[ok & (wood > 0.5)].mean(), 100 * (part.sum(-1) > 0.1).mean()))
    k = part[..., 0] > 0.3
    print("ground in the sun %s, leaves %s" % (colour[k][:, :3].mean(0).round(), colour[part[..., 1] > 0.3][:, 3:].mean(0).round()))


if __name__ == "__main__":
    main()
