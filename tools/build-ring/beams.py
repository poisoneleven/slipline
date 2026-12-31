"""How high up the air next to the ring lies in the shade (volumetric light), as tools/build-town/air.py does it for the town.

The lap goes up and down by almost 300 m, too much for one byte. So each tile counts its heights from a level of its own.

    beams.py             writes work/air.bytes

The file is like the town's, but begins with "AIR4" and has, after the numbers of the tiles, an int16 for each kept tile: how many
steps of a 255th of the range its heights begin above the lowest height.
"""
import multiprocessing
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from shine import SINGLE, Scene
from survey import WORK

import air  # tools/build-town, on the path since shine
import eac
import rays
from rays import SUN

TEXEL, TILE, COPIES = air.TEXEL, air.TILE, air.COPIES
TIMES = 3        # rays along a texel
RANGE = 102.0    # m
BELOW, ABOVE = 14.0, 130.0  # m: heights are known from so far below the road; rays start so far above it
WIDE = 8         # tiles from side to side that are worked out at once
AWAY = 160.0     # m: what stands farther from the track than this throws no shade that counts, but the land does


def tiles(L):
    """Tiles through which cameras on the lap look: their numbers, the lowest and the highest road there."""
    m = np.arange(0, L.n, 4)
    a = np.linspace(-air.ASIDE, air.ASIDE, 27)
    d = np.concatenate([[0], np.arange(4, air.SEEN + 1, 6)])
    h = L.heading[m][:, None, None] + a[None, :, None]
    x = (L.p[m, 0] - 8.5 * np.cos(L.heading[m]))[:, None, None] + np.cos(h) * d
    y = (L.p[m, 1] - 8.5 * np.sin(L.heading[m]))[:, None, None] + np.sin(h) * d
    road = np.broadcast_to(L.z[m][:, None, None], x.shape)
    keys = []
    for up in np.arange(-1.0, air.TALL + 0.1, 3.0):
        i, j = (np.floor(v / (TILE * TEXEL)).astype(np.int64) + 30000 for v in air.ray(x, y, road + up))
        keys.append((j * 100000 + i).ravel())
    road = np.tile(road.ravel(), len(keys))
    u, back = np.unique(np.concatenate(keys), return_inverse=True)
    low, high = np.full(len(u), 1e9), np.full(len(u), -1e9)
    np.minimum.at(low, back, road)
    np.maximum.at(high, back, road)
    return np.stack([u % 100000 - 30000, u // 100000 - 30000], 1), low, high


def slab(r):
    """The heights of some tiles that lie above each other. No ray leaves them to the side: only what stands there can be in its way."""
    S, T, low, high = SHARED
    which = np.flatnonzero(T[:, 0] // WIDE == r)
    left, right = r * WIDE * TILE * TEXEL, (r + 1) * WIDE * TILE * TEXEL
    side = S.P[..., 0] * air.ACROSS[0] + S.P[..., 1] * air.ACROSS[1]
    solid = np.flatnonzero((side.max(1) > left) & (side.min(1) < right) & (S.land | S.near))
    t = S.trees
    far = np.abs(t["x"] * air.ACROSS[0] + t["y"] * air.ACROSS[1] - (left + right) / 2) - (right - left) / 2
    wood, leaves, uv, _ = S.plant(np.flatnonzero((t["model"] < SINGLE) & (far < 9.0)))
    R = rays.Rays(np.concatenate([S.P[solid], wood]), leaves, uv, S.cover)
    k = TILE * TIMES
    q = (np.arange(k) + 0.5) * TEXEL / TIMES
    gx, gy = (v.ravel() for v in np.meshgrid(q, q))
    out = np.zeros((len(which), TILE, TILE), np.float32)
    for a in range(0, len(which), 60):
        w = which[a : a + 60]
        top = np.repeat(high[w] + ABOVE, k * k)
        start = air.on_ray(np.repeat(T[w, 0] * TILE * TEXEL, k * k) + np.tile(gx, len(w)), np.repeat(T[w, 1] * TILE * TEXEL, k * k) + np.tile(gy, len(w)), top).astype(np.float32)
        far = R.first(start, np.broadcast_to(-SUN, start.shape), np.repeat((ABOVE + BELOW + high[w] - low[w]) / SUN[2], k * k).astype(np.float32))[1]
        h = (top - far * SUN[2]).reshape(len(w), k, k) - low[w][:, None, None] + BELOW
        out[a : a + 60] = np.clip(h, 0, RANGE).reshape(len(w), TILE, TIMES, TILE, TIMES).mean((2, 4))
    return which, out


def main():
    global SHARED
    clock = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - clock), *a, flush=True)
    S = Scene()
    m = np.arange(0, S.L.n, 8)
    S.near = np.isfinite(cKDTree(S.L.place(m, 0 * m)).query(S.middle[:, :2], distance_upper_bound=AWAY)[0])
    T, low, high = tiles(S.L)
    step = RANGE / 255
    floor = np.floor((low - BELOW) / step)
    lowest = int(floor.min())
    low = floor * step + BELOW  # whole steps
    SHARED = S, T, low, high
    say("%d tiles in sight; the roads of one tile differ by up to %.0f m, by more than 40 m in %.1f %%" % (len(T), (high - low).max(), 100 * (high - low > 40).mean()))
    H = np.zeros((len(T), TILE, TILE), np.float32)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for which, h in pool.imap_unordered(slab, np.unique(T[:, 0] // WIDE)):
            H[which] = h
    say("%.0f million rays; shade up to %.1f m above the road on average" % (H.size * TIMES * TIMES / 1e6, H.mean() - BELOW))
    value, parts = H / RANGE, []
    for c in range(COPIES):
        p = value.reshape(-1, value.shape[2])
        packed = eac.encode(p)
        e = np.abs(eac.decode(packed) - p) * RANGE
        say("copy %d: %.2f m off on average, 99 %% below %.2f m" % (c, e.mean(), np.percentile(e, 99)))
        parts.append(np.asarray(packed).reshape(len(T), -1))
        value = value.reshape(len(T), value.shape[1] // 2, 2, value.shape[2] // 2, 2).mean((2, 4)) if c < COPIES - 1 else value
    first, bottom = T.min(0)
    across, along = T.max(0) - T.min(0) + 1
    index = np.zeros((along, across), np.uint16)
    index[T[:, 1] - bottom, T[:, 0] - first] = np.arange(1, len(T) + 1)
    with open(WORK + "/air.bytes", "wb") as f:
        f.write(air.head(b"AIR4", across, along, first, bottom, lowest * step, RANGE) + index.tobytes())
        f.write((floor - lowest).astype("<i2").tobytes() + np.concatenate(parts, 1).astype(np.uint8).tobytes())
        size = f.tell()
    say("%.2f MB" % (size / 1e6))


if __name__ == "__main__":
    main()
