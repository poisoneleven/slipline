"""How high up the air next to the ring lies in the shade (volumetric light), as tools/build-town/air.py does it for the town.

The lap goes up and down by almost 300 m, too much for one byte. So each tile counts its heights from a level of its own.

    beams.py             writes work/air.bytes

The file is like the town's, but begins with "AIR2" and has, after the numbers of the tiles, an int16 for each kept tile: how many
steps of a 255th of the range its heights begin above the lowest height.
"""
import multiprocessing
import struct
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

import shine
from lap import ROWS
from shine import SINGLE, Scene
from survey import WORK

import air  # tools/build-town, on the path since shine
import eac
import rays
from rays import SUN

TEXEL, TILE, COPIES = air.TEXEL, air.TILE, air.COPIES
TIMES = 3        # rays along a texel
RANGE = 102.0    # m
BELOW, ABOVE = 14.0, 150.0  # m: heights are known from so far below the road; rays start so far above it


def tiles(L):
    """Tiles through which cameras on the lap look: their numbers, the lowest and the highest road there, a metre of the lap."""
    m = np.arange(0, L.n, 4)
    a = np.linspace(-air.ASIDE, air.ASIDE, 27)
    d = np.concatenate([[0], np.arange(4, air.SEEN + 1, 6)])
    h = L.heading[m][:, None, None] + a[None, :, None]
    x = (L.p[m, 0] - 8.5 * np.cos(L.heading[m]))[:, None, None] + np.cos(h) * d
    y = (L.p[m, 1] - 8.5 * np.sin(L.heading[m]))[:, None, None] + np.sin(h) * d
    keys, road, at = [], [], []
    for up in np.arange(-1.0, air.TALL + 0.1, 3.0):
        z = L.z[m][:, None, None] + up - LEVEL
        i, j = (np.floor((v - z * s / SUN[2]) / (TILE * TEXEL)).astype(np.int64) + 30000 for v, s in ((x, SUN[0]), (y, SUN[1])))
        keys.append((j * 100000 + i).ravel())
        road.append(np.broadcast_to(L.z[m][:, None, None], x.shape).ravel())
        at.append(np.broadcast_to(m[:, None, None], x.shape).ravel())
    keys, road, at = (np.concatenate(v) for v in (keys, road, at))
    u, first, back = np.unique(keys, return_index=True, return_inverse=True)
    low, high = np.full(len(u), 1e9), np.full(len(u), -1e9)
    np.minimum.at(low, back, road)
    np.maximum.at(high, back, road)
    return np.stack([u % 100000 - 30000, u // 100000 - 30000], 1), low, high, at[first]


def row(r):
    """The heights of the tiles that are first seen from this row of the lap."""
    S, T, low, high, at = SHARED
    L = S.L
    which = np.flatnonzero((at * ROWS // L.n) == r)
    s = np.arange(r * L.n / ROWS - 20, (r + 1) * L.n / ROWS + 120, 6.0)
    path = cKDTree(L.place(s, 0 * s))
    near = lambda q, far: np.flatnonzero(np.isfinite(path.query(q, distance_upper_bound=far)[0]))
    t = S.trees
    single = np.flatnonzero(t["model"] < SINGLE)
    single = single[near(np.stack([t["x"], t["y"]], 1)[single], 110.0)]
    wood, leaves, uv, _ = S.plant(single)
    R = rays.Rays(np.concatenate([S.P[near(S.middle[:, :2], 300.0)], wood]), leaves, uv, S.cover)
    k = TILE * TIMES
    q = (np.arange(k) + 0.5) * TEXEL / TIMES
    gx, gy = (v.ravel() for v in np.meshgrid(q, q))
    out = np.zeros((len(which), TILE, TILE), np.float32)
    for a in range(0, len(which), 60):
        w = which[a : a + 60]
        top = np.repeat(high[w] + ABOVE, k * k)
        way = (top - LEVEL) / SUN[2]
        x, y = (np.repeat(T[w, c] * TILE * TEXEL, k * k) + np.tile(g, len(w)) for c, g in ((0, gx), (1, gy)))
        start = np.stack([x + SUN[0] * way, y + SUN[1] * way, top], 1).astype(np.float32)
        far = R.first(start, np.broadcast_to(-SUN, start.shape), 400.0)[1]
        h = (top - far * SUN[2]).reshape(len(w), k, k) - low[w][:, None, None] + BELOW
        out[a : a + 60] = np.clip(h, 0, RANGE).reshape(len(w), TILE, TIMES, TILE, TIMES).mean((2, 4))
    return which, out


def main():
    global SHARED, LEVEL
    clock = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - clock), *a, flush=True)
    S = Scene()
    LEVEL = float(round(S.L.z.mean()))
    T, low, high, at = tiles(S.L)
    step = RANGE / 255
    floor = np.floor((low - BELOW) / step)
    lowest = int(floor.min())
    low = floor * step + BELOW  # whole steps
    SHARED = S, T, low, high, at
    say("%d tiles in sight, the road of one tile differs by up to %.0f m" % (len(T), (high - low).max()))
    H = np.zeros((len(T), TILE, TILE), np.float32)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for which, h in pool.imap_unordered(row, range(ROWS)):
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
    west, south = T.min(0)
    across, along = T.max(0) - T.min(0) + 1
    index = np.zeros((along, across), np.uint16)
    index[T[:, 1] - south, T[:, 0] - west] = np.arange(1, len(T) + 1)
    with open(WORK + "/air.bytes", "wb") as f:
        f.write(b"AIR2" + struct.pack("<6i4f", across, along, west, south, TILE, COPIES, TEXEL, LEVEL, lowest * step, RANGE) + index.tobytes())
        f.write((floor - lowest).astype("<i2").tobytes() + np.concatenate(parts, 1).astype(np.uint8).tobytes())
        size = f.tell()
    say("%.2f MB" % (size / 1e6))


if __name__ == "__main__":
    main()
