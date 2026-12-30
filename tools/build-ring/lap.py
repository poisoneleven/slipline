"""The finished course as everything else needs it, in the game's own coordinates: metres east, north and up from ORIGIN."""
import functools
import os

import numpy as np
from scipy.spatial import cKDTree

from survey import WORK, frame, height

ORIGIN = np.array([354500.0, 5581000.0])
LEVEL = 330.0        # height above the sea that counts as 0 (m)
ACROSS = np.arange(-30, 31) * 0.5  # places across the track where its height is known (m, left is positive)

# How the track is rolled out in the light map: rows of a picture, each with an equal part of the lap.
WIDTH, ROWS, MARGIN = 4096, 21, 48   # texels; rows; texels at both ends of a row, where the road already goes on
INNER, OUTER, INNER_TEXELS, OUTER_TEXELS = 6.0, 14.6, 6.0, 3.0  # m from the middle; texels per metre
STRIP = int(np.ceil(INNER * INNER_TEXELS + (OUTER - INNER) * OUTER_TEXELS)) + 2  # half a row
RAMP = 16            # the last rows: from dark to bright, for places that need no picture
HEIGHT = 2 * STRIP * ROWS + RAMP
PIECE = 64           # m of the lap that are drawn or not drawn together


class Lap:
    def __init__(self):
        c, r = np.load(WORK + "/course.npz"), np.load(WORK + "/relief.npz")
        self.p, self.half, self.k = c["p"] - ORIGIN, c["half"], c["k"]
        self.n = len(self.p)
        self.heading = c["heading"]                       # without jumps
        self.turns = np.round((self.heading[-1] - self.heading[0]) / (2 * np.pi)) * 2 * np.pi
        self.along, self.left = frame(self.p)
        self.z = r["z"] - LEVEL
        self.profile, self.reach, self.bridges, self.ring = r["profile"], r["reach"], r["bridges"], r["ring"]
        self.rows = STRIP + 2 * STRIP * np.arange(ROWS)   # texel row of the middle of the road
        self.pieces = int(np.ceil(self.n / PIECE))
        self.tree = cKDTree(self.p)

    def _split(self, s):
        s = np.asarray(s, float)
        i = np.floor(s).astype(int)
        return i % self.n, (i + 1) % self.n, s - i

    def pick(self, v, s):
        """A number of every metre, between the metres too."""
        i, j, t = self._split(s)
        return v[i] * (1 - t) + v[j] * t

    def place(self, s, u):
        """Where the point u metres to the left of the middle lies at metre s."""
        i, j, t = self._split(s)
        t, u = t[..., None], np.asarray(u, float)[..., None]
        return (self.p[i] + self.left[i] * u) * (1 - t) + (self.p[j] + self.left[j] * u) * t

    def aside(self, s, u):
        """Height above the middle of the road, u metres to the left of it."""
        i, j, t = self._split(s)
        f = np.clip((np.asarray(u, float) - ACROSS[0]) / 0.5, 0, len(ACROSS) - 1.001)
        a = f.astype(int)
        w = f - a
        row = lambda k: self.profile[k, a] * (1 - w) + self.profile[k, a + 1] * w
        return row(i) * (1 - t) + row(j) * t

    def surface(self, s, u):
        return self.pick(self.z, s) + self.aside(s, u)

    def point(self, s, u):
        s, u = np.broadcast_arrays(np.asarray(s, float), np.asarray(u, float))
        return np.concatenate([self.place(s, u), self.surface(s, u)[..., None]], -1)

    def normal(self, s, u, e=0.75):
        """Which way the surface faces."""
        s, u = np.broadcast_arrays(np.asarray(s, float), np.asarray(u, float))
        a = self.point(s + e, u) - self.point(s - e, u)
        b = self.point(s, np.minimum(u + e, ACROSS[-1])) - self.point(s, np.maximum(u - e, ACROSS[0]))
        n = np.cross(a, b)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def find(self, xy, limit=np.inf):
        """Metre of the lap and metres to the left of it for places near it: (s, u, distance)."""
        xy = np.asarray(xy, float)
        d, i = self.tree.query(xy, distance_upper_bound=limit)
        ok = np.isfinite(d)
        j = np.where(ok, i, 0)
        e = xy - self.p[j]
        along = np.clip((e * self.along[j]).sum(-1), -1, 1)
        return np.where(ok, j + along, np.nan), np.where(ok, (e * self.left[j]).sum(-1), np.nan), d

    def row(self, s):
        return np.minimum((np.asarray(s) * ROWS / self.n).astype(int), ROWS - 1)

    def texel(self, s, u, row):
        """Where a place on the rolled out track lies in the light map (texels); s may lie a little outside of its row."""
        u = np.asarray(u, float)
        near = np.clip(u, -INNER, INNER)
        x = MARGIN + (s - row * self.n / ROWS) * (WIDTH - 2 * MARGIN) * ROWS / self.n
        return np.stack(np.broadcast_arrays(x, self.rows[row] + near * INNER_TEXELS + (u - near) * OUTER_TEXELS), -1)


@functools.lru_cache(None)
def lap():
    return Lap()


def ground(xy):
    """The terrain at any place, in the game's coordinates (nan where the survey has not been fetched)."""
    xy = np.asarray(xy, float) + ORIGIN
    return height("dgm1", xy[..., 0], xy[..., 1]).astype(float) - LEVEL
