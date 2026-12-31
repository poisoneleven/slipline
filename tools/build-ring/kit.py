"""Collects what stands beside the ring as triangles, and gives their corners all that write.py needs.

Heights are the game's (z up), colours tints of 0..1. Sunlight comes from the light map where the ground beside the track has one:
from the place at the foot of a thing, a step towards the sun, so that a rail does not get its own shadow.
"""
import os
import sys

import numpy as np

sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)) + "/../build-town")
from ground import FREE_LIT, key  # noqa: E402
from lap import HEIGHT, OUTER, PIECE, WIDTH, ground  # noqa: E402
from rays import SUN  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])
TO_SUN = SUN[:2] / np.linalg.norm(SUN[:2])


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Kit:
    def __init__(self, lap):
        self.lap = lap
        self.parts = []

    def quads(self, P, uv, colour=(1, 1, 1), N=None, two=False):
        """P: (n, 4, 3), in order round each quad; uv: a rectangle (u0, v0, u1, v1) for all, or (n, 4) of them, or (n, 4, 2), for the
        corners lower left, lower right, upper right, upper left. N: which way they face, (3,), (n, 3) or (n, 4, 3); they are turned
        to face that way. Without it the order of the corners says so. two: seen from both sides."""
        P = np.asarray(P, float).reshape(-1, 4, 3)
        n = len(P)
        if not n:
            return
        uv = np.asarray(uv, float)
        if uv.ndim < 3:
            r = np.broadcast_to(uv, (n, 4))
            uv = r[:, [[0, 1], [2, 1], [2, 3], [0, 3]]]
        uv = np.broadcast_to(uv, (n, 4, 2)).copy()
        own = unit(np.cross(P[:, 1] - P[:, 0], P[:, 3] - P[:, 0]) + np.cross(P[:, 3] - P[:, 2], P[:, 1] - P[:, 2]))
        if N is None:
            N = own
        N = np.asarray(N, float)
        N = np.broadcast_to(N[:, None] if N.ndim == 2 else N, (n, 4, 3)).copy()
        colour = np.asarray(colour, float)
        C = np.broadcast_to(colour[:, None] if colour.ndim == 2 else colour, (n, 4, 3)).copy()
        P = P.copy()
        away = (own * N.mean(1)).sum(1) < 0
        for a in (P, uv, N, C):
            a[away] = a[away][:, ::-1]
        self.parts.append(np.concatenate([P, N, uv, C], -1))
        if two:
            self.parts.append(np.concatenate([P, -N, uv, C], -1)[:, ::-1])

    def box(self, a, b, wide, high, uv, colour=(1, 1, 1), up=UP, ends=True, bottom=True):
        """A bar from a to b (middle of its cross-section): wide across, high along up."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = unit(b - a)
        s = unit(np.cross(d, up))
        u = np.cross(s, d)
        s, u = s * wide / 2, u * high / 2
        q = [(a - s - u, a + s - u, a + s + u, a - s + u), (b - s - u, b + s - u, b + s + u, b - s + u)]
        A, B = q
        faces = [(A[1], B[1], B[2], A[2], s), (B[0], A[0], A[3], B[3], -s), (A[3], A[2], B[2], B[3], u)]
        if bottom:
            faces.append((A[0], A[1], B[1], B[0], -u))
        if ends:
            faces += [(A[0], A[1], A[2], A[3], -d), (B[1], B[0], B[3], B[2], d)]
        self.quads([f[:4] for f in faces], uv, colour, unit([f[4] for f in faces]))

    def post(self, at, high, wide, uv, colour=(1, 1, 1), deep=None, along=(1.0, 0.0)):
        """Upright, from at (its foot)."""
        x = np.append(unit(along), 0)
        at = np.asarray(at, float)
        self.box(at, at + UP * high, wide, deep or wide, uv, colour, up=x, bottom=True)

    def triangles(self):
        """All as (n, 3, 11): position, normal, texture, colour."""
        q = np.concatenate(self.parts)
        t = q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 11)
        size = np.linalg.norm(np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3]), axis=1)
        return t[size > 2e-5]

    def finish(self, sway=0):
        """The keys of the corners, and the piece of the lap each triangle belongs to."""
        L, t = self.lap, self.triangles()
        n = len(t)
        q = t[..., :2].reshape(-1, 2) + TO_SUN * 0.6
        s, u, _ = L.find(q)
        s, u = s.reshape(n, 3), u.reshape(n, 3)
        s = np.where(s - s[:, :1] > L.n / 2, s - L.n, np.where(s - s[:, :1] < -L.n / 2, s + L.n, s))
        middle = s.mean(1) % L.n
        s += (middle - s.mean(1))[:, None]
        row = L.row(middle)
        place = L.texel(s, u, row[:, None]) / [WIDTH, HEIGHT]
        beside = (np.abs(u) < OUTER - 0.4).all(1) & (np.abs(s - middle[:, None]).max(1) < 6)
        # not under a bridge, and not high above the ground: there the light map says nothing about them, the less the lower the sun is
        low = t[..., 2].max(1) - L.surface(middle, np.clip(u.mean(1), -14, 14)) < 1.3
        place[~(beside & low)] = FREE_LIT
        return key(t[..., :3], t[..., 3:6], sway, t[..., 6:8], t[..., 8:11], place), (middle // PIECE).astype(int).clip(0, L.pieces - 1)


def heights(L, xy):
    """The ground as the game has it: the rolled out track near it, the survey elsewhere."""
    xy = np.asarray(xy, float)
    s, u, _ = L.find(xy)
    near = np.abs(u) < 14.5
    z = np.nan_to_num(ground(xy), nan=0.0)
    z[near] = L.surface(s[near], u[near])
    return z
