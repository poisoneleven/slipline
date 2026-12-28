"""Light on its way through the town: rays that are stopped by walls and roofs, and by leaves where the texture has leaves."""
import multiprocessing
import os

import numpy as np

from export import STEP, UV
from mesh import MATERIALS

LEAF = MATERIALS.index("leaf")
SUN = np.radians([38.0, 128.0])  # height and direction from north, clockwise (SceneLook.cs)
SUN = np.array([np.sin(SUN[1]) * np.cos(SUN[0]), np.cos(SUN[1]) * np.cos(SUN[0]), np.sin(SUN[0])])
DISC = np.radians(0.27)  # the sun is no point: that is what makes shadows soft
_A = np.cross(SUN, (0, 0, 1.0))
_A /= np.linalg.norm(_A)
_B = np.cross(SUN, _A)


def spread(n):
    """n points spread evenly over the unit square (always the same)."""
    i = np.arange(n) + 0.5
    return np.stack([i / n, (i * 0.6180339887498949) % 1.0], 1)


def sun_ways(n):
    """Directions to n places on the sun."""
    q = spread(n)
    r, a = np.sqrt(q[:, 0]) * np.tan(DISC), q[:, 1] * 2 * np.pi
    d = SUN + _A * (r * np.cos(a))[:, None] + _B * (r * np.sin(a))[:, None]
    return (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)


def dome(n):
    """n directions around +z, as densely as light from them counts (cosine)."""
    q = spread(n)
    r, a = np.sqrt(q[:, 0]), q[:, 1] * 2 * np.pi
    return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(np.maximum(1 - q[:, 0], 0))], 1).astype(np.float32)


def turned(ways, normal):
    """The directions of a dome around each normal: (len(normal), len(ways), 3)."""
    n = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    s = np.where(n[:, 2] >= 0, 1.0, -1.0)  # Duff et al. 2017
    a = -1.0 / (s + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    x = np.stack([1 + s * n[:, 0] ** 2 * a, s * b, -s * n[:, 0]], 1)
    y = np.stack([b, s + n[:, 1] ** 2 * a, -n[:, 1]], 1)
    return (ways[None, :, :1] * x[:, None] + ways[None, :, 1:2] * y[:, None] + ways[None, :, 2:] * n[:, None]).astype(np.float32)


class Rays:
    """solid: triangles (n, 3, 3) in metres; leaves: triangles with the corners' places in the leaf texture; cover: its alpha."""

    def __init__(self, solid, leaves, leaf_uv, cover):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh

        self.solid, self.leaf = rtcore_scene.EmbreeScene(), rtcore_scene.EmbreeScene()
        TriangleMesh(self.solid, np.asarray(solid, np.float32))
        TriangleMesh(self.leaf, np.asarray(leaves, np.float32))
        self.uv, self.cover = np.asarray(leaf_uv, np.float32), cover
        for s in (self.solid, self.leaf):  # the first ray builds the search tree
            s.run(np.zeros((1, 3), np.float32), np.array([[0, 0, 1]], np.float32))

    def _leaves(self, start, way, limit, passes=40):
        """The first leaf in each ray's way before "limit": its triangle or -1, and how far away it is."""
        n = len(start)
        hit, far = np.full(n, -1, np.int64), np.full(n, np.inf, np.float32)
        live, gone, o = np.arange(n), np.zeros(n, np.float32), start.copy()
        for _ in range(passes):
            if not len(live):
                break
            r = self.leaf.run(o[live], way[live], np.maximum(limit[live] - gone[live], 1e-4).astype(np.float32), output=True)
            ok = r["primID"] >= 0
            live, p, t, u, v = live[ok], r["primID"][ok], r["tfar"][ok], r["u"][ok], r["v"][ok]
            c = self.uv[p]
            at = c[:, 0] * (1 - u - v)[:, None] + c[:, 1] * u[:, None] + c[:, 2] * v[:, None]
            k = self.cover.shape[0]
            green = self.cover[np.clip(((1 - at[:, 1]) * k).astype(int), 0, k - 1), np.clip((at[:, 0] * k).astype(int), 0, k - 1)]
            hit[live[green]], far[live[green]] = p[green], gone[live[green]] + t[green]
            live, t = live[~green], t[~green]
            gone[live] += t + 1e-3
            o[live] = start[live] + way[live] * gone[live, None]
        return hit, far

    def free(self, start, way, limit=400.0):
        """Whether nothing is in the way."""
        start, way = np.ascontiguousarray(start, np.float32), np.ascontiguousarray(way, np.float32)
        ok = self.solid.run(start, way, np.full(len(start), limit, np.float32), query="OCCLUDED") < 0
        k = np.flatnonzero(ok)
        if len(k):
            hit, _ = self._leaves(start[k], way[k], np.full(len(k), limit, np.float32))
            ok[k[hit >= 0]] = False
        return ok

    def first(self, start, way, limit=900.0):
        """What a ray meets first: 0.. a solid triangle, -1 the sky, -2 - k leaf triangle k; and how far away."""
        start, way = np.ascontiguousarray(start, np.float32), np.ascontiguousarray(way, np.float32)
        r = self.solid.run(start, way, np.full(len(start), limit, np.float32), output=True)
        what, far = r["primID"].astype(np.int64), np.where(r["primID"] >= 0, r["tfar"], limit).astype(np.float32)
        hit, t = self._leaves(start, way, far)
        leaf = hit >= 0
        what[leaf], far[leaf] = -2 - hit[leaf], t[leaf]
        return what, far


def of_town(town, trees, cover):
    """Rays through the workshop's town; trees: which of them stand in it. Returns also whose leaf each leaf triangle is."""
    s = town.solid
    m = s.material == LEAF
    corners = lambda t: (s.pos[t] * STEP).astype(np.float32)
    leaves, uv, owner, wood = [corners(s.tri[m])], [s.uv[s.tri[m]] / UV["leaf"]], [np.full(m.sum(), -1)], []
    for k in trees:
        shape = town.shapes[town.trees[k]["model"]]
        for (name, p), (_, _, mesh) in zip(town.plant(k), shape):
            if name == "leaf":
                leaves.append(p.astype(np.float32))
                uv.append(mesh.uv[mesh.tri] / UV["leaf"])
                owner.append(np.full(len(p), k))
            else:
                wood.append(p.astype(np.float32))
    return Rays(np.concatenate([corners(s.tri[~m])] + wood), np.concatenate(leaves), np.concatenate(uv), cover), np.flatnonzero(~m), np.concatenate(owner)


def share(work, n, chunk=200000, nice=0):
    """work(first, last) for pieces of 0..n on all cores, results in order. Whatever the work needs is taken along from here."""
    global _work
    _work = work
    jobs = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]
    with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
        return pool.starmap(_call, jobs, chunksize=1)


def _call(a, b):
    return _work(a, b)
