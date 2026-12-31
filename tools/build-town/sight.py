"""What can be seen from the lap: the game draws nothing else (occlusion culling).

The lap is cut into slices of 8 m. From places all over the space the driving camera can reach in a slice (across the road as
far as room.py lets it, as high as its nearest and farthest setting put it), rays go out in all directions, more of them
towards the horizon, where things are small. What they meet first can be seen. From there, rays towards the sun find what
casts a shadow on it. Trees, hedges and fences have holes, so they hide nothing: each of them is looked for with rays of its own.

    sight.py work/town.bytes work/sight.npz [seed]

A second run with another seed looks from other places in other directions; what it finds is added (about 6 minutes each on
four cores). What was found in another town.bytes is thrown away. chapters.py puts together from this what the game draws where.
"""
import multiprocessing
import os
import sys
import time
import zlib

import numpy as np

from export import STEP
from mesh import MATERIALS
from read import Town

SLICE = 8.0  # m
CAMERAS = 12  # per slice
LOW, HIGH = 2.8, 5.2  # the camera above the road (m): ChaseCamera.cs
NEAR = 110.0  # shadows are drawn up to 100 m away (SceneLook.cs)
FAR = 700.0  # the camera sees no farther
POINTS = 16  # places on a tree, hedge or fence that are looked for
CELL = 4.0  # hedges and fences are cut into pieces of this size (m)
SUN = np.radians([38.0, 128.0])  # height and direction from north, clockwise (SceneLook.cs)
SUN = np.array([np.sin(SUN[1]) * np.cos(SUN[0]), np.cos(SUN[1]) * np.cos(SUN[0]), np.sin(SUN[0])], np.float32)
LEAF = MATERIALS.index("leaf")


def directions():
    up = np.radians(np.r_[np.arange(-60, -8, 0.8), np.arange(-8, 10, 0.16), np.arange(10, 35, 0.7)])
    a, e = np.meshgrid(np.radians(np.arange(0, 360, 0.22)), up)
    return a.ravel().astype(np.float32), e.ravel().astype(np.float32)


def cameras(lap, s0, s1, count, rng):
    """Places the camera can be while it is beside metre s0 to s1 of the lap: half of them as far left or right as it gets."""
    n, out = len(lap["x"]), []
    for k in range(count):
        s = s0 + (k + rng.random()) / count * (s1 - s0)
        i, f = int(np.floor(s)), s - np.floor(s)
        at = lambda a: a[i % n] * (1 - f) + a[(i + 1) % n] * f
        left, right = lap["half"][i % n] + lap["tallL"][i % n] - 0.6, -(lap["half"][i % n] + lap["tallR"][i % n] - 0.6)
        side = [left * rng.uniform(0.93, 1), right * rng.uniform(0.93, 1), rng.uniform(0, left), rng.uniform(right, 0)][k % 4]
        high = [LOW, HIGH, rng.uniform(LOW, HIGH)][k % 3]
        h = lap["heading"][i % n]
        out.append((at(lap["x"]) - np.sin(h) * side, at(lap["y"]) + np.cos(h) * side, at(lap["z"]) + high))
    return np.array(out, np.float32)


class Scene:
    """The solid part of the town for rays. Like the game it shows every surface from its front only."""

    def __init__(self, town):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh

        self.ids = np.flatnonzero(town.solid.material != LEAF)
        v = (town.solid.pos * STEP)[town.solid.tri[self.ids]].astype(np.float32)
        self.scene = rtcore_scene.EmbreeScene()
        TriangleMesh(self.scene, v)
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        self.normal = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def first(self, start, way, front, limit=None, passes=6):
        """The first triangle each ray meets from its front (or from behind), -1 if none, and how far away it is."""
        n = len(start)
        hit, far = np.full(n, -1, np.int64), np.full(n, np.inf, np.float32)
        live, gone, o = np.arange(n), np.zeros(n, np.float32), start.copy()
        for _ in range(passes):
            if not len(live):
                break
            r = self.scene.run(o[live], way[live], output=True) if limit is None else self.scene.run(o[live], way[live], np.maximum(limit - gone[live], 1e-3).astype(np.float32), output=True)
            ok = r["primID"] >= 0
            live, p, t = live[ok], r["primID"][ok], r["tfar"][ok]
            turned = np.einsum("ij,ij->i", self.normal[p], way[live])
            good = turned < 0 if front else turned > 0
            hit[live[good]], far[live[good]] = p[good], gone[live[good]] + t[good]
            live, t = live[~good], t[~good]
            gone[live] += t + 2e-3
            o[live] = start[live] + way[live] * gone[live, None]
        return hit, far

    def free(self, a, b, short):
        """Whether nothing solid stands between a and b; the last bit of the way does not count."""
        d = b - a
        length = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        return self.scene.run(np.ascontiguousarray(np.broadcast_to(a, d.shape), np.float32), (d / length[:, None]).astype(np.float32), (length - short).astype(np.float32), query="OCCLUDED") < 0, length


def pieces(town):
    """Hedges, railings and fences in pieces: their triangles, and to which piece each belongs."""
    leaf = np.flatnonzero(town.solid.material == LEAF)
    c = town.solid.pos[town.solid.tri[leaf]].mean(1) * STEP
    q = np.floor(c / CELL).astype(np.int64)
    q -= q.min(0)
    _, piece = np.unique((q[:, 0] * 100000 + q[:, 1]) * 1000 + q[:, 2], return_inverse=True)
    return leaf, piece


def things(town, scene, rng):
    """Everything with holes, trees first: points on it, its middle and reach, where its shadow falls, and what shades it."""
    leaf, piece = pieces(town)
    planted = [np.concatenate([p for _, p in town.plant(k)]) for k in range(len(town.trees))]
    v = np.concatenate(planted + [(town.solid.pos * STEP)[town.solid.tri[leaf]]])
    owner = np.r_[np.repeat(np.arange(len(planted)), [len(p) for p in planted]), len(planted) + piece]
    n, order = owner.max() + 1, np.argsort(owner, kind="stable")
    v, owner = v[order], owner[order]
    cum = np.cumsum(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) / 2 + 1e-6)
    at = np.searchsorted(owner, np.arange(n + 1))
    lo, hi = np.r_[0, cum][at[:-1]], np.r_[0, cum][at[1:]]
    who = np.repeat(np.arange(n), POINTS)
    pick = np.searchsorted(cum, (lo[:, None] + (np.arange(POINTS) + rng.random((n, POINTS))) / POINTS * (hi - lo)[:, None]).ravel())
    pick = np.clip(pick, at[who], at[who + 1] - 1)
    a, b = np.sqrt(rng.random(len(pick)))[:, None], rng.random(len(pick))[:, None]
    t = v[pick]
    points = (t[:, 0] * (1 - a) + t[:, 1] * (a * (1 - b)) + t[:, 2] * (a * b)).astype(np.float32)
    low, high = np.minimum.reduceat(v.min(1), at[:-1]), np.maximum.reduceat(v.max(1), at[:-1])
    way = np.broadcast_to(SUN, points.shape).copy()
    hit, far = scene.first(points, -way, True, 90.0)
    fall = np.where((hit >= 0)[:, None], points - SUN * np.minimum(far, 90)[:, None] + scene.normal[np.maximum(hit, 0)] * 0.02, 0)
    shade, _ = scene.first(points, way, False, 90.0)
    return {
        "points": points.reshape(n, POINTS, 3), "middle": ((low + high) / 2).astype(np.float32), "reach": (np.linalg.norm(high - low, axis=1) / 2).astype(np.float32),
        "fall": fall.reshape(n, POINTS, 3).astype(np.float32), "falls": (hit >= 0).reshape(n, POINTS), "shade": shade.reshape(n, POINTS).astype(np.int64),
    }


def _start(path, soft, seed):
    global town, scene, soft_, turn, up, base
    town = Town(path)
    scene, soft_, base = Scene(town), soft, seed
    turn, up = directions()


def _slice(i):
    """Solid triangles in sight, those that cast shadows in sight, and the same for the things with holes."""
    rng = np.random.default_rng((base, i))
    places, seen, cast = cameras(town.lap, i * SLICE, (i + 1) * SLICE, CAMERAS, rng), [], []
    for c in places:
        a, e = turn + np.float32(rng.uniform(0, 0.01)), up + np.float32(rng.uniform(0, 0.002))
        way = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1).astype(np.float32)
        hit, far = scene.first(np.broadcast_to(c, way.shape).copy(), way, True)
        seen.append(np.unique(hit[hit >= 0]))
        lit = np.flatnonzero((hit >= 0) & (far < NEAR))
        lit = lit[rng.random(len(lit)) < 0.3]
        lit = lit[scene.normal[hit[lit]] @ SUN > -0.05]  # what is turned away from the sun is dark anyway
        p = c + way[lit] * far[lit, None] + scene.normal[hit[lit]] * 0.01
        s, _ = scene.first(p.astype(np.float32), np.broadcast_to(SUN, (len(p), 3)).copy(), False, 80.0)
        cast.append(np.unique(s[s >= 0]))
    # anywhere on the road, the car can be in the shadow as well
    n = town.length
    for s in np.arange(i * SLICE, (i + 1) * SLICE, 1.0):
        j = int(s) % n
        for side in np.linspace(-1, 1, 5) * (town.lap["half"][j] + 0.5):
            p = np.array([(town.lap["x"][j] - np.sin(town.lap["heading"][j]) * side, town.lap["y"][j] + np.cos(town.lap["heading"][j]) * side, town.lap["z"][j] + z) for z in (0.3, 0.9, 1.5)], np.float32)
            s, _ = scene.first(p, np.broadcast_to(SUN, (3, 3)).copy(), False, 80.0)
            cast.append(np.unique(s[s >= 0]))
    middle, reach = soft_["middle"], soft_["reach"]
    away = np.linalg.norm(middle[:, :2] - places.mean(0)[:2], axis=1) - reach

    def look(todo, points, valid, short, limit):
        found = np.zeros(len(middle), bool)
        for c in places:
            if not len(todo):
                break
            free, length = scene.free(c, points[todo].reshape(-1, 3), short)
            ok = (free & (length < limit) & (valid[todo].ravel() if valid is not None else True)).reshape(-1, POINTS).any(1)
            found[todo[ok]] = True
            todo = todo[~ok]
        return found

    soft = np.flatnonzero(look(np.flatnonzero(away < FAR), soft_["points"], None, 0.02, FAR + 20))
    shades = look(np.flatnonzero(away < NEAR + 60), soft_["fall"], soft_["falls"], 0.03, NEAR)
    near = soft[away[soft] < NEAR]
    shades[near] = True
    for j in near:  # what shades it
        w = middle - middle[j]
        t = w @ SUN
        shades[(t > 0) & (t < 40) & (np.linalg.norm(w - t[:, None] * SUN, axis=1) < (reach + reach[j]) * 0.8)] = True
    more = soft_["shade"][near]
    cast = np.unique(np.concatenate(cast + [more[more >= 0]])).astype(np.int64)
    return i, scene.ids[np.unique(np.concatenate(seen))], scene.ids[cast], soft, np.flatnonzero(shades)


NAMES = ("seen", "cast", "soft", "softcast")


def load(path):
    """Per slice of the lap and name: the sorted numbers of triangles, or of things with holes."""
    d = np.load(path)
    return {k: np.split(d[k], d[k + "_at"][1:-1]) for k in NAMES}


def stamp(source):
    """Tells one town from another: the numbers of the triangles are only good for the one they were found in."""
    with open(source, "rb") as f:
        return zlib.crc32(f.read())


def save(path, sight, town):
    out = {"town": town}
    for k in NAMES:
        out[k] = np.concatenate(sight[k]).astype(np.int32)
        out[k + "_at"] = np.r_[0, np.cumsum([len(a) for a in sight[k]])]
    np.savez_compressed(path, **out)


def main(source, target, seed=1):
    t = time.time()
    town = Town(source)
    soft = things(town, Scene(town), np.random.default_rng(seed))
    n = int(np.ceil(town.length / SLICE))
    print("%d slices, %d trees, %d pieces of hedges and fences" % (n, len(town.trees), len(soft["reach"]) - len(town.trees)), flush=True)
    del town
    found = {k: [None] * n for k in NAMES}
    with multiprocessing.get_context("spawn").Pool(initializer=_start, initargs=(source, soft, seed)) as pool:
        for j, (i, *r) in enumerate(pool.imap_unordered(_slice, range(n), chunksize=2)):
            for k, a in zip(NAMES, r):
                found[k][i] = a
            if j % 100 == 99:
                print("%d slices, %.0f s" % (j + 1, time.time() - t), flush=True)
    if os.path.exists(target) and np.load(target).get("town") == stamp(source):
        old, new = load(target), 0
        for k in NAMES:
            for i in range(n):
                both = np.union1d(old[k][i], found[k][i])
                new += (len(both) - len(old[k][i])) if k == "seen" else 0
                found[k][i] = both
        print("%.2f %% more in sight than was known" % (100 * new / sum(len(a) for a in old["seen"])))
    save(target, found, stamp(source))
    print("%.0f s; per slice in sight: %d solid triangles, %d things with holes; casting shadows: %d and %d (medians)" % (time.time() - t, *(np.median([len(a) for a in found[k]]) for k in ("seen", "soft", "cast", "softcast"))))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
