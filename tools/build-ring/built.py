"""The buildings along the ring, and the Nürburg on its hill.

    built.py read        takes the buildings out of the survey's files (geo/geb3dlo) once: work/lod2.pkl
    built.py             writes work/houses.npz: the walls with the town's pictures (tri, piece), the roofs, which are drawn with the
                         ground (roof, roof_piece); and work/buildings.pkl for the light

Walls, heights and roofs are those of the official 3D building model; windows, doors and colours are made up (build-town/houses.py).
Only buildings that can be seen from the track are built, and those far away without windows. The castle comes from the surface
model, in steps like a contour map.
"""
import glob
import multiprocessing
import os
import pickle
import sys

import numba
import numpy as np
import shapely
import shapely.geometry as sg
from scipy.ndimage import median_filter

from ground import FLAT, TILES
from kit import FREE_LIT, heights, key, unit
from lap import LEVEL, ORIGIN, PIECE, lap
from survey import WORK, height

import atlas  # noqa: E402  (build-town, by way of kit)
import houses  # noqa: E402
import solids_official as official  # noqa: E402
from mesh import Bag, triangulate  # noqa: E402

SIGHT = 700.0          # what is farther from the camera belongs to the country far around (m)
CASTLE = np.array([-96.6, -1821.5])
STONE = np.array([0.60, 0.55, 0.48])


# ------------------------------------------------------------------------------------ out of the survey's files


def _read(f):
    official.E0, official.N0 = ORIGIN
    official.glob = type("glob", (), {"glob": staticmethod(lambda *a, **k: [f])})
    return official.read()


def read():
    files = sorted(glob.glob(WORK + "/geo/geb3dlo/*.gml"))
    with multiprocessing.Pool(4) as pool:
        parts = pool.map(_read, files, chunksize=1)
    out, seen = [], set()
    for g, d in (b for p in parts for b in p):
        k = round(g.centroid.x, 1), round(g.centroid.y, 1), round(g.area, 1), round(min(r[:, 2].min() for r in d["roofs"]), 1)
        if k not in seen:
            seen.add(k)
            out.append((g, d))
    pickle.dump(out, open(WORK + "/lod2.pkl", "wb"))
    print("%d buildings in %d files" % (len(out), len(files)))


# ------------------------------------------------------------------------------------ what can be seen


@numba.njit(parallel=True, fastmath=True)
def _nearest(cam, b, top, x0, y0, far):
    best = np.full(len(b), 1e9)
    for i in numba.prange(len(b)):
        for c in range(len(cam)):
            dx, dy, dz = b[i, 0] - cam[c, 0], b[i, 1] - cam[c, 1], b[i, 2] - cam[c, 2]
            d = (dx * dx + dy * dy) ** 0.5
            if d > far or d >= best[i]:
                continue
            n, free, own = int(d / 5) + 1, True, (b[i, 3] ** 0.5) * 0.6 + 4
            for k in range(2, n):
                t = k / n
                if d * (1 - t) < own:
                    break
                x, y = int((cam[c, 0] + dx * t - x0) / 4), int((cam[c, 1] + dy * t - y0) / 4)
                if 0 <= x < top.shape[1] and 0 <= y < top.shape[0] and top[y, x] > cam[c, 2] + dz * t:
                    free = False
                    break
            if free:
                best[i] = d
    return best


def nearest(L, buildings, far=1600.0):
    """From how near each building is seen from the track, over hills and woods (m); 1e9 if from nowhere."""
    C = np.load(WORK + "/land.npz")
    z = C["z"] - LEVEL
    top = np.nan_to_num(np.where(C["wood"] > 0.45, z + C["tall"] * 0.85, z), nan=-500).astype(np.float32)
    s = np.arange(0, L.n, 16)
    cam = np.c_[L.p[s] - L.along[s] * 8, L.z[s] + 3.8]
    b = np.array([[g.centroid.x, g.centroid.y, max(r[:, 2].max() for r in d["roofs"]) - LEVEL - 0.7, g.area] for g, d in buildings])
    return _nearest(cam, b, top, float(C["x0"] - ORIGIN[0]), float(C["y0"] - ORIGIN[1]), far)


# ------------------------------------------------------------------------------------ building


class Ground:
    def __init__(self, L):
        self.L = L

    def ground(self, x, y):
        return heights(self.L, np.stack([np.asarray(x, float), np.asarray(y, float)], -1))


def plain(bag, s, rng):
    """A building far away: its walls and roofs, without windows."""
    wall = houses.tint(rng, houses.pick(rng, houses.WALLS))
    cell = atlas.uv("attic", 4)
    for r in s.walls:
        n = houses.newell(r)
        if abs(n[2]) > 0.5:
            continue
        u = unit([-n[1], n[0], 0.0])
        t = triangulate(sg.Polygon(np.c_[r @ u, r[:, 2]]).buffer(0))
        if len(t):
            q = t.reshape(-1, 2)
            o = r[0] - u * (r[0] @ u)
            P = np.c_[o[0] + u[0] * q[:, 0], o[1] + u[1] * q[:, 0], q[:, 1]]
            bag.add("atlas", P.reshape(-1, 3, 3), np.broadcast_to(cell[:2], (len(t), 3, 2)), wall, 1.0, np.broadcast_to(n, (len(t), 3)))
    roof = houses.tint(rng, houses.pick(rng, houses.ROOFS), 0.08)
    for r in s.roofs:
        n = houses.newell(r)
        n = n if n[2] > 0 else -n
        if n[2] < 0.08:
            continue
        t = triangulate(sg.Polygon(r[:, :2]).buffer(0))
        if len(t):
            q = t.reshape(-1, 2)
            P = np.c_[q, (n @ r.mean(0) - q @ n[:2]) / n[2]]
            bag.add("paving" if n[2] > 0.975 else "roof", P.reshape(-1, 3, 3), None, roof if n[2] <= 0.975 else (0.5, 0.5, 0.49), 1.0, np.broadcast_to(n, (len(t), 3)))


def castle(bag, shape):
    """The ruin: walls and towers as steps of the surface model, and the round keep, 23 m high."""
    from skimage.measure import find_contours

    x0, y0, x1, y1 = np.round(shape.buffer(6).bounds)
    x, y = np.arange(x0, x1, 1.0) + 0.5, np.arange(y0, y1, 1.0) + 0.5
    X, Y = np.meshgrid(x, y)
    z = height("dom1", X + ORIGIN[0], Y + ORIGIN[1]) - LEVEL
    z[~shapely.contains_xy(shape.buffer(1.0), X, Y)] = 0
    keep = np.hypot(X - CASTLE[0], Y - CASTLE[1]) < 8
    z[keep] = np.median(z[(np.hypot(X - CASTLE[0], Y - CASTLE[1]) < 14) & ~keep])
    z = median_filter(z, 3)
    steps = np.array([664, 668, 671, 674, 676.5, 679, 681.5, 684]) - LEVEL
    cell = atlas.uv("attic", 9)
    base = 655.0 - LEVEL
    for i, a in enumerate(steps):
        top = (a + steps[i + 1]) / 2 if i + 1 < len(steps) else a + 1.2
        rings = [sg.Polygon(np.c_[x0 + 0.5 + c[:, 1], y0 + 0.5 + c[:, 0]]).buffer(0) for c in find_contours(np.pad(z, 1), a) if len(c) > 8]
        rings = [sg.Polygon(np.asarray(r.exterior.coords) - (1, 1)) for q in rings for r in getattr(q, "geoms", [q]) if r.area > 5]
        area = sg.Polygon()
        for r in sorted(rings, key=lambda r: -r.area):  # a ring inside another one is a yard
            area = area.symmetric_difference(r)
        area = area.simplify(0.7)
        for g in getattr(area, "geoms", [area]):
            if g.is_empty:
                continue
            g = sg.polygon.orient(g)
            for ring in [g.exterior, *g.interiors]:
                c = np.asarray(ring.coords)
                A, B = c[:-1], c[1:]
                h = lambda q, v: np.c_[q, np.full(len(q), v)]
                bag.quads("atlas", h(A, base), h(B, base), h(B, top), h(A, top), [[(cell[0], cell[1]), (cell[2], cell[1]), (cell[2], cell[3]), (cell[0], cell[3])]], tuple(STONE))
            t = triangulate(g)
            if len(t):
                bag.add("paving", np.concatenate([t, np.full(t.shape[:2] + (1,), top)], -1), None, tuple(STONE * (1.0 if i > 1 else 0.85)), 1.0, np.broadcast_to([0, 0, 1.0], (len(t), 3)))
        base = top - 0.5
    a = np.linspace(0, 2 * np.pi, 17)
    for r, lo, hi in ((5.3, 672.0, 696.2), (5.9, 695.4, 698.4)):
        c = CASTLE + np.c_[np.cos(a), np.sin(a)] * r
        h = lambda q, v: np.c_[q, np.full(len(q), v - LEVEL)]
        bag.quads("atlas", h(c[:-1], lo), h(c[1:], lo), h(c[1:], hi), h(c[:-1], hi), [[(cell[0], cell[1]), (cell[2], cell[1]), (cell[2], cell[3]), (cell[0], cell[3])]], tuple(STONE * 0.95))
        t = triangulate(sg.Polygon(c[:-1]))
        bag.add("paving", np.concatenate([t, np.full(t.shape[:2] + (1,), hi - LEVEL)], -1), None, tuple(STONE * 0.8), 1.0, np.broadcast_to([0, 0, 1.0], (len(t), 3)))


def main():
    import random

    L = lap()
    B = pickle.load(open(WORK + "/lod2.pkl", "rb"))
    near = nearest(L, B)
    walls, roofs = [], []

    def take(bag, piece):
        """What the bag holds; piece: of the lap, for places."""
        t = bag.triangles("atlas")
        if len(t):
            walls.append((key(t[..., :3], t[..., 3:6], 0, t[..., 6:8], t[..., 8:11], np.broadcast_to(FREE_LIT, t.shape[:2] + (2,))), piece(t)))
        for kind, name in ((TILES, "roof"), (FLAT, "paving")):
            t = bag.triangles(name)
            if len(t):
                roofs.append((key(t[..., :3], t[..., 3:6], kind, np.zeros(t.shape[:2] + (2,)), t[..., 8:11], np.broadcast_to(FREE_LIT, t.shape[:2] + (2,))), piece(t)))

    is_castle = np.array([np.hypot(*(np.asarray(g.centroid.coords[0]) - CASTLE)) < 14 and g.area > 1000 for g, _ in B])
    chosen = [b for b, n, c in zip(B, near, is_castle) if n < SIGHT and not c]
    solids = official.solids(chosen, Ground(L))
    bag = Bag()
    builder = houses.Builder(bag, None, {"p": L.p[::4]}, solids, None, seed=11, deep=0)  # windows are painted on the walls
    group = lambda t: (L.tree.query(t[..., :2].mean(1))[1] // PIECE).astype(int)
    count = [0, 0]
    for i, s in enumerate(solids):
        d = builder.loop_tree.query(np.asarray(s.outline.centroid.coords[0]))[0]
        if d < 420:
            builder.one(i, s, d < 90)
            count[0] += 1
        else:
            plain(bag, s, random.Random(i))
            count[1] += 1
    take(bag, group)
    # what is seen from far away only, and the castle, belongs to the country far around, which is always drawn
    bag = Bag()
    far = [b for b, n, c in zip(B, near, is_castle) if SIGHT <= n < 1600 and not c and b[0].area > 70]
    for i, s in enumerate(official.solids(far, Ground(L))):
        plain(bag, s, random.Random(5000 + i))
    castle(bag, next(g for (g, _), c in zip(B, is_castle) if c))
    take(bag, lambda t: np.full(len(t), L.pieces))
    out = {}
    for name, parts in (("", walls), ("roof", roofs)):
        out[name + "_piece" if name else "piece"] = np.concatenate([p for _, p in parts])
        out[name or "tri"] = np.concatenate([k for k, _ in parts])
    np.savez(WORK + "/houses.npz", **out)
    always = [int((out[k] == L.pieces).sum()) for k in ("piece", "roof_piece")]
    print("%d buildings with windows, %d without, %d far away and the castle: %d triangles of walls, %d of roofs, of them always drawn %d and %d" % (*count, len(far), len(out["tri"]), len(out["roof"]), *always))
    pickle.dump([(b[0], b[1]) for b in chosen], open(WORK + "/buildings.pkl", "wb"))


if __name__ == "__main__":
    read() if sys.argv[1:] == ["read"] else main()
