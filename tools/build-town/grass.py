"""Where grass stands up along the lap (procedural instancing).

The game grows the blades itself, thousands in one draw call: Shaders/Grass.hlsl works out where each one stands, how tall it is
and which way it leans. What it needs to know is written here: the lawns are cut into squares, 1 m wide where the camera gets
close and 2 m wide farther away, and each of them says which of its 8 x 8 parts are lawn with nothing on it, which of them lie in
the sun, how high and how steep the ground is, its tint and the light from around. Squares that can't be seen from the lap are
left out.

    grass.py work/town.bytes work/light.npz target/grass.bytes

The file (little-endian): "GRS1"; int32 length of a slice of the lap (m), slices, near squares, all squares; float32 x, y, z of the
corner everything is counted from; for each size (near, far), side (left, right) and slice: int32 first square; int32 end. Then
32 bytes for each square, eight points of a picture with four bytes each:
  x, y (uint16, m) | z (uint16, cm), slope to the east and north (128 = flat, 1/100) | tint (sRGB), size (m) |
  light from around (square root, 1.6 = 255), how much of it is meadow with flowers |
  8 rows of 8 bits from south to north: lawn | 8 rows: in the sun
"""
import struct
import sys
import time

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from export import STEP
from light import RANGE
from mesh import MATERIALS
from rays import LEAF, SUN, share
from read import Town

REACH = 46.0  # blades are drawn up to this distance (m): Grass.hlsl
CLOSE = 22.0  # squares the camera gets closer to than this are 1 m wide
SLICE = 8     # m of the lap
EYE = 3.84    # height of the camera (ChaseCamera.cs)
AGAIN = 60    # a street the lap takes twice: its lawns count for both times


class Scenes:
    def __init__(self, town, known):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh

        s = town.solid
        self.ids = np.flatnonzero(s.material == MATERIALS.index("grass"))
        self.known = np.zeros(len(s.tri) + 1, bool)  # triangles light.py knows, because they can be seen
        self.known[known] = True
        v = (s.pos[s.tri] * STEP).astype(np.float32)
        self.lawn, self.all, self.walls = (rtcore_scene.EmbreeScene() for _ in range(3))
        TriangleMesh(self.lawn, v[self.ids])
        TriangleMesh(self.all, v)
        TriangleMesh(self.walls, v[s.material != LEAF])


def parts(x, y, size):
    """The middles of the 8 x 8 parts of squares whose south-west corners are at x, y."""
    k = (np.arange(8) + 0.5) / 8 * size
    return np.stack([np.repeat(x, 64) + np.tile(k, 8 * len(x)), np.repeat(y, 64) + np.tile(np.repeat(k, 8), len(x))], 1)


def ground(S, p):
    """Which triangle of the lawn lies under each place, how high it is, and whether nothing stands on it there."""
    def work(a, b):
        n = b - a
        o = np.concatenate([p[a:b], np.full((n, 1), 900.0)], 1).astype(np.float32)
        r = S.lawn.run(o, np.tile(np.float32([[0, 0, -1]]), (n, 1)), output=1)
        hit, z = r["primID"].astype(np.int64), 900.0 - r["tfar"]
        tri = np.where(hit >= 0, S.ids[hit], -1)
        k = np.flatnonzero(S.known[tri] & (tri >= 0))
        tri[~S.known[tri]] = -1
        o = np.concatenate([p[a:b][k], z[k, None] + 0.02], 1).astype(np.float32)
        # 60 cm of air above, and nothing under the lawn's skin that reaches up a little farther on
        shut = S.all.run(o, np.tile(np.float32([[0, 0, 1]]), (len(k), 1)), np.full(len(k), 0.6, np.float32), query="OCCLUDED") >= 0
        tri[k[shut]] = -1
        return tri, z
    out = share(work, len(p), 200000)
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def nearest_view(S, lap, p):
    """How close the camera gets to each place while seeing it (999: never)."""
    k = np.arange(0, len(lap["x"]), 4)
    h, at = lap["heading"][k], np.stack([lap["x"][k], lap["y"][k], lap["z"][k] + EYE], 1)
    eyes = np.concatenate([at + np.stack([-np.sin(h) * s, np.cos(h) * s, 0 * h], 1) for s in (-3.5, 0.0, 3.5)]).astype(np.float32)
    tree = cKDTree(eyes[:, :2])

    def work(a, b):
        best = np.full(b - a, 999.0)
        near = tree.query_ball_point(p[a:b, :2], REACH)
        n = np.array([len(q) for q in near])
        who, eye = np.repeat(np.arange(b - a), n), np.concatenate([np.asarray(q, np.int64) for q in near]) if n.sum() else np.zeros(0, np.int64)
        for lift in (0.15, 0.6):  # over a low wall or a kerb the tips show first
            o = p[a:b][who] + [0, 0, lift]
            w = eyes[eye] - o
            far = np.linalg.norm(w, axis=1)
            free = S.walls.run(o.astype(np.float32), (w / far[:, None]).astype(np.float32), (far - 0.05).astype(np.float32), query="OCCLUDED") < 0
            np.minimum.at(best, who[free], far[free])
        return (best,)
    return np.concatenate([o[0] for o in share(work, len(p), 4000)])


class Light:
    """What light.py found out about the lawns: the sun's share, light from around."""

    def __init__(self, path):
        z = np.load(path)
        self.picture, self.place, self.around, self.tri = z["picture"].astype(np.float32) / 255, z["place"], z["around"], z["tri"]

    def at(self, town, tri, p):
        s = town.solid
        row = np.searchsorted(self.tri, tri)
        assert (self.tri[row] == tri).all()
        c = s.pos[s.tri[tri]].astype(float) * STEP
        a, b, q = c[:, 1, :2] - c[:, 0, :2], c[:, 2, :2] - c[:, 0, :2], p - c[:, 0, :2]
        det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        u, v = (q[:, 0] * b[:, 1] - q[:, 1] * b[:, 0]) / det, (a[:, 0] * q[:, 1] - a[:, 1] * q[:, 0]) / det
        w = np.clip(np.stack([1 - u - v, u, v], 1), 0, 1)[..., None]
        place = (self.place[row] * w).sum(1)
        h, wd = self.picture.shape
        sun = map_coordinates(self.picture, [place[:, 1] * h - 0.5, place[:, 0] * wd - 0.5], order=1, mode="nearest")
        return sun, (self.around[row] * w).sum(1), (s.colour[s.tri[tri]][..., :3] * w).sum(1)


def passes(lap, p):
    """For each place the metres of the lap where it is passed: (which place, metre, distance)."""
    tree = cKDTree(np.stack([lap["x"], lap["y"]], 1))
    who, at, far = [], [], []
    xy, n = np.stack([lap["x"], lap["y"]], 1), len(lap["x"])
    for i, q in enumerate(tree.query_ball_point(p[:, :2], REACH)):
        q = np.sort(np.asarray(q))
        if not len(q):
            continue
        cut = np.flatnonzero(np.diff(q) > AGAIN) + 1
        groups = np.split(q, cut)
        if len(groups) > 1 and groups[0][0] + n - groups[-1][-1] <= AGAIN:  # around the start
            groups[0] = np.concatenate([groups.pop(), groups[0]])
        for g in groups:
            d = np.hypot(*(xy[g] - p[i, :2]).T)
            k = d.argmin()
            who.append(i), at.append(g[k]), far.append(d[k])
    return np.array(who), np.array(at), np.array(far)


def main(source, lights, target):
    t0 = time.time()
    log = lambda *a: print("%4.0f s" % (time.time() - t0), *a, flush=True)
    town, light = Town(source), Light(lights)
    S, lap = Scenes(town, light.tri), town.lap
    low = np.floor([lap["x"].min() - 60, lap["y"].min() - 60, lap["z"].min() - 40]).astype(int)
    low[:2] -= low[:2] % 2
    x, y = np.meshgrid(np.arange(low[0], lap["x"].max() + 60, 2), np.arange(low[1], lap["y"].max() + 60, 2))
    x, y = x.ravel(), y.ravel()
    k = np.isfinite(cKDTree(np.stack([lap["x"], lap["y"]], 1)).query(np.stack([x + 1.0, y + 1.0], 1), distance_upper_bound=REACH + 2)[0])
    x, y = x[k], y[k]

    def look(x, y, size):
        """Squares with what is on them; those without lawn are left out."""
        p = parts(x, y, size)
        tri, z = ground(S, p)
        on = (tri >= 0).reshape(-1, 64)
        k = on.sum(1) >= 3
        on, z, tri, p = on[k], np.where(on[k], z.reshape(-1, 64)[k], 0), tri.reshape(-1, 64)[k], p.reshape(-1, 64, 2)[k]
        n = on.sum(1)
        # a plane through the parts with lawn: height in the middle, slopes
        u = (p - (np.stack([x[k], y[k]], 1) + size / 2)[:, None]) * on[..., None]
        A = np.concatenate([u, on[..., None]], 2).astype(float)
        M = np.einsum("nki,nkj->nij", A, A) + np.diag([1e-2, 1e-2, 1e-6])
        plane = np.linalg.solve(M, np.einsum("nki,nk->ni", A, z)[..., None])[..., 0]
        return dict(x=x[k], y=y[k], on=on, tri=tri, p=p, n=n, plane=plane, off=np.abs(z - (A @ plane[..., None])[..., 0]).max(1))

    far = look(x, y, 2.0)
    log("%d squares of 2 m with lawn near the lap" % len(far["x"]))
    c = np.stack([far["x"] + 1.0, far["y"] + 1.0, far["plane"][:, 2]], 1)
    best = nearest_view(S, lap, c)
    log("seen from the lap: %d, closer than %.0f m: %d" % ((best < REACH).sum(), CLOSE, (best < CLOSE).sum()))
    k = best < CLOSE
    near = look((far["x"][k, None] + [0, 1, 0, 1]).ravel(), (far["y"][k, None] + [0, 0, 1, 1]).ravel(), 1.0)
    k = (best >= CLOSE) & (best < REACH) & (far["n"] >= 8)
    far = {a: b[k] for a, b in far.items()}

    records, tables = [], []
    rng = np.random.default_rng(3)
    h = lap["heading"]
    slices = int(np.ceil(len(h) / SLICE))
    first = 0
    for size, q in ((1, near), (2, far)):
        n, on = len(q["x"]), q["on"]
        i, j = np.nonzero(on)
        sun, around, tint = light.at(town, q["tri"][i, j], q["p"][i, j])
        lit = np.zeros((n, 64), bool)
        lit[i, j] = sun > rng.uniform(0.2, 0.8, len(i))  # half-shade: some blades in the sun, some not
        mean = lambda v: np.stack([np.bincount(i, v[:, a], n) for a in range(3)], 1) / q["n"][:, None]
        around, tint = mean(around), mean(tint)
        rows = np.zeros((n, 32), np.uint8)
        rows[:, 0:2] = (q["x"] - low[0]).astype("<u2").view(np.uint8).reshape(-1, 2)
        rows[:, 2:4] = (q["y"] - low[1]).astype("<u2").view(np.uint8).reshape(-1, 2)
        rows[:, 4:6] = np.round((q["plane"][:, 2] - low[2]) * 100).astype("<u2").view(np.uint8).reshape(-1, 2)
        rows[:, 6:8] = np.clip(np.round(q["plane"][:, :2] * 100) + 128, 0, 255)
        rows[:, 8:11], rows[:, 11] = np.round(tint), size
        rows[:, 12:15] = np.clip(np.round(around * 255), 0, 255)
        rows[:, 15] = 128
        rows[:, 16:24] = np.packbits(on.reshape(n, 8, 8), axis=2, bitorder="little")[..., 0]
        rows[:, 24:32] = np.packbits(lit.reshape(n, 8, 8), axis=2, bitorder="little")[..., 0]

        who, at, d = passes(lap, np.stack([q["x"] + size / 2, q["y"] + size / 2], 1))
        left = -(q["x"][who] + size / 2 - lap["x"][at]) * np.sin(h[at]) + (q["y"][who] + size / 2 - lap["y"][at]) * np.cos(h[at]) > 0
        key = np.where(left, 0, slices) + at // SLICE
        order = np.lexsort((d, key))
        records.append(rows[who[order]])
        tables.append(first + np.searchsorted(key[order], np.arange(2 * slices)))
        first += len(who)
        log("%d m: %d squares, %d with those passed twice; %.0f %% lawn, %.0f %% of it in the sun; farthest from its plane %.2f m (99 %%: %.2f)"
            % (size, n, len(who), on.mean() * 100, lit.sum() / on.sum() * 100, q["off"].max(), np.percentile(q["off"], 99)))
    with open(target, "wb") as f:
        f.write(b"GRS1" + struct.pack("<4i3f", SLICE, slices, len(records[0]), first, *low.astype(float)))
        f.write(np.concatenate(tables + [[first]]).astype("<i4").tobytes())
        for r in records:
            f.write(r.tobytes())
    log("%s: %d squares, %.1f MB" % (target, first, (first * 32 + slices * 16 + 36) / 1e6))


if __name__ == "__main__":
    main(*sys.argv[1:])
