"""Where grass stands up beside the ring (procedural instancing), in the format of tools/build-town/grass.py: the verges and the
meadows, but not the floor of the woods. The last byte of a square says how tall the grass is there: 128 as in the town's
gardens, less where it is mown beside the track, more behind the rails.

    lawns.py             writes work/grass.bytes
"""
import multiprocessing
import struct
import sys
import time

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ground import LAND, STEP, VERGE
from lap import HEIGHT, INNER, INNER_TEXELS, MARGIN, OUTER, OUTER_TEXELS, ROWS, WIDTH, lap
from survey import WORK

sys.path.insert(1, sys.path[0] + "/../build-town")
REACH, CLOSE, SLICE, EYE = 46.0, 8.6, 8, 3.84  # as in tools/build-town/grass.py; squares are 1 m wide up to CLOSE
ASIDE = 26.0     # m: farther from the middle of the track there is no grass
AGAIN = 100      # m: pieces of the lap that are looked at one by one for places the lap passes twice
MOWN, MEADOW = 96, 185
BARE = 0.42      # land that is barer than this has no grass


def scene(P):
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh

    s = rtcore_scene.EmbreeScene()
    TriangleMesh(s, P.astype(np.float32))
    s.run(np.zeros((1, 3), np.float32), np.array([[0, 0, 1]], np.float32))
    return s


def parts(x, y, size):
    k = (np.arange(8) + 0.5) / 8 * size
    return np.stack([np.repeat(x, 64) + np.tile(k, 8 * len(x)), np.repeat(y, 64) + np.tile(np.repeat(k, 8), len(x))], 1)


def under(p):
    """The lawn under each place: its triangle or -1, the height, and the place within the triangle."""
    S = SHARED
    n = len(p)
    r = S["lawn"].run(np.c_[p, np.full(n, 900.0)].astype(np.float32), np.tile(np.float32([[0, 0, -1]]), (n, 1)), output=1)
    tri, z = r["primID"].astype(np.int64), 900.0 - r["tfar"].astype(float)
    k = np.flatnonzero(tri >= 0)
    c = S["P"][tri[k]]
    a, b, q = c[:, 1, :2] - c[:, 0, :2], c[:, 2, :2] - c[:, 0, :2], p[k] - c[:, 0, :2]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    u, v = (q[:, 0] * b[:, 1] - q[:, 1] * b[:, 0]) / det, (a[:, 0] * q[:, 1] - a[:, 1] * q[:, 0]) / det
    w = np.clip(np.stack([1 - u - v, u, v], 1), 0, 1)
    z[k] = (c[..., 2] * w).sum(1)  # the ray's length is not precise enough
    # is there grass, and nothing on it?
    ok = np.ones(len(k), bool)
    verge = S["kind"][tri[k]] == VERGE
    x, y = p[k].T
    lump = 0.5 + 0.5 * np.sin(x * 1.9 + 1.7 * np.sin(y * 1.3)) * np.sin(y * 2.3 + 1.9 * np.sin(x * 1.1))
    s, side, _ = S["L"].find(p[k], 40.0)
    s, side = np.nan_to_num(s), np.nan_to_num(side, nan=99.0)
    at = S["L"].texel(s, np.clip(side, -OUTER, OUTER), S["L"].row(s % S["L"].n))
    bare = map_coordinates(S["floor"], [at[verge, 1] / 4 - 0.5, at[verge, 0] / 4 - 0.5], order=1, mode="nearest") / 255
    ok[verge] = bare + (lump[verge] - 0.5) * 0.55 < 0.46
    ok[~verge] = (S["bare"][tri[k[~verge]]] * w[~verge]).sum(1) + (lump[~verge] - 0.5) * 0.2 < BARE
    o = np.c_[p[k], z[k] + 0.04].astype(np.float32)
    ok &= S["all"].run(o, np.tile(np.float32([[0, 0, 1]]), (len(k), 1)), np.full(len(k), 0.55, np.float32), query="OCCLUDED") < 0
    tri[k[~ok]] = -1
    return tri, z, k, w, side, at


def view(p):
    """How close the camera gets to each place while seeing it (999: never)."""
    S = SHARED
    best = np.full(len(p), 999.0)
    near = S["eyes"].query_ball_point(p[:, :2], REACH)
    n = np.array([len(q) for q in near])
    if not n.sum():
        return best
    who, eye = np.repeat(np.arange(len(p)), n), np.concatenate([np.asarray(q, np.int64) for q in near])
    for lift in (0.15, 0.7):
        o = p[who] + [0, 0, lift]
        w = S["eye"][eye] - o
        far = np.linalg.norm(w, axis=1)
        free = S["all"].run(o.astype(np.float32), (w / far[:, None]).astype(np.float32), (far - 0.05).astype(np.float32), query="OCCLUDED") < 0
        np.minimum.at(best, who[free], far[free])
    return best


def first(job):
    """Squares of 2 m with some grass, and how close the camera gets to them."""
    x, y = job
    q = np.array([(1, 1), (0.4, 0.4), (1.6, 0.4), (0.4, 1.6), (1.6, 1.6)])
    p = (np.stack([x, y], 1)[:, None] + q).reshape(-1, 2)
    tri, z, *_ = under(p)
    on = (tri >= 0).reshape(-1, 5)
    k = np.flatnonzero(on.any(1))
    z = np.where(on, z.reshape(-1, 5), 0).sum(1)[k] / on.sum(1)[k]
    return x[k], y[k], view(np.c_[x[k] + 1, y[k] + 1, z])


def look(job):
    """The 32 bytes of each square."""
    S = SHARED
    x, y, size, seed = job
    p = parts(x, y, size)
    tri, z, k, w, side, at = under(p)
    on = (tri >= 0).reshape(-1, 64)
    keep = on.sum(1) >= (3 if size == 1 else 8)
    n = len(x)
    rng = np.random.default_rng(seed)
    # light and tint of the parts with grass
    m = tri[k] >= 0
    j, w, side, at = k[m], w[m], side[m], at[m]
    t = tri[j]
    sun = (S["share"][t] * w).sum(1)
    strip = np.abs(side) < OUTER - 0.4
    sun[strip] *= map_coordinates(S["light"], [at[strip, 1] - 0.5, at[strip, 0] - 0.5], order=1, mode="nearest") / 255.0
    lit = np.zeros(n * 64, bool)
    lit[j] = sun > rng.uniform(0.2, 0.8, len(j))
    who = j // 64
    count = np.maximum(np.bincount(who, minlength=n), 1)
    mean = lambda v: np.stack([np.bincount(who, v[:, a], n) for a in range(v.shape[1])], 1) / count[:, None]
    tint, around = mean((S["tint"][t] * w[..., None]).sum(1)), mean((S["around"][t] * w[..., None]).sum(1))
    beyond = np.bincount(who, side_of_rail(S, S["L"].find(p[j], 60.0)[0], side), n) / count
    # a plane through the parts with lawn
    on64 = on[..., None]
    u = (p.reshape(-1, 64, 2) - (np.stack([x, y], 1) + size / 2)[:, None]) * on64
    A = np.concatenate([u, on64], 2).astype(float)
    M = np.einsum("nki,nkj->nij", A, A) + np.diag([1e-2, 1e-2, 1e-6])
    plane = np.linalg.solve(M, np.einsum("nki,nk->ni", A, np.where(on, z.reshape(-1, 64), 0))[..., None])[..., 0]
    low = S["low"]
    rows = np.zeros((n, 32), np.uint8)
    rows[:, 0:2] = (x - low[0]).astype("<u2").view(np.uint8).reshape(-1, 2)
    rows[:, 2:4] = (y - low[1]).astype("<u2").view(np.uint8).reshape(-1, 2)
    rows[:, 4:6] = np.round((plane[:, 2] - low[2]) * 100).astype("<u2").view(np.uint8).reshape(-1, 2)
    rows[:, 6:8] = np.clip(np.round(plane[:, :2] * 100) + 128, 0, 255)
    rows[:, 8:11], rows[:, 11] = np.round(tint / 3) * 3, size
    rows[:, 12:15] = np.clip(np.round(around / 4) * 4, 0, 255)
    rows[:, 15] = np.round((MOWN + (MEADOW - MOWN) * beyond) / 8) * 8
    rows[:, 16:24] = np.packbits(on.reshape(n, 8, 8), axis=2, bitorder="little")[..., 0]
    rows[:, 24:32] = np.packbits((lit.reshape(-1, 64) & on).reshape(n, 8, 8), axis=2, bitorder="little")[..., 0]
    return x[keep], y[keep], rows[keep]


def side_of_rail(S, s, u):
    """1 behind the guard rail, 0 before it."""
    i = np.nan_to_num(s).astype(int) % S["L"].n
    r = np.nan_to_num(S["rail"], nan=9.0)
    return np.where(u > 0, u > np.abs(r[0, i]), -u > np.abs(r[1, i])).astype(float)


def passes(L, x, y):
    """For each place the metres of the lap where it is passed: (which place, metre, distance)."""
    p, out = np.stack([x, y], 1), []
    pieces = L.n // AGAIN
    d = np.full((pieces, len(p)), np.inf, np.float32)
    m = np.zeros((pieces, len(p)), np.int32)
    for a in range(pieces):
        i = np.arange(a * AGAIN, (a + 1) * AGAIN if a < pieces - 1 else L.n)
        near = np.flatnonzero((np.abs(p - L.p[i].mean(0)) < AGAIN + REACH).all(1))
        far, k = cKDTree(L.p[i]).query(p[near], distance_upper_bound=REACH)
        ok = np.isfinite(far)
        d[a, near[ok]], m[a, near[ok]] = far[ok], i[k[ok]]
    least = np.isfinite(d) & (d <= np.roll(d, 1, 0)) & (d < np.roll(d, -1, 0))  # the closest among neighbouring pieces
    a, who = np.nonzero(least)
    return who, m[a, who], d[a, who]


def main():
    global SHARED
    t0 = time.time()
    log = lambda *a: print("%4.0f s" % (time.time() - t0), *a, flush=True)
    L = lap()
    G, B, Z, T = (np.load(WORK + "/%s.npz" % f) for f in ("ground", "light_ground", "houses", "things"))
    ribbon, land, lr, ll = G["ribbon"], G["land"], B["ribbon"], B["land"]
    a, b = ribbon[:, 0, 6] == VERGE, (land[:, 0, 6] == LAND) & (land[..., 8].max(1) < 3000)
    tri, light = np.concatenate([ribbon[a], land[b]]), np.concatenate([lr[a], ll[b]]).astype(np.float32)
    P = lambda t: t[..., :3] * STEP
    s = np.arange(0, L.n, 4)
    eye = np.concatenate([np.c_[L.place(s, np.full(len(s), u)), L.surface(s, np.full(len(s), u)) + EYE] for u in (-3.5, 0.0, 3.5)])
    low = np.floor([L.p[:, 0].min() - 60, L.p[:, 1].min() - 60, L.z.min() - 60])
    low[:2] -= low[:2] % 2
    SHARED = S = dict(L=L, lawn=scene(P(tri)), all=scene(np.concatenate([P(t) for t in (ribbon, land, Z["tri"], T["tri"])])), P=P(tri), kind=tri[:, 0, 6],
                      bare=tri[..., 7] / 65535.0, tint=tri[..., 9:12].astype(np.float32), around=light[..., 1:4], share=light[..., 4] / 255, floor=np.load(WORK + "/floor.npy")[..., 2].astype(np.float32),
                      light=np.load(WORK + "/light_map.npy").astype(np.float32), rail=np.load(WORK + "/rails.npz")["off"], eye=eye, eyes=cKDTree(eye[:, :2]), low=low)
    X, Y = np.meshgrid(np.arange(low[0], L.p[:, 0].max() + 60, 2), np.arange(low[1], L.p[:, 1].max() + 60, 2))
    X, Y = X.ravel(), Y.ravel()
    k = np.isfinite(L.tree.query(np.stack([X + 1, Y + 1], 1), distance_upper_bound=ASIDE)[0])
    X, Y = X[k], Y[k]
    log("%d places to look at" % len(X))
    with multiprocessing.get_context("fork").Pool(4) as pool:
        got = pool.map(first, [(X[a : a + 3000], Y[a : a + 3000]) for a in range(0, len(X), 3000)], chunksize=2)
        x, y, best = (np.concatenate(v) for v in zip(*got))
        log("%d squares of 2 m with grass, %d of them in sight, %d close by" % (len(x), (best < REACH).sum(), (best < CLOSE).sum()))
        records, tables, start = [], [], 0
        slices = int(np.ceil(L.n / SLICE))
        for size in (1, 2):
            k = best < CLOSE if size == 1 else (best >= CLOSE) & (best < REACH)
            u, v = (x[k], y[k]) if size == 2 else ((x[k, None] + [0, 1, 0, 1]).ravel(), (y[k, None] + [0, 0, 1, 1]).ravel())
            u, v, rows = (np.concatenate(q) for q in zip(*pool.map(look, [(u[a : a + 3000], v[a : a + 3000], size, a) for a in range(0, len(u), 3000)], chunksize=2)))
            who, at, d = passes(L, u + size / 2, v + size / 2)
            left = ((np.stack([u, v], 1)[who] + size / 2 - L.p[at]) * L.left[at]).sum(1) > 0
            key = np.where(left, 0, slices) + at // SLICE
            order = np.lexsort((u[who], v[who], key))
            records.append(rows[who[order]])
            tables.append(start + np.searchsorted(key[order], np.arange(2 * slices)))
            start += len(who)
            bits = np.unpackbits(rows[:, 16:24], axis=1).mean(), np.unpackbits(rows[:, 24:32], axis=1).mean()
            log("%d m: %d squares, %d with those passed twice; %.0f %% grass, %.0f %% of it in the sun" % (size, len(u), len(who), 100 * bits[0], 100 * bits[1] / bits[0]))
    with open(WORK + "/grass.bytes", "wb") as f:
        f.write(b"GRS1" + struct.pack("<4i3f", SLICE, slices, len(records[0]), start, *low.astype(float)))
        f.write(np.concatenate(tables + [[start]]).astype("<i4").tobytes())
        for r in records:
            f.write(r.tobytes())
    log("grass: %d squares, %.1f MB" % (start, start * 32 / 1e6))


if __name__ == "__main__":
    main()
