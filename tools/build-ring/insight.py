"""What can be seen from where on the ring: from each piece of the lap (64 m) the pieces whose ground, whose trees and houses, and
whose rails are in sight. Nothing else is drawn.

    insight.py           writes work/sight.npz

From where the driving camera flies along each piece, rays go all around, and to the tops of trees and to samples of everything
that stands. Land, buildings and the roofs of the woods are in their way, single trees are not. What lies farther to the side of
the way the road goes than the camera can see while driving counts only if it looks elsewhere ("all").
"""
import multiprocessing
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from ground import STEP
from lap import PIECE, lap
from survey import WORK

sys.path.insert(1, sys.path[0] + "/../build-town")

EYE = 3.84            # m above the road
AHEAD = 76.0          # degrees; TownWorld.cs draws everything around from 67 on
RAILS, WOODS = 430.0, 1500.0  # m: up to there rails, and trees and houses are drawn
RUNS = 3, 4           # draw calls for one kind of thing, at most: ahead, all around
CLOSE = 2             # pieces: gaps in a run no longer than this are drawn as well
FINE = 190.0          # m: ground whose part of the track is closer to the camera is drawn in its fine version, all other in the coarse one
FINES = 2             # draw calls for it, at most


def places(L, p):
    """Where the camera may be while it is nearest to piece p, and which way the road goes there."""
    s = np.arange(p * PIECE - 6, (p + 1) * PIECE + 6, 15.2) % L.n
    s, u = (v.ravel() for v in np.meshgrid(s, (-3.6, 0.0, 3.6)))
    at = np.c_[L.place(s, u), L.surface(s, u) + EYE].astype(np.float32)
    i = s.astype(int)
    return at, L.along[i]


def sphere():
    """Directions all around, close together near the horizon."""
    e = np.radians(np.r_[np.arange(-34, -8, 2.0), np.arange(-8, 14, 0.42), np.arange(14, 40, 2.0)])
    a = np.radians(np.arange(0, 360, 0.8))
    A, E = np.meshgrid(a, e)
    return np.stack([np.cos(A) * np.cos(E), np.sin(A) * np.cos(E), np.sin(E)], -1).reshape(-1, 3).astype(np.float32)


def one(p):
    L, scene, kind, piece, targets, ways = SHARED
    n = L.pieces
    out = np.zeros((3, 2, n + 1), bool)  # ground, woods, rails; ahead, all
    at, along = places(L, p)
    head = lambda d, k: d[:, 0] * along[k, 0] + d[:, 1] * along[k, 1] > np.cos(np.radians(AHEAD)) * np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
    many = np.full(len(ways), 6000.0, np.float32)
    for k in range(len(at)):
        r = scene.run(np.broadcast_to(at[k], ways.shape).copy(), ways, many)  # numbers of the triangles
        hit = r >= 0
        t, w = r[hit], ways[hit]
        ahead = head(w, np.full(len(w), k))
        for what in (0, 1):
            m = kind[t] == what
            out[what, 1, piece[t[m]]] = True
            out[what, 0, piece[t[m & ahead]]] = True
    seen = {}
    for name, (tree, xyz, own, what, reach, slack) in targets.items():
        near = [np.array(q, int) for q in tree.query_ball_point(at[1::3, :2] if name == "trees" else at[:, :2], reach)]
        which = np.arange(len(at))[1::3] if name == "trees" else np.arange(len(at))
        k = np.repeat(which, [len(q) for q in near])
        q = np.concatenate(near) if near else np.zeros(0, int)
        d = xyz[q] - at[k]
        far = np.linalg.norm(d, axis=1)
        way = d / far[:, None]
        free = scene.run(at[k], way.astype(np.float32), np.maximum(far - slack, 0.1).astype(np.float32), query="OCCLUDED") < 0
        q, k, d = q[free], k[free], d[free]
        ahead = head(d, k)
        out[what, 1, own[q]] = True
        out[what, 0, own[q[ahead]]] = True
        if name == "trees":
            seen = np.unique(q)
    return p, out[..., :n], seen


def runs(row, most, never=None):
    """Joins runs of pieces over small gaps, and then the ones closest to each other until there are few enough. never: pieces
    that must not be joined in."""
    n = len(row)
    if row.all() or not row.any():
        return row
    while True:
        r = row.copy()
        start = int(np.flatnonzero(~r)[0])
        q = np.roll(r, -start)
        e = np.diff(np.r_[0, q.astype(int), 0])
        a, b = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
        gaps = np.r_[a[1:], a[0] + n] - b
        if never is not None:
            t = np.concatenate([np.roll(never, -start)] * 2)
            gaps = np.where([t[q : q + w].any() for q, w in zip(b, gaps)], 9 * n, gaps)
        g = int(np.argmin(gaps))
        if len(a) < 2 or gaps[g] > CLOSE and len(a) <= most or gaps[g] > n:
            return row
        k = (np.arange(b[g], b[g] + gaps[g]) + start) % n
        row = row.copy()
        row[k] = True


def main():
    global SHARED
    t0 = time.time()
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh

    L = lap()
    n = L.pieces
    G, Z, T, W = (np.load(WORK + "/%s.npz" % f) for f in ("ground", "houses", "things", "woods"))
    P = lambda t: (t[..., :3] * STEP).astype(np.float32)
    parts = [(P(G["ribbon"]), G["ribbon_piece"], 0), (P(G["land"]), G["land_piece"], 0), (P(Z["roof"]), Z["roof_piece"], 0), (P(Z["tri"]), Z["piece"], 1), (P(G["far"]), np.full(len(G["far"]), n), 0)]
    solid = np.concatenate([p for p, _, _ in parts])
    piece, kind = np.concatenate([q for _, q, _ in parts]), np.concatenate([np.full(len(p), k) for p, _, k in parts])
    scene = rtcore_scene.EmbreeScene()
    TriangleMesh(scene, solid)
    scene.run(np.zeros((1, 3), np.float32), np.array([[0, 0, 1]], np.float32))
    rng = np.random.default_rng(2)

    def samples(p, own, each):
        """A few points on the triangles of each piece."""
        k = rng.permutation(len(p))
        o = np.argsort(own[k], kind="stable")
        k = k[o]
        first = np.searchsorted(own[k], own[k])
        k = k[np.arange(len(k)) - first < each]
        w = rng.dirichlet((1, 1, 1), len(k))
        return np.einsum("nc,ncd->nd", w, p[k]).astype(np.float32), own[k]

    top = np.stack([W["x"], W["y"], W["z"] + 0.95 * W["height"]], 1).astype(np.float32)
    tree_piece = (W["metre"] // PIECE).astype(int)
    targets = {"trees": (cKDTree(top[:, :2]), top, tree_piece, 1, WOODS, 0.5)}
    for name, (p, own, what, each, reach, slack) in {
        "ground": (np.concatenate([parts[0][0], parts[1][0]]), np.concatenate([parts[0][1], parts[1][1]]), 0, 240, 260.0, 0.35),
        "roofs": (parts[2][0], parts[2][1], 0, 60, WOODS, 0.35), "walls": (parts[3][0], parts[3][1], 1, 120, WOODS, 0.35),
        "rails": (P(T["tri"]), T["piece"], 2, 90, RAILS, 0.8)}.items():
        k = own < n
        q, o = samples(p[k], own[k], each)
        targets[name] = cKDTree(q[:, :2]), q, o, what, reach, slack
    SHARED = L, scene, kind, piece, targets, sphere()
    print("%5.0f s  %d rays all around from each place" % (time.time() - t0, len(SHARED[-1])), flush=True)
    see = np.zeros((3, 2, n, n), bool)
    tree_seen = np.zeros(len(top), bool)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for p, o, seen in pool.imap_unordered(one, range(n), chunksize=4):
            see[:, :, p] = o
            tree_seen[seen] = True
    k = np.arange(n)
    see[0, :, k, k] = see[2, :, k, k] = True
    print("%5.0f s  in sight from a piece on average, ahead: %s" % (time.time() - t0, see[:, 0].sum(-1).mean(-1).round(1)), flush=True)
    # the ground close to the camera, in its fine version
    q = L.p[::4]
    d = np.hypot(*(q[:, None] - q[None]).transpose(2, 0, 1))
    own = np.arange(0, L.n, 4) // PIECE
    first = np.unique(own, return_index=True)[1]
    near = np.minimum.reduceat(np.minimum.reduceat(d, first, 0), first, 1) < FINE
    fine = np.zeros((2, n, n), bool)
    for a in range(2):
        fine[a] = np.array([runs(r, FINES) for r in see[0, a] & near])
        see[0, a] = np.array([runs(r, RUNS[a], t) for r, t in zip(see[0, a] & ~fine[a], fine[a])])
        assert not (fine[a] & see[0, a]).any()
        for w in (1, 2):
            see[w, a] = np.array([runs(r, RUNS[a]) for r in see[w, a]])
    # trees that nobody sees from anywhere are left out, but for the ones beside the road
    keep = tree_seen | (np.abs(W["off"]) < 30)
    np.savez(WORK + "/sight.npz", fine_ahead=fine[0], fine_all=fine[1], flat_ahead=see[0, 0], flat_all=see[0, 1], tall_ahead=see[1, 0], tall_all=see[1, 1], rail_ahead=see[2, 0], rail_all=see[2, 1], trees=keep)
    count = lambda own, m=None: np.bincount(own[own < n], minlength=n)
    each = {"coarse ground": (0, count(np.load(WORK + "/coarse.npz")["piece"])), "pictures": (1, 2 * np.bincount(tree_piece[keep], minlength=n)), "houses": (1, count(parts[3][1])), "rails": (2, count(T["piece"]))}
    for a, name in enumerate(("ahead", "all")):
        t = {k: see[w, a] @ c for k, (w, c) in each.items()} | {"fine ground": fine[a] @ sum(count(q) for _, q, k in parts[:3])}
        total = sum(t.values())
        print("%5s: triangles %s; %d on average, 95 %% under %d, most %d (metre %d)" % (name, ", ".join("%s %d" % (k, v.mean()) for k, v in t.items()), total.mean(), np.percentile(total, 95), total.max(), total.argmax() * PIECE))
    print("%5.0f s  %d of %d trees are never seen" % (time.time() - t0, (~keep).sum(), len(keep)))


if __name__ == "__main__":
    main()
