"""Which tree of the game stands for each tree that forest.py found: its kind, how slim it is, its colours, and how much room
the camera has beside the road.

    woods.py             writes work/woods.npz
"""
import os
import pickle

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from ground import Country
from ground import ground as height
from lap import LEVEL, ORIGIN, lap
from survey import WORK

from plants import GREENS, GROUP, KINDS, WIDTH, reach

BEECH, ASH, FIR, TALL, SPRUCE, MAST, BUSH = range(7)
SIMPLE = 7       # from this number on: the same trees with fewer leaves
SPRUCES, BEECHES = 14, 15  # pictures of whole pieces of wood
OUT = 44.0, 385.0  # m from the track: where they stand
MOST = 12.0      # m: that much room is enough
SPRUCE_IS = -0.1075, -7.13, 9.16  # brightness and greenness in the photo, and what is added: 0 = as likely a spruce as not
SWING = 4.6      # m the camera wants beside the asphalt; trees keep their crowns out of there if they can


def built_up():
    """Where no tree stands: roads, car parks, houses, and what things.py puts beside the track."""
    out = []
    for name, get in (("paved", lambda d: [d["ground"], d["apron"]]), ("buildings", lambda d: [g.buffer(0.8) for g, _ in d]), ("clear", lambda d: [d])):
        if os.path.exists(WORK + "/%s.pkl" % name):
            out += get(pickle.load(open(WORK + "/%s.pkl" % name, "rb")))
    area = shapely.union_all(out)
    shapely.prepare(area)
    return area


def pieces_of_wood(L, C, rng, built):
    """The woods beyond the single trees: groups of trees, each one picture as wide as it is tall."""
    lo, hi = L.p.min(0) - OUT[1], L.p.max(0) + OUT[1]
    step = 6.0
    X, Y = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    p = np.c_[X.ravel(), Y.ravel()] + rng.uniform(-2.6, 2.6, (X.size, 2))
    d, i = L.tree.query(p, distance_upper_bound=OUT[1])
    k = np.flatnonzero((d > OUT[0]) & (d < OUT[1]))
    p, d, i = p[k], d[k], i[k]
    tall = C.at(C.tall, p)
    k = np.flatnonzero((C.at(C.wood, p) > 0.55) & (tall > 5) & np.isfinite(height(p)) & ~shapely.contains_xy(built, *p.T))
    p, d, i, tall = p[k], d[k], i[k], tall[k]
    # as close together as their size allows, the farther away the wider apart: nobody sees the ground between them there
    order = np.argsort(rng.random(len(p)))
    p, d, i, tall = p[order], d[order], i[order], tall[order]
    apart = tall * (0.50 + 0.22 * np.clip((d - 60) / 200, 0, 1))
    keep = np.ones(len(p), bool)
    near = cKDTree(p).query_ball_point(p, apart)
    for a, q in enumerate(near):
        if keep[a]:
            for b in q:
                if b > a:
                    keep[b] = False
    p, d, i, tall = p[keep], d[keep], i[keep], tall[keep]
    leaf = C.at(C.leaf, p)
    # spruces are the dark ones in the photo: how likely, the trees beside the track tell, whose shapes are known; they stand together
    v = SPRUCE_IS[0] * leaf.mean(-1) + SPRUCE_IS[1] * (2 * leaf[:, 1] - leaf[:, 0] - leaf[:, 2]) / leaf.sum(-1) + SPRUCE_IS[2]
    stand = gaussian_filter(rng.random((300, 300)), 1.2, mode="wrap")
    stand = np.argsort(np.argsort(stand.ravel())).reshape(stand.shape) / stand.size
    stand = map_coordinates(stand, [p[:, 0] / 22 % 299, p[:, 1] / 22 % 299], order=1)
    kind = np.where(1 / (1 + np.exp(-v)) > stand, SPRUCES, BEECHES)
    h = tall * rng.uniform(1.02, 1.22, len(p))
    base = np.where((kind == SPRUCES)[:, None], np.mean(GREENS["spruce"], 0), np.mean(GREENS["tall"], 0))
    mean = np.array([np.median(leaf[kind == v], 0) for v in (SPRUCES, BEECHES)])[kind - SPRUCES]
    tint = np.clip(base * np.clip(leaf / mean, 0.62, 1.7) ** 0.6 * rng.uniform(0.9, 1.1, (len(p), 1)), 0.05, 0.95)
    side = ((p - L.p[i]) * L.left[i]).sum(1)
    return dict(x=p[:, 0], y=p[:, 1], z=height(p) - 0.3, height=h, way=rng.integers(0, 4, len(p)), model=kind, turns=np.zeros(len(p)), wide=np.ones(len(p)), tint=tint, metre=i.astype(float), off=np.sign(side) * d, crown=h * GROUP)


def main():
    L, F, C = lap(), np.load(WORK + "/forest.npz"), Country()
    rail = np.load(WORK + "/rails.npz")["off"]
    rng = np.random.default_rng(12)
    s, u, h, crown = F["metre"].astype(float), F["off"].astype(float), F["tall"].astype(float), F["crown"].astype(float)
    side = (u < 0).astype(int)
    half = L.pick(L.half, s)
    out = [np.nan_to_num(rail[j], nan=0.0) for j in (0, 1)]
    edge = np.where(side == 0, L.pick(out[0], s), L.pick(out[1], s))
    edge = np.maximum(edge, half + 2.2)
    felled = C.at(C.cut, np.c_[F["x"] - ORIGIN[0], F["y"] - ORIGIN[1]]) > 0.5
    print("%d trees have been felled since the heights were measured" % felled.sum())
    built = built_up()
    taken = shapely.contains_xy(built, F["x"] - ORIGIN[0], F["y"] - ORIGIN[1])
    print("%d would stand where something has been built" % taken.sum())
    keep = (np.abs(u) > edge + 0.7) & (h > 1.0) & ~felled & ~taken
    s, u, h, crown, half, side = (v[keep] for v in (s, u, h, crown, half, side))
    x, y, z = F["x"][keep] - ORIGIN[0], F["y"][keep] - ORIGIN[1], F["z"][keep].astype(float) - LEVEL
    needles, colour = F["needles"][keep] > 0.5, F["colour"][keep].astype(float)
    n = len(s)
    dice = rng.random(n)
    slim = crown / h
    # who stands inside the wood has others in front of him that are not much smaller, seen from the road
    near = cKDTree(np.c_[x, y]).query_ball_point(np.c_[x, y], 6.5)
    inside = np.array([sum(1 for j in q if side[j] == side[i] and abs(u[j]) < abs(u[i]) - 1.5 and h[j] > 0.55 * h[i]) for i, q in enumerate(near)]) >= 2
    kind = np.where(slim < 0.46 + 0.14 * dice, ASH, BEECH)
    kind = np.where(inside & (h > 9), TALL, kind)
    kind = np.where(needles & (h > 2.5), np.where(inside & (h > 8) & (dice < 0.85), MAST, np.where(dice < 0.28, FIR, SPRUCE)), kind)
    kind = np.where(h < 3.2, BUSH, kind)
    # ---- out of the camera's way: tall trees that would have to be squeezed carry their crowns above it instead
    place = lambda: (np.abs(u) - half - SWING) / np.maximum(np.array([reach(KINDS[k], v) for k, v in zip(kind, h)]), 0.05)
    tight = (h > 13) & (place() < 0.8) & (kind != MAST) & (kind != TALL)
    kind = np.where(tight, np.where(needles, MAST, TALL), kind)
    natural = np.array([WIDTH[k] for k in KINDS])[kind]
    wide = np.clip(slim / natural * rng.uniform(1.0, 1.25, n), np.where(h > 13, 0.72, 0.55), 1)
    wide[kind == BUSH] = np.clip(wide[kind == BUSH], 0.7, 1)
    r = np.array([reach(KINDS[k], v) for k, v in zip(kind, h)])
    most = place()
    wide = np.where(r > 0, np.clip(np.minimum(wide, most), 0.45, 1), wide)
    free = np.abs(u) - r * wide - half
    room = np.full((2, L.n), MOST)
    for j in (0, 1):
        k = np.flatnonzero((side == j) & (r > 0))
        for d in range(-3, 4):  # a crown is in the way before and after its trunk, too, but less
            i = (np.round(s[k]) + d).astype(int) % L.n
            np.minimum.at(room[j], i, free[k] + 0.12 * d * d)
    room = np.clip(room, 0.3, MOST)
    # ---- colours: those of the game's trees, as far lighter, darker, greener as the photo says
    base = np.zeros((n, 3))
    for k, name in enumerate(KINDS):
        m = np.flatnonzero(kind == k)
        g = np.array(GREENS[name])
        base[m] = g[rng.integers(0, len(g), len(m))]
    mean = np.array([np.median(colour[needles == v], axis=0) for v in (False, True)])[needles.astype(int)]
    tint = np.clip(base * np.clip(colour / mean, 0.62, 1.6) ** 0.55 * rng.uniform(0.93, 1.07, (n, 1)), 0.05, 0.95)
    # ---- a picture takes over far away; those deep in the wood are hardly seen
    deep = np.abs(u) - half
    turns = np.clip(np.where(deep < 13, 7.0, np.where(deep < 22, 5.0, 3.5)) * h, 36, 160)
    model = kind + SIMPLE * (deep > 15)
    way = rng.integers(0, 4, n)
    single = dict(x=x, y=y, z=z, height=h, way=way, model=model, turns=turns, wide=wide, tint=tint, metre=s, off=u, crown=wide * natural * h)
    more = pieces_of_wood(L, C, rng, built)
    all_of = {k: np.concatenate([np.asarray(v, float), more[k]]) for k, v in single.items()}
    order = np.lexsort((np.abs(all_of["off"]), all_of["metre"]))
    np.savez(WORK + "/woods.npz", **{k: v[order] for k, v in all_of.items()}, room=room)
    print("%d groups of trees farther away, %.0f %% of them spruces" % (len(more["x"]), 100 * (more["model"] == SPRUCES).mean()))
    print("%d trees: %s; crowns %.2f of their natural width; room for the camera %.1f m on average, under 2 m along %.1f %%" % (
        n, ", ".join("%d %s" % (np.sum(kind == k), KINDS[k]) for k in range(7) if (kind == k).any()), wide.mean(), room.mean(), 100 * (room < 2).mean()))


if __name__ == "__main__":
    main()
