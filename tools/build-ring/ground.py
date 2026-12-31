"""The ground as triangles: the track with its kerbs and verges as one long ribbon, the land beside it in squares that get
larger with the distance, and the country far around.

    ground.py            writes work/ground.npz

Every triangle comes as three corners with the nineteen numbers of tools/build-town/chapters.py, except for the light, which
light.py adds. What the corners' numbers mean here (Shaders/Ring.hlsl):
    kind 0 asphalt       uv: metres from the edge / 16, how much there is of the white line
    kind 1 verge         colour: of the grass, or where there is none, of the ground
    kind 2 kerb          uv: pairs of a red and a white block / 64, 0 … 1 from the asphalt outwards
    kind 3 concrete      uv: metres along / 1024, 0 … 1 across the slab
    kind 4 land          uv: how bare it is, how much of it is the canopy of a wood
    kind 5 roof tiles, kind 6 paving and flat roofs
Roads and car parks beside the track (paved.py) are asphalt far from any edge.
"""
import multiprocessing
import pickle
import sys

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter1d
from scipy.spatial import cKDTree

from lap import ACROSS, HEIGHT, LEVEL, ORIGIN, PIECE, RAMP, WIDTH, ground, lap
from survey import WORK, utm

sys.path.insert(1, sys.path[0] + "/../build-town")
import rays  # noqa: E402
from mesh import triangulate  # noqa: E402

STEP = 1 / 200
ASPHALT, VERGE, KERB, CONCRETE, LAND, TILES, FLAT = range(7)
SLABS = ((11960.0, 12112.0, 3.6), (16920.0, 16985.0, 3.2))  # concrete on the inside: from, to (m), how wide (m)
LAWN = np.array([0.615, 0.690, 0.440])                       # the tint that stands for the average lawn in the photo
MEAN = np.array([98.0, 111.0, 94.0])                         # which has this colour there
BARE = np.array([0.80, 0.755, 0.68])                         # gravel and earth where the photo is 150 bright
FLOOR = np.array([0.335, 0.315, 0.215])                      # what lies under the trees
CROWN = np.array([0.300, 0.385, 0.215])                      # a wood from afar
FREE_DARK, FREE_LIT = (8 / WIDTH, 1 - RAMP / 2 / HEIGHT), (248 / WIDTH, 1 - RAMP / 2 / HEIGHT)  # in the ramp (v from the bottom)


def key(P, N, kind, uv, colour, place):
    """The numbers of the corners; the light stays empty."""
    k = np.zeros(P.shape[:-1] + (19,), np.int32)
    k[..., 0:3] = np.round(P / STEP)
    k[..., 3:6] = np.round(N * 127)
    k[..., 6] = kind
    k[..., 7:9] = np.round(np.clip(uv, 0, 1) * 65535)
    k[..., 9:12] = np.round(np.clip(colour, 0, 1) * 255)
    k[..., 12:17] = 255
    k[..., 17:19] = np.round(np.clip(place, 0, 1) * 65535)
    return k


def above(t):
    """Twice the area of triangles as seen from above; below 0 if they face down."""
    a, b = (t[:, 1, :2] - t[:, 0, :2]).astype(float), (t[:, 2, :2] - t[:, 0, :2]).astype(float)
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def lawn(c):
    """The tint of a lawn that has this colour in the photo."""
    r = np.clip((c - 38) / (MEAN - 38), 0.35, 2.2)
    return np.clip(LAWN * r**0.7, 0.18, 0.86)


def earth(light, warm):
    """The tint of ground without grass."""
    t = np.clip(light / 150, 0.45, 1.35)[..., None] ** 1.1
    return np.clip(BARE * np.array([1, 1, 1]) * t * (1 + (warm[..., None] - 0.5) * np.array([0.10, 0.0, -0.16])), 0.1, 0.95)


def _grid(v, s, u):
    """Values of verge.npz (a row per metre, a column per half metre) at metre s, u to the left."""
    n = len(v)
    q = [np.mod(s, n), (np.asarray(u) - ACROSS[0]) / 0.5]
    many = v.reshape(n, len(ACROSS), -1)
    many = np.concatenate([many, many[:1]])
    out = np.stack([map_coordinates(many[..., j], q, order=1, mode="nearest") for j in range(many.shape[-1])], -1)
    return out if v.ndim == 3 else out[..., 0]


# ------------------------------------------------------------------------------------ the ribbon


def stations(L, kerbs):
    """Where the ribbon has corners: every 2 m in bends, every 4 m where it runs straight, and at the ends of the kerbs."""
    bend = maximum_filter1d(np.abs(L.k), 25, mode="wrap") > 1 / 140
    s = [m for m in range(0, L.n, 2) if m % 4 == 0 or bend[m]]
    more = np.concatenate([np.mod(kerbs[:, 1:3], L.n).ravel(), [v for a, b, _ in SLABS for v in (a - 12, a, b, b + 12)]])
    s = np.unique(np.concatenate([s, np.round(more, 1), [L.n]]))
    keep = np.r_[True, np.diff(s) > 0.45]
    fixed = np.isin(s, np.round(more, 1)) | (s == 0) | (s == L.n)
    drop = ~keep & ~fixed
    drop[:-1] |= ~keep[1:] & fixed[1:] & ~fixed[:-1]
    return s[~drop]


def columns(L, s):
    """Where the road has corners at these metres, from its left to its right edge, and whether there is a slab of concrete."""
    half = L.pick(L.half, s)
    slab, inside = np.zeros(len(s), bool), half / 2
    for a, b, w in SLABS:
        t = np.clip(np.minimum((s - a + 12) / 12, (b + 12 - s) / 12), 0, 1)
        inside = inside * (1 - t) + w * t
        slab |= (s >= a) & (s <= b)
    return np.stack([half, half - inside, 0 * half, -half / 2, -half], 1), slab


def ribbon(L):
    kerbs = np.load(WORK + "/kerbs.npz")["kerbs"]
    lines = np.load(WORK + "/lines.npz")["line"]
    verge = np.load(WORK + "/verge.npz")
    s = stations(L, kerbs)
    half = L.pick(L.half, s)
    asphalt, concrete = columns(L, s)
    beyond = np.array([0, 0.45, 0.95, 1.7, 3.0, 5.0, 7.5, 99])
    out = []

    def strips(u, kind, uv, colour, sel=None, bend=None):
        """Quads between neighbouring columns. u: (stations, columns); kind: (stations - 1, columns - 1) …"""
        rows, cols = kind.shape
        i, j = np.nonzero(kind >= 0 if sel is None else sel & (kind >= 0))
        mid = (s[i] + s[i + 1]) / 2
        row = L.row(mid)
        ij = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]  # columns run from left to right: this is counter-clockwise seen from above
        P = np.stack([L.point(s[a], u[a, b]) for a, b in ij], 1)
        if bend is None:
            N = np.stack([L.normal(s[a], u[a, b]) for a, b in ij], 1)
        else:
            c = (u[i, j] + u[i, j + 1]) / 2
            N = np.stack([L.normal(s[a], u[a, b] + np.clip(c - u[a, b], -0.9, 0.9)) for a, b in ij], 1)
        T = np.stack([uv(i, j, a, b) for a, b in ij], 1)
        C = np.stack([colour(a, b) for a, b in ij], 1)
        M = np.stack([L.texel(s[a], u[a, b], row) for a, b in ij], 1) / [WIDTH, HEIGHT]
        k = key(P, N, kind[i, j][:, None], T, C, M)
        t, piece = k[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 19), np.repeat((mid // PIECE).astype(int), 2)
        up = above(t) > 0.01 / STEP**2
        out.append((t[up], piece[up]))

    grid = lambda name, a, u: _grid(verge[name], s[a], u)
    # ---- the road
    kind = np.full((len(s) - 1, 4), ASPHALT)
    slab = concrete[:-1] & concrete[1:]
    kind[slab, 0] = CONCRETE
    line = np.array([maximum_filter1d(v, 61, mode="wrap") for v in lines])

    def road_uv(i, j, a, b):
        return np.stack([(half[a] - np.abs(asphalt[a, b])) / 16, L.pick(line[0], s[a]) * (b < 2) + L.pick(line[1], s[a]) * (b > 2)], -1)

    def road_colour(a, b):
        return np.broadcast_to([0.455, 0.455, 0.465], (len(a), 3))

    strips(asphalt, kind, road_uv, road_colour, sel=kind == ASPHALT)
    strips(asphalt, kind, lambda i, j, a, b: np.stack([(s[a] - SLABS[0][0]) % 1024 / 1024, (b != 0) * 1.0], -1), lambda a, b: np.broadcast_to([0.70, 0.69, 0.665], (len(a), 3)), sel=kind == CONCRETE, bend=True)
    # ---- beside it
    for j, side in enumerate((1, -1)):
        reach = L.pick(L.reach[j], s)
        u = np.minimum(half[:, None] + beyond, np.maximum(reach, half + 0.6)[:, None]) * side
        phase, on = np.zeros((len(s), 2)), np.zeros(len(s) - 1, bool)  # of the kerb that begins or ends at a station
        for q in kerbs[kerbs[:, 0] == side]:
            a, b = np.round(q[1], 1), np.round(q[2], 1)
            m = (s[:-1] + s[1:]) / 2
            k = (m > a) & (m < b) if b <= L.n else (m > a) | (m < b - L.n)
            on |= k
            t = lambda v: (np.where(v < a - 1, v + L.n, v) - q[3]) / q[4] + 0.25
            phase[:-1][k, 0], phase[:-1][k, 1] = t(s[:-1][k]) - np.floor(t(a)), t(s[1:][k]) - np.floor(t(a))
        kind = np.full((len(s) - 1, u.shape[1] - 1), VERGE)
        kind[on, 0] = kind[on, 1] = KERB
        aside = np.abs(u) - half[:, None]
        bare = lambda a, b: grid("bare", a, u[a, b])

        def colour(a, b):
            v = u[a, b] + side * 0.3 * (b == 0)
            g, e = lawn(grid("grass", a, v)), earth(grid("ground", a, v), grid("warm", a, v))
            t = np.clip(grid("bare", a, v) * 2 - 0.5, 0, 1)[:, None]
            return g * (1 - t) + e * t

        order = u if side < 0 else u[:, ::-1]
        kinds = kind if side < 0 else kind[:, ::-1]
        last = u.shape[1] - 1
        real = (lambda b: b) if side < 0 else (lambda b: last - b)
        col = lambda a, b: colour(a, real(b))
        strips(order, kinds, lambda i, j, a, b: np.zeros((len(a), 2)), col, sel=kinds == VERGE)
        strips(order, kinds, lambda i, j, a, b: np.stack([phase[i, (a > i) * 1] / 64, aside[a, real(b)] / 0.95], -1), lambda a, b: np.ones((len(a), 3)), sel=kinds == KERB)
    k, piece = np.concatenate([a for a, _ in out]), np.concatenate([b for _, b in out])
    return k, piece


# ------------------------------------------------------------------------------------ the land in squares


def squares(L, box, smallest, levels, largest, inner=None, limit=None):
    """Squares that get larger with the distance from the track: (x, y, size) of their lower left corners, and the distance."""
    x0, y0, x1, y1 = box
    n = lambda v: np.arange(int(np.ceil(v / largest)))
    c = np.array([(x0 + i * largest, y0 + j * largest) for i in n(x1 - x0) for j in n(y1 - y0)], float)
    size = largest
    done = []
    near = L.tree
    while True:
        d = near.query(c + size / 2)[0]
        if limit is not None:
            ok = d < limit + size * 0.71
            c, d = c[ok], d[ok]
        if size <= smallest:
            done.append(np.c_[c, np.full(len(c), size)])
            break
        cut = d - size * 0.71 < levels[size]
        done.append(np.c_[c[~cut], np.full((~cut).sum(), size)])
        c, size = c[cut], size / 2
        c = np.concatenate([c + (i * size, j * size) for i in (0, 1) for j in (0, 1)])
    return np.concatenate(done)


def fans(cells, unit, x0, y0):
    """Triangles of the squares, whose edges take in the corners of smaller neighbours: (n, 3, 2)."""
    q = np.round((cells[:, :2] - (x0, y0)) / unit).astype(int)
    k = np.round(cells[:, 2] / unit).astype(int)
    size = (q + k[:, None]).max(0) + 1
    corner = np.zeros(size, bool)
    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
        corner[q[:, 0] + a * k, q[:, 1] + b * k] = True
    out, own = [], []
    for w in np.unique(k):
        c = np.flatnonzero(k == w)
        r = np.arange(w)
        ring = np.concatenate([np.c_[r, 0 * r], np.c_[0 * r + w, r], np.c_[w - r, 0 * r + w], np.c_[0 * r, w - r]])
        at = q[c][:, None] + ring[None]
        there = corner[at[..., 0], at[..., 1]]
        plain = there.sum(1) == 4
        a = at[plain][:, [0, w, 2 * w, 3 * w]]
        out += [a[:, [0, 1, 2]], a[:, [0, 2, 3]]]
        own += [c[plain], c[plain]]
        for i in np.flatnonzero(~plain):
            e = at[i][there[i]]
            m = np.broadcast_to(q[c[i]] + w / 2, e.shape)
            out.append(np.stack([m, e, np.roll(e, -1, 0)], 1))
            own.append(np.full(len(e), c[i]))
    return np.concatenate([np.asarray(o, float) for o in out]) * unit + (x0, y0), np.concatenate(own)


class Country:
    """Heights, woods and colours of the land everywhere, near the track from the survey, farther away from free sources."""

    def __init__(self):
        z = np.load(WORK + "/land.npz")
        self.x0, self.y0 = z["x0"] - ORIGIN[0], z["y0"] - ORIGIN[1]
        part = z["known"]
        blur = lambda v, r: gaussian_filter(v, r, truncate=3)
        fill = {}
        for name, k in (("ground", 0), ("leaf", 1)):
            v = z[name].astype(np.float32)
            total, have = np.zeros_like(v), np.zeros(v.shape[:2], np.float32)
            for r in (0.6, 3, 12, 60):
                w = blur(part[..., k], r)
                new = np.stack([blur(v[..., j] * part[..., k], r) for j in range(3)], -1) / np.maximum(w, 1e-4)[..., None]
                g = np.clip(w * 5, 0, 1) * (1 - have)
                total += new * g[..., None]
                have += g
            fill[name] = np.where(have[..., None] > 0.02, total / np.maximum(have, 1e-3)[..., None], v[part[..., k] > 0.5].mean(0))
        self.ground, self.leaf = fill["ground"], fill["leaf"]
        # the photo is newer than the heights: where it shows bright bare ground, the wood has been felled
        c = blur(z["leaf"] * part[..., 1:], (1, 1, 0)) / np.maximum(blur(part[..., 1:], (1, 1, 0)), 1e-3)
        green = (2 * c[..., 1] - c[..., 0] - c[..., 2]) / (c.sum(-1) + 6)
        self.cut = smooth((c.mean(-1) - 100) / 20) * smooth((0.045 - green) / 0.02) * (blur(part[..., 1], 1) > 0.02)
        self.wood = np.nan_to_num(z["wood"], nan=0.6) * (1 - self.cut)
        self.tall = np.nan_to_num(z["tall"], nan=14.0)
        self.known = np.isfinite(z["wood"])

    def at(self, v, xy):
        q = [(xy[..., 1] - self.y0) / 4 - 0.5, (xy[..., 0] - self.x0) / 4 - 0.5]
        if v.ndim == 2:
            return map_coordinates(v, q, order=1, mode="nearest")
        return np.stack([map_coordinates(v[..., j], q, order=1, mode="nearest") for j in range(v.shape[-1])], -1)

    def colours(self, xy):
        """Tint of the ground, how bare it is, tint of the canopy."""
        c = self.at(self.ground, xy)
        s = c.sum(-1) + 6
        green, warm = (2 * c[..., 1] - c[..., 0] - c[..., 2]) / s, (c[..., 0] - c[..., 2]) / s
        bare = 1 / (1 + np.exp((green - 0.032) / 0.006))
        g, e = lawn(c), earth(c.mean(-1), np.clip((warm + 0.004) / 0.075, 0, 1))
        t = np.clip(bare * 2 - 0.5, 0, 1)[..., None]
        leaf = self.at(self.leaf, xy)
        crown = np.clip(CROWN * np.clip((leaf - 30) / (np.array([82.0, 94, 82]) - 30), 0.5, 1.8) ** 0.8, 0.05, 0.8)
        return g * (1 - t) + e * t, bare, crown


def free_heights(xy):
    """Heights from the free tiles of the whole world, for the hills far away."""
    import importlib

    from pyproj import Transformer

    ll = np.stack(Transformer.from_crs(25832, 4326, always_xy=True).transform(xy[..., 0] + ORIGIN[0], xy[..., 1] + ORIGIN[1]), -1)
    terrain = importlib.import_module("terrain")
    terrain.lonlat, terrain.WORK = (lambda v: v), WORK
    return terrain.free_heights(ll, 12) - LEVEL


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def lay(tri, piece, area, kind, colour, only):
    """Cuts an area into the triangles of the ground: what lies inside becomes this kind of ground. only: the kinds it may replace."""
    x0, y0, x1, y1 = area.bounds
    boxes = shapely.box(*(np.stack(np.meshgrid(np.arange(x0, x1, 48.0), np.arange(y0, y1, 48.0)), -1).reshape(-1, 2)[:, [0, 1, 0, 1]] + (0, 0, 48, 48)).T)
    parts = shapely.intersection(area, boxes)
    parts = parts[~shapely.is_empty(parts)]
    may = np.isin(tri[:, 0, 6], only) & ((tri[..., 6] != LAND) | (tri[..., 8] < 0.05 * 65535)).all(1)  # not on the roof of the woods
    which = np.flatnonzero(may)
    shape = shapely.polygons(tri[which][..., :2] * STEP)
    t, p = shapely.STRtree(parts).query(shape, predicate="intersects")
    order = np.argsort(t, kind="stable")
    own, first = np.unique(t[order], return_index=True)
    new, new_piece, gone = [], [], []

    def fill(i, g, inside):
        q = triangulate(g)
        if not len(q):
            return
        k = tri[which[i]].astype(float)
        A = np.c_[k[:, :2] * STEP, np.ones(3)]
        w = np.concatenate([q.reshape(-1, 2), np.ones((q.size // 2, 1))], 1) @ np.linalg.inv(A)
        v = (w @ k).reshape(-1, 3, 19)
        if inside:
            v[..., 6], v[..., 7], v[..., 8] = kind, 65535, 0
            v[..., 9:12] = colour(q) * 255
        else:
            v[..., 6] = k[0, 6]
        new.append(np.round(v))
        new_piece.append(np.full(len(q), piece[which[i]]))

    for i, js in zip(own, np.split(p[order], first[1:])):
        i = int(i)
        inner = shapely.union_all(shapely.intersection(shape[i], parts[js])) if len(js) > 1 else shapely.intersection(shape[i], parts[js[0]])
        if inner.area < 1e-3:
            continue
        gone.append(which[i])
        if inner.area > shape[i].area * 0.9995:
            inner = shape[i]
        else:
            fill(i, shapely.difference(shape[i], inner), False)
        fill(i, inner, True)
    keep = np.ones(len(tri), bool)
    keep[gone] = False
    new, new_piece = np.concatenate(new).astype(tri.dtype), np.concatenate(new_piece)
    up = above(new) > 0
    print("  laid %.1f ha: %d triangles became %d" % (area.area / 1e4, len(gone), up.sum()))
    return np.concatenate([tri[keep], new[up]]), np.concatenate([piece[keep], new_piece[up]])


def slopes(f, xy, e):
    dx, dy = (f(xy + d) - f(xy - d) for d in (np.array([e, 0.0]), np.array([0.0, e])))
    n = np.stack([-dx, -dy, np.full(dx.shape, 2 * e)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def unique(t):
    """The different corners of some triangles in the plane, and where each triangle finds its own."""
    q = np.round(t.reshape(-1, 2) * 8).astype(np.int64)
    _, first, back = np.unique(q[:, 0] * (1 << 32) + q[:, 1], return_index=True, return_inverse=True)
    return t.reshape(-1, 2)[first], back.reshape(-1, 3)


def land(L, C):
    """What lies beside the ribbon, up to 400 m from the track."""
    lo, hi = L.p.min(0) - 440, L.p.max(0) + 440
    x0, y0 = np.floor(lo / 32) * 32
    cells = squares(L, (x0, y0, *hi), 4, {8: 26, 16: 60, 32: 130}, 32, limit=390)
    # not under the ribbon
    m = cells[:, :2] + cells[:, 2:] / 2
    s, u, d = L.find(m)
    reach = np.where(u > 0, L.pick(L.reach[0], s), L.pick(L.reach[1], s))
    cells = cells[np.abs(u) + cells[:, 2] * 0.71 > reach - 1.8]
    known = np.isfinite(ground(cells[:, :2] + cells[:, 2:] / 2))
    cells = cells[known]
    t, own = fans(cells, 4.0, x0, y0)
    v, tri = unique(t)
    s, u, d = L.find(v)
    reach = np.where(u > 0, L.pick(L.reach[0], s), L.pick(L.reach[1], s))
    under = np.clip((reach - np.abs(u)) / 2.5, 0, 1)
    z = ground(v)
    bad = ~np.isfinite(z)
    z[bad] = 0
    lifted = smooth((d - 39) / 13) * smooth((C.at(C.wood, v) - 0.35) / 0.4)
    top = lifted * C.at(C.tall, v) * 0.55  # the tops of the trees stand out of it, see woods.py
    P = np.c_[v, z + top - 0.75 * under]
    N = slopes(lambda q: np.nan_to_num(ground(q)), v, 2.0)
    # the canopy bulges
    rough = np.random.default_rng(3).normal(0, 1, (len(v), 2)) * 0.28 * lifted[:, None]
    N[:, :2] += rough
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    tint, bare, crown = C.colours(v)
    wood = smooth((C.at(C.wood, v) - 0.3) / 0.4)
    below = (wood * smooth((C.at(C.tall, v) - 4) / 6))[:, None]
    colour = tint * (1 - below) + FLOOR * below
    colour = colour * (1 - lifted[:, None]) + 0.72 * crown * lifted[:, None]
    bare = bare * (1 - wood)
    k = key(P, N, LAND, np.c_[bare, lifted], colour, np.broadcast_to(FREE_LIT, (len(v), 2)))
    ok = ~bad[tri].any(1)
    k = k[tri[ok]]
    middle = v[tri[ok]].mean(1)
    piece = (L.tree.query(middle)[1] // PIECE).astype(int)
    return k, piece


def pressed(P, tri, near, gap=2.0):
    """Heights of the far country's corners. Its large squares would lie across narrow valleys like lids: they go down until all of
    them are at least "gap" below the land near the track."""
    z, none = P[:, 2].copy(), np.zeros((0, 3, 3), np.float32)
    start = (near - [0, 0, gap]).astype(np.float32)
    up = np.broadcast_to(np.array([0, 0, 1], np.float32), start.shape)
    for _ in range(20):
        R = rays.Rays(np.c_[P[:, :2], z][tri], none, none[..., :2], np.ones((1, 1), bool))
        what, by = R.first(start, up)
        hit = what >= 0
        if not hit.any():
            break
        need, down = np.zeros(len(tri)), np.zeros(len(z))
        np.maximum.at(need, what[hit], by[hit])
        for j in range(3):
            np.maximum.at(down, tri[:, j], need)
        z -= down + 0.05 * (down > 0)
    assert not hit.any(), "the far country still covers land near the track"
    print("  far country: %d of %d corners pressed down, by up to %.0f m" % ((z < P[:, 2]).sum(), len(z), (P[:, 2] - z).max()))
    return z


def far(L, C, near):
    """The whole country around, in large squares: seen only from afar, and cut down where the track runs.
    near: the triangles of the ribbon and of the land beside it."""
    lo, hi = L.p.min(0) - 6500, L.p.max(0) + 6500
    x0, y0 = np.floor(lo / 512) * 512
    cells = squares(L, (x0, y0, *hi), 64, {128: 260, 256: 900, 512: 2600}, 512)
    t, own = fans(cells, 64.0, x0, y0)
    v, tri = unique(t)
    d = L.tree.query(v)[0]
    free = free_heights(v)
    z = ground(v)
    k = np.isfinite(z)
    print("  far heights: free tiles differ from the survey by %.1f m on average" % np.abs(free[k] - z[k]).mean())
    z = np.where(k, z, free)
    wood = np.where(C.at(C.known.astype(float), v) > 0.9, C.at(gaussian_filter(C.wood, 4), v), 0.55)
    noise = gaussian_filter(np.random.default_rng(8).normal(0, 1, (400, 400)), 1.5) * 5
    q = np.stack([(v[:, 0] - v[:, 0].min()) / 300 % 398, (v[:, 1] - v[:, 1].min()) / 300 % 398])
    unknown = C.at(C.known.astype(float), v) <= 0.9
    wood = np.where(unknown, np.clip(0.55 + map_coordinates(noise, q, order=1), 0, 1), wood)
    w = smooth((wood - 0.4) / 0.25)
    # well below the land near the track as far as that reaches, so that the two never get mixed up
    z = z + w * np.where(unknown, 14, C.at(gaussian_filter(C.tall, 4), v)) * 0.8 * smooth((d - 330) / 90) - 9 * (1 - smooth((d - 380) / 130))
    tint, bare, crown = C.colours(v)
    tint = np.where(unknown[:, None], LAWN * 0.92, tint)
    crown = np.where(unknown[:, None], CROWN, crown)
    colour = tint * (1 - w[:, None]) + crown * w[:, None]
    P = np.c_[v, z]
    q = np.unique(near[..., :3].reshape(-1, 3), axis=0) * STEP
    P[:, 2] = pressed(P, tri, q[L.tree.query(q[:, :2])[0] < 300])
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    N = np.zeros_like(P)
    for j in range(3):
        np.add.at(N, tri[:, j], n)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    k = key(P, N, LAND, np.c_[bare * 0, w], colour, np.broadcast_to(FREE_LIT, (len(v), 2)))
    return k[tri]


def make(name):
    """One of the two parts of the ground near the track, with the pieces it belongs to."""
    L, C = lap(), Country()
    tri, piece = (ribbon if name == "ribbon" else land)(L, *([C] if name == "land" else []))
    P = pickle.load(open(WORK + "/paved.pkl", "rb"))
    grey = lambda q: np.clip(np.clip(C.at(C.ground, q), 40, 230) / 128 * np.array([0.455, 0.455, 0.465]) * [1.0, 0.985, 0.96], 0.28, 0.78)
    for area, kind in ((P["ground"], ASPHALT), (P["apron"], FLAT)):
        tri, piece = lay(tri, piece, area, kind, grey, [VERGE if name == "ribbon" else LAND])
    return tri, piece


def main():
    with multiprocessing.Pool(2) as pool:
        (a, pa), (b, pb) = pool.map(make, ("ribbon", "land"), chunksize=1)
    c = far(lap(), Country(), np.concatenate([a, b]))
    print("ribbon: %d triangles" % len(a))
    print("land: %d triangles; heights %.0f to %.0f" % (len(b), b[..., 2].min() * STEP, b[..., 2].max() * STEP))
    print("far country: %d triangles" % len(c))
    assert min((above(t) > 0).all() for t in (a, b, c)), "a triangle faces down"
    np.savez(WORK + "/ground.npz", ribbon=a, ribbon_piece=pa, land=b, land_piece=pb, far=c)


if __name__ == "__main__":
    main()
