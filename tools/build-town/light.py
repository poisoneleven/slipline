"""The light in the town, worked out beforehand: nothing there ever moves, only the car does.

Sun: every surface that turns towards the sun and lies near the lap gets a place in one large picture, the light map, which
says how much of the sun reaches each spot. The road and what lies beside it are rolled out into strips, 10 cm per texel, so
that the picture stays sharp at the flat angle at which a driver looks along the road; the car finds in them the shade it
drives through. Everything else gets rectangles, coarser farther away. Rectangles that are all sun or all shade are left out:
their corners point into a ramp from dark to bright at the edge of the picture instead, and so do the corners of small and
distant things.
Sky: every corner knows how much light it gets from the sky and from everything around it, over three bounces, in colour.

    light.py work/town.bytes work/sight.npz work/tex work/light.npz

Takes about five minutes on four cores.
"""

import os
import sys
import time

import numba
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import carsun
import rays
import sight
from evening import SKY, SUN, SUNLIGHT, heaven
from export import STEP
from mesh import MATERIALS
from rays import LEAF
from read import Town, uv_steps

WIDTH = 4096
RAMP = (256, 16)  # the ramp at the lower left of the light map (texels)
GUTTER = 2  # texels around every rectangle; the ground has more, because one looks along it
GROUND_GUTTER = 4
# The strips: rows of the picture, each with an equal part of the lap. Half a road at 10 cm per texel, the rest coarser.
ROWS, MARGIN = 15, 48  # texels at both ends of a row, where the road already goes on
INNER, OUTER, INNER_TEXELS, OUTER_TEXELS = 6.0, 14.6, 10.0, 6.25  # m from the middle of the road; texels per metre
STRIP_HALF = int(np.ceil(INNER * INNER_TEXELS + (OUTER - INNER) * OUTER_TEXELS)) + 2
FINE = 0.10  # m per texel on the road
FAR = 120.0  # from here on (m from the lap) corners are enough
_linear = lambda c: np.where(np.asarray(c) <= 0.04045, np.asarray(c) / 12.92, ((np.asarray(c) + 0.055) / 1.055) ** 2.4)
RANGE = 1.6  # the brightest light from around that can be stored
RELIEF = 0.1  # window sills, shutters and the like stick out of a wall less than this (m)


def patches(town, size=1.0):
    """Triangles of one material that lie close together and face the same way: they are seen or not seen together."""
    p = town.solid.pos[town.solid.tri]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    k = np.argmax(np.abs(n), 1)
    face = k * 2 + (np.take_along_axis(n, k[:, None], 1)[:, 0] > 0)
    q = np.floor(p.mean(1) * STEP / size).astype(np.int64)
    q -= q.min(0)
    return np.unique(((q[:, 0] * 20000 + q[:, 1]) * 2000 + q[:, 2]) * 48 + town.solid.material * 6 + face, return_inverse=True)[1]


def in_sight(town, seen):
    """All triangles that can be seen from anywhere on the lap."""
    p = patches(town)
    some = np.zeros(p.max() + 1, bool)
    some[p[np.concatenate(seen)]] = True
    return np.flatnonzero(some[p] | (town.solid.material == LEAF))


# ---------------------------------------------------------------------------- rectangles


def joined(P, normal, ground):
    """Numbers the flat faces: triangles joined along an edge that lie in one plane."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    q = P.reshape(-1, 3)
    vid = np.unique((q[:, 0] * 1000003 + q[:, 1]) * 40009 + q[:, 2], return_inverse=True)[1].reshape(-1, 3)
    e = np.sort(np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]]), 1)
    t = np.tile(np.arange(len(P)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, t = e[o], t[o]
    same = (e[1:] == e[:-1]).all(1)
    a, b = t[:-1][same], t[1:][same]
    ok = ~ground[a] & ~ground[b] & ((normal[a] * normal[b]).sum(1) > 0.9998)
    return connected_components(coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(len(P), len(P))), False)[1]


def density(d, ground):
    """m per texel at a distance d from the middle of the road."""
    steps = np.array([2.5, 2.5, 2.5, 5, 10]) if ground else np.array([1.6, 1.6, 2.4, 5, 9])
    return FINE * steps[np.searchsorted([7, 14, 28, 60], d)]


def blocks(V, away):
    """The ground is cut into squares of 4 m near the road and up to 64 m far away. Its triangles rarely cross their borders,
    because ground.py makes it in the same squares; the ones that do are counted in squares shifted by half, or larger ones."""
    lo, hi = V[..., :2].min(1), V[..., :2].max(1)
    key = np.full((len(V), 3), -1, np.int64)
    first = np.searchsorted([14, 28, 60], away)
    for j, size in enumerate((4.0, 8.0, 16.0, 32.0, 64.0)):
        for shift in (0.0, size / 2):
            k = np.floor((lo + 0.011 + shift) / size)
            ok = (key[:, 0] < 0) & (first <= j) & (hi - 0.011 + shift <= (k + 1) * size).all(1)
            key[ok] = np.c_[np.full(ok.sum(), j * 2 + (shift > 0)), k[ok]].astype(np.int64)
    rest = np.flatnonzero(key[:, 0] < 0)
    key[rest] = np.c_[np.full(len(rest), 10), rest, rest]
    return key


def unroll(lap, points, near):
    """Metre of the lap and metres to its left, for points near the given metres of it. Smooth, also in bends."""
    n = len(lap["x"])
    xy, h = np.stack([lap["x"], lap["y"]], 1).astype(float), np.unwrap(lap["heading"].astype(float))
    turns = np.round((h[-1] - h[0]) / (2 * np.pi)) * 2 * np.pi  # a whole lap turns round once
    h = np.r_[h, h[0] + turns]
    s = near.astype(float).copy()
    for _ in range(12):
        i = np.floor(s).astype(int)
        f = s - i
        j = i % n
        a = h[j] * (1 - f) + h[j + 1] * f
        d = points - (xy[j] * (1 - f)[..., None] + xy[(j + 1) % n] * f[..., None])
        along, left = d[..., 0] * np.cos(a) + d[..., 1] * np.sin(a), d[..., 1] * np.cos(a) - d[..., 0] * np.sin(a)
        s += np.clip(along / np.maximum(1 - lap["k"][j] * left, 0.3), -3, 3)
    return s, left


def strip_texels(length, s, left, row):
    """Where a place beside the road lies in its row (texels)."""
    inner = np.clip(left, -INNER, INNER)
    return np.stack(
        [MARGIN + (s - row * length / ROWS) * (WIDTH - 2 * MARGIN) * ROWS / length, STRIP_HALF + inner * INNER_TEXELS + (left - inner) * OUTER_TEXELS], -1
    )


class Charts:
    """The places in the light map: for each triangle the number of its strip or rectangle (or -1) and where its corners lie
    in it (texels); for each strip or rectangle its size in texels and whether it is ground. The strips come first."""

    def __init__(self, town, tri):
        s = town.solid
        P = s.pos[s.tri[tri]]
        V = P * STEP
        n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
        area = np.linalg.norm(n, axis=1) / 2
        n /= np.maximum(2 * area, 1e-12)[:, None]
        m = s.material[tri]
        self.V, self.normal, self.area = V, n, area
        xy = np.stack([town.lap["x"], town.lap["y"]], 1)
        d, i = cKDTree(xy).query(np.concatenate([V.mean(1, keepdims=True), V], 1)[..., :2].reshape(-1, 2), workers=-1)
        self.away = away = d.reshape(-1, 4).min(1)
        nearest = i.reshape(-1, 4)[:, 0]
        ground = (m < 3) & (n[:, 2] > 0.8)
        self.of, self.q = np.full(len(V), -1), np.zeros((len(V), 3, 2))

        # ---- strips
        length = town.length
        k = np.flatnonzero(ground & (away < OUTER))
        along, left = unroll(town.lap, V[k][..., :2], np.repeat(nearest[k][:, None], 3, 1))
        row = np.clip(np.floor(along.mean(1) / length * ROWS), 0, ROWS - 1).astype(int)
        q = strip_texels(length, along, left, row[:, None])
        turn = lambda q: (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])
        per = turn(q) / 2 / np.maximum(area[k], 1e-9)  # texels per square metre
        ok = (np.abs(left).max(1) <= OUTER) & (np.abs(along - nearest[k][:, None]).max(1) < 14) & ((per > 20) & (per < 260) | (area[k] < 1e-3))
        k, q, row, along, left = k[ok], q[ok], row[ok], along[ok], left[ok]
        self.of[k], self.q[k] = row, q
        # near the ends of a row the road is painted in both
        more = []
        for step in (-1, 1):
            other = row + step
            j = np.flatnonzero(np.abs(along.mean(1) - np.where(step < 0, row, row + 1) * length / ROWS) < 5)
            shift = np.where(other[j] < 0, length, np.where(other[j] >= ROWS, -length, 0))
            more.append((k[j], other[j] % ROWS, strip_texels(length, along[j] + shift[:, None], left[j], (other[j] % ROWS)[:, None])))
        self.more = [np.concatenate(v) for v in zip(*more)]

        # ---- rectangles: squares of ground, and flat faces of houses
        sunny = n @ SUN > 0.03
        rest = ground & (self.of < 0)
        face = joined(P, n, ground)
        key = np.zeros((len(V), 3), np.int64)
        key[rest] = blocks(V[rest], away[rest])
        key[~ground] = np.stack([np.full((~ground).sum(), -1), face[~ground], face[~ground]], 1)
        key[self.of >= 0] = -2
        chart = np.unique(key, axis=0, return_inverse=True)[1].ravel()
        k = chart.max() + 1
        N = np.zeros((k, 3))
        for j in range(3):
            N[:, j] = np.bincount(chart, n[:, j] * area, minlength=k)
        first = np.full(k, len(V), np.int64)
        np.minimum.at(first, chart, np.arange(len(V)))
        is_ground = ground[first]
        N[is_ground] = (0, 0, 1)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        U = np.stack([-N[:, 1], N[:, 0], 0 * N[:, 0]], 1)
        flat = np.linalg.norm(U, axis=1) < 0.05
        edges = V[first][:, [1, 2, 0]] - V[first]
        U[flat] = edges[np.arange(k), np.argmax(np.linalg.norm(edges, axis=2), 1)][flat]
        U[is_ground] = (1, 0, 0)
        U -= N * (U * N).sum(1)[:, None]
        U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)
        W = np.cross(N, U)
        xy = np.stack([(V * U[chart][:, None]).sum(2), (V * W[chart][:, None]).sum(2)], 2)
        lo, hi = np.full((k, 2), np.inf), np.full((k, 2), -np.inf)
        for j in (0, 1):
            np.minimum.at(lo[:, j], chart, xy[..., j].min(1))
            np.maximum.at(hi[:, j], chart, xy[..., j].max(1))
        near_by = np.full(k, np.inf)
        np.minimum.at(near_by, chart, away)
        light = np.zeros(k, bool)
        light[chart[sunny]] = True
        light[chart[self.of >= 0]] = False
        t = np.where(is_ground, density(near_by, True), density(near_by, False))
        t = np.maximum(t, (hi - lo).max(1) / 900)
        # neighbouring squares count their texels from the same place, so that nothing shows where they meet
        lo = np.where(is_ground[:, None], np.floor(lo / t[:, None] + 0.02) * t[:, None], lo)
        size = hi - lo
        good = light & (near_by < FAR) & (size.min(1) > np.maximum(0.45, 1.5 * t)) & (size.max(1) > 3 * t)
        number = np.full(k, -1)
        number[good] = ROWS + np.arange(good.sum())
        mine = np.flatnonzero(number[chart] >= 0)
        c = chart[mine]
        gutter = np.where(is_ground, GROUND_GUTTER, GUTTER)
        self.of[mine] = number[c]
        self.q[mine] = (xy[mine] - lo[c][:, None]) / t[c][:, None, None] + gutter[c][:, None, None]
        # a whole number of blocks of four texels, so that the smaller copies of the picture keep rectangles apart
        w, h = (np.ceil((size[good] / t[good][:, None] + 2 * gutter[good][:, None] - 0.05) / 4).astype(np.int64) * 4).T
        self.w, self.h = np.r_[np.full(ROWS, WIDTH), w], np.r_[np.full(ROWS, 2 * STRIP_HALF), h]
        self.ground = np.r_[np.ones(ROWS, bool), is_ground[good]]


@numba.njit(cache=True)
def _fill(q, V, chart, w, h, start, beyond, dist, tall, who, at):
    """For each texel the nearest point of the rectangle's triangles, if it is not far away; the highest one wins.
    beyond: the ground goes on outside of its triangles, walls do not."""
    for i in range(len(q)):
        c = chart[i]
        W, H, base = w[c], h[c], start[c]
        ax, ay, bx, by, cx, cy = q[i, 0, 0], q[i, 0, 1], q[i, 1, 0], q[i, 1, 1], q[i, 2, 0], q[i, 2, 1]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-9:
            continue
        x0, x1 = max(0, int(np.floor(min(ax, bx, cx) - 2.6))), min(W - 1, int(np.ceil(max(ax, bx, cx) + 1.6)))
        y0, y1 = max(0, int(np.floor(min(ay, by, cy) - 2.6))), min(H - 1, int(np.ceil(max(ay, by, cy) + 1.6)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5, y + 0.5
                a = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / den
                b = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / den
                g = 1 - a - b
                a0, b0, g0 = a, b, g
                d = 0.0
                if a < 0 or b < 0 or g < 0:
                    d = 1e9
                    for e in range(3):
                        ux, uy = (ax, ay) if e == 0 else (bx, by) if e == 1 else (cx, cy)
                        vx, vy = (bx, by) if e == 0 else (cx, cy) if e == 1 else (ax, ay)
                        ex, ey = vx - ux, vy - uy
                        l = ex * ex + ey * ey
                        s = 0.0 if l < 1e-12 else min(1.0, max(0.0, ((px - ux) * ex + (py - uy) * ey) / l))
                        dx, dy = px - ux - s * ex, py - uy - s * ey
                        r = dx * dx + dy * dy
                        if r < d:
                            d = r
                            if e == 0:
                                a, b, g = 1 - s, s, 0.0
                            elif e == 1:
                                a, b, g = 0.0, 1 - s, s
                            else:
                                a, b, g = s, 0.0, 1 - s
                    if d > 5.0:
                        continue
                    if beyond[c]:
                        a, b, g = a0, b0, g0
                k = base + y * W + x
                z = a * V[i, 0, 2] + b * V[i, 1, 2] + g * V[i, 2, 2]
                if d < dist[k] - 1e-6 or (d <= dist[k] + 1e-6 and z > tall[k]):
                    dist[k], tall[k], who[k] = d, z, i
                    for j in range(3):
                        at[k, j] = a * V[i, 0, j] + b * V[i, 1, j] + g * V[i, 2, j]


@numba.njit(cache=True)
def _grow(value, known, w, h, start, rounds):
    """Fills the rest of each rectangle from its neighbours, and what is still left with the middle value."""
    for c in range(len(w)):
        W, H, base = w[c], h[c], start[c]
        total, count = 0.0, 0
        for k in range(base, base + W * H):
            if known[k]:
                total += value[k]
                count += 1
        for _ in range(rounds):
            new = []
            for y in range(H):
                for x in range(W):
                    k = base + y * W + x
                    if known[k]:
                        continue
                    s, n = 0.0, 0
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            u, v = x + dx, y + dy
                            if 0 <= u < W and 0 <= v < H and known[base + v * W + u]:
                                s += value[base + v * W + u]
                                n += 1
                    if n:
                        new.append((k, s / n))
            for k, v in new:
                value[k] = v
                known[k] = True
        for k in range(base, base + W * H):
            if not known[k]:
                value[k] = total / max(count, 1)


@numba.njit(cache=True)
def _soften(value, w, h, start):
    """Each texel gets a little of its neighbours in the same rectangle (a cubic B-spline). Or the shadows of thin things, like the
    arm of a street lamp, would look like strings of beads. The game makes the edges a little sharper again."""
    for c in range(len(w)):
        W, H, base = w[c], h[c], start[c]
        for step, count, lines, across in ((1, W, H, W), (W, H, W, 1)):
            for line in range(lines):
                k = base + line * across
                before = value[k]
                for i in range(count):
                    here = value[k]
                    after = value[k + step] if i < count - 1 else here
                    value[k] = (before + 4 * here + after) / 6
                    before, k = here, k + step


@numba.njit(cache=True)
def _pack(w, h, order, width):
    """Lays rectangles into a strip: always where the skyline is lowest."""
    sky = np.zeros(width // 4, np.int64)
    sky[: RAMP[0] // 4] = RAMP[1]
    x, y = np.zeros(len(w), np.int64), np.zeros(len(w), np.int64)
    for i in order:
        n = w[i] // 4
        best, at = 1 << 60, 0
        j = 0
        while j + n <= len(sky):
            top = 0
            for q in range(j, j + n):
                if sky[q] > top:
                    top = sky[q]
                    if top >= best:
                        break
            if top < best:
                best, at = top, j
            j += 1
        x[i], y[i] = at * 4, best
        sky[at : at + n] = best + h[i]
    return x, y, sky.max()


# ---------------------------------------------------------------------------- light


def lit(R, at, normal, su, sv, ways, spots):
    """Mean over the ways: each starts from another spot of the texel (su, sv: its half sides)."""

    def work(a, b):
        out = np.zeros(b - a, np.float32)
        for w, (i, j) in zip(ways, spots):
            o = at[a:b] + su[a:b] * i + sv[a:b] * j + normal[a:b] * 0.015
            out += R.free(o.astype(np.float32), np.broadcast_to(w, o.shape))
        return out / len(ways)

    return np.concatenate(rays.share(work, len(at)))


def average_colours(town, folder):
    """What each triangle's texture looks like on average (linear), times its tint."""
    s = town.solid
    out = np.zeros((len(s.tri), 3))
    q = rays.spread(6)
    a, b = np.sqrt(q[:, 0]), q[:, 1]
    bary = np.stack([1 - a, a * (1 - b), a * b], 1)
    for m, name in enumerate(MATERIALS[:6]):
        k = np.flatnonzero(s.material == m)
        im = Image.open(os.path.join(folder, name + ".png")).convert("RGBA")
        t = np.asarray(im, float) / 255
        tint = _linear(s.colour[s.tri[k]][..., :3].mean(1) / 255)
        if name in ("atlas", "leaf"):
            uv = np.einsum("qc,nck->nqk", bary, s.uv[s.tri[k]] / uv_steps(name))
            v = t[np.clip(((1 - uv[..., 1]) * len(t)).astype(int), 0, len(t) - 1), np.clip((uv[..., 0] * len(t)).astype(int), 0, len(t) - 1)]
            wall = np.clip((v[..., 3:] - 0.55) / 0.4, 0, 1) if name == "atlas" else np.ones(v.shape[:2] + (1,))
            w = np.ones(v.shape[:2] + (1,)) if name == "atlas" else v[..., 3:] + 1e-3
            out[k] = (_linear(v[..., :3]) * (1 - wall + wall * tint[:, None]) * w).sum(1) / w.sum(1)
        else:
            out[k] = _linear(t[..., :3]).reshape(-1, 3).mean(0) * tint
    fronts = s.material == MATERIALS.index("front")
    page = s.colour[s.tri[:, 0], 0]
    for p in np.unique(page[fronts]):
        k = np.flatnonzero(fronts & (page == p))
        t = np.asarray(Image.open(os.path.join(folder, "front%d.png" % p)).convert("RGB"), float) / 255
        uv = np.einsum("qc,nck->nqk", bary, s.uv[s.tri[k]] / uv_steps("front"))
        out[k] = _linear(t[np.clip(((1 - uv[..., 1]) * len(t)).astype(int), 0, len(t) - 1), np.clip((uv[..., 0] * len(t)).astype(int), 0, len(t) - 1)]).mean(1)
    return np.clip(out, 0, 0.9)


def main(source, sights, textures, target):
    t0 = time.time()
    log = lambda *a: print("%5.0f s" % (time.time() - t0), *a, flush=True)
    town = Town(source)
    seen = sight.load(sights)
    tri = in_sight(town, seen["seen"])
    solid = tri[town.solid.material[tri] != LEAF]
    C = Charts(town, solid)
    n = C.w * C.h
    start = np.r_[0, np.cumsum(n)]
    log(
        "%d triangles in sight; strips with %.1f and %d rectangles with %.1f million texels"
        % (len(solid), n[:ROWS].sum() / 1e6, len(n) - ROWS, n[ROWS:].sum() / 1e6)
    )
    cover = np.asarray(Image.open(os.path.join(textures, "leaf.png")).convert("RGBA"))[..., 3] > 127
    R, solid_ids, owner = rays.of_town(town, np.arange(len(town.trees)), cover)
    log("ready for rays")

    # ---- the sun on the texels
    own = np.r_[np.flatnonzero(C.of >= 0), C.more[0]]
    chart, q = np.r_[C.of[C.of >= 0], C.more[1]], np.concatenate([C.q[C.of >= 0], C.more[2]])
    total = start[-1]
    dist, tall, who, at = np.full(total, 1e9, np.float32), np.full(total, -1e9, np.float32), np.full(total, -1, np.int32), np.zeros((total, 3), np.float32)
    _fill(q, C.V[own], chart, C.w, C.h, start, C.ground, dist, tall, who, at)
    del dist, tall
    k = np.flatnonzero(who >= 0)
    c = np.repeat(np.arange(len(n)), n)[k]
    normal = C.normal[own][who[k]].astype(np.float32)
    # half a texel to the right and up, in metres, from how each triangle lies in its rectangle
    e1, e2, v1, v2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], C.V[own][:, 1] - C.V[own][:, 0], C.V[own][:, 2] - C.V[own][:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    area = np.where(np.abs(area) < 1e-6, np.inf, area)[:, None] * 2
    su = ((v1 * e2[:, 1:] - v2 * e1[:, 1:]) / area).astype(np.float32)[who[k]]
    sv = ((v2 * e1[:, :1] - v1 * e2[:, :1]) / area).astype(np.float32)[who[k]]
    for h in (su, sv):  # slivers
        h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True) / 0.6, 1)
    log("%.1f million texels to light" % (len(k) / 1e6))
    w4, s4 = rays.sun_ways(4), np.array([(-0.5, -0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, 0.5)])
    v = lit(R, at[k], normal, su, sv, w4, s4)
    log("sun, first look")
    value, known = np.zeros(total, np.float32), np.zeros(total, bool)
    value[k], known[k] = v, True
    edge = _edges(value, known, C.w, C.h, start)[k]
    j = np.flatnonzero(edge)
    s16 = rays.spread(16) * 2 - 1
    value[k[j]] = lit(R, at[k[j]], normal[j], su[j], sv[j], rays.sun_ways(16)[np.random.default_rng(1).permutation(16)], s16)
    log("sun, again where it changes (%.1f million)" % (len(j) / 1e6))
    lo, hi = np.full(len(n), np.inf), np.full(len(n), -np.inf)
    np.minimum.at(lo, c, value[k])
    np.maximum.at(hi, c, value[k])
    even = hi - lo < 0.07
    even[:ROWS] = False
    _grow(value, known, C.w, C.h, start, 3)
    _soften(value, C.w, C.h, start)
    keep = np.flatnonzero(~even)
    order = keep[np.lexsort((-C.w[keep], -C.h[keep], keep >= ROWS))]  # strips first
    x, y, height = _pack(C.w, C.h, order, WIDTH)
    height = int(np.ceil(height / 16) * 16)
    assert height <= 8192, "too tall for some phones: make far-off surfaces coarser (density)"
    log("%d of %d rectangles are needed: %.1f million texels, picture %d x %d" % (len(keep), len(n), n[keep].sum() / 1e6, WIDTH, height))
    picture = np.ones((height, WIDTH), np.float32)
    ramp = np.clip((np.arange(RAMP[0]) + 0.5 - 8) / (RAMP[0] - 16), 0, 1)
    picture[: RAMP[1], : RAMP[0]] = ramp
    for i in keep:
        picture[y[i] : y[i] + C.h[i], x[i] : x[i] + C.w[i]] = value[start[i] : start[i + 1]].reshape(C.h[i], C.w[i])

    car = car_sun(town, R)
    log(
        "sun on the car: %.0f %% of the lanes, %.0f %% of the road below"
        % (
            100 * car[:, abs(np.arange(car.shape[1]) - carsun.HALF + 0.5) < 3 * carsun.TEXELS].mean() / 255,
            100 * value[: start[ROWS]].reshape(ROWS, -1, WIDTH)[:, abs(np.arange(2 * STRIP_HALF) - STRIP_HALF + 0.5) < 3 * INNER_TEXELS].mean(),
        )
    )

    # ---- the sun on the corners of everything else
    s = town.solid
    P = s.pos[s.tri[tri]] * STEP
    N = s.normal[s.tri[tri]] / 127.0
    middle = P.mean(1, keepdims=True)
    inside = P + (middle - P) * np.minimum(0.06 / np.maximum(np.linalg.norm(middle - P, axis=2, keepdims=True), 1e-6), 0.5)
    flat = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    leaf = s.material[tri] == LEAF
    chart = np.full(len(tri), -1)
    chart[~leaf] = C.of
    mapped = chart >= 0
    mapped[mapped] = ~even[chart[mapped]]
    place = np.zeros((len(tri), 3, 2), np.float32)
    t = np.flatnonzero(mapped)
    own = np.full(len(tri), -1)
    own[~leaf] = np.arange(len(solid))
    place[t] = C.q[own[t]] + np.stack([x, y], 1)[chart[t]][:, None]
    share = np.zeros((len(tri), 3), np.float32)
    flatly = np.flatnonzero((chart >= 0) & ~mapped)
    share[flatly] = ((lo + hi) / 2)[chart[flatly]][:, None]
    todo = np.flatnonzero((chart < 0) & (leaf | ((N @ SUN).max(1) > 0.02)))
    o, nn = inside[todo].reshape(-1, 3).astype(np.float32), np.repeat(flat[todo], 3, 0).astype(np.float32)
    turn = np.where(leaf[todo].repeat(3) & (nn @ SUN < 0), -1.0, 1.0)[:, None]  # leaves are lit from both sides
    key = np.unique(np.round(np.c_[o * 100, nn * turn * 20]).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = key[1]
    zero = np.zeros((len(f), 3), np.float32)
    got = lit(R, o[f], (nn * turn)[f].astype(np.float32), zero, zero, rays.sun_ways(8), np.zeros((8, 2)))
    share[todo] = got[key[2].ravel()].reshape(-1, 3)
    place[~mapped] = np.stack([8 + share[~mapped] * (RAMP[0] - 16), np.full((np.sum(~mapped), 3), RAMP[1] / 2)], -1)
    log("sun on %.2f million corners" % (len(f) / 1e6))

    # ---- light from the sky and from everything around
    colour = average_colours(town, textures)
    around = gather(town, R, solid_ids, owner, colour, tri, inside, N, flat, leaf, log)
    np.savez(
        target,
        tri=tri,
        place=place / (WIDTH, height),
        share=share,
        around=np.sqrt(np.clip(around / RANGE, 0, 1)).astype(np.float32),
        mapped=mapped,
        picture=np.round(picture * 255).astype(np.uint8),
        rows=y[:ROWS] + STRIP_HALF,
        car=car.reshape(-1, WIDTH),
    )
    log("written")


def car_sun(town, R):
    """What reaches the upper half of a car: (rows, texels across, texels along)."""
    n, lap = town.length, town.lap
    s, step = carsun.metres(n)

    def point(s, left):
        i = np.floor(s).astype(int)
        f, i, j = s - i, i % n, (i + 1) % n
        x, y, z = (lap[k][i] * (1 - f) + lap[k][j] * f for k in "xyz")
        return np.stack(np.broadcast_arrays(x - np.sin(lap["heading"][i]) * left, y + np.cos(lap["heading"][i]) * left, z), -1)

    work = lambda a, b: carsun.sun(R, point, s.ravel()[a:b], step)
    return np.concatenate(rays.share(work, s.size, 1024), 1).reshape(2 * carsun.HALF, len(s), WIDTH).transpose(1, 0, 2)


@numba.njit(cache=True)
def _edges(value, known, w, h, start):
    """Texels near a change between sun and shade."""
    out = np.zeros(len(value), np.bool_)
    for c in range(len(w)):
        W, H, base = w[c], h[c], start[c]
        for y in range(H):
            for x in range(W):
                k = base + y * W + x
                if not known[k]:
                    continue
                v = value[k]
                e = 0.0 < v < 1.0
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        a, b = x + dx, y + dy
                        if 0 <= a < W and 0 <= b < H and known[base + b * W + a] and value[base + b * W + a] != v:
                            e = True
                out[k] = e
    return out


def gather(town, R, solid_ids, owner, colour, tri, inside, N, flat, leaf, log, few=48, many=192):
    """What arrives at each corner from all around: first the light that every triangle gives off is worked out."""
    s = town.solid
    V = s.pos[s.tri[solid_ids]] * STEP
    c = V.mean(1).astype(np.float32)
    n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    n = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    own = colour[solid_ids]
    # trunks come after the town's own triangles, leaves are counted by whose they are
    leaves = np.flatnonzero(s.material == LEAF)
    shades = np.concatenate([colour[leaves], np.zeros((len(owner) - len(leaves), 3))])
    grown = owner >= 0
    shades[grown] = _linear(np.stack([town.trees[k] for k in "rgb"], 1)[owner[grown]] / 255) * 0.42
    green = shades * (0.33 * SUNLIGHT + 0.55 * SKY)  # what a leaf gives off, on average
    zero = np.zeros_like(c)
    direct = np.where(n @ SUN > 0.02, 1, 0)
    k = np.flatnonzero(direct)
    sun = np.zeros(len(c))
    sun[k] = lit(R, c[k], n[k], zero[k], zero[k], rays.sun_ways(4), np.zeros((4, 2))) * (n[k] @ SUN)
    log("sun on all surfaces")
    ways = rays.dome(few)

    def meet(a, b):
        d = rays.turned(ways, n[a:b])
        o = np.repeat(c[a:b] + n[a:b] * 0.02, few, 0)
        m = R.first(o, d.reshape(-1, 3), 250.0)[0].astype(np.int32).reshape(-1, few)
        return m, (heaven(d) * (m == -1)[..., None]).mean(1)

    met, above = (np.concatenate(v) for v in zip(*rays.share(meet, len(c), 20000)))
    log("surroundings of all surfaces")
    gives = np.zeros((len(c) + 1, 3))  # the last one: trunks and what else has no number
    base = own * (sun[:, None] * SUNLIGHT)

    def light_of(met, gives):
        """Without that of the sky."""
        out = np.zeros(met.shape + (3,))
        w = met <= -2
        out[w] = green[-2 - met[w]]
        q = met >= 0
        out[q] = gives[np.minimum(met[q], len(c))]
        return out

    gives[:-1] = base + own * SKY * 0.5
    gives[-1] = 0.12
    for _ in range(3):
        got = above + np.concatenate([light_of(met[a : a + 100000], gives).mean(1) for a in range(0, len(met), 100000)])
        gives[:-1] = base + own * got
    log("three bounces; surfaces give off %.2f on average" % gives.mean())

    # the corners, each once
    o = inside.reshape(-1, 3).astype(np.float32)
    nn = N.reshape(-1, 3).astype(np.float32)
    ff = np.repeat(flat, 3, 0)
    ff = np.where(((nn * ff).sum(1) < 0)[:, None], -ff, ff).astype(np.float32)
    key = np.unique(np.round(np.c_[s.pos[s.tri[tri]].reshape(-1, 3), nn * 60, ff * 20]).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = key[1]
    # A wall gets its light in front of its relief. Right beside a sill it is darker, but only there, and not all the way to the
    # next corner. What lies deeper than the wall, and what has something big beside it, is measured on its surface.
    far = np.full(len(f), 0.02, np.float32)
    wall = np.flatnonzero((np.abs(ff[f, 2]) < 0.3) & ~leaf[f // 3])
    side = np.c_[-ff[f[wall], 1], ff[f[wall], 0], np.zeros(len(wall))]
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    up = np.cross(ff[f[wall]], side)

    def alone(a, b):
        turn = np.arange(8) * np.pi / 4
        d = (side[a:b, None] * np.cos(turn)[:, None] + up[a:b, None] * np.sin(turn)[:, None]).astype(np.float32)
        p = np.repeat(o[f[wall[a:b]]] + ff[f[wall[a:b]]] * RELIEF, 8, 0)
        return (R.first(p, d.reshape(-1, 3), 0.3)[0].reshape(-1, 8) == -1).all(1)

    alone = np.concatenate(rays.share(alone, len(wall), 20000))
    far[wall[alone]] = RELIEF
    log("%.0f %% of the walls' corners get their light in front of the relief" % (100 * alone.mean()))
    ways = rays.dome(many)

    def collect(a, b):
        i = f[a:b]
        d = rays.turned(ways, nn[i])
        start = np.repeat(o[i] + ff[i] * far[a:b, None] + nn[i] * 0.01, many, 0)
        m = R.first(start, d.reshape(-1, 3), 250.0)[0].reshape(-1, many)
        return (light_of(m, gives) + heaven(d) * (m == -1)[..., None]).mean(1).astype(np.float32)

    got = np.concatenate(rays.share(collect, len(f), 6000))
    log("light from around at %.2f million corners: %.2f on average" % (len(f) / 1e6, got.mean()))
    return got[key[2].ravel()].reshape(len(tri), 3, 3)


if __name__ == "__main__":
    main(*sys.argv[1:5])
