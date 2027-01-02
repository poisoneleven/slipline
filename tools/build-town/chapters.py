"""Puts together what the game reads: only what can be seen from the lap, with its light, sorted for drawing.

The lap is divided into chapters of 64 m. While the camera is in a chapter, the game draws what can be seen from anywhere in it
(sight.py) and nothing else. Everything that is ever in sight lies once in about thirty large groups of up to 65000 corners;
each group knows for each chapter which of its triangles to draw. So a frame needs one draw call for each group in sight, and
nothing has to be copied while driving.

    chapters.py work/town.bytes work/sight.npz work/light.npz work/foliage.npz work/tex ../../…/Town/town.bytes

Walls that wear a photograph (fronts.py) make up a group for each page of pictures. The pages themselves are files of their own,
which the game fetches while one can play already; here are only small copies of them, to be seen until then.

The file (little-endian, TownFile.cs reads it): "TOWN", version 8; the lap (one sample per metre); a text; where the road lies
in the light map; the barriers; a table of blocks; the blocks, each compressed on its own (raw deflate). Inside, numbers are
stored as differences: meshes as in pack.py, everything else to its predecessor, all lowest bytes first, then the higher ones.
"""
import os
import struct
import sys
import time
import zlib

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

import eac
import fronts
import light as baked
import pack
import rays
import sight
from evening import SUN, heaven
from export import STEP, TILE, UV_WRAP
from foliage import AIR, Shape
from light import INNER, INNER_TEXELS, MARGIN, OUTER_TEXELS, RAMP, RANGE, ROWS, STRIP_HALF, WIDTH, _linear
from mesh import MATERIALS, triangulate
from rays import LEAF
from read import TREES, Town, _unpack
from trees import BARK, KINDS

VERSION = 8
CHAPTER = 64  # m
EDGE = 1  # slices (8 m) before and after a chapter that count as well
CORNERS = 65000  # per group: they are counted with 16 bits
PIECE = 1 << 20  # bytes of the light map unpacked at a time
SHAPE = 64  # tree models are stored this tall (m), so that the steps are small enough
KIND = TREES // 2  # kinds of trees: the first half of the shapes, the other half are simpler models of the same kinds
PLAIN = (900.5 / 1024, 1 - 265 / 1024)  # an evenly light grey spot in the leaf texture (the rail of the railing) …
GREY = 232 / 255  # … and its colour: trunks and branches are painted with it
FADE = 6.0  # m over which a tree turns into its picture (Town.hlsl)
NEAREST, TIMES = 40.0, 10.0  # the picture takes over at ten times the height of the tree, but not closer than this (m)
ASIDE = 5.5  # m the camera can be beside the middle of the road
AHEAD = 70.0  # what lies at most this many degrees to the side of the way the road goes is "ahead"
EXTRA = 3  # see pack.merge
SURFACES = ("asphalt", "paving", "grass", "roof")  # the layers of surfaces.png
LAID = [(8.0, 0), (2.4, 0), (3.0, 0), (2.4, 0.6), (7.0, 0), (2.6, 0), (5.0, 0), (9.0, 0)]  # metres per texture, its turn (Town.hlsl)
PROFILE, LIGHT, CROWNS, SHAPES, HORIZON, BARRIERS, WOODS, GROUND, HOUSES, HEDGES, CLOSED, FRONTS, PAGES, CARSUN = range(14)  # kinds of blocks
SHADOW = 0.62, (0.0, 0.10, 0.19)  # how much darker a barrier's shadow is than the sunny ground, and its colour


# ------------------------------------------------------------------------------------ writing numbers


def _planes(v, count):
    """Differences, zigzagged, as planes of bytes."""
    d = np.diff(np.asarray(v).astype(np.int64), prepend=0)
    return pack._planes(pack._zigzag(d, count), count)


def _pack(raw):
    z = zlib.compressobj(9, zlib.DEFLATED, -15)
    return z.compress(raw) + z.flush()


def _index(keys):
    """Numbers equal corners alike, in the order in which they first appear."""
    k = np.random.default_rng(5).integers(1, 1 << 63, keys.shape[1], dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    h = np.zeros(len(keys), np.uint64)
    with np.errstate(over="ignore"):
        for j in range(keys.shape[1]):
            h ^= (keys[:, j].astype(np.int64).astype(np.uint64) + np.uint64(j + 1)) * k[j]
            h = (h ^ (h >> np.uint64(31))) * np.uint64(0x9E3779B97F4A7C15)
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return keys[first[order]], rank[inv.ravel()]


def _runs(rows, ahead):
    """rows: which chapters a thing is seen from; ahead: from which of them it can lie ahead of the camera. As runs of chapters:
    how many there are, then their first ones, their lengths, and for how many chapters of each the thing can lie ahead."""
    e = np.diff(np.pad(rows.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    who, start = np.nonzero(e == 1)
    _, stop = np.nonzero(e == -1)
    last = np.maximum.accumulate(np.where(rows & ahead, np.arange(rows.shape[1]) + 1, 0), 1)[who, stop - 1]
    return np.bincount(who, minlength=len(rows)), start, stop - start, np.maximum(last - start, 0)


def _written(rows, ahead):
    count, *runs = _runs(rows, ahead)
    return struct.pack("<i", len(runs[0])) + _planes(count, 1) + b"".join(_planes(v, 1) for v in runs)


def _middle(rows):
    """The middle of the longest time a thing is in sight; the lap is a circle."""
    n, count = rows.shape
    twice = np.concatenate([rows, rows], 1)
    run, best, at = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
    for c in range(2 * count):
        run = np.where(twice[:, c], run + 1, 0)
        more = run > best
        best, at = np.where(more, run, best), np.where(more, c - (run - 1) / 2, at)
    return at % count


# ------------------------------------------------------------------------------------ the parts


def seen_from(lists, items, slices, chapters):
    """Which of the items are in sight from which chapter; lists: the items in sight per slice."""
    per = CHAPTER // int(sight.SLICE)
    out = np.zeros((items, chapters), bool)
    for c in range(chapters):
        for i in range(c * per - EDGE, min((c + 1) * per, slices) + EDGE):
            out[lists[i % slices], c] = True
    return out


class Ahead:
    """From which chapters a place can lie ahead of the camera: less than AHEAD to the side of the way the road goes."""

    def __init__(self, town, chapters):
        self.at, self.way = [], []
        for c in range(chapters):
            i = np.arange(c * CHAPTER - 8, min((c + 1) * CHAPTER, town.length) + 9, 4) % town.length
            h = town.lap["heading"][i].astype(float)
            p = np.stack([town.lap["x"][i], town.lap["y"][i]], 1).astype(float)
            side = np.stack([-np.sin(h), np.cos(h)], 1)
            self.at.append(np.concatenate([p + side * b for b in (-ASIDE, 0, ASIDE)]))
            self.way.append(np.tile(h, 3))

    def of(self, middle, radius, rows):
        out = np.zeros_like(rows)
        for c in range(rows.shape[1]):
            k = np.flatnonzero(rows[:, c])
            d = middle[k, None, :2] - self.at[c]
            far = np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-6)
            off = np.abs((np.arctan2(d[..., 1], d[..., 0]) - self.way[c] + np.pi) % (2 * np.pi) - np.pi)
            wide = np.arcsin(np.minimum(1, radius[k, None] / far))
            out[k, c] = ((off - wide < np.radians(AHEAD)) | (far < radius[k, None] + 1)).any(1)
        return out


def groups_of(kind, keys, patch, rows, ahead):
    """Sorts triangles (keys: their three corners) by where they are seen and cuts them into blocks. patch: triangles that are
    seen or not seen together; rows: from which chapters, for each triangle."""
    middle = keys[..., :3].mean(1) * STEP
    main = _middle(rows)
    if kind == GROUND:  # 8 m squares along a curve that stays close to itself, a patch at a time
        cell = np.floor((middle - middle.min(0)) / 8).astype(np.int64)
        curve = sum(((cell[:, 0] >> b & 1) << 2 * b) | ((cell[:, 1] >> b & 1) << 2 * b + 1) for b in range(12))
        first = np.unique(patch, return_index=True, return_inverse=True)
        lead = first[1][first[2].ravel()]
        order = np.lexsort((np.arange(len(keys)), patch, curve[lead], np.floor(main[lead])))
    else:  # parts of houses in the order in which they were made: they resemble each other, which saves bytes
        tile = np.floor(middle[:, :2] / TILE).astype(np.int64)
        ids = np.unique(tile[:, 0] * 10000 + tile[:, 1], return_inverse=True)[1]
        turn = np.exp(2j * np.pi * main / rows.shape[1])
        mean = np.bincount(ids, turn.real) + 1j * np.bincount(ids, turn.imag)
        order = np.lexsort((np.arange(len(keys)), ids, (np.angle(mean) % (2 * np.pi))[ids]))
    keys, patch, rows, middle = keys[order], patch[order], rows[order], middle[order]
    run = np.r_[0, np.flatnonzero(np.diff(patch)) + 1]
    size = np.diff(np.r_[run, len(keys)])
    joint = pack.merge(pack.words(rows[run]), size, EXTRA)
    n = joint[-1] + 1
    see = np.zeros((n, rows.shape[1]), bool)
    np.logical_or.at(see, joint, rows[run])
    size = np.bincount(joint, size).astype(np.int64)
    ends = np.cumsum(size)
    # the ball around each
    first = ends - size
    p = keys[..., :3].astype(float) * STEP
    lo, hi = np.minimum.reduceat(p.min(1), first), np.maximum.reduceat(p.max(1), first)
    front = ahead.of((lo + hi) / 2, np.linalg.norm(hi - lo, axis=1) / 2, see)
    corner = _index(keys.reshape(-1, keys.shape[-1]))[1].reshape(-1, 3)
    out, a = [], 0
    while a < len(keys):
        _, new = np.unique(corner[a : a + 90000].ravel(), return_index=True)
        new.sort()
        b = min(a + 90000, len(keys)) if len(new) <= CORNERS else a + new[CORNERS] // 3
        b = ends[np.searchsorted(ends, b, "right") - 1]  # whole patches
        i, j = np.searchsorted(ends, a, "right"), np.searchsorted(ends, b, "left") + 1
        k, tri = _index(keys[a:b].reshape(-1, keys.shape[-1]))
        raw, k, _ = pack.mesh(k, tri.reshape(-1, 3), ends[i:j] - a if kind == GROUND else None)
        raw += struct.pack("<i", j - i) + _planes(size[i:j], 2) + _written(see[i:j], front[i:j])
        out.append((kind, raw, see[i:j].any(0), len(k), size[i:j] @ see[i:j], size[i:j] @ front[i:j], j - i))
        a = b
    return out


def alight(town, tri, file):
    """How bright it is behind these triangles, from 0 (dark) to 1: those of window panes with light behind them (depth.py)."""
    panes, s, out = np.load(file), town.solid, np.zeros(len(tri))
    of = np.flatnonzero(np.isin(s.material[tri], [MATERIALS.index("atlas"), MATERIALS.index("front")]))
    middle = s.pos[s.tri[tri[of]]].mean(1) * STEP
    A, B, C, D = panes["at"].swapaxes(0, 1)
    for k, hit in enumerate(cKDTree(middle).query_ball_point((A + C) / 2, np.linalg.norm(C - A, axis=1) / 2)):
        q, right, up = middle[hit] - A[k], B[k] - A[k], D[k] - A[k]
        out_of = np.cross(right, up) / np.linalg.norm(np.cross(right, up))
        x, y = q @ right / (right @ right), q @ up / (up @ up)
        ok = (np.abs(q @ out_of) < 0.012) & (x > 0) & (x < 1) & (y > 0) & (y < 1)
        out[of[np.asarray(hit, int)[ok]]] = panes["bright"][k]
    return out


def solid_keys(town, L, crowns, lit):
    """The corners of all triangles in sight, ready for the graphics card. lit: how bright it is behind them."""
    s, tri = town.solid, L["tri"]
    c, m = s.tri[tri], s.material[tri]
    leaf, ground = m == LEAF, np.isin(m, [MATERIALS.index(x) for x in SURFACES])
    keys = np.zeros((len(tri), 3, 19), np.int32)
    keys[..., 0:3] = s.pos[c]
    keys[..., 3:6] = s.normal[c]
    keys[..., 7:9] = s.uv[c]
    keys[..., 9:13] = s.colour[c]
    keys[leaf, :, 12] = 0  # leaves: how far away (2 m) a picture takes over; hedges never turn into one
    # which of the four surfaces, and how its texture lies: mostly flat on the ground, then the shader works it out
    way = np.zeros(len(tri), int)
    p = s.pos[c][..., :2] * STEP
    for j, (metres, angle) in enumerate(LAID):
        x, y = np.cos(angle) / metres, np.sin(angle) / metres
        off = s.uv[c] / UV_WRAP - np.stack([p[..., 0] * x + p[..., 1] * y, p[..., 1] * x - p[..., 0] * y], -1)
        way[ground & (way == 0) & (np.abs(off - np.round(off[:, :1])) < 0.012).all((1, 2))] = j + 1
    for k, name in enumerate(SURFACES):
        keys[m == MATERIALS.index(name), :, 6] = k
    keys[..., 6] += 4 * way[:, None]
    keys[way > 0, :, 7:9] = 0
    # photographs: which page
    front = m == MATERIALS.index("front")
    keys[front, :, 6] = keys[front, :, 9]
    keys[front, :, 9] = 255
    # light behind a window pane: in a photograph the less blue the brighter, elsewhere the fourth number of the direction
    keys[front, :, 11] = np.round(255 * (1 - lit[front, None]) ** (1 / 2.2)).astype(int)
    keys[m == MATERIALS.index("atlas"), :, 6] = np.round(127 * lit[m == MATERIALS.index("atlas"), None]).astype(int)
    keys[..., 17:19] = np.round(np.clip(L["place"], 0, 1) * 65535)
    # the road and what is next to it: only its row of the light map, the game works out the rest (TownFile.cs)
    row = np.floor((L["place"][..., 1].mean(1) * L["picture"].shape[0] - RAMP[1]) / (2 * STRIP_HALF)).astype(int)
    strip = L["mapped"] & (m < 3) & (row < ROWS)
    keys[strip, :, 17] = row[strip, None]
    keys[strip, :, 18] = 65535
    keys[leaf, :, 17] = np.round((8 + L["share"][leaf] * (RAMP[0] - 16)) / crowns[0] * 65535)
    keys[leaf, :, 18] = round(RAMP[1] / 2 / crowns[1] * 65535)
    # light from around: the same for corners that only differ in it by a little, and its tint half as fine as its brightness
    _, who = _index(keys.reshape(-1, 19))
    around = L["around"].copy()
    around[leaf] *= np.sqrt(s.colour[c[leaf]][..., 3:] / 255)  # hedges are darker inside and at the foot
    v = around.reshape(-1, 3) * 255.0
    lo, hi, mean = np.full((who.max() + 1, 3), np.inf), np.full((who.max() + 1, 3), -np.inf), np.zeros((who.max() + 1, 3))
    for j in range(3):
        np.minimum.at(lo[:, j], who, v[:, j])
        np.maximum.at(hi[:, j], who, v[:, j])
        mean[:, j] = np.bincount(who, v[:, j]) / np.bincount(who)
    v = np.where(((hi - lo).max(1) < 6)[who][:, None], mean[who], v)
    green = np.round(v[:, 1])
    v = np.stack([green + 2 * np.round((v[:, 0] - green) / 2), green, green + 2 * np.round((v[:, 2] - green) / 2)], 1)
    keys[..., 13:16] = np.clip(v, 0, 255).reshape(-1, 3, 3)
    keys[..., 16] = 255
    return keys, m


def shapes(town, F):
    """The fourteen trees, as tall as SHAPE metres, with their light from the sky and their place in crowns.png."""
    out = []
    width, height = F["crowns"][:2]
    for i, parts in enumerate(town.shapes):
        s = Shape(parts)
        around = np.sqrt(np.clip(s.sky()[..., None] * AIR / RANGE, 0, 1))
        k = np.zeros(s.at.shape[:2] + (19,))
        k[..., 0:3] = np.round(s.at * SHAPE / STEP)
        k[..., 3:6] = np.round(s.normal * 127)
        k[..., 6] = np.where(s.wood, 0, 1)[:, None]  # leaves take the colour of the single tree
        k[..., 7:9] = np.where(s.wood[:, None, None], np.array(PLAIN), s.uv) * 16384
        wood = np.clip((_linear(s.colour[..., :3]) / _linear(GREY)) ** (1 / 2.4) * 1.055 - 0.055, 0, 1)
        k[..., 9:12] = np.where(s.wood[:, None, None], wood, s.colour[..., :3]) * 255
        k[..., 13:16] = around * 255
        k[..., 16] = 255
        k[..., 17:19] = F["place%d" % i] / [width, height] * 65535
        k = np.round(k).astype(np.int32)
        keys, idx = _index(k.reshape(-1, 19))
        quad = idx.reshape(-1, 4)
        out.append(pack.mesh(keys, quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))[0])
    return out


def leaf_colours(town, textures):
    """The colour of the leaves in the texture for each kind of tree, at a brightness of 1: the pictures only know brightness."""
    t = np.asarray(Image.open(os.path.join(textures, "leaf.png")).convert("RGBA"), float) / 255
    colour, cover, n = _linear(t[..., :3]), t[..., 3] > 0.5, len(t)
    out = []
    for parts in town.shapes[:KIND]:
        s = Shape(parts)
        k = np.flatnonzero(~s.wood)
        size = np.linalg.norm(np.cross(s.at[k, 1] - s.at[k, 0], s.at[k, 3] - s.at[k, 0]), axis=1)
        total, weight = np.zeros(3), 0.0
        for (u0, v0), (u1, v1), a in zip(s.uv[k].min(1) * n, s.uv[k].max(1) * n, size):
            box = slice(int(n - v1), int(n - v0)), slice(int(u0), int(u1))
            w = a * cover[box] / max(cover[box].size, 1)
            total, weight = total + (colour[box] * w[..., None]).sum((0, 1)), weight + w.sum()
        total /= max(weight, 1e-9)
        out.append(total / (total @ [0.2126, 0.7152, 0.0722]) if weight > 0 else np.ones(3))
    return np.array(out)


def woods(town, F, soft, slices, chapters, ahead, leaves):
    """All trees that are ever in sight, and from which chapters each is seen as a model and as a picture."""
    t = town.trees
    see = seen_from([a[a < len(t)] for a in soft], len(t), slices, chapters)
    at = np.stack([t["x"], t["y"]], 1).astype(float)
    turns = np.maximum(NEAREST, TIMES * t["height"].astype(float))
    lap = np.stack([town.lap["x"], town.lap["y"]], 1).astype(float)
    near, far = np.zeros_like(see), np.zeros_like(see)
    for c in range(chapters):
        k = np.flatnonzero(see[:, c])
        s = np.arange(c * CHAPTER - 8, min((c + 1) * CHAPTER, town.length) + 9, 2) % town.length
        d = np.linalg.norm(at[k, None] - lap[s], axis=2)
        near[k, c] = d.min(1) - ASIDE < turns[k] + FADE + 1
        far[k, c] = d.max(1) + ASIDE > turns[k] - FADE - 1
    k = np.flatnonzero((near | far).any(1))
    main = _middle(np.where(near[k].any(1)[:, None], near[k], far[k]))
    k = k[np.lexsort((t["y"][k], main))]
    a = F["around"][k]
    cols = [(np.round(t[n][k].astype(float) / STEP), 3) for n in "xyz"]
    cols += [(np.round(t["height"][k] / STEP), 2), (np.round(t["turn"][k] / (np.pi / 2)) % 4, 1), (t["model"][k], 1), (np.round(turns[k] / 2), 1)]
    cols += [(t[n][k], 1) for n in "rgb"]
    cols += [(np.round(a[:, 0] * 255), 1), (np.round(a[:, 1] * 255), 1), (np.round(np.sqrt(np.clip(a[:, 2], 0, 1)) * 255), 1)]
    raw = b"".join(struct.pack("<3H6B", *(int(v) for v in F["kinds"][i]), *(round(255 * c) for c in BARK.get(name, (0.36, 0.3, 0.24))), *(round(200 * c) for c in leaves[i])) for i, name in enumerate(KINDS))
    raw += struct.pack("<i", len(k)) + b"".join(_planes(v, n) for v, n in cols)
    for rows in (near[k], far[k]):
        raw += _written(rows, ahead.of(at[k], 0.6 * t["height"][k].astype(float), rows))
    return raw, near[k], far[k], t["model"][k]


def barriers(town, textures, crowns, picture, log):
    """The barriers across the streets that the lap does not take, where they stand, each with its light and its shadow on the
    ground. They cannot be part of the light map, because they come and go."""
    if not len(town.gates):
        return None, []
    cover = np.asarray(Image.open(os.path.join(textures, "leaf.png")).convert("RGBA"))[..., 3] > 127
    trees = np.flatnonzero(np.min(np.hypot(town.trees["x"][:, None] - town.gates["x"], town.trees["y"][:, None] - town.gates["y"]), 1) < 60)
    R, _, _ = rays.of_town(town, trees, cover)
    ways, dome = rays.sun_ways(8), rays.dome(96)
    height, width = picture
    keys, ranges, shadows = [], [], 0
    for g in town.gates:
        block = town.models[g["model"]]
        parts, _ = _unpack(block["blob"], dict(block, at=0))
        c, s = np.cos(g["yaw"]), np.sin(g["yaw"])
        turn = lambda v: np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)
        first, faces = sum(map(len, keys)), []
        for q in parts:
            P = turn(q.pos * block["a"] + block["origin"])[q.tri] + [g["x"], g["y"], g["z"]]
            N = turn(q.normal / 127.0)[q.tri]
            flat = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
            o = (P + flat[:, None] * 0.03).reshape(-1, 3)
            n3, f3 = N.reshape(-1, 3), np.repeat(flat, 3, 0)
            sun = np.mean([R.free(o, np.broadcast_to(w, o.shape)) for w in ways], 0)
            d = rays.turned(dome, n3)
            what, _ = R.first(np.repeat(o + f3 * 0.02, len(dome), 0), d.reshape(-1, 3), 60.0)
            around = np.where((what == -1)[:, None], heaven(d.reshape(-1, 3)), 0.16).reshape(len(o), -1, 3).mean(1)
            k = np.zeros((len(P), 3, 19), np.int32)
            k[..., 0:3] = np.round(P / STEP)
            k[..., 3:6] = np.round(N * 127)
            k[..., 7:9] = q.uv[q.tri]
            k[..., 9:13] = q.colour[q.tri]
            k[..., 13:16] = np.round(np.sqrt(np.clip(around / RANGE, 0, 1)) * 255).reshape(-1, 3, 3)
            k[..., 16] = 255
            k[..., 17] = np.round((8 + sun.reshape(-1, 3) * (RAMP[0] - 16)) / width * 65535)
            k[..., 18] = round(RAMP[1] / 2 / height * 65535)
            keys.append(k)
            faces.append(P[flat @ SUN > 0.05])
        # the shadow: everything pushed along the light onto the ground, as one flat shape
        P = np.concatenate(faces)
        way = np.broadcast_to(-SUN, (len(P) * 3, 3))
        hit, far = R.first(P.reshape(-1, 3) + SUN * 0.001, way, 30.0)
        ground = np.where((hit >= 0)[:, None], P.reshape(-1, 3) + way * far[:, None], np.nan).reshape(-1, 3, 3)
        low = np.nanmedian(ground[..., 2]) if np.isfinite(ground).any() else g["z"]
        flat = P - SUN * ((P[..., 2:] - low) / SUN[2])
        shape = shapely.union_all(shapely.buffer(shapely.polygons(flat[..., :2]), 0.004)).simplify(0.01)
        t = triangulate(shapely.segmentize(shape, 1.5))
        if len(t):
            o = np.concatenate([t, np.full(t.shape[:2] + (1,), low + 1.2)], 2).reshape(-1, 3)
            hit, far = R.first(o, np.broadcast_to([0, 0, -1.0], o.shape), 3.0)
            z = np.where(hit >= 0, low + 1.2 - far, low)
            free = np.mean([R.free(np.c_[o[:, :2], z + 0.03], np.broadcast_to(w, o.shape)) for w in ways], 0)
            k = np.zeros((len(t), 3, 19), np.int32)
            k[..., 0:3] = np.round(np.c_[o[:, :2], z + 0.02] / STEP).reshape(-1, 3, 3)
            k[..., 5] = 127
            k[..., 7:9] = np.round(np.array(plain_atlas()) * 65535)
            k[..., 9:13] = np.round(np.r_[SHADOW[1], 0] * 255)
            k[..., 13:16] = 160
            k[..., 16] = np.round(SHADOW[0] * free * 255).reshape(-1, 3)
            k[..., 17] = round((8 + RAMP[0] - 16) / width * 65535)
            k[..., 18] = round(RAMP[1] / 2 / height * 65535)
            keys.insert(len(keys) - len(parts), k)  # drawn before the barrier itself
            shadows += len(t)
        ranges.append((first * 3, (sum(map(len, keys)) - first) * 3))
    keys = np.concatenate(keys)
    k, tri = _index(keys.reshape(-1, 19))
    assert len(k) < 65536
    log("%d barriers: %d corners, %d triangles, %d of them shadows on the ground" % (len(ranges), len(k), len(tri) // 3, shadows))
    return pack.mesh(k, tri.reshape(-1, 3))[0], ranges


def plain_atlas():
    import atlas

    return atlas.uv("hall", 11)[:2]


def horizon(town):
    b = town.models[-1]
    parts, _ = _unpack(b["blob"], dict(b, at=0))
    keys = []
    for q in parts:
        k = np.zeros((len(q.tri), 3, 19), np.int32)
        k[..., 0:3] = np.round((q.pos * b["a"] + b["origin"]) / STEP)[q.tri]
        k[..., 3:6], k[..., 7:9], k[..., 9:13] = q.normal[q.tri], q.uv[q.tri], q.colour[q.tri]
        keys.append(k)
    k, tri = _index(np.concatenate(keys).reshape(-1, 19))
    tri = tri.reshape(-1, 3)
    return pack.mesh(k, tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])])[0]


def main(source, sights, light, foliage, textures, target):
    t0 = time.time()
    log = lambda *a: print("%5.0f s" % (time.time() - t0), *a, flush=True)
    town, S, L, F = Town(source), sight.load(sights), np.load(light), np.load(foliage)
    slices, chapters = len(S["seen"]), int(np.ceil(town.length / CHAPTER))
    assert chapters <= 96 and (slices - 1) * sight.SLICE < town.length <= slices * sight.SLICE
    crowns = F["crowns"][:2]
    blocks = []  # kind, raw, three numbers
    ahead = Ahead(town, chapters)

    side = town.side
    blocks.append((PROFILE, zlib.decompress(side["blob"], -15), (int(side["head"][0]), round(side["head"][1] * 1000), 0)))

    # ---- the light map (the game makes the smaller copies itself)
    height, width = L["picture"].shape
    data = eac.encode(L["picture"] / 255.0)
    off = np.abs(eac.decode(data) - L["picture"] / 255)
    data = data.tobytes()
    for a in range(0, len(data), PIECE):
        blocks.append((LIGHT, data[a : a + PIECE], (a, 0, 0)))
    log("light map %d x %d: %.1f MB in memory, off by %.4f on average" % (width, height, len(data) / 1e6, off.mean()))
    im = np.asarray(Image.open(os.path.join(textures, "crowns.png")).convert("L"))[::-1]
    blocks.append((CROWNS, eac.encode(im / 255.0).tobytes(), (im.shape[1], im.shape[0], int(F["crowns"][2]))))
    for raw in shapes(town, F):
        blocks.append((SHAPES, raw, (0, 0, 0)))
    blocks.append((HORIZON, horizon(town), (0, 0, 0)))
    raw, ranges = barriers(town, textures, crowns, (height, width), log)
    if ranges:
        blocks.append((BARRIERS, raw, (0, 0, 0)))
    raw, near, far, kinds = woods(town, F, S["soft"], slices, chapters, ahead, leaf_colours(town, textures))
    blocks.append((WOODS, raw, (0, 0, 0)))
    size = np.array([sum(len(q.tri) for _, _, q in s) for s in town.shapes])
    log("%d trees in sight; per chapter %d as models with %d triangles, %d as pictures (medians)" % (len(near), np.median(near.sum(0)), np.median(size[kinds] @ near), np.median(far.sum(0))))

    # ---- everything solid, and hedges and fences
    lit = alight(town, L["tri"], os.path.join(os.path.dirname(source), "lit.npz"))
    log("%d triangles of window panes with light behind them" % np.count_nonzero(lit))
    keys, m = solid_keys(town, L, crowns, lit)
    patch = baked.patches(town)
    see = seen_from([patch[a] for a in S["seen"]], patch.max() + 1, slices, chapters)
    patch = patch[L["tri"]]
    leaf, piece = sight.pieces(town)
    soft = seen_from([a[a >= len(town.trees)] - len(town.trees) for a in S["soft"]], piece.max() + 1, slices, chapters)
    own = np.zeros(len(town.solid.tri), int)
    own[leaf] = piece
    made_of = {GROUND: SURFACES, HOUSES: ("atlas",), HEDGES: ("leaf",), CLOSED: ("barrier",), FRONTS: ("front",)}
    total, front = np.zeros((len(made_of), chapters), int), np.zeros((len(made_of), chapters), int)
    groups = []
    assert sorted(sum(made_of.values(), ())) == sorted(MATERIALS), "a material was left out"
    for kind, of in made_of.items():
        which = np.isin(m, [MATERIALS.index(x) for x in of])
        k = np.flatnonzero(which)
        ids = own[L["tri"][k]] if kind == HEDGES else patch[k]
        rows = (soft if kind == HEDGES else see)[ids]
        ok = rows.any(1)
        # what has no area is not drawn
        a, b = keys[k][:, 1, :3] - keys[k][:, 0, :3], keys[k][:, 2, :3] - keys[k][:, 0, :3]
        ok &= np.abs(np.cross(a.astype(float), b.astype(float))).max(1) > 0.5
        k = k[ok]
        made = []
        for page in np.unique(keys[k, 0, 6]) if kind == FRONTS else [None]:  # each page of pictures is drawn on its own
            on = keys[k, 0, 6] == page if kind == FRONTS else np.ones(len(k), bool)
            made += groups_of(kind, keys[k[on]], ids[ok][on], rows[ok][on], ahead)
        groups += made
        if not made:
            continue
        total[kind - GROUND], front[kind - GROUND] = sum(g[4] for g in made), sum(g[5] for g in made)
        log("%s: %d triangles, %d corners in %d blocks, %d patches; per chapter %d triangles, %d of them ahead (medians)" % (
            ("ground and roofs", "houses", "hedges and fences", "closed streets", "photographed fronts")[kind - GROUND], len(k), sum(g[3] for g in made), len(made), sum(g[6] for g in made), np.median(total[kind - GROUND]), np.median(front[kind - GROUND])))
    for kind, raw, mask, *_ in groups:
        words = [int(sum(1 << b for b in range(32) if w * 32 + b < chapters and mask[w * 32 + b])) for w in range(3)]
        blocks.append((kind, raw, words))
    blocks.append((PAGES, *fronts.small()))
    blocks.append((CARSUN, L["car"].tobytes(), (L["car"].shape[1], L["car"].shape[0], 0)))
    all_ = total.sum(0)
    log("triangles per chapter without trees: %d (median), %d (most), ahead %d (median), %d (most); all lists: %.0f MB" % (np.median(all_), all_.max(), np.median(front.sum(0)), front.sum(0).max(), all_.sum() * 12 / 1e6))

    # ---- the file
    out = [b"TOWN", struct.pack("<7i", VERSION, town.length, len(town.lap), len(town.gates), len(blocks), CHAPTER, ROWS)]
    for name, v in town.lap.items():
        out.append(name.encode().ljust(16, b"\0") + v.astype("<f4").tobytes())
    text = town.notes.encode()
    out.append(struct.pack("<i", len(text)) + text)
    out.append(struct.pack("<9f", width, height, MARGIN, (WIDTH - 2 * MARGIN) * ROWS / town.length, INNER, INNER_TEXELS, OUTER_TEXELS, FADE, RANGE) + L["rows"].astype("<f4").tobytes())
    for g, (a, n) in zip(town.gates, ranges):
        out.append(struct.pack("<ffii", g["from"], g["to"], a, n))
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        packed = list(pool.map(lambda b: _pack(b[1]), blocks))
    for (kind, raw, extra), z in zip(blocks, packed):
        out.append(struct.pack("<iii", kind, len(z), len(raw)) + b"".join(struct.pack("<I", int(v)) for v in extra))
    out += packed
    with open(target, "wb") as f:
        f.write(b"".join(out))
    by = {}
    for (kind, raw, _), z in zip(blocks, packed):
        by[kind] = by.get(kind, 0) + len(z)
    names = ("profile", "light map", "crowns", "tree shapes", "horizon", "barriers", "trees", "ground", "houses", "hedges", "closed streets", "photographed fronts", "small copies of the photographs", "sun on the car")
    log("%.2f MB: %s" % (os.path.getsize(target) / 1e6, ", ".join("%s %.2f" % (names[k], v / 1e6) for k, v in sorted(by.items()))))


if __name__ == "__main__":
    main(*sys.argv[1:7])
