"""Trees with their light worked out beforehand, close up and as pictures for the distance (billboard impostors).

crowns.png: how much sun reaches each leaf card and each side of a trunk, through the tree's own crown. The sun always comes from
the same side and trees stand in four ways only, so four of these say it all. At the bottom lies the same ramp from dark to
bright as in the light map, for hedges and fences.
trees.png: every kind of tree, standing in four ways, seen from eight sides, 128 texels tall. Red: the sun on it, green: the
light from the sky on it, blue: how much of it is wood, alpha: where the tree is. The shader puts the colours of the single
tree and of the light back in, so that a picture looks just like the model it stands for.

    foliage.py work/town.bytes work/tex work/foliage.npz        writes the two pictures into work/tex as well
"""
import os
import sys
import time

import numpy as np
from PIL import Image

import rays
from export import UV
from light import RAMP, SKY, _linear
from rays import SUN
from read import TREES, Town

WIDTH, SIDE = 1024, (24, 12, 6)  # of the picture; of a card of a detailed tree, of a simple one, of wood (texels)
VIEWS, WAYS, TALL = 8, 4, 128
_over = 4  # rays per texel, each way
MARGIN = 0.04  # room around a tree in its picture, in tree heights
WALLSIDE, BELOW = _linear((0.66, 0.69, 0.72)), _linear((0.46, 0.44, 0.40))  # light from the sides and from below (SceneLook.cs)
AIR = 0.6 * SKY + 0.4 * WALLSIDE  # colour of the light from the sky as leaves get it
bright = lambda c: c @ np.array([0.2126, 0.7152, 0.0722])
SEE_THROUGH = 0.25  # this share of the sunlight goes through a leaf (Town.hlsl)
LEAK = 0.15  # and this share gets into the shade (Town.hlsl)


class Shape:
    """A tree one unit high as cards: four corners each. wood: which cards are trunk and branches."""

    def __init__(self, parts):
        P, N, T, C, W = [], [], [], [], []
        for name, q, mesh in parts:
            t = mesh.tri.reshape(-1, 2, 3)
            assert (t[:, 0, 0] == t[:, 1, 0]).all() and (t[:, 0, 2] == t[:, 1, 1]).all(), "a tree is made of cards"
            k = np.c_[t[:, 0], t[:, 1, 2]]
            P.append(q[k])
            N.append(mesh.normal[k] / 127.0)
            T.append(mesh.uv[k] / UV["leaf"] if name == "leaf" else np.full(k.shape + (2,), -1.0))
            C.append(mesh.colour[k] / 255.0)
            W.append(np.full(len(k), name != "leaf"))
        self.at, self.normal, self.uv, self.colour, self.wood = (np.concatenate(v) for v in (P, N, T, C, W))
        self.normal /= np.maximum(np.linalg.norm(self.normal, axis=2, keepdims=True), 1e-9)

    def sky(self):
        """Light from the sky at each corner, as a share of what an open place gets."""
        z = self.normal[..., 2:]
        e = np.where(z > 0, WALLSIDE + (SKY - WALLSIDE) * z, WALLSIDE + (BELOW - WALLSIDE) * -z)
        return bright(e) / bright(AIR) * self.colour[..., 3]

    def rays(self, cover):
        k = [[0, 1, 2], [0, 2, 3]]
        tri = lambda v: v[:, k].reshape((-1, 3) + v.shape[2:])
        far = np.array([[[0, 0, -9.0], [0.01, 0, -9], [0, 0.01, -9]]])
        self.solid = np.flatnonzero(self.wood)
        self.leaf = np.flatnonzero(~self.wood)
        return rays.Rays(np.concatenate([tri(self.at[self.wood]), far]), tri(self.at[~self.wood]), tri(self.uv[~self.wood]), cover)


def turned(v, way):
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][way]
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def crowns(shapes, cover):
    """The sun on every card, and where its corners lie in the picture (texels) when the tree stands the first way."""
    size = [np.where(s.wood, SIDE[2], SIDE[0] if i < TREES // 2 else SIDE[1]) for i, s in enumerate(shapes)]
    order = np.argsort(-np.concatenate(size), kind="stable")
    flat = np.concatenate(size)
    x, y = np.zeros(len(flat), int), np.zeros(len(flat), int)
    cx = cy = 0
    row = flat[order[0]]
    for i in order:
        if cx + flat[i] > WIDTH:
            cx, cy, row = 0, cy + row, flat[i]
        x[i], y[i] = cx, cy
        cx += flat[i]
    tall = int(np.ceil((cy + row) / 4) * 4)
    im = np.zeros((RAMP[1] + WAYS * tall, WIDTH), np.float32)
    im[: RAMP[1]] = 1
    im[: RAMP[1], : RAMP[0]] = np.clip((np.arange(RAMP[0]) + 0.5 - 8) / (RAMP[0] - 16), 0, 1)
    places, first = [], 0
    spots, ways = rays.spread(8), rays.sun_ways(8)
    for s, k in zip(shapes, size):
        n = len(k)
        R = s.rays(cover)
        a, b, d = s.at[:, 0], s.at[:, 1] - s.at[:, 0], s.at[:, 3] - s.at[:, 0]
        face = np.cross(b, d)
        face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-12)
        own = np.repeat(np.arange(n), k * k)
        at = np.arange(len(own)) - np.repeat(np.r_[0, np.cumsum(k * k)][:-1], k * k)
        u, v = at % k[own], at // k[own]
        for way in range(WAYS):
            sun = turned(ways, -way % 4)  # the tree stands still, the sun goes around it
            got = np.zeros(len(own), np.float32)
            for q, w in zip(spots, sun):
                p = a[own] + b[own] * ((u + q[0]) / k[own])[:, None] + d[own] * ((v + q[1]) / k[own])[:, None]
                side = np.sign(face[own] @ w)[:, None]
                got += R.free(p + face[own] * side * 2e-3 + w * 1e-3, np.broadcast_to(w, p.shape), 3.0)
            im[RAMP[1] + way * tall + y[first + own] + v, x[first + own] + u] = got / len(sun)
        edge = 0.5
        corner = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        places.append(np.stack([x[first : first + n], y[first : first + n] + RAMP[1]], 1)[:, None] + edge + corner[None] * (k[:, None, None] - 2 * edge))
        first += n
    return im, places, tall


def look(s, R, texture, way, view, half, over=4):
    """The tree standing one of four ways, seen from one of eight sides: sun, sky, wood, cover."""
    a = view / VIEWS * 2 * np.pi
    ahead, right = np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a), -np.cos(a), 0])  # the camera looks this way
    w = int(np.ceil((half + MARGIN) * 2 * TALL / (1 + 2 * MARGIN) / 4) * 4)
    px = (1 + 2 * MARGIN) / TALL
    gx, gy = np.meshgrid((np.arange(w * over) + 0.5) / over * px - w * px / 2, (np.arange(TALL * over) + 0.5) / over * px - MARGIN)
    back = -way % 4
    o = turned((right * gx[..., None] - ahead * 3 + np.array([0, 0, 1.0]) * gy[..., None]).reshape(-1, 3), back)
    d = np.broadcast_to(turned(ahead, back), o.shape)
    what, far = R.first(o, d, 9.0)
    hit = np.flatnonzero(what != -1)
    t = what[hit]
    card = np.where(t >= 0, s.solid[np.minimum(np.maximum(t, 0) // 2, max(len(s.solid) - 1, 0))] if len(s.solid) else 0, s.leaf[np.maximum(-2 - t, 0) // 2])
    p = o[hit] + d[hit] * far[hit, None]
    c0, e1, e2 = s.at[card, 0], s.at[card, 1] - s.at[card, 0], s.at[card, 3] - s.at[card, 0]
    v = np.clip(((p - c0) * e2).sum(1) / np.maximum((e2 * e2).sum(1), 1e-12), 0, 1)
    u = np.clip(((p - c0 - e2 * v[:, None]) * e1).sum(1) / np.maximum((e1 * e1).sum(1), 1e-12), 0, 1)
    f = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1)
    at = lambda x: (x[card] * f.reshape(f.shape + (1,) * (x.ndim - 2))).sum(1)
    n = at(s.normal)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    wood = s.wood[card]
    uv = at(s.uv)
    k = len(texture)
    grey = np.where(wood, 1.0, texture[np.clip(((1 - uv[:, 1]) * k).astype(int), 0, k - 1), np.clip((uv[:, 0] * k).astype(int), 0, k - 1)])
    sun = turned(SUN, back)
    free = LEAK + (1 - LEAK) * R.free(p - d[hit] * 2e-3 + sun * 2e-3, np.broadcast_to(sun, p.shape), 3.0)
    face = n @ sun
    parts = np.zeros((len(o), 4))
    parts[hit, 0] = grey * free * (np.clip(face, 0, 1) + SEE_THROUGH * np.clip(-face, 0, 1))
    parts[hit, 1] = grey * at(s.sky()[..., None])[:, 0]
    parts[hit, 2] = wood
    parts[hit, 3] = 1
    m = parts.reshape(TALL, over, w, over, 4).mean((1, 3))
    m[..., :3] /= np.maximum(m[..., 3:], 1e-6)
    return m


def bleed(m, rounds=24):
    """Colours go on beyond the edge of the tree, so that no dark rim appears when the picture gets smaller."""
    known = m[..., 3] > 0.02
    for _ in range(rounds):
        total, count = np.zeros_like(m[..., :3]), np.zeros(known.shape)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                k = np.roll(known, (dy, dx), (0, 1))
                total += np.roll(m[..., :3], (dy, dx), (0, 1)) * k[..., None]
                count += k
        new = ~known & (count > 0)
        m[new, :3] = total[new] / count[new][:, None]
        known |= new
    return m


def _one(job):
    i, way, view = job
    return look(_shapes[i], _rays[i], _texture, way, view, _half[i], _over)


def pictures(shapes, texture, cover):
    global _shapes, _rays, _texture, _half
    kinds = shapes[: TREES // 2]
    _shapes, _texture = kinds, texture
    _rays = [s.rays(cover) for s in kinds]
    _half = [np.linalg.norm(s.at[..., :2], axis=2).max() for s in kinds]
    jobs = [(i, way, view) for i in range(len(kinds)) for way in range(WAYS) for view in range(VIEWS)]
    import multiprocessing

    with multiprocessing.get_context("fork").Pool() as pool:
        out = pool.map(_one, jobs, chunksize=4)
    wide = [out[i * WAYS * VIEWS].shape[1] for i in range(len(kinds))]
    # two rows of kinds: each a field of eight sides times four ways
    x = y = 0
    place, limit = [], 2048
    for w in wide:
        if x + w * VIEWS > limit:
            x, y = 0, y + TALL * WAYS
        place.append((x, y, w))
        x += w * VIEWS
    sheet = np.zeros((int(np.ceil((y + TALL * WAYS) / 4) * 4), limit, 4), np.float32)
    for (i, way, view), m in zip(jobs, out):
        a, b, w = place[i]
        sheet[b + way * TALL : b + (way + 1) * TALL, a + view * w : a + (view + 1) * w] = bleed(m)
    return sheet, place


def surroundings(town, shapes, cover, log):
    """For each tree: the share of sun that other things leave to the lower and the upper half of its crown, and of the sky."""
    t = town.trees
    R, _, _ = rays.of_town(town, np.arange(len(t)), cover)
    log("ready for rays")
    half = np.array([np.linalg.norm(s.at[..., :2], axis=2).max() for s in shapes])[t["model"]] * t["height"]
    base = np.stack([t["x"], t["y"], t["z"]], 1).astype(float)
    a = np.cross(SUN, (0, 0, 1.0))
    a /= np.linalg.norm(a)
    b = np.cross(a, SUN)
    q = rays.spread(24) * 2 - 1
    out = np.zeros((len(t), 3), np.float32)

    def work(i, j):
        n = j - i
        for m, (lo, hi) in enumerate(((0.12, 0.5), (0.5, 0.95))):
            c = base[i:j] + np.array([0, 0, 1.0]) * (t["height"][i:j] * (lo + hi) / 2)[:, None]
            r, h = half[i:j], t["height"][i:j]
            o = c[:, None] + a * (q[:, :1] * r[:, None, None] * 0.8) + b * (q[:, 1:] * (hi - lo) / 2 * h[:, None, None]) + SUN * (np.hypot(r, h * 0.3) * 1.05 + 0.1)[:, None, None]
            out[i:j, m] = R.free(o.reshape(-1, 3), np.broadcast_to(SUN, (n * len(q), 3))).reshape(n, -1).mean(1)
        d = rays.dome(48).astype(float)
        c = base[i:j] + np.array([0, 0, 1.0]) * (t["height"][i:j] * 0.65)[:, None]
        o = c[:, None] + d * np.stack([half[i:j], half[i:j], t["height"][i:j] * 0.4], 1)[:, None] * 1.1 + d * 0.1
        out[i:j, 2] = R.free(o.reshape(-1, 3), np.broadcast_to(d, (n, 48, 3)).reshape(-1, 3)).reshape(n, -1).mean(1)
        return out[i:j].copy()

    return np.concatenate(rays.share(work, len(t), 500))


def main(source, textures, target):
    t0 = time.time()
    log = lambda *a: print("%5.0f s" % (time.time() - t0), *a, flush=True)
    town = Town(source)
    leaf = np.asarray(Image.open(os.path.join(textures, "leaf.png")).convert("RGBA"), float) / 255
    cover, grey = leaf[..., 3] > 0.5, bright(_linear(leaf[..., :3]))
    shapes = [Shape(p) for p in town.shapes]
    im, places, tall = crowns(shapes, cover)
    Image.fromarray(np.round(im[::-1] * 255).astype(np.uint8)).save(os.path.join(textures, "crowns.png"), optimize=True)
    log("crowns.png", im.shape, "sun on %.0f %% of the leaves" % (100 * im[RAMP[1] :].mean()))
    sheet, place = pictures(shapes, grey, cover)
    sheet[..., :2] = np.sqrt(np.clip(sheet[..., :2], 0, 1))
    Image.fromarray(np.round(np.clip(sheet[::-1], 0, 1) * 255).astype(np.uint8)).save(os.path.join(textures, "trees.png"), optimize=True)
    log("trees.png", sheet.shape, os.path.getsize(os.path.join(textures, "trees.png")) // 1024, "KB")
    around = surroundings(town, shapes, cover, log)
    log("light at the trees: sun %.2f below, %.2f above, sky %.2f" % tuple(around.mean(0)))
    np.savez(target, around=around, kinds=np.array(place), sheet=sheet.shape[:2], crowns=np.array([im.shape[1], im.shape[0], tall]), **{"place%d" % i: p for i, p in enumerate(places)})
    log("written")


if __name__ == "__main__":
    main(*sys.argv[1:4])
