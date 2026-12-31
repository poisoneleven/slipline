"""The light on the ring, worked out beforehand as tools/build-town/light.py does it for the town.

    shine.py [row ...]   writes work/light_map.npy, work/light_car.npy, work/light_ground.npz, work/light_trees.npz; with rows only
                         those (a test)

Sun: the track and what lies within 14.6 m of its middle is rolled out into the light map, which says how much of the sun reaches
each spot; a second picture says it for the upper half of a car (carsun.py); everything else knows it at its corners. Sky: every corner knows how much light arrives from the sky and from all that
stands around, in colour, after two bounces. Trees know both for the lower and the upper part of their crowns; the shade within a
crown is in the pictures that plants.py makes. The lap is worked through in the rows of the light map, each on its own.
"""
import multiprocessing
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ground import ASPHALT, CONCRETE, FLAT, FREE_LIT, KERB, LAND, STEP, TILES, VERGE
from lap import HEIGHT, INNER, INNER_TEXELS, MARGIN, OUTER, OUTER_TEXELS, PIECE, RAMP, ROWS, STRIP, WIDTH, lap
from survey import WORK

sys.path.insert(1, sys.path[0] + "/../build-town")
import carsun  # noqa: E402
import rays  # noqa: E402
from evening import SKY, SUN, SUNLIGHT, heaven  # noqa: E402
from foliage import turned  # noqa: E402
from light import RANGE, _edges, _linear, _soften  # noqa: E402

GAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../unity/Assets/Slipline/Resources/Slipline/")
AROUND = 230.0   # m: what stands farther from the track than this throws no light and no shade on it
TREES = 95.0     # m: the same for single trees
HILLS = 1000.0   # m: from so far away hills and woods may stand before the sun
SINGLE = 14      # models below this one are single trees
LAWN, BARE = np.array([0.80, 0.97, 0.50]), np.array([1.0, 0.94, 0.80])  # as in Ring.hlsl
FREE = np.round(np.array(FREE_LIT) * 65535)
CHUNK = 600000


def albedo(tri, kind):
    """What a triangle looks like from afar (linear)."""
    sheet = np.asarray(Image.open(GAME + "Town/surfaces.png").convert("RGB"), float) / 255
    layer = [_linear(sheet[:, k * 1024 : (k + 1) * 1024]).reshape(-1, 3).mean(0) for k in range(4)]
    tint = (tri[..., 9:12].mean(1) / 255.0) ** 2.2
    if kind != "ground":
        return np.clip(tint * 0.5, 0, 0.85)
    k = tri[:, 0, 6]
    out = np.zeros((len(tri), 3))
    bare = tri[..., 7].mean(1)[:, None] / 65535
    for which, base in ((ASPHALT, layer[0]), (CONCRETE, layer[0]), (VERGE, layer[2] * LAWN), (TILES, layer[3]), (FLAT, layer[1])):
        out[k == which] = base * tint[k == which]
    out[k == KERB] = 0.42, 0.27, 0.25
    m = k == LAND
    out[m] = (layer[2] * tint * (LAWN * (1 - bare) + BARE * bare))[m]
    return np.clip(out, 0, 0.85)


class Scene:
    """Everything that can be in the way of light, for all rows."""

    def __init__(self):
        from plants import KINDS, Tree, model

        self.L = lap()
        G, Z = np.load(WORK + "/ground.npz"), np.load(WORK + "/houses.npz")
        load = lambda f: (np.load(WORK + "/%s.npz" % f)["tri"], np.load(WORK + "/%s.npz" % f)["piece"])
        self.parts = {k: (G[k], G[k + "_piece"]) for k in ("ribbon", "land")}
        self.parts |= {"roof": (Z["roof"], Z["roof_piece"]), "tri": (Z["tri"], Z["piece"]), "things": load("things"), "nets": load("nets")}
        self.far = G["far"]
        solid = [("ribbon", "ground"), ("land", "ground"), ("roof", "ground"), ("tri", "walls"), ("things", "things")]
        every = [(self.parts[k][0], kind) for k, kind in solid] + [(self.far, "ground")]
        self.P = np.concatenate([(t[..., :3] * STEP).astype(np.float32) for t, _ in every])
        self.colour = np.concatenate([albedo(t, kind) for t, kind in every])
        self.middle = self.P.mean(1)
        self.land = np.arange(len(self.P)) >= len(self.P) - len(self.far)
        n = len(self.parts["ribbon"][0])
        self.land[n : n + len(self.parts["land"][0])] = True
        self.trees = {k: v for k, v in np.load(WORK + "/woods.npz").items() if k != "room"}
        self.shapes = [Tree(model(k, d)) for d in (True, False) for k in KINDS]
        self.wide = np.array([np.linalg.norm(s.at[..., :2], axis=2).max() for s in self.shapes] + [0.43, 0.43])
        self.cover = np.asarray(Image.open(WORK + "/sheets/leaf.png").convert("RGBA"))[..., 3] > 127

    def before_sun(self, path):
        """The land that may stand between the sun and places on the lap: which of the triangles."""
        flat, up = SUN[:2] / np.hypot(*SUN[:2]), SUN[2] / np.hypot(*SUN[:2])
        k = np.flatnonzero(self.land)
        c, out = self.middle[k], np.zeros(len(k), bool)
        s, u, _ = self.L.find(path)
        for (x, y), z in zip(path, self.L.surface(s, u)):
            way = (c[:, 0] - x) * flat[0] + (c[:, 1] - y) * flat[1]
            aside = (c[:, 0] - x) * flat[1] - (c[:, 1] - y) * flat[0]
            out |= (way > 0) & (way < HILLS) & (np.abs(aside) < 45) & (c[:, 2] > z + way * up - 25)
        return k[out]

    def plant(self, which):
        """The cards of trees as triangles: wood, leaves with their places in the picture, and whose they are."""
        t = self.trees
        none = np.zeros((0, 3, 3), np.float32)
        wood, leaves, uv, owner = [none], [none], [none[..., :2]], [which[:0]]
        base = np.stack([t["x"], t["y"], t["z"]], 1)
        k = [[0, 1, 2], [0, 2, 3]]
        for m in np.unique(t["model"][which]).astype(int):
            s = self.shapes[m]
            for way in range(4):
                i = which[(t["model"][which] == m) & (t["way"][which] == way)]
                if not len(i):
                    continue
                h, w = t["height"][i][:, None, None, None], t["wide"][i][:, None, None, None]
                p = turned(s.at, way)[None] * h * np.concatenate([w, w, np.ones_like(w)], -1) + base[i][:, None, None]
                for mask, bag in ((s.wood, wood), (~s.wood, leaves)):
                    bag.append(p[:, mask][:, :, k].reshape(-1, 3, 3).astype(np.float32))
                uv.append(np.broadcast_to(s.uv[~s.wood][:, k], (len(i), (~s.wood).sum(), 2, 3, 2)).reshape(-1, 3, 2).astype(np.float32))
                owner.append(np.repeat(i, 2 * (~s.wood).sum()))
        return np.concatenate(wood), np.concatenate(leaves), np.concatenate(uv), np.concatenate(owner)


def lit(R, at, normal, su, sv, ways, spots, up=0.03):
    """How much of the sun arrives: each way starts from another spot of the place (su, sv: its half sides)."""
    out = np.zeros(len(at), np.float32)
    for a in range(0, len(at), CHUNK):
        k = slice(a, a + CHUNK)
        for w, (i, j) in zip(ways, spots):
            o = at[k] + su[k] * i + sv[k] * j + normal[k] * up
            out[k] += R.free(o.astype(np.float32), np.broadcast_to(w, o.shape))
    return out / len(ways)


class Light:
    """Rays through the surroundings of one row, and the light that all surfaces there give off."""

    def __init__(self, S, path, few=16):
        near = lambda q, r: np.flatnonzero(np.isfinite(cKDTree(path).query(q, distance_upper_bound=r)[0]))
        pick = np.union1d(near(S.middle[:, :2], AROUND), np.flatnonzero(S.land[-len(S.far) :]) + len(S.P) - len(S.far))
        pick = np.union1d(pick, S.before_sun(path[::4]))
        t = S.trees
        single = np.flatnonzero(t["model"] < SINGLE)
        single = single[near(np.stack([t["x"], t["y"]], 1)[single], TREES)]
        wood, leaves, uv, owner = S.plant(single)
        self.R = R = rays.Rays(np.concatenate([S.P[pick], wood]), leaves, uv, S.cover)
        self.few = len(pick)
        P = S.P[pick]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        c, own = P.mean(1), S.colour[pick]
        zero = np.zeros_like(c)
        sun = np.zeros(len(c))
        k = np.flatnonzero(n @ SUN > 0.02)
        size = np.linalg.norm(P[k, 1] - P[k, 0], axis=1)[:, None] * 0.25
        side = (P[k, 1] - P[k, 0]) / np.maximum(4 * size, 1e-6) * size
        sun[k] = lit(R, c[k], n[k], side.astype(np.float32), zero[k], rays.sun_ways(3), [(-1, 0), (0, 0), (1, 0)], 0.06) * (n[k] @ SUN)
        shade = _linear(np.clip(t["tint"][owner], 0, 1)) * 0.42
        self.green = shade * (0.33 * SUNLIGHT + 0.55 * SKY)
        self.own, self.normal, self.owner = own, n, owner
        base = own * (sun[:, None] * SUNLIGHT)
        self.gives = np.zeros((len(c) + 1, 3))  # the last one: trunks
        self.gives[:-1], self.gives[-1] = base + own * SKY * 0.5, 0.10
        self.around, _ = self.gather(c + n * 0.06, n, few)
        self.gives[:-1] = base + own * self.around

    def gather(self, at, normal, many, spread=None, limit=260.0):
        """The light that arrives at places (n, 3) facing normal, and the share of the sky they see."""
        ways = rays.dome(many)
        light, sky = np.zeros((len(at), 3), np.float32), np.zeros(len(at), np.float32)
        rng = np.random.default_rng(4)
        step = max(1, CHUNK // many)
        for a in range(0, len(at), step):
            p, n = at[a : a + step], normal[a : a + step]
            d = rays.turned(ways, n).reshape(-1, 3)
            o = np.repeat(p, many, 0)
            if spread is not None:  # from places around the corner
                o = o + rng.uniform(-1, 1, (len(o), 3)) * np.array([1, 1, 0]) * np.repeat(spread[a : a + step], many)[:, None]
            met = self.R.first(o, d, limit)[0]
            v = heaven(d) * (met == -1)[:, None]
            w = met <= -2
            v[w] = self.green[-2 - met[w]]
            q = met >= 0
            v[q] = self.gives[np.minimum(met[q], self.few)]
            light[a : a + step] = v.reshape(len(p), many, 3).mean(1)
            sky[a : a + step] = (met == -1).reshape(len(p), many).mean(1)
        return light, sky


def strip(S, R, row):
    """The sun on the rolled out track: one row of the light map."""
    L = S.L
    per = (WIDTH - 2 * MARGIN) * ROWS / L.n  # texels per metre
    s = row * L.n / ROWS + (np.arange(WIDTH) + 0.5 - MARGIN) / per
    v = np.arange(2 * STRIP) + 0.5 - STRIP
    inner = INNER * INNER_TEXELS
    u = np.where(np.abs(v) <= inner, v / INNER_TEXELS, np.sign(v) * (INNER + (np.abs(v) - inner) / OUTER_TEXELS))
    A, U = np.meshgrid(s, u)
    at, n = L.point(A, U).reshape(-1, 3), L.normal(A, U).reshape(-1, 3)
    i = np.floor(A.ravel()).astype(int) % L.n
    k = L.pick(L.k, A.ravel())
    su = np.c_[L.along[i], np.zeros(len(i))] * ((1 - k * U.ravel()) * 0.5 / per)[:, None]
    sv = np.c_[L.left[i], np.zeros(len(i))] * np.where(np.abs(U.ravel()) < INNER, 0.5 / INNER_TEXELS, 0.5 / OUTER_TEXELS)[:, None]
    at, n, su, sv = (a.astype(np.float32) for a in (at, n, su, sv))
    value = lit(R, at, n, su, sv, rays.sun_ways(4), [(-0.5, -0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, 0.5)], 0.09)
    size = np.array([WIDTH]), np.array([2 * STRIP]), np.array([0])
    j = np.flatnonzero(_edges(value, np.ones(len(value), bool), *size))
    spots = rays.spread(12) * 2 - 1
    value[j] = lit(R, at[j], n[j], su[j], sv[j], rays.sun_ways(12)[np.random.default_rng(1).permutation(12)], spots, 0.09)
    _soften(value, *size)
    return value.reshape(2 * STRIP, WIDTH), len(j)


def car(S, R, row):
    """The sun on the upper half of a car, for the columns of that picture that belong to this row of the light map: which, and what."""
    L = S.L
    s, step = carsun.metres(L.n)
    which = np.flatnonzero((s.ravel() * ROWS / L.n).astype(int).clip(0, ROWS - 1) == row)
    return which, carsun.sun(R, L.point, s.ravel()[which], step)


def corners(light, tri, kind):
    """Sky share, light from around (three), share of the sun, place in the light map (two) for the corners of a mesh."""
    P = tri[..., :3] * STEP
    N = tri[..., 3:6] / 127.0
    N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    out = np.zeros(tri.shape[:2] + (7,), np.float32)
    out[..., 5:7] = tri[..., 17:19]
    flat = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    F = np.repeat(flat[:, None], 3, 1)
    F = np.where(((N * F).sum(-1) < 0)[..., None], -F, F)
    middle = P.mean(1, keepdims=True)
    off = middle - P
    far = np.linalg.norm(off, axis=2, keepdims=True)
    ground = kind in ("ribbon", "land")
    # a little way into the triangle, so that nothing starts within the next one
    inside = P if ground else P + off * np.minimum(0.07 / np.maximum(far, 1e-6), 0.5)
    fine = 100 if ground else 5  # thin things: one place every 20 cm is enough
    where = P if ground else inside
    q = np.round(np.c_[where.reshape(-1, 3) * fine, N.reshape(-1, 3) * (0 if ground else 5), F.reshape(-1, 3) * (0 if ground else 4)]).astype(np.int64)
    _, first, back = np.unique(q, axis=0, return_index=True, return_inverse=True)
    back = back.ravel()
    p, n, f = (v.reshape(-1, 3)[first].astype(np.float32) for v in (inside, N, F))
    if ground:  # what is a corner of large triangles stands for a large area
        edge = np.bincount(back, far.reshape(-1), len(first)) / np.bincount(back, minlength=len(first))
        lift = (0.12 + 0.035 * edge)[:, None]
        start, spread = (p + n * lift + np.array([0, 0, 0.05])).astype(np.float32), 0.35 * edge
        got, sky = light.gather(start, n, 72, spread)
    else:
        start, spread = p + f * 0.03 + n * 0.02, None
        got, sky = light.gather(start, n, 56)
    share = np.ones(len(first), np.float32)
    free = np.zeros(len(first), bool)
    free[back] = (np.abs(tri[..., 17:19].reshape(-1, 2) - FREE).max(1) < 2)  # without a place in the light map
    k = np.flatnonzero(free)
    if ground:
        a, b = np.cross(n[k], (0, 1.0, 0)), None
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
        b = np.cross(n[k], a)
        size = 0.45 * edge[k][:, None]
        spots = rays.spread(16) * 2 - 1
        roof = np.bincount(back, tri[..., 8].reshape(-1) > 32768, len(first))[k] / np.bincount(back, minlength=len(first))[k] > 0.5
        size[roof] = 0
        share[k] = lit(light.R, start[k], n[k], (a * size).astype(np.float32), (b * size).astype(np.float32), rays.sun_ways(16), spots, 0.0)
        # the roof of a wood: crowns that shade each other a little, under the open sky
        r = k[roof]
        share[r] *= 0.85
        sky[r] = 0.45 + 0.4 * sky[r]
        got[r] = sky[r][:, None] * SKY + (1 - sky[r][:, None]) * np.array([0.05, 0.09, 0.03])
    else:
        m = k[(n[k] @ SUN) > 0.0]
        zero = np.zeros((len(m), 3), np.float32)
        share[m] = lit(light.R, start[m], f[m], zero, zero, rays.sun_ways(8), np.zeros((8, 2)), 0.0)
    out[..., 0] = sky[back].reshape(-1, 3)
    out[..., 1:4] = np.sqrt(np.clip(got / RANGE, 0, 1))[back].reshape(-1, 3, 3)
    out[..., 4] = share[back].reshape(-1, 3)
    out[..., :5] *= 255
    if not ground:  # steps nobody sees: the file gets smaller
        out[..., :4] = np.clip(np.round(out[..., :4] / 6) * 6, 0, 252)
        out[..., 4] = np.clip(np.round(out[..., 4] / 8) * 8, 0, 255)
    return np.round(out).astype(np.uint16), len(first)


def crowns(S, light, which):
    """For trees: the share of the sun that others leave to the lower and the upper half of the crown, and of the sky."""
    t = S.trees
    model, h, wide = (t[k][which] for k in ("model", "height", "wide"))
    base = np.stack([t["x"], t["y"], t["z"]], 1)[which]
    half = S.wide[model.astype(int)] * h * wide
    a = np.cross(SUN, (0, 0, 1.0))
    a /= np.linalg.norm(a)
    b = np.cross(a, SUN)
    q = rays.spread(20) * 2 - 1
    n, out = len(which), np.zeros((len(which), 3), np.float32)
    for m, (lo, hi) in enumerate(((0.12, 0.5), (0.5, 0.95))):
        c = base + np.array([0, 0, 1.0]) * (h * (lo + hi) / 2)[:, None]
        o = c[:, None] + a * (q[:, :1] * half[:, None, None] * 0.8) + b * (q[:, 1:] * (hi - lo) / 2 * h[:, None, None]) + SUN * (np.hypot(half, h * 0.3) * 1.05 + 0.1)[:, None, None]
        out[:, m] = light.R.free(o.reshape(-1, 3), np.broadcast_to(SUN, (n * len(q), 3))).reshape(n, -1).mean(1)
    d = rays.dome(40).astype(float)
    c = base + np.array([0, 0, 1.0]) * (h * 0.65)[:, None]
    o = c[:, None] + d * np.stack([half, half, h * 0.4], 1)[:, None] * 1.1 + d * 0.1
    out[:, 2] = light.R.free(o.reshape(-1, 3), np.broadcast_to(d, (n, 40, 3)).reshape(-1, 3)).reshape(n, -1).mean(1)
    return out


def one(row):
    """All light of one row; the row after the last: the country far around."""
    t0 = time.time()
    S = SCENE
    L = S.L
    rows = np.minimum((np.arange(L.pieces) * PIECE + PIECE / 2) * ROWS / L.n, ROWS - 1).astype(int)
    got = {}
    if row == ROWS:
        far = S.far
        P = far[..., :3] * STEP
        _, first, back = np.unique(far[..., :3].reshape(-1, 3), axis=0, return_index=True, return_inverse=True)
        p = P.reshape(-1, 3)[first].astype(np.float32)
        n = (far[..., 3:6].reshape(-1, 3)[first] / 127.0).astype(np.float32)
        R = rays.Rays(S.P[S.land], np.array([[[0, 0, -999.0], [0.01, 0, -999], [0, 0.01, -999]]]), np.zeros((1, 3, 2)), S.cover)
        start = p + n * 6 + np.array([0, 0, 10.0], np.float32)
        d = rays.dome(32)
        free = R.free(np.repeat(start, 32, 0), rays.turned(d, n).reshape(-1, 3), 3000.0).reshape(-1, 32).mean(1)
        sun = R.free(start, np.broadcast_to(SUN.astype(np.float32), start.shape), 6000.0).astype(np.float32)
        out = np.zeros((len(first), 7), np.float32)
        out[:, 0] = free
        out[:, 1:4] = np.sqrt((free[:, None] * SKY + (1 - free[:, None]) * np.array([0.035, 0.055, 0.025])) / RANGE)
        out[:, 4] = sun
        out[:, :5] *= 255
        out[:, 5:7] = FREE
        far_away = [k for k in ("roof", "tri") if (S.parts[k][1] == L.pieces).any()]
        for k in far_away:  # houses far from the track: under the open sky
            which = np.flatnonzero(S.parts[k][1] == L.pieces)
            N = S.parts[k][0][which][..., 3:6] / 127.0
            v = np.zeros((len(which), 3, 7), np.float32)
            v[..., 0] = 0.5 + 0.45 * np.clip(N[..., 2], 0, 1)
            v[..., 1:4] = np.sqrt((v[..., :1] * SKY + (1 - v[..., :1]) * np.array([0.05, 0.07, 0.04])) / RANGE)
            v[..., 4] = 1
            v[..., :5] *= 255
            v[..., 5:7] = FREE
            got[k] = which, np.round(v).astype(np.uint16)
        got["far"] = None, np.round(out[back.ravel()].reshape(-1, 3, 7)).astype(np.uint16)
        print("%5.0f s  far country: %.2f of the sky, sun on %.0f %%" % (time.time() - t0, free.mean(), 100 * sun.mean()), flush=True)
        return row, None, got, None, None
    s = np.arange(row * L.n / ROWS - 14, (row + 1) * L.n / ROWS + 14, 6.0)
    light = Light(S, L.place(s, 0 * s))
    t1 = time.time()
    picture, edges = strip(S, light.R, row)
    above = car(S, light.R, row)
    t2 = time.time()
    count = 0
    for k, (tri, piece) in S.parts.items():
        which = np.flatnonzero((piece < L.pieces) & (rows[np.minimum(piece, L.pieces - 1)] == row))
        if len(which):
            v, n = corners(light, tri[which], k)
            got[k], count = (which, v), count + n
    t3 = time.time()
    which = np.flatnonzero(np.minimum(S.trees["metre"] * ROWS / L.n, ROWS - 1).astype(int) == row)
    around = crowns(S, light, which)
    print("%5.0f s  row %2d: %d surfaces, sun on %.0f %% of the track and %.0f %% of the car (%d edges, %.0f s), %d corners (%.0f s), %d trees: %.2f below, %.2f above, sky %.2f" % (
        time.time() - t0, row, light.few, 100 * picture[STRIP - 24 : STRIP + 24].mean(), 100 / 255 * above[1][12:-12].mean(), edges, t2 - t1, count, t3 - t2, len(which), *around.mean(0)), flush=True)
    return row, np.round(picture * 255).astype(np.uint8), got, (which, around), above


def main(only):
    global SCENE
    t0 = time.time()
    SCENE = S = Scene()
    print("%5.0f s  %.1f million triangles that light can meet" % (time.time() - t0, len(S.P) / 1e6), flush=True)
    todo = [int(r) for r in only] or [ROWS] + list(range(ROWS))
    with multiprocessing.get_context("fork").Pool(min(4, len(todo))) as pool:
        done = pool.map(one, todo, chunksize=1)
    if only:
        np.savez(WORK + "/light_test.npz", **{"row%d" % r: p for r, p, *_ in done if p is not None})
        return
    image = np.full((HEIGHT, WIDTH), 255, np.uint8)
    image[-RAMP:, :256] = np.round(np.clip((np.arange(256) + 0.5 - 8) / 240, 0, 1) * 255)
    ground = {k: np.zeros(t.shape[:2] + (7,), np.uint16) for k, (t, _) in S.parts.items()}
    around = np.zeros((len(S.trees["x"]), 3), np.float32)
    s, _ = carsun.metres(S.L.n)
    high = np.zeros((2 * carsun.HALF, s.size), np.uint8)
    for row, p, got, trees, above in done:
        if p is not None:
            high[:, above[0]] = above[1]
            image[2 * STRIP * row : 2 * STRIP * (row + 1)] = p
            around[trees[0]] = trees[1]
        for k, (which, v) in got.items():
            if which is None:
                ground[k] = v
            else:
                ground[k][which] = v
    np.save(WORK + "/light_map.npy", image)
    np.save(WORK + "/light_car.npy", high.reshape(2 * carsun.HALF, len(s), -1).transpose(1, 0, 2).reshape(-1, carsun.WIDTH))
    np.savez(WORK + "/light_ground.npz", **ground)
    np.savez(WORK + "/light_trees.npz", low=around[:, 0], high=around[:, 1], sky=around[:, 2])
    print("%5.0f s  written; sky at the corners %s" % (time.time() - t0, {k: round(float(v[..., 0].mean() / 255), 2) for k, v in ground.items()}))


if __name__ == "__main__":
    main(sys.argv[1:])
