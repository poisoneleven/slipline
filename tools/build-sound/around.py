"""What stands around the road, as the driver hears it: how loud, how late and from which side his own car comes back to him.

From every second metre of a lap sound goes out of the car's exhaust in all directions. Thousands of rays are followed on their way
between houses, walls, bridges and the road until they have left the town or faded, and what of them gets to an ear behind the car
is added up: how much of it, from the left or from the right, and how much later than the sound that comes straight from the car.
Trees throw back a little of everything. So the echo in the game gets louder on the side where a house is close, falls silent at the
gap beside it, and booms under a bridge, all from the same walls and trees that are drawn. What only comes up from the road and the
fields beside it does not count: that is part of how a car sounds anywhere.

The same file says where the road is wet, for the hiss of the tyres.

    around.py town target/around-town.bytes      after tools/build-town/build.sh   (half a minute each on four cores)
    around.py ring target/around-ring.bytes      after tools/build-ring/build.sh
    around.py town - 3600 1230                   only tells what these metres of the lap sound like

Core/Audio/Surroundings.cs reads the file.
"""
import os
import struct
import sys
import time
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = 1
EVERY = 2.0  # m of the lap between two places
ASIDE = 2.5  # m: the sound starts so far to the left and so far to the right of the road's middle
PIPE, BACK, EAR, BALL = 0.45, 4.0, 1.7, 1.45  # m: height of the exhaust; the ear is so far behind it and so high, and so large
SOUND = 343.0  # m/s
EDGES = np.array([0.004, 0.014, 0.027, 0.047, 0.080, 0.140, 0.75])  # s later than the sound straight from the car: what belongs together
RAYS, TIMES = 4000, 14  # from each place; how often one is thrown back at most
FLOOR = -48.0  # dB: what is quieter than this, compared with the sound straight from the car, is not kept
LANES, LANE = 16, 0.5  # of the road, for the water; m
FOREST = 60.0  # m: trees farther away than this don't count
KERB = 0.25  # m above the road: what is lower is shorter than the waves of the sound, which go over it …
TALL = 2.0  # … and of what stands alone and is lower than this, like a guard rail, only a part throws them back
# What swallows how much of the sound, and how much of the rest it scatters in all directions instead of throwing it back like a mirror
STREET, LAWN, WALL, ROOF, HEDGE, CRASH = (0.04, 0.10), (0.55, 0.70), (0.08, 0.40), (0.15, 0.45), (0.60, 1.00), (0.10, 0.50)


class Town:
    def __init__(self):
        sys.path[:0] = [HERE + "/../build-town"]
        from export import STEP
        from light import INNER, INNER_TEXELS, MARGIN, ROWS, STRIP_HALF, WIDTH
        from mesh import MATERIALS
        from PIL import Image
        from read import Town as File
        from water import COARSE

        work = HERE + "/../build-town/work/"
        T = File(work + "town.bytes")
        self.n, lap = T.length, T.lap
        self.P = (T.solid.pos[T.solid.tri] * STEP).astype(np.float32)
        kinds = dict(asphalt=STREET, paving=STREET, grass=LAWN, atlas=WALL, roof=ROOF, leaf=HEDGE, barrier=CRASH, front=WALL)
        self.stuff = np.array([kinds[m] for m in MATERIALS])[T.solid.material]
        turn = np.unwrap(np.append(lap["heading"], lap["heading"][0]))
        at = lambda v, s: np.interp(s % self.n, np.arange(self.n + 1), v)
        xyz = [np.append(lap[k], lap[k][0]) for k in "xyz"]

        def place(s, u):
            h = at(turn, s)
            left = np.stack([-np.sin(h), np.cos(h), 0 * h], 1)
            return np.stack([at(v, s) for v in xyz], 1) + left * np.asarray(u)[..., None], left

        self.place = place
        wide = [max((np.hypot(q[:, 0], q[:, 1]).max() for m, q, _ in shape if m == "leaf"), default=0.1) * 2 for shape in T.shapes]
        t = T.trees
        self.trees = np.stack([t["x"], t["y"], t["z"], t["height"], t["height"] * np.array(wide)[t["model"]]], 1)
        rows = np.load(work + "light.npz")["rows"]
        water = gaussian_filter(np.asarray(Image.open(HERE + "/../../unity/Assets/Slipline/Resources/Slipline/Town/water.png").convert("L"), float)[::-1] / 255, 0.6)

        def wet(s, u):
            row = np.minimum((s * ROWS / self.n).astype(int), ROWS - 1)
            x = MARGIN + (s - row * self.n / ROWS) * (WIDTH - 2 * MARGIN) * ROWS / self.n
            y = rows[row] + np.clip(u, -INNER, INNER) * INNER_TEXELS
            return map_coordinates(water, [y / COARSE - 0.5, x / COARSE - 0.5], order=1, mode="nearest")

        self.wet = wet


class Ring:
    def __init__(self):
        sys.path[:0] = [HERE + "/../build-ring", HERE + "/../build-town"]
        from ground import ASPHALT, CONCRETE, FLAT, KERB, STEP, TILES
        from lap import INNER, INNER_TEXELS, MARGIN, ROWS, WIDTH, lap
        from water import COARSE

        work = HERE + "/../build-ring/work/"
        L = lap()
        self.n = L.n
        G, Z, T = (np.load(work + f + ".npz") for f in ("ground", "houses", "things"))
        ground = np.concatenate([G["ribbon"], G["land"]])
        street = np.isin(ground[:, 0, 6], (ASPHALT, CONCRETE, FLAT, KERB, TILES))
        parts = [(ground, np.where(street[:, None], STREET, LAWN)), (Z["roof"], ROOF), (Z["tri"], WALL), (T["tri"], CRASH)]
        self.P = np.concatenate([(t[..., :3] * STEP).astype(np.float32) for t, _ in parts])
        self.stuff = np.concatenate([np.broadcast_to(k, (len(t), 2)) for t, k in parts])

        def place(s, u):
            a = L.point(s, u)
            left = L.place(s, np.ones(len(s))) - L.place(s, np.zeros(len(s)))
            return a, np.c_[left / np.linalg.norm(left, axis=1, keepdims=True), np.zeros(len(s))]

        self.place = place
        W = np.load(work + "woods.npz")
        self.trees = np.stack([W["x"], W["y"], W["z"], W["height"], W["wide"] * W["height"] * 0.42], 1)
        water = gaussian_filter(np.load(work + "floor.npy")[..., 0].astype(float) / 255, 0.6)

        def wet(s, u):
            row = L.row(s)
            x, y = L.texel(s, np.clip(u, -INNER, INNER), row).T
            return map_coordinates(water, [y / COARSE - 0.5, x / COARSE - 0.5], order=1, mode="nearest")

        self.wet = wet


def ball(n, turn):
    """n directions spread evenly all around, another set for each turn."""
    i = (np.arange(n) + 0.5) / n
    a = (np.arange(n) * 0.6180339887498949 + turn) % 1 * 2 * np.pi
    z = 1 - 2 * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], -1)


def follow(rays, face, stuff, low, start, ear, left, rng):
    """What gets from each start to its ear, compared with the straight way: (places, sides, times), and how much of the sky is covered."""
    places, bins = len(start), len(EDGES) - 1
    straight = np.linalg.norm(ear - start, axis=1)
    who = np.repeat(np.arange(places), RAYS)
    d = np.concatenate([ball(RAYS, k * 0.754877666) for k in range(places)])
    o, way, power, mirrored = start[who], np.zeros(len(who)), np.full(len(who), 1.0 / RAYS), np.zeros(len(who), bool)
    echo = mirrored.copy()  # whether it has met anything that does not lie flat on the ground
    got, sky = np.zeros(places * 2 * bins), np.zeros(places)

    def hear(k, amount, detour, source):
        """amount: of the energy of the straight sound; source: unit vectors from the ear to where it comes from."""
        b = np.searchsorted(EDGES, detour / SOUND, side="right") - 1
        ok = (b >= 0) & (b < bins) & (amount > 0)
        k, b, amount = k[ok], b[ok], amount[ok]
        share = np.clip(0.5 + 0.7 * (source[ok] * left[k]).sum(1), 0, 1)
        np.add.at(got, k * 2 * bins + b, amount * share)
        np.add.at(got, k * 2 * bins + bins + b, amount * (1 - share))

    for turn in range(TIMES):
        met, far = rays(o, d)
        if turn == 0:
            np.add.at(sky, who, (met >= 0) & (d[:, 2] > 0.6) & (far < 14))
        # straight into the ear, if a mirror sent it on its way
        if mirrored.any():
            m = ear[who] - o
            along = (m * d).sum(1)
            off = (m * m).sum(1) - along**2
            h = np.sqrt(np.maximum(BALL**2 - off, 0))
            through = np.where(mirrored & echo & (off < BALL**2), np.clip(along + h, 0, far) - np.clip(along - h, 0, far), 0)
            k = np.flatnonzero(through > 0)
            r0 = straight[who[k]]
            hear(who[k], power[k] * through[k] / (4 / 3 * np.pi * BALL**3) * 4 * np.pi * r0**2, way[k] + along[k] - r0, -d[k])
        live = np.flatnonzero(met >= 0)
        if not len(live):
            break
        who, d, met, way, power = who[live], d[live], met[live], way[live] + far[live], power[live]
        n = face[met]
        n = np.where(((n * d).sum(1) > 0)[:, None], -n, n)
        echo = echo[live] | (n[:, 2] < 0.75) & ~low[met]
        o = o[live] + d * far[live, None] + n * 0.01
        power = power * (1 - stuff[met, 0])
        rough = rng.random(len(who)) < stuff[met, 1]
        # what a rough wall scatters can be heard from anywhere in front of it
        k = np.flatnonzero(rough & echo)
        m = ear[who[k]] - o[k]
        r = np.linalg.norm(m, axis=1)
        m /= r[:, None]
        lean = (m * n[k]).sum(1)
        ok = lean > 0
        k, m, r, lean = k[ok], m[ok], r[ok], lean[ok]
        free = rays(o[k], m)[1] >= r - 0.05
        k, m, r, lean = k[free], m[free], r[free], lean[free]
        r0 = straight[who[k]]
        hear(who[k], power[k] * lean / (np.pi * np.maximum(r, 1.0) ** 2) * 4 * np.pi * r0**2, way[k] + r - r0, -m)
        # and on it goes
        mirror = d - 2 * (d * n).sum(1)[:, None] * n
        z, a = 2 * rng.random(len(who)) - 1, 2 * np.pi * rng.random(len(who))
        c = np.sqrt(1 - z * z)
        any_way = n + np.stack([c * np.cos(a), c * np.sin(a), z], 1)
        any_way /= np.maximum(np.linalg.norm(any_way, axis=1, keepdims=True), 1e-6)
        d, mirrored = np.where(rough[:, None], any_way, mirror), ~rough
        keep = (power > 2e-3 / RAYS) & (way < EDGES[-1] * SOUND)
        who, o, d, way, power, mirrored, echo = (v[keep] for v in (who, o, d, way, power, mirrored, echo))
        if not len(who):
            break
    return got.reshape(places, 2, bins), sky / (RAYS * 0.2)


def woods(trees, tree, start, ear, left):
    """What all trees around throw back, left and right: each scatters a little of what gets to it, and hides those behind it."""
    out = np.zeros((len(start), 2))
    for i, near in enumerate(tree.query_ball_point(start[:, :2], FOREST)):
        if not near:
            continue
        t = trees[near]
        high, wide = t[:, 3], t[:, 4]
        middle = np.stack([t[:, 0], t[:, 1], t[:, 2] + np.minimum(high * 0.55, 7.0)], 1)
        size = 0.35 * wide * np.minimum(high, 14.0) * 0.6 + 0.03 * high  # m²: a loose crown, and the trunk
        a, b = np.linalg.norm(middle - start[i], axis=1), np.linalg.norm(middle - ear[i], axis=1)
        side = ((middle - ear[i]) * left[i]).sum(1) / b
        e = size * ((ear[i] - start[i]) ** 2).sum() / (4 * np.pi * np.maximum(a, 2.0) ** 2 * np.maximum(b, 2.0) ** 2)
        for k, half in enumerate((side > 0, side <= 0)):
            if not half.any():
                continue
            order = np.argsort(a[half])
            before = np.cumsum((size[half] / (np.pi * np.maximum(a[half], 2.0) * 2 * np.minimum(high[half], 14.0)))[order])  # of the view to that side
            out[i, k] = (e[half][order] * np.exp(-2 * np.concatenate([[0], before[:-1]]))).sum()
    return out


def part(job):
    """Works through some places."""
    which, s = job
    M = MAP
    out = []
    for u in (ASIDE, -ASIDE):
        at, left = M.place(s, np.full(len(s), u))
        behind, _ = M.place(s - BACK, np.full(len(s), u))
        up = np.array([0, 0, 1.0])
        out.append(follow(M.rays, M.face, M.stuff, M.low, at + up * PIPE, behind + up * EAR, left, np.random.default_rng(which)))
    at, left = M.place(s, np.zeros(len(s)))
    behind, _ = M.place(s - BACK, np.zeros(len(s)))
    return np.stack([q for q, _ in out], 1), (out[0][1] + out[1][1]) / 2, woods(M.trees, M.tree, at + up * PIPE, behind + up * EAR, left)


def hear_all(s):
    import multiprocessing

    jobs = [(k, s[a : a + 40]) for k, a in enumerate(range(0, len(s), 40))]
    with multiprocessing.get_context("fork").Pool(os.cpu_count()) as pool:
        done = pool.map(part, jobs, chunksize=1)
    return [np.concatenate(v) for v in zip(*done)]


def prepare(M):
    """Everything about the map that does not depend on the place."""
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh

    c = M.P
    n = np.cross((c[:, 1] - c[:, 0]).astype(float), (c[:, 2] - c[:, 0]).astype(float))
    M.face = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    scene = rtcore_scene.EmbreeScene()
    TriangleMesh(scene, c)

    def rays(o, d):
        r = scene.run(o.astype(np.float32), d.astype(np.float32), np.full(len(o), 300.0, np.float32), output=True)
        return r["primID"].astype(np.int64), np.where(r["primID"] >= 0, r["tfar"], 300.0)

    M.rays, M.tree = rays, cKDTree(M.trees[:, :2])
    road, _ = M.place(np.arange(M.n, dtype=float), np.zeros(M.n))
    middle = c.mean(1)
    far, near = cKDTree(road[:, :2]).query(middle[:, :2], distance_upper_bound=15.0)
    k = np.flatnonzero(np.isfinite(far) & (np.abs(M.face[:, 2]) < 0.75))  # but not the road itself
    k = k[middle[k, 2] - road[near[k], 2] < TALL]
    foot, high = road[near[k]], middle[k, 2] - road[near[k], 2]
    M.low = np.zeros(len(c), bool)
    M.low[k[high < KERB]] = True
    way = middle[k] - foot
    way[:, 2] = 0
    wide = np.linalg.norm(way, axis=1)
    alone = rays(foot + [0, 0, TALL], way / np.maximum(wide, 1e-6)[:, None])[1] > wide + 1.5
    M.stuff = M.stuff.copy()
    M.stuff[k[alone], 0] = np.maximum(M.stuff[k[alone], 0], 1 - np.clip(high[alone] / TALL, 0.1, 1))


def level(energy):
    """Energy as a byte of decibels: 0 is silence, 1 to 255 go from FLOOR to 0 dB."""
    db = 10 * np.log10(np.maximum(energy, 1e-12))
    return np.where(db <= FLOOR, 0, np.clip(np.round(1 + 254 * (db - FLOOR) / -FLOOR), 1, 255)).astype(np.uint8)


def main(which, target, *metres):
    global MAP
    t0 = time.time()
    MAP = M = {"town": Town, "ring": Ring}[which]()
    prepare(M)
    print("%5.1f s  %s: a lap of %d m, %d triangles, %d trees" % (time.time() - t0, which, M.n, len(M.P), len(M.trees)), flush=True)
    s = np.array([float(m) for m in metres]) if metres else np.arange(int(round(M.n / EVERY))) * M.n / round(M.n / EVERY)
    echo, cover, wood = hear_all(s)  # (places, lanes, sides, times), (places), (places, sides)
    db = lambda e: 10 * np.log10(np.maximum(e, 1e-9))
    if metres:
        for k, m in enumerate(s):
            for j, lane in enumerate(("left ", "right")):
                print("%6.0f m, car on the %s: from the left %s | right %s dB" % (m, lane, *(" ".join("%4.0f" % v for v in db(echo[k, j, e])) for e in (0, 1))))
            print("          together %.1f dB, above it %.0f %% covered, trees %.0f | %.0f dB" % (db(echo[k].sum((1, 2)).mean()), cover[k] * 100, *db(wood[k])))
        return
    smooth = lambda v, w: gaussian_filter1d(v, w, axis=0, mode="wrap")
    echo, cover, wood = smooth(echo, 1.0), smooth(np.minimum(cover, 1), 0.6), smooth(wood, 2.0)
    early, late = echo[..., :-1], echo[..., -1].sum(2)
    table = np.concatenate([level(early).reshape(len(s), -1), level(late), level(wood), np.round(cover * 255).astype(np.uint8)[:, None]], 1)
    m = np.arange(M.n, dtype=float)
    across = (np.arange(LANES) - LANES / 2 + 0.5) * LANE
    wet = np.stack([M.wet(m + 0.5, np.full(len(m), u)) for u in across], 1)
    wet = np.round(np.clip(wet, 0, 1) * 255).astype(np.uint8)
    later = np.sqrt(EDGES[1:-2] * EDGES[2:-1])
    later = np.concatenate([[EDGES[0] + 0.006], later])  # s: what comes back together does so at this time
    pack = lambda t: zlib.compressobj(9, zlib.DEFLATED, -15)
    body = table.T.tobytes() + wet.T.tobytes()
    z = pack(body)
    packed = z.compress(body) + z.flush()
    head = struct.pack("<4s5i3f", b"ARND", VERSION, int(M.n), len(s), table.shape[1], LANES, ASIDE, LANE, FLOOR) + later.astype("<f4").tobytes() + struct.pack("<i", len(body))
    open(target, "wb").write(head + packed)
    loud = db(echo.sum((2, 3)).mean(1))
    print("%5.1f s  %s: %d places, %d bytes; echo %.0f / %.0f / %.0f dB (5 %% / half / 95 %% of the lap), loudest %.0f at metre %d; %.1f %% under something; trees %.0f dB; %.0f %% of the lanes wet" % (
        time.time() - t0, target, len(s), len(head) + len(packed), *np.percentile(loud, (5, 50, 95)), loud.max(), s[loud.argmax()], (cover > 0.5).mean() * 100, np.median(db(wood.sum(1))), (wet > 50).mean() * 100))
    np.savez_compressed(target + ".npz", s=s, echo=echo, cover=cover, wood=wood, wet=wet) if os.environ.get("KEEP") else None


if __name__ == "__main__":
    main(*sys.argv[1:])
