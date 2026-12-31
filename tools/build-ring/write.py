"""Writes the ring as one file for the game (Core/Ring/RingFile.cs reads it).

    write.py [target]    from everything in work/; what does not exist yet is left out or replaced by something plain

Beside the game's own file it also writes a small text that comes with the game's start: which version of the file belongs to it,
and who made the map data.

Little-endian: "RING", version, metres per lap, metres per piece, rows of the light map, number of blocks; a text; where the
road lies in the light map; a table of the blocks; the blocks, each compressed on its own (raw deflate). Inside, numbers are
stored as differences, meshes as in tools/build-town/pack.py. The lap is cut into pieces of 64 m; everything that is drawn is
sorted by pieces, so that what is in sight is one run of triangles, or two.
"""
import hashlib
import os
import pickle
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from scipy.ndimage import minimum_filter1d

from ground import columns
from lap import ACROSS, HEIGHT, INNER, INNER_TEXELS, LEVEL, MARGIN, ORIGIN, OUTER_TEXELS, PIECE, RAMP, ROWS, STRIP, WIDTH, lap
from passing import HIGH
from survey import WORK

sys.path.insert(1, sys.path[0] + "/../build-town")
import chapters  # noqa: E402
import eac  # noqa: E402
import pack  # noqa: E402
from plants import KINDS  # noqa: E402

VERSION = 3
LAP, PROFILE, LIGHT, CROWNS, SHAPES, FLOOR, WOODS, CUTS, GRASS, GROUND, THINGS, NETS, PAINT, HOUSES, AIR = range(15)
SHEETS = {"leaf": 15, "things": 16, "things-relief": 17, "trees": 18, "paint": 19, "passing": 21}  # pictures as graphics cards read them (squeeze.py)
CARSUN, PASSING_FAR = 20, 22
CORNERS = 62000
STEP = 1 / 200
FADE = 6.0
RANGE = 1.6
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../unity/Assets")
TARGET = ASSETS + "/StreamingAssets/ring.bytes"
TEXT = ASSETS + "/Slipline/Resources/Slipline/Ring/ring.txt"
BEHIND, DEEP = 0.75, 0.62  # m: from a wall of tyres to the rail, and from its middle to its front (things.py)
SIGHT = 11   # pieces ahead that are drawn if nobody has worked out yet what is in sight
NOTES = """Nordschleife: © GeoBasis-DE / LVermGeoRP 2025, dl-de/by-2-0, www.lvermgeo.rlp.de [data edited]; © OpenStreetMap contributors, Overture Maps Foundation; far hills: Mapzen, SRTM and others."""


def smooth_columns(v, step):
    """Numbers that change evenly: differences of the differences."""
    q = np.round(np.asarray(v, float) / step).astype(np.int64)
    d = np.diff(q, prepend=0)
    return pack._planes(pack._zigzag(np.diff(d, prepend=0), 3), 3)


def plants():
    """The tree shapes, the light in them and the looks of their kinds."""
    F = np.load(WORK + "/plants.npz")
    looks = b"".join(struct.pack("<3H6B", *(int(v) for v in q)) for q in F["looks"])
    im = F["crowns"]
    return [(CROWNS, eac.encode(im / 255.0).tobytes(), (im.shape[1], im.shape[0], int(F["rows"])))] + [(SHAPES, F["shape%d" % i].tobytes(), (0, 0, 0)) for i in range(2 * len(KINDS))], looks


def road(L):
    """The lap, metre by metre."""
    Z = np.load(WORK + "/rails.npz")
    rail = np.abs(Z["off"])
    for side, m, u in Z["tyres"]:  # the car touches their front, not the rail behind them
        k = int(m) % L.n
        front = np.fmin(u, abs(Z["off"][int(side), k]) - BEHIND) - DEEP
        k = np.arange(k - 1, k + 2) % L.n
        rail[int(side), k] = np.fmin(rail[int(side), k], front)
    kerbs = np.load(WORK + "/kerbs.npz")["kerbs"]
    hard = np.full((2, L.n), 0.35)
    for side, a, b, *_ in kerbs:
        hard[int(side < 0), np.arange(int(np.ceil(a)), int(b) + 1) % L.n] = 0.95
    if os.path.exists(WORK + "/paved.pkl"):  # where a road joins or a car park lies beside the track, it is as firm as the track
        d = pickle.load(open(WORK + "/paved.pkl", "rb"))
        area = shapely.union_all([d["ground"], d["apron"]])
        shapely.prepare(area)
        for j, side in enumerate((1, -1)):
            out = np.arange(0.4, 8.1, 0.3)
            u = side * (L.half[:, None] + out)
            on = shapely.contains_xy(area, *np.moveaxis(L.place(np.broadcast_to(np.arange(L.n)[:, None], u.shape), u), -1, 0))
            far = np.where(on.all(1), out[-1], out[np.argmin(on, 1)] - 0.3)
            hard[j] = np.maximum(hard[j], minimum_filter1d(far, 3, mode="wrap"))
    room = rail - L.half - 0.05
    way_out = ~np.isfinite(room)
    room = np.clip(np.where(way_out, 8.0, room), 0.25, 12.0)
    tall = np.load(WORK + "/woods.npz")["room"]
    more = WORK + "/things_room.npy"
    if os.path.exists(more):
        tall = np.minimum(tall, np.load(more))
    raw = b"".join(smooth_columns(v, s) for v, s in (
        (L.p[:, 0], 1e-3), (L.p[:, 1], 1e-3), (L.z, 1e-3), (L.heading, 1e-5), (L.k, 1e-6), (L.half, 1e-3),
        (hard[0], 1e-2), (hard[1], 1e-2), (room[0], 1e-2), (room[1], 1e-2), (way_out[0], 1), (way_out[1], 1), (tall[0], 1e-2), (tall[1], 1e-2)))
    return raw


def coarse(corners, first, pieces):
    """The ground once more with fewer triangles (coarse.py), for the pieces of one block: triangles per piece, and which of the
    block's corners they use. The first of the three is the lowest, and they are sorted by it. And how many there are."""
    Z = np.load(WORK + "/coarse.npz")
    k = (Z["piece"] >= first) & (Z["piece"] < first + pieces)
    tri, own = Z["tri"][k], Z["piece"][k] - first
    _, number = chapters._index(np.concatenate([corners, tri.reshape(-1, 19)]))
    place = np.full(number.max() + 1, -1)
    place[number[: len(corners)]] = np.arange(len(corners))
    t = place[number[len(corners) :]].reshape(-1, 3)
    assert t.min(initial=0) >= 0, "the coarse ground is not the one of this ground: run coarse.py"
    turn = np.argmin(t, 1)
    t = np.stack([t[np.arange(len(t)), (turn + i) % 3] for i in range(3)], 1)
    t = t[np.lexsort((t[:, 0], own))]
    return chapters._planes(np.bincount(own, minlength=pieces), 2) + chapters._planes(t[:, 0], 2) + pack._planes(t[:, 1] - t[:, 0], 2) + pack._planes(t[:, 2] - t[:, 0], 2), len(t)


def split(tri, piece):
    """The triangles of a mesh in blocks of whole pieces that 16 bits can count."""
    order = np.argsort(piece, kind="stable")
    tri, piece = tri[order], piece[order]
    keys, idx = chapters._index(tri.reshape(-1, 19))
    idx = idx.reshape(-1, 3)
    ends = np.searchsorted(piece, np.arange(piece[-1] + 2) if len(piece) else [0])
    blocks, first = [], 0
    pieces = len(ends) - 1
    while first < pieces:
        last, have = first, np.zeros(0, int)
        while last < pieces:
            have = np.union1d(have, idx[ends[last] : ends[last + 1]])
            if len(have) > CORNERS and last > first:
                break
            last += 1
        blocks.append((first, last, ends[first], ends[last]))
        first = last
    out = []
    for first, last, a, b in blocks:
        used, own = np.unique(idx[a:b], return_inverse=True)
        out.append((keys[used], own.reshape(-1, 3), first, np.diff(ends[first : last + 1])))
    return out


def mesh_blocks(kind, tri, piece, pieces):
    jobs = split(tri, piece)

    def one(j):
        keys, t, first, counts = j
        raw, corners, _ = pack.mesh(keys, t)
        raw += struct.pack("<ii", first, len(counts)) + chapters._planes(counts, 2)
        fewer = 0
        if kind == GROUND:
            more, fewer = coarse(corners, first, len(counts))
            raw += more
        return kind, raw, (len(keys), len(t), fewer)

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, jobs))


def woods(L, looks):
    W = np.load(WORK + "/woods.npz")
    lit = WORK + "/light_trees.npz"
    n = len(W["x"])
    see = np.ones(n, bool)
    if os.path.exists(WORK + "/sight.npz") and "trees" in np.load(WORK + "/sight.npz").files:
        see = np.load(WORK + "/sight.npz")["trees"]
    if os.path.exists(lit):
        a = np.load(lit)
        low, high, sky = a["low"], a["high"], a["sky"]
    else:
        low, high, sky = np.full(n, 0.5), np.full(n, 0.9), np.full(n, 0.45)
    k = np.flatnonzero(see)
    piece = (W["metre"][k] // PIECE).astype(int)
    cols = [(np.round(W[c][k] / STEP), 3) for c in "xyz"] + [(np.round(W["height"][k] / STEP), 2), (W["way"][k], 1), (W["model"][k], 1), (np.round(W["turns"][k] / 2), 1), (np.round(W["wide"][k] * 127), 1)]
    cols += [(np.round(W["tint"][k, j] * 255), 1) for j in range(3)]
    cols += [(np.round(np.clip(v, 0, 1) * 255), 1) for v in (low[k], high[k], np.sqrt(np.clip(sky[k], 0, 1)))]
    count = np.bincount(piece, minlength=L.pieces)
    return looks + struct.pack("<i", len(k)) + b"".join(chapters._planes(v, c) for v, c in cols) + chapters._planes(count, 2), len(k)


def cuts(L):
    """What is in sight from each piece of the lap, as runs of pieces: of the ground close by, of all other ground, which is drawn in
    its coarse version, of trees and houses, and of rails and all the other things beside the track; of each first what can be
    ahead of the camera, then all around."""
    n = L.pieces
    path = WORK + "/sight.npz"
    if os.path.exists(path):
        S = np.load(path)
        see = [S[k + a] for k in ("fine", "flat", "tall", "rail") for a in ("_ahead", "_all")]
    else:
        d = (np.arange(n)[None] - np.arange(n)[:, None] + n // 2) % n - n // 2
        see = [(d >= -1) & (d <= SIGHT), np.abs(d) <= SIGHT] + [d > n, d > n] + [(d >= -1) & (d <= SIGHT), np.abs(d) <= SIGHT] * 2
    out, total = b"", 0
    for rows in see:
        runs = []
        for r in rows:
            if r.all():
                runs.append([(0, n)])
                continue
            start = int(np.flatnonzero(~r)[0])
            q = np.roll(r, -start).astype(np.int8)
            e = np.diff(np.r_[0, q, 0])
            runs.append([((a + start) % n, b - a) for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1))])
        flat = [x for r in runs for x in r]
        total += len(flat)
        out += struct.pack("<i", len(flat)) + chapters._planes([len(r) for r in runs], 1) + chapters._planes([a for a, _ in flat], 2) + chapters._planes([c for _, c in flat], 2)
    return out, total / 8 / n


def lawns(path):
    """grass.bytes with the 32 bytes of the squares as 32 rows, each as differences: that packs better (RingFile.Lawns)."""
    raw = open(path, "rb").read()
    count = struct.unpack_from("<i", raw, 16)[0]
    d = np.frombuffer(raw, np.uint8, offset=len(raw) - 32 * count).reshape(count, 32)
    wide = [np.diff(d[:, k].astype(np.int64) | d[:, k + 1].astype(np.int64) << 8, prepend=0) & 0xFFFF for k in (0, 2, 4)]
    rows = [r for w in wide for r in (w & 255, w >> 8)] + [np.diff(d[:, k].astype(np.int64), prepend=0) & 255 for k in range(6, 16)] + [d[:, k] for k in range(16, 32)]
    return raw[: len(raw) - 32 * count] + b"".join(r.astype(np.uint8).tobytes() for r in rows)


def picture(L):
    """The light map, all sunny if the light has not been worked out yet."""
    path = WORK + "/light_map.npy"
    if os.path.exists(path):
        return np.load(path)
    p = np.full((HEIGHT, WIDTH), 255, np.uint8)
    p[-RAMP:, :256] = np.round(np.clip((np.arange(256) + 0.5 - 8) / 240, 0, 1) * 255)
    return p


def felt(L):
    """The road's heights across, as the car feels them: straight from corner to corner, as the road is drawn (ground.py). It only
    makes a difference in the Karussell, where the ground is hollow under the slabs."""
    s = np.arange(L.n, dtype=float)
    u, _ = columns(L, s)
    z, out = L.aside(s[:, None], u), L.profile.copy()
    for i, half in enumerate(u[:, 0]):
        k = np.abs(ACROSS) <= half
        out[i, k] = np.interp(ACROSS[k], u[i, ::-1], z[i, ::-1])
    log = np.abs(out - L.profile)
    print("  the road as it is drawn: up to %.0f cm from the survey, 99 %% below %.1f cm" % (100 * log.max(), 100 * np.percentile(log.max(1), 99)))
    return out


def main(target=TARGET):
    t0 = time.time()
    log = lambda *a: print("%5.1f s" % (time.time() - t0), *a, flush=True)
    L = lap()
    blocks = [(LAP, road(L), (0, 0, 0))]
    cm = np.round(felt(L) * 100).astype(int)
    blocks.append((PROFILE, b"".join(chapters._planes(cm[:, j], 2) for j in range(len(ACROSS))), (len(ACROSS), 500, 0)))
    p = picture(L)
    data = eac.encode(p / 255.0).tobytes()
    for a in range(0, len(data), chapters.PIECE):
        blocks.append((LIGHT, data[a : a + chapters.PIECE], (a, 0, 0)))
    car = np.load(WORK + "/light_car.npy")
    blocks.append((CARSUN, car.tobytes(), (car.shape[1], car.shape[0], 0)))
    far = np.load(WORK + "/passing_far.npy")
    blocks.append((PASSING_FAR, far.tobytes(), (far.shape[1], far.shape[0], HIGH)))
    shapes, looks = plants()
    blocks += shapes
    floor = WORK + "/floor.npy"
    if os.path.exists(floor):
        f = np.load(floor)
        blocks.append((FLOOR, b"".join(f[..., j].tobytes() for j in range(f.shape[2])), (f.shape[1], f.shape[0], f.shape[2])))
    raw, n = woods(L, looks)
    blocks.append((WOODS, raw, (n, 0, 0)))
    raw, runs = cuts(L)
    blocks.append((CUTS, raw, (0, 0, 0)))
    log("%d trees, %.2f runs in sight per piece" % (n, runs))
    if os.path.exists(WORK + "/grass.bytes"):
        blocks.append((GRASS, lawns(WORK + "/grass.bytes"), (0, 0, 0)))
    Z = np.load(WORK + "/sheets.npz")
    for name in Z.files:
        if not name.endswith("_size"):
            blocks.append((SHEETS[name], Z[name].tobytes(), Z[name + "_size"]))
    if os.path.exists(WORK + "/air.bytes"):
        blocks.append((AIR, open(WORK + "/air.bytes", "rb").read(), (0, 0, 0)))
    G = np.load(WORK + "/ground.npz")
    parts = {k: G[k] for k in G.files}
    if os.path.exists(WORK + "/houses.npz"):
        Z = np.load(WORK + "/houses.npz")
        parts |= {k: Z[k] for k in Z.files}
    lit = WORK + "/light_ground.npz"
    baked = dict(np.load(lit)) if os.path.exists(lit) else {}
    for k in ("ribbon", "land", "far", "roof", "tri"):
        if k in parts and k in baked:
            parts[k][..., 12:19] = baked[k]
        elif k in parts:
            parts[k][..., 13:16] = 150, 160, 178
    # the far country is one more piece after all others; roofs are drawn with the ground
    ground = [k for k in ("ribbon", "land", "roof", "far") if k in parts]
    tri = np.concatenate([parts[k] for k in ground])
    piece = np.concatenate([parts[k + "_piece"] if k != "far" else np.full(len(parts["far"]), L.pieces) for k in ground])
    made = mesh_blocks(GROUND, tri, piece, L.pieces + 1)
    log("ground: %d triangles in %d blocks" % (len(tri), len(made)))
    blocks += made
    if "tri" in parts:
        made = mesh_blocks(HOUSES, parts["tri"], parts["piece"], L.pieces + 1)
        log("houses: %d triangles in %d blocks" % (len(parts["tri"]), len(made)))
        blocks += made
    for kind, name in ((THINGS, "things"), (NETS, "nets"), (PAINT, "paint")):
        if os.path.exists(WORK + "/%s.npz" % name):
            Z = np.load(WORK + "/%s.npz" % name)
            tri = Z["tri"]
            if name in baked:
                tri[..., 12:19] = baked[name]
            made = mesh_blocks(kind, tri, Z["piece"], L.pieces)
            log("%s: %d triangles in %d blocks" % (name, len(tri), len(made)))
            blocks += made
    text = NOTES.encode()
    whole = [b"RING", struct.pack("<5i", VERSION, L.n, PIECE, ROWS, len(blocks)), struct.pack("<i", len(text)), text]
    whole.append(struct.pack("<9f", WIDTH, HEIGHT, MARGIN, (WIDTH - 2 * MARGIN) * ROWS / L.n, INNER, INNER_TEXELS, OUTER_TEXELS, FADE, RANGE) + L.rows.astype("<f4").tobytes())
    with ThreadPoolExecutor(4) as pool:
        packed = list(pool.map(lambda b: chapters._pack(b[1]), blocks))
    whole += [struct.pack("<iii3I", kind, len(z), len(raw), *(int(v) for v in extra)) for (kind, raw, extra), z in zip(blocks, packed)]
    whole = b"".join(whole + packed)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with open(target, "wb") as f:
        f.write(whole)
    if target == TARGET:
        with open(TEXT, "w", encoding="utf-8") as f:
            f.write(hashlib.md5(whole).hexdigest()[:12] + "\n" + NOTES + "\n")
    by = {}
    for (kind, *_), z in zip(blocks, packed):
        by[kind] = by.get(kind, 0) + len(z)
    names = ("lap", "profile", "light map", "crowns", "tree shapes", "floor", "trees", "sight", "grass", "ground", "things", "nets", "paint", "houses", "sunbeams", "leaves", "sheet of things", "its relief", "pictures of trees", "sheet of paint", "sun on the car", "what the car mirrors", "its distances")
    log("%.2f MB: %s" % (os.path.getsize(target) / 1e6, ", ".join("%s %.2f" % (names[k], v / 1e6) for k, v in sorted(by.items()))))


if __name__ == "__main__":
    main(*sys.argv[1:])
