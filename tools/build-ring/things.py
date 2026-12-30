"""What stands beside the ring: guard rails, tyres, fences, walls, bridges, the stand at T13, and boards with the names.

    things.py            writes work/things.npz (solid, with the pictures of sheet.py) and work/nets.npz (see-through): tri, piece

Rails, tyres, fences and walls stand where the free map and the aerial photo have them; bridges and stand have the heights of the
survey. How many beams a rail has, the looks of the bridges and all boards are made up.
"""
import pickle

import numpy as np
import shapely
import shapely.geometry as sg
from scipy.ndimage import maximum_filter1d

import sheet
from kit import UP, Kit, heights, unit
from lap import ORIGIN, lap
from plants import cell
from rails import pieces
from sheet import uv
from survey import WORK, features, height, parts, resample

LINE = 28.0  # start and finish (metre of the lap)
STEEL, SOLID = uv(sheet.STEEL), uv(sheet.SOLID, 8)
ZINC = np.array([0.93, 0.94, 0.95])
STONE = np.array([0.93, 0.92, 0.90])
clear = []  # shapes of places that have to stay free of trees


def beside(L, s, u):
    """Places on the ground: (x, y, z), and the unit vectors from there to the road and along it."""
    s, u = np.asarray(s, float), np.asarray(u, float)
    left = unit(L.pick(L.left[:, 0], s)[:, None] * [1, 0] + L.pick(L.left[:, 1], s)[:, None] * [0, 1])
    p = np.c_[L.place(s, u), L.surface(s, u)]
    road = -np.sign(u)[:, None] * left
    return p, np.c_[road, 0 * s], np.c_[left[:, 1], -left[:, 0], 0 * s]


def between(a, b, *t):
    return [a + (b - a) * v for v in t]


# ------------------------------------------------------------------------------------ guard rails

SHAPE = np.array([(-0.155, 0.0), (-0.092, 0.083), (0.0, 0.014), (0.092, 0.083), (0.155, 0.0)])  # of a beam: height, towards the road (m)
LOWEST, NEXT = 0.36, 0.365      # height of the lowest beam's middle, and from one to the next (m)
SHARP, MORE = 1 / 230, 45       # outside of bends sharper than this there are three beams instead of two, and that long before (m)


def guard_rails(K, L, off, rng):
    e = np.diff(SHAPE, axis=0)
    face = unit(np.c_[-e[:, 1], e[:, 0]])                     # height, towards the road
    corner = unit(np.r_[face[:1], face[:-1] + face[1:], face[-1:]])
    v = np.r_[0, np.cumsum(np.linalg.norm(e, axis=1))]
    v /= v[-1]
    strips = np.array([uv(r) for r in sheet.RAILS])
    count = np.zeros(2)
    for j, side in enumerate((1, -1)):
        outside = maximum_filter1d(np.where(-L.k * side > SHARP, 1, 0), 2 * MORE + 1, mode="wrap") > 0
        for a, m in pieces(np.isfinite(off[j]), 5):
            closed = m == L.n
            n = max(1, int(round((m - (0 if closed else 1)) / 4)))
            s = a + np.linspace(0, m - (0 if closed else 1), n + 1)
            at = np.r_[off[j][(a + np.arange(m)) % L.n], off[j][a % L.n if closed else (a + m - 1) % L.n]]
            u = side * np.interp(s - a, np.arange(m + 1), at)
            P, road, _ = beside(L, s, u)
            down = np.ones(n + 1)
            if not closed and n > 5:                          # the ends go down into the ground
                down[[0, 1, -2, -1]] = 0.0, 0.62, 0.62, 0.0
            beams = 2 + outside[np.round((s[:-1] + s[1:]) / 2).astype(int) % L.n]
            count += (beams == 2).sum() * 4, (beams == 3).sum() * 4
            for b in range(3):
                i = np.flatnonzero(beams > b)
                z = (LOWEST + b * NEXT) * down - 0.35 * (1 - down)
                tint = ZINC * rng.uniform(0.86, 1.0, (len(i), 1))
                r = strips[rng.choice(4, len(i), p=[0.4, 0.2, 0.25, 0.15])]
                u0, u1 = r[:, 0], r[:, 2]
                Q = lambda k, q: P[k] + road[k] * SHAPE[q, 1] + UP * (z[k] + SHAPE[q, 0])[:, None]
                W = lambda k, q: road[k] * corner[q, 1] + UP * corner[q, 0]
                for q in range(4):
                    v0, v1 = r[:, 1] + (r[:, 3] - r[:, 1]) * v[q], r[:, 1] + (r[:, 3] - r[:, 1]) * v[q + 1]
                    T = np.stack([np.c_[u0, v0], np.c_[u1, v0], np.c_[u1, v1], np.c_[u0, v1]], 1)
                    K.quads(np.stack([Q(i, q), Q(i + 1, q), Q(i + 1, q + 1), Q(i, q + 1)], 1), T, tint, np.stack([W(i, q), W(i + 1, q), W(i + 1, q + 1), W(i, q + 1)], 1))
                K.quads(np.stack([Q(i, 0), Q(i + 1, 0), Q(i + 1, 4), Q(i, 4)], 1), r, tint * 0.9, -road[i])
            # posts every 2 m
            f = np.sort(np.r_[s, (s[:-1] + s[1:]) / 2])
            f = f[(f > s[0] + 2.5) & (f < s[-1] - 2.5)] if not closed else f[:-1]
            if not len(f):
                continue
            P, road, along = beside(L, f, side * np.interp(f - a, np.arange(m + 1), at))
            high = np.interp(f, s, down)
            top = (LOWEST + 0.13 + NEXT * (np.interp(f, (s[:-1] + s[1:]) / 2, beams) >= 2.5) + NEXT) * high - 0.35 * (1 - high)
            back, front = P - road * 0.12, P - road * 0.012
            w = along * 0.05
            low = -0.3 * UP
            up = UP * top[:, None]
            tint = ZINC * 0.82
            K.quads(np.stack([front - w + low, front + w + low, front + w + up, front - w + up], 1), STEEL, tint, road)
            K.quads(np.stack([front + w + low, back + w + low, back + w + up, front + w + up], 1), STEEL, tint, along)
            K.quads(np.stack([back - w + low, front - w + low, front - w + up, back - w + up], 1), STEEL, tint, -along)
    print("guard rails: %.1f km with two beams, %.1f km with three" % tuple(count / 1000))


# ------------------------------------------------------------------------------------ tyres


def tyres(K, L, off, walls, rng):
    """Stacks of five, two deep, in blocks of white and red."""
    size, high = 0.62, 1.05
    ends = np.flatnonzero(np.diff(walls[:, 1], append=1e9) != 1)
    first, n = 0, 0
    turn = np.radians([-90, -45, 0, 45, 90])
    for last in ends:
        w = walls[first : last + 1]
        first = last + 1
        j = int(w[0, 0])
        side = 1 - 2 * j
        s = np.arange(w[0, 1], w[-1, 1], 0.25)
        u = np.interp(s, w[:, 1], w[:, 2])
        rail = np.interp(s, w[:, 1], off[j][w[:, 1].astype(int) % L.n])
        u = np.where(np.isfinite(rail), np.minimum(u, rail - 0.75), u)
        p = L.place(s, side * u)
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        m = int(t[-1] / size)
        f = np.interp((np.arange(m) + 0.5) * size, t, s)
        u = np.interp(f, s, u)
        kind = 1 + (np.arange(m) // 9) % 2
        for row in (0, 1):
            P, road, along = beside(L, f, side * (u - 0.31 + row * size))
            shade = rng.uniform(0.86, 1.0, (m, 1)) * np.ones(3)
            if row == 0:
                cells = np.array([uv(r) for r in sheet.TYRES])[kind]
                ring = [P + (road * np.cos(a) + along * np.sin(a)) * size / 2 for a in turn]
                face = [road * np.cos(a) + along * np.sin(a) for a in turn]
                for q in range(4):
                    u0, u1 = (cells[:, 0] + (cells[:, 2] - cells[:, 0]) * v for v in (q / 4, (q + 1) / 4))
                    T = np.stack([np.c_[u0, cells[:, 1]], np.c_[u1, cells[:, 1]], np.c_[u1, cells[:, 3]], np.c_[u0, cells[:, 3]]], 1)
                    low, up = -0.05 * UP, high * UP
                    K.quads(np.stack([ring[q] + low, ring[q + 1] + low, ring[q + 1] + up, ring[q] + up], 1), T, shade, np.stack([face[q], face[q + 1], face[q + 1], face[q]], 1))
            r, a = road * size / 2, along * size / 2
            c = P + high * UP
            K.quads(np.stack([c + r - a, c + r + a, c - r + a, c - r - a], 1), np.array([uv(q, 2) for q in sheet.TOPS])[kind], shade, UP)
        n += 2 * m
    print("tyres: %d stacks along %d walls" % (n, len(ends)))


# ------------------------------------------------------------------------------------ fences and walls


def lines(kinds, limit):
    """Lines on the free map that come near the track, in the game's coordinates."""
    L = lap()
    for g, p in features("infrastructure"):
        if p.get("class") not in kinds:
            continue
        for l in parts(g):
            c = np.asarray((l.exterior if l.geom_type == "Polygon" else l).coords)[:, :2] - ORIGIN if l.geom_type in ("Polygon", "LineString") else None
            if c is not None and len(c) > 1 and np.isfinite(L.find(resample(c, 4.0, closed=False), limit)[0]).any():
                yield p, c


def fences(K, Nets, L, off):
    long_, wide, high = 0, 2.5, 2.0
    r = cell("mesh")
    for p, c in lines(("fence",), 46):
        q = resample(c, wide, closed=False)
        s, u, _ = L.find(q)
        # behind the guard rail, not in front of it
        rail = np.where(u > 0, off[0][np.round(s).astype(int) % L.n], off[1][np.round(s).astype(int) % L.n])
        near = np.abs(u) < np.nan_to_num(rail, nan=0) + 0.7
        q[near] = L.place(s[near], np.sign(u[near]) * (rail[near] + 0.7))
        open_ = np.isnan(rail) & (np.abs(u) < L.pick(L.half, s) + 3.0)
        z = heights(L, q)
        d = np.linalg.norm(np.diff(q, axis=0), axis=1)
        ok = ~(open_[:-1] | open_[1:]) & (d > 0.4) & (d < 5) & (np.minimum(np.abs(u[:-1]), np.abs(u[1:])) < 48)
        A, B = np.c_[q, z][:-1][ok], np.c_[q, z][1:][ok]
        h = UP * high
        Nets.quads(np.stack([A, B, B + h, A + h], 1), r, (0.52, 0.56, 0.54), two=False)
        x = unit(np.c_[(B - A)[:, :2], np.zeros(len(A))]) * 0.03
        y = np.c_[-x[:, 1], x[:, 0], x[:, 2]]
        up, low = UP * (high + 0.08), UP * -0.2
        for f, g, n in ((x, y, y), (-x, -y, -y), (y, -x, -x), (-y, x, x)):
            K.quads(np.stack([A + g - f + low, A + g + f + low, A + g + f + up, A + g - f + up], 1), STEEL, (0.42, 0.46, 0.44), unit(n))
        long_ += d[ok].sum()
        clear.append(sg.LineString(q).buffer(0.7, quad_segs=2))
    print("fences: %.1f km" % (long_ / 1000))


def walls(K, L, off):
    """Low walls of concrete, as high as the survey has them."""
    r = [uv(q) for q in sheet.CONCRETE]
    n = 0
    for p, c in lines(("wall", "jersey_barrier", "retaining_wall"), 34):
        q = resample(c, 4.0, closed=False)
        side = np.sign(np.nan_to_num(L.find(q)[1])).mean()
        z = heights(L, q)
        e = unit(np.diff(q, axis=0))
        e = np.r_[e, e[-1:]]
        across = np.c_[-e[:, 1], e[:, 0]]
        tops = np.stack([height("dom1", *(q + across * v + ORIGIN).T) - height("dgm1", *(q + across * v + ORIGIN).T) for v in (-0.8, -0.4, 0, 0.4, 0.8)])
        high = float(np.clip(np.nanmedian(np.nanmax(tops, 0)), 0.8, 2.2))
        if p.get("class") == "jersey_barrier":
            high = 0.81
        A, B = np.c_[q, z][:-1], np.c_[q, z][1:]
        w = np.c_[across, 0 * z] * 0.13
        up, low = UP * high, UP * -0.35
        m = np.arange(len(A)) % 2
        cells = np.array(r)[m]
        for k in (1, -1):
            K.quads(np.stack([A + k * w[:-1] + low, B + k * w[1:] + low, B + k * w[1:] + up, A + k * w[:-1] + up], 1), cells, STONE, k * unit(w[:-1]))
        K.quads(np.stack([A - w[:-1] + up, B - w[1:] + up, B + w[1:] + up, A + w[:-1] + up], 1), cells[:, [0, 1, 2, 1]] + [0, 0, 0, 0.02], STONE, UP)
        n += 4 * len(A)
        clear.append(sg.LineString(q).buffer(1.3, quad_segs=2))
    print("walls: %.0f m" % n)


# ------------------------------------------------------------------------------------ bridges


def plate(K, p, across, wide, top, thick, rail, colour=STONE):
    """The deck of a bridge along places p (n, 2) whose tops are at these heights; rail: height of its solid sides."""
    r = [uv(q) for q in sheet.CONCRETE]
    a, b = p[:-1], p[1:]
    za, zb = top[:-1], top[1:]
    n = np.append(across, 0)
    at = lambda q, k, z: np.c_[q + across * k * wide / 2, z]
    m = np.array(r)[np.arange(len(a)) % 2]
    for k in (1, -1):
        K.quads(np.stack([at(a, k, za - thick), at(b, k, zb - thick), at(b, k, zb + rail), at(a, k, za + rail)], 1), m, colour, k * n)
        inner = lambda q, z: np.c_[q + across * k * (wide / 2 - 0.25), z]
        K.quads(np.stack([inner(a, za), inner(b, zb), inner(b, zb + rail), inner(a, za + rail)], 1), m, colour, -k * n)
        K.quads(np.stack([at(a, k, za + rail), at(b, k, zb + rail), inner(b, zb + rail), inner(a, za + rail)], 1), m[:, [0, 1, 2, 1]] + [0, 0, 0, 0.01], colour, UP)
    K.quads(np.stack([at(a, 1, za - thick), at(b, 1, zb - thick), at(b, -1, zb - thick), at(a, -1, za - thick)], 1), r[0], colour * 0.9, -UP)
    K.quads(np.stack([at(a, 1, za), at(b, 1, zb), at(b, -1, zb), at(a, -1, za)], 1), SOLID, (0.40, 0.40, 0.41), UP)


def road_bridge(K, L, ends, deck, wide, shift, piers, rail):
    """A road bridge over the track. ends: the middle of its road there (m from ORIGIN); deck: heights of its road above the track, from
    one end to the other, as the survey has them; piers: places of supports along it (m from the middle of the track, left positive)."""
    a, b = np.array(ends, float)
    d = unit(b - a)
    across = np.array([-d[1], d[0]])
    n = int(np.ceil(np.linalg.norm(b - a) / 4))
    p = a + (b - a) * np.linspace(0, 1, n + 1)[:, None] + across * shift
    base = L.z[int(np.median(L.find(p)[0]))]
    top = base + np.interp(np.linspace(0, 1, n + 1), np.linspace(0, 1, len(deck)), deck)
    plate(K, p, across, wide, top, 0.95, rail)
    clear.append(sg.LineString(p).buffer(wide / 2 + 1.6, cap_style="flat"))
    r = uv(sheet.CONCRETE[1])
    s, u, _ = L.find(p)
    for v in piers:
        t = np.interp(v, u if u[-1] > u[0] else u[::-1], np.arange(n + 1) if u[-1] > u[0] else np.arange(n + 1)[::-1])
        c = np.array([np.interp(t, np.arange(n + 1), p[:, k]) for k in (0, 1)])
        z0, z1 = float(heights(L, c[None])[0]) - 0.6, float(np.interp(t, np.arange(n + 1), top)) - 0.95
        side = across * (wide / 2 - 0.5)
        K.box(np.append(c - side, z0 / 2 + z1 / 2), np.append(c + side, z0 / 2 + z1 / 2), 0.7, z1 - z0, r, STONE, bottom=False)
    print("bridge over metre %.0f: the road under it has %.1f m" % (np.median(s), top.min() - 0.95 - L.z[int(np.median(s))]))


def foot_bridge(K, L):
    """The white truss bridge at T13."""
    a, b = np.array([-306.0, -2793.6]), np.array([-284.5, -2824.6])
    base = L.z[20696]
    d = unit(b - a)
    x = np.array([-d[1], d[0]]) * 0.95
    n = 18
    p = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
    low, high = base + 5.65, base + 7.05
    white = (0.90, 0.91, 0.92)
    at = lambda k, side, z: np.append(p[k] + x * side, z)
    for side in (1, -1):
        for z in (low, high):
            K.box(at(0, side, z), at(n, side, z), 0.13, 0.13, SOLID, white)
        for k in range(n + 1):
            K.box(at(k, side, low), at(k, side, high), 0.07, 0.07, SOLID, white, up=np.append(d, 0), ends=False)
            if k < n:
                K.box(at(k, side, low if k % 2 else high), at(k + 1, side, high if k % 2 else low), 0.06, 0.06, SOLID, white, ends=False)
    for k in range(n + 1):
        K.box(at(k, 1, high), at(k, -1, high), 0.06, 0.06, SOLID, white, ends=False)
    K.box(np.append(p[0], low), np.append(p[-1], low), 1.8, 0.10, STEEL, ZINC * 0.8)
    clear.append(sg.LineString([a - d * 4, b + d * 4]).buffer(2.4))
    for k in (0, n):  # the towers with the stairs
        for side in (1, -1):
            for out in (0.0, 2.4):
                q = p[k] + x * side + d * (out if k else -out)
                z = float(heights(L, q[None])[0]) - 0.3
                K.post(np.append(q, z), high - z, 0.16, SOLID, white, along=d)
        c = p[k] + d * (1.2 if k else -1.2)
        K.box(np.append(c - d * 1.2, low), np.append(c + d * 1.2, low), 1.9, 0.12, STEEL, ZINC * 0.8)


def lattice(K, a, b, size, bays, colour):
    """A square truss from a to b."""
    d = unit(b - a)
    s = unit(np.cross(d, UP)) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(s, d)
    q = [(s * i + u * j) * size / 2 for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    for o in q:
        K.box(a + o, b + o, 0.06, 0.06, SOLID, colour, up=u)
    for k in range(bays):
        p, r = between(a, b, k / bays, (k + 1) / bays)
        for i in range(4):
            K.box(p + q[i], r + q[(i + 1) % 4], 0.035, 0.035, SOLID, colour, up=u if i % 2 else s, ends=False)


def gantry(K, L, s, left, right, high, size=0.55, colour=(0.80, 0.81, 0.83), turned=0.0):
    """Two masts and a truss across the track."""
    ends = []
    for u, more in ((left, turned / 2), (right, -turned / 2)):
        p = L.place(np.array([s + more]) % L.n, np.array([float(u)]))
        z = float(heights(L, p)[0])
        ends.append(np.array([*p[0], z]))
    top = L.z[int(s) % L.n] + high
    for e in ends:
        lattice(K, e - 0.2 * UP, np.array([e[0], e[1], top + size / 2]), size * 0.9, 7, colour)
    a, b = (np.array([e[0], e[1], top]) for e in ends)
    clear.append(sg.LineString([a[:2], b[:2]]).buffer(1.6))
    lattice(K, a, b, size, int(np.linalg.norm(b - a) / 1.1), colour)
    return a, b


def start(K, L):
    """The banner over the line."""
    a, b = gantry(K, L, LINE, L.half[28] + 2.6, -(L.half[28] + 1.9), 6.35)
    d = unit(b - a)
    m, w = (a + b) / 2, 5.4
    n = unit(np.cross(d, UP))
    n = n if n @ np.append(-L.along[28], 0) > 0 else -n                 # against the way one drives
    low, up = m - UP * 1.62, m - UP * 0.27
    r = -d if np.cross(-d, UP) @ n > 0 else d                           # to the right as one sees it
    for k in (1, -1):
        K.quads([(low - k * r * w + k * n * 0.05, low + k * r * w + k * n * 0.05, up + k * r * w + k * n * 0.05, up - k * r * w + k * n * 0.05)], uv(sheet.BANNER), (1, 1, 1), k * n)


# ------------------------------------------------------------------------------------ the stand at T13


def stand(K, L):
    """The long open stand beside the start: 114 m, its rows rise away from the track."""
    a, b = np.array([-392.3, -2697.3]), np.array([-312.5, -2778.9])
    d = unit(b - a)
    back = np.array([-d[1], d[0]])                                        # up the rows
    long_, rows, deep, rise = float(np.linalg.norm(b - a)), 15, 0.83, 0.44
    n = 7
    t = np.linspace(0, long_, n + 1)
    floor = heights(L, a + d * t[:, None] - back * 8.2)
    clear.append(sg.Polygon([a - back * 20, b - back * 20, b + back * 8, a + back * 8]))
    x0, y0, x1, y1 = sheet.SEATS
    seat = [uv((x0, y0 + 32 * k, x1, y0 + 32 * k + 32)) for k in range(4)]
    stone = uv(sheet.CONCRETE[0])
    at = lambda k, v, z: np.c_[a + d * t[k][:, None] + back * v, z]
    i = np.arange(n)
    z = floor + 2.35
    f, face = -np.append(back, 0), np.append(back, 0)
    K.quads(np.stack([at(i, -7.5, floor[:-1] - 0.4), at(i + 1, -7.5, floor[1:] - 0.4), at(i + 1, -7.5, z[1:]), at(i, -7.5, z[:-1])], 1), stone, STONE * 0.95, f)
    for r in range(rows):
        v, w = -7.5 + r * deep, -7.5 + (r + 1) * deep
        h = z + r * rise
        K.quads(np.stack([at(i, v, h[:-1]), at(i + 1, v, h[1:]), at(i + 1, w, h[1:]), at(i, w, h[:-1])], 1), SOLID, (0.50, 0.49, 0.47), UP)
        K.quads(np.stack([at(i, v + 0.42, h[:-1]), at(i + 1, v + 0.42, h[1:]), at(i + 1, v + 0.55, h[1:] + rise), at(i, v + 0.55, h[:-1] + rise)], 1), seat[r % 4], (1, 1, 1), f)
    end, top = -7.5 + rows * deep, z + rows * rise
    g = heights(L, a + d * t[:, None] + back * (end + 0.5))
    K.quads(np.stack([at(i, end, g[:-1] - 0.5), at(i + 1, end, g[1:] - 0.5), at(i + 1, end, top[1:] + 1.0), at(i, end, top[:-1] + 1.0)], 1), uv(sheet.RIBS), (0.78, 0.78, 0.77), face)
    K.quads(np.stack([at(i, end - 0.02, top[:-1] - rise), at(i + 1, end - 0.02, top[1:] - rise), at(i + 1, end - 0.02, top[1:] + 1.0), at(i, end - 0.02, top[:-1] + 1.0)], 1), uv(sheet.RIBS), (0.78, 0.78, 0.77), f)
    for k, side in ((0, -1), (n, 1)):
        for r in range(0, rows, 3):
            v, w = -7.5 + r * deep, -7.5 + min(rows, r + 3) * deep
            q = np.array([k])
            K.quads(np.stack([at(q, v, floor[q] - 1.6), at(q, w, floor[q] - 1.6), at(q, w, z[q] + min(rows, r + 3) * rise), at(q, v, z[q] + r * rise)], 1), stone, STONE * 0.95, np.append(d * side, 0))


# ------------------------------------------------------------------------------------ boards


def board(K, p, along, face, wide, high, foot, cell_, posts=2):
    """A board on posts: p: its foot in the middle; face: the way it looks."""
    face = unit(face)
    r = unit(np.cross(UP, face))
    c = p + UP * foot
    clear.append(sg.LineString([p[:2] - r[:2] * wide / 2, p[:2] + r[:2] * wide / 2, p[:2] + face[:2] * 14, p[:2] - r[:2] * wide / 2]).convex_hull.buffer(1.5))
    q = lambda k: [c - k * r * wide / 2, c + k * r * wide / 2, c + k * r * wide / 2 + UP * high, c - k * r * wide / 2 + UP * high]
    K.quads([q(1)], cell_, (1, 1, 1), face)
    K.quads([[v - face * 0.03 for v in q(-1)]], STEEL, ZINC * 0.7, -face)
    for v in np.linspace(-0.36, 0.36, posts) if posts > 1 else [0.0]:
        K.post(p + r * wide * v - face * 0.06 - UP * 0.4, foot + high + 0.35, 0.06, STEEL, ZINC * 0.8, along=face[:2])


def boards(K, L, off):
    n = 0
    for (name, s), cell_ in zip(sheet.SECTIONS, sheet.NAMES):
        ahead = L.k[(int(s) + np.arange(20, 110)) % L.n].mean()
        side = -1 if ahead > 0 else 1                                    # where one looks before the bend: its outside
        for m in list(range(0, 40, 4)) + list(range(-4, -40, -4)):        # where there is a rail to stand behind
            i = int(s + m) % L.n
            if np.isfinite(off[(1 - side) // 2, i]):
                break
        P, road, along = beside(L, np.array([float(i)]), np.array([side * (off[(1 - side) // 2, i] + 1.0)]))
        board(K, P[0], along[0], -along[0] + 0.30 * road[0], 3.4, 0.45, 1.55, uv(cell_))
        n += 1
    for k in range(20):
        i = int(LINE + 1000 * (k + 1)) % L.n
        o = off[1, i] if np.isfinite(off[1, i]) else L.half[i] + 2.5
        P, road, along = beside(L, np.array([float(i)]), np.array([-(o + 0.45)]))
        board(K, P[0], along[0], -along[0] + 0.2 * road[0], 0.62, 0.62, 1.25, uv(sheet.KMS[k]), posts=1)
        n += 1
    print("boards: %d" % n)


def main():
    L = lap()
    R = np.load(WORK + "/rails.npz")
    off = R["off"]
    rng = np.random.default_rng(5)
    K, Nets = Kit(L), Kit(L)
    guard_rails(K, L, off, rng)
    tyres(K, L, off, R["tyres"], rng)
    fences(K, Nets, L, off)
    walls(K, L, off)
    road_bridge(K, L, [(-2368.6, -410.8), (-2350.0, -455.3)], (5.35, 5.65, 5.9, 6.0, 6.0, 5.95, 5.95), 4.9, 0.3, (13.0, -13.5), 1.15)
    road_bridge(K, L, [(341.0, -2157.8), (392.0, -2235.6)], (6.8, 6.95, 7.2, 7.3, 7.25, 6.8, 6.2, 5.6, 4.8), 5.6, 0.0, (-15.5, 13.0, 30.0), 0.9)
    foot_bridge(K, L)
    gantry(K, L, 18021.5, 13.0, -12.0, 6.6, 0.95, (0.62, 0.64, 0.67), turned=-1.5)
    start(K, L)
    stand(K, L)
    boards(K, L, off)
    pickle.dump(shapely.union_all(clear), open(WORK + "/clear.pkl", "wb"))
    for name, k in (("things", K), ("nets", Nets)):
        tri, piece = k.finish()
        np.savez(WORK + "/%s.npz" % name, tri=tri, piece=piece)
        print("%s: %d triangles, %.0f per piece of the lap, at most %d" % (name, len(tri), len(tri) / L.pieces, np.bincount(piece).max()))


if __name__ == "__main__":
    main()
