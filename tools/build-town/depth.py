"""Gives walls near the road real depth: windows and doors in their recesses, sills, shutters, canopies, awnings, balconies.

On the atlas a window is only painted. atlas.py has written down where (atlas.json): here the wall gets a hole there, the painted
window goes to the back of it, and the sides of the hole get what the wall shows right beside it. The same is done with
photographed walls, whose windows were marked by hand (openings.py).

How deep and how wide everything is has been made up to suit the kind of building; no source knows it.
"""
import functools
import json
import math
import os

import numpy as np
import shapely.geometry as sg

import atlas
import props
from common import WORK
from mesh import triangulate

NEAR = 60.0  # houses further away from the lap than this keep their painted windows (m)
SOLID = atlas.uv("hall", 11)
STONE, SILL, SHEET, DARK = (0.62, 0.61, 0.59), (0.78, 0.78, 0.76), (0.40, 0.41, 0.43), (0.30, 0.32, 0.34)
ZINC = [(0.60, 0.62, 0.63), (0.60, 0.62, 0.63), (0.46, 0.30, 0.22), (0.86, 0.86, 0.84)]  # gutters: zinc, copper, painted white
RISE, TREAD = 0.17, 0.28  # of the steps to a front door (m)


@functools.lru_cache(1)
def parts():
    f = os.path.join(WORK, "tex/atlas.json")
    return json.load(open(f))


@functools.lru_cache(1)
def names():
    """What a cell of the atlas is called, by its texture rectangle."""
    return {atlas.uv(row, k): (row, k) for row in atlas.ROW for k in range(atlas.N)}


class Face:
    """One wall. Places on it are (metres to the right, height, metres out of it)."""

    def __init__(self, bag, base, u, n, eye):
        self.bag, self.base, self.u, self.n, self.eye = bag, np.asarray(base, float), np.asarray(u, float), np.asarray(n, float), eye

    def at(self, p):
        p = np.asarray(p, float)
        return self.base + self.u * p[..., :1] + self.n * p[..., 2:] + np.stack([0 * p[..., 1], 0 * p[..., 1], p[..., 1]], -1)

    def quad(self, corners, uv, col, facing, mat="atlas"):
        """Four corners, counter-clockwise from outside; facing: (right, up, out)."""
        P = self.at(corners)
        f = self.u * facing[0] + self.n * facing[2] + np.array([0, 0, facing[1]])
        f /= np.linalg.norm(f)
        self.bag.quads(mat, P[:1], P[1:2], P[2:3], P[3:], [uv], col, None, f)

    def front(self, x0, z0, x1, z1, out, r, col=(1, 1, 1), mat="atlas"):
        """Parallel to the wall; r: texture rectangle."""
        self.quad([(x0, z0, out), (x1, z0, out), (x1, z1, out), (x0, z1, out)], [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], col, (0, 0, 1), mat)

    def side(self, x, z0, z1, a, b, right, r, col=(1, 1, 1), mat="atlas"):
        """Across the wall and upright, from a to b metres out, facing to the right or to the left. r: u at a, v at z0, u at b, v at z1."""
        if right:
            self.quad([(x, z0, b), (x, z0, a), (x, z1, a), (x, z1, b)], [(r[2], r[1]), (r[0], r[1]), (r[0], r[3]), (r[2], r[3])], col, (1, 0, 0), mat)
        else:
            self.quad([(x, z0, a), (x, z0, b), (x, z1, b), (x, z1, a)], [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], col, (-1, 0, 0), mat)

    def level(self, x0, x1, a, b, z, up, r, col=(1, 1, 1), mat="atlas", wide=0.0):
        """Level, from a to b metres out. r: u at x0, v at a, u at x1, v at b. wide: how much further it reaches on both sides at b."""
        if up:
            self.quad([(x0 - wide, z, b), (x1 + wide, z, b), (x1, z, a), (x0, z, a)], [(r[0], r[3]), (r[2], r[3]), (r[2], r[1]), (r[0], r[1])], col, (0, 1, 0), mat)
        else:
            self.quad([(x0, z, a), (x1, z, a), (x1 + wide, z, b), (x0 - wide, z, b)], [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], col, (0, -1, 0), mat)

    def block(self, x0, x1, z0, z1, out, r=SOLID, col=(1, 1, 1), edge=None, a=0.0, ends=(True, True), mat="atlas"):
        """A box on the wall: front, both ends, and top or bottom, whichever the driver can see. edge: texture of all but the front."""
        e = edge or (r if r is SOLID else (r[0], r[1], r[0] + (r[2] - r[0]) * 0.03, r[3]))
        self.front(x0, z0, x1, z1, out, r, col, mat)
        for x, right, there in ((x0, False, ends[0]), (x1, True, ends[1])):
            if there:
                self.side(x, z0, z1, a, out, right, e, col, mat)
        if z1 < self.eye + 0.7:
            self.level(x0, x1, a, out, z1, True, e, col, mat)
        if z0 > self.eye - 0.7:
            self.level(x0, x1, a, out, z0, False, e, col, mat)

    def holed(self, shape, holes, uv, col, mat="atlas"):
        """The wall itself without its holes. shape: polygon in (metres to the right, height); uv: what the texture is at such places."""
        for h in holes:
            shape = shape.difference(sg.box(*h))
        tri = triangulate(shape)
        if not len(tri):
            return
        q = tri.reshape(-1, 2)
        P = self.at(np.c_[q, np.zeros(len(q))])
        self.bag.add(mat, P.reshape(-1, 3, 3), uv(q).reshape(-1, 3, 2), col, 1.0, np.broadcast_to(self.n, (len(tri), 3)))

    def recess(self, hole, depth, uv, col, mat="atlas", inner=False, floor=None, ends=(True, True), top=True, scale=1.0):
        """The sides of a hole. They show what the wall shows beside it, mirrored; inner: what its frame shows. floor: its own
        texture and colour, if the bottom is to be seen; None: a sill comes there."""
        x0, z0, x1, z1 = hole
        k = -0.02 if inner else 1.0
        for x, right, there in ((x0, True, ends[0]), (x1, False, ends[1])):
            if there:
                s = -1 if right else 1
                near, far = uv(np.array([[x - s * 0.004 * (1 if inner else -1), z0], [x + s * depth * k, z1]]))
                self.side(x, z0, z1, -depth, 0.0, right, (far[0], near[1], near[0], far[1]), col, mat)
        if top and z1 > self.eye - 0.7:
            a, b = uv(np.array([[x0, z1 + depth * k], [x1, z1]]))
            self.level(x0, x1, -depth, 0.0, z1, False, (a[0], a[1], b[0], b[1]), col, mat)
        if floor and z0 < self.eye + 0.7:
            self.level(x0, x1, -depth, 0.0, z0, True, *floor)


class Deep(Face):
    """A wall made of cells of the atlas."""

    def __init__(self, bag, base, u, n, eye, plan, blank, ground, free, juts):
        super().__init__(bag, base, u, n, eye)
        self.plan, self.blank, self.ground, self.free, self.juts = plan, blank, ground, free, juts
        k = plan["plain"]
        self.back = 0.05 if plan["timber"] else 0.10 + 0.05 * k if plan["old"] else 0.13 + 0.07 * k

    def cell(self, shape, a0, a1, z0, z1, rect, col, beside=(None, None, None, None)):
        """One bay of one storey. shape: what there is of it; beside: the cells to the left, to the right, below, above. -> done?"""
        name = names().get(rect)
        mine = parts().get("%s %d" % name) if name else None
        if not mine:
            return False
        kx, ky = (a1 - a0) / 3.0, (z1 - z0) / 2.85
        X, Z = lambda x: a0 + x * kx, lambda y: z0 + y * ky
        box = lambda b: (X(b[0]), Z(b[1]), X(b[2]), Z(b[3]))

        def uv(q, r=rect):
            q = np.asarray(q, float)
            fx, fy = np.clip((q[..., 0] - a0) / (a1 - a0), 0, 1), np.clip((q[..., 1] - z0) / (z1 - z0), 0, 1)
            return np.stack([r[0] + (r[2] - r[0]) * fx, r[1] + (r[3] - r[1]) * fy], -1)

        def piece(x0, y0, x1, y1, r=rect):
            a, b = uv(np.array([[X(x0), Z(y0)], [X(x1), Z(y1)]]), r)
            return a[0], a[1], b[0], b[1]

        row, k = name
        of = {}
        for p in mine:
            of.setdefault(p["kind"], []).append(p)
        if row == "ground" and k == 9:
            of["flowers"] = of["window"]
        # only what lies well inside the wall can be cut out of it
        need = [box(p["box"]) for p in of.get("window", []) + of.get("door", []) + of.get("gate", []) + of.get("glazing", [])]
        if any(not shape.buffer(1e-6).contains(sg.box(*h)) for h in need):
            return False
        if "balcony" in of:
            return self.balcony(shape, a0, a1, z0, z1, rect, col, of["balcony"][0], uv, piece, X, Z)
        holes = []
        if "ribbon" in of:
            same = [c == rect for c in beside[:2]]
            x0, x1 = a0 + (0 if same[0] else 0.22), a1 - (0 if same[1] else 0.22)
            _, y0, _, y1 = of["ribbon"][0]["box"]
            hole = (x0, Z(y0), x1, Z(y1))
            r = (*piece(0, y0, 3, y1),)
            d = 0.16
            self.front(*hole, -d, r)
            b = self.blank
            plain = lambda q: uv(q, b)
            self.recess(hole, d, plain, col, ends=(not same[0], not same[1]))
            self.sill(x0, x1, hole[1], d, wide=0.0)
            self.holed(shape, [(a0, Z(y0), a1, Z(y1))], uv, col)
            for p0, p1, there in ((a0, x0, not same[0]), (x1, a1, not same[1])):
                if there:
                    self.holed(shape.intersection(sg.box(p0, Z(y0), p1, Z(y1))), [], plain, col)
            return True
        if "stairs" in of:
            h = (X(0.85), z0, X(2.15), z1)
            self.holed(shape, [h], uv, col)
            self.front(*h, -0.12, piece(0.85, 0, 2.15, 2.85))
            self.recess(h, 0.12, uv, col, top=beside[3] != rect, floor=None)
            return True
        if "entrance" in of:
            h = (a0, z0, a1, Z(2.3))
            d = 0.9
            self.holed(shape, [h], uv, col)
            self.front(*h, -d, piece(0, 0, 3, 2.3))
            self.recess(h, d, lambda q: uv(q, self.blank), col, floor=(SOLID, STONE))
            self.block(a0, a1, Z(2.3), Z(2.62), 1.3, piece(0, 2.32, 3, 2.6))
            self.jut(a0, a1, 1.3, Z(2.3), Z(2.62))
            return True
        for p in of.get("window", []):
            x0, y0, x1, y1 = p["box"]
            h = box(p["box"])
            holes.append(h)
            other = rect
            if row == "modern" and k == 5:  # its railing is real now: the same window without one
                other = atlas.uv("ground", 5)
            elif row == "ground" and k == 9:  # and without flowers
                other = atlas.uv("modern", 9)
            fit = parts()["%s %d" % names()[other]][0]["box"] if other is not rect else p["box"]
            self.front(*h, -self.back, piece(fit[0] + 0.02, fit[1], fit[2] - 0.02, fit[3] - 0.05, other))
            self.recess(h, self.back, uv, col, floor=None if p["sill"] else (piece(x0, y0 - 0.05, x1, y0 - 0.01) if y0 > 0.1 else SOLID, col if y0 > 0.1 else STONE))
            if p["sill"]:
                self.sill(h[0], h[2], h[1], self.back)
        for p in of.get("door", []) + of.get("gate", []) + of.get("glazing", []):
            x0, y0, x1, y1 = p["box"]
            h = box(p["box"])
            holes.append(h)
            kind = p["kind"]
            d = {"door": 0.12 + self.back, "gate": 0.10 + 0.6 * self.back, "glazing": 0.24 if y0 > 0.2 else 0.7}[kind]
            top = 1.70 if "awning" in of else y1
            self.front(*h, -d, piece(x0 + 0.01, y0, x1 - 0.01, top - 0.01))
            self.recess(h, d, uv, col, inner=kind == "glazing", floor=(SOLID, STONE if kind != "gate" else (0.5, 0.49, 0.48)))
        for p in of.get("shutter", []):
            h = box(p["box"])
            self.block(*[h[i] for i in (0, 2, 1, 3)], 0.045, piece(*p["box"]), col)
        for p in of.get("railing", []):
            x0, y0, x1, y1 = box(p["box"])
            self.bars(x0 - 0.02, x1 + 0.02, y0 - 0.02, y1, 0.07, SHEET)
        for p in of.get("step", []):
            self.steps(X(p["box"][0]), X(p["box"][2]), Z(p["box"][3]) - 0.02)
        for p in of.get("canopy", []):
            x0, y0, x1, y1 = box(p["box"])
            far = min(0.55 if self.plan["old"] else 0.95, max(0.3, self.free((x0 + x1) / 2) - 0.8))
            self.block(x0, x1, y0 + 0.02, y1 + 0.04, far, SOLID, [SHEET, (0.72, 0.72, 0.70), (0.30, 0.24, 0.20)][int(self.plan["plain"] * 2.99)])
            self.jut(x0, x1, far, y0, y1)
        for p in of.get("board", []):
            h = box(p["box"])
            self.block(h[0], h[2], h[1], h[3], 0.13, piece(*p["box"]), (1, 1, 1))
        for p in of.get("awning", []):
            self.awning(box(p["box"]), piece(*p["box"]))
        for p in of.get("flowers", []):
            x0, y0, x1, y1 = box(p["box"])
            self.block(x0 + 0.02, x1 - 0.02, y0 - 0.02, y0 + 0.16, 0.2, SOLID, (0.42, 0.28, 0.20), a=0.02)
            u0, v0, u1, v1 = props.cell("blossom")
            tint = [(0.95, 0.20, 0.25), (0.95, 0.35, 0.45), (0.95, 0.90, 0.85)][int(self.plan["plain"] * 29.9) % 3]
            m = (u0 + u1) / 2
            for a, b, c, d in ((x0, (x0 + x1) / 2, u0, m), ((x0 + x1) / 2, x1, m, u1)):
                self.front(a, y0 + 0.05, b, y0 + 0.5, 0.14, (c, v0, d, v1), tint, "leaf")
        self.holed(shape, holes, uv, col)
        return True

    def sill(self, x0, x1, z, depth, wide=0.08, out=0.055, col=SILL):
        """A window sill: a plate that lies in the recess and sticks out a little further than the wall on all sides."""
        w = wide * (1 + depth / out) if out else 0
        if z < self.eye + 0.7:
            a = -depth
            self.quad([(x0 - wide, z, out), (x1 + wide, z, out), (x1, z, a), (x0, z, a)], [SOLID[:2]] * 4, col, (0, 1, 0))
        self.front(x0 - wide, z - 0.045, x1 + wide, z, out, (*SOLID[:2], *SOLID[:2]), col)
        if z > self.eye - 0.7:
            self.level(x0 - wide, x1 + wide, 0, out, z - 0.045, False, (*SOLID[:2], *SOLID[:2]), col)
        if wide:
            for x, right in ((x0 - wide, False), (x1 + wide, True)):
                self.side(x, z - 0.045, z, 0, out, right, (*SOLID[:2], *SOLID[:2]), col)

    def bars(self, x0, x1, z0, z1, out, col, sides=False):
        """A railing of bars, cut out of the texture of the plants and fences."""
        u0, v0, u1, v1 = props.cell("railing")
        k = max(1, round((x1 - x0) / 1.9))
        for i in range(k):
            self.front(x0 + (x1 - x0) * i / k, z0, x0 + (x1 - x0) * (i + 1) / k, z1, out, (u0, v0, u1, v1), col, "leaf")
        if sides:
            part = u0 + (u1 - u0) * min(1, out / 1.9)
            self.side(x0, z0, z1, 0, out, False, (u0, v0, part, v1), col, "leaf")
            self.side(x1, z0, z1, 0, out, True, (u0, v0, part, v1), col, "leaf")

    def steps(self, x0, x1, top):
        """Steps from the ground to a front door."""
        foot = self.ground((x0 + x1) / 2, 0.5)
        room = self.free((x0 + x1) / 2) - 0.9
        n = max(1, math.ceil((top - foot) / RISE - 0.25))
        n = min(n, 1 + max(0, int((room - 0.3) / TREAD)))
        plate = (*SOLID[:2], *SOLID[:2])
        last, z = 0.0, top
        for i in range(n):
            out = 0.32 + i * TREAD
            low = z - RISE if i < n - 1 else min(z, foot) - 0.15
            self.level(x0, x1, last, out, z, True, plate, STONE)
            self.front(x0, low, x1, z, out, plate, STONE)
            for x, right in ((x0, False), (x1, True)):
                self.side(x, low, z, 0, out, right, plate, STONE)
            last, z = out, z - RISE

    def awning(self, h, r):
        """Rolled out over the pavement: a slope of cloth and its hem."""
        x0, z0, x1, z1 = h
        far = float(np.clip(self.free((x0 + x1) / 2) - 1.2, 0.35, 1.25))
        zt, zf = z1 + 0.02, z1 - 0.34
        hem = zf - 0.17
        v = r[1] + (r[3] - r[1]) * 0.25
        s = np.array([0, far - 0.1, zt - zf])
        self.quad([(x0, zf, far), (x1, zf, far), (x1, zt, 0.1), (x0, zt, 0.1)], [(r[0], v), (r[2], v), (r[2], r[3]), (r[0], r[3])], (1, 1, 1), (0, s[1], s[2]))
        self.quad([(x0, zt, 0.1), (x1, zt, 0.1), (x1, zf, far), (x0, zf, far)], [(r[0], r[3]), (r[2], r[3]), (r[2], v), (r[0], v)], (1, 1, 1), (0, -s[1], -s[2]))
        self.front(x0, hem, x1, zf, far, (r[0], r[1], r[2], v))
        self.jut(x0, x1, far, hem, zt)

    def balcony(self, shape, a0, a1, z0, z1, rect, col, p, uv, piece, X, Z):
        """In front of the wall, or cut into it."""
        k = self.plan["plain"]
        x0, x1 = X(0.06), X(2.94)
        room = self.free((x0 + x1) / 2)
        behind = atlas.uv(*atlas.BEHIND[int(k * 97) % 4])
        plate = (*SOLID[:2], *SOLID[:2])
        slab = (0.66, 0.655, 0.64)
        rail = Z(1.03)
        if k < 0.62 and room > 2.2:
            far = 1.3
            if not self.cell(shape, a0, a1, z0, z1, behind, col):
                return False
            self.block(x0, x1, z0 - 0.13, z0 + 0.04, far, plate, slab)
            if p["bars"]:
                self.bars(x0, x1, z0 + 0.03, rail, far - 0.03, p["rail"], True)
            else:
                r = piece(0.04, 0.12, 2.96, 1.02)
                e = (r[0], r[1], r[0] + (r[2] - r[0]) * 0.42, r[3])
                self.front(x0, z0 + 0.04, x1, rail, far - 0.02, r)
                self.side(x0, z0 + 0.04, rail, 0, far - 0.02, False, e)
                self.side(x1, z0 + 0.04, rail, 0, far - 0.02, True, e)
                if rail < self.eye + 0.7:  # one can look over it: its inner faces
                    self.quad([(x1, z0 + 0.04, far - 0.07), (x0, z0 + 0.04, far - 0.07), (x0, rail, far - 0.07), (x1, rail, far - 0.07)], [(e[0], e[1]), (e[2], e[1]), (e[2], e[3]), (e[0], e[3])], (1, 1, 1), (0, 0, -1))
                    self.level(x0, x1, far - 0.07, far - 0.02, rail, True, plate, DARK)
            self.jut(x0, x1, far, z0, rail)
            return True
        d = 1.35
        low = Z(0.06) if p["bars"] else rail
        h = (x0, low, x1, Z(2.62))
        if not shape.buffer(1e-6).contains(sg.box(*h)):
            return False
        self.holed(shape, [h], uv, col)
        plain = lambda q: uv(q, self.blank)
        b = piece(0.06, 0.0, 2.94, 2.62, behind)
        self.front(x0, z0, x1, h[3], -d, b, col)
        self.recess((x0, z0, x1, h[3]), d, plain, col, floor=(plate, slab))
        if p["bars"]:
            self.bars(x0, x1, low - 0.03, rail, -0.03, p["rail"])
        return True

    def jut(self, x0, x1, out, z0, z1):
        """Remembers what the camera could bump into."""
        if z1 > self.eye - 1.3 and z0 < self.eye + 1.3:
            self.juts.append(sg.Polygon([self.at(np.array(c, float))[:2] for c in ((x0, 0, -0.2), (x1, 0, -0.2), (x1, 0, out), (x0, 0, out))]))


def gutter(bag, a, b, out, col, eye):
    """Half a pipe along the edge of a roof, from a to b (its upper edge, m), on the side of out."""
    a, b, out = np.asarray(a, float), np.asarray(b, float), np.append(np.asarray(out, float), 0.0)
    w, h = 0.13, 0.085
    path = [(0.0, -0.01), (0.012, -h * 0.75), (w * 0.5, -h), (w - 0.012, -h * 0.75), (w, 0.0)]
    rows = [(p[0] * out + (0, 0, p[1])) for p in path]
    plate = [[SOLID[:2]] * 4]
    for i in range(1, 4) if a[2] > eye - 0.5 else (3,):
        A, B, C, D = a + rows[i], b + rows[i], b + rows[i + 1], a + rows[i + 1]
        n = np.cross(B - A, D - A)
        q = (A, B, C, D) if n @ (out * (path[i][0] + path[i + 1][0] - w) + (0, 0, path[i][1] + path[i + 1][1] + 0.06)) > 0 else (B, A, D, C)
        bag.quads("atlas", *[[v] for v in q], plate, col)


def pipe(bag, top, foot, out, col):
    """A downpipe: from the gutter back to the wall and down to the ground. top: below the gutter; foot: at the wall on the ground;
    out: away from the wall."""
    top, foot, out = np.asarray(top, float), np.asarray(foot, float), np.append(np.asarray(out, float), 0.0)
    stand = foot + out * 0.075
    knee = np.array([stand[0], stand[1], top[2] - 0.38 - 0.5 * np.hypot(*(top - stand)[:2])])
    if knee[2] < stand[2] + 1.0:
        return
    path = [top, top - (0, 0, 0.12), knee, stand - (0, 0, 0.1)]
    along = np.array([out[1], -out[0], 0.0])
    R, plate = 0.045, [[SOLID[:2]] * 4]
    ring = [out * np.cos(t) * R + along * np.sin(t) * R for t in np.radians((-100, -33, 33, 100))]
    way = [out * np.cos(t) + along * np.sin(t) for t in np.radians((-100, -33, 33, 100))]
    for p, q in zip(path, path[1:]):
        for i in range(3):
            A, B, C, D = p + ring[i], p + ring[i + 1], q + ring[i + 1], q + ring[i]
            m = [way[i], way[i + 1], way[i + 1], way[i]]
            if np.cross(B - A, D - A) @ (way[i] + way[i + 1]) < 0:
                A, B, C, D, m = B, A, D, C, [m[1], m[0], m[3], m[2]]
            tri = np.array([[A, B, C], [A, C, D]])
            bag.add("atlas", tri, [[SOLID[:2]] * 3], col, 1.0, np.array([[m[0], m[1], m[2]], [m[0], m[2], m[3]]]))
