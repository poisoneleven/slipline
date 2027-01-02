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
import zlib

import numpy as np
import shapely.geometry as sg
from PIL import Image

import atlas
import fronts
import props
from common import WORK
from mesh import triangulate

NEAR = 60.0  # houses further away from the lap than this keep their painted windows (m)
BELOW, ABOVE = 0.65, 0.35  # what ends further below the camera or begins further above it is not in its way (m)
PASS = 2.5  # so much room stays between the asphalt and whatever stands out of a wall at the height of the camera (m)
SOLID = atlas.uv("hall", 11)
STONE, SILL, SHEET, DARK = (0.62, 0.61, 0.59), (0.78, 0.78, 0.76), (0.40, 0.41, 0.43), (0.30, 0.32, 0.34)
ZINC = [(0.60, 0.62, 0.63), (0.60, 0.62, 0.63), (0.46, 0.30, 0.22), (0.86, 0.86, 0.84)]  # gutters: zinc, copper, painted white
RISE, TREAD = 0.17, 0.28  # of the steps to a front door (m)
MADE_UP = [("modern", 0), ("modern", 1), ("modern", 2), ("modern", 9), ("old", 3)]  # for panes no photo shows


@functools.lru_cache(1)
def parts():
    f = os.path.join(WORK, "tex/atlas.json")
    return json.load(open(f))


@functools.lru_cache(1)
def names():
    """What a cell of the atlas is called, by its texture rectangle."""
    return {atlas.uv(row, k): (row, k) for row in atlas.ROW for k in range(atlas.N)}


def chance(*what):
    """From 0 to 1, always the same for the same thing."""
    return zlib.crc32(repr(what).encode()) / 2**32


class Face:
    """One wall. Places on it are (metres to the right, height, metres out of it)."""

    def __init__(self, bag, base, u, n, eye, free, juts):
        """eye: height of the camera; free(x): metres from the wall to the asphalt; juts: a list for what could be in the camera's way."""
        self.bag, self.base, self.u, self.n, self.eye = bag, np.asarray(base, float), np.asarray(u, float), np.asarray(n, float), eye
        self.free, self.juts = free, juts

    def at(self, p):
        p = np.asarray(p, float)
        return self.base + self.u * p[..., :1] + self.n * p[..., 2:] + np.stack([0 * p[..., 1], 0 * p[..., 1], p[..., 1]], -1)

    def quad(self, corners, uv, col, facing, mat="atlas"):
        """Four corners, counter-clockwise from outside; facing: (right, up, out)."""
        P = self.at(corners)
        f = self.u * facing[0] + self.n * facing[2] + np.array([0, 0, facing[1]])
        f /= np.linalg.norm(f)
        self.bag.quads(mat, P[:1], P[1:2], P[2:3], P[3:], [uv], col, None, f)

    def front(self, x0, z0, x1, z1, out, r, col=(1, 1, 1), mat="atlas", lit=0.0):
        """Parallel to the wall; r: texture rectangle; lit: of a window pane, how bright it is behind it."""
        corners = [(x0, z0, out), (x1, z0, out), (x1, z1, out), (x0, z1, out)]
        if lit:
            self.bag.lit.append((self.at(corners), lit))
        self.quad(corners, [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], col, (0, 0, 1), mat)

    def side(self, x, z0, z1, a, b, right, r, col=(1, 1, 1), mat="atlas"):
        """Across the wall and upright, from a to b metres out, facing to the right or to the left. r: u at a, v at z0, u at b, v at z1."""
        if right:
            self.quad([(x, z0, b), (x, z0, a), (x, z1, a), (x, z1, b)], [(r[2], r[1]), (r[0], r[1]), (r[0], r[3]), (r[2], r[3])], col, (1, 0, 0), mat)
        else:
            self.quad([(x, z0, a), (x, z0, b), (x, z1, b), (x, z1, a)], [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], col, (-1, 0, 0), mat)

    def level(self, x0, x1, a, b, z, up, r, col=(1, 1, 1), mat="atlas", wide=0.0):
        """Level, from a to b metres out. r: u at x0, v at a, u at x1, v at b. wide: how much further it reaches on both sides at b."""
        if up:
            self.quad(
                [(x0 - wide, z, b), (x1 + wide, z, b), (x1, z, a), (x0, z, a)], [(r[0], r[3]), (r[2], r[3]), (r[2], r[1]), (r[0], r[1])], col, (0, 1, 0), mat
            )
        else:
            self.quad(
                [(x0, z, a), (x1, z, a), (x1 + wide, z, b), (x0 - wide, z, b)], [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], col, (0, -1, 0), mat
            )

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

    def light(self, x, z, use="room"):
        """How bright it is behind a window, from 0 (dark) to 1. Made up, like the windows: it is evening, and in every other home
        somebody is in, with light in most of its rooms. Shops are open."""
        p = self.plan
        house, storey = round(p["plain"], 6), round((z - p["z0"]) / p["fh"] - 0.3)
        wall = house, round(self.base[0]), round(self.base[1])
        many = p["kind"] not in ("house", "") or p["floors"] > 3
        home = (*wall, storey, int(x // 9)) if many else house
        room = (*wall, storey, int(x // 3.4))
        lit = {
            "room": chance("home", home) < 0.5 and chance("room", room) < 0.65,
            "shop": chance("shop", *wall) < 0.8,
            "office": chance("office", *wall, storey) < 0.35,
            "stairs": chance("stairs", house) < 0.4,
        }[use]
        return ((0.75 if use == "shop" else 0.35) + (0.25 if use == "shop" else 0.65) * chance("how", room)) if lit else 0.0

    def jut(self, x0, x1, out, z0, z1, least=0.3):
        """Something is to stand out of the wall. -> how far it may, so that the camera gets past it"""
        if z1 > self.eye - BELOW and z0 < self.eye + ABOVE:
            out = min(out, max(least, self.free((x0 + x1) / 2) - PASS))
            self.juts.append(sg.Polygon([self.at(np.array(c, float))[:2] for c in ((x0, 0, -0.2), (x1, 0, -0.2), (x1, 0, out), (x0, 0, out))]))
        return out


class Deep(Face):
    """A wall made of cells of the atlas."""

    def __init__(self, bag, base, u, n, eye, plan, blank, ground, free, juts):
        super().__init__(bag, base, u, n, eye, free, juts)
        self.plan, self.blank, self.ground = plan, blank, ground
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
            self.front(*hole, -d, r, lit=self.light(x0, hole[1], "office"))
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
            self.front(*h, -0.12, piece(0.85, 0, 2.15, 2.85), lit=self.light(h[0], z0, "stairs"))
            self.recess(h, 0.12, uv, col, top=beside[3] != rect, floor=None)
            return True
        if "entrance" in of:
            h = (a0, z0, a1, Z(2.3))
            d = 0.9
            self.holed(shape, [h], uv, col)
            self.front(*h, -d, piece(0, 0, 3, 2.3), lit=self.light(a0, z0, "stairs"))
            self.recess(h, d, lambda q: uv(q, self.blank), col, floor=(SOLID, STONE))
            self.block(a0, a1, Z(2.3), Z(2.62), self.jut(a0, a1, 1.3, Z(2.3), Z(2.62)), piece(0, 2.32, 3, 2.6))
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
            use = "office" if row == "office" else "room"
            self.front(*h, -self.back, piece(fit[0] + 0.02, fit[1], fit[2] - 0.02, fit[3] - 0.05, other), lit=self.light((h[0] + h[2]) / 2, h[1], use))
            self.recess(
                h, self.back, uv, col, floor=None if p["sill"] else (piece(x0, y0 - 0.05, x1, y0 - 0.01) if y0 > 0.1 else SOLID, col if y0 > 0.1 else STONE)
            )
            if p["sill"]:
                self.sill(h[0], h[2], h[1], self.back)
        for p in of.get("door", []) + of.get("gate", []) + of.get("glazing", []):
            x0, y0, x1, y1 = p["box"]
            h = box(p["box"])
            holes.append(h)
            kind = p["kind"]
            d = {"door": 0.12 + self.back, "gate": 0.10 + 0.6 * self.back, "glazing": 0.24 if y0 > 0.2 else 0.7}[kind]
            top = 1.70 if "awning" in of else y1
            self.front(*h, -d, piece(x0 + 0.01, y0, x1 - 0.01, top - 0.01), lit=self.light(h[0], h[1], "shop") if kind == "glazing" else 0.0)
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
            far = self.jut(x0, x1, far, y0, y1)
            self.block(x0, x1, y0 + 0.02, y1 + 0.04, far, SOLID, [SHEET, (0.72, 0.72, 0.70), (0.30, 0.24, 0.20)][int(self.plan["plain"] * 2.99)])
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
        self.quad(
            [(x0, zt, 0.1), (x1, zt, 0.1), (x1, zf, far), (x0, zf, far)], [(r[0], r[3]), (r[2], r[3]), (r[2], v), (r[0], v)], (1, 1, 1), (0, -s[1], -s[2])
        )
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
                    self.quad(
                        [(x1, z0 + 0.04, far - 0.07), (x0, z0 + 0.04, far - 0.07), (x0, rail, far - 0.07), (x1, rail, far - 0.07)],
                        [(e[0], e[1]), (e[2], e[1]), (e[2], e[3]), (e[0], e[3])],
                        (1, 1, 1),
                        (0, 0, -1),
                    )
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


class Photo(Face):
    """A wall as a street photo shows it (fronts.py), with what was marked on it by hand (openings.py).

    The photo was taken from one side: of a window in its recess it shows one side of the recess and hides as much of the
    window on the other. That hidden strip is filled with the mirror image of the opposite one, as most windows are alike on both
    sides; and the side that is to be seen is used for both."""

    def __init__(self, bag, base, u, n, eye, plan, picture, L, hi, free, juts):
        super().__init__(bag, base, u, n, eye, free, juts)
        self.plan = plan
        page, self.u0, self.v0, self.u1, self.v1, self.height = (float(v) for v in picture)
        self.L, self.hi, self.bottom = L, hi, hi - self.height
        self.col = (page / 255, 1, 1)
        self.pane = (page / 255, 0, 1)  # no green: behind glass, the shader makes the dark parts of it mirror
        self.back = 0.12 + 0.06 * plan["plain"]
        self.grain = L / ((self.u1 - self.u0) * fronts.SIDE)  # of the picture, along the wall (m)
        self.seen = self.style = None

    def uv(self, q):
        q = np.asarray(q, float)
        fx, fz = np.clip(q[..., 0] / self.L, 0, 1), np.clip((q[..., 1] - self.bottom) / self.height, 0, 1)
        return np.stack([self.u0 + (self.u1 - self.u0) * fx, self.v0 + (self.v1 - self.v0) * fz], -1)

    def piece(self, x0, z0, x1, z1):
        a, b = self.uv(np.array([[x0, z0], [x1, z1]]))
        return a[0], a[1], b[0], b[1]

    def draw(self, poly, lo, bays, storey, width, things, file):
        """poly: the wall in (metres to the right, height); bays, storey: into what pieces it is cut for the light; width: of the
        picture (m), which is pulled to the wall's; file: the picture."""
        self.file = file
        k = self.L / width
        things = [t._replace(x0=t.x0 * k, x1=t.x1 * k, left=t.left * k, right=t.right * k) for t in things]
        holes, self.open = [], []
        for t in things:
            if t.kind in ("window", "door", "gate"):
                h = self.fitted(t, poly)
                if h:
                    holes.append(h)
                    self.open.append((t, h))
        self.beside = [(t.x0, t.x1, self.bottom + t.z0, self.bottom + t.z1) for t in things if t.kind in ("shutter", "box")] + [
            (h[0], h[2], h[1], h[3]) for h in holes
        ]
        n = max(1, round(self.height / storey))
        levels = [self.bottom + self.height * k / n for k in range(n + 1)]
        for za, zb in ([(lo, self.bottom)] if lo < self.bottom - 0.01 else []) + list(zip(levels, levels[1:])):
            for b in range(bays):
                part = poly.intersection(sg.box(b * self.L / bays, za, (b + 1) * self.L / bays, zb))
                if not part.is_empty:
                    self.holed(part, [h for h in holes if h[1] < zb and h[3] > za], self.uv, self.col, "front")
        for t, h in self.open:
            self.opening(t, h)
        for t in things:
            z0, z1 = self.bottom + t.z0, min(self.bottom + t.z1, self.hi - 0.02)
            if t.kind == "shutter":
                self.block(t.x0, t.x1, z0, z1, 0.045, self.piece(t.x0, z0, t.x1, z1), self.col, mat="front")
            elif t.kind == "box":
                self.box(t, z0, z1)
            elif t.kind == "pipe":
                self.pipe(t.x0, z0, z1)

    def fitted(self, t, poly):
        """Where the hole comes: inside the wall, also where a roof cuts it off at a slant."""
        x0, x1 = max(t.x0, 0.03), min(t.x1, self.L - 0.03)
        z0, z1 = self.bottom + t.z0, min(self.bottom + t.z1, self.hi - 0.03)
        whole = z1 - z0
        while not poly.covers(sg.box(x0, z0, x1, z1)):
            z1 -= 0.05
            if z1 - z0 < 0.6 * whole:
                return None
        return x0, z0, x1, z1

    def opening(self, t, h):
        x0, z0, x1, z1 = h
        d = t.depth or {"window": self.back, "door": 0.1 + self.back, "gate": 0.3}[t.kind]
        self.window(t, h, d)
        # the sides: as the photo shows them, or like the wall right beside
        if t.left or t.right:
            e, w = 0.01 + 0.5 * self.grain, max(t.left, t.right)
            side = (min(e, 0.45 * w), max(w - e, 0.55 * w))
            side = tuple(x0 + v for v in side) if t.left > t.right else tuple(x1 - v for v in side)
            sides = side, side
            m = side[0] + (side[1] - side[0]) * np.array([0.35, 0.65])
            soffit = m[0], z1 - 0.3, m[1], z1 - 0.2
        else:
            sides = [self.next_to(x0, -1, z0, z1, d), self.next_to(x1, 1, z0, z1, d)]
            sides = [s or o for s, o in zip(sides, sides[::-1])]
            over = min(self.hi - 0.01, z1 + 0.03)
            soffit = x0, min(self.hi - 0.005, over + min(d, 0.12)), x1, over
        if None not in sides:
            for x, right, (outer, inner) in ((x0, True, sides[0]), (x1, False, sides[1])):
                a = self.piece(inner, z0, outer, z1)
                self.side(x, z0, z1, -d, 0.0, right, a, self.col, "front")
        if z1 > self.eye - 0.7:
            self.level(x0, x1, -d, 0.0, z1, False, self.piece(*soffit), self.col, "front")
        if t.kind == "window" and d > 0.09 and z0 > self.bottom + 0.35:
            self.sill(x0, x1, z0, d)
        elif z0 < self.eye + 0.7:
            if t.kind == "window":
                self.level(x0, x1, -d, 0.0, z0, True, self.piece(x0, z0 - 0.03, x1, z0 - 0.01), self.col, "front")
            else:
                self.level(x0, x1, -d, 0.0, z0, True, (*SOLID[:2], *SOLID[:2]), STONE)

    def next_to(self, x, way, z0, z1, d):
        """Where the wall can be seen beside an opening, from its edge (m) to as far away as the recess is deep."""
        a = x + way * (0.02 + 0.5 * self.grain)
        for _ in range(4):
            b = a + way * min(d, 0.12)
            hit = [o for o in self.beside if o[0] < max(a, b) and o[1] > min(a, b) and min(o[3], z1) - max(o[2], z0) > 0.3 * (z1 - z0)]
            if not hit:
                return (a, b) if 0 < min(a, b) and max(a, b) < self.L else None
            a = max(o[1] for o in hit) + 0.03 if way > 0 else min(o[0] for o in hit) - 0.03
        return None

    def columns(self, x, z0, z1):
        """The photo's colours along upright lines at the places x (m), as fine as the game has them: lines × heights × 3. The
        heights go from z0 to z1 in even steps of about 4 cm."""
        if self.seen is None:
            size = [max(2, round(k * fronts.SIDE)) for k in (self.u1 - self.u0, self.v1 - self.v0)]
            self.seen = np.asarray(Image.open(self.file).convert("RGB").resize(size, Image.BOX), np.float32) / 255
        high, wide = self.seen.shape[:2]
        z = np.linspace(z0, z1, max(8, round((z1 - z0) / 0.04)) + 1)
        at = np.clip((self.bottom + self.height - z) / self.height * high - 0.5, 0, high - 1.001)
        j, g = at.astype(int), (at % 1)[None, :, None].astype(np.float32)
        at = np.clip(np.asarray(x, float) / self.L * wide - 0.5, 0, wide - 1.001)
        i, f = at.astype(int), (at % 1)[:, None, None].astype(np.float32)
        rows = [self.seen[j + k][:, i].swapaxes(0, 1) * (1 - f) + self.seen[j + k][:, i + 1].swapaxes(0, 1) * f for k in (0, 1)]
        return rows[0] * (1 - g) + rows[1] * g

    def strips(self, t, h):
        """How the back of a recess is put together from what the photo shows of it: strips (from, to: shares of its width; the
        places in the photo at both of their ends and how much higher they are taken from it, in m). None: too little is seen."""
        x0, z0, x1, z1 = h
        w = x1 - x0
        near, far = 0.02 + 0.75 * self.grain, 0.015 + 0.5 * self.grain  # the rims are blurred with what is next to them
        rim = 0.4 * self.grain
        a = x0 + (max(t.left, near) + far if t.left else near if t.right else rim)
        b = x1 - (max(t.right, near) + far if t.right else near if t.left else rim)
        seen, one = b - a, (t.left > 0) != (t.right > 0)
        if t.kind != "window" and seen > 0.5 * w:
            return [(0, 1, a, b, 0.0)]
        if t.hidden or seen < max(0.25 * w if t.kind == "window" else 0.15 * w, 0.18):
            return None
        if not one:
            return [(0, 1, a, b, 0.0)]
        # from here on as if the camera had stood on the left: the left end of the window is hidden, the photo's left end is
        # cut by the wall's edge. Of all joints the one is taken where the least is going on, so that none can be seen
        way, start, end = (1, a, b) if t.right else (-1, b, a)
        side, best = t.left + t.right, None
        reach = 0.1
        for k in np.arange(0, min(0.2, 0.35 * seen), 0.01):
            first = start + way * k
            if seen < 0.5 * w:  # one wing, and its mirror image as the other one
                P = self.columns(np.concatenate([[first], first + way * np.arange(1, 9) * reach / 8]), z0, z1)
                cost = 2 * np.abs(np.diff(P, axis=0)).mean((1, 2)).sum()
                got = [(0, 0.5, end, first, 0.0), (0.5, 1, first, end, 0.0)]
            else:
                m = (side + near + k) / w  # the part that was hidden
                for pull in (0.8, 0.9, 1, 1.1, 1.25):
                    q = m * w * seen / (w - side - near) * pull
                    if q > 0.95 * seen:
                        continue
                    last = end - way * q
                    P = self.columns(np.concatenate([last + way * np.arange(8, -1, -1) * reach / 8, first + way * np.arange(9) * reach / 8]), z0, z1)
                    now = sum(np.abs(np.diff(p, axis=0)).mean((1, 2)).sum() for p in (P[:9], P[9:])) + 0.15 * abs(pull - 1)
                    # the photos of some walls lean a little: the strip may be moved up or down by three steps
                    step, rows = (z1 - z0) / (P.shape[1] - 1), P.shape[1]
                    jump, lift = min((np.abs(P[8, 3 + n : rows - 3 + n] - P[9, 3 : rows - 3]).mean() + 0.004 * abs(n), n) for n in range(-3, 4))
                    if pull == 0.8 or now + jump < cost:
                        cost, got = now + jump, [(0, m, end, last, lift * step), (m, 1, first, end, 0.0)]
            cost += 0.3 * k
            if best is None or cost < best:
                best, strips = cost, got
        return strips if way > 0 else [(1 - f1, 1 - f0, d, c, up) for f0, f1, c, d, up in strips[::-1]]

    def window(self, t, h, d):
        """What is at the back of a recess."""
        x0, z0, x1, z1 = h
        w, lap = x1 - x0, 0.4 * self.height / ((self.v1 - self.v0) * fronts.SIDE)
        strips, low, high = self.strips(t, h), z0, z1
        if not strips:  # one of its neighbours that looks most like it
            shape, best = math.log(w / (z1 - z0)), 0.75
            for o, g in self.open:
                got = self.strips(o, g) if o.kind == t.kind else None
                if got:
                    off = abs(math.log((g[2] - g[0]) / (g[3] - g[1])) - shape)
                    share = min(1, sum(abs(k[3] - k[2]) for k in got) / (g[2] - g[0]))
                    if off < 0.5 and off + 0.4 * (1 - share) < best:
                        best, strips, low, high = off + 0.4 * (1 - share), got, g[1], g[3]
        big = z0 < self.bottom + 0.9 and w * (z1 - z0) > 3.5  # a shop's
        lit = self.light((x0 + x1) / 2, z0, "shop" if big else "room") if t.kind == "window" else 0.0
        if not strips:
            return self.made_up(h, d, lit)
        for f0, f1, a, b, up in strips:
            self.front(x0 + f0 * w, z0, x0 + f1 * w, z1, -d, self.piece(a, low + lap + up, b, high - lap + up), self.pane, "front", lit)

    def made_up(self, h, d, lit):
        """A painted window, as on all other houses: the same kind on all of this wall, a single wing of it where it is narrow."""

        def off(h, shape):
            return abs(math.log((h[2] - h[0]) / (h[3] - h[1])) - shape)

        if self.style is None:
            best = None
            for row, k in MADE_UP:
                p = parts()["%s %d" % (row, k)][0]["box"]
                shape = math.log((p[2] - p[0]) / (p[3] - p[1]))
                cost = sum(min(off(g, shape), off(g, shape - math.log(2))) for t, g in self.open if t.kind == "window")
                if best is None or cost < best:
                    best, self.style = cost, (row, k, p, shape)
        row, k, p, shape = self.style
        right = (p[0] + p[2]) / 2 + 0.02 if off(h, shape - math.log(2)) < off(h, shape) else p[2] - 0.02
        u0, v0, u1, v1 = atlas.uv(row, k)
        X, Z = lambda x: u0 + (u1 - u0) * x / 3.0, lambda y: v0 + (v1 - v0) * y / 2.85
        self.front(*h, -d, (X(p[0] + 0.02), Z(p[1]), X(right), Z(p[3] - 0.05)), lit=lit)

    def sill(self, x0, x1, z, d, wide=0.05, high=0.05, out=0.045):
        """Made of what the photo shows right below the window."""
        a, b = max(0.0, x0 - wide), min(self.L, x1 + wide)
        self.front(a, z - high, b, z, out, self.piece(a, z - 0.055, b, z - 0.004), self.col, "front")
        if z < self.eye + 0.7:
            r = self.piece(a, z - 0.026, b, z - 0.012)
            self.quad(
                [(a, z, out), (b, z, out), (x1, z, -d), (x0, z, -d)], [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], self.col, (0, 1, 0), "front"
            )
        if z > self.eye - 0.7:
            self.level(a, b, 0, out, z - high, False, self.piece(a, z - 0.075, b, z - 0.06), self.col, "front")
        for x, right in ((a, False), (b, True)):
            k = x + (0.02 if right is False else -0.02)
            self.side(x, z - high, z, 0, out, right, self.piece(k, z - 0.05, k, z - 0.008), self.col, "front")

    def box(self, t, z0, z1):
        """Something that stands out of the wall. Its sides show the edges of its front, mirrored."""
        x0, x1, out = t.x0, t.x1, t.depth or 0.1
        if out > 0.3:
            out = self.jut(x0, x1, out, z0, z1, 0.6)
        k = min(out, (x1 - x0) / 2)
        self.front(x0, z0, x1, z1, out, self.piece(x0, z0, x1, z1), self.col, "front")
        self.side(x0, z0, z1, 0, out, False, self.piece(x0 + k, z0, x0, z1), self.col, "front")
        self.side(x1, z0, z1, 0, out, True, self.piece(x1 - k, z0, x1, z1), self.col, "front")
        if z1 < self.eye + 0.7:
            self.level(x0, x1, 0, out, z1, True, self.piece(x0, z1 - 0.07, x1, z1 - 0.02), self.col, "front")
        if z0 > self.eye - 0.7:
            self.level(x0, x1, 0, out, z0, False, self.piece(x0, z0 + 0.07, x1, z0 + 0.02), self.col, "front")

    def pipe(self, x, z0, z1):
        """A downpipe: its picture bent round a real one."""
        R, ways = 0.05, np.radians((-100, -33, 33, 100))
        ring = [(x + R * math.sin(a), 0.07 + R * math.cos(a)) for a in ways]
        r = [self.piece(x + 0.055 * math.sin(a) / math.sin(math.radians(100)), z0, x, z1) for a in ways]
        normal = [self.u * math.sin(a) + self.n * math.cos(a) for a in ways]
        for i in range(3):
            (xa, oa), (xb, ob) = ring[i], ring[i + 1]
            A, B, C, D = self.at(np.array([(xa, z0, oa), (xb, z0, ob), (xb, z1, ob), (xa, z1, oa)]))
            t = [(r[i][0], r[i][1]), (r[i + 1][0], r[i][1]), (r[i + 1][0], r[i][3]), (r[i][0], r[i][3])]
            m = [normal[i], normal[i + 1], normal[i + 1], normal[i]]
            k = [[0, 1, 2], [0, 2, 3]]
            self.bag.add("front", np.array([A, B, C, D])[k], np.array(t)[k], self.col, 1.0, np.array(m)[k])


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
