"""Paints the house atlas: 12 x 12 cells of windows, doors, shops, timber frames, offices, signs, the start banner.

A cell shows one window bay of one floor: about 3.0 m wide and 2.85 m high. The alpha channel says what a pixel is:
  255  wall: takes the colour of the house     128  frames, doors, signs: keep their own colour     ~16  glass: reflects

While a cell is painted, it is also given its depth: windows lie in their reveals, sills and shutters stand out, bricks have
joints. That becomes the relief of the atlas (atlas-relief.png): which way each place faces and how rough it is.

It is also written down where in a cell such things are (atlas.json). On houses near the road, depth.py cuts them out of the
wall and puts them where they belong: a window into its recess, a shutter in front of the wall, an awning over the pavement.
"""
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

from common import HERE, PLACE
from textures import facing

N, CELL, SS = 12, 170, 3  # cells per side, pixels per cell, supersampling
SIZE = 2048
FONT = os.path.join(HERE, "../../unity/Assets/Slipline/Resources/Slipline/Fonts/Montserrat-Bold.ttf")
WALL, OWN, GLASS = 255, 128, 16
C = CELL * SS
M = C / 3.0  # pixels per metre across

DEPTH = {WALL: 0.006, OWN: -0.05, GLASS: -0.075}  # m: bricks in front of the mortar, frames and panes behind the wall
ROUGH = {WALL: 0.90, OWN: 0.50, GLASS: 0.05, 44: 0.05, 60: 0.05}  # plaster, paint, panes (also in front of curtains and goods)

rng = random.Random(7)
npr = np.random.default_rng(7)
bumps = np.random.default_rng(8)  # chance that only the relief needs


def noise(w, h, cell, seed):
    r = np.random.default_rng(seed)
    a = r.random((max(2, h // cell + 2), max(2, w // cell + 2)))
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((w + 2 * cell, h + 2 * cell), Image.BICUBIC)
    return np.asarray(im)[cell : cell + h, cell : cell + w].astype(float) / 255 - 0.5


class Cell:
    """A picture of one bay. Coordinates in metres: x 0..3 from the left, y 0..2.85 from the floor up."""

    def __init__(self, base=(226, 224, 220), kind=WALL, grain=7, blotch=6):
        n = (noise(C, C, 3, rng.randrange(1 << 30)) * grain + noise(C, C, 40 * SS, rng.randrange(1 << 30)) * blotch)[..., None]
        rgb = np.clip(np.array(base, float) + n, 0, 255).astype(np.uint8)
        self.im = Image.fromarray(np.dstack([rgb, np.full((C, C), kind, np.uint8)]), "RGBA")
        self.d = ImageDraw.Draw(self.im)
        # plaster: its grain, and the soft waves of the trowel
        self.z = Image.fromarray(((bumps.standard_normal((C, C)) * 0.0014 + noise(C, C, 14, bumps.integers(1 << 30)) * 0.0045) * min(grain, 14) / 7).astype(np.float32), "F")
        self.dz = ImageDraw.Draw(self.z)
        self.out = None      # how far whatever is painted next stands out (m); None: what is usual for its kind
        self.flat = False    # signs: no relief at all
        self.parts = []      # what does not lie in the plane of the wall: see part()
        self.rough = dict(ROUGH)

    def part(self, kind, x0, y0, x1, y1, **more):
        """Something that stands in or out of the wall, for depth.py."""
        self.parts.append(dict(kind=kind, box=[round(float(v), 4) for v in (x0, y0, x1, y1)], **more))

    def deep(self, kind):
        return DEPTH.get(kind, -0.075) if self.out is None else self.out

    def lift(self, x0, y0, x1, y1, z):
        """Moves an area without painting it."""
        (a, b), (c, d) = self.px(x0, y1), self.px(x1, y0)
        self.dz.rectangle((a, b, c, d), fill=z)

    def px(self, x, y):
        return x * M, C - y * C / 2.85

    def rect(self, x0, y0, x1, y1, col, kind=OWN, outline=None):
        (a, b), (c, d) = self.px(x0, y1), self.px(x1, y0)
        self.d.rectangle((a, b, c, d), fill=(*col, kind), outline=(*outline, kind) if outline else None)
        self.dz.rectangle((a, b, c, d), fill=self.deep(kind))

    def poly(self, pts, col, kind=OWN):
        self.d.polygon([self.px(*p) for p in pts], fill=(*col, kind))
        self.dz.polygon([self.px(*p) for p in pts], fill=self.deep(kind))

    def line(self, x0, y0, x1, y1, w, col, kind=OWN):
        self.d.line([self.px(x0, y0), self.px(x1, y1)], fill=(*col, kind), width=max(1, round(w * M)))
        self.dz.line([self.px(x0, y0), self.px(x1, y1)], fill=self.deep(kind), width=max(1, round(w * M)))

    def shade(self, x0, y0, x1, y1, amount, blur=0.03):
        """Darkens (or lightens, amount > 1) an area with soft edges, keeping what it is made of."""
        m = Image.new("L", (C, C), 0)
        (a, b), (c, d) = self.px(x0, y1), self.px(x1, y0)
        ImageDraw.Draw(m).rectangle((a, b, c, d), fill=255)
        m = np.asarray(m.filter(ImageFilter.GaussianBlur(blur * M))).astype(float)[..., None] / 255
        a = np.asarray(self.im).astype(float)
        a[..., :3] = np.clip(a[..., :3] * (1 + (amount - 1) * m), 0, 255)
        self.im = Image.fromarray(a.astype(np.uint8), "RGBA")
        self.d = ImageDraw.Draw(self.im)

    def glass(self, x0, y0, x1, y1, curtain=0.0, dark=1.0, warm=False):
        """A pane: dark room behind, brighter sky towards the top, maybe curtains."""
        (a, b), (c, d) = self.px(x0, y1), self.px(x1, y0)
        w, h = max(1, int(c - a)), max(1, int(d - b))
        t = np.linspace(0, 1, h)[:, None]
        col = np.stack([58 - 26 * t, 70 - 30 * t, 84 - 34 * t], -1) * dark
        g = np.repeat(col, w, 1) + noise(w, h, 30 * SS, rng.randrange(1 << 30))[..., None] * 16
        if warm:
            g = g * 0.6 + np.array([150, 112, 62]) * 0.4 * (0.6 + 0.4 * t[..., None])
        if curtain > 0:  # folds from the top
            k = int(h * min(1, curtain))
            x = np.arange(w) / M
            fold = 0.86 + 0.09 * np.sin(x * 46 + rng.random() * 6) + 0.05 * np.sin(x * 103)
            g[:k] = np.array([176, 176, 170]) * fold[None, :, None] * (0.7 + 0.2 * t[:k, None, :][:, 0, :][:, None])
        rgba = np.dstack([np.clip(g, 0, 255), np.full((h, w), GLASS if curtain < 0.95 else 44, float)]).astype(np.uint8)
        self.im.paste(Image.fromarray(rgba, "RGBA"), (int(a), int(b)))
        # no pane hangs quite straight, and none is quite even: each mirrors something else
        lean, wave = bumps.normal(0, 0.014, 2), bumps.random(3) * 6.28
        xx, yy = np.arange(w)[None] / M, np.arange(h)[:, None] / M
        pane = self.deep(GLASS) + lean[0] * (xx - w / 2 / M) + lean[1] * (yy - h / 2 / M) + 0.0007 * np.sin(xx * 7 + wave[0]) * np.sin(yy * 5 + wave[1])
        self.z.paste(Image.fromarray(pane.astype(np.float32), "F"), (int(a), int(b)))

    def text(self, s, x, y, size, col, kind=OWN):
        f = ImageFont.truetype(FONT, int(size * M))
        self.d.text(self.px(x, y), s, font=f, fill=(*col, kind), anchor="mm")

    def window(self, cx, y0, w, h, leaves=2, frame=(238, 238, 234), shutter=None, closed=0.0, surround=None, sill=True, bars=0, curtain=None, warm=False):
        """A window in its reveal. shutter: roller box colour; closed: how far the roller shutter is down (0..1)."""
        x0, x1, y1 = cx - w / 2, cx + w / 2, y0 + h
        self.part("window", x0, y0, x1, y1, sill=sill, surround=bool(surround))
        if surround:
            self.out = 0.02
            self.rect(x0 - 0.13, y0 - 0.06, x1 + 0.13, y1 + 0.15, surround, OWN)
            self.shade(x0 - 0.13, y0 - 0.06, x1 + 0.13, y0 + 0.02, 0.86, 0.02)
        self.shade(x0 - 0.05, y0 - 0.02, x1 + 0.05, y1 + 0.07, 0.8, 0.035)
        self.out = -0.10
        self.rect(x0, y0, x1, y1, (88, 88, 88), OWN)
        self.out = -0.06
        self.rect(x0 + 0.02, y0, x1 - 0.02, y1 - 0.05, frame, OWN)
        f = 0.065
        lw = (w - 0.04) / leaves
        cur = curtain if curtain is not None else rng.choice([0, 0, 0.18, 0.3, 1.0, 0.0, 0.35])
        for i in range(leaves):
            a, b = x0 + 0.02 + i * lw + f, x0 + 0.02 + (i + 1) * lw - f
            self.out = -0.08
            self.glass(a, y0 + f, b, y1 - 0.05 - f, cur, warm=warm)
            self.out = -0.065
            for k in range(bars):
                yy = y0 + f + (h - 0.05 - 2 * f) * (k + 1) / (bars + 1)
                self.line(a, yy, b, yy, 0.028, frame)
        self.shade(x0 + 0.02, y1 - 0.2, x1 - 0.02, y1 - 0.05, 0.66, 0.05)  # shadow of the lintel
        self.shade(x0 + 0.02, y0, x0 + 0.09, y1, 0.8, 0.03)
        if shutter and closed > 0.02:
            yb = y1 - 0.03 - (h - 0.05) * closed
            self.out = -0.04
            self.rect(x0 + 0.03, yb, x1 - 0.03, y1 - 0.02, shutter)
            yy = yb
            self.out = -0.046
            while yy < y1 - 0.02:
                self.line(x0 + 0.03, yy, x1 - 0.03, yy, 0.012, tuple(int(v * 0.72) for v in shutter))
                yy += 0.055
        if sill:
            self.out = 0.045
            self.rect(x0 - 0.08, y0 - 0.055, x1 + 0.08, y0, (196, 196, 192), OWN)
            self.shade(x0 - 0.06, y0 - 0.16, x1 + 0.06, y0 - 0.055, 0.82, 0.03)
            for _ in range(3):  # rain streaks below the ends
                xx = rng.choice([x0 - 0.05, x1 + 0.05]) + rng.uniform(-0.05, 0.05)
                self.shade(xx - 0.012, y0 - rng.uniform(0.3, 0.7), xx + 0.012, y0 - 0.06, 0.95, 0.02)
        self.out = None

    def leaf_shutters(self, cx, y0, w, h, col):
        """Wooden shutters folded open beside a window."""
        sw = 0.42 * w if w > 1.1 else 0.5 * w
        for s in (-1, 1):
            a = cx + s * (w / 2 + 0.04)
            b = a + s * sw
            l, r = min(a, b), max(a, b)
            self.part("shutter", l, y0, r, y0 + h - 0.03)
            self.shade(l - 0.02, y0 - 0.05, r + 0.05, y0 + h, 0.8, 0.03)
            self.out = 0.035
            self.rect(l, y0, r, y0 + h - 0.03, col)
            for (p, q) in ((y0 + 0.07, y0 + h * 0.46), (y0 + h * 0.53, y0 + h - 0.1)):
                self.out = 0.020
                self.rect(l + 0.06, p, r - 0.06, q, tuple(int(v * 0.8) for v in col))
                yy, self.out = p + 0.03, 0.032
                while yy < q:
                    self.line(l + 0.06, yy, r - 0.06, yy, 0.014, tuple(min(255, int(v * 1.12)) for v in col))
                    yy += 0.05
        self.out = None


FRAMES = [(240, 240, 237), (240, 240, 237), (236, 234, 226), (104, 76, 52), (74, 78, 84)]
ROLL = [(214, 212, 204), (228, 228, 224), (168, 160, 146), (150, 152, 156)]
WOOD = [(58, 84, 62), (96, 62, 40), (110, 40, 36), (62, 80, 104), (120, 104, 82), (72, 74, 72)]


def modern(i, ground):
    c = Cell()
    fr, ro = FRAMES[i % 5] if i % 3 else FRAMES[0], ROLL[i % 4]
    y0 = 0.95 if not ground else 0.9
    k = i % 12
    if k in (0, 1, 2, 3):
        c.window(1.5, y0, (1.25, 1.4, 1.55, 1.1)[k], 1.38, 2, fr, ro, (0.0, 0.25, 0.12, 0.55)[k])
    elif k == 4:
        c.window(1.5, y0, 1.95, 1.38, 3, fr, ro, 0.15)
    elif k == 5:  # french window with a railing
        c.window(1.5, 0.12 if not ground else 0.05, 1.5, 2.2, 2, fr, ro, 0.1, sill=False)
        c.out = 0.06
        if not ground:
            c.part("railing", 0.74, 0.1, 2.26, 1.05)
            for x in np.arange(0.78, 2.24, 0.11):
                c.line(x, 0.1, x, 1.02, 0.02, (70, 72, 76))
            c.line(0.74, 1.03, 2.26, 1.03, 0.045, (70, 72, 76))
            c.line(0.74, 0.14, 2.26, 0.14, 0.03, (70, 72, 76))
    elif k == 6:
        c.window(1.5, 1.35, 0.62, 0.95, 1, fr, None, 0, curtain=1.0)  # bathroom
    elif k == 7:
        c.window(0.95, y0, 0.95, 1.38, 1, fr, ro, 0.2)
        c.window(2.05, y0, 0.95, 1.38, 1, fr, ro, 0.35)
    elif k == 8:
        c.window(1.5, y0, 1.35, 1.38, 2, fr, ro, 0.98)  # shutter down
    elif k == 9:
        c.window(1.5, y0, 1.7, 1.38, 2, fr, ro, 0.0, warm=False, curtain=0.2)
        c.out = 0.07
        if ground:  # flower box
            c.rect(0.72, y0 - 0.02, 2.28, y0 + 0.14, (92, 62, 44))
        for _ in range(46 if ground else 0):
            x, y = rng.uniform(0.74, 2.26), y0 + rng.uniform(0.1, 0.32)
            r = rng.uniform(0.025, 0.055)
            c.rect(x - r, y - r, x + r, y + r, rng.choice([(54, 92, 40), (70, 110, 48), (196, 46, 58), (206, 70, 96)]))
    return c


def old(i):
    c = Cell(blotch=11)
    w = (0.95, 1.05, 0.9, 1.0)[i % 4]
    sur = [(176, 128, 104), (190, 182, 168), None, (204, 200, 190)][i % 4]  # sandstone, plaster, none
    if i % 12 in (5, 11):
        c.window(0.85, 0.85, 0.82, 1.42, 2, FRAMES[0], None, 0, sur, bars=2)
        c.window(2.15, 0.85, 0.82, 1.42, 2, FRAMES[0], None, 0, sur, bars=2)
    else:
        c.window(1.5, 0.85, w, 1.45, 2, FRAMES[0], None, 0, sur, bars=2)
        if i % 12 not in (3, 7):
            c.leaf_shutters(1.5, 0.85, w + (0.26 if sur else 0), 1.45, WOOD[(i // 1) % len(WOOD)])
    return c


def timber(i):
    beam = [(66, 44, 32), (82, 52, 36), (52, 40, 34), (110, 44, 34)][i % 4]
    c = Cell(blotch=9)

    def b(x0, y0, x1, y1, w=0.17):
        c.out = 0.0
        c.line(x0 + 0.02, y0 - 0.02, x1 + 0.02, y1 - 0.02, w + 0.03, (150, 146, 138), WALL)
        c.out = 0.014
        c.line(x0, y0, x1, y1, w, beam)
        c.out = None

    b(-0.2, 0.09, 3.2, 0.09, 0.2)
    b(-0.2, 2.76, 3.2, 2.76, 0.2)
    k = i % 6
    if k in (0, 1, 2, 4):
        b(0.0, 0, 0.0, 2.85, 0.2)
        b(3.0, 0, 3.0, 2.85, 0.2)
        b(0.92, 0.1, 0.92, 2.75)
        b(2.08, 0.1, 2.08, 2.75)
        b(0.0, 0.95, 3.0, 0.95, 0.15)
        c.window(1.5, 1.05, 0.96, 1.25, 2, FRAMES[0], None, 0, None, sill=False, bars=1)
        b(0.92, 2.36, 2.08, 2.36, 0.14)
        if k == 0:
            b(0.08, 0.15, 0.86, 0.9, 0.13), b(2.92, 0.15, 2.14, 0.9, 0.13), b(0.08, 1.02, 0.86, 2.7, 0.13), b(2.92, 1.02, 2.14, 2.7, 0.13)
        elif k == 1:
            b(0.1, 0.15, 0.86, 2.7, 0.14), b(2.9, 0.15, 2.14, 2.7, 0.14), b(1.0, 0.16, 2.0, 0.9, 0.11), b(2.0, 0.16, 1.0, 0.9, 0.11)
        elif k == 2:
            b(0.46, 0.1, 0.46, 0.95, 0.13), b(2.54, 0.1, 2.54, 0.95, 0.13), b(0.05, 1.8, 0.92, 1.8, 0.13), b(2.08, 1.8, 2.95, 1.8, 0.13)
            c.leaf_shutters(1.5, 1.05, 0.96, 1.25, WOOD[(i // 6) % 3])
        else:
            b(0.08, 2.7, 0.86, 1.05, 0.13), b(2.92, 2.7, 2.14, 1.05, 0.13)
    elif k == 3:  # cross
        b(0.0, 0, 0.0, 2.85, 0.2), b(3.0, 0, 3.0, 2.85, 0.2), b(1.5, 0.1, 1.5, 2.75)
        b(0.1, 0.18, 1.42, 2.66, 0.14), b(1.42, 0.18, 0.1, 2.66, 0.14), b(1.58, 0.18, 2.9, 2.66, 0.14), b(2.9, 0.18, 1.58, 2.66, 0.14)
    else:
        b(0.0, 0, 0.0, 2.85, 0.2), b(3.0, 0, 3.0, 2.85, 0.2), b(1.0, 0.1, 1.0, 2.75), b(2.0, 0.1, 2.0, 2.75), b(0, 1.4, 3, 1.4, 0.15)
        b(0.08, 1.46, 0.94, 2.7, 0.13), b(2.92, 1.46, 2.06, 2.7, 0.13)
    return c


def attic(i):
    k = i % 12
    if k == 0:
        c = Cell(); c.window(1.5, 0.75, 1.0, 1.2, 2, FRAMES[0], ROLL[0], 0.1)
    elif k == 1:
        c = Cell(); c.window(1.0, 0.75, 0.8, 1.15, 1, FRAMES[0], ROLL[1], 0.3); c.window(2.0, 0.75, 0.8, 1.15, 1, FRAMES[0], ROLL[1], 0.0)
    elif k == 2:
        c = Cell(); c.window(1.5, 0.9, 0.6, 0.8, 1, FRAMES[3])
    elif k == 3:
        c = Cell(blotch=11); c.window(1.5, 0.7, 0.85, 1.2, 2, FRAMES[0], None, 0, (190, 182, 168), bars=1); c.leaf_shutters(1.5, 0.7, 1.1, 1.2, WOOD[1])
    elif k in (4, 5, 6):  # plain wall, a little weathered
        c = Cell(blotch=(5, 9, 14)[k - 4])
        for _ in range((0, 2, 5)[k - 4]):
            x = rng.uniform(0.2, 2.8); c.shade(x, rng.uniform(0.6, 1.8), x + rng.uniform(0.02, 0.08), 2.9, 0.965, 0.05)
    elif k == 7:  # plinth: rough render
        c = Cell((188, 186, 182), WALL, 26, 10)
    elif k == 8:  # brick
        c = Cell((206, 196, 188), WALL, 8, 8)
        for r in range(38):
            for q in range(-1, 13):
                x = (q + (0.5 if r % 2 else 0)) * 0.25; v = rng.uniform(0.82, 1.05)
                c.rect(x + 0.006, r * 0.075 + 0.006, x + 0.244, r * 0.075 + 0.069, tuple(int(min(255, a * v)) for a in (224, 190, 174)), WALL)
    elif k == 9:  # rough stone
        c = Cell((170, 164, 154), WALL, 12, 14)
        y, c.out = 0, 0.022
        while y < 2.85:
            h = rng.uniform(0.2, 0.36); x = -rng.random() * 0.4
            while x < 3:
                w = rng.uniform(0.3, 0.75); v = rng.uniform(0.86, 1.1)
                c.rect(x + 0.012, y + 0.012, x + w - 0.012, y + h - 0.012, tuple(int(min(255, a * v)) for a in (214, 204, 190)), WALL)
                x += w
            y += h
        c.im = c.im.filter(ImageFilter.GaussianBlur(1.2)); c.d = ImageDraw.Draw(c.im)
        c.z = Image.fromarray(gaussian_filter(np.asarray(c.z), 3), "F"); c.dz = ImageDraw.Draw(c.z)
    elif k == 10:  # wooden boards
        c = Cell((206, 196, 184), WALL, 8, 6)
        for q in range(20):
            v = rng.uniform(0.88, 1.06); c.rect(q * 0.15 + 0.006, 0, q * 0.15 + 0.144, 2.85, tuple(int(min(255, a * v)) for a in (212, 200, 186)), WALL)
    else:  # slate or tile hanging
        c = Cell((176, 178, 182), WALL, 8, 6)
        for r in range(24):
            for q in range(-1, 16):
                x = (q + (0.5 if r % 2 else 0)) * 0.2; v = rng.uniform(0.82, 1.08)
                c.rect(x + 0.004, r * 0.12 + 0.01, x + 0.196, r * 0.12 + 0.12, tuple(int(min(255, a * v)) for a in (186, 188, 192)), WALL)
    return c


def door(i):
    k = i % 12
    c = Cell()
    if k < 6:
        col = [(236, 236, 232), (92, 58, 38), (62, 74, 66), (58, 62, 70), (120, 40, 36), (150, 118, 84)][k]
        c.shade(0.78, 0, 2.22, 2.42, 0.75, 0.05)
        side = k in (0, 3, 5)
        x0, x1 = (0.95, 2.05) if not side else (0.8, 1.8)
        if side:  # glazed side panel
            c.rect(1.8, 0.05, 2.3, 2.3, col); c.glass(1.87, 0.15, 2.23, 2.22, 0.0)
        c.rect(x0, 0.05, x1, 2.3, tuple(int(v * 0.8) for v in col)); c.rect(x0 + 0.06, 0.05, x1 - 0.06, 2.24, col)
        c.part("door", x0, 0.05, 2.3 if side else x1, 2.3)
        c.part("step", 0.7, 0, 2.35, 0.07)
        c.part("canopy", 0.72, 2.42, 2.38, 2.5)
        if k in (0, 3):
            for q in range(3): c.glass(x0 + 0.28, 0.6 + q * 0.5, x1 - 0.28, 0.92 + q * 0.5, 0.0)
        elif k in (1, 4):
            c.rect(x0 + 0.17, 0.25, x1 - 0.17, 1.0, tuple(int(v * 0.8) for v in col)); c.glass(x0 + 0.2, 1.15, x1 - 0.2, 2.05, 1.0)
        else:
            c.glass(x0 + 0.42, 0.35, x1 - 0.42, 2.0, 0.0)
        c.out = 0.0
        c.rect(x1 - 0.17, 0.95, x1 - 0.12, 1.25, (190, 190, 190))
        c.out = 0.05
        c.rect(0.7, 0, 2.35, 0.07, (150, 148, 144))
        c.rect(0.72, 2.42, 2.38, 2.5, (96, 98, 102)); c.shade(0.72, 2.1, 2.38, 2.42, 0.72, 0.06)  # canopy
        c.out = 0.012
        c.rect(0.42, 1.35, 0.62, 1.62, (228, 228, 224)); c.rect(0.45, 1.05, 0.6, 1.2, (170, 172, 176))  # number, bell
    elif k < 10:  # garage doors
        col = [(228, 228, 224), (118, 88, 62), (150, 154, 158), (92, 98, 102)][k - 6]
        c.shade(0.2, 0, 2.8, 2.3, 0.72, 0.05); c.rect(0.25, 0, 2.75, 2.2, tuple(int(v * 0.75) for v in col))
        c.part("gate", 0.25, 0, 2.75, 2.2)
        for q in range(5 if k % 2 == 0 else 24):
            if k % 2 == 0:
                y = 0.02 + q * 0.43; c.out = -0.035; c.rect(0.3, y, 2.7, y + 0.41, col); c.out = -0.041; c.line(0.3, y + 0.2, 2.7, y + 0.2, 0.012, tuple(int(v * 0.86) for v in col))
            else:
                x = 0.3 + q * 0.1; c.out = -0.035; c.rect(x + 0.005, 0.02, x + 0.095, 2.17, col)
        c.rect(1.42, 0.85, 1.58, 0.9, (60, 60, 60)); c.shade(0.3, 1.9, 2.7, 2.2, 0.7, 0.06)
    else:  # barn gate
        col = [(104, 72, 48), (70, 86, 66)][k - 10]
        c.shade(0.2, 0, 2.8, 2.7, 0.75, 0.05)
        c.part("gate", 0.25, 0, 2.75, 2.6)
        for q in range(16):
            v = rng.uniform(0.85, 1.12); x = 0.25 + q * 0.156; c.out = -0.03; c.rect(x + 0.004, 0.03, x + 0.152, 2.6, tuple(int(a * v) for a in col))
        c.out = 0.0
        for a, b in ((0.25, 1.5), (1.5, 2.75)):
            for y in (0.4, 2.2): c.line(a, y, b, y, 0.13, tuple(int(v * 0.8) for v in col))
            c.line(a + 0.05, 0.45, b - 0.05, 2.15, 0.12, tuple(int(v * 0.8) for v in col))
        c.out = -0.05
        c.line(1.5, 0.03, 1.5, 2.6, 0.03, (30, 26, 22))
    return c


SHOPS = [("BÄCKEREI", (112, 70, 36), (250, 238, 214)), ("APOTHEKE", (190, 30, 36), (250, 250, 250)), ("BLUMEN", (56, 104, 62), (248, 248, 240)),
         ("FRISEUR", (40, 42, 48), (240, 240, 240)), ("EISCAFÉ", (214, 120, 140), (255, 250, 244)), ("GASTHAUS", (66, 48, 36), (232, 206, 140)),
         ("KIOSK", (24, 82, 140), (255, 230, 80)), ("METZGEREI", (150, 32, 34), (250, 244, 236)), ("OPTIK", (30, 110, 120), (250, 250, 250)), ("BÜCHER", (62, 66, 110), (244, 240, 226))]


def shop(i):
    c = Cell()
    if i >= len(SHOPS):  # plain glazing between two shops, and an entrance
        fr = (70, 72, 76)
        c.part("glazing", 0.1, 0.05, 2.9, 2.55)
        c.rect(0.1, 0.05, 2.9, 2.55, fr)
        for a, b in (((0.2, 1.42), (1.5, 2.8)) if i % 2 else ((0.2, 0.95), (1.03, 1.97), (2.05, 2.8))): c.glass(a, 0.18, b, 2.45, 0, 1.05)
        return c
    name, col, ink = SHOPS[i]
    c.rect(0.06, 0.06, 2.94, 2.1, (74, 76, 80) if i % 2 else (216, 214, 208))
    c.rect(0.06, 0.0, 2.94, 0.32, (120, 116, 110))
    c.part("glazing", 0.06, 0.32, 2.94, 2.1)
    c.part("board", 0.06, 2.12, 2.94, 2.66)
    for a, b in ((0.16, 1.38), (1.46, 2.84)) if i % 3 else ((0.16, 1.86), (1.96, 2.84)): c.glass(a, 0.4, b, 2.02, 0, 1.15, warm=i % 2 == 0)
    for _ in range(9):  # things in the window
        x = rng.uniform(0.3, 2.7); h = rng.uniform(0.1, 0.4); c.rect(x - 0.07, 0.4, x + 0.07, 0.4 + h, tuple(rng.randrange(60, 190) for _ in range(3)), 60)
    c.out = 0.05
    c.rect(0.06, 2.12, 2.94, 2.66, col); c.shade(0.06, 2.12, 2.94, 2.2, 0.8, 0.03)
    c.text(name, 1.5, 2.39, 0.4 if len(name) < 8 else 0.36, ink)
    if i in (0, 2, 4, 7):  # striped awning
        c.part("awning", 0.06, 1.74, 2.94, 2.12)
        for q in range(12):
            x = 0.06 + q * 0.24; c.out = 0.07; c.rect(x, 1.74, x + 0.24, 2.12, col if q % 2 else (240, 238, 232))
        c.shade(0.06, 1.45, 2.94, 1.74, 0.6, 0.06)
    return c


def office(i):
    k = i % 12
    if k < 4:  # ribbon windows
        c = Cell(blotch=4)
        fr = [(92, 96, 102), (228, 228, 226), (60, 64, 70), (150, 154, 158)][k]
        c.shade(0, 0.8, 3, 2.35, 0.85, 0.04); c.rect(0, 0.88, 3, 2.3, fr)
        c.part("ribbon", 0, 0.88, 3, 2.3)
        for a in (0, 1, 2): c.glass(a + 0.04, 0.94, a + 0.96, 2.24, rng.choice([0, 0, 0.3, 0.55]))
        c.shade(0, 2.12, 3, 2.3, 0.7, 0.05)
    elif k < 8:  # curtain wall
        c = Cell((52, 60, 70), OWN)
        fr = [(70, 76, 84), (150, 156, 162), (44, 50, 58), (110, 120, 128)][k - 4]
        c.rect(0, 0, 3, 2.85, fr)
        for a in (0, 1, 2):
            c.glass(a + 0.03, 0.03, a + 0.97, 0.72, 0, 0.8); c.glass(a + 0.03, 0.78, a + 0.97, 2.82, rng.choice([0, 0, 0.2]), 1.2)
    else:  # punched windows
        c = Cell(blotch=4)
        w, fr = (1.8, 2.2, 1.1, 1.5)[k - 8], [(60, 64, 70), (230, 230, 228), (92, 96, 102), (60, 64, 70)][k - 8]
        c.window(1.5, 0.75, w, 1.7, 2 if w > 1.2 else 1, fr, None, 0, sill=False, curtain=rng.choice([0, 0, 0.3]))
    return c


def block(i):
    k = i % 12
    if k < 5:  # balcony in front of glass doors
        c = Cell()
        c.out = -0.10
        c.rect(0.08, 0.0, 2.92, 2.62, (96, 94, 92), WALL); c.shade(0.08, 0.0, 2.92, 2.62, 0.8, 0.06)
        c.window(1.05, 0.12, 1.5, 2.15, 2, FRAMES[0], None, 0, sill=False); c.window(2.3, 0.95, 0.8, 1.32, 1, FRAMES[0], None, 0, sill=False)
        c.shade(0.08, 2.0, 2.92, 2.62, 0.62, 0.12)
        rail, c.out = [(206, 206, 202), (150, 60, 50), (96, 116, 134), (196, 178, 140), (70, 74, 78)][k], 0.03
        c.parts = []
        c.part("balcony", 0.08, 0.06, 2.92, 2.62, rail=[v / 255 for v in rail], bars=k == 4)
        if k < 4:
            c.rect(0.03, 0.02, 2.97, 1.0, rail); c.rect(0.0, 0.96, 3.0, 1.03, (120, 122, 126)); c.line(1.5, 0.02, 1.5, 1.0, 0.02, tuple(int(v * 0.8) for v in rail))
        else:
            for x in np.arange(0.06, 3, 0.12): c.line(x, 0.02, x, 1.0, 0.022, rail)
            c.line(0, 1.0, 3, 1.0, 0.05, rail)
        c.rect(0, -0.02, 3, 0.1, (176, 174, 170))
    elif k < 7:  # stairwell glazing
        c = Cell(); c.rect(0.85, 0, 2.15, 2.85, (206, 208, 208))
        c.part("stairs", 0.85, 0, 2.15, 2.85)
        for y in (0.05, 1.0, 1.95):
            for x in (0.92, 1.54): c.glass(x, y, x + 0.54, y + 0.84, 0 if k == 5 else 1.0)
    elif k < 10:  # loading gates
        c = Cell((206, 208, 210), WALL, 5, 5)
        col = [(196, 198, 200), (40, 80, 130), (170, 60, 44)][k - 7]
        c.rect(0.15, 0, 2.85, 2.7, (80, 82, 86))
        c.part("gate", 0.15, 0, 2.85, 2.7)
        c.out = -0.04
        for q in range(9): c.rect(0.25, q * 0.29 + 0.01, 2.75, q * 0.29 + 0.28, col)
        c.out = None
        for x in (0.7, 1.5, 2.3): c.glass(x - 0.22, 1.5, x + 0.22, 1.72, 0)
    else:  # entrance of a large building
        c = Cell((60, 64, 70), OWN); c.rect(0, 0, 3, 2.85, (72, 76, 82))
        c.part("entrance", 0, 0, 3, 2.3)
        for a in (0.05, 0.78, 1.52, 2.25): c.glass(a, 0.05, a + 0.68, 2.2, 0, 1.1, warm=k == 10)
        c.rect(0, 2.3, 3, 2.62, (150, 152, 156))
    return c


def hall(i):
    k = i % 12
    if k < 5:  # metal cladding
        c = Cell((214, 216, 218), WALL, 4, 5)
        step = (0.25, 0.1, 0.5, 0.33, 0.2)[k]
        c.rough[WALL] = 0.55
        if k in (0, 1, 4):
            for x in np.arange(0, 3, step): c.shade(x, 0, x + step * 0.42, 2.85, 0.88, 0.01); c.lift(x, 0, x + step * 0.42, 2.85, -0.025)
        else:
            for y in np.arange(0, 2.85, step): c.line(0, y, 3, y, 0.018, (150, 152, 156), WALL)
        if k in (3, 4):
            c.rect(0, 1.5, 3, 2.3, (92, 96, 102)); [c.glass(a + 0.04, 1.56, a + 0.96, 2.24, 0) for a in (0, 1, 2)]
    elif k < 8:  # church: plaster with a tall arched window
        c = Cell(blotch=12)
        if k < 7:
            w = 0.55
            for grow, col, kind in ((0.2, (176, 134, 112), OWN), (0.06, (120, 100, 90), OWN), (0.0, (46, 54, 64), GLASS)):
                a, b = 1.5 - w - grow, 1.5 + w + grow
                c.rect(a, 0.3 - grow, b, 1.8, col, kind); (p, q), (r, s) = c.px(a, 1.8 + w + grow), c.px(b, 1.8 - w - grow); c.d.pieslice((p, q, r, s), 180, 360, fill=(*col, kind))
            for y in np.arange(0.5, 2.3, 0.22): c.line(0.95, y, 2.05, y, 0.02, (110, 104, 96), 90)
            for x in (1.32, 1.68): c.line(x, 0.3, x, 2.3, 0.02, (110, 104, 96), 90)
        else:  # louvres of the bell chamber
            c.rect(0.8, 0.3, 2.2, 2.4, (176, 134, 112)); c.rect(0.92, 0.42, 2.08, 2.3, (54, 42, 34))
            for y in np.arange(0.48, 2.25, 0.16): c.line(0.92, y, 2.08, y, 0.07, (104, 84, 66))
    elif k == 8:  # clock
        c = Cell(blotch=12); (x0, y0), (x1, y1) = c.px(0.35, 2.55), c.px(2.65, 0.3)
        c.d.ellipse((x0, y0, x1, y1), fill=(28, 34, 48, OWN), outline=(206, 170, 84, OWN), width=int(0.08 * M)); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; r = (x1 - x0) / 2
        for q in range(12):
            a = q * math.pi / 6; c.d.line((cx + math.cos(a) * r * 0.72, cy + math.sin(a) * r * 0.72, cx + math.cos(a) * r * 0.9, cy + math.sin(a) * r * 0.9), fill=(222, 186, 96, OWN), width=int(0.07 * M))
        for a, l, w in ((-2.2, 0.5, 0.08), (-0.6, 0.74, 0.06)): c.d.line((cx, cy, cx + math.cos(a) * r * l, cy + math.sin(a) * r * l), fill=(232, 198, 110, OWN), width=int(w * M))
    elif k == 9:  # greenhouse glass
        c = Cell((180, 190, 190), OWN); [c.glass(a + 0.03, b + 0.03, a + 0.97, b + 0.92, 0, 1.5) for a in (0, 1, 2) for b in (0, 0.95, 1.9)]
    elif k == 10:  # concrete panels
        c = Cell((192, 190, 186), WALL, 10, 12); c.line(0, 1.42, 3, 1.42, 0.02, (130, 128, 124), WALL); c.line(1.5, 0, 1.5, 2.85, 0.02, (130, 128, 124), WALL)
    else:  # solid colour for everything that needs no picture
        c = Cell((255, 255, 255), WALL, 0, 0)
        c.rough[WALL] = 0.65
    return c


def sign(i):
    """Signs and barriers fill the whole cell: the geometry has their shape."""
    k = i % 12
    red, white, yellow, blue = (196, 24, 32), (244, 244, 242), (250, 206, 30), (20, 80, 160)
    c = Cell(white, OWN, 0, 3)
    c.flat = True
    if k in (0, 1):  # arrow board for corners, to the left and to the right
        c.rect(0, 0, 3, 2.85, red)
        for q in range(-1, 3):
            s = 1 if k else -1; x = 1.5 + s * (q * 1.5 - 0.75); w = 0.62
            for (a, b) in ((0, 1.425), (2.85, 1.425)): c.poly([(x, a), (x + s * w, a), (x + s * (w + 0.8), b), (x + s * 0.8, b)], white)
    elif k == 2:  # barrier board, red and white stripes
        for q in range(-2, 8): c.poly([(q * 0.75, 0), (q * 0.75 + 0.375, 0), (q * 0.75 + 0.375 + 1.0, 2.85), (q * 0.75 + 1.0, 2.85)], red)
    elif k == 3:  # zone 30
        c.rect(0.05, 0.05, 2.95, 2.8, white, outline=(40, 40, 40)); (x0, y0), (x1, y1) = c.px(0.45, 2.72), c.px(2.55, 0.72); c.d.ellipse((x0, y0, x1, y1), fill=(*red, OWN)); g = 0.3 * M
        c.d.ellipse((x0 + g, y0 + g, x1 - g, y1 - g), fill=(*white, OWN)); c.text("30", 1.5, 1.72, 0.95, (20, 20, 22)); c.text("ZONE", 1.5, 0.4, 0.5, (20, 20, 22))
    elif k == 4:  # bus stop
        c.rect(0, 0, 3, 2.85, yellow); (x0, y0), (x1, y1) = c.px(0.1, 2.75), c.px(2.9, 0.1); c.d.ellipse((x0, y0, x1, y1), fill=(22, 112, 62, OWN)); g = 0.25 * M; c.d.ellipse((x0 + g, y0 + g, x1 - g, y1 - g), fill=(*yellow, OWN)); c.text("H", 1.5, 1.42, 1.7, (22, 112, 62))
    elif k == 5:  # priority road
        c.rect(0, 0, 3, 2.85, white); c.rect(0.35, 0.33, 2.65, 2.52, yellow)
    elif k == 6:  # give way
        c.rect(0, 0, 3, 2.85, red); c.poly([(0.5, 2.55), (2.5, 2.55), (1.5, 0.6)], white)
    elif k == 7:  # no entry
        c.rect(0, 0, 3, 2.85, red); c.rect(0.45, 1.15, 2.55, 1.7, white)
    elif k == 8:  # advertising pillar
        for q in range(6):
            x, y = (q % 3) * 1.0 + 0.05, (q // 3) * 1.42 + 0.05; col = tuple(rng.randrange(50, 230) for _ in range(3)); c.rect(x, y, x + 0.9, y + 1.32, col)
            c.rect(x + 0.1, y + 0.75, x + 0.8, y + 1.15, tuple(255 - v for v in col)); [c.line(x + 0.1, y + 0.15 + r * 0.14, x + 0.8, y + 0.15 + r * 0.14, 0.05, (245, 245, 240)) for r in range(4)]
    elif k == 9:  # shelter glass
        c = Cell((150, 160, 165), OWN, 0, 0); c.glass(0.05, 0.05, 2.95, 2.8, 0, 1.6)
    elif k == 10:  # start and finish: chequers
        for a in range(8):
            for b in range(8): c.rect(a * 0.375, b * 0.35625, (a + 1) * 0.375, (b + 1) * 0.35625, (20, 20, 22) if (a + b) % 2 else white)
    else:  # information board
        c.rect(0, 0, 3, 2.85, blue); c.text("P", 1.5, 1.42, 2.0, white)
    return c


def wide(i):
    """Pictures over several cells: 0-5 the banner above the start line, 6-7 the yellow sign at the entrance to the town."""
    title = PLACE.get("title", "")
    c = Cell((20, 23, 31) if i < 6 else (252, 200, 32), OWN, 0, 3)
    c.flat = True
    if i < 6:
        x = lambda v: v - 3.0 * i  # the banner is 18 of these metres long, a cell shows three
        for q in range(48):  # chequers at both ends
            a, b = divmod(q, 6)
            for left in (0.0, 15.75):
                if a < 4 and (a + b) % 2 == 0:
                    c.rect(x(left + 0.0 + b * 0.375 * 1.0), a * 0.7125, x(left + (b + 1) * 0.375), (a + 1) * 0.7125, (244, 244, 242))
        for y in (0.0, 2.7):
            c.rect(x(2.25), y, x(15.75), y + 0.15, (255, 176, 33))
        c.text("START  ·  FINISH" if title else "START", x(9), 0.72 if title else 1.42, 0.62 if title else 1.5, (255, 176, 33) if title else (246, 246, 244))
        c.text(title, x(9), 1.82, 1.42, (246, 246, 244))
    elif i < 8:
        x = lambda v: v - 3.0 * (i - 6)
        for a, b, col in ((0.0, 0.0, (28, 28, 28)), (0.09, 0.09, (252, 200, 32))):
            c.rect(x(a), b, x(6 - a), 2.85 - b, col)
        c.text(title.title(), x(3), 1.45, 1.12, (22, 22, 22))
    return c


ROWS = [lambda i: modern(i, False), lambda i: modern(i, True), old, timber, attic, door, shop, office, block, hall, sign, wide]
ROW = {n: i for i, n in enumerate("modern ground old timber attic door shop office block hall sign wide".split())}


def behind(i):
    """What one sees behind the rail of a balcony: plaster, a glass door, a window. They fill cells of other rows that are not used."""
    c = Cell()
    if i == 0:
        c.window(1.05, 0.05, 1.5, 2.2, 2, FRAMES[0], ROLL[0], 0.12, sill=False, curtain=0.0)
        c.window(2.35, 0.9, 0.85, 1.35, 1, FRAMES[0], ROLL[0], 0.3, sill=False, curtain=0.35)
    elif i == 1:
        c.window(1.5, 0.05, 2.4, 2.2, 3, FRAMES[4], None, 0, sill=False, curtain=0.18)
    elif i == 2:
        c.window(0.8, 0.05, 0.9, 2.2, 1, FRAMES[0], ROLL[1], 0.0, sill=False, curtain=1.0)
        c.window(2.05, 0.9, 1.3, 1.35, 2, FRAMES[0], ROLL[1], 0.1, sill=False, curtain=0.0)
    else:
        c.window(1.5, 0.05, 1.7, 2.2, 2, FRAMES[3], ROLL[2], 0.45, sill=False, curtain=0.0)
    return c


BEHIND = [("modern", 10), ("modern", 11), ("ground", 10), ("ground", 11)]


def uv(row, col):
    """Texture rectangle of a cell (u0, v0, u1, v1), v up, slightly inside its edges."""
    r = ROW[row] if isinstance(row, str) else row
    e = 1.6 / SIZE
    return col % N * CELL / SIZE + e, 1 - (r + 1) * CELL / SIZE + e, (col % N + 1) * CELL / SIZE - e, 1 - r * CELL / SIZE - e


def span(row, a, b):
    """Texture rectangle over the cells a to b of a row."""
    return (*uv(row, a)[:2], *uv(row, b)[2:])


def relief(c):
    """What a cell looks like to the light: red, green: its normal, to the right and up; blue: how rough it is."""
    kind = np.asarray(c.im)[..., 3]
    rough = np.interp(np.arange(256), sorted(c.rough), [c.rough[k] for k in sorted(c.rough)])[kind]
    z = np.asarray(c.z, float) * (0 if c.flat else 1)
    e = np.pad(z, 1, mode="edge")
    right, up = (e[1:-1, 2:] - e[1:-1, :-2]) * M / 2, (e[:-2, 1:-1] - e[2:, 1:-1]) * C / 2.85 / 2
    small = lambda a: np.clip(a, -1.3, 1.3).reshape(CELL, SS, CELL, SS).mean((1, 3))
    return facing(small(right), small(up), small(rough))


def paint(path):
    out, shape = Image.new("RGBA", (SIZE, SIZE), (200, 200, 200, 255)), Image.new("RGB", (SIZE, SIZE), (128, 128, 166))
    parts = {}
    for name, q, make in [(name, q, ROWS[r]) for name, r in ROW.items() for q in range(N)] + [(*at, lambda q, i=i: behind(i)) for i, at in enumerate(BEHIND)]:
        # colour and alpha separately: together, colours would be rounded away where alpha is low
        cell, r = make(q), ROW[name]
        small = Image.merge("RGBA", [b.resize((CELL, CELL), Image.BOX) for b in cell.im.split()])
        out.paste(small, (q * CELL, r * CELL))
        shape.paste(Image.fromarray(relief(cell)), (q * CELL, r * CELL))
        parts["%s %d" % (name, q)] = cell.parts
    out.save(path, optimize=True)
    shape.save(path.replace(".png", "-relief.png"), optimize=True)
    json.dump({k: v for k, v in parts.items() if v}, open(path.replace(".png", ".json"), "w"), indent=0)
    print("atlas", os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    paint(sys.argv[1])
