"""Paints the sheet for what stands beside the ring: guard rails, concrete, tyres, stands, boards with the names of the sections.

    sheet.py             writes work/sheets/things.png and things-relief.png

The alpha channel is read as in the town's atlas (tools/build-town/atlas.py): 255 takes the colour of the corners, 128 keeps its
own. The relief: red, green: which way a place faces, blue: how rough it is. Everything here is made up; the boards are of our
own design and carry nobody's sign.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)) + "/../build-town")
from survey import WORK  # noqa: E402
from textures import facing  # noqa: E402

GAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../unity/Assets/Slipline/Resources/Slipline/")
W, H, SS = 2048, 1024, 2
TAKES, OWN = 255, 128
# names of the sections and where their boards stand (metre of the lap)
SECTIONS = [("Sabine-Schmitz-Kurve", 190), ("Hatzenbach", 470), ("Hocheichen", 1420), ("Quiddelbacher Höhe", 1930), ("Flugplatz", 2330), ("Schwedenkreuz", 3440), ("Aremberg", 3830),
            ("Fuchsröhre", 4380), ("Adenauer Forst", 5150), ("Metzgesfeld", 5940), ("Kallenhard", 6420), ("Wehrseifen", 7180), ("Breidscheid", 7880), ("Ex-Mühle", 8080), ("Bergwerk", 8830),
            ("Kesselchen", 9780), ("Klostertal", 11200), ("Karussell", 11860), ("Hohe Acht", 12640), ("Wippermann", 13460), ("Eschbach", 13860), ("Brünnchen", 14180), ("Pflanzgarten", 15120),
            ("Schwalbenschwanz", 16260), ("Kleines Karussell", 16860), ("Galgenkopf", 17340), ("Döttinger Höhe", 17900), ("Antoniusbuche", 19680), ("Tiergarten", 20060), ("Hohenrain", 20420)]
# places on the sheet: x0, y0, x1, y1 in pixels from the top left
RAILS = [(0, 96 * k, 512, 96 * k + 96) for k in range(4)]        # 4 m of one beam each, unrolled
CONCRETE = [(512, 128 * k, 1024, 128 * k + 128) for k in range(2)]  # 4 x 1 m
STRIPES, SEATS = (512, 256, 1024, 320), (512, 320, 1024, 448)
BANNER = (0, 448, 1024, 576)
TYRES = [(128 * k, 576, 128 * k + 128, 832) for k in range(4)]   # half way round a stack of five
TOPS = [(512 + 128 * k, 576, 640 + 128 * k, 704) for k in range(4)]
CHEQUERS, RIBS, SOLID, STEEL = (512, 704, 640, 832), (640, 704, 768, 832), (768, 704, 832, 768), (832, 704, 960, 832)
KMS = [(64 * (k % 10), 832 + 64 * (k // 10), 64 * (k % 10) + 64, 896 + 64 * (k // 10)) for k in range(20)]
ARROWS = [(640, 832, 768, 960), (768, 832, 896, 960)]            # to the left, to the right
NAMES = [(1024 + 512 * (k % 2), 68 * (k // 2), 1536 + 512 * (k % 2), 68 * (k // 2) + 68) for k in range(30)]


def uv(r, inset=0.8):
    """Texture rectangle u0, v0, u1, v1 (v up), slightly inside."""
    x0, y0, x1, y1 = r
    return (x0 + inset) / W, 1 - (y1 - inset) / H, (x1 - inset) / W, 1 - (y0 + inset) / H


class Sheet:
    def __init__(self):
        self.rgb = np.full((H * SS, W * SS, 3), 128.0, np.float32)
        self.alpha = np.full((H * SS, W * SS), OWN, np.float32)
        self.z = np.zeros((H * SS, W * SS), np.float32)       # m, outwards
        self.rough = np.full((H * SS, W * SS), 0.6, np.float32)
        self.scale = np.full((H * SS, W * SS), 128.0 * SS, np.float32)  # pixels per metre
        self.rng = np.random.default_rng(11)

    def at(self, r):
        return slice(r[1] * SS, r[3] * SS), slice(r[0] * SS, r[2] * SS)

    def noise(self, r, size, along=1.0):
        h, w = (r[3] - r[1]) * SS, (r[2] - r[0]) * SS
        n = gaussian_filter(self.rng.standard_normal((h, w)), (size * SS, size * SS * along), mode="wrap")
        return n / (n.std() + 1e-9)

    def put(self, r, rgb, alpha=OWN, rough=0.6, z=0.0, scale=128.0):
        a = self.at(r)
        self.rgb[a], self.alpha[a], self.rough[a], self.z[a], self.scale[a] = np.clip(rgb, 0, 255), alpha, rough, z, scale * SS

    def picture(self, r):
        """A drawing of the size of the place, and what puts it there."""
        im = Image.new("RGB", ((r[2] - r[0]) * SS, (r[3] - r[1]) * SS))
        return im, ImageDraw.Draw(im)


def font(name, size):
    return ImageFont.truetype(GAME + "Fonts/%s.ttf" % name, size)


def rail(s, r, k):
    """A beam of galvanised steel, 4 m long: 0.48 m from its lower to its upper edge, measured along the steel."""
    h, w = (r[3] - r[1]) * SS, (r[2] - r[0]) * SS
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    v, u = 0.48 * (1 - (v + 0.5) / h), 4.0 * (u + 0.5) / w
    c = 150 + 7 * s.noise(r, 10, 4) + 3.0 * s.noise(r, 1.2) + 3 * s.noise(r, 3, 12)
    c = c * (0.90 + 0.10 * np.clip(v / 0.2, 0, 1))                         # splashed from below
    c -= 13 * np.clip(s.noise(r, 5, 0.6) - 1.0, 0, 2) * (v < 0.24)           # dirt runs down
    if k in (1, 3):  # tyres and paint were here
        for _ in range(5):
            y, x, length = s.rng.uniform(0.06, 0.42), s.rng.uniform(0.3, 2.8), s.rng.uniform(0.4, 1.1)
            c -= s.rng.uniform(20, 46) * np.exp(-(((v - y) / 0.018) ** 2)) * np.clip(np.minimum(u - x, x + length - u) / 0.15, 0, 1) * np.clip(0.6 + 0.4 * s.noise(r, 2, 6), 0, 1.3)
    z = 0.0015 * s.noise(r, 14, 2) * (2.4 if k == 3 else 1.0)
    joint = np.clip((0.16 - u) / 0.004, 0, 1)                               # the next beam lies on top
    z = z + 0.004 * joint
    c = c - 34 * np.exp(-(((u - 0.163) / 0.006) ** 2))
    bolts = [(x, y) for x in (0.045, 0.115) for y in (0.05, 0.17, 0.31, 0.43)] + [(2.04, 0.24), (0.08, 0.24)]
    for x, y in bolts:
        d = np.hypot(u - x, v - y)
        z += 0.007 * np.clip((0.017 - d) / 0.004, 0, 1)
        c += 14 * (d < 0.013) - 40 * np.exp(-(((d - 0.019) / 0.004) ** 2))
    tone = np.array([0.985, 1.0, 1.02]) if k != 2 else np.array([1.0, 0.99, 0.965])
    s.put(r, c[..., None] * tone, TAKES, 0.46 + 0.05 * s.noise(r, 6, 3), z)


def concrete(s, r, k):
    h, w = (r[3] - r[1]) * SS, (r[2] - r[0]) * SS
    v = 1 - (np.arange(h) + 0.5)[:, None] / h
    c = 176 + 9 * s.noise(r, 16) + 5 * s.noise(r, 4) + 4 * s.noise(r, 0.7)
    c -= 20 * np.clip(s.noise(r, 9, 0.35) - 0.7, 0, 2) * np.clip(v * 1.4, 0, 1) * (0.5 + 0.9 * k)      # rain has run down
    c *= 0.86 + 0.14 * np.clip(v / 0.25, 0, 1)
    x = (np.arange(w) + 0.5) / w * 4
    c -= 40 * np.exp(-((np.minimum(x, 4 - x) / 0.012) ** 2)) + 26 * np.exp(-(((x - 2) / 0.008) ** 2))
    s.put(r, c[..., None] * np.array([1.0, 0.985, 0.95]), TAKES, 0.86, 0.0016 * s.noise(r, 1.0) + 0.002 * s.noise(r, 5) - 0.006 * np.exp(-((np.minimum(x, 4 - x) / 0.012) ** 2)))


def tyres(s, r, colour):
    h, w = (r[3] - r[1]) * SS, (r[2] - r[0]) * SS
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    f = (h - v - 0.5) / h * 5
    ring = (f % 1.0) * 2 - 1                                                # -1 .. 1 over one tyre
    round_ = np.sqrt(np.clip(1 - np.abs(ring) ** 3.2, 0.0, 1))
    c = np.asarray(colour, float) * (0.35 + 0.65 * round_[..., None])
    grooves = np.zeros_like(ring)
    for a in (-0.38, 0.0, 0.38):
        grooves += np.exp(-(((ring - a) / 0.045) ** 2))
    blocks = (np.abs(np.sin((u / w * 26 + np.floor(f) * 0.37) * np.pi)) < 0.16) & (np.abs(ring) < 0.62)
    dark = np.array([30, 30, 31.0])
    m = np.clip(0.85 * grooves + 0.55 * blocks + 1.3 * (1 - round_) - 0.3, 0, 1)[..., None]
    c = c * (1 - m) + dark * m + (5 * s.noise(r, 1.0) + 6 * s.noise(r, 9))[..., None]
    s.put(r, c, OWN, 0.82, 0.05 * round_ - 0.010 * grooves - 0.006 * blocks, 256 / 1.05)


def top(s, r, colour):
    h, w = (r[3] - r[1]) * SS, (r[2] - r[0]) * SS
    v, u = (np.mgrid[0:h, 0:w] + 0.5) / h * 2 - 1
    d = np.hypot(u, v)
    c = np.asarray(colour, float)[None, None] * np.clip(1.05 - 0.9 * np.abs(d - 0.78) ** 1.2, 0.4, 1)[..., None]
    c = np.where((d < 0.56)[..., None], 14.0, c) + (4 * s.noise(r, 1.2))[..., None]
    s.put(r, c, OWN, 0.85, 0.05 * np.sqrt(np.clip(1 - ((d - 0.78) / 0.24) ** 2, 0, 1)), 200)


def text(d, s, x, y, size, colour, face="Montserrat-Bold", width=None):
    f = font(face, size)
    if width:
        while f.getlength(s) > width:
            size -= 2
            f = font(face, size)
    d.text((x, y), s, colour, f, anchor="mm")


def paint():
    s = Sheet()
    for k, r in enumerate(RAILS):
        rail(s, r, k)
    for k, r in enumerate(CONCRETE):
        concrete(s, r, k)
    # stripes, seats, chequers, ribs, plain places
    h, w = 64 * SS, 512 * SS
    v, u = np.mgrid[0:h, 0:w]
    s.put(STRIPES, np.where((((u + v) // (64 * SS)) % 2)[..., None] == 0, np.array([206.0, 26, 30]), np.array([240.0, 240, 236])) + (3 * s.noise(STRIPES, 6))[..., None], OWN, 0.5)
    im, d = s.picture(SEATS)
    d.rectangle((0, 0, *im.size), fill=(92, 94, 96))
    for k in range(4):  # four rows, 32 seats of half a metre each
        y = k * 32 * SS
        d.rectangle((0, y + 26 * SS, im.width, y + 32 * SS), fill=(148, 146, 140))
        for q in range(32):
            x = q * 16 * SS
            c = (38, 66, 124) if (q * 7 + k * 5) % 11 else (208, 210, 212)
            d.rounded_rectangle((x + 2 * SS, y + 5 * SS, x + 14 * SS, y + 20 * SS), 3 * SS, fill=c)
            d.rectangle((x + 2 * SS, y + 19 * SS, x + 14 * SS, y + 24 * SS), fill=tuple(int(v * 0.7) for v in c))
    s.put(SEATS, np.asarray(im, np.float32), OWN, 0.6)
    im, d = s.picture(BANNER)
    d.rectangle((0, 0, *im.size), fill=(20, 23, 31))
    q = 128 * SS // 6
    for left in (0, im.width - 6 * q):
        for a in range(6):
            for b in range(6):
                d.rectangle((left + a * q, b * q, left + a * q + q, b * q + q + 2), fill=(20, 20, 22) if (a + b) % 2 else (244, 244, 242))
    for y in (0, 121):
        d.rectangle((6 * q, y * SS, im.width - 6 * q, (y + 7) * SS), fill=(255, 176, 33))
    text(d, "NORDSCHLEIFE", im.width // 2, 46 * SS, 62 * SS, (246, 246, 244))
    text(d, "START  ·  FINISH", im.width // 2, 98 * SS, 27 * SS, (255, 176, 33))
    s.put(BANNER, np.asarray(im, np.float32), OWN, 0.5)
    for r, t, c in zip(TYRES, TOPS, ((44, 44, 46), (222, 220, 212), (196, 28, 30), (34, 74, 158))):
        tyres(s, r, c)
        top(s, t, c)
    v, u = np.mgrid[0:128 * SS, 0:128 * SS] // (16 * SS)
    s.put(CHEQUERS, np.where(((u + v) % 2)[..., None] == 0, 242.0, 22.0) * np.ones(3), OWN, 0.5)
    x = np.arange(128 * SS) / (128 * SS)
    wave = np.sin(x * 2 * np.pi * 12)
    s.put(RIBS, (196 + 22 * wave + 0 * x)[None, :, None] * np.ones((128 * SS, 1, 3)), TAKES, 0.5, 0.012 * wave[None], 64)
    s.put(SOLID, 255.0 * np.ones(3), TAKES, 0.6)
    s.put(STEEL, (150 + 8 * s.noise(STEEL, 9) + 4 * s.noise(STEEL, 1.5))[..., None] * np.array([0.985, 1.0, 1.02]), TAKES, 0.48, 0.0012 * s.noise(STEEL, 8))
    for k, r in enumerate(KMS):
        im, d = s.picture(r)
        d.rectangle((0, 0, *im.size), fill=(238, 238, 234))
        d.rectangle((3 * SS, 3 * SS, im.width - 3 * SS - 1, im.height - 3 * SS - 1), outline=(24, 28, 38), width=2 * SS)
        text(d, "km", 32 * SS, 17 * SS, 14 * SS, (24, 28, 38))
        text(d, str(k + 1), 32 * SS, 39 * SS, 32 * SS, (24, 28, 38))
        s.put(r, np.asarray(im, np.float32), OWN, 0.5)
    for r, way in zip(ARROWS, (-1, 1)):
        im, d = s.picture(r)
        d.rectangle((0, 0, *im.size), fill=(196, 24, 32))
        n = 128 * SS
        for q in range(-1, 3):
            a = (0.5 + way * (q * 0.5 - 0.25)) * n
            f = lambda t: a + way * t * n
            for y in (0, n):
                d.polygon([(f(0), y), (f(0.21), y), (f(0.21 + 0.27), n // 2), (f(0.27), n // 2)], fill=(244, 244, 242))
        s.put(r, np.asarray(im, np.float32), OWN, 0.5)
    for (name, _), r in zip(SECTIONS, NAMES):
        im, d = s.picture(r)
        d.rectangle((0, 0, *im.size), fill=(20, 23, 31))
        d.rectangle((0, 0, 14 * SS, im.height), fill=(255, 176, 33))
        d.rectangle((14 * SS, 0, im.width, 3 * SS), fill=(238, 238, 234))
        d.rectangle((14 * SS, im.height - 3 * SS, im.width, im.height), fill=(238, 238, 234))
        text(d, name, im.width // 2 + 7 * SS, im.height // 2, 46 * SS, (246, 246, 244), width=470 * SS)
        s.put(r, np.asarray(im, np.float32), OWN, 0.5)
    small = lambda a: a.reshape(H, SS, W, SS, -1).mean((1, 3))
    out = np.concatenate([small(s.rgb), small(s.alpha)], -1)
    Image.fromarray(np.round(np.clip(out, 0, 255)).astype(np.uint8)).save(WORK + "/sheets/things.png", optimize=True)
    e = np.pad(s.z, 1, mode="edge")
    right, up = (e[1:-1, 2:] - e[1:-1, :-2]) * s.scale / 2, (e[:-2, 1:-1] - e[2:, 1:-1]) * s.scale / 2
    limit = lambda a: np.clip(small(a)[..., 0], -1.3, 1.3)
    f = np.asarray(facing(limit(right), limit(up), small(s.rough)[..., 0]))
    Image.fromarray(f).resize((W // 2, H // 2), Image.BOX).save(WORK + "/sheets/things-relief.png", optimize=True)
    print("things.png %d KB, relief %d KB" % tuple(os.path.getsize(WORK + "/sheets/" + n) // 1024 for n in ("things.png", "things-relief.png")))


if __name__ == "__main__":
    paint()
