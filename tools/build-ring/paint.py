"""What fans have painted on the track, and the lines on it that are not at its edges.

    paint.py sheet       draws work/sheets/paint.png: three hands' alphabets, small drawings, pieces of lines
    paint.py find        looks for paint in the aerial photo: work/ink.npz
    paint.py             writes work/paint.npz: triangles that lie on those of the road (after shine.py, whose light they take over)

In the aerial photo a pixel is 20 cm wide: it shows where paint is, how large each writing is, which way it runs, its colour and
how much of it is left, but it can seldom be read. So places, sizes and colours are real, the words and drawings are ours.
"""
import multiprocessing
import os
import sys

import numba
import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, median_filter, percentile_filter, uniform_filter

from lap import ORIGIN, PIECE, lap
from survey import WORK, photo

W, H, SS = 2048, 1024, 4
CELL = (80, 112)          # a letter's place on the sheet
UNIT = (13.0, 14.0)       # pixels of a grid step of the letters below: they are 4 steps wide and 6 high
SOFT = 1.5                # how soft the edges are on the sheet (pixels): the shader makes them sharp again at any size
DRAWING = 176
LIFT = 2                  # how far above the road the paint lies (steps of 5 mm)

# Letters as strokes on a grid of 4 x 6: points "xy", strokes apart by |, those that begin with ~ are round.
LETTERS = {
    "A": "00 26 40|12 32", "B": "00 06|~06 26 46 43 23 03|~03 23 43 40 20 00", "C": "~45 46 26 06 03 00 20 40 41", "D": "00 06|~06 26 46 43 40 20 00",
    "E": "46 06 00 40|03 33", "F": "46 06 00|03 33", "G": "~45 46 26 06 03 00 20 40 42|42 22", "H": "00 06|40 46|03 43", "I": "20 26", "J": "~46 43 40 20 00 01",
    "K": "00 06|46 03 40", "L": "06 00 40", "M": "00 06 23 46 40", "N": "00 06 40 46", "O": "~26 46 43 40 20 00 03 06 26", "P": "00 06|~06 26 46 43 23 03",
    "Q": "~26 46 43 40 20 00 03 06 26|22 40", "R": "00 06|~06 26 46 43 23 03|23 40", "S": "~45 46 26 06 03 23 43 40 20 00 01", "T": "06 46|26 20",
    "U": "~06 03 00 20 40 43 46", "V": "06 20 46", "W": "06 10 24 30 46", "X": "00 46|06 40", "Y": "06 23 46|23 20", "Z": "06 46 00 40",
    "Ä": "00 26 40|12 32|07 07|47 47", "Ö": "~26 46 43 40 20 00 03 06 26|17 17|37 37", "Ü": "~06 03 00 20 40 43 46|17 17|37 37",
    "0": "~26 46 43 40 20 00 03 06 26", "1": "14 26 20", "2": "~05 06 26 46 43 00|00 40", "3": "~05 06 26 46 43 23|~23 43 40 20 00 01", "4": "30 36 02 42",
    "5": "46 06 03|~03 23 43 40 20 00 01", "6": "~46 26 06 03 00 20 40 43 23 03", "7": "06 46 10", "8": "~26 46 43 23 03 06 26|~23 43 40 20 00 03 23",
    "9": "~43 23 03 06 26 46 43 40 20 00", "!": "26 22|20 20", "?": "~05 06 26 46 43 23 22|20 20", "+": "21 25|03 43", "-": "03 43", "#": "10 16|30 36|02 42|04 44", "<": "20 04 06 16 25 36 46 44 20"}
ORDER = list(LETTERS)
NARROW = {"I": 1.6, "1": 2.6, "!": 1.6, "-": 3.4, "+": 4.2, "M": 4.6, "W": 4.8}  # how much room they take (steps), others 4
HANDS = ((15.0, False), (10.5, True), (7.0, True))  # how wide the stroke is (pixels), and whether curves are round: a roller, a brush, a can
DRAWINGS = ["heart", "heart2", "smiley", "arrow", "star", "crown", "bolt", "oval", "flame", "flag", "car", "wheel", "mug", "eyes", "sun", "chevrons", "cross", "spiral", "clover", "anchor", "moustache", "target"]
TOP = len(HANDS) * 2 * CELL[1]            # where the drawings begin
STRIPE = (11 * 176, TOP, 11 * 176 + 100, TOP + 32)      # white all along, soft at the upper and the lower edge
BLOCK = (11 * 176, TOP + 48, 11 * 176 + 64, TOP + 112)  # a square

WORDS = """TOM ANNA LUKAS MAX KEVIN JULIA UWE KLAUS BERND HEINZ OLLI STEFFI MARIE BEN PAUL JAN LISA TIM SVEN DIRK INGO RALF FRITZ HANNES PIT MICHI ANDI JENS GABI NINA
LEO MIA EMMA FINN JONAS NICO SARAH TINA HEIKE RUDI WILLI THEO LARS NILS OLE SIMON FLO BASTI MANNI GÜNTER JÖRG PETRA SUSI DANNY MARC STEF ROB LUC PIET JOOST SØREN EVA ALEX CHRIS SAM JACK
VOLLGAS GRIP GEIL RING DRIFT QUER LOVE BIER GRILL PUSH FASTER SCHNELLER LINKS RACING TEAM CREW FANS MOIN SERVUS PROST DANKE HALLO AUA UPS WOW HIER PARTY HOME MAMA PAPA OMA OPA HEXE BÄR WOLF
EIFEL KÖLN BONN MAYEN TRIER AACHEN NL DK UK BE SWEDEN NORGE POLSKA SUISSE ITALIA TIROL RHEIN MOSEL AHR SLIPLINE NOS HP PS RPM 24H 2016 2017 2018 2019 2021 2022 2023 2024 2025 2026 007 42 13 88 99 66 17 71 5 8 11
GO GOGOGO SENDIT FLATOUT NOLIMIT NOBRAKES LASTLAP HAPPY40 HAPPY50 MARRYME ONEMORELAP CAMP12 BLOCKA WIRSINDHIER IMMERQUER ABFLUG NICHTBREMSEN GASGEBEN BREMSENISTDOOF HALLOMAMA NURMUT WILLKOMMEN BISMORGEN
BENZIN GUMMI TURBO KURVE SOMMER REGEN NEBEL KAFFEE WURST SENF KETCHUP CURRY POMMES CHIPS KUCHEN ZELT NACHT STERNE FEUER""".replace("Ø", "O").split()
PAINTS = np.array([(0.90, 0.90, 0.88), (0.90, 0.74, 0.22), (0.72, 0.20, 0.16), (0.90, 0.46, 0.16), (0.20, 0.38, 0.66), (0.42, 0.66, 0.80), (0.24, 0.56, 0.30), (0.84, 0.42, 0.58)])  # white first


# ------------------------------------------------------------------------------------ the sheet


def rounded(p, times=3):
    """Cuts the corners of a stroke, but not its ends."""
    closed = np.allclose(p[0], p[-1])
    for _ in range(times):
        a, b = p[:-1], p[1:]
        q = np.stack([a * 0.75 + b * 0.25, a * 0.25 + b * 0.75], 1).reshape(-1, 2)
        p = np.r_[q, q[:1]] if closed else np.r_[p[:1], q[1:-1], p[-1:]]
    return p


def stroke(d, p, wide, flat):
    """Draws a stroke with a roller (flat ends) or a brush (round ones)."""
    p = np.asarray(p, float)
    if len(p) == 2 and np.allclose(p[0], p[1]):
        r = wide * 0.62
        (d.rectangle if flat else d.ellipse)([*(p[0] - r), *(p[0] + r)], fill=255)
        return
    for a, b in zip(p[:-1], p[1:]):
        t = b - a
        l = np.linalg.norm(t)
        if l < 1e-6:
            continue
        n = np.array([-t[1], t[0]]) / l * wide / 2
        d.polygon([tuple(a + n), tuple(b + n), tuple(b - n), tuple(a - n)], fill=255)
    for k, q in enumerate(p):
        if flat and k in (0, len(p) - 1):
            continue
        d.ellipse([*(q - wide / 2), *(q + wide / 2)], fill=255)


def letter(rng, text, wide, soft):
    """One letter as somebody paints it on a road at night: no line quite straight, no corner where it belongs."""
    im = Image.new("L", (CELL[0] * SS, CELL[1] * SS))
    d = ImageDraw.Draw(im)
    bend = rng.normal(0, 0.11, (5, 8, 2))
    for s in text.split("|"):
        curve = s.startswith("~")
        q = np.array([(int(c[0]), int(c[1])) for c in s.lstrip("~").split()], float)
        q = q + np.array([bend[int(x), int(y)] for x, y in q])
        if "7" in text and "17 17" in text or "07 07" in text:  # room for the dots of an umlaut
            q[:, 1] *= 0.83
        if curve and soft:
            q = rounded(q)
        elif curve:
            q = rounded(q, 1)
        p = np.c_[CELL[0] / 2 + (q[:, 0] - 2) * UNIT[0], CELL[1] - 9 - q[:, 1] * UNIT[1]] * SS
        stroke(d, p, wide * SS * rng.uniform(0.92, 1.08), not soft)
    return np.asarray(im, np.float32) / 255


def drawing(name, rng):
    """A small drawing in the square from -1 to 1 (y up)."""
    n = DRAWING * SS
    im = Image.new("L", (n, n))
    d = ImageDraw.Draw(im)
    px = lambda q: (np.asarray(q, float) * (1, -1) * 0.90 + 1) * n / 2
    line = lambda q, w=0.13, curve=False: stroke(d, px(rounded(np.asarray(q, float)) if curve else q), w * n / 2, False)
    fill = lambda q, v=255: d.polygon([tuple(c) for c in px(q)], fill=v)
    ring = lambda x, y, r, w=0.13, a=0.0, b=2 * np.pi, k=1.0: line([(x + r * np.cos(t) * k, y + r * np.sin(t)) for t in np.linspace(a, b, 60)], w)
    disc = lambda x, y, r, v=255, k=1.0: fill([(x + r * np.cos(t) * k, y + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 48)], v)
    t = np.linspace(0, 2 * np.pi, 90)
    heart = np.c_[0.95 * np.sin(t) ** 3, 0.80 * np.cos(t) - 0.32 * np.cos(2 * t) - 0.13 * np.cos(3 * t) - 0.06 * np.cos(4 * t) + 0.08]
    if name == "heart":
        line(heart * 0.92, 0.13)
    elif name == "heart2":
        fill(heart)
    elif name == "smiley":
        ring(0, 0, 0.9, 0.12), disc(-0.33, 0.28, 0.13), disc(0.33, 0.28, 0.13), ring(0, -0.02, 0.52, 0.12, np.pi * 1.12, np.pi * 1.88)
    elif name == "arrow":
        fill([(0, 1), (0.8, 0.15), (0.33, 0.15), (0.33, -1), (-0.33, -1), (-0.33, 0.15), (-0.8, 0.15)])
    elif name == "star":
        a = np.pi / 2 + np.arange(6) * 4 * np.pi / 5
        line(np.c_[np.cos(a), np.sin(a)] * 0.95, 0.12)
    elif name == "crown":
        line([(-0.85, -0.6), (-0.95, 0.5), (-0.42, -0.02), (0, 0.8), (0.42, -0.02), (0.95, 0.5), (0.85, -0.6), (-0.85, -0.6)], 0.14)
    elif name == "bolt":
        fill([(0.25, 1), (-0.6, -0.1), (-0.05, -0.1), (-0.3, -1), (0.6, 0.22), (0.05, 0.22)])
    elif name == "oval":
        ring(0, 0, 0.62, 0.10, k=1.5)
    elif name == "flame":
        line([(0, -0.95), (-0.7, -0.6), (-0.6, 0.0), (-0.25, 0.35), (-0.1, 1.0), (0.25, 0.45), (0.35, 0.1), (0.62, 0.35), (0.7, -0.4), (0.45, -0.85), (0, -0.95)], 0.13, True), line([(0, -0.7), (-0.25, -0.4), (0, 0.05), (0.25, -0.4), (0, -0.7)], 0.10, True)
    elif name == "flag":
        line([(-0.85, -1), (-0.85, 0.95)], 0.10)
        for i in range(5):
            for j in range(4):
                if (i + j) % 2 == 0:
                    x, y = -0.78 + i * 0.34, 0.9 - j * 0.30
                    fill([(x, y), (x + 0.34, y), (x + 0.34, y - 0.30), (x, y - 0.30)])
        line([(-0.8, 0.9), (0.93, 0.9), (0.93, -0.3), (-0.8, -0.3)], 0.05)
    elif name == "car":
        line([(-0.95, -0.35), (-0.92, 0.0), (-0.55, 0.08), (-0.25, 0.48), (0.38, 0.48), (0.62, 0.10), (0.93, 0.02), (0.95, -0.35), (-0.95, -0.35)], 0.11), disc(-0.55, -0.38, 0.23), disc(0.55, -0.38, 0.23), disc(-0.55, -0.38, 0.09, 0), disc(0.55, -0.38, 0.09, 0), line([(0.08, 0.45), (0.08, 0.06)], 0.08)
    elif name == "wheel":
        ring(0, 0, 0.88, 0.22), disc(0, 0, 0.18)
        for a in np.arange(5) * 2 * np.pi / 5 + 0.3:
            line([(0, 0), (0.75 * np.cos(a), 0.75 * np.sin(a))], 0.13)
    elif name == "mug":
        line([(-0.6, 0.55), (-0.55, -0.9), (0.35, -0.9), (0.4, 0.55)], 0.13), line([(0.42, 0.3), (0.9, 0.25), (0.88, -0.45), (0.38, -0.5)], 0.12, True)
        disc(-0.45, 0.68, 0.24), disc(-0.1, 0.78, 0.27), disc(0.28, 0.68, 0.24)
    elif name == "eyes":
        ring(-0.45, 0, 0.62, 0.11, k=0.62), ring(0.45, 0, 0.62, 0.11, k=0.62), disc(-0.33, -0.12, 0.19), disc(0.57, -0.12, 0.19)
    elif name == "sun":
        ring(0, 0, 0.45, 0.12)
        for a in np.arange(9) * 2 * np.pi / 9:
            line([(0.62 * np.cos(a), 0.62 * np.sin(a)), (0.95 * np.cos(a), 0.95 * np.sin(a))], 0.11)
    elif name == "chevrons":
        for y in (-0.75, -0.15, 0.45):
            line([(-0.7, y - 0.15), (0, y + 0.42), (0.7, y - 0.15)], 0.17)
    elif name == "cross":
        line([(-0.8, -0.8), (0.8, 0.8)], 0.2), line([(-0.8, 0.8), (0.8, -0.8)], 0.2)
    elif name == "spiral":
        a = np.linspace(0, 6.2 * np.pi, 160)
        line(np.c_[np.cos(a), np.sin(a)] * (0.05 + 0.88 * a / a[-1])[:, None], 0.11)
    elif name == "clover":
        for a in np.arange(4) * np.pi / 2 + np.pi / 4:
            disc(0.42 * np.cos(a), 0.42 * np.sin(a) + 0.12, 0.36)
        line([(0, 0), (0.05, -0.5), (0.3, -0.95)], 0.12, True)
    elif name == "anchor":
        line([(0, 0.6), (0, -0.85)], 0.14), ring(0, 0.76, 0.17, 0.10), line([(-0.4, 0.38), (0.4, 0.38)], 0.13), ring(0, -0.05, 0.80, 0.14, np.pi * 1.08, np.pi * 1.92)
    elif name == "moustache":
        for s in (-1, 1):
            fill(rounded(np.array([(0, 0.02), (s * 0.12, 0.26), (s * 0.42, 0.30), (s * 0.70, 0.02), (s * 0.99, 0.24), (s * 0.90, -0.16), (s * 0.55, -0.36), (s * 0.20, -0.24), (0, -0.10)])))
    elif name == "target":
        ring(0, 0, 0.85, 0.12), ring(0, 0, 0.48, 0.12), disc(0, 0, 0.16)
    return np.asarray(im, np.float32) / 255


def sheet():
    a = np.zeros((H * SS, W * SS), np.float32)

    def put(x, y, q):
        a[y * SS : y * SS + q.shape[0], x * SS : x * SS + q.shape[1]] = q

    rng = np.random.default_rng(5)
    for h, (wide, soft) in enumerate(HANDS):
        for i, c in enumerate(ORDER):
            put(CELL[0] * (i % 25), CELL[1] * (2 * h + i // 25), letter(rng, LETTERS[c], wide, soft))
    for i, name in enumerate(DRAWINGS):
        put(DRAWING * (i % 11), TOP + DRAWING * (i // 11), drawing(name, rng))
    for r in (STRIPE, BLOCK):
        q = np.zeros(((r[3] - r[1]) * SS, (r[2] - r[0]) * SS), np.float32)
        q[4 * SS : -4 * SS, (0 if r is STRIPE else 4 * SS) : (None if r is STRIPE else -4 * SS)] = 1
        put(r[0], r[1], q)
    a = gaussian_filter(a, SOFT * SS, truncate=3).reshape(H, SS, W, SS).mean((1, 3))
    out = np.full((H, W, 4), 255, np.uint8)
    out[..., 3] = np.round(a * 255)
    os.makedirs(WORK + "/sheets", exist_ok=True)
    Image.fromarray(out, "RGBA").save(WORK + "/sheets/paint.png")
    print("sheet of paint: %d letters by %d hands, %d drawings, %.0f %% of it used" % (len(ORDER), len(HANDS), len(DRAWINGS), 100 * (a > 0.5).mean()))


def place(kind, which, hand=0):
    """Where something lies on the sheet: u0, v0 (its lower left), u1, v1."""
    if kind == "letter":
        i = ORDER.index(which)
        x, y = CELL[0] * (i % 25), CELL[1] * (2 * hand + i // 25)
        r = x, y, x + CELL[0], y + CELL[1]
    elif kind == "drawing":
        i = DRAWINGS.index(which)
        x, y = DRAWING * (i % 11), TOP + DRAWING * (i // 11)
        r = x, y, x + DRAWING, y + DRAWING
    elif kind == "stripe":
        x = (STRIPE[0] + STRIPE[2]) / 2
        r = x - 8, STRIPE[1], x + 8, STRIPE[3]
    else:
        r = BLOCK
    return r[0] / W, 1 - r[3] / H, r[2] / W, 1 - r[1] / H


# ------------------------------------------------------------------------------------ paint in the photo

FINE = 0.2  # m
U = np.arange(6.9, -7.0, -FINE)


def _roll(span):
    L = lap()
    s = (np.arange(*span) + 0.5) * FINE
    S, V = np.meshgrid(s, U)
    q = L.place(S.ravel() % L.n, V.ravel()) + ORIGIN
    return np.nan_to_num(photo(q[:, 0], q[:, 1])).reshape(len(U), len(s), 3).clip(0, 255).astype(np.uint8)


def find():
    """How much paint there is at every place of the road (0 … 1), and its colour."""
    L = lap()
    n = int(L.n / FINE)
    cuts = np.linspace(0, n, 41).astype(int)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        c = np.concatenate(pool.map(_roll, list(zip(cuts[:-1], cuts[1:])), chunksize=1), 1).astype(np.float32)
    s = (np.arange(n) + 0.5) * FINE
    half = L.pick(L.half, s)
    road = np.abs(U)[:, None] < half - 0.42
    v = c.mean(-1)
    # the road without paint: what most of the same strip of it looks like, a few metres around
    five = n // 5 * 5
    base = np.stack([np.repeat(median_filter(np.median(c[:, :five, k].reshape(len(U), -1, 5), 2), (3, 15)), 5, 1) for k in range(3)], -1)
    base = np.pad(base, ((0, 0), (0, n - five), (0, 0)), mode="edge")
    # sunlit asphalt around: in the shade of trees a spot of sun is no paint
    q = np.where(road, v, 0)[:, :five].reshape(len(U), -1, 5).mean(2)[:, : five // 25 * 5].reshape(len(U), -1, 5).mean(2)  # 5 m
    lit = np.repeat(percentile_filter(np.percentile(q, 80, axis=0), 60, size=41, mode="wrap"), 25)
    lit = np.pad(lit, (0, n - len(lit)), mode="edge")
    d = c - base
    e = d.mean(-1)
    colourful = np.abs(d - e[..., None]).max(-1)
    even = uniform_filter(np.abs(base.mean(-1) - uniform_filter(base.mean(-1), (9, 41))), (5, 15)) < 7  # no edge of a shadow close by
    sunny = (base.mean(-1) > lit * 0.80) & (base.mean(-1) > 76)
    for a, b in L.bridges:
        sunny[:, (s > a - 3) & (s < b + 3)] = False
    ink = road & sunny & even & ((e > 10) | ((colourful > 9) & (e > -6)))
    ink &= uniform_filter(ink.astype(np.float32), 5) > 0.13  # single pixels are noise
    amount = np.where(ink, np.clip(np.maximum(e, colourful) / 70, 0, 1), 0)
    # where many have painted, old paint lies below the new: only a haze is left of it
    crowd = uniform_filter(np.repeat(ink.astype(np.float32).sum(0)[None] / np.maximum(road.sum(0), 1), 1, 0), (1, 251)) > 0.03
    haze = road & sunny & even & crowd & ~ink & ((e > 4) | ((colourful > 6) & (e > -4)))
    haze &= uniform_filter(haze.astype(np.float32), 5) > 0.3
    np.savez_compressed(WORK + "/ink.npz", haze=haze, ink=ink, amount=np.round(amount * 255).astype(np.uint8), colour=np.clip(d, -100, 100).astype(np.int8), even=sunny & even & road)
    per = ink[:, : n // 500 * 500].sum(0).reshape(-1, 500).sum(1) * FINE**2
    print("paint on %.0f m2 of the road, %.1f %% of what can be judged; most of it at %s" % (ink.sum() * FINE**2, 100 * ink.sum() / (sunny & even & road).sum(), " ".join("%d (%d)" % (k * 100, per[k]) for k in sorted(np.argsort(-per)[:24]))))


# ------------------------------------------------------------------------------------ which writing stands where

# sizes of writings: along the road, across it (pixels of the photo, 0.2 m)
SIZES = np.array([(5, 15), (6, 22), (8, 25), (8, 34), (11, 30), (11, 40), (15, 38), (20, 5), (30, 6), (40, 7), (60, 8), (25, 8), (8, 8), (12, 12), (16, 16), (22, 22), (12, 18), (18, 12)])
EMPTY, OLD = 0.14, 0.20  # share of a rectangle that must be paint for it to be a writing; or the haze of old paint
LEAST = 7.5       # so many pixels more than that it has to hold
FAR = 200         # so far into the shade of trees the same goes on as just before it (pixels)


@numba.njit(cache=True)
def _cover(v, sizes, least):
    """Lays rectangles over the paint, always the one next that holds most of it: from row, from column, size."""
    h, n = v.shape
    out = []
    S = np.zeros((h + 1, n + 1))
    while True:
        for i in range(h):
            row = 0.0
            for j in range(n):
                row += v[i, j]
                S[i + 1, j + 1] = S[i, j + 1] + row
        best, at = least, (-1, -1, -1)
        for k in range(len(sizes)):
            a, b = sizes[k, 1], sizes[k, 0]
            for i in range(h - a + 1):
                for j in range(n - b + 1):
                    x = S[i + a, j + b] - S[i, j + b] - S[i + a, j] + S[i, j]
                    if x > best:
                        best, at = x, (i, j, k)
        if at[0] < 0:
            return out
        out.append(at)
        i, j, k = at
        for y in range(max(i - 1, 0), min(i + sizes[k, 1] + 1, h)):
            for x in range(max(j - 1, 0), min(j + sizes[k, 0] + 1, n)):
                v[y, x] = -0.7


def _cover_part(job):
    ink, haze, amount, colour, first = job
    out = []
    v = ink.astype(np.float64) - EMPTY
    for old in (False, True):
        if old:
            v = np.where(v < -0.5, v, (haze | ink) - OLD)
        for i, j, k in _cover(v, SIZES, LEAST):
            a, b = SIZES[k, 1], SIZES[k, 0]
            m = (ink | haze if old else ink)[i : i + a, j : j + b]
            d = colour[i : i + a, j : j + b][m].astype(float)
            w = np.maximum(amount[i : i + a, j : j + b][m], 12.0)
            out.append((first + j + b / 2, i + a / 2, b, a, m.mean(), 0.0 if old else w.mean() / 255, *(d * w[:, None]).sum(0) / w.sum()))
    return out


def writings(L):
    """All writings: metre and place across the road of their middle, how long along the road and across it (m), how much paint is left, colour."""
    Z = np.load(WORK + "/ink.npz")
    ink, haze, amount, colour, even = Z["ink"], Z["haze"], Z["amount"], Z["colour"], Z["even"]
    n = ink.shape[1]
    # in the shade nothing can be seen: there it goes on as at its edge, mirrored
    road = np.abs(U)[:, None] < L.pick(L.half, (np.arange(n) + 0.5) * FINE) - 0.42
    known = even.sum(0) > 0.6 * road.sum(0)
    k = np.arange(n)
    before = np.maximum.accumulate(np.where(known, k, -1))
    after = np.minimum.accumulate(np.where(known, k, 2 * n)[::-1])[::-1]
    edge = np.where(k - before <= after - k, before, after)
    from_ = np.clip(2 * edge - k, 0, n - 1)
    use = ~known & (np.abs(edge - k) < FAR) & known[from_]
    for v in (ink, haze, amount, colour):
        v[:, use] = v[:, from_[use]]
        v[:, ~known & ~use] = 0
    quiet = np.convolve(ink.sum(0), np.ones(9), "same") == 0
    cuts, first = [0], 0
    for c in np.arange(700, n, 700):  # cut where nothing is
        q = np.flatnonzero(quiet[c - 300 : c + 300])
        cuts.append(c - 300 + (q[np.argmin(np.abs(q - 300))] if len(q) else 300))
    cuts.append(n)
    jobs = [(ink[:, a:b], haze[:, a:b], amount[:, a:b], colour[:, a:b], a) for a, b in zip(cuts[:-1], cuts[1:])]
    _cover_part(jobs[0])  # compiled once, before the others start
    with multiprocessing.get_context("fork").Pool(4) as pool:
        o = np.array([r for part in pool.map(_cover_part, jobs, chunksize=2) for r in part])
    out = np.c_[o[:, 0] * FINE, U[0] + FINE / 2 - o[:, 1] * FINE, o[:, 2:4] * FINE, o[:, 4:]]
    fits = np.abs(out[:, 1]) + out[:, 3] / 2 < L.pick(L.half, out[:, 0]) - 0.15
    return out[fits], use


def colour_of(d):
    """The paint whose difference to the asphalt points the same way."""
    p = (PAINTS * 255 - 112) / np.linalg.norm(PAINTS * 255 - 112, axis=1)[:, None]
    d = d - 0.55 * max(d.min(), 0)  # part of it is white dust
    fit = p @ (d / (np.linalg.norm(d) + 1e-6))
    fit[0] += 0.035
    return int(np.argmax(fit))


def width_of(c):
    return NARROW.get(c, 4.0) + 1.5


class Painter:
    """Turns writings into quads: four corners (metre, place across), texture rectangle, colour, wear."""

    def __init__(self, seed=3):
        self.rng = np.random.default_rng(seed)
        self.quads = []
        self.last = []
        self.wide = np.array([sum(width_of(c) for c in w) / 6 for w in WORDS])  # as long as it is high, if painted without stretching

    def add(self, q, uv, colour, wear):
        self.quads.append((np.asarray(q, float), uv, colour, wear))

    def word(self, ratio):
        """One that fits a place this many times as long as high, and has not just been used."""
        stretch = ratio / self.wide
        fit = np.exp(-((np.log(stretch) / 0.20) ** 2))
        fit[self.last] *= 0.02
        if fit.max() < 0.05:
            fit = np.exp(-((np.log(stretch) / 0.5) ** 2))
            fit[self.last] *= 0.02
        w = int(self.rng.choice(len(WORDS), p=fit / fit.sum()))
        self.last = (self.last + [w])[-90:]
        return WORDS[w]

    def write(self, text, s, u, x, y, long, high, colour, wear, hand):
        """x, y: which way the line runs and which way is up, as (metre, across)."""
        rng = self.rng
        room = [width_of(c) for c in text]
        step, at = long / sum(room), -sum(room) / 2
        tilt = rng.normal(0, 0.025)
        for c, r in zip(text, room):
            a = tilt + rng.normal(0, 0.035)
            grow = rng.normal(1, 0.04)
            m = np.array([(at + r / 2) * step, rng.normal(0, 0.022) * high + tilt * (at + r / 2) * step])
            at += r
            w, h = CELL[0] / UNIT[0] * step * grow, CELL[1] / UNIT[1] * high / 6 * grow
            low = 9 / UNIT[1] * high / 6 * grow + high * grow / 2  # from the middle of the letter to the lower edge of its cell
            q = np.array([(-w / 2, -low), (w / 2, -low), (w / 2, h - low), (-w / 2, h - low)])
            q = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + m
            self.add(np.array([s, u]) + q[:, :1] * x + q[:, 1:] * y, place("letter", c, hand), colour, wear)

    def draw(self, name, s, u, x, y, wide, high, colour, wear):
        a = self.rng.normal(0, 0.08)
        q = np.array([(-wide / 2, -high / 2), (wide / 2, -high / 2), (wide / 2, high / 2), (-wide / 2, high / 2)]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        self.add(np.array([s, u]) + q[:, :1] * x + q[:, 1:] * y, place("drawing", name), colour, wear)

    def writing(self, s, u, along, across, share, left, *d):
        rng = self.rng
        colour = PAINTS[colour_of(np.array(d))] * rng.uniform(0.93, 1.05)
        wear = float(np.clip(1.02 - 1.15 * left + rng.normal(0, 0.05), 0.06, 0.86)) if left > 0 else rng.uniform(0.84, 0.97)
        ahead, side = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        hand = int(rng.choice(3, p=(0.5, 0.36, 0.14) if share > 0.42 else (0.16, 0.50, 0.34)))
        if 0.6 < along / across < 1.7:
            kind = rng.random()
            x, y = (-side, ahead) if rng.random() < 0.7 else (side, -ahead)
            size = min(along, across)
            if kind < 0.62:
                self.draw(DRAWINGS[rng.choice(len(DRAWINGS), p=_LIKED)], s, u, x, y, across, along, colour, wear)
            elif kind < 0.80:  # two letters and a heart, or in one
                a, b = rng.choice(list("ABCDEFGHJKLMNPRSTVW"), 2)
                if size > 2.2 and rng.random() < 0.6:
                    self.draw("heart", s, u, x, y, across * 1.1, along * 1.1, colour, wear)
                    self.write(a + "+" + b, s, u + 0.0, x, y, across * 0.52, along * 0.26, colour, wear, 1)
                else:
                    self.write(a + "<" + b, s, u, x, y, across, along * 0.62, colour, wear, hand)
            else:  # two lines
                for k in (-1, 1):
                    self.write(self.word(across / (along * 0.42)), s + k * 0.26 * along * y[0], u, x, y, across, along * 0.40, colour, wear, hand)
        elif across > along:
            x, y = (-side, ahead) if rng.random() < 0.62 else (side, -ahead)
            self.write(self.word(across / along), s, u, x, y, across, along * 0.92, colour, wear, hand)
        else:
            x, y = (ahead, side) if rng.random() < 0.5 else (-ahead, -side)
            self.write(self.word(along / across), s, u, x, y, along, across * 0.92, colour, wear, hand)

    def line(self, L, points, wide, dash=None, wear=0.35):
        """A white line through places on the map; dash: how long a dash is, and from the beginning of one to the next (m)."""
        s, u, _ = L.find(np.array(points) + (352000, 5578000) - ORIGIN)
        s = np.unwrap(s, period=L.n)
        p = np.c_[s, u]
        c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        on = lambda t: np.array([np.interp(t, c, p[:, 0]), np.interp(t, c, p[:, 1])])
        ends = [(a, min(a + dash[0], c[-1])) for a in np.arange(0, c[-1], dash[1])] if dash else [(a, min(a + 2.0, c[-1])) for a in np.arange(0, c[-1], 2.0)]
        w = wide / 2 * 32 / 24
        for a, b in ends:
            if b - a < 0.2:
                continue
            q, r = on(a), on(b)
            n = lambda t: (lambda v: np.array([-v[1], v[0]]) / np.linalg.norm(v))(on(min(t + 0.5, c[-1])) - on(max(t - 0.5, 0)))
            self.add([q - n(a) * w, r - n(b) * w, r + n(b) * w, q + n(a) * w], place("stripe", ""), PAINTS[0] * 0.97, wear)

    def chequers(self, L, metre, size=0.45, rows=3):
        half = L.pick(L.half, metre) - 0.30
        n = int(2 * half / size)
        w = size * 64 / 56 / 2
        for i in range(n):
            for j in range(rows):
                if (i + j) % 2 == 0:
                    c = np.array([metre + (j - (rows - 1) / 2) * size, (i - (n - 1) / 2) * size])
                    self.add(c + np.array([(-w, w), (-w, -w), (w, -w), (w, w)]), place("block", ""), PAINTS[0], 0.25)


_LIKED = np.array([{"heart": 5, "heart2": 2, "smiley": 5, "arrow": 3, "star": 4, "crown": 2, "flame": 2, "flag": 2, "car": 3, "chevrons": 2}.get(n, 1) for n in DRAWINGS], float)
_LIKED /= _LIKED.sum()

# Lines read off the photo by eye: metres east and north of (352000, 5578000), width, dashes.
LINES = [
    ([(2273.0, 4605.6), (2273.5, 4609.3), (2273.9, 4613.0), (2274.3, 4616.6), (2274.7, 4620.2), (2274.9, 4624.0), (2274.9, 4630.0), (2274.9, 4637.4), (2274.7, 4641.0), (2274.2, 4646.5)], 0.15, (2.0, 3.0)),
    ([(2274.2, 4647.0), (2274.0, 4650.9), (2273.8, 4653.4), (2273.6, 4659.2), (2273.6, 4665.1)], 0.13, None),
    ([(3230.2, 1049.5), (3224.4, 1045.7), (3220.0, 1043.2), (3215.4, 1040.6), (3211.8, 1038.5), (3206.5, 1035.4), (3202.2, 1032.7), (3197.9, 1030.2), (3193.6, 1027.7), (3189.4, 1025.2), (3180.0, 1019.8), (3172.3, 1015.3), (3167.2, 1012.3), (3161.3, 1008.6), (3156.1, 1005.5)], 0.13, None),
    ([(3155.2, 1004.9), (3148.3, 1000.8), (3141.3, 996.8), (3134.3, 992.7), (3129.0, 989.6), (3123.8, 986.5), (3118.7, 983.3), (3113.6, 980.3), (3108.5, 977.3), (3103.4, 974.4)], 0.13, (2.0, 3.0)),
    ([(2167.4, 196.1), (2173.4, 203.9)], 0.18, None), ([(2371.7, 268.5), (2368.1, 269.8)], 0.10, None), ([(2316.7, 225.6), (2317.3, 229.4)], 0.10, None)]


# ------------------------------------------------------------------------------------ onto the road


def lay(L, quads):
    """The quads, cut along the triangles of the road, a little above them."""
    from ground import ASPHALT, CONCRETE, STEP

    G = np.load(WORK + "/ground.npz")
    road, own = G["ribbon"], G["ribbon_piece"]
    lit = np.load(WORK + "/light_ground.npz")["ribbon"]
    k = np.flatnonzero(np.isin(road[:, 0, 6], (ASPHALT, CONCRETE)))
    road, own, lit = road[k].astype(float), own[k], lit[k].astype(float)
    road[..., 12:19] = lit
    T = road[..., :2] * STEP
    tree = shapely.STRtree(shapely.polygons(T))
    C = np.array([q for q, *_ in quads])
    P = L.place(C[..., 0] % L.n, C[..., 1])
    flat = shapely.polygons(P)
    ok = shapely.is_valid(flat)
    flat[~ok] = shapely.buffer(flat[~ok], 0)
    a, t = tree.query(flat, predicate="intersects")
    cut = shapely.intersection(flat[a], shapely.polygons(T[t]))
    keep = (shapely.get_type_id(cut) == 3) & (shapely.area(cut) > 3e-4)
    a, t, cut = a[keep], t[keep], shapely.normalize(cut[keep])
    ring = shapely.get_exterior_ring(cut)
    n = shapely.get_num_points(ring) - 1
    at = shapely.get_coordinates(ring)
    first = np.r_[0, np.cumsum(n + 1)[:-1]]
    who = np.repeat(np.arange(len(n)), n - 2)
    i = np.arange(len(who)) - np.repeat(np.r_[0, np.cumsum(n - 2)[:-1]], n - 2)
    tri = np.stack([at[first[who]], at[first[who] + i + 1], at[first[who] + i + 2]], 1)
    a, t = a[who], t[who]
    # everything the road knows there
    A, e1, e2 = T[t, 0], T[t, 1] - T[t, 0], T[t, 2] - T[t, 0]
    d = tri - A[:, None]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    b1 = (d[..., 0] * e2[:, None, 1] - d[..., 1] * e2[:, None, 0]) / det[:, None]
    b2 = (e1[:, None, 0] * d[..., 1] - e1[:, None, 1] * d[..., 0]) / det[:, None]
    w = np.stack([1 - b1 - b2, b1, b2], -1)
    o = np.einsum("nij,njk->nik", w, road[t])
    o[..., 2] += LIFT
    # and the place on the sheet
    O, f1, f2 = P[a, 0], P[a, 1] - P[a, 0], P[a, 3] - P[a, 0]
    d = tri - O[:, None]
    det = f1[:, 0] * f2[:, 1] - f1[:, 1] * f2[:, 0]
    x = (d[..., 0] * f2[:, None, 1] - d[..., 1] * f2[:, None, 0]) / det[:, None]
    y = (f1[:, None, 0] * d[..., 1] - f1[:, None, 1] * d[..., 0]) / det[:, None]
    uv = np.array([q[1] for q in quads])[a]
    o[..., 6] = np.round(np.array([q[3] for q in quads])[a] * 127)[:, None]
    o[..., 7] = (uv[:, None, 0] + (uv[:, None, 2] - uv[:, None, 0]) * np.clip(x, 0, 1)) * 65535
    o[..., 8] = (uv[:, None, 1] + (uv[:, None, 3] - uv[:, None, 1]) * np.clip(y, 0, 1)) * 65535
    o[..., 9:12] = np.clip(np.array([q[2] for q in quads])[a] * 0.87, 0, 1)[:, None] * 255  # as white as the lines at the edges
    o = np.round(o).astype(np.int32)
    p = o[..., :2].astype(float)
    up = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    o[up < 0] = o[up < 0][:, ::-1]
    keep = np.abs(up) > 4
    return o[keep], own[t][keep]


def main():
    from things import LINE

    L = lap()
    found, more = writings(L)
    P = Painter()
    for w in found[np.argsort(found[:, 5])]:  # the freshest on top
        P.writing(*w)
    letters = len(P.quads)
    for points, wide, dash in LINES:
        P.line(L, points, wide, dash)
    P.chequers(L, LINE)
    tri, piece = lay(L, P.quads)
    np.savez_compressed(WORK + "/paint.npz", tri=tri, piece=piece)
    np.save(WORK + "/writings.npy", found)
    print("%d writings and drawings of %d letters, %.0f m of them where the photo shows only shade; with the lines %d triangles, at most %d in 64 m" % (len(found), letters, more.sum() * FINE, len(tri), np.bincount(piece).max()))


if __name__ == "__main__":
    {"sheet": sheet, "find": find}.get("".join(sys.argv[1:]), main)()
