"""The trees of the forest around the ring: seven kinds, each close up and with fewer leaves for behind the first row, with the
light in their crowns and their pictures for the distance (as tools/build-town/foliage.py does it for the town).

    plants.py            writes leaf.png and trees.png for the game, work/plants.npz and work/looks/*.png to check them

A wood looks different from its edge than from within: spruces at the edge have branches down to the ground, those inside are
bare poles with a crown on top. The same with beeches. So there are both, and woods.py says which one stands where.
"""
import hashlib
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

from survey import WORK

sys.path.insert(1, sys.path[0] + "/../build-town")
import foliage  # noqa: E402
import pack  # noqa: E402
from chapters import RANGE, _index  # noqa: E402
from foliage import AIR, Shape, _linear, bright  # noqa: E402
from mesh import Bag  # noqa: E402
from props import tube  # noqa: E402

GAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../unity/Assets/Slipline/Resources/Slipline/Ring/")
SHEET = 1024
CELLS = {"broad": (0, 0, 512, 512), "spruce": (512, 0, 512, 512), "loose": (0, 512, 512, 512), "mesh": (512, 512, 256, 256),
         "chain": (768, 512, 256, 256), "fern": (512, 768, 512, 192), "plain": (512, 960, 512, 64)}  # x, y, wide, high; from the top left
KINDS = ["beech", "ash", "fir", "tall", "spruce", "mast", "bush"]
WIDTH = {"beech": 0.72, "ash": 0.50, "fir": 0.40, "tall": 0.44, "spruce": 0.32, "mast": 0.24, "bush": 0.92}  # of the crown, for a height of 1
BARK = {"beech": (0.47, 0.47, 0.44), "ash": (0.40, 0.38, 0.34), "fir": (0.35, 0.30, 0.26), "tall": (0.48, 0.47, 0.44), "spruce": (0.36, 0.31, 0.27), "mast": (0.38, 0.33, 0.29)}
GREENS = {  # colours of the leaves (they multiply the light texture)
    "beech": [(0.40, 0.54, 0.21), (0.35, 0.49, 0.20), (0.45, 0.57, 0.23)], "ash": [(0.45, 0.58, 0.25), (0.40, 0.54, 0.22), (0.50, 0.60, 0.28)],
    "fir": [(0.27, 0.41, 0.25), (0.31, 0.45, 0.30)], "tall": [(0.38, 0.52, 0.21), (0.34, 0.47, 0.19), (0.44, 0.56, 0.23)],
    "spruce": [(0.25, 0.38, 0.21), (0.29, 0.41, 0.24), (0.23, 0.35, 0.20)], "mast": [(0.26, 0.38, 0.21), (0.30, 0.41, 0.24)],
    "bush": [(0.40, 0.52, 0.23), (0.36, 0.50, 0.22), (0.47, 0.57, 0.26)]}
GROUPS = {"spruces": ["spruce", "mast", "fir", "spruce", "mast"], "beeches": ["tall", "ash", "tall", "ash", "tall"]}  # pictures of whole pieces of wood
GROUP = 0.86  # how much of a group is in its picture, in heights
SHAPE, STEP = 64, 1 / 200  # as in chapters.py
GREY = (0.72, 0.72, 0.72)
CROWN = {"beech": (0.58, 0.40), "ash": (0.57, 0.42), "tall": (0.71, 0.27)}  # its middle and half its height
CAMERA = (3.4, 4.4)  # how high the driving camera flies (m)
rnd = random.Random(5)


def cell(name, inset=1.5):
    """Texture rectangle (u0, v0, u1, v1), v up."""
    x, y, w, h = CELLS[name]
    return (x + inset) / SHEET, 1 - (y + h - inset) / SHEET, (x + w - inset) / SHEET, 1 - (y + inset) / SHEET


# ---- the picture with leaves, needles and fences

def colour(k):
    g = 0.52 + 0.48 * k + rnd.uniform(-0.08, 0.08)
    h = rnd.uniform(-0.06, 0.06)
    return (int(max(0, min(255, 214 * g * (1 + h)))), int(max(0, min(255, 226 * g))), int(max(0, min(255, 170 * g * (1 - h)))), 255)


def leaflet(d, x, y, a, l, w, col, s):
    ca, sa = math.cos(a), math.sin(a)
    pts = [(t * l, w * math.sin(math.pi * t**0.8)) for t in np.linspace(0, 1, 6)]
    pts += [(p, -q) for p, q in pts[::-1]]
    d.polygon([(x + ca * p - sa * q, y + sa * p + ca * q) for p, q in pts], fill=col)


def twigs(count, long, wide, seed, hang=0.0):
    """Leaves in clumps along many small twigs."""
    s, C = 2, 1024
    im = Image.new("RGBA", (C, C), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    clumps = []
    for i in range(46):
        r, a = 0.40 * math.sqrt((i + 0.5) / 46), i * 2.39996 + seed
        r *= 0.86 + 0.16 * math.sin(3 * a + seed) + 0.10 * math.sin(7 * a + 2 * seed)
        clumps.append((0.5 + r * math.cos(a), 0.5 + r * math.sin(a), rnd.uniform(0.045, 0.085), rnd.uniform(-0.14, 0.12)))
    for i in range(count):
        cx, cy, cr, tone = clumps[rnd.randrange(len(clumps))]
        x, y = (cx + rnd.gauss(0, cr * 0.62)) * C, (cy + rnd.gauss(0, cr * 0.62)) * C
        if (x / C - 0.5) ** 2 + (y / C - 0.5) ** 2 > 0.232:
            continue
        a = math.atan2(y / C - 0.5, x / C - 0.5) + rnd.gauss(0, 0.9)
        a += hang * math.sin(math.pi / 2 - a)
        leaflet(d, x, y, a, rnd.uniform(0.75, 1.15) * long * C, rnd.uniform(0.8, 1.2) * wide * C, colour(min(1, max(0, i / count + tone))), s)
    return im


def spruce():
    """A branch seen from above: it grows from the lower edge to the upper one, twigs to both sides, all covered with needles."""
    C = 1024
    im = Image.new("RGBA", (C, C), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    def twig(x, y, a, L, tone, thick):
        n = max(4, int(L / 13))
        for q in range(n):
            f = q / n
            a += rnd.gauss(0, 0.035)
            x1, y1 = x + math.cos(a) * L / n, y - math.sin(a) * L / n
            w = thick * (1 - 0.55 * f) * rnd.uniform(0.85, 1.15)
            for side in (-1, 1):
                for lay in (0.62, 1.05):
                    b = a + side * lay
                    d.line((x, y, x + math.cos(b) * w, y - math.sin(b) * w), fill=colour(min(1, max(0, tone + 0.30 * f + rnd.uniform(-0.1, 0.1)))), width=7)
            d.line((x, y, x1, y1), fill=colour(max(0, tone - 0.05)), width=8)
            x, y = x1, y1

    pairs = 17
    order = [(k, side) for k in range(pairs) for side in (-1, 1)]
    for lay in range(2):  # the lower ones are darker
        for k, side in order:
            f = (k + 0.35 + 0.3 * lay + rnd.uniform(-0.2, 0.2)) / pairs
            y = C * (0.985 - 0.90 * f)
            L = C * 0.47 * min(1, 0.45 + 2.6 * f) * (1 - f) ** 0.72 * rnd.uniform(0.82, 1.08) * (0.86 if lay == 0 else 1)
            a = math.pi / 2 - side * (1.12 - 0.42 * f + rnd.uniform(-0.08, 0.08))
            twig(C / 2 + rnd.uniform(-5, 5), y, a, max(L, 26), 0.10 + 0.34 * lay, 40)
            for m in range(2):  # and again smaller twigs on them
                g = rnd.uniform(0.35, 0.8)
                twig(C / 2 + math.cos(a) * L * g, y - math.sin(a) * L * g, a + side * rnd.uniform(0.35, 0.6), L * rnd.uniform(0.28, 0.42), 0.14 + 0.34 * lay, 34)
    twig(C / 2, C * 0.985, math.pi / 2, C * 0.93, 0.55, 40)
    return im


def fence(pitch, tall, thick, frame):
    """Wire: pitch and height of its openings in shares of the picture."""
    C = 1024
    im = Image.new("RGBA", (C, C), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k in range(round(1 / pitch)):
        x = (k + 0.5) * pitch * C
        d.rectangle((x - thick, 0, x + thick, C), fill=(196, 198, 200, 255))
    for k in range(round(1 / tall)):
        y = (k + 0.5) * tall * C
        d.rectangle((0, y - thick * 1.1, C, y + thick * 1.1), fill=(214, 216, 218, 255))
    for y in frame:  # steel ropes
        d.rectangle((0, y * C - 9, C, y * C + 9), fill=(150, 152, 156, 255))
    return im


def chain():
    C = 1024
    im = Image.new("RGBA", (C, C), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k in range(-16, 33):
        for sgn in (1, -1):
            x = k / 16 * C
            d.line((x, 0, x + sgn * C, C), fill=(176, 184, 178, 255), width=11)
    for y in (0.01, 0.5, 0.99):
        d.line((0, y * C, C, y * C), fill=(190, 194, 190, 255), width=16)
    return im


def fern():
    """Ferns and brambles that stand at the edge of the wood."""
    W, H = 2048, 768
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i in range(120):
        x, tall = rnd.uniform(0.05, 0.95) * W, rnd.uniform(0.45, 0.95) * H
        a = math.pi / 2 + rnd.gauss(0, 0.42)
        px, py, n = x, float(H), 26
        for q in range(n):
            f = q / n
            a += (0.028 if a > math.pi / 2 else -0.028) * (1 + 1.6 * f)
            x1, y1 = px + math.cos(a) * tall / n, py - math.sin(a) * tall / n
            w = 92 * math.sin(math.pi * min(1, f * 0.92 + 0.10)) ** 0.8 * rnd.uniform(0.85, 1.1)
            for side in (-1, 1):
                b = a + side * 1.15
                leaflet(d, px, py, -b, w, w * 0.13, colour(min(1, 0.15 + 0.8 * i / 120)), 2)
            d.line((px, py, x1, y1), fill=colour(0.35), width=5)
            px, py = x1, y1
    return im


def sheet(path):
    made = {"broad": twigs(2600, 0.042, 0.0125, 2.2), "spruce": spruce(), "loose": twigs(1700, 0.052, 0.0115, 5.1, 0.35),
            "mesh": fence(1 / 32, 1 / 12, 4.2, (0.02, 0.5, 0.98)), "chain": chain(), "fern": fern(), "plain": Image.new("RGBA", (64, 64), tuple(round(255 * g) for g in GREY) + (255,))}
    im = np.zeros((SHEET, SHEET, 4))
    for name, (x, y, w, h) in CELLS.items():
        a = np.asarray(made[name].convert("RGBa").resize((w, h), Image.LANCZOS)).astype(float)
        cover = a[..., 3:4] / 255
        rgb = a[..., :3] / np.maximum(cover, 0.05)
        solid = a[..., 3] > 200
        fill = rgb[solid].mean(0)  # see-through pixels take the colour of what is around them, so that no dark rims appear
        im[y : y + h, x : x + w, :3] = np.where(cover > 0.99, rgb, np.where(cover > 0.02, rgb * cover + fill * (1 - cover), fill))
        im[y : y + h, x : x + w, 3] = a[..., 3]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.clip(im, 0, 255).round().astype(np.uint8)).save(path, optimize=True)
    return im / 255


# ---- the trees

class Tree(Shape):
    """A tree one unit high as cards of four corners (see foliage.Shape)."""

    def __init__(self, bag):
        P, W = [], []
        for name in ("atlas", "leaf"):
            t = bag.triangles(name)
            if len(t):
                t = t.reshape(-1, 2, 3, 12)
                P.append(np.concatenate([t[:, 0], t[:, 1, 2:]], 1))
                W.append(np.full(len(t), name != "leaf"))
        q = np.concatenate(P)
        self.at, self.normal, self.uv, self.colour, self.wood = q[..., :3], q[..., 3:6], q[..., 6:8], q[..., 8:12], np.concatenate(W)


def lay(bag, corners, middle, uv, low, rng, flip=True):
    """Cards with the given corners (n, 4, 3); lit as if they were the surface of one soft body around the middle."""
    n = len(corners)
    u0, v0, u1, v1 = uv
    T = np.broadcast_to(np.array([(u0, v0), (u1, v0), (u1, v1), (u0, v1)]), (n, 4, 2)).copy()
    if flip:
        f = rng.random(n) < 0.5
        T[f] = T[f][:, [1, 0, 3, 2]]
    N = corners - middle
    N = N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9) + (0, 0, 0.25)
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    S = low
    k = [0, 1, 2, 0, 2, 3]
    t = np.concatenate([corners, N, T, np.ones((n, 4, 3)), S[..., None]], -1)[:, k].reshape(-1, 3, 12)
    bag.parts["leaf"].append(t)


def conifer(b, rng, R0, foot, rows, most, power, ragged, detail):
    """Whorls of branches that hang outwards, like tiles on a roof."""
    A = []
    for r in range(rows):
        f = r / (rows - 1)
        z = foot + (0.985 - foot) * (1 - (1 - f) ** 1.12)
        R = R0 * (1 - f) ** power * (1 + ragged * rng.uniform(-1, 0.8)) + 0.020
        if f < 0.16:
            R *= 0.72 + 1.75 * f  # the lowest branches are shorter
        m = max(3, round(most * (1 - 0.45 * f)))
        for k in range(m):
            a = (k + rng.uniform(-0.22, 0.22)) / m * 6.283 + r * 2.4
            out, side = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
            L = R * rng.uniform(0.86, 1.14)
            tip = min(1, max(0, (f - 0.62) / 0.34))  # near the top they rise
            dip = math.radians((rng.uniform(16, 34) + (22 if (r + k) % 3 == 0 else 0)) * (1 - tip) - rng.uniform(34, 52) * tip)
            way = out * math.cos(dip) - np.array([0, 0, 1.0]) * math.sin(dip)
            roll = rng.uniform(-0.25, 0.25)
            up = np.cross(way, side)
            across = side * math.cos(roll) + up * math.sin(roll)
            w = max(6.283 * R / m * 0.72, L * 0.46) * (1.12 if detail else 1.3) * (1 - 0.3 * tip)
            c = out * 0.004 + np.array([0, 0, z])
            A.append([c - across * w, c + across * w, c + across * w + way * L * 1.06, c - across * w + way * L * 1.06])
    A = np.array(A)
    r = np.hypot(A[..., 0], A[..., 1]) / (R0 * np.clip((1 - (A[..., 2] - foot) / (1 - foot)), 0.02, 1) ** power + 0.012)
    lay(b, A, np.array([0, 0, foot + (1 - foot) * 0.25]), cell("spruce"), 0.42 + 0.58 * np.clip(r, 0, 1), rng)
    # branches seen along the trunk close the view through the crown
    n, m = (3, 6) if detail else (2, 4)
    B = []
    for k in range(n):
        a = k / n * math.pi + 0.3
        s = np.array([math.cos(a), math.sin(a), 0])
        for z in np.linspace(foot + 0.02, 0.62, m - 1):
            h = (1 - foot) * 0.26
            w = R0 * 0.80 * (1 - (z + h * 0.5 - foot) / (1 - foot)) ** power
            B.append([(0, 0, z + h) - s * w, (0, 0, z + h) + s * w, (0, 0, z) + s * w, (0, 0, z) - s * w])
        w = R0 * 0.95 * (0.24 / (1 - foot)) ** power  # at the top one that points upwards
        B.append([(0, 0, 0.77) - s * w, (0, 0, 0.77) + s * w, (0, 0, 0.99) + s * w * 0.8, (0, 0, 0.99) - s * w * 0.8])
    B = np.array(B)
    lay(b, B, np.array([0, 0, foot + (1 - foot) * 0.25]) - 0.001, cell("spruce"), np.full(B.shape[:2], 0.40), rng)
    # the leader
    u0, v0, u1, v1 = cell("spruce")
    lay(b, np.array([[(-0.009, 0, 0.94), (0.009, 0, 0.94), (0.009, 0, 1.0), (-0.009, 0, 1.0)], [(0, -0.009, 0.94), (0, 0.009, 0.94), (0, 0.009, 1.0), (0, -0.009, 1.0)]]), np.array([0, 0, 0.8]), (u0 + 0.36 * (u1 - u0), v0 + 0.6 * (v1 - v0), u0 + 0.64 * (u1 - u0), v1), np.full((2, 4), 0.9), rng)


def leafy(b, rng, middle, radius, lumps, per, size, uv, detail, low=0.50):
    """A crown of several rounded lumps, each covered with cards of leaves."""
    c, r = np.array([0, 0, middle]), np.array([radius[0], radius[0], radius[1]])
    i = np.arange(lumps) + 0.5
    z = 1 - 1.72 * i / lumps
    a = i * 2.399963 + rng.uniform(0, 6.28)
    q = np.sqrt(np.maximum(0, 1 - z * z))
    ways = np.stack([np.cos(a) * q, np.sin(a) * q, z], -1)
    at, face, big, shade = [], [], [], []
    for w in ways:
        g = rng.uniform(0.36, 0.52)
        p = c + w * r * (1 - g * 0.82) * rng.uniform(0.9, 1.06)
        j = np.arange(per) + 0.5
        zz = 1 - 1.8 * j / per
        aa = j * 2.399963 + rng.uniform(0, 6.28)
        qq = np.sqrt(np.maximum(0, 1 - zz * zz))
        n = np.stack([np.cos(aa) * qq, np.sin(aa) * qq, zz], -1)
        keep = (n * w).sum(1) > -0.45
        n = n[keep]
        at.append(p + n * r * g * 0.86)
        face.append(n + rng.normal(0, 0.55, n.shape))
        big.append(rng.uniform(0.86, 1.14, len(n)) * size)
        shade.append(np.full(len(n), rng.uniform(0.9, 1.0)))
    at, face, big, shade = np.concatenate(at), np.concatenate(face), np.concatenate(big), np.concatenate(shade)
    f = face / np.linalg.norm(face, axis=1)[:, None]
    ref = np.where(np.abs(f[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    x = np.cross(ref, f)
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(f, x)
    t = rng.uniform(-3.14, 3.14, len(at))[:, None]
    x, y = x * np.cos(t) + y * np.sin(t), y * np.cos(t) - x * np.sin(t)
    h = big[:, None] / 2
    P = np.stack([at - x * h - y * h, at + x * h - y * h, at + x * h + y * h, at - x * h + y * h], 1)
    out = np.linalg.norm((P - c) / r, axis=2)
    S = (low + (1 - low) * np.clip((out - 0.45) / 0.6, 0, 1)) * (0.80 + 0.20 * np.clip((P[..., 2] - c[2]) / r[2] + 0.5, 0, 1)) * shade[:, None]
    lay(b, P, c - (0, 0, 0.05), uv, S, rng)


def model(kind, detail=True):
    b, rng = Bag(), np.random.default_rng(40 + KINDS.index(kind))
    sides = 6 if detail else 4
    if kind in ("spruce", "fir", "mast"):
        r = {"spruce": 0.0125, "fir": 0.015, "mast": 0.0115}[kind]
        tube(b, [(0, 0, -0.03), (0, 0, 0.02), (0, 0, 0.5), (0, 0, 0.96)], [r * 1.5, r, r * 0.62, r * 0.12], BARK[kind], sides, cap=False)
        if kind == "spruce":
            conifer(b, rng, 0.158, 0.045, 20 if detail else 10, 6.4 if detail else 4.4, 0.80, 0.16, detail)
        elif kind == "fir":
            conifer(b, rng, 0.200, 0.075, 16 if detail else 8, 6.4 if detail else 4.4, 0.74, 0.30, detail)
        else:
            conifer(b, rng, 0.118, 0.44, 13 if detail else 7, 5.4 if detail else 4.0, 0.62, 0.26, detail)
            for k in range(7 if detail else 3):  # dry twigs on the bare trunk
                a, z = k * 2.4, 0.14 + 0.29 * k / 7
                d = np.array([math.cos(a), math.sin(a), 0.10])
                tube(b, [(0, 0, z), tuple(d * 0.055 + (0, 0, z))], [0.0022, 0.0008], tuple(0.8 * v for v in BARK[kind]), 3, cap=False)
    elif kind == "bush":
        leafy(b, rng, 0.42, (0.42, 0.50), 7 if detail else 4, 7 if detail else 5, 0.36 if detail else 0.50, cell("loose"), detail, 0.45)
    else:
        low, r = {"beech": (0.24, 0.018), "ash": (0.22, 0.013), "tall": (0.48, 0.0135)}[kind]
        tube(b, [(0, 0, -0.03), (0, 0, 0.03), (0.005, 0.004, low), (0.0, 0.0, 0.80)], [r * 1.6, r * 1.05, r * 0.82, r * 0.25], BARK[kind], sides, cap=False)
        if detail:
            for k in range(5):
                a, z = k * 2.4 + 0.4, low + 0.045 * k
                d = np.array([math.cos(a), math.sin(a), 1.25 if kind != "beech" else 0.8])
                tube(b, [(0, 0, z), tuple(d * 0.09 + (0, 0, z)), tuple(d * 0.17 + (0, 0, z))], [r * 0.45, r * 0.32, r * 0.16], BARK[kind], 4, cap=False)
        mid, half = CROWN[kind]
        leafy(b, rng, mid, (WIDTH[kind] / 2, half), (13 if detail else 8), (10 if detail else 6), {"beech": 0.215, "ash": 0.18, "tall": 0.165}[kind] * (1 if detail else 1.42), cell("loose" if kind == "ash" else "broad"), detail)
    return b


def reach(kind, h):
    """How far a tree reaches out at the height of the driving camera, for a crown of its natural width (m)."""
    lo, hi = CAMERA
    if h < lo:
        return 0.0
    wide = WIDTH[kind] / 2 * h
    if kind in CROWN:
        mid, half = CROWN[kind]
        q = 1 - ((min(max(mid * h, lo), hi) / h - mid) / half) ** 2
        return max(0.3, wide * math.sqrt(max(q, 0)))
    foot = {"spruce": 0.045, "fir": 0.075, "mast": 0.44}.get(kind)
    if foot is not None:
        return 0.3 if hi < (foot - 0.06) * h else max(0.3, wide * min(1.0, 1.10 * (1 - lo / h)))
    return wide


# ---- for the game

def raw(s, place, size):
    """A tree as tall as SHAPE metres, with its light from the sky and its place in the picture with the light."""
    around = np.sqrt(np.clip(s.sky()[..., None] * AIR / RANGE, 0, 1))
    k = np.zeros(s.at.shape[:2] + (19,))
    k[..., 0:3] = np.round(s.at * SHAPE / STEP)
    k[..., 3:6] = np.round(s.normal * 127)
    k[..., 6] = np.where(s.wood, 0, 1)[:, None]  # leaves take the colour of the single tree
    u0, v0, u1, v1 = cell("plain", 20)
    k[..., 7:9] = np.where(s.wood[:, None, None], [(u0 + u1) / 2, (v0 + v1) / 2], s.uv) * 16384
    wood = np.clip((_linear(s.colour[..., :3]) / _linear(GREY)) ** (1 / 2.4) * 1.055 - 0.055, 0, 1)
    k[..., 9:12] = np.where(s.wood[:, None, None], wood, s.colour[..., :3]) * 255
    k[..., 13:16] = around * 255
    k[..., 16] = 255
    k[..., 17:19] = place / size * 65535
    k = np.round(k).astype(np.int32)
    keys, idx = _index(k.reshape(-1, 19))
    quad = idx.reshape(-1, 4)
    return pack.mesh(keys, quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))[0]


def leaf_colour(s, t):
    """The colour of the leaves in the texture at a brightness of 1: the pictures only know brightness."""
    linear, cover, n = _linear(t[..., :3]), t[..., 3] > 0.5, len(t)
    k = np.flatnonzero(~s.wood)
    size = np.linalg.norm(np.cross(s.at[k, 1] - s.at[k, 0], s.at[k, 3] - s.at[k, 0]), axis=1)
    total, weight = np.zeros(3), 0.0
    for (u0, v0), (u1, v1), a in zip(s.uv[k].min(1) * n, s.uv[k].max(1) * n, size):
        box = slice(int(n - v1), int(n - v0)), slice(int(u0), int(u1))
        w = a * cover[box] / max(cover[box].size, 1)
        total, weight = total + (linear[box] * w[..., None]).sum((0, 1)), weight + w.sum()
    total /= weight
    return total / bright(total)


class Seen:
    """Rays from the eye do not see a card of leaves from its edge (the shader fades it out, see Ring.hlsl); those from the sun do."""

    def __init__(self, s, rays):
        self.rays, self.free = rays, rays.free
        t = s.at[s.leaf][:, [0, 1, 2, 3]]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 3] - t[:, 0])
        self.normal = np.repeat(n / np.linalg.norm(n, axis=1, keepdims=True), 2, 0).astype(np.float32)

    def first(self, start, way, limit=900.0):
        start, way = np.ascontiguousarray(start, np.float32), np.ascontiguousarray(way, np.float32)
        what, far = self.rays.first(start, way, limit)
        for _ in range(6):
            k = np.flatnonzero(what <= -2)
            k = k[np.abs((self.normal[-2 - what[k]] * way[k]).sum(1)) < 0.22]
            if not len(k):
                break
            gone = far[k] + 1e-3
            w, f = self.rays.first(start[k] + way[k] * gone[:, None], way[k], limit)
            what[k], far[k] = w, np.where(w == -1, limit, f + gone)
        return what, far


def seen(s, r, n=220):
    """Half the width of what is to be seen of a tree."""
    out = 0.0
    for a in np.arange(4) * np.pi / 4:
        ahead, right = np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a), -np.cos(a), 0])
        x, z = np.meshgrid(np.linspace(-0.7, 0.7, n), np.linspace(0, 1, 120))
        o = (right * x[..., None] - ahead * 3 + np.array([0, 0, 1.0]) * z[..., None]).reshape(-1, 3)
        what, _ = r.first(o, np.broadcast_to(ahead, o.shape), 9.0)
        out = max(out, np.abs(x.ravel()[what != -1]).max())
    return out - 0.028


def group(name, number):
    """A piece of wood, as tall as its tallest tree and as wide as it is tall."""
    rng = np.random.default_rng(70 + number + 10 * list(GROUPS).index(name))
    parts, at = [], []
    for k in range(60):
        room, apart = (0.37, 0.150) if name == "spruces" else (0.235, 0.135)
        x, y = rng.uniform(-room, room, 2)
        if len(at) < 14 and all((x - a) ** 2 + (y - b) ** 2 > apart**2 for a, b in at) and math.hypot(x, y) < room * 1.1:
            at.append((x, y))
            kind = GROUPS[name][rng.integers(5)]
            s = Tree(model(kind, name == "spruces"))
            q, w = rng.uniform(0.74, 1.0), rng.uniform(0.9, 1.15)
            a = rng.uniform(0, 6.283)
            R = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
            s.at, s.normal = (s.at @ R) * (q * w, q * w, q) + (x, y, 0), s.normal @ R
            parts.append(s)
    out = parts[0]
    for v in ("at", "normal", "uv", "colour", "wood"):
        setattr(out, v, np.concatenate([getattr(p, v) for p in parts]))
    return out


def taken(job):
    """One picture, from an earlier run if nothing has changed since."""
    i, way, view = job
    f = "%s/pictures/%s_%d_%d.npy" % (WORK, _names[i], way, view)
    if not os.path.exists(f):
        np.save(f + ".part.npy", foliage._one(job).astype(np.float32))
        os.replace(f + ".part.npy", f)
    return np.load(f)


def pictures(shapes, groups, texture, cover, tall, wide):
    """foliage.pictures, with the kinds put into rows of the given width. Groups of trees all stand the same way; instead of the
    four ways there are four of them."""
    global _names
    foliage.TALL, foliage._over = tall, 3
    single = len(shapes)
    shapes = shapes + [g for four in groups for g in four]
    os.makedirs(WORK + "/pictures", exist_ok=True)
    _names = [hashlib.sha1(b"".join(np.ascontiguousarray(v).tobytes() for v in (s.at, s.normal, s.uv, s.colour, texture)) + b"%d 3 1" % tall).hexdigest()[:16] for s in shapes]
    foliage._shapes, foliage._texture = shapes, texture
    foliage._rays = [Seen(s, s.rays(cover)) for s in shapes]
    foliage._half = [seen(s, r) for s, r in zip(shapes, foliage._rays)]
    V, W = foliage.VIEWS, foliage.WAYS
    for k in range(single, len(shapes)):
        foliage._half[k] = GROUP / 2
    jobs = [(i, way, view) for i in range(single) for way in range(W) for view in range(V)] + [(i, 0, view) for i in range(single, len(shapes)) for view in range(V)]
    import multiprocessing

    with multiprocessing.get_context("fork").Pool(4) as pool:
        out = pool.map(taken, jobs, chunksize=4)
    kinds = single + len(groups)
    size = [out[i * W * V].shape[1] for i in range(kinds)]
    print("   pictures are", *size, "wide")
    place, row, x = [None] * kinds, [], []
    for i in np.argsort([-w for w in size]):  # the widest first, each into the first row with room for it
        for r, used in enumerate(x):
            if used + size[i] * V <= wide:
                break
        else:
            r, used = len(x), 0
            x.append(0)
        place[i] = (used, r * tall * W, size[i])
        x[r] = used + size[i] * V
    sheet = np.zeros((len(x) * tall * W, wide, 4), np.float32)
    for (i, way, view), m in zip(jobs, out):
        if i >= single:
            i, way = single + (i - single) // W, (i - single) % W
        a, b, w = place[i]
        m = foliage.bleed(m)
        foot = tall * 0.04 / 1.08  # TOWN_FOOT in Town.hlsl
        m[..., 3] *= np.clip((np.arange(tall) + 0.5 - foot * 0.55) / (foot * 0.45), 0, 1)[:, None]  # nothing below the ground, or it would shine through above the tree on the next row
        sheet[b + way * tall : b + (way + 1) * tall, a + view * w : a + (view + 1) * w] = m
    return sheet, place


def main():
    import time

    t0 = time.time()
    log = lambda *a: print("%5.1f s" % (time.time() - t0), *a, flush=True)
    t = sheet(GAME + "leaf.png")
    log("leaf.png")
    shapes = [Tree(model(k, d)) for d in (True, False) for k in KINDS]
    log("cards:", " ".join("%s %d" % (k, len(s.at)) for k, s in zip(KINDS * 2, shapes)))
    for k, s in zip(KINDS, shapes):
        print("   %-7s %.2f wide" % (k, 2 * np.percentile(np.linalg.norm(s.at[~s.wood][..., :2], axis=2), 90)))
    cover, grey = t[..., 3] > 0.5, bright(_linear(t[..., :3]))
    im, places, tall = foliage.crowns(shapes, cover)
    log("light in the crowns: %s, sun on %.0f %% of the leaves" % (im.shape, 100 * im[foliage.RAMP[1] :].mean()))
    TALL = 192
    groups = [[group(name, k) for k in range(foliage.WAYS)] for name in GROUPS]
    pics, place = pictures(shapes[: len(KINDS)], groups, grey, cover, TALL, 16 * TALL)
    pics[..., :2] = np.sqrt(np.clip(pics[..., :2], 0, 1))
    Image.fromarray(np.round(np.clip(pics[::-1], 0, 1) * 255).astype(np.uint8)).save(GAME + "trees.png", optimize=True)
    log("trees.png %s, %d KB" % (pics.shape, os.path.getsize(GAME + "trees.png") // 1024))
    size = [im.shape[1], im.shape[0]]
    looks = np.array([[x, y, w, *np.round(np.array(BARK.get(k, (0.4, 0.34, 0.28))) * 255), *np.round(np.clip(leaf_colour(s, t), 0, 1.27) * 200)] for k, s, (x, y, w) in zip(KINDS + list(GROUPS), shapes[: len(KINDS)] + [g[0] for g in groups], place)])
    blobs = [np.frombuffer(raw(s, p, size), np.uint8) for s, p in zip(shapes, places)]
    np.savez(WORK + "/plants.npz", crowns=np.round(im * 255).astype(np.uint8), rows=tall, looks=looks, sheet=pics.shape[:2], tall=TALL,
             **{"shape%d" % i: b for i, b in enumerate(blobs)})
    log("written: %d KB of shapes" % (sum(len(b) for b in blobs) // 1024))


if __name__ == "__main__":
    main()
