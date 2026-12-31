"""Puts the photographed house fronts onto pages, for the game and for the rest of the workshop.

    fronts.py        reads work/fronts/fronts.json and its pictures (see README.md, "Photographed fronts")
                     writes work/fronts/pages.npz, work/tex/front0.png … and the game's StreamingAssets/town/front0.bytes …

fronts.json is a list of walls: "building" (the middle of its footprint as solids_official.read names it), "wall" (which of its
walls), "length" and "height" (m), "colour" (of the plaster: linear red, green, blue), and mostly "picture": the wall seen straight
on, as large as the wall's box. Walls without a picture only take the colour.

A picture is made as fine as the driver can see it: walls along the road are only ever seen at a slant, so they need far fewer
texels along the road than upwards. The pages follow the lap, so that few of them are in sight at once and the first ones
needed can be fetched first. In town.bytes there is only a small copy of each (chapters.py).
"""
import json
import os
import sys
import zlib

import numpy as np
from PIL import Image

from common import WORK

FOLDER = os.path.join(WORK, "fronts")
GAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../unity/Assets/StreamingAssets/town")
SIDE, EDGE = 2048, 8  # of a page; texels around each picture that repeat its rim
MOST, LEAST = 44.0, 12.0  # texels per metre
CAMERA, BEHIND, EYE = 1200.0, 8.3, 3.8  # pixels per unit of tangent on a phone; m behind the car and above the road
ASIDE = np.tan(np.radians(27))  # how far to the side the camera sees, with room for its turning in a slide
SMALL = 3  # the small copies are as fine as the pages halved this often
BLOCK = 6  # texels along a block of ASTC


def load():
    """What houses.py needs: {(building, wall): (page, left, bottom, right, top, height of the wall)} and {building: colour}."""
    f = os.path.join(FOLDER, "pages.npz")
    if not os.path.exists(f):
        return {}, {}
    d = np.load(f, allow_pickle=False)
    places = {(str(b), int(k)): tuple(p) for b, k, p in zip(d["building"], d["wall"], d["place"])}
    colours = {str(b): tuple(c) for b, c in zip(d["painted"], d["colour"])}
    return places, colours


def small():
    """What the town's file holds of the pages: of each a number that tells its versions apart and its size, then the small
    copies, page after page. -> bytes, (how many pages, side of the small copies, how many ever smaller copies each has)"""
    f = os.path.join(FOLDER, "pages.npz")
    if not os.path.exists(f):
        return b"", (0, 0, 0)
    d = np.load(f, allow_pickle=False)
    return d["stamps"].astype("<u4").tobytes() + d["small"].tobytes(), (len(d["small"]), int(d["side"]), int(d["copies"]))


def fineness(walls, loop):
    """Texels per metre along each wall and upwards, as the camera behind the car needs them at most."""
    p, h = loop["p"], loop["heading"]
    way = np.stack([np.cos(h), np.sin(h)], 1)
    eye = p - way * BEHIND
    out = []
    for ring in walls:
        n = np.cross(ring, np.roll(ring, -1, 0)).sum(0)
        n = n[:2] / np.linalg.norm(n[:2])
        t = ring[:, :2] @ [-n[1], n[0]]
        a, b = ring[t.argmin(), :2], ring[t.argmax(), :2]
        best = np.zeros(2)
        for q in a + (b - a) * np.linspace(0.05, 0.95, 7)[:, None]:
            to = q - eye
            ahead, aside = (to * way).sum(1), np.abs(to[:, 0] * way[:, 1] - to[:, 1] * way[:, 0])
            d = np.hypot(np.hypot(*to.T), 1.5)
            facing = -(to @ n) / np.hypot(*to.T)
            ok = (ahead > 2) & (aside < ahead * ASIDE) & (facing > 0.02) & (d < 90)
            if ok.any():
                best = np.maximum(best, [(CAMERA * facing[ok] / d[ok]).max(), (CAMERA / d[ok]).max()])
        out.append(best)
    return np.array(out)


class Page:
    """Places for rectangles, always where the skyline is lowest."""

    def __init__(self):
        self.sky = [(0, 0, SIDE)]  # x, y, width

    def put(self, w, h):
        best = None
        for i, (x, _, _) in enumerate(self.sky):
            if x + w > SIDE:
                break
            y, j = 0, i
            while j < len(self.sky) and self.sky[j][0] < x + w:
                y, j = max(y, self.sky[j][1]), j + 1
            if y + h <= SIDE and (best is None or (y, x) < best[:2]):
                best = (y, x)
        if best is None:
            return None
        y, x = best
        sky = []
        for a, b, c in self.sky:
            for p, q in ((a, min(a + c, x)), (max(a, x + w), a + c)):
                if q > p:
                    sky.append((p, b, q - p))
        sky.append((x, y + h, w))
        sky.sort()
        self.sky = [sky[0]]
        for s in sky[1:]:
            a, b, c = self.sky[-1]
            if b == s[1]:
                self.sky[-1] = (a, b, c + s[2])
            else:
                self.sky.append(s)
        return x, y


def lay(sizes):
    """Fills one page after the other with rectangles in the order given; on each the tallest first. -> page, x, y of each."""
    out, a = [None] * len(sizes), 0
    page = 0
    while a < len(sizes):
        b, good = a + 1, None
        while b <= len(sizes):
            p = Page()
            got = {}
            for i in sorted(range(a, b), key=lambda i: (-sizes[i][1], -sizes[i][0])):
                got[i] = p.put(*sizes[i])
            if any(v is None for v in got.values()):
                break
            good, b = got, b + 1
        assert good, "a picture is larger than a page"
        for i, (x, y) in good.items():
            out[i] = (page, x, y)
        a, page = max(good) + 1, page + 1
    return out


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def screen(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def resized(a, w, h):
    return np.clip(np.stack([np.asarray(Image.fromarray(a[..., k].astype(np.float32), "F").resize((w, h), Image.LANCZOS)) for k in range(3)], -1), 0, 1)


def squeeze(picture, threads=4):
    """A page and its ever smaller copies as ASTC, the lowest row first. picture: linear, top row first."""
    from astc_encoder import ASTCConfig, ASTCContext, ASTCImage, ASTCProfile, ASTCSwizzle, ASTCType

    context = ASTCContext(ASTCConfig(ASTCProfile.LDR_SRGB, BLOCK, BLOCK, quality=90), threads)
    a, out = picture[::-1], []
    while True:
        h, w = a.shape[:2]
        raw = np.dstack([np.round(screen(a) * 255), np.full((h, w), 255.0)]).astype(np.uint8)
        out.append(context.compress(ASTCImage(ASTCType.U8, w, h, 1, raw.tobytes()), ASTCSwizzle.from_str("RGBA")))
        assert len(out[-1]) == -(-w // BLOCK) * -(-h // BLOCK) * 16
        if w == 1:
            return out
        a = resized(a, w // 2, h // 2)


def main():
    import base
    import solids_official

    walls = json.load(open(os.path.join(FOLDER, "fronts.json")))
    town = base.load()
    known = {b["id"]: b["rings"] for _, b in town["buildings"] if "id" in b}
    gone = [w for w in walls if w["building"] not in known]
    walls = [w for w in walls if w["building"] in known]
    print(len(walls), "walls;", len(gone), "belong to houses that are not in the game")
    colour = {}
    for w in walls:  # of each house the colour that most of its photographed walls have
        colour.setdefault(w["building"], []).append((w["share"] * w["length"] * w["height"], w["colour"]))
    colour = {b: max(v)[1] for b, v in colour.items()}
    walls = [w for w in walls if "picture" in w]
    fine = fineness([known[w["building"]][w["wall"]] for w in walls], town["loop"])
    sizes = []
    for w, f in zip(walls, fine):
        across, up = np.clip(np.minimum(f * 1.1, w["density"]), LEAST, MOST)
        sizes.append((min(SIDE - 2 * EDGE, max(8, round(w["length"] * across))), min(SIDE - 2 * EDGE, max(8, round(w["height"] * up)))))
    places = lay([(w + 2 * EDGE, h + 2 * EDGE) for w, h in sizes])
    count = places[-1][0] + 1
    pages = np.full((count, SIDE, SIDE, 3), 0.35, np.float32)
    box = np.zeros((len(walls), 6), np.float32)
    for i, (w, (width, height), (page, x, y)) in enumerate(zip(walls, sizes, places)):
        a = linear(np.asarray(Image.open(os.path.join(FOLDER, w["picture"])).convert("RGB"), np.float32) / 255)
        a = np.pad(resized(a, width, height), ((EDGE, EDGE), (EDGE, EDGE), (0, 0)), mode="edge")
        pages[page, y : y + a.shape[0], x : x + a.shape[1]] = a
        x, y = x + EDGE, y + EDGE
        box[i] = page, (x + 0.5) / SIDE, 1 - (y + height - 0.5) / SIDE, (x + width - 0.5) / SIDE, 1 - (y + 0.5) / SIDE, w["height"]
    os.makedirs(GAME, exist_ok=True)
    for f in os.listdir(GAME):
        if f.startswith("front"):
            os.remove(os.path.join(GAME, f))
    small, stamps, total = [], [], 0
    for k in range(count):
        Image.fromarray(np.round(screen(pages[k]) * 255).astype(np.uint8)).save(os.path.join(WORK, "tex/front%d.png" % k))
        copies = squeeze(pages[k])
        data = b"".join(copies)
        total += len(data)
        open(os.path.join(GAME, "front%d.bytes" % k), "wb").write(data)
        small.append(np.frombuffer(b"".join(copies[SMALL:]), np.uint8))
        stamps.append((zlib.crc32(data), len(data)))
        print("page %d: %d walls, metre %d to %d, %d %% used, %.2f MB" % (k, sum(p[0] == k for p in places), min(w["metre"] for w, p in zip(walls, places) if p[0] == k), max(w["metre"] for w, p in zip(walls, places) if p[0] == k), 100 * sum((a + 16) * (b + 16) for (a, b), p in zip(sizes, places) if p[0] == k) / SIDE**2, len(data) / 1e6), flush=True)
    print("%d pages, %.1f MB" % (count, total / 1e6))
    np.savez(os.path.join(FOLDER, "pages.npz"), building=np.array([w["building"] for w in walls]), wall=np.array([w["wall"] for w in walls]), place=box, painted=np.array(list(colour)), colour=np.array(list(colour.values()), np.float32),
             small=np.array(small), stamps=np.array(stamps, np.uint32), side=SIDE >> SMALL, copies=len(copies) - SMALL)


if __name__ == "__main__":
    main(*sys.argv[1:])
