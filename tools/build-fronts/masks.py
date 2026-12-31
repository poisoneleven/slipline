"""What Mapillary recognised on a photo, as masks: areas(photo) -> [(kind, [rings of (x, y) in 0..1])], mask(photo, w, h, kinds)"""

from photos import *
import json, base64, numpy as np
from PIL import Image, ImageDraw


def varint(b, i):
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 127) << s
        s += 7
        if c < 128:
            return v, i


def fields(b):
    i = 0
    while i < len(b):
        t, i = varint(b, i)
        f, w = t >> 3, t & 7
        if w == 0:
            v, i = varint(b, i)
        elif w == 2:
            n, i = varint(b, i)
            v = b[i : i + n]
            i += n
        elif w == 5:
            v = b[i : i + 4]
            i += 4
        else:
            v = b[i : i + 8]
            i += 8
        yield f, v


def rings(b):
    out = []
    for f, l in fields(b):
        if f != 3:
            continue
        ext = 4096
        geo = []
        for g, v in fields(l):
            if g == 5:
                ext = v
            if g == 2:
                geo += [x for k, x in fields(v) if k == 4]
        for g in geo:
            i = 0
            x = y = 0
            r = []
            while i < len(g):
                c, i = varint(g, i)
                cmd, n = c & 7, c >> 3
                if cmd == 7:
                    if len(r) > 2:
                        out.append(np.array(r) / ext)
                    r = []
                    continue
                for _ in range(n):
                    a, i = varint(g, i)
                    d, i = varint(g, i)
                    x += (a >> 1) ^ -(a & 1)
                    y += (d >> 1) ^ -(d & 1)
                    r.append((x, y))
    return out


def areas(i):
    return [(d["value"], rings(base64.b64decode(d["geometry"]))) for d in json.load(open(WORK + f"det/{i}.json"))["data"]]


IN_FRONT = (
    "object--vehicle",
    "human",
    "object--support",
    "object--street-light",
    "object--traffic-sign",
    "object--traffic-light",
    "object--trash-can",
    "object--bench",
    "object--bike-rack",
    "object--banner",
    "nature--vegetation",
    "construction--barrier--fence",
    "construction--barrier--guard-rail",
    "void--ego-vehicle",
    "object--junction-box",
    "object--phone-booth",
    "object--mailbox",
    "object--cctv",
    "animal",
    "construction--flat",
    "nature--sky",
    "marking",
    "void--car-mount",
    "object--catch-basin",
    "object--manhole",
    "information",
    "regulatory",
    "warning",
    "complementary",
    "construction--barrier--curb",
    "construction--barrier--temporary",
    "construction--barrier--separator",
)


def mask(i, w, h, kinds=IN_FRONT, ar=None):
    im = Image.new("L", (w, h))
    d = ImageDraw.Draw(im)
    for k, rs in ar or areas(i):
        if k.startswith(kinds):
            for r in rs:
                d.polygon([(x * w, y * h) for x, y in r], fill=255)
    return np.asarray(im) > 0


if __name__ == "__main__":
    import sys, colorsys

    i = sys.argv[1]
    im = Image.open(WORK + f"img/{i}.jpg").convert("RGB").resize((1300, 975))
    d = ImageDraw.Draw(im, "RGBA")
    ks = {}
    for k, rs in areas(i):
        if not k.startswith(IN_FRONT):
            continue
        ks.setdefault(k.split("--")[0] + k.split("--")[1], len(ks))
        c = tuple(int(255 * v) for v in colorsys.hsv_to_rgb(ks[k.split("--")[0] + k.split("--")[1]] * 0.13 % 1, 1, 1))
        for r in rs:
            d.polygon([(x * 1300, y * 975) for x, y in r], fill=(*c, 90), outline=(*c, 255))
    im.save(sys.argv[2])
    print(ks)
