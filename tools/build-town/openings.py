"""Reads openings.txt: where the windows, doors, shutters, balconies and downpipes are on the photographed house fronts."""

import json
import os
import re
from collections import namedtuple

from common import WORK

Thing = namedtuple("Thing", "kind x0 x1 z0 z1 left right hidden depth")  # m; left, right: sides of the recess; depth 0: not given
KINDS = {"": "window", "d": "door", "g": "gate", "s": "shutter", "o": "box"}


def read(line):
    out = []
    for word in line.split():
        if word[0] == "p":
            x, z0, z1 = (float(v) for v in word[1:].split(","))
            out.append(Thing("pipe", x, x, z0, z1, 0.0, 0.0, False, 0.0))
            continue
        kind, place, side, deep = re.fullmatch(r"([dgso]?)([0-9.,]+)(?::([^:]*))?(?::([0-9.]+))?", word).groups()
        x0, x1, z0, z1 = (float(v) for v in place.split(","))
        left = right = 0.0
        if side and "/" in side:
            left, right = (float(v) for v in side.split("/"))
        elif side and side != "x":
            left, right = max(0.0, -float(side)), max(0.0, float(side))
        out.append(Thing(KINDS[kind], x0, x1, z0, z1, left, right, side == "x", float(deep or 0)))
    return out


def load():
    """{(building, number of the wall): (width of its picture, things, file of the picture)}; empty without the photographs."""
    folder = os.path.join(WORK, "fronts")
    f = os.path.join(folder, "fronts.json")
    if not os.path.exists(f):
        return {}
    marks = {}
    for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "openings.txt")):
        name, _, rest = line.partition(":")
        if rest and not line.startswith("#"):
            marks[name.replace("-", "_")] = read(rest)
    walls = [w for w in json.load(open(f)) if "picture" in w]
    named = [(w, os.path.splitext(w["picture"])[0]) for w in walls]
    return {(w["building"], int(w["wall"])): (w["length"], marks[n], os.path.join(folder, w["picture"])) for w, n in named if n in marks}
