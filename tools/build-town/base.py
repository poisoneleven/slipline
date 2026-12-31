"""The base of the town: streets, room for the loop, footprints, land use and terrain, all in final positions."""
import os
import pickle
import sys

import numpy as np
import shapely
import shapely.geometry as sg
import shapely.ops

import photo_official
import regions
import solids_official
import streets
import terrain
import trees_official
from common import WORK, features
from space import Space

AROUND = 640.0  # buildings up to this far from the loop (m)
BEYOND = 760.0  # the ground goes on this far around it
DRIVEN = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential", "unclassified", "living_street", "service"}


def on_bridges(g, p):
    """The parts of a street that are bridges: "between" says from where to where, as shares of its length."""
    flags = [f for f in p.get("road_flags") or [] if "is_bridge" in f["values"]]
    return [shapely.ops.substring(g, *(f.get("between") or (0, 1)), normalized=True) for f in flags]


def build():
    loop = streets.loop_line()
    line = sg.LineString(np.vstack([loop["p"], loop["p"][:1]]))
    shapely.prepare(line)
    official = os.path.isdir(solids_official.FOLDER)
    if official:
        buildings = solids_official.read(lambda g: line.distance(g) < AROUND)
    else:
        buildings = [(q, p) for g, p in features("building") for q in regions.polygons(g) if q.area > 10 and line.distance(q) < AROUND]
    photo = None
    if os.path.isdir(photo_official.FOLDER):
        photo = photo_official.Photo(line.buffer(AROUND + 60).bounds)
        lanes = [g.buffer(1.5) for g, p in features("segment") if p.get("subtype") == "road" and p.get("class") in ("residential", "tertiary", "secondary")]
        photo_official.roofs(photo, buildings, shapely.union_all(lanes))
    space = Space(loop)
    placed = []
    for (was, p), g in zip(buildings, space.fit([b[0] for b in buildings])):
        if g is None:
            continue
        if official:  # its walls and roofs go with it
            aside = np.subtract(g.centroid.coords[0], was.centroid.coords[0])
            p = solids_official.move(p, lambda q: space(q + aside))
        placed.append((space.move(g), p))
    town = dict(loop=loop, line=line, buildings=placed, official=official, trees=None)
    if os.path.isdir(trees_official.FOLDER):
        town["trees"] = trees_official.find(line, [g for g, _ in buildings], photo)
        town["trees"][:, :2] = space(town["trees"][:, :2])
    town["sides"] = [(space(q), w, c, n) for q, w, c, n in streets.side_streets(loop)]
    town["areas"] = regions.streets(loop, town["sides"])
    for kind in ("land_use", "land", "water", "infrastructure"):
        town[kind] = [(space.move(g) if g.length < 6000 else g, p) for g, p in features(kind) if line.distance(g) < BEYOND and p.get("subtype") not in ("land", "physical", "residential")]
    bridges = [(b, p) for g, p in features("segment") if p.get("subtype") == "road" for b in on_bridges(g, p)]
    streets_on = [b for b, p in bridges if p.get("class") in DRIVEN]
    banks = shapely.union_all([b.buffer(terrain.DECK + 9, cap_style="flat") for b in streets_on if line.distance(b) < BEYOND])
    # rails end where they go under a street
    rails = [(q, p) for g, p in features("segment") if p.get("subtype") == "rail" and line.distance(g) < BEYOND for q in shapely.get_parts(g.difference(banks))]
    town["rails"] = [(g, p) for g, p in rails if g.length > 3]
    x, y = loop["p"].T
    town["box"] = (x.min() - BEYOND, y.min() - BEYOND, x.max() + BEYOND, y.max() + BEYOND)
    t = terrain.Terrain([v + d for v, d in zip(town["box"], (-140, -140, 140, 140))])
    t.flatten_streets(town["areas"]["asphalt"].union(town["areas"]["walk"]), streets_on, [b for b, p in bridges if p.get("class") not in DRIVEN])
    town["terrain"] = t
    return town


def load(fresh=False):
    f = os.path.join(WORK, "base.pkl")
    if fresh or not os.path.exists(f):
        pickle.dump(build(), open(f, "wb"))
    return pickle.load(open(f, "rb"))


if __name__ == "__main__":
    town = load(True)
    print({k: len(v) if isinstance(v, list) else type(v).__name__ for k, v in town.items()})
