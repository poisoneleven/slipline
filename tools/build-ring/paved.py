"""Roads, car parks and other asphalt beside the ring, and the concrete in front of the stand: work/paved.pkl (polygons in the
game's coordinates).

Roads and car parks come from the free map, with usual widths. Around the start, where the Grand Prix track joins and the old pits
lie in the sun, asphalt is read off the aerial photo: grey, and neither as bright as gravel nor green.
"""
import pickle

import numpy as np
import shapely
import shapely.geometry as sg
from scipy.ndimage import gaussian_filter

from lap import ORIGIN, lap
from survey import WORK, features, parts, photo

WIDE = {"motorway": 11, "trunk": 9, "primary": 8.0, "secondary": 7.2, "tertiary": 6.2, "unclassified": 5.0, "residential": 5.5, "living_street": 5.0, "service": 4.4, "track": 3.0}
SOFT = {"gravel", "unpaved", "dirt"}
START = [(20560, 120), (20763 + 175, 120), (20763 + 175, -60), (20560, -48)]  # the area read off the photo: metre, to the left
REACH = 150.0  # farther from the track it is not worth its triangles (m)


def surface(p):
    v = p.get("road_surface")
    return {x.get("value") for x in v} if isinstance(v, list) else set()


def by_photo(L, res=0.4):
    """Asphalt round the start, and the pale concrete before the stand, as polygons."""
    from skimage.measure import find_contours
    from skimage.morphology import remove_small_holes, remove_small_objects

    s = np.arange(START[0][0], START[1][0], 8.0)
    outer = np.r_[L.place(s % L.n, np.full(len(s), float(START[0][1]))), L.place(s[::-1] % L.n, np.full(len(s), float(START[2][1])))]
    area = sg.Polygon(outer).buffer(0)
    x0, y0, x1, y1 = area.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, res) + res / 2, np.arange(y0, y1, res) + res / 2)
    c = np.nan_to_num(photo(X + ORIGIN[0], Y + ORIGIN[1]).astype(np.float32))
    c = np.stack([gaussian_filter(c[..., k], 0.8) for k in range(3)], -1)
    v = c.mean(-1) + 1e-3
    warm, green = (c[..., 0] - c[..., 2]) / v, (2 * c[..., 1] - c[..., 0] - c[..., 2]) / v
    S, U, _ = L.find(np.stack([X, Y], -1).reshape(-1, 2), 60)
    S, U = np.where(S > L.n / 2, S - L.n, S).reshape(X.shape), U.reshape(X.shape)
    apron = (S > -36) & (S < 128) & (U < -6) & (U > -40) & (v > 160)

    def outline(mask, smallest):
        mask = gaussian_filter(mask.astype(np.float32), 1.4) > 0.5
        mask = remove_small_holes(remove_small_objects(mask, max_size=smallest), max_size=260) & shapely.contains_xy(area, X, Y)
        rings = [sg.Polygon(np.c_[q[:, 1] - 1, q[:, 0] - 1] * res + (x0 + res / 2, y0 + res / 2)).buffer(0) for q in find_contours(np.pad(mask.astype(np.float32), 1), 0.5) if len(q) > 20]
        out = sg.Polygon()
        for r in sorted(rings, key=lambda r: -r.area):
            out = out.symmetric_difference(r)
        return out.buffer(-0.5).buffer(0.9).buffer(-0.4).simplify(0.2)

    grey = (v > 62) & (v < 178) & (green < 0.05) & (warm < 0.055)
    return outline(grey & ~apron, 700), outline(apron & (green < 0.03) & (warm < 0.075), 900), area


def main():
    L = lap()
    line = shapely.union_all([sg.LineString(L.p[a : a + 401]) for a in range(0, L.n, 400)])
    shapely.prepare(line)
    near = lambda g: shapely.dwithin(line, g, REACH)
    hard = []
    for g, p in features("segment"):
        if p.get("subtype") != "road" or p.get("class") not in WIDE:
            continue
        kinds = surface(p)
        if (p["class"] == "track" and "paved" not in kinds) or (kinds & SOFT and "paved" not in kinds):
            continue
        for l in parts(g):
            q = np.asarray(l.coords)[:, :2] - ORIGIN
            if len(q) > 1 and near(sg.LineString(q)):
                hard.append(sg.LineString(q).buffer(WIDE[p["class"]] / 2, cap_style="round"))
    roads = len(hard)
    for g, p in features("infrastructure"):
        if p.get("class") == "parking":
            for l in parts(g):
                if l.geom_type == "Polygon":
                    q = sg.Polygon(np.asarray(l.exterior.coords)[:, :2] - ORIGIN, [np.asarray(r.coords)[:, :2] - ORIGIN for r in l.interiors]).buffer(0)
                    if near(q):
                        hard.append(q)
    ground = shapely.union_all(hard).buffer(1.2).buffer(-1.2)
    seen, apron, box = by_photo(L)
    ground = ground.difference(box).union(seen).difference(apron)
    # no slivers of grass between the track and what is paved beside it
    s = np.arange(START[0][0], START[1][0], 2.0) % L.n
    half = L.pick(L.half, s)[:, None]
    p, left = L.place(s, 0 * s), np.stack([L.pick(L.left[:, k], s) for k in (0, 1)], -1)
    track = shapely.union_all([sg.Polygon(np.r_[(p + left * half)[a : a + 9], (p - left * half)[a : a + 9][::-1]]).buffer(0.02) for a in range(0, len(s) - 1, 8)])
    ground = ground.union(ground.union(track).buffer(1.5).buffer(-1.5).difference(track.buffer(0.05)).difference(apron))
    ground = ground.intersection(line.buffer(REACH, quad_segs=4))
    ground = shapely.union_all([g for g in getattr(ground, "geoms", [ground]) if g.geom_type == "Polygon" and g.area > 12]).simplify(0.15)
    pickle.dump(dict(ground=ground, apron=apron, box=box), open(WORK + "/paved.pkl", "wb"))
    print("%d pieces of road, %d car parks: %.1f ha of asphalt beside the track, %.1f ha of it read off the photo at the start, and %.2f ha of concrete" % (roads, len(hard) - roads, ground.area / 1e4, seen.area / 1e4, apron.area / 1e4))


if __name__ == "__main__":
    main()
