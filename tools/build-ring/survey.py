"""The survey data of the ring: terrain, surface, aerial photo, guard rails and everything else on the free map.

All coordinates are ETRS89 / UTM zone 32 (metres), as the state survey uses them. The files lie in work/ (see README.md).
"""
import functools
import json
import os

import numpy as np
import shapely
import shapely.geometry as sg
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
_utm = Transformer.from_crs(4326, 25832, always_xy=True)


def utm(lonlat):
    c = np.asarray(lonlat, float)
    return np.stack(_utm.transform(c[..., 0], c[..., 1]), -1)


@functools.lru_cache(None)
def features(kind):
    """What the free map (Overture Maps) knows, as (geometry, properties)."""
    out = []
    for f in json.load(open(os.path.join(WORK, "ov", kind + ".geojson")))["features"]:
        out.append((shapely.transform(sg.shape(f["geometry"]), utm), f["properties"]))
    return out


def name(p):
    return (p.get("names") or {}).get("primary")


def parts(g):
    return list(getattr(g, "geoms", [g]))


def rails():
    return [l for g, p in features("infrastructure") if p.get("class") == "guard_rail" for l in parts(g) if l.geom_type == "LineString"]


# ------------------------------------------------------------------------------------ heights


@functools.lru_cache(None)
def _heights(kind, e, n):
    """A tile of 1 km, [metres north][metres east]; the middle of the first cell lies half a metre inside."""
    f = os.path.join(WORK, "geo", kind, "%s_32_%d_%d_1_rp_2025" % (kind, e, n))
    if not os.path.exists(f + ".npy"):
        if not os.path.exists(f + ".tif"):
            return None
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        np.save(f + ".npy", np.asarray(Image.open(f + ".tif"), np.float32)[::-1])
    return np.load(f + ".npy", mmap_mode="r")


def height(kind, x, y):
    """Heights above the sea of the terrain ("dgm1") or of whatever is on top of it ("dom1"); nan where nothing is known."""
    x, y = np.asarray(x, float) - 0.5, np.asarray(y, float) - 0.5
    a, b = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - a).astype(np.float32), (y - b).astype(np.float32)

    def at(i, j):
        out = np.full(i.shape, np.nan, np.float32)
        e, n = i // 1000, j // 1000
        for k in np.unique(e * 100000 + n):
            t = _heights(kind, int(k // 100000), int(k % 100000))
            if t is not None:
                m = (e * 100000 + n) == k
                out[m] = t[j[m] - int(k % 100000) * 1000, i[m] - int(k // 100000) * 1000]
        return out

    return (at(a, b) * (1 - fx) + at(a + 1, b) * fx) * (1 - fy) + (at(a, b + 1) * (1 - fx) + at(a + 1, b + 1) * fx) * fy


# ------------------------------------------------------------------------------------ the aerial photo


@functools.lru_cache(None)
def _photo(e, n):
    f = os.path.join(WORK, "geo", "dop20rgb", "dop20rgb_32_%d_%d_2_rp_2023.npy" % (e, n))
    return np.load(f, mmap_mode="r") if os.path.exists(f) else None


def photo(x, y):
    """Colours of the photo (0..255), nan where there is none. 20 cm per texel."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = np.full(x.shape + (3,), np.nan, np.float32)
    e, n = np.floor(x / 2000).astype(int) * 2, np.floor(y / 2000).astype(int) * 2
    for k in np.unique(e * 100000 + n):
        te, tn = int(k // 100000), int(k % 100000)
        t = _photo(te, tn)
        if t is None:
            continue
        m = (e * 100000 + n) == k
        j, i = np.clip((x[m] - te * 1000) / 0.2 - 0.5, 0, 9998.99), np.clip((tn * 1000 + 2000 - y[m]) / 0.2 - 0.5, 0, 9998.99)
        a, b = i.astype(int), j.astype(int)
        fi, fj = (i - a)[:, None], (j - b)[:, None]
        out[m] = (t[a, b] * (1 - fj) + t[a, b + 1] * fj) * (1 - fi) + (t[a + 1, b] * (1 - fj) + t[a + 1, b + 1] * fj) * fi
    return out


# ------------------------------------------------------------------------------------ closed lines


def resample(p, step=1.0, closed=True):
    """Points at even distances along a line."""
    if closed:
        p = np.vstack([p, p[:1]])
    c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = int(round(c[-1] / step))
    t = np.arange(n) * c[-1] / n if closed else np.linspace(0, c[-1], n + 1)
    return np.stack([np.interp(t, c, p[:, k]) for k in range(p.shape[1])], 1)


def frame(p):
    """Unit vectors along a closed line and to its left."""
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    return d, np.stack([-d[:, 1], d[:, 0]], 1)
