"""Downloads the map data of the ring into work/: the free map, then the tiles of the state survey within 400 m of its guard rails.

    download.py [release]    about 7 GB; run it again to go on where it stopped

The free map is a part of Overture Maps (made from OpenStreetMap and others), read straight from its public bucket: the newest
release, unless one is named. The survey (LVermGeo Rheinland-Pfalz) gives its data to everybody at geobasis-rlp.de; it is slow, so
only a few files are fetched at once.
"""
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as fs
import shapely
import shapely.geometry as sg
from PIL import Image

from survey import WORK, rails

BUCKET = "overturemaps-us-west-2/release/"
BOX = (6.90, 50.315, 7.03, 50.395)  # west, south, east, north
KINDS = {"building": "buildings", "segment": "transportation", "infrastructure": "base", "land": "base", "land_use": "base", "water": "base"}
SURVEY = "https://geobasis-rlp.de/data/"
# folder and name of a tile, how many kilometres it is wide
TILES = {
    "dgm1": ("dgm1/current/tif/dgm1_32_%d_%d_1_rp_2025.tif", 1),
    "dom1": ("dom1/current/tif/dom1_32_%d_%d_1_rp_2025.tif", 1),
    "dop20rgb": ("dop20rgb/current/jp2/dop20rgb_32_%d_%d_2_rp_2023.jp2", 2),
    "geb3dlo": ("geb3dlo/current/gml/LoD2_32_%d_%d_2_RP.gml", 2),
}
FAR = 400  # metres beside the track
START = (353700, 5577700, 354500, 5578500)  # the old pits and the stand, without guard rails on the free map


def free_map(release):
    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2")
    if not release:
        names = [i.base_name for i in s3.get_file_info(fs.FileSelector(BUCKET))]
        release = max(n for n in names if re.match(r"\d{4}-\d\d-\d\d", n))
    w, s, e, n = BOX
    f = pc.field
    box = (f("bbox", "xmin") < e) & (f("bbox", "xmax") > w) & (f("bbox", "ymin") < n) & (f("bbox", "ymax") > s)

    def one(kind):
        data = ds.dataset(f"{BUCKET}{release}/theme={KINDS[kind]}/type={kind}/", filesystem=s3, format="parquet")
        out = []
        for r in data.to_table(filter=box).to_pylist():
            shape = sg.mapping(shapely.from_wkb(r.pop("geometry")))
            r.pop("bbox", None)
            out.append({"type": "Feature", "geometry": shape, "properties": r})
        with open(f"{WORK}/ov/{kind}.geojson", "w") as file:
            json.dump({"type": "FeatureCollection", "features": out}, file, default=str)
        return f"{kind}: {len(out)}"

    os.makedirs(WORK + "/ov", exist_ok=True)
    with ThreadPoolExecutor(len(KINDS)) as pool:
        print(release, *pool.map(one, KINDS), sep="\n  ")


def tile(job):
    kind, path = job
    file = f"{WORK}/geo/{kind}/{os.path.basename(path)}"
    if not os.path.exists(file):
        for wait in (2, 5, 15, 40, 0):
            try:
                with urllib.request.urlopen(SURVEY + path, timeout=120) as a, open(file + ".part", "wb") as b:
                    while part := a.read(1 << 20):
                        b.write(part)
                os.replace(file + ".part", file)
                break
            except OSError as error:
                if not wait:
                    raise SystemExit(f"{path}: {error}")
                time.sleep(wait)
    if kind == "dop20rgb" and not os.path.exists(file[:-3] + "npy"):  # unpacked once, so that small parts can be read quickly
        Image.MAX_IMAGE_PIXELS = None
        np.save(file[:-3] + "part.npy", np.asarray(Image.open(file))[..., :3])
        os.replace(file[:-3] + "part.npy", file[:-3] + "npy")
    return os.path.basename(file)


if __name__ == "__main__":
    if not os.path.exists(WORK + "/ov/infrastructure.geojson"):
        free_map(sys.argv[1] if len(sys.argv) > 1 else None)
    near = shapely.union_all([r for r in rails() if r.length > 60]).buffer(FAR).union(sg.box(*START))
    jobs = []
    for kind, (path, wide) in TILES.items():
        os.makedirs(f"{WORK}/geo/{kind}", exist_ok=True)
        x0, y0, x1, y1 = (int(v // 1000 // wide * wide) for v in near.bounds)
        for x in range(x0, x1 + 1, wide):
            for y in range(y0, y1 + 1, wide):
                if near.intersects(sg.box(x * 1000, y * 1000, (x + wide) * 1000, (y + wide) * 1000)):
                    jobs.append((kind, path % (x, y)))
    print(len(jobs), "files of the survey")
    with ThreadPoolExecutor(4) as pool:
        for k, name in enumerate(pool.map(tile, jobs)):
            print(f"  {k + 1:4} {name}", flush=True)
