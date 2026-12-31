"""Street photos from Mapillary along the town's lap, and where everything about them lies: work/.

    photos.py list     which public photos were taken along the lap: work/photos.json, and the lap itself: work/route.npz
    photos.py fetch    the photos, what was recognised on them, and the point clouds they are part of

A free client token of Mapillary is needed: as MAPILLARY_TOKEN, unless the network adds it to the requests by itself.

work/drives.json says which drives the photos are taken from. It stays out of the repository, because their names lead to the place:
  "drives": of each its "name" (the first letters of its sequence), "worth" (how good its photos are, 0 to 1), "lens" (focal length,
            k1, k2, if the service's own is wrong), "clouds" (if only some of its point clouds are any good), "collapsed" (stretches,
            counted in photos, where all photos had ended up in one place)
  "bright": the drive whose light the others are made to match, and by how much it is brightened itself
"""

import json
import os
import sys

TOWN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../build-town/")
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work/")
sys.path.insert(1, TOWN)
BYHAND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "byhand.py")


def settings():
    path = os.path.join(WORK, "drives.json")
    d = json.load(open(path)) if os.path.exists(path) else {"drives": [], "bright": ["", 1.0]}
    return d["drives"], tuple(v["name"][:4] for v in d["drives"]), d["bright"]


DRIVES, NAMES, BRIGHT = settings()

SERVICE = "https://graph.mapillary.com/"
BOX = (0.0005, 0.00033)  # the service answers only for small areas (degrees)
NEAR = 28.0  # m
DETAILS = "id,captured_at,camera_type,width,height,compass_angle,computed_compass_angle,computed_geometry,geometry,creator,sequence,thumb_original_url,sfm_cluster"


def ask(path):
    """An answer of the service; again after a while if it is busy."""
    import time
    import urllib.error
    import urllib.request

    token = os.environ.get("MAPILLARY_TOKEN")
    for wait in (3, 15, 60, None):
        try:
            q = urllib.request.Request(SERVICE + path, headers={"Authorization": "OAuth " + token} if token else {})
            return json.load(urllib.request.urlopen(q, timeout=90))
        except (urllib.error.HTTPError, TimeoutError) as e:
            if wait is None or getattr(e, "code", 500) in (400, 401, 403, 404):
                raise
            time.sleep(wait)


def save(url, path):
    import shutil
    import urllib.request

    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=180) as r, open(path + ".part", "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(path + ".part", path)


def together(jobs, run):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(6) as p:
        return list(p.map(run, jobs))


def list_photos():
    import base
    import numpy as np
    from common import local, lonlat
    from scipy.spatial import cKDTree

    lap = base.load()["loop"]["p"]
    os.makedirs(WORK, exist_ok=True)
    np.savez(WORK + "route.npz", p=lap)
    around = np.concatenate([lap + d for d in ((0, 0), (22, 0), (-22, 0), (0, 22), (0, -22))])
    boxes = sorted({(int(np.floor(x / BOX[0])), int(np.floor(y / BOX[1]))) for x, y in lonlat(around)})
    at = ["%.6f,%.6f,%.6f,%.6f" % (i * BOX[0], j * BOX[1], (i + 1) * BOX[0], (j + 1) * BOX[1]) for i, j in boxes]
    found = {p["id"]: p for a in together(at, lambda b: ask("images?limit=2000&fields=id,geometry,computed_geometry&bbox=" + b)) for p in a["data"]}
    ids = list(found)
    where = local([(found[i].get("computed_geometry") or found[i]["geometry"])["coordinates"] for i in ids])
    ids = [i for i, d in zip(ids, cKDTree(lap).query(where)[0]) if d < NEAR]
    parts = [ids[k : k + 25] for k in range(0, len(ids), 25)]
    photos = [p for a in together(parts, lambda l: ask("images?fields=%s&image_ids=%s" % (DETAILS, ",".join(l)))) for p in a["data"]]
    json.dump(photos, open(WORK + "photos.json", "w"))
    for name in ("near1.json", "near2.json"):
        json.dump([p["id"] for p in photos], open(WORK + name, "w"))
    drives = {}
    for p in photos:
        drives.setdefault((p["sequence"], p["creator"]["username"]), []).append(p["captured_at"])
    for (s, who), v in sorted(drives.items(), key=lambda x: -len(x[1])):
        print("%s  %4d photos by %s" % (s, len(v), who))


def fetch():
    photos = json.load(open(WORK + "photos.json"))
    for d in ("img", "det", "sfm"):
        os.makedirs(WORK + d, exist_ok=True)
    clouds = {p["sfm_cluster"]["id"]: p["sfm_cluster"]["url"] for p in photos if (p.get("sfm_cluster") or {}).get("url")}
    jobs = [(p["thumb_original_url"], WORK + "img/%s.jpg" % p["id"]) for p in photos] + [(u, WORK + "sfm/%s.bin" % k) for k, u in clouds.items()]
    together(jobs, lambda j: save(*j))
    todo = [p["id"] for p in photos if not os.path.exists(WORK + "det/%s.json" % p["id"])]
    together(todo, lambda i: json.dump(ask(i + "/detections?fields=value,geometry"), open(WORK + "det/%s.json" % i, "w")))
    json.dump({p["id"]: (p.get("sfm_cluster") or {}).get("id") for p in photos}, open(WORK + "cluster_of.json", "w"))


if __name__ == "__main__":
    {"list": list_photos, "fetch": fetch}[sys.argv[1]]()
