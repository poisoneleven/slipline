"""The chosen fronts for the town's workshop: work/fronts/fronts.json and one picture per wall"""

from photos import *
import json, pickle, shutil, os, cv2, numpy as np, collections, re

T = os.path.join(TOWN, "work/fronts/")
os.makedirs(T, exist_ok=True)
exec(open(BYHAND).read())
B = pickle.load(open(WORK + "walls1.pkl", "rb"))
O = pickle.load(open(WORK + "fronts.pkl", "rb"))
P = (
    {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
    if isinstance(json.load(open(WORK + "photos.json")), list)
    else json.load(open(WORK + "photos.json"))
)
srgb = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
for f in os.listdir(T):
    os.remove(T + f)
out = []
who = collections.Counter()
for (b, k), v in sorted(O.items(), key=lambda t: t[1]["metre"]):
    if (b, k) in NO or v["seen"] < 0.3 or v["plaster"] is None:
        continue
    c = B[b][0].centroid
    e = dict(
        building="%.2f %.2f" % (c.x, c.y),
        wall=int(k),
        metre=int(v["metre"]),
        length=round(float(v["L"]), 3),
        height=round(float(v["H"]), 3),
        colour=[round(float(x), 4) for x in v["plaster"][::-1]],
        share=round(float(v["share"]), 3),
    )
    if (b, k) not in PLAIN and v["share"] >= 0.2:
        e["picture"] = f"{b}_{k}.png"
        a = cv2.imread(WORK + f"fronts/{b}_{k}.png")
        lin = (a / 255.0) ** 2.2
        cv2.imwrite(T + e["picture"], (255 * np.clip(srgb(lin), 0, 1) + 0.5).astype(np.uint8))
        e["density"] = round(a.shape[0] / v["H"], 2)
    for i, n in v["info"]:
        if n:
            who[P[i]["creator"]["username"]] += 1
    out.append(e)
json.dump(out, open(T + "fronts.json", "w"), indent=0)
print(len(out), "walls,", sum("picture" in e for e in out), "with a picture; photos by", who.most_common())
