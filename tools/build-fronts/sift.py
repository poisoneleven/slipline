"""Marked points of every photo near the lap, without those on cars, plants, sky and road: sift/<photo>.npz (pixels of the full photo, descriptors)"""

from photos import *
import sys, json, os, time, numpy as np, cv2
from multiprocessing import Pool
import masks

cv2.setNumThreads(1)
NO = (
    "object--vehicle",
    "human",
    "nature--vegetation",
    "void--ego-vehicle",
    "animal",
    "construction--flat",
    "nature--sky",
    "marking",
    "void--car-mount",
    "object--catch-basin",
    "object--manhole",
)


def one(i):
    f = WORK + f"sift/{i}.npz"
    if os.path.exists(f):
        return 0
    g = cv2.imread(WORK + f"img/{i}.jpg", cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    H, W = g.shape
    k = min(1.0, (3600 if W >= 2 * H * 0.98 else 2000) / W)
    s = cv2.resize(g, (round(W * k), round(H * k)), interpolation=cv2.INTER_AREA)
    m = masks.mask(i, s.shape[1], s.shape[0], NO)
    m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8))
    p, d = cv2.SIFT_create(4500, contrastThreshold=0.02).detectAndCompute(s, (1 - m) * 255)
    if d is None:
        return 0
    r = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6))
    np.savez(f, uv=(np.array([q.pt for q in p]) + 0.5) / k - 0.5, size=np.array([q.size for q in p], np.float32) / k, d=np.round(r * 255).astype(np.uint8))
    return len(p)


if __name__ == "__main__":
    os.makedirs(WORK + "sift", exist_ok=True)
    t = time.time()
    ids = json.load(open(WORK + "near2.json"))
    n = []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for a in p.imap_unordered(one, ids, chunksize=2):
            n.append(a)
    n = np.array(n)
    print(len(ids), "photos,", np.median(n), "points each (median)", round(time.time() - t), "s")
