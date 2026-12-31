"""A wall seen straight on, out of the photos that see it"""

from photos import *
import sys, pickle, os, json, numpy as np, cv2, functools
from cam import *
import masks

cv2.setNumThreads(1)


class Wall:
    """ring: corners (n,3) of a vertical wall, counter-clockwise from outside; u to the right seen from outside, v up"""

    def __init__(s, ring, foot=None):
        n = np.cross(ring, np.roll(ring, -1, 0)).sum(0)
        s.n = n / np.linalg.norm(n)
        s.u = np.array([-s.n[1], s.n[0], 0.0])
        s.u /= np.linalg.norm(s.u)
        t = ring @ s.u
        s.L = np.ptp(t)
        s.z0 = ring[:, 2].min() if foot is None else foot
        s.z1 = ring[:, 2].max()
        o = ring[np.argmin(t)]
        s.o = np.array([o[0], o[1], s.z0])
        s.poly = np.c_[t - t.min(), ring[:, 2] - s.z0]
        s.H = s.z1 - s.z0
        s.mid = s.o + s.u * s.L / 2 + np.array([0, 0, s.H / 2])

    def grid(s, ppm):
        w, h = max(2, round(s.L * ppm)), max(2, round(s.H * ppm))
        u = (np.arange(w) + 0.5) / w * s.L
        v = (h - 0.5 - np.arange(h)) / h * s.H
        return s.o + u[None, :, None] * s.u + v[:, None, None] * np.array([0, 0, 1.0]), w, h

    def inside(s, w, h):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(np.c_[s.poly[:, 0] / s.L * w, h - s.poly[:, 1] / s.H * h] * 16).astype(np.int32)], 1, shift=4)
        return m > 0


@functools.lru_cache(12)
def picture(i):
    a = cv2.imread(WORK + f"img/{i}.jpg", cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    return [a] + [a := cv2.pyrDown(a) for _ in range(3)]


@functools.lru_cache(64)
def cover(i):
    m = masks.mask(i, 1008, 756 if picture(i)[0].shape[0] * 4 == picture(i)[0].shape[1] * 3 else round(1008 * picture(i)[0].shape[0] / picture(i)[0].shape[1]))
    return cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8))


def seen(wall, pose, S, ppm=8):
    """how well a photo shows a wall: (share of it that is in the picture and free, pixels per metre there, cosine)"""
    C, R, cam = pose
    G, w, h = wall.grid(min(ppm, 300 / max(wall.L, wall.H)))
    P = G.reshape(-1, 3)
    d = C - P
    L = np.linalg.norm(d, axis=1)
    c = (d @ wall.n) / L
    uv, ok = project(cam, (P - C) @ R.T)
    W, H = cam["width"], cam["height"]
    ok &= (uv[:, 0] > 2) & (uv[:, 0] < W - 3) & (uv[:, 1] > 2) & (uv[:, 1] < H - 3) & (c > 0.12)
    if ok.sum() < 4:
        return 0, 0, 0, None
    ok[ok] = S.free(C, P[ok] + wall.n * 0.05)
    f = cam.get("focal", cam.get("focal_x", 0.85)) * max(W, H)
    res = f / L * c
    return ok.mean(), np.median(res[ok]) if ok.any() else 0, np.median(c), ok.reshape(h, w)


def straight(wall, i, pose, S, ppm):
    """the wall out of one photo: colours (h,w,3) BGR and where they are good"""
    C, R, cam = pose
    G, w, h = wall.grid(ppm)
    P = G.reshape(-1, 3)
    uv, ok = project(cam, (P - C) @ R.T)
    W, H = cam["width"], cam["height"]
    ok &= (uv[:, 0] > 2) & (uv[:, 0] < W - 3) & (uv[:, 1] > 2) & (uv[:, 1] < H - 3) & ((C - P) @ wall.n > 0.3)
    low = ok.copy()
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool)
    ok[idx] = S.free(C, P[idx] + wall.n * 0.05)
    uv = uv.reshape(h, w, 2).astype(np.float32)
    ok = ok.reshape(h, w)
    dx = np.linalg.norm(np.gradient(uv, axis=1), axis=2)
    dy = np.linalg.norm(np.gradient(uv, axis=0), axis=2)
    s = np.median(np.minimum(dx, dy)[ok]) if ok.any() else 1
    lv = int(np.clip(np.round(np.log2(max(s, 1))), 0, 3))
    pic = picture(i)[lv]
    m = (uv + 0.5) / 2**lv - 0.5
    a = cv2.remap(pic, m[..., 0], m[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    k = cover(i)
    q = (uv + 0.5) * (k.shape[1] / W) - 0.5
    hid = cv2.remap(k, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderValue=1)
    return a, ok & (hid < 0.5)
