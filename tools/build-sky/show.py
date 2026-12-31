"""Shows the sky from the game's own two pictures, as its camera and its last step (Picture.hlsl) show it.

show.py <folder with the pictures> <out.png> azimuth,height,angle[,width,height] ...
"""

import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

F = sys.argv[1]
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
C = np.asarray(Image.open(F + "/sky-clouds.png"))[::-1].astype(np.float32) / 255
A = lin(np.asarray(Image.open(F + "/sky-air.png"))[::-1].astype(np.float32) / 255)
C = np.concatenate([lin(C[..., :3]), C[..., 3:]], -1)
BEND = 3.0
PAD = 8
out = []
SUN = np.radians([248.0, 15.0])


def graded(c):
    c = c * 1.08
    x = np.minimum(c, 0.7) + 0.3 * (1 - np.exp(np.minimum(0.7 - c, 0) / 0.3))
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055)
    s = s + (s * s * (3 - 2 * s) - s) * 0.2
    l = (s * np.array([0.2126, 0.7152, 0.0722])).sum(-1, keepdims=True)
    d = 1 - l
    return np.clip(l + (s - l) * 1.14 + d * d * np.array([-0.014, 0.004, 0.026]) + l * np.sqrt(np.maximum(l, 0)) * np.array([0.030, 0.012, -0.028]), 0, 1)


H, W = C.shape[0] // 2, C.shape[1]
for a in sys.argv[3:]:
    p = [float(v) for v in a.split(",")]
    az, el, fov = np.radians(p[:3])
    w, h = (int(p[3]), int(p[4])) if len(p) > 3 else (430, 430)
    t = np.tan(fov / 2)
    x = (np.arange(w) + 0.5 - w / 2) / (h / 2) * t
    y = -(np.arange(h) + 0.5 - h / 2) / (h / 2) * t
    X, Y = np.meshgrid(x, y)
    f = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    r = np.array([np.cos(az), -np.sin(az), 0])
    u = np.cross(r, f)
    D = f + X[..., None] * r + Y[..., None] * u
    D /= np.linalg.norm(D, axis=-1, keepdims=True)
    e = np.maximum(np.arcsin(D[..., 2]), 0)
    q = np.arctan2(D[..., 0], D[..., 1]) / (2 * np.pi) % 1
    v = 1 - (1 - e / (np.pi / 2)) ** BEND
    s = (q >= 0.5).astype(int)
    col = PAD + (q * 2 - s) * (W - 2 * PAD) - 0.5
    row = np.clip(v * H - 0.5, 0, H - 1) + s * H
    c = np.stack([map_coordinates(C[..., i], [row, col], order=1) for i in range(4)], -1)
    g = np.abs((q * 2 * np.pi - SUN[0] + np.pi) % (2 * np.pi) - np.pi) / np.pi * A.shape[1] - 0.5
    sky = np.stack(
        [map_coordinates(A[..., i], [np.clip(v * A.shape[0] - 0.5, 0, A.shape[0] - 1), np.clip(g, 0, A.shape[1] - 1)], order=1) for i in range(3)], -1
    )
    S = np.array([np.sin(SUN[0]) * np.cos(SUN[1]), np.cos(SUN[0]) * np.cos(SUN[1]), np.sin(SUN[1])])
    mu = np.clip((D * S).sum(-1), -1, 1)
    ang = np.degrees(np.arccos(mu))
    disc = np.clip((0.62 - ang) / 0.1, 0, 1)
    sky = sky + (disc * 6 + 0.35 * np.exp(-((ang / 1.6) ** 1.2)) + 0.12 * np.exp(-ang / 7))[..., None] * np.array([1, 0.85, 0.6])
    L = sky * (1 - c[..., 3:]) + c[..., :3]
    L = np.where(D[..., 2:] < -0.003, np.array([0.07, 0.08, 0.055]), L)
    out.append(graded(L))
h = max(o.shape[0] for o in out)
I = np.concatenate([np.pad(o, ((0, h - o.shape[0]), (0, 6), (0, 0)), constant_values=1) for o in out], 1)
Image.fromarray((I * 255 + 0.5).astype(np.uint8)).save(sys.argv[2])
print(I.shape)
