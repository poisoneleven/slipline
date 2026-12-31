"""The calculated sky as the game takes it: colours for the screen instead of light, clouds and clear air apart.

    pack.py <folder with sky.npz> <out folder>

sky-clouds.png: the clouds, two halves of 180 degrees above each other (from north over east to south, and on), colours already
multiplied by how much they hide; sky-air.png: the air without clouds, from the sun's direction half way round.
"""

import sys
import numpy as np
from PIL import Image

KNEE, SLOPE, FILM, PAD = 0.62, 0.24, 1.12, 8
TINT = np.array([1.0, 0.975, 1.03])


def film(L, clear):
    """Light as the eye takes it in: around the sun the air is fifty times brighter than elsewhere, and the eye adapts to that,
    direction by direction. clear: the air there without clouds."""
    m = np.maximum((clear * TINT).max(-1, keepdims=True), 1e-6)
    return 1 - np.exp(-FILM * np.maximum(L, 0) * TINT * np.where(m > KNEE, KNEE * (m / KNEE) ** SLOPE / m, 1))


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-6) ** (1 / 2.4) - 0.055)


def main():
    Z = np.load(sys.argv[1] + "/sky.npz")
    out = sys.argv[2]
    C, A, S, k = Z["clouds"], Z["clear"], Z["S"], float(Z["expose"])
    H, W = C.shape[:2]
    from scipy.ndimage import map_coordinates

    fh, fw = A.shape[:2]
    y = (np.arange(H) + 0.5) / H * (fh - 1)
    x = (np.arange(W) + 0.5) / W * fw
    Y, X = np.meshgrid(y, x, indexing="ij")
    clear = np.stack([map_coordinates(A[..., i], [Y, X], order=1, mode="grid-wrap") for i in range(3)], -1)
    a = np.clip(C[..., 3:], 0, 1)
    T0 = film(clear * k, clear * k)
    T = film((clear * (1 - a) + C[..., :3]) * k, clear * k)
    P = np.clip(T - (1 - a) * T0, 0, 1)
    I = np.concatenate([srgb(P), a], -1) * 255
    # each half gets a little of the other at both ends, or its edge would show
    h = W // 2
    inner = h - 2 * PAD
    halves = []
    for s in (0, 1):
        x = (s * h + (np.arange(h) + 0.5 - PAD) / inner * h) - 0.5
        i = np.floor(x).astype(int)
        f = (x - i)[None, :, None]
        J = I.astype(np.float32)
        halves.append(J[:, i % W] * (1 - f) + J[:, (i + 1) % W] * f)
    J = np.concatenate([q[::-1] for q in halves[::-1]], 0)  # the first picture's rows count from below in the game
    Image.fromarray(np.clip(J + 0.5, 0, 255).astype(np.uint8), "RGBA").save(out + "/sky-clouds.png")
    # clear air: the same on both sides of the sun
    az = np.arctan2(S[0], S[1]) % (2 * np.pi)
    n, m = 128, 64
    u = (np.arange(n) + 0.5) / n * np.pi
    v = (np.arange(m) + 0.5) / m
    X = ((az + u) / (2 * np.pi) * fw) % fw
    Y, X = np.meshgrid(v * (fh - 1), X, indexing="ij")
    q = np.stack([map_coordinates(A[..., i], [Y, X], order=1, mode="grid-wrap") for i in range(3)], -1)
    Image.fromarray(np.clip(srgb(film(q * k, q * k))[::-1] * 255 + 0.5, 0, 255).astype(np.uint8), "RGB").save(out + "/sky-air.png")
    print(J.shape, "hidden by clouds %.0f %%" % (100 * a[:, :, 0].mean()))


if __name__ == "__main__":
    main()
