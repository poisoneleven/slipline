"""Where the road is still wet from the night (planar reflections).

The road mirrors what stands beside it where it is wet, most of all in puddles: Shaders/Town.hlsl. How wet it is says a picture
that is laid out like the strips of the light map (light.py), but four times as coarse:
  0 dry | 128 a closed film of water | above: water stands
Water collects in hollows, along the kerbs and in the ruts of the wheels, and runs off where the road is steep. What lies in the
sun dries first.

    water.py work/town.bytes work/light.npz target/water.png
"""
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from light import INNER, INNER_TEXELS, MARGIN, OUTER_TEXELS, ROWS, STRIP_HALF, WIDTH
from read import Town

COARSE = 4      # texels of the light map to one of the water
STANDS = 0.10   # this share of the road is under water
WET = 0.52      # and this share is at least a little wet


def noise(size, seed, scales):
    """Even noise from 0 to 1 that repeats itself without a seam: each value is as frequent as any other. The larger a hollow,
    the deeper it is."""
    r = np.random.default_rng(seed)
    z = sum(gaussian_filter(r.standard_normal((size, size)), s, mode="wrap") * s**1.95 for s in scales)
    return (np.argsort(np.argsort(z.ravel())) / (size * size - 1)).reshape(size, size)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def main(source, light, target):
    clock = time.time()
    town = Town(source)
    lap, n = town.lap, town.length
    known = np.load(light)
    rows, sun = known["rows"], known["picture"]
    # a texel of the water: which metre of the lap, how far to the left
    texel = (np.arange(WIDTH // COARSE) + 0.5) * COARSE
    aside = (np.arange(2 * STRIP_HALF // COARSE) + 0.5) * COARSE - STRIP_HALF
    left = np.where(np.abs(aside) < INNER * INNER_TEXELS, aside / INNER_TEXELS, np.sign(aside) * (INNER + (np.abs(aside) - INNER * INNER_TEXELS) / OUTER_TEXELS))
    s = (np.arange(ROWS)[:, None] * n / ROWS + (texel[None] - MARGIN) * n / ROWS / (WIDTH - 2 * MARGIN)).ravel()
    at = lambda name: np.interp(s % n, np.arange(n + 1), np.append(lap[name], lap[name][0]))
    around = lambda a, b: gaussian_filter1d(a, b, mode="wrap")
    turn = np.unwrap(np.append(lap["heading"], lap["heading"][0]))
    heading = np.interp(s % n, np.arange(n + 1), turn)
    x, y, half = at("x"), at("y"), at("half")
    X, Y = x[:, None] - np.sin(heading)[:, None] * left, y[:, None] + np.cos(heading)[:, None] * left  # (along, left)

    def look(picture, metres, shift):
        k = picture.shape[0]
        return map_coordinates(picture, [(Y / metres + shift) % 1 * k, (X / metres + shift * 1.7) % 1 * k], order=1, mode="grid-wrap")

    wide = noise(256, 5, (2, 5, 11, 24))
    fine = noise(256, 6, (4, 9, 20))
    f = 0.62 * look(wide, 60.0, 0.21) + 0.26 * look(wide, 21.0, 0.37) + 0.12 * look(fine, 13.0, 0.6)
    # ruts: two tracks on each side of the middle line, worn a little deeper
    lane = half[:, None] * 0.5
    rut = np.exp(-(((np.abs(np.abs(left)[None] - lane) - 0.78) / 0.34) ** 2)) * (np.abs(left)[None] < half[:, None])
    edge = half[:, None] - np.abs(left)[None]
    kerb = smooth(1.5, 0.15, edge) * smooth(-0.9, -0.1, edge) * look(fine, 23.0, 0.8)
    height = np.append(lap["z"], lap["z"][0])
    steep = np.abs(around((np.roll(lap["z"], -4) - np.roll(lap["z"], 4)) / 8, 6))
    flat = 1 - smooth(0.018, 0.055, np.interp(s % n, np.arange(n + 1), np.append(steep, steep[0])))[:, None]
    strips = np.stack([sun[r - STRIP_HALF : r + STRIP_HALF].reshape(len(aside), COARSE, len(texel), COARSE).mean((1, 3)) for r in rows]) / 255.0
    shade = 1 - gaussian_filter(strips, (0, 3, 6)).transpose(0, 2, 1).reshape(len(s), len(left))
    f = f + 0.045 * rut + 0.20 * kerb + 0.10 * shade - 0.16 * (1 - flat)
    road = np.abs(left)[None] < half[:, None]
    dry, stands = np.quantile(f[road], (1 - WET, 1 - STANDS))
    w = np.clip((f - dry) / (stands - dry) * 0.5, 0, 1) * (1 - smooth(11.5, 14.0, np.abs(left)))[None]
    out = np.zeros((int(np.ceil((rows[-1] + STRIP_HALF) / COARSE / 16)) * 16, len(texel)), np.uint8)
    strip = np.round(w * 255).astype(np.uint8).reshape(ROWS, len(texel), len(left)).transpose(0, 2, 1)
    for r, part in zip(rows, strip):
        out[(r - STRIP_HALF) // COARSE : (r + STRIP_HALF) // COARSE] = part
    Image.fromarray(out[::-1]).save(target, optimize=True)  # the first row of a picture is its upper edge
    print("water: %d x %d, %.0f %% of the road under water, %.0f %% wet; %.0f s" % (out.shape[1], out.shape[0], (w[road] > 0.5).mean() * 100, (w[road] > 0.02).mean() * 100, time.time() - clock))


if __name__ == "__main__":
    main(*sys.argv[1:4])
