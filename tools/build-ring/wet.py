"""What the track's surface is like, in a picture laid out like the strips of the light map but four times as coarse:
  red    how wet it is: 0 dry | 128 a closed film of water | above: water stands (see tools/build-town/water.py)
  green  how bright the asphalt is, from the aerial photo: 128 = as usual; patches and new asphalt are darker
  blue   where the verge has no grass (more than 128)

    wet.py               writes work/floor.npy
"""
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from lap import ACROSS, HEIGHT, INNER, INNER_TEXELS, MARGIN, OUTER_TEXELS, RAMP, ROWS, STRIP, WIDTH, lap
from survey import WORK

sys.path.insert(1, sys.path[0] + "/../build-town")
from water import noise, smooth  # noqa: E402

COARSE = 4
STANDS, WET = 0.055, 0.42  # these shares of the track are under water, and at least a little wet


def main():
    clock = time.time()
    L, V = lap(), np.load(WORK + "/verge.npz")
    sun = np.load(WORK + "/light_map.npy")
    n = L.n
    texel = (np.arange(WIDTH // COARSE) + 0.5) * COARSE
    aside = (np.arange(2 * STRIP // COARSE) + 0.5) * COARSE - STRIP
    left = np.where(np.abs(aside) < INNER * INNER_TEXELS, aside / INNER_TEXELS, np.sign(aside) * (INNER + (np.abs(aside) - INNER * INNER_TEXELS) / OUTER_TEXELS))
    s = (np.arange(ROWS)[:, None] * n / ROWS + (texel[None] - MARGIN) * n / ROWS / (WIDTH - 2 * MARGIN)).ravel() % n
    A, U = np.meshgrid(s, left, indexing="ij")
    X, Y = np.moveaxis(L.place(A, U), -1, 0)
    half = L.pick(L.half, s)[:, None]

    def look(picture, metres, shift):
        k = picture.shape[0]
        return map_coordinates(picture, [(Y / metres + shift) % 1 * k, (X / metres + shift * 1.7) % 1 * k], order=1, mode="grid-wrap")

    wide, fine = noise(256, 5, (2, 5, 11, 24)), noise(256, 6, (4, 9, 20))
    f = 0.62 * look(wide, 60.0, 0.21) + 0.26 * look(wide, 21.0, 0.37) + 0.12 * look(fine, 13.0, 0.6)
    rut = np.exp(-(((np.abs(np.abs(U) - 1.1) - 0.78) / 0.40) ** 2))  # nearly all drive in the middle
    # water runs off where the track is steep, along it or across it, and collects at the lower edge
    slope = np.abs(gaussian_filter1d((np.roll(L.z, -4) - np.roll(L.z, 4)) / 8, 6, mode="wrap"))
    fall = gaussian_filter1d((L.aside(np.arange(n), L.half * 0.8) - L.aside(np.arange(n), -L.half * 0.8)) / (1.6 * L.half), 6, mode="wrap")
    flat = 1 - smooth(0.018, 0.060, np.hypot(L.pick(slope, s), 0.7 * L.pick(fall, s)))[:, None]
    low = smooth(1.8, 0.1, half - np.abs(U)) * (np.sign(U) == -np.sign(L.pick(fall, s))[:, None]) * smooth(0.012, 0.03, np.abs(L.pick(fall, s)))[:, None]
    strips = sun[: 2 * STRIP * ROWS].reshape(ROWS, len(left), COARSE, len(texel), COARSE).mean((2, 4)) / 255.0
    shade = 1 - gaussian_filter(strips, (0, 3, 6)).transpose(0, 2, 1).reshape(len(s), len(left))
    f = f + 0.045 * rut + 0.16 * low * look(fine, 23.0, 0.8) + 0.12 * shade - 0.17 * (1 - flat)
    road = np.abs(U) < half
    dry, stands = np.quantile(f[road], (1 - WET, 1 - STANDS))
    w = np.clip((f - dry) / (stands - dry) * 0.5, 0, 1) * (1 - smooth(11.5, 14.0, np.abs(U)))
    grid = lambda v: map_coordinates(v, [A, np.clip((U - ACROSS[0]) / 0.5, 0, len(ACROSS) - 1)], order=1, mode="nearest")
    wrap = lambda v: np.concatenate([v, v[:1]])
    bright = np.clip(0.5 * grid(wrap(V["light"])) + 0.035 * (look(fine, 31.0, 0.3) - 0.5), 0.30, 0.72)
    out = np.zeros((HEIGHT // COARSE, len(texel), 3), np.uint8)
    out[..., 1:] = 128, 255
    for j, v in enumerate((w, bright, grid(wrap(V["bare"])))):
        v = np.round(np.clip(v, 0, 1) * 255).astype(np.uint8).reshape(ROWS, len(texel), len(left)).transpose(0, 2, 1)
        out[: v.shape[0] * v.shape[1], :, j] = v.reshape(-1, len(texel))
    np.save(WORK + "/floor.npy", out)
    print("floor: %d x %d, %.0f %% of the track under water, %.0f %% wet, asphalt %.2f to %.2f of the usual; %.0f s" % (
        out.shape[1], out.shape[0], (w[road] > 0.5).mean() * 100, (w[road] > 0.02).mean() * 100, *(np.percentile(bright[road], (2, 98)) * 2), time.time() - clock))


if __name__ == "__main__":
    main()
