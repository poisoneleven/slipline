"""What stands beside the road, as the paint and the windows of a car mirror it.

While a car drives by, houses and trees glide over its paint. Drawing the town once more for that in every frame would take far too
long. So a picture of it is made beforehand, like a scroll: the lap rolled out in rows, and for each place on it what is seen from
UP metres above the middle of the road all around, straight across it. From below, a row goes from the road under one's feet to the
right, over the sky, and down again on the left; near the horizon it is drawn largest. Colours are half as bright as in truth, and
already multiplied by alpha, which says how much is there at all; the rest is sky. A second, coarser picture says how far away that
is. With both, Shaders/Beside.hlsl finds what a ray meets that leaves the car in any direction: the farther something is away, the
farther ahead of the car it is met.

    beside.py work/town.bytes work/tex work/light.npz target/beside.png target/beside-far.png
"""

import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

import rays

UP = 1.0  # m above the middle of the road: from here
WIDTH, MARGIN = 4096, 32  # texels; at both ends of a row the lap already goes on
COARSE = 4  # texels of the picture to one of the distances
NEAR, REACH = 0.8, 128.0  # m; 0 stands for NEAR, 255 for so many times that, evenly in octaves (BesideFar in Beside.hlsl)
OPEN = 60.0  # m: this far away the sky is met
SMOOTH = 9.0  # m along the lap over which the distances are evened out
WAYS = 6  # rays for each texel
ROWS, HIGH = 4, 256  # of the town's picture: rows, and texels in each


def metres(length, rows):
    """The metre of the lap of each column of each row, one after the other, and how many metres a column is."""
    step = length / rows / (WIDTH - 2 * MARGIN)
    return ((np.arange(rows)[:, None] * length / rows + (np.arange(WIDTH) + 0.5 - MARGIN) * step) % length).ravel(), step


def across(w):
    """Where a row looks at the height w (0 to 1): to the right (1) or to the left (-1), and the sine of the angle above the horizon."""
    return np.where(w < 0.5, 1.0, -1.0), np.clip(np.where(w < 0.5, 4 * w - 1, 3 - 4 * w), -1, 1)


def look(seen, place, s, step, high, pool=True):
    """What is seen from the metres s of the lap: (high, len(s), 6): colour times alpha, alpha, octaves of the distance, how much they
    count. seen(eye, d) gives colour, whether there is anything, and how far away; place(s) the middle of the road, and its heading."""

    def piece(a, b):
        out = np.zeros((b - a, high, 6), np.float32)
        for i, j in rays.spread(WAYS):
            at, heading = place(s[a:b] + (i - 0.5) * step)
            side, up = across((np.arange(high) + j) / high)
            right = np.stack([np.sin(heading), -np.cos(heading), np.zeros(b - a)], 1)
            d = right[:, None] * (side * np.sqrt(1 - up * up))[None, :, None] + np.array([0, 0, 1.0]) * up[None, :, None]
            eye = np.broadcast_to((at + np.array([0, 0, UP]))[:, None], d.shape).reshape(-1, 3).astype(np.float32)
            c, met, far = seen(eye, d.reshape(-1, 3).astype(np.float32))
            q = np.concatenate([c * met[:, None], met[:, None], (np.log2(np.maximum(far, 0.1)) * met)[:, None], met[:, None]], 1)
            out += q.reshape(b - a, high, 6)
        return out / WAYS

    parts = rays.share(piece, len(s), 48) if pool else [piece(a, min(a + 48, len(s))) for a in range(0, len(s), 48)]
    return np.concatenate(parts).transpose(1, 0, 2)


def far_away(got):
    """The distances (m) as coarse as they are kept, for one row. Over a wall that ends, the sky is as far away as if it went on."""
    high, wide = got.shape[0] // COARSE, got.shape[1] // COARSE
    k = got.reshape(high, COARSE, wide, COARSE, 6).mean((1, 3))
    there = k[..., 5] > 0.12
    far = np.where(there, 2.0 ** (k[..., 4] / np.maximum(k[..., 5], 1e-6)), 0)
    flat = np.maximum(np.sqrt(1 - across((np.arange(high) + 0.5) / high)[1] ** 2), 0.05)
    for side in (range(high // 2), range(high - 1, high // 2 - 1, -1)):  # from the road up to the sky, on the right, on the left
        wall = np.full(wide, OPEN)
        for i in side:
            wall = np.where(there[i], np.minimum(far[i] * flat[i], OPEN), wall)
            far[i] = np.where(there[i], far[i], wall / flat[i])
    return far


def distances(rows, step):
    """The distances of all rows as bytes, evened out along the lap: a ray that runs almost along the road is followed in few steps,
    and must not jump to and fro between a wall and a gap."""
    ends = MARGIN // COARSE
    v = [np.log2(np.clip(far_away(r), NEAR, NEAR * REACH) / NEAR) / np.log2(REACH) for r in rows]
    lap = np.concatenate([r[:, ends:-ends] for r in v], 1)
    lap = gaussian_filter1d(gaussian_filter1d(lap, SMOOTH / step / COARSE, axis=1, mode="wrap"), 0.7, axis=0, mode="nearest")
    each = lap.shape[1] // len(rows)
    out = [np.take(lap, np.arange(k * each - ends, (k + 1) * each + ends), axis=1, mode="wrap") for k in range(len(rows))]
    return np.round(np.concatenate(out) * 255).astype(np.uint8)


def painted(got):
    """The colours as a screen shows them, half as bright, and alpha: bytes, the lowest line first."""
    from look import srgb

    return np.round(np.concatenate([srgb(got[..., :3] / 2), got[..., 3:4]], -1) * 255).astype(np.uint8)


def main(source, textures, light, target, far):
    from look import Look

    clock = time.time()
    L = Look(source, textures, light)
    lap, n = L.town.lap, L.town.length
    turn = np.unwrap(np.append(lap["heading"], lap["heading"][0]))

    def place(s):
        at = lambda v: np.interp(s % n, np.arange(n + 1), v)
        return np.stack([at(np.append(lap[k], lap[k][0])) for k in "xyz"], 1), at(turn)

    s, step = metres(n, ROWS)
    got = look(L.seen, place, s, step, HIGH)
    rows = [got[:, k * WIDTH : (k + 1) * WIDTH] for k in range(ROWS)]
    print(
        "%4.0f s  %d x %d, %.2f texels a metre; %.0f %% sky; brightest %.2f, 99 %% below %.2f"
        % (time.time() - clock, WIDTH, ROWS * HIGH, 1 / step, 100 * (1 - got[..., 3].mean()), got[..., :3].max(), np.percentile(got[..., :3].max(2), 99))
    )
    Image.fromarray(np.concatenate([painted(r) for r in rows])[::-1]).save(target, optimize=True)
    Image.fromarray(distances(rows, step)[::-1]).save(far, optimize=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
