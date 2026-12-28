"""How high up the air next to the lap lies in the shade (volumetric light).

The sun comes from one side only, and nothing in the town moves. So the air is divided into rays of the sun, one for each texel.
Below the first roof or leaf that a ray meets on its way down lies shade, above it light: one height says it all.
A ray's texel is where the ray crosses the level z = LEVEL, so rays that lie next to each other lie next to each other in the
picture. The picture is cut into tiles, and only those are kept through which one can look while driving.

    air.py work/town.bytes work/tex target/air.bytes

The file: "AIR1", then as int32 the tiles from west to east and from south to north, the west and south edge of the first one in
tiles, the texels along a tile and the number of smaller copies in it; as float32 the metres per texel, LEVEL, the height that 0
stands for and the metres up to 1. Then for each tile, row by row from the south, a uint16: 0 if it isn't kept, else its number,
from 1 on. Then the kept tiles, each with its smaller copies, as Core/Town/Eac.cs reads them.
"""
import os
import struct
import sys
import time

import numpy as np
from PIL import Image

import eac
import rays
from rays import SUN
from read import Town

TEXEL = 1.0   # m
TILE = 16     # texels
COPIES = 3    # of 16, 8 and 4 texels
TIMES = 4     # rays along a texel
SEEN = 92.0   # so far one sees light in the air (m)
TALL = 15.0   # and so high above the road
ASIDE = np.radians(21 + 32)  # half the picture's width, and how far the camera turns away from the road at most


def tiles_in_sight(town, level):
    """Tiles through which cameras on the lap look."""
    lap, n = town.lap, town.length
    m = np.arange(0, n, 4)
    a = np.linspace(-ASIDE, ASIDE, 27)
    d = np.concatenate([[0], np.arange(4, SEEN + 1, 6)])
    h = lap["heading"][m][:, None, None] + a[None, :, None]
    x = (lap["x"][m] - 8.5 * np.cos(lap["heading"][m]))[:, None, None] + np.cos(h) * d
    y = (lap["y"][m] - 8.5 * np.sin(lap["heading"][m]))[:, None, None] + np.sin(h) * d
    found = []
    for up in np.arange(-1.0, TALL + 0.1, 3.0):
        z = lap["z"][m][:, None, None] + up - level
        found.append(np.unique(np.floor(np.stack([(x - z * SUN[0] / SUN[2]).ravel(), (y - z * SUN[1] / SUN[2]).ravel()], 1) / (TILE * TEXEL)).astype(int), axis=0))
    return np.unique(np.concatenate(found), axis=0)


def main(source, textures, target):
    clock = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - clock), *a, flush=True)
    town = Town(source)
    lap = town.lap
    level = round(float(lap["z"].mean()))
    low, high = float(lap["z"].min()) - 12, float(lap["z"].max()) + 45
    tiles = tiles_in_sight(town, level)
    say("%d tiles in sight, heights %.0f to %.0f m, the lap at %.0f on average" % (len(tiles), low, high, level))
    cover = np.asarray(Image.open(os.path.join(textures, "leaf.png")).convert("RGBA"))[..., 3] > 127
    R, _, _ = rays.of_town(town, np.arange(len(town.trees)), cover)
    say("ready for rays")

    k = TILE * TIMES
    q = (np.arange(k) + 0.5) * TEXEL / TIMES
    gx, gy = np.meshgrid(q, q)  # rows go north

    def tile(a, b):
        out = np.zeros((b - a, k, k), np.float32)
        for i in range(a, b):
            x, y = tiles[i, 0] * TILE * TEXEL + gx.ravel(), tiles[i, 1] * TILE * TEXEL + gy.ravel()
            way = (high - level) / SUN[2]
            start = np.stack([x + SUN[0] * way, y + SUN[1] * way, np.full(k * k, high)], 1).astype(np.float32)
            _, far = R.first(start, np.broadcast_to(-SUN, start.shape).astype(np.float32), (high - low) / SUN[2])
            out[i - a] = (high - far * SUN[2]).reshape(k, k)
        return out

    H = np.concatenate(rays.share(tile, len(tiles), 40))
    say("%.1f million rays" % (H.size / 1e6))
    h = H.reshape(len(tiles), TILE, TIMES, TILE, TIMES).mean((2, 4))
    value = np.clip((h - low) / (high - low), 0, 1)
    parts, worst = [], 0.0
    for c in range(COPIES):
        p = value.reshape(-1, value.shape[2])  # one above the other
        packed = eac.encode(p)
        back = eac.decode(packed)
        e = np.abs(back - p) * (high - low)
        say("copy %d: %.2f m off on average, 99 %% below %.2f m" % (c, e.mean(), np.percentile(e, 99)))
        parts.append(np.asarray(packed).reshape(len(tiles), -1))
        value = value.reshape(len(tiles), value.shape[1] // 2, 2, value.shape[2] // 2, 2).mean((2, 4)) if c < COPIES - 1 else value
    west, south = tiles.min(0)
    across, along = tiles.max(0) - tiles.min(0) + 1
    index = np.zeros((along, across), np.uint16)
    index[tiles[:, 1] - south, tiles[:, 0] - west] = np.arange(1, len(tiles) + 1)
    with open(target, "wb") as f:
        f.write(b"AIR1" + struct.pack("<6i4f", across, along, west, south, TILE, COPIES, TEXEL, level, low, high - low) + index.tobytes())
        f.write(np.concatenate(parts, 1).astype(np.uint8).tobytes())
    say("%s: %.2f MB" % (os.path.basename(target), os.path.getsize(target) / 1e6))


if __name__ == "__main__":
    main(*sys.argv[1:])
