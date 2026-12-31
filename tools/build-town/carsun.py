"""How much of the sun reaches the upper half of a car, UP metres above the road, wherever it drives.

The light map says it for the road itself. When the sun is low, the light that meets a car's roof comes down on the road many
metres beside the car, often behind the next house, so that the road there says nothing. This is a picture of its own: the lap
rolled out in rows, as in the light map, but coarser.
"""

import numpy as np

import rays

UP = 1.1  # m above the road (CAR_UP in Car.hlsl)
HALF, TEXELS = 18, 2.25  # half a row in texels; texels per metre across the road (LapFile.cs)
WIDTH, MARGIN = 4096, 48  # texels; at both ends of a row the lap already goes on
WAYS = 8


def rows(length):
    return int(np.ceil(length * 2.1 / (WIDTH - 2 * MARGIN)))


def metres(length):
    """The metre of the lap of each column of each row, and how many metres a column is."""
    n = rows(length)
    step = length / n / (WIDTH - 2 * MARGIN)
    return (np.arange(n)[:, None] * length / n + (np.arange(WIDTH) + 0.5 - MARGIN) * step) % length, step


def sun(R, point, s, step):
    """The share of the sun over the road at the metres s, from right to left: (2 * HALF, len(s)). point(s, left): places on the road."""
    left = ((np.arange(2 * HALF) + 0.5 - HALF) / TEXELS)[:, None]
    out = np.zeros((2 * HALF, len(s)))
    for way, (i, j) in zip(rays.sun_ways(WAYS), rays.spread(WAYS) - 0.5):
        at = (point(s[None] + i * step, left + j / TEXELS) + np.array([0, 0, UP])).reshape(-1, 3).astype(np.float32)
        out += R.free(at, np.broadcast_to(way, at.shape)).reshape(out.shape)
    return np.round(out / WAYS * 255).astype(np.uint8)
