"""Cumulus clouds in 3D, built from simulated puffs of turbulent air (tools/build-smoke/sim.py): a cloud is a heap of warm bubbles
that rise from one level, where the vapour in them turns into drops. Each cloud then gets its light: how much cloud lies between
each place in it and the sun, and how open it is to the sky.

Units: km. A cloud is an array [x, y, z] of (density 0..1, optical depth towards the sun, openness upwards, openness downwards).
"""

import numpy as np
from numba import njit, prange

THICK = 42.0  # how much light a km of dense cloud takes away (exponent); in truth 20 to 100


def load(files, moments=(2, 4, 6, 8)):
    """The simulated puffs, each turned so that its middle is the array's, with its radius in cells."""
    out = []
    for f in files:
        S = np.load(f)["smoke"]
        n = S.shape[1]
        g = np.arange(n) + 0.5
        for m in moments:
            q = S[m].astype(np.float32)
            s = q.sum()
            c = [(q.sum(tuple(b for b in range(3) if b != a)) * g).sum() / s for a in range(3)]
            q = np.roll(q, [int(round(n / 2 - v)) for v in c], (0, 1, 2))
            r = np.sqrt((g[:, None] - n / 2) ** 2 + (g[None] - n / 2) ** 2)
            p = q.max(2)
            reach = np.percentile(r[p > 0.25 * q.max()], 96)
            k = int(min(n / 2, reach * 1.45))
            a = n // 2
            q = q[a - k : a + k, a - k : a + k, a - k : a + k]
            out.append((np.ascontiguousarray(q / np.percentile(q[q > 0.2 * q.max()], 80)), float(reach)))
    return out


@njit(cache=True)
def get(q, x, y, z):
    n = q.shape[0]
    if x < 0 or y < 0 or z < 0 or x >= n - 1 or y >= n - 1 or z >= n - 1:
        return 0.0
    i = int(x)
    j = int(y)
    k = int(z)
    a = x - i
    b = y - j
    c = z - k
    return ((q[i, j, k] * (1 - a) + q[i + 1, j, k] * a) * (1 - b) + (q[i, j + 1, k] * (1 - a) + q[i + 1, j + 1, k] * a) * b) * (1 - c) + (
        (q[i, j, k + 1] * (1 - a) + q[i + 1, j, k + 1] * a) * (1 - b) + (q[i, j + 1, k + 1] * (1 - a) + q[i + 1, j + 1, k + 1] * a) * b
    ) * c


@njit(cache=True, parallel=True)
def heap(D, cell, puff, reach, at, r, turn, flat, dense, soft):
    """Adds a bubble to a cloud (union). turn: a 3 x 3 rotation."""
    n = D.shape
    w = r * 1.4
    lo = [max(0, int((at[a] - w * (flat if a == 2 else 1)) / cell)) for a in range(3)]
    hi = [min(n[a], int((at[a] + w * (flat if a == 2 else 1)) / cell) + 2) for a in range(3)]
    m = puff.shape[0] / 2
    s = reach / r
    for i in prange(lo[0], hi[0]):
        for j in range(lo[1], hi[1]):
            for k in range(lo[2], hi[2]):
                x = ((i + 0.5) * cell - at[0]) * s
                y = ((j + 0.5) * cell - at[1]) * s
                z = ((k + 0.5) * cell - at[2]) * s / flat
                v = get(
                    puff,
                    turn[0, 0] * x + turn[0, 1] * y + turn[0, 2] * z + m,
                    turn[1, 0] * x + turn[1, 1] * y + turn[1, 2] * z + m,
                    turn[2, 0] * x + turn[2, 1] * y + turn[2, 2] * z + m,
                )
                v = min(max((v - 0.10) / soft, 0.0), 1.0)
                v = v * v * (3 - 2 * v) * dense
                D[i, j, k] = 1 - (1 - D[i, j, k]) * (1 - v)


G = 0.85  # droplets send light on almost straight ahead: only 1 - G of the scattering really turns it round


@njit(cache=True, parallel=True, fastmath=True)
def towards(D, cell, sun, tau):
    """How much cloud (optical depth) lies between each place and the sun."""
    n = D.shape
    for i in prange(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                t = 0.0
                far = 0.4
                for q in range(44):  # in steps that grow
                    step = 0.8 + 0.08 * q
                    x = i + sun[0] * (far + step / 2)
                    y = j + sun[1] * (far + step / 2)
                    z = k + sun[2] * (far + step / 2)
                    far += step
                    if x < 0 or y < 0 or z >= n[2] - 1 or x >= n[0] - 1 or y >= n[1] - 1:
                        break
                    t += get3(D, x, y, z) * step
                tau[i, j, k] = t * cell * THICK


@njit(cache=True, fastmath=True)
def pass_on(I, J, e, mean, c):  # light on its way through one cell: some is scattered, and what is scattered there joins it
    for q in range(3):
        out = I[q] * e + J[q] * (1 - e)
        mean[q] += 0.5 * (I[q] + out) * c
        I[q] = out


@njit(cache=True, parallel=True, fastmath=True)
def inside(D, cell, tau, turns, J):
    """The light inside a cloud after many scatterings, along six directions: from the sun (as a share of what a white wall
    facing it would send back), from the sky, from the ground."""
    n0, n1, n2 = D.shape
    e = np.empty((n0, n1, n2), np.float32)
    M = np.zeros((n0, n1, n2, 3), np.float32)
    S = np.empty((n0, n1, n2), np.float32)
    side = np.array([0.0, 0.62, 0.38])
    top = np.array([0.0, 1.0, 0.0])
    low = np.array([0.0, 0.0, 1.0])
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                e[i, j, k] = np.exp(-D[i, j, k] * THICK * (1 - G) * cell)
                S[i, j, k] = 0.25 * np.exp(-tau[i, j, k] * (1 - G))
                J[i, j, k, 0] = S[i, j, k]
                J[i, j, k, 1] = 0.5
                J[i, j, k, 2] = 0.3
    for t in range(turns):
        for i in prange(n0):
            for j in range(n1):
                for k in range(n2):
                    for q in range(3):
                        M[i, j, k, q] = 0
        for i in prange(n0):  # up and down, along y both ways
            for j in range(n1):
                I = top.copy()
                for k in range(n2 - 1, -1, -1):
                    pass_on(I, J[i, j, k], e[i, j, k], M[i, j, k], 1.0)
                I = low.copy()
                for k in range(n2):
                    pass_on(I, J[i, j, k], e[i, j, k], M[i, j, k], 1.0)
            for k in range(n2):
                I = side.copy()
                for j in range(n1):
                    pass_on(I, J[i, j, k], e[i, j, k], M[i, j, k], 1.0)
                I = side.copy()
                for j in range(n1 - 1, -1, -1):
                    pass_on(I, J[i, j, k], e[i, j, k], M[i, j, k], 1.0)
        for j in prange(n1):
            for k in range(n2):
                I = side.copy()
                for i in range(n0):
                    pass_on(I, J[i, j, k], e[i, j, k], M[i, j, k], 1.0)
                I = side.copy()
                for i in range(n0 - 1, -1, -1):
                    pass_on(I, J[i, j, k], e[i, j, k], M[i, j, k], 1.0)
        for i in prange(n0):
            for j in range(n1):
                for k in range(n2):
                    J[i, j, k, 0] = S[i, j, k] + M[i, j, k, 0] / 6
                    J[i, j, k, 1] = M[i, j, k, 1] / 6
                    J[i, j, k, 2] = M[i, j, k, 2] / 6


def shade(D, cell, sun, out):
    tau = np.empty(D.shape, np.float32)
    J = np.empty(D.shape + (3,), np.float32)
    towards(D, cell, sun, tau)
    inside(D, cell, tau, 36, J)
    out[..., 0] = D
    out[..., 1] = tau
    out[..., 2:] = J


@njit(cache=True)
def get3(q, x, y, z):
    i = int(x)
    j = int(y)
    k = int(z)
    a = x - i
    b = y - j
    c = z - k
    return ((q[i, j, k] * (1 - a) + q[i + 1, j, k] * a) * (1 - b) + (q[i, j + 1, k] * (1 - a) + q[i + 1, j + 1, k] * a) * b) * (1 - c) + (
        (q[i, j, k + 1] * (1 - a) + q[i + 1, j, k + 1] * a) * (1 - b) + (q[i, j + 1, k + 1] * (1 - a) + q[i + 1, j + 1, k + 1] * a) * b
    ) * c


def spin(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def cloud(rng, puffs, long, wide, tall, way, sun, cells=170, dense=1.0, soft=0.45, ragged=0.35):
    """One cloud: long x wide x tall (km), its long side pointing along way (radians)."""
    cell = long * 1.25 / cells
    box = (
        np.array([abs(np.cos(way)) * long + abs(np.sin(way)) * wide, abs(np.sin(way)) * long + abs(np.cos(way)) * wide, tall])
        + np.array([0.30, 0.30, 0.16]) * long**0.6 * 0.6
    )
    n = np.maximum((box / cell).astype(int), 24)
    D = np.zeros(tuple(n), np.float32)
    mid = np.array([n[0], n[1]]) * cell / 2
    c, s = np.cos(way), np.sin(way)
    foot = 0.05 * tall + 2 * cell
    count = int(np.clip(26 * (long / wide) ** 0.7, 20, 70))
    size = 0.62 * np.sqrt(wide * tall)
    for i in range(count):
        q = np.clip(rng.normal(0, 0.40), -0.95, 0.95) if i else 0.0
        p = np.clip(rng.normal(0, 0.36), -0.9, 0.9) if i else 0.0
        middle = max(1 - 0.75 * q * q - 0.6 * p * p, 0.12)
        r = size * (0.34 + 0.75 * rng.random() ** 2.2) * (0.45 + 0.55 * middle) * (1.35 if i < 3 else 1)
        u = q * long / 2
        v = p * wide / 2
        z = foot + r * rng.uniform(0.1, 0.65) + max(tall * middle - r * 1.35, 0) * rng.random() ** 1.3
        P, reach = puffs[rng.integers(len(puffs))]
        heap(D, cell, P, reach, np.array([mid[0] + c * u - s * v, mid[1] + s * u + c * v, z]), r, spin(rng), 0.8, dense * rng.uniform(0.75, 1.0), soft)
    # below the level where drops form there is no cloud: a flat, slightly ragged foot
    from scipy.ndimage import gaussian_filter, zoom

    f = zoom(gaussian_filter(rng.standard_normal((n[0] // 6 + 3, n[1] // 6 + 3)), 1.3), 6, order=1)[: n[0], : n[1]]
    f = f / f.std() * ragged * 0.10 * tall
    z = (np.arange(n[2]) + 0.5) * cell
    D *= np.clip((z[None, None] - foot - f[..., None]) / (0.10 * tall + cell), 0, 1).astype(np.float32) ** 0.8
    out = np.empty(D.shape + (5,), np.float32)
    shade(D, cell, sun, out)
    return out, cell, foot
