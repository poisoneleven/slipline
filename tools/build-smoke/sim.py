"""A puff of smoke, simulated in 3D: turbulent air that carries smoke along (Navier-Stokes, incompressible, periodic box).

    sim.py <out.npz> <cells> <seed> [key=value ...]

The air moves by itself for the whole time; nothing is drawn by hand. Each kept moment holds how dense the smoke is.
"""

import os
import sys
import time

import numpy as np
import scipy.fft as fft
from numba import njit, prange, set_num_threads

CORES = int(os.environ.get("OMP_NUM_THREADS", 4))
set_num_threads(CORES)
F = np.float32


@njit(parallel=True, fastmath=True, cache=True)
def back(u, v, w, dt, X, Y, Z):
    """Where the air in each cell came from (midpoint rule)."""
    n = u.shape[0]
    far = 4 * n
    wrap = np.arange(9 * n) % n
    for i in prange(n):
        for j in range(n):
            for k in range(n):
                x = i - 0.5 * dt * u[i, j, k]
                y = j - 0.5 * dt * v[i, j, k]
                z = k - 0.5 * dt * w[i, j, k]
                xi = int(np.floor(x))
                yi = int(np.floor(y))
                zi = int(np.floor(z))
                a = x - xi
                b = y - yi
                c = z - zi
                x0 = wrap[xi + far]
                y0 = wrap[yi + far]
                z0 = wrap[zi + far]
                x1 = wrap[xi + far + 1]
                y1 = wrap[yi + far + 1]
                z1 = wrap[zi + far + 1]
                w00 = (1 - a) * (1 - b)
                w01 = (1 - a) * b
                w10 = a * (1 - b)
                w11 = a * b
                d = 1 - c
                X[i, j, k] = i - dt * (
                    w00 * (u[x0, y0, z0] * d + u[x0, y0, z1] * c)
                    + w01 * (u[x0, y1, z0] * d + u[x0, y1, z1] * c)
                    + w10 * (u[x1, y0, z0] * d + u[x1, y0, z1] * c)
                    + w11 * (u[x1, y1, z0] * d + u[x1, y1, z1] * c)
                )
                Y[i, j, k] = j - dt * (
                    w00 * (v[x0, y0, z0] * d + v[x0, y0, z1] * c)
                    + w01 * (v[x0, y1, z0] * d + v[x0, y1, z1] * c)
                    + w10 * (v[x1, y0, z0] * d + v[x1, y0, z1] * c)
                    + w11 * (v[x1, y1, z0] * d + v[x1, y1, z1] * c)
                )
                Z[i, j, k] = k - dt * (
                    w00 * (w[x0, y0, z0] * d + w[x0, y0, z1] * c)
                    + w01 * (w[x0, y1, z0] * d + w[x0, y1, z1] * c)
                    + w10 * (w[x1, y0, z0] * d + w[x1, y0, z1] * c)
                    + w11 * (w[x1, y1, z0] * d + w[x1, y1, z1] * c)
                )


@njit(parallel=True, fastmath=True, cache=True)
def carry(q, X, Y, Z, out):
    """The value that was there, by cubic interpolation, never beyond its neighbours: keeps fine curls."""
    n = q.shape[0]
    far = 4 * n
    wrap = np.arange(9 * n) % n
    for i in prange(n):
        wx = np.empty(4, np.float32)
        wy = np.empty(4, np.float32)
        wz = np.empty(4, np.float32)
        for j in range(n):
            for k in range(n):
                x = X[i, j, k]
                y = Y[i, j, k]
                z = Z[i, j, k]
                xi = int(np.floor(x))
                yi = int(np.floor(y))
                zi = int(np.floor(z))
                a = x - xi
                b = y - yi
                c = z - zi
                for t, W in ((a, wx), (b, wy), (c, wz)):
                    t2 = t * t
                    t3 = t2 * t
                    W[0] = -0.5 * t + t2 - 0.5 * t3
                    W[1] = 1 - 2.5 * t2 + 1.5 * t3
                    W[2] = 0.5 * t + 2 * t2 - 1.5 * t3
                    W[3] = -0.5 * t2 + 0.5 * t3
                s = 0.0
                lo = 1e9
                hi = -1e9
                for p in range(4):
                    xp = wrap[xi + far + p - 1]
                    sy = 0.0
                    for r in range(4):
                        row = q[xp, wrap[yi + far + r - 1]]
                        q0 = row[wrap[zi + far - 1]]
                        q1 = row[wrap[zi + far]]
                        q2 = row[wrap[zi + far + 1]]
                        q3 = row[wrap[zi + far + 2]]
                        sy += wy[r] * (q0 * wz[0] + q1 * wz[1] + q2 * wz[2] + q3 * wz[3])
                        if 0 < p < 3 and 0 < r < 3:
                            lo = min(lo, q1, q2)
                            hi = max(hi, q1, q2)
                    s += wx[p] * sy
                out[i, j, k] = min(max(s, lo), hi)


def main():
    out, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    P = dict(steps=64, keep=16, first=5, dt=1.0, speed=1.6, curl=0.06, rise=0.012, radius=0.125, rough=0.55, slope=1.45, eddy=3.4, steep=0.6)
    P.update({k: float(v) for k, v in (a.split("=") for a in sys.argv[4:])})
    rng = np.random.default_rng(seed)
    g = (np.arange(n) - n / 2 + 0.5) / n
    kx = fft.fftfreq(n, 1 / n).astype(F)[:, None, None]
    ky = fft.fftfreq(n, 1 / n).astype(F)[None, :, None]
    kz = fft.rfftfreq(n, 1 / n).astype(F)[None, None, :]
    k2 = kx * kx + ky * ky + kz * kz
    k2[0, 0, 0] = 1
    K = np.sqrt(k2)
    f3 = lambda a: fft.rfftn(a, workers=CORES)
    i3 = lambda a: fft.irfftn(a, s=(n, n, n), workers=CORES).astype(F)

    def noise(lo, slope):
        return i3(f3(rng.standard_normal((n, n, n), F)) * np.where(K < lo, (K / lo) ** 2, (K / lo) ** -slope).astype(F))

    # smoke: a ball with lumps on lumps
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij", sparse=True)
    r = np.sqrt(X * X + Y * Y + (Z + 0.10) ** 2).astype(F)
    lump = noise(3.5, 2.0 + P["slope"])
    lump /= lump.std()
    s = 1 - r / P["radius"] / np.maximum(1 + P["rough"] * 0.42 * lump, 0.35)
    q = np.clip(s * 5, 0, 1).astype(F)
    q = q * q * (3 - 2 * q)
    # air: turbulence of all sizes, strongest where the smoke is
    V = [noise(P["eddy"], 1.83 + P["steep"]) for _ in range(3)]
    near = np.exp(-((r / (P["radius"] * 1.5)) ** 2)).astype(F)
    V = [a * near for a in V]

    def project(V):
        A = [f3(a) for a in V]
        d = (kx * A[0] + ky * A[1] + kz * A[2]) / k2
        return [i3(a - k * d) for a, k in zip(A, (kx, ky, kz))]

    V = project(V)
    size = np.sqrt(sum((a * a) for a in V))[r < P["radius"] * 1.2].mean()
    u0 = P["speed"] * n / 128
    V = [a * (u0 / size) for a in V]
    B = [np.empty((n, n, n), F) for _ in range(3)]
    new = [np.empty((n, n, n), F) for _ in range(4)]
    steps, keep = int(P["steps"]), int(P["keep"])
    first = int(P["first"])
    at = np.unique(np.round(first + (np.arange(keep) / (keep - 1)) ** 1.35 * (steps - first)).astype(int))
    kept, t0 = {}, time.time()
    for step in range(steps + 1):
        if step in at:
            kept[step] = q.astype(np.float16).copy()
            print(step, "mass %.0f" % q.sum(), "most %.2f" % q.max(), "fastest %.1f" % max(abs(a).max() for a in V), "%.0f s" % (time.time() - t0), flush=True)
        if step == steps:
            break
        back(*V, F(P["dt"]), *B)
        for a, b in zip(V + [q], new):
            carry(a, *B, b)
        old = V + [q]
        V, q = new[:3], new[3]
        new = old
        V[2] += F(P["rise"] * n / 128 * P["dt"]) * q  # warm smoke rises
        if P["curl"] > 0:  # vorticity confinement: gives back the small curls that the coarse grid swallows
            d = lambda a, x: 0.5 * (np.roll(a, -1, x) - np.roll(a, 1, x))
            W = [d(V[2], 1) - d(V[1], 2), d(V[0], 2) - d(V[2], 0), d(V[1], 0) - d(V[0], 1)]
            m = np.sqrt(W[0] ** 2 + W[1] ** 2 + W[2] ** 2)
            G = [d(m, x) for x in range(3)]
            l = np.sqrt(G[0] ** 2 + G[1] ** 2 + G[2] ** 2) + 1e-5
            G = [a / l for a in G]
            e = F(P["curl"] * P["dt"])
            V[0] += e * (G[1] * W[2] - G[2] * W[1])
            V[1] += e * (G[2] * W[0] - G[0] * W[2])
            V[2] += e * (G[0] * W[1] - G[1] * W[0])
        V = project(V)
    np.savez(out, smoke=np.stack([kept[a] for a in at]), at=at, **{"p_" + k: v for k, v in P.items()})
    print("done %.0f s" % (time.time() - t0))


main()
