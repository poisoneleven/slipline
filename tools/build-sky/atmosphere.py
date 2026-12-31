"""How sunlight goes through the air, and how bright and in what colour the clear sky shines (red, green, blue; linear).

Light is scattered by the air itself, by haze near the ground, and taken away by ozone high up; what is scattered several
times is added as Hillaire 2020 does it. Lengths in km. Brightness: the sun outside of the air sends 1 through each square metre.
"""

import numpy as np
from numba import njit, prange

GROUND, TOP = 6360.0, 6460.0
AIR, AIR_H = np.array([5.802e-3, 13.558e-3, 33.1e-3]), 8.0
HAZE_H, HAZE_G, HAZE_WHITE = 1.2, 0.76, 0.94
OZONE = np.array([0.650e-3, 1.881e-3, 0.085e-3])
SOIL = np.array([0.16, 0.17, 0.12])  # what the land throws back


def haze(depth):
    """Scattering of haze at the ground, for an optical depth (550 nm) of all the haze above; more for blue than for red."""
    return depth / HAZE_H * (np.array([680.0, 550.0, 440.0]) / 550.0) ** -1.2


@njit(cache=True)
def _dense(h):
    return np.exp(-h / 8.0), np.exp(-h / 1.2), max(0.0, 1.0 - abs(h - 25.0) / 15.0)


@njit(cache=True)
def _out(r, mu):
    """How far it is to the edge of the air, or to the ground (negative)."""
    d = r * r * (mu * mu - 1) + GROUND * GROUND
    if mu < 0 and d >= 0 and r > GROUND - 1e-6:
        return -(-r * mu - np.sqrt(d))
    return -r * mu + np.sqrt(max(r * r * (mu * mu - 1) + TOP * TOP, 0.0))


@njit(cache=True)
def through(h, mu, HAZE, n=60):
    """Share of light that gets through the air from outside to height h; mu: sine of its height above the horizon."""
    r = GROUND + h
    far = _out(r, mu)
    if far <= 0:
        return np.zeros(3)
    a = b = c = 0.0
    for i in range(n):  # finer steps near the start
        t0 = (i / n) ** 2 * far
        t1 = ((i + 1) / n) ** 2 * far
        t = 0.5 * (t0 + t1)
        x, y, z = _dense(np.sqrt(r * r + t * t + 2 * r * mu * t) - GROUND)
        w = t1 - t0
        a += x * w
        b += y * w
        c += z * w
    return np.exp(-(AIR * a + HAZE / HAZE_WHITE * b + OZONE * c))


@njit(cache=True)
def phases(c):
    g = HAZE_G
    return 3 / (16 * np.pi) * (1 + c * c), 3 / (8 * np.pi) * (1 - g * g) * (1 + c * c) / ((2 + g * g) * (1 + g * g - 2 * g * c) ** 1.5)


@njit(cache=True, parallel=True)
def table(HAZE, nh=48, nm=128):
    T = np.zeros((nh, nm, 3))
    for i in prange(nh):
        for j in range(nm):
            T[i, j] = through(
                (i / (nh - 1)) ** 2 * (TOP - GROUND) * 0.999,
                (j / (nm - 1)) * 2 - 1 if False else np.sign(j / (nm - 1) * 2 - 1) * (j / (nm - 1) * 2 - 1) ** 2,
                HAZE,
            )
    return T


@njit(cache=True)
def look(T, h, mu):
    nh, nm = T.shape[0], T.shape[1]
    y = np.sqrt(min(max(h, 0.0) / ((TOP - GROUND) * 0.999), 1.0)) * (nh - 1)
    x = (np.sign(mu) * np.sqrt(abs(mu)) + 1) * 0.5 * (nm - 1)
    i = min(int(y), nh - 2)
    j = min(max(int(x), 0), nm - 2)
    f = y - i
    g = min(max(x - j, 0.0), 1.0)
    return (T[i, j] * (1 - g) + T[i, j + 1] * g) * (1 - f) + (T[i + 1, j] * (1 - g) + T[i + 1, j + 1] * g) * f


@njit(cache=True, parallel=True)
def again(T, HAZE, nh=20, nm=32):
    """Light that has been scattered more than once, by height and by the sun's height."""
    M = np.zeros((nh, nm, 3))
    k = 64
    for i in prange(nh):
        h = (i / (nh - 1)) ** 2 * (TOP - GROUND) * 0.98 + 0.01
        r = GROUND + h
        for j in range(nm):
            s = j / (nm - 1) * 2 - 1
            s = np.sign(s) * s * s
            sx = np.sqrt(1 - s * s)
            L = np.zeros(3)
            F = np.zeros(3)
            for d in range(k):
                z = 1 - 2 * (d + 0.5) / k
                a = d * 2.399963
                x = np.sqrt(1 - z * z) * np.cos(a)
                far = _out(r, z)
                hits = far < 0
                far = abs(far)
                clear = np.ones(3)
                n = 24
                for q in range(n):
                    t0 = (q / n) ** 1.6 * far
                    t1 = ((q + 1) / n) ** 1.6 * far
                    t = 0.5 * (t0 + t1)
                    rr = np.sqrt(r * r + t * t + 2 * r * z * t)
                    e = _dense(rr - GROUND)
                    sc = AIR * e[0] + HAZE * e[1]
                    ex = AIR * e[0] + HAZE / HAZE_WHITE * e[1] + OZONE * e[2]
                    step = np.exp(-ex * (t1 - t0))
                    got = clear * (1 - step) / np.maximum(ex, 1e-9) * sc
                    up = (r * s + t * (x * sx + z * s)) / rr
                    L += got * look(T, rr - GROUND, up) / (4 * np.pi)
                    F += got
                    clear = clear * step
                if hits:
                    up = (r * s - (-far) * 0 + far * (x * sx + z * s)) / GROUND
                    L += clear * look(T, 0.0, up) * max(up, 0.0) * SOIL / np.pi
            M[i, j] = (L / k) / (1 - np.minimum(F / k, 0.95))
    return M


@njit(cache=True)
def multi(M, h, s):
    nh, nm = M.shape[0], M.shape[1]
    y = np.sqrt(min(max(h - 0.01, 0.0) / ((TOP - GROUND) * 0.98), 1.0)) * (nh - 1)
    x = (np.sign(s) * np.sqrt(abs(s)) + 1) * 0.5 * (nm - 1)
    i = min(int(y), nh - 2)
    j = min(int(x), nm - 2)
    f = y - i
    g = x - j
    return (M[i, j] * (1 - g) + M[i, j + 1] * g) * (1 - f) + (M[i + 1, j] * (1 - g) + M[i + 1, j + 1] * g) * f


@njit(cache=True)
def sky(dx, dy, dz, S, T, M, HAZE, h0, stops, n=48):
    """What the air sends to the eye from this direction, up to each of the distances in stops and (last) all of it; and how much
    of the light from there gets through. S: the way to the sun."""
    r = GROUND + h0
    far = _out(r, dz)
    hits = far < 0
    far = abs(far)
    c = dx * S[0] + dy * S[1] + dz * S[2]
    pa, ph = phases(c)
    L = np.zeros(3)
    clear = np.ones(3)
    k = len(stops)
    got = np.zeros((k + 1, 3))
    left = np.zeros((k + 1, 3))
    q = 0
    t0 = 0.0
    j = 0
    while t0 < far - 1e-9:
        t1 = ((j + 1) / n) ** 2.2 * far
        j += 1
        if t1 <= t0 + 1e-9:
            continue
        if q < k and stops[q] < min(t1, far):
            t1 = max(stops[q], t0 + 1e-9)
        t1 = min(t1, far)
        t = 0.5 * (t0 + t1)
        rr = np.sqrt(r * r + t * t + 2 * r * dz * t)
        h = rr - GROUND
        e = _dense(h)
        s = (r * S[2] + t * c) / rr
        ex = AIR * e[0] + HAZE / HAZE_WHITE * e[1] + OZONE * e[2]
        step = np.exp(-ex * (t1 - t0))
        w = clear * (1 - step) / np.maximum(ex, 1e-9)
        L += w * (look(T, h, s) * (AIR * e[0] * pa + HAZE * e[1] * ph) + multi(M, h, s) * (AIR * e[0] + HAZE * e[1]))
        clear = clear * step
        t0 = t1
        while q < k and stops[q] <= t0 + 1e-6:
            got[q] = L
            left[q] = clear
            q += 1
        if j < n and ((j) / n) ** 2.2 * far > t0 + 1e-9:
            j -= 1
    while q < k:
        got[q] = L
        left[q] = clear
        q += 1
    if hits:
        s = S[2]
        L = L + clear * SOIL / np.pi * (look(T, 0.0, s) * max(s, 0.0) + np.pi * multi(M, 0.05, s))
    got[k] = L
    left[k] = clear
    return got, left


@njit(cache=True, parallel=True)
def skies(D, S, T, M, HAZE, h0, stops):
    out = np.zeros((len(D), len(stops) + 1, 3))
    left = np.zeros((len(D), len(stops) + 1, 3))
    for i in prange(len(D)):
        out[i], left[i] = sky(D[i, 0], D[i, 1], D[i, 2], S, T, M, HAZE, h0, stops)
    return out, left


def toward(height, azimuth):
    e, a = np.radians([height, azimuth])
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])


if __name__ == "__main__":
    import time

    for depth in (0.08, 0.14, 0.22):
        H = haze(depth)
        t0 = time.time()
        T = table(H)
        M = again(T, H)
        for el in (10, 15, 20, 38):
            S = toward(el, 248)
            sun = through(0.1, S[2], H)
            az = np.radians(248 + np.arange(0, 360, 10))
            up = np.radians((np.arange(12) + 0.5) * 7.5)
            D = np.array([[np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)] for e in up for a in az])
            L, _ = skies(D, S, T, M, H, 0.1, np.zeros(0))
            w = np.repeat(np.cos(up) * np.sin(up), len(az))
            E = (L[:, 0] * w[:, None]).sum(0) / w.sum()
            k = 0.6 / E[1]
            print(
                "haze %.2f sun %2d deg: sunlight/pi" % (depth, el),
                (sun / np.pi * k).round(2),
                "sky",
                (E * k).round(2),
                "road in the sun",
                ((sun / np.pi * S[2] + E) * k).round(2),
                "horizon toward",
                (L[0, 0] * k).round(2),
                "away",
                (L[18, 0] * k).round(2),
                "zenith",
                (L[-1, 0] * k).round(2),
                "%.1f s" % (time.time() - t0),
            )
