"""The red and white kerbs, found in the aerial photo: where each one begins and ends, and where its white blocks lie.

One pair of blocks is about 3.7 m long, so the light along the edge of the asphalt goes up and down with that period. Where there
is a kerb, it says better than anything else where the asphalt ends: the course is put right by it.

    kerbs.py             writes work/kerbs.npz: side (1 left, -1 right), from, to (m), middle of a white block, period, distance
                         and work/course.npz once more
"""
import multiprocessing

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d, label

from course import finish, smooth
from survey import WORK, frame, photo

STEP = 0.2
PERIODS = np.arange(3.3, 4.31, 0.05)
BANDS = np.arange(-2.6, 1.61, 0.1)  # where a kerb may begin, from the found edge of the asphalt (m)
WIDE = 0.9
LEAST = 0.062  # how much the light has to go up and down (share of its mean) …
CLEAR = 1.5  # … and by how much more than with other periods: the shadows of trees know no beat


def along(v, m):
    return gaussian_filter1d(v, m / STEP, axis=0, mode="wrap")


def strip(p, half, side):
    """The photo along one edge of the asphalt: its brightness, how red it is; and the places."""
    n = len(p)
    _, left = frame(p)
    f = np.arange(0, n, STEP)
    i, t = np.floor(f).astype(int), (f % 1)[:, None]
    mix = lambda v: v[i] * (1 - t) + v[(i + 1) % n] * t
    q, l, h = mix(p), mix(left), mix(half[:, None])
    U = np.arange(BANDS[0] - 0.05, BANDS[-1] + WIDE + 0.05, 0.1)
    x = np.nan_to_num(photo(q[:, :1] + l[:, :1] * side * (h + U), q[:, 1:] + l[:, 1:] * side * (h + U)))
    return f, U, x.mean(-1), x[..., 0] - x[..., 1]


def beat(job):
    """The best kerb at every place, if it begins in one of these bands: strength, period, phase, band."""
    f, U, L, red, bands = job
    best = np.zeros((len(f), 4))
    for b in bands:
        k = (U >= b - 1e-6) & (U < b + WIDE - 1e-6)
        v, r = L[:, k].mean(1), red[:, k].mean(1)
        base = along(v, 4) + 6
        v, r = (v - base) / base, (r - along(r, 4)) / base
        wave = lambda x, T: (lambda w: along(w.real, 5) + 1j * along(w.imag, 5))(x * np.exp(-2j * np.pi * f / T))
        other = along(np.max([np.abs(wave(v, T)) for T in (1.9, 2.5, 5.6, 7.0)], 0), 5)
        for T in PERIODS[::2]:
            a, g = wave(v, T), wave(r, T)
            strong = np.abs(a) + 0.8 * np.clip(-(a * np.conj(g)).real, 0, None) / (np.abs(a) + 1e-6)  # red where it is dark
            strong = np.where(np.abs(a) > CLEAR * other, strong, 0.4 * strong) * (1 - 0.06 * abs(b))
            m = strong > best[:, 0]
            best[m] = np.stack([strong, np.full(len(f), T), np.angle(a), np.full(len(f), b)], 1)[m]
    return best


def find(p, half):
    out = []
    with multiprocessing.get_context("fork").Pool(4) as pool:
        sides = pool.starmap(strip, [(p, half, 1), (p, half, -1)])
        jobs = [(*s, bands) for s in sides for bands in np.array_split(BANDS, 4)]
        found = pool.map(beat, jobs, chunksize=1)
    for j, (side, (f, U, L, _)) in enumerate(zip((1, -1), sides)):
        parts = np.stack(found[4 * j : 4 * j + 4])
        best = parts[parts[..., 0].argmax(0), np.arange(len(f))]
        on = binary_opening(binary_closing(best[:, 0] > LEAST, np.ones(int(8 / STEP))), np.ones(int(9 / STEP)))
        who, count = label(on)
        for c in range(1, count + 1):
            k = np.flatnonzero(who == c)
            w = best[k, 0] ** 2
            b = np.median(np.repeat(best[k, 3], np.maximum(1, np.round(20 * w / w.max()).astype(int))))
            band = (U >= b - 0.06) & (U < b + WIDE)
            v = L[k][:, band].mean(1)
            if len(k) * STEP < 16 and v.mean() < 75:
                continue  # short ones in deep shade are guesswork
            v = v / (gaussian_filter1d(v, 4 / STEP) + 6) - 1
            score = [abs((v * np.exp(-2j * np.pi * f[k] / P)).sum()) for P in PERIODS]
            T = PERIODS[int(np.argmax(score))]
            white = -np.angle((v * np.exp(-2j * np.pi * f[k] / T)).sum()) * T / (2 * np.pi)
            out.append((side, f[k[0]], f[k[-1]], white % T, T, b))
    return np.array(sorted(out, key=lambda v: v[1]))


def snug(p, half, kerbs):
    """Moves the edges of the asphalt to where the kerbs begin."""
    n, edge = len(p), {}
    for side in (1, -1):
        v, w = np.zeros(n), np.full(n, 0.12)
        for s, a, b, _, _, off in kerbs:
            if s == side:
                k = np.arange(int(a) + 1, int(b))
                v[k % n], w[k % n] = off, 1.0
        edge[side] = half + smooth(v, w, 3e3, jump=9.0)
    _, left = frame(p)
    return p + left * ((edge[1] - edge[-1]) / 2)[:, None], (edge[1] + edge[-1]) / 2


def main():
    c = np.load(WORK + "/course.npz")
    p, half = c["p"], c["half"]
    q, h = snug(p, half, find(p, half))
    q, heading, k, h = finish(q, h)
    np.savez(WORK + "/course.npz", p=q, heading=heading, k=k, half=h)
    out = find(q, h)
    np.savez(WORK + "/kerbs.npz", kerbs=out)
    print("lap %d m, %.1f m wide on average, tightest bend %.0f m" % (len(q), 2 * h.mean(), 1 / np.abs(k).max()))
    print("%d kerbs, %d m left and %d m right; %.0f m long in the middle; begin %.2f m from the edge on average, %.2f at most" % (
        len(out), sum(v[2] - v[1] for v in out if v[0] > 0), sum(v[2] - v[1] for v in out if v[0] < 0), np.median(out[:, 2] - out[:, 1]), np.abs(out[:, 5]).mean(), np.abs(out[:, 5]).max()))


if __name__ == "__main__":
    main()
