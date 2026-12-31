"""Pictures of the simulated smoke, each lit from six sides.

    light.py <out folder> <pixels per picture> <sim.npz>:<turn>[:first step:last step] ... (one per look; turn in quarter turns)

Out comes one sheet, smoke.png, with 16 moments of each look in two rows of eight:
  red    how bright it is where the light comes from the right
  green  the same with light from above
  blue   the average of light from the right, left, above and below: with it, light from the left and from below can be
         worked out well enough (see the numbers it prints)
  alpha  how thick the smoke is there: the square root of a sixth of its optical depth
Light from the viewer's side and light that shines through from behind depend on the thickness alone, almost exactly.
The light is that of the smoke itself, not weakened where it is thin (not premultiplied).
"""

import json
import os
import sys
from multiprocessing import get_context

import numpy as np
from numba import njit, prange, set_num_threads
from PIL import Image
from scipy.ndimage import gaussian_filter

F = np.float32
set_num_threads(1)
OCTAVES, FALL, THIN, G, DEEP = 6, 0.62, 0.45, 0.40, 9.0  # light scattered again and again; optical depth through the middle at the start


@njit(parallel=True, fastmath=True, cache=True)
def cut(q, cx, cy, cz, side, w, d, out):
    """The box around the puff, w x w pixels and d deep. q[right, depth, up]"""
    n = q.shape[0]
    for y in prange(w):
        for x in range(w):
            for z in range(d):
                a = cx + ((x + 0.5) / w - 0.5) * side - 0.5
                b = cz + (0.5 - (y + 0.5) / w) * side - 0.5
                c = cy + ((z + 0.5) / d - 0.5) * side - 0.5
                i = int(np.floor(a))
                j = int(np.floor(c))
                k = int(np.floor(b))
                if i < 0 or j < 0 or k < 0 or i >= n - 1 or j >= n - 1 or k >= n - 1:
                    out[y, x, z] = 0
                    continue
                a -= i
                c -= j
                b -= k
                out[y, x, z] = ((q[i, j, k] * (1 - a) + q[i + 1, j, k] * a) * (1 - c) + (q[i, j + 1, k] * (1 - a) + q[i + 1, j + 1, k] * a) * c) * (1 - b) + (
                    (q[i, j, k + 1] * (1 - a) + q[i + 1, j, k + 1] * a) * (1 - c) + (q[i, j + 1, k + 1] * (1 - a) + q[i + 1, j + 1, k + 1] * a) * c
                ) * b


@njit(parallel=True, fastmath=True, cache=True)
def through(t, lit, step):
    """Adds up along each line of sight what every bit of smoke sends to the eye. t: optical depth per metre, lit[6]: light at half the grid"""
    h, w, d = t.shape
    out = np.zeros((h, w, 7), np.float32)
    for y in prange(h):
        s = np.empty(6, np.float32)
        for x in range(w):
            clear = 1.0
            s[:] = 0
            fy = max((y - 0.5) * 0.5, 0)
            fx = max((x - 0.5) * 0.5, 0)
            j = min(int(fy), h // 2 - 2)
            i = min(int(fx), w // 2 - 2)
            fy = min(fy - j, 1)
            fx = min(fx - i, 1)
            for z in range(d):
                o = t[y, x, z] * step
                if o < 1e-6:
                    continue
                got = clear * (1 - np.exp(-o))
                clear *= np.exp(-o)
                fz = max((z - 0.5) * 0.5, 0)
                k = min(int(fz), d // 2 - 2)
                fz = min(fz - k, 1)
                for c in range(6):
                    L = lit[c]
                    a = (L[j, i, k] * (1 - fx) + L[j, i + 1, k] * fx) * (1 - fy) + (L[j + 1, i, k] * (1 - fx) + L[j + 1, i + 1, k] * fx) * fy
                    b = (L[j, i, k + 1] * (1 - fx) + L[j, i + 1, k + 1] * fx) * (1 - fy) + (L[j + 1, i, k + 1] * (1 - fx) + L[j + 1, i + 1, k + 1] * fx) * fy
                    s[c] += got * (a * (1 - fz) + b * fz)
            out[y, x, :6] = s
            out[y, x, 6] = 1 - clear
    return out


def phase(g, mu):
    return (1 - g * g) / (1 + g * g - 2 * g * mu) ** 1.5


def light(t, step):
    """How much light from each side is under way at each place (half the grid), after any number of turns."""
    h = 0.125 * sum(t[a::2, b::2, c::2] for a in (0, 1) for b in (0, 1) for c in (0, 1))
    e = step * 2
    n = h.shape
    run = lambda a, x: np.cumsum(a, x, dtype=F) - 0.5 * a
    ways = [(1, 1), (0, 0), (2, 1), (1, 0), (0, 1), (2, 0)]  # axis, from its end? right, above, behind | left, below, viewer
    mu = [0, 0, 1, 0, 0, -1]
    out = []
    for c, (x, end) in enumerate(ways):
        a = np.flip(h, x) if end else h
        d = run(a, x) * (e * (n[1] / n[x]) if x == 2 else e)
        d = np.flip(d, x) if end else d
        s = 0
        for o in range(OCTAVES):
            T = np.exp(-d * THIN**o)
            if o:
                r = 0.012 * 1.7**o * n[0]
                T = gaussian_filter(T, (r, r, r * n[2] / n[1]), mode="nearest", truncate=2.0)
            s = s + FALL**o * phase(G * 0.5**o, mu[c]) * T
        out.append((s / sum(FALL**o for o in range(OCTAVES))).astype(F))
    return out


def look(job):
    """All moments of one look."""
    text, w = job
    name, turn, *part = text.split(":")
    d = np.load(name)
    at = d["at"]
    S = d["smoke"]
    first, last = (int(part[0]), int(part[1])) if part else (at[0], at[-1])
    use = [i for i, a in enumerate(at) if first <= a <= last]
    n = S.shape[1]
    Q, mids, reach = [], [], []
    g = np.arange(n) + 0.5
    middle = lambda q: [float((q.sum(tuple(b for b in range(3) if b != a)) * g).sum() / q.sum()) for a in range(3)]
    for f, i in enumerate(use):  # old smoke is soft: the finest grain of the grid goes away with time
        q = np.rot90(gaussian_filter(S[i].astype(F), 0.25 + 1.15 * f / (len(use) - 1), mode="wrap", truncate=3.0), int(turn), (0, 1))
        q = np.ascontiguousarray(np.roll(q, [int(round(n / 2 - m)) for m in middle(q)], (0, 1, 2)))
        c = middle(q)
        Q.append(q)
        mids.append(c)  # what has left the box on one side came back in on the other
        P = np.sqrt((g[:, None] - c[0]) ** 2 + (g[None, :] - c[2]) ** 2)
        s = q.sum(1)
        k = np.argsort(P, None)
        reach.append(float(P.ravel()[k][np.searchsorted(np.cumsum(s.ravel()[k]) / s.sum(), 0.997)]))
    t = at[use] / at[use][-1]
    side = np.exp(np.polyval(np.polyfit(np.sqrt(t), np.log(reach), 2), np.sqrt(t)))
    side *= 2.12 * max(np.max(np.array(reach) / side) ** 0.5, 1)
    s = Q[0].sum(1)
    k = DEEP / np.percentile(s[s > 1e-3], 90)
    row = []
    y, x = np.mgrid[:w, :w]
    r = np.clip((1 - np.hypot(x + 0.5 - w / 2, y + 0.5 - w / 2) / (w / 2) / 1.03) / 0.10, 0, 1)
    round_ = (r * r * (3 - 2 * r))[:, :, None].astype(F)
    for f, q in enumerate(Q):
        box = np.empty((w, w, w // 2), F)
        cut(q, *mids[f], side[f], w, w // 2, box)
        box *= round_
        step = side[f] / w
        t = box * F(k)
        row.append(through(t, np.stack(light(t, step)), F(step * 2)))
    return row, [round(float(x / side[0]), 3) for x in side], side / n


def main():
    folder, w = sys.argv[1], int(sys.argv[2])
    os.makedirs(folder, exist_ok=True)
    looks = sys.argv[3:]
    meta = dict(pixels=w, looks=len(looks))
    with get_context("spawn").Pool(4) as pool:
        made = pool.map(look, [(l, w) for l in looks], 1)
    rows = [m[0] for m in made]
    meta["growth"] = [m[1] for m in made]
    for l, m in zip(looks, made):
        print(l, "grows", m[1][-1], "fills up to %.2f of the box" % m[2].max(), "hides", [round(float(r[..., 6].max()), 2) for r in m[0]][::5])
    half = len(rows[0]) // 2
    A = np.concatenate([np.concatenate(r[k * half : (k + 1) * half], 1) for r in rows for k in (0, 1)], 0)
    a = A[..., 6]
    tau = -np.log(np.maximum(1 - a, 1e-4))
    right, above, behind, left, below, front = (A[..., i] / np.maximum(a, 1e-3) for i in range(6))
    mean = (right + left + above + below) / 4
    # what the shader has to work out by itself
    m = a > 0.25

    def fit(what, y, *x):
        X = np.stack([np.ones(m.sum())] + [v[m] for v in x], 1)
        c = np.linalg.lstsq(X, y[m], rcond=None)[0]
        print(f"{what}: {np.round(c, 3)}, off by {np.sqrt(((X @ c - y[m]) ** 2).mean()):.3f} of {y[m].mean():.2f}")
        return [round(float(v), 3) for v in c]

    meta["left"] = fit("left from right, mean", left, right, mean)
    meta["below"] = fit("below from above, mean", below, above, mean)
    meta["front"] = fit("front from thickness", front, np.exp(-tau), np.exp(-0.4 * tau))
    meta["behind"] = fit("behind from thickness", behind, np.exp(-tau), np.exp(-0.4 * tau), np.exp(-0.15 * tau))
    # where there is nothing, the colour of what is next to it
    C = np.stack([right, above, mean], -1) * a[..., None]
    W = a[..., None]
    full = np.zeros_like(C)
    have = np.zeros_like(W)
    cell = lambda f: np.concatenate([np.concatenate([f(y, x) for x in range(half)], 1) for y in range(len(rows) * 2)], 0)
    for s in (0, 1.5, 4, 10, 25, 60):
        blur = lambda q: q if s == 0 else cell(lambda y, x: gaussian_filter(q[y * w : y * w + w, x * w : x * w + w], (s, s, 0), mode="nearest"))
        c, b = blur(C), blur(W)
        fresh = np.clip((b - 0.004) / 0.02, 0, 1) * (1 - have)
        full += fresh * c / np.maximum(b, 1e-5)
        have += fresh
    full += (1 - have) * full[a > 0.3].mean(0)
    top = float(np.percentile(full[a > 0.1], 99.95))
    meta["light"] = round(top, 4)
    out = np.concatenate([np.clip(full / top, 0, 1), np.sqrt(np.clip(tau / 6, 0, 1))[..., None]], -1)
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(f"{folder}/smoke.png")
    json.dump(meta, open(f"{folder}/smoke.json", "w"))
    print(out.shape, "brightest %.2f" % top, "mean", full[a > 0.5].mean(0).round(2))


if __name__ == "__main__":
    main()
