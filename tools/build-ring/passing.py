"""What stands beside the track, as the paint and the windows of a car mirror it: tools/build-town/beside.py for the ring.

passing.py [first metre, metres, picture]    writes work/sheets/passing.png and work/passing_far.npy (its first row is the lowest); or a piece of it, to look at
"""

import multiprocessing
import sys
import time

import numpy as np
from PIL import Image

import shine
from lap import ROWS
from survey import WORK

sys.path.insert(1, sys.path[0] + "/../build-town")
import beside  # noqa: E402
from evening import SKY, SUN, SUNLIGHT  # noqa: E402
from light import _linear  # noqa: E402

LONG, HIGH = 11, 128  # of the picture: rows, and texels in each


def looker(S, light):
    """What is seen from the places eye in the directions d: colour, whether there is anything, and how far away it is."""
    R, t = light.R, S.trees
    middle = np.stack([t["x"], t["y"], t["z"] + t["height"] * 0.6], 1)
    crown = _linear(np.clip(t["tint"], 0, 1)) * 0.42
    to_sun = SUN.astype(np.float32)

    def seen(eye, d):
        met, far = R.first(eye, d, 3000.0)
        out = np.zeros((len(d), 3))
        P = eye + d * far[:, None]
        q = np.flatnonzero((met >= 0) & (met < light.few))
        k = met[q]
        n = light.normal[k]
        n = np.where(((n * d[q]).sum(1) > 0)[:, None], -n, n)
        face = np.clip(n @ to_sun, 0, 1)
        lit = np.zeros(len(q))
        m = np.flatnonzero(face > 0.01)
        lit[m] = R.free(P[q[m]] + n[m] * 0.05, np.broadcast_to(to_sun, (len(m), 3)))
        out[q] = light.own[k] * ((lit * face)[:, None] * SUNLIGHT + light.around[k])
        out[met >= light.few] = 0.06  # trunks
        q = np.flatnonzero(met <= -2)
        who = light.owner[-2 - met[q]]
        N = P[q] - middle[who]
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
        lit = R.free((P[q] + N * 0.02 - d[q] * 0.03).astype(np.float32), np.broadcast_to(to_sun, N.shape), 80.0)
        out[q] = crown[who] * (SUNLIGHT * (lit * np.clip(N @ SUN * 0.8 + 0.2, 0, 1))[:, None] + SKY * 0.7)
        return out.astype(np.float32), met != -1, far

    return seen


def part(job):
    """The columns of the picture that belong to one row of the light map."""
    row, s, step = job
    L = SCENE.L
    t0 = time.time()
    light = shine.Light(SCENE, L.place(np.arange(s.min() - 14, s.max() + 14, 6.0), 0.0))
    turn = np.append(L.heading, L.heading[0] + L.turns)
    place = lambda m: (L.point(m, np.zeros(len(m))), np.interp(m % L.n, np.arange(L.n + 1), turn))
    got = beside.look(looker(SCENE, light), place, s, step, HIGH, pool=False)
    print("%5.0f s  row %2d: %d columns, %.0f %% sky" % (time.time() - t0, row, len(s), 100 * (1 - got[..., 3].mean())), flush=True)
    return got


def main(first=None, long=None, target=None):
    global SCENE
    t0 = time.time()
    SCENE = S = shine.Scene()
    s, step = beside.metres(S.L.n, LONG)
    if target:
        s = s[(s >= float(first)) & (s < float(first) + float(long))]
        got = part((0, np.unique(s), step))
        sky = (1 - got[..., 3:4]) * np.array([0.44, 0.51, 0.69])
        from look import srgb

        Image.fromarray((srgb(got[::-1, :, :3] + sky) * 255).astype(np.uint8)).resize((got.shape[1] * 2, HIGH * 4)).save(target)
        return
    row = (s * ROWS / S.L.n).astype(int).clip(0, ROWS - 1)
    which = [np.flatnonzero(row == r) for r in range(ROWS)]
    with multiprocessing.get_context("fork").Pool(4) as pool:
        done = pool.map(part, [(r, s[k], step) for r, k in enumerate(which)], chunksize=1)
    got = np.zeros((HIGH, len(s), 6), np.float32)
    for k, g in zip(which, done):
        got[:, k] = g
    rows = [got[:, k * beside.WIDTH : (k + 1) * beside.WIDTH] for k in range(LONG)]
    Image.fromarray(np.concatenate([beside.painted(r) for r in rows])[::-1]).save(WORK + "/sheets/passing.png")
    np.save(WORK + "/passing_far.npy", beside.distances(rows, step))
    print(
        "%5.0f s  %d x %d, %.2f texels a metre; %.0f %% sky; brightest %.2f, 99 %% below %.2f"
        % (time.time() - t0, beside.WIDTH, LONG * HIGH, 1 / step, 100 * (1 - got[..., 3].mean()), got[..., :3].max(), np.percentile(got[..., :3].max(2), 99))
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
