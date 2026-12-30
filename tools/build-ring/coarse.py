"""The ground of the ring once more for the distance: the same pieces with far fewer triangles.

    coarse.py            writes work/coarse.npz; after shine.py, because the light goes with the corners

Its triangles only use corners that the fine ground has as well, so that the game needs no more than a second list of them.
Where two pieces meet, their corners stay, so that a coarse piece fits next to a fine one. The track may be off by ERROR; the
country beside it, seen past trees and from farther away, by more. White lines, kerbs, colours and shadows count as well, as if
they were metres (attributes).
"""
import os
import subprocess
import tempfile
import time

import numpy as np

from ground import ASPHALT, CONCRETE, KERB, LAND, STEP
from lap import HEIGHT, MARGIN, OUTER_TEXELS, ROWS, WIDTH, lap
from survey import WORK

ERROR = 0.24  # m: a pixel, 300 m away
FLAT = 0.15   # heights count this much from FAR metres beside the track on
NEAR, FAR = 12.0, 70.0
HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ("ribbon", "land", "roof")


def attributes(c, per, share):
    """What else must not change much at the corners, in metres. share: how much heights count there."""
    k = c[:, 6]
    u, v = c[:, 7] / 65535.0, c[:, 8] / 65535.0
    first = np.where(k == ASPHALT, u * 16, np.where(k == KERB, u * 64 * 1.2, np.where(k == CONCRETE, u * 1024, u * 0.3)))
    second = np.where(k == LAND, v * 0.6, v * 0.4)
    sun = c[:, 16] / 255.0 * 0.3 * share
    way = c[:, 3:6] / 127.0 * (0.5 * share)[:, None]
    colour, around = c[:, 9:12] / 255.0 * (0.6 * share)[:, None], c[:, 13:16] / 255.0 * (0.4 * share)[:, None]
    lies = np.stack([c[:, 17] / 65535.0 * WIDTH / per, c[:, 18] / 65535.0 * HEIGHT / OUTER_TEXELS], 1) * 0.3
    return np.concatenate([first[:, None], second[:, None], sun[:, None], way, colour, around, lies], 1).astype(np.float32)


def simpler(tri, piece, L, error=ERROR, flat=FLAT):
    """The triangles of all pieces with fewer of them, and the pieces they belong to."""
    order = np.argsort(piece, kind="stable")
    order = order[piece[order] < L.pieces]  # what is seen from everywhere stays as it is
    tri, piece = tri[order], piece[order]
    ends = np.searchsorted(piece, np.arange(L.pieces + 1))
    corners, index, first = [], [], [0]
    for p in range(L.pieces):
        k, back = np.unique(tri[ends[p] : ends[p + 1]].reshape(-1, 19), axis=0, return_inverse=True)
        corners.append(k)
        index.append(back.ravel())
        first.append(first[-1] + len(k))
    C = np.concatenate(corners)
    own = np.repeat(np.arange(L.pieces), np.diff(first))
    # corners that two pieces have at the same place
    _, spot = np.unique(C[:, :3], axis=0, return_inverse=True)
    spot = spot.ravel()
    low, high = np.full(spot.max() + 1, L.pieces), np.full(spot.max() + 1, -1)
    np.minimum.at(low, spot, own)
    np.maximum.at(high, spot, own)
    fixed = (low != high)[spot]
    xyz = C[:, :3] * STEP
    d = L.tree.query(xyz[:, :2])[0]
    share = 1 - (1 - flat) * np.clip((d - NEAR) / (FAR - NEAR), 0, 1)
    xyz[:, 2] *= share
    A = attributes(C, (WIDTH - 2 * MARGIN) * ROWS / L.n, share)
    with tempfile.TemporaryDirectory() as folder:
        with open(folder + "/in", "wb") as f:
            for v, kind in (([L.pieces, len(C), len(tri) * 3, A.shape[1]], "<i4"), ([error], "<f4"), (first, "<i4"), (ends * 3, "<i4"), (xyz, "<f4"), (A, "<f4"), (np.concatenate(index), "<u4"), (fixed, "u1")):
                f.write(np.asarray(v).astype(kind).tobytes())
        subprocess.run(["node", HERE + "/coarse.mjs", folder + "/in", folder + "/out"], check=True)
        raw = open(folder + "/out", "rb").read()
    count = np.frombuffer(raw, "<i4", L.pieces) // 3
    less = np.frombuffer(raw, "<u4", offset=4 * L.pieces).reshape(-1, 3)
    piece = np.repeat(np.arange(L.pieces), count)
    return C[less + np.array(first)[piece][:, None]], piece


def main():
    t0 = time.time()
    L = lap()
    G, Z, B = np.load(WORK + "/ground.npz"), np.load(WORK + "/houses.npz"), np.load(WORK + "/light_ground.npz")
    tri, piece = [], []
    for k in PARTS:
        q = (Z if k == "roof" else G)
        t = q[k]
        t[..., 12:19] = B[k]
        tri.append(t)
        piece.append(q[k + "_piece"])
    tri, piece = np.concatenate(tri), np.concatenate(piece)
    less, own = simpler(tri, piece, L)
    count = np.bincount(own, minlength=L.pieces)
    np.savez(WORK + "/coarse.npz", tri=less, piece=own)
    print("%.0f s  %d triangles instead of %d, %.0f per piece (%d to %d); by kind %s" % (
        time.time() - t0, len(less), len(tri), count.mean(), count.min(), count.max(), dict(enumerate(np.bincount(less[:, 0, 6]).tolist()))))


if __name__ == "__main__":
    main()
