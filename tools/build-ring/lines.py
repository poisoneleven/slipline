"""Where the white lines at the edges of the asphalt are still to be seen: in the aerial photo they shine.

    lines.py             writes work/lines.npz: line (2, n: left, right; 0 … 1)
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from lap import ORIGIN, lap
from survey import WORK, photo


def main():
    L = lap()
    s = np.arange(L.n * 2) / 2
    out = []
    for side in (1, -1):
        inner = np.arange(0.0, 1.61, 0.1)
        u = side * (L.pick(L.half, s)[:, None] - inner[None] + 0.1)
        c = photo(*np.moveaxis(L.place(np.broadcast_to(s[:, None], u.shape), u) + ORIGIN, -1, 0)).mean(-1)
        c = np.nan_to_num(c)
        edge, road = c[:, :6].max(1), np.median(c[:, 8:], 1)
        shine = np.where(road > 58, (edge - road) / np.maximum(road, 40), np.nan)
        ok = np.isfinite(shine)
        w = gaussian_filter1d(ok.astype(float), 10, mode="wrap")
        v = gaussian_filter1d(np.where(ok, np.clip((shine - 0.12) / 0.2, 0, 1), 0), 10, mode="wrap") / np.maximum(w, 1e-3)
        v = np.where(w > 0.05, v, np.nan)
        i = np.flatnonzero(np.isfinite(v))
        v = np.interp(np.arange(len(v)), i, v[i])
        out.append(np.clip((median_filter(v, 41, mode="wrap") - 0.25) / 0.35, 0, 1)[::2])
    np.savez(WORK + "/lines.npz", line=np.array(out, np.float32))
    print("white lines along %.0f %% of the left edge and %.0f %% of the right one" % tuple(100 * (np.array(out) > 0.5).mean(1)))


if __name__ == "__main__":
    main()
