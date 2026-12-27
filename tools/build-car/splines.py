# smooth surfaces given by a grid of numbers (cubic splines), and smooth steps, maxima and minima
import numpy as np, numba as nb


@nb.njit(inline="always")
def _b(t):
    return ((1 - t) ** 3 / 6, (3 * t**3 - 6 * t * t + 4) / 6, (-3 * t**3 + 3 * t * t + 3 * t + 1) / 6, t**3 / 6)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _ev2(c, u0, du, v0, dv, u, v):
    out = np.empty(u.size)
    nu, nv = c.shape
    for q in nb.prange(u.size):
        a = min(max((u[q] - u0) / du, 0.0), nu - 3 - 1e-9)
        b = min(max((v[q] - v0) / dv, 0.0), nv - 3 - 1e-9)
        i = int(a)
        j = int(b)
        wu = _b(a - i)
        wv = _b(b - j)
        s = 0.0
        for m in range(4):
            s += wu[m] * (
                c[i + m, j] * wv[0] + c[i + m, j + 1] * wv[1] + c[i + m, j + 2] * wv[2] + c[i + m, j + 3] * wv[3]
            )
        out[q] = s
    return out


class Spline:
    def __init__(s, d):
        s.c = np.array(d["c"])
        s.u0, s.du, s.v0, s.dv, s.even = d["u0"], d["du"], d["v0"], d["dv"], d["even"]

    def __call__(s, u, v):
        u = np.asarray(u, float)
        v = np.asarray(v, float)
        return _ev2(s.c, s.u0, s.du, s.v0, s.dv, u.ravel().copy(), (np.abs(v) if s.even else v).ravel().copy()).reshape(
            u.shape
        )


def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def smax(a, b, k):
    d = np.abs(a - b)
    h = np.maximum(k - d, 0) / k
    return np.maximum(a, b) + h**3 * k / 6


def smin(a, b, k):
    return -smax(-a, -b, k)
