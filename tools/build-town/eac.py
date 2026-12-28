"""Packs a picture with one channel for the graphics chip: EAC R11, four bits per texel, which every phone can read as it is.

A block of 4 x 4 texels has a middle value, a table with eight steps around it and a factor for the steps (Khronos Data Format
Specification, "RGTC / ETC2"). Rows start at the bottom, as Unity and OpenGL count them.
"""
import numba
import numpy as np

TABLES = np.array([
    [-3, -6, -9, -15, 2, 5, 8, 14], [-3, -7, -10, -13, 2, 6, 9, 12], [-2, -5, -8, -13, 1, 4, 7, 12], [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11], [-3, -7, -9, -11, 2, 6, 8, 10], [-4, -7, -8, -11, 3, 6, 7, 10], [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9], [-2, -5, -8, -10, 1, 4, 7, 9], [-2, -4, -8, -10, 1, 3, 7, 9], [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9], [-1, -2, -3, -10, 0, 1, 2, 9], [-4, -6, -8, -9, 3, 5, 7, 8], [-3, -5, -7, -9, 2, 4, 6, 8]], np.int64)


@numba.njit(cache=True)
def _value(base, factor, step):
    v = base * 8 + 4 + step * factor * 8
    return 0 if v < 0 else 2047 if v > 2047 else v


@numba.njit(cache=True)
def _block(t, tables):
    """t: 16 values 0..2047, column by column. Returns middle, factor, table and the 16 steps."""
    lo, hi = t.min(), t.max()
    best, answer = 1 << 60, (0, 1, 0)
    if hi - lo < 9:  # one value: black and white come out exactly
        m = (lo + hi) // 2
        if m < 9:
            return 0, 1, 0, np.full(16, 3)
        if m > 2038:
            return 255, 1, 0, np.full(16, 7)
        return max(0, min(255, int(np.round((m - 4) / 8.0)))), 1, 13, np.full(16, 4)
    middle = (lo + hi - 8) / 16.0
    for k in range(16):
        reach = tables[k, 7] - tables[k, 3]
        f0 = (hi - lo) / 8.0 / reach
        for factor in range(max(1, int(f0) - 1), min(15, int(f0) + 2) + 1):
            for shift in range(-3, 4):
                base = int(np.round(middle - (tables[k, 7] + tables[k, 3]) * factor / 2.0 + shift * factor * 0.7))
                if base < 0 or base > 255:
                    base = max(0, min(255, base))
                e = 0
                for i in range(16):
                    d = 1 << 60
                    for j in range(8):
                        q = _value(base, factor, tables[k, j]) - t[i]
                        d = min(d, q * q)
                    e += d
                    if e >= best:
                        break
                if e < best:
                    best, answer = e, (base, factor, k)
    base, factor, k = answer
    steps = np.zeros(16, np.int64)
    for i in range(16):
        d = 1 << 60
        for j in range(8):
            q = _value(base, factor, tables[k, j]) - t[i]
            if q * q < d:
                d, steps[i] = q * q, j
    return base, factor, k, steps


@numba.njit(parallel=True, cache=True)
def _encode(p, tables):
    h, w = p.shape
    out = np.zeros((h // 4, w // 4, 8), np.uint8)
    for y in numba.prange(h // 4):
        t = np.zeros(16, np.int64)
        for x in range(w // 4):
            for i in range(16):
                t[i] = int(p[y * 4 + i % 4, x * 4 + i // 4] * 2047 + 0.5)
            base, factor, k, steps = _block(t, tables)
            out[y, x, 0], out[y, x, 1] = base, factor << 4 | k
            bits = 0
            for i in range(16):
                bits = bits << 3 | steps[i]
            for i in range(6):
                out[y, x, 2 + i] = bits >> (40 - 8 * i) & 255
    return out


def encode(picture):
    """picture: values 0..1, first row at the bottom, sides divisible by four."""
    return _encode(np.clip(np.asarray(picture, np.float32), 0, 1), TABLES)


@numba.njit(parallel=True, cache=True)
def _decode(b, tables):
    h, w = b.shape[:2]
    out = np.zeros((h * 4, w * 4), np.float32)
    for y in numba.prange(h):
        for x in range(w):
            base, factor, k = int(b[y, x, 0]), b[y, x, 1] >> 4, b[y, x, 1] & 15
            bits = 0
            for i in range(6):
                bits = bits << 8 | int(b[y, x, 2 + i])
            for i in range(16):
                out[y * 4 + i % 4, x * 4 + i // 4] = _value(base, factor, tables[k, bits >> (45 - 3 * i) & 7]) / 2047.0
    return out


def decode(blocks):
    return _decode(blocks, TABLES)
