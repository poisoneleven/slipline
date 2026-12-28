"""Stores meshes in few bytes, without loss (TownFile.cs unpacks them).

Corners are numbered as they first appear. An index is stored as how far back it lies (0: a new corner), and every number of a
corner as the difference to a guess made from corners that are already known. There are several ways to guess; each column of a
mesh takes the one that gives the fewest bytes. The guesses come out the same on every machine: they use whole numbers only (and
one square root, which is exact to the last bit everywhere).
"""
import struct
import zlib

import numba as nb
import numpy as np

#          x  y  z  nx ny nz kind u  v  g  r  b  a  lg lr lb la mu mv
COLUMNS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 9, 11, 12, 14, 13, 15, 16, 17, 18)  # the order in which they are stored
BYTES = (3, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2)  # of columns 0..18
LIKE = {9: 10, 11: 10, 13: 14, 15: 14}  # red and blue mostly differ from their guess as green does
BEFORE, ACROSS, ALONG, FACE = range(4)  # ways to guess: see _guesses()


@nb.njit(cache=True)
def _chain(tri, ends, order):
    """Within each patch (its triangles end at ends[p]): one after another that shares an edge with the last one, if there is one."""
    a = 0
    for p in range(len(ends)):
        b = ends[p]
        n = b - a
        used = np.zeros(n, np.bool_)
        last = -1
        for k in range(n):
            best, value = -1, -1
            for i in range(n):
                if used[i]:
                    continue
                if best < 0:
                    best, value = i, 0
                if last < 0:
                    break
                same = 0
                for u in range(3):
                    for v in range(3):
                        same += tri[a + i, u] == tri[a + last, v]
                if same > value:
                    best, value = i, same
                    if same >= 2:
                        break
            used[best] = True
            order[a + k] = a + best
            last = best
        a = b


@nb.njit(cache=True)
def _number(tri, corners):
    """Turns the triangles so that new corners come last, numbers the corners as they appear, and finds for each of them the
    corners to guess from: one before it (known), and three of an earlier triangle nearby."""
    new = np.full(corners, -1, np.int64)
    old = np.empty(corners, np.int64)
    code = np.empty(tri.size, np.int64)
    out = np.empty_like(tri)
    three = np.full((corners, 3), -1, np.int64)
    edge = np.zeros(corners, np.bool_)  # the first two of the three share an edge with the new corner's triangle
    face = np.empty((corners, 3), np.int64)
    count = 0
    for t in range(len(tri)):
        c = tri[t]
        turn = 0
        # known corners first
        for k in range(3):
            if new[c[k]] >= 0 and new[c[(k + 1) % 3]] >= 0 and new[c[(k + 2) % 3]] < 0:
                turn = k
        if new[c[0]] < 0 or new[c[1]] < 0 or new[c[2]] < 0:
            n = (new[c[0]] >= 0) + (new[c[1]] >= 0) + (new[c[2]] >= 0)
            if n == 1:
                for k in range(3):
                    if new[c[k]] >= 0:
                        turn = k
        start = count
        for k in range(3):
            v = c[(turn + k) % 3]
            if new[v] < 0:
                new[v] = count
                old[count] = v
                code[t * 3 + k] = 0
                count += 1
            else:
                code[t * 3 + k] = count - new[v]
            out[t, k] = new[v]
        for i in range(start, count):
            face[i, 0], face[i, 1], face[i, 2] = out[t, 0], out[t, 1], out[t, 2]
            if t == 0:
                continue
            q = out[t - 1]
            three[i, 0], three[i, 1], three[i, 2] = q[0], q[1], q[2]
            if i == out[t, 2] and start == i and out[t, 0] < i and out[t, 1] < i:
                a, b = out[t, 0], out[t, 1]
                for back in range(1, min(t, 4) + 1):
                    q = out[t - back]
                    has = 0
                    third = -1
                    for k in range(3):
                        if q[k] == a or q[k] == b:
                            has += 1
                        else:
                            third = q[k]
                    if has == 2:
                        three[i, 0], three[i, 1], three[i, 2] = a, b, third
                        edge[i] = True
                        break
    return out, old[:count], code, three[:count], edge[:count], face[:count]


def _divide(a, b):
    """Rounded to the nearest whole number; b > 0."""
    return (2 * a + b) // (2 * b)


def _guesses(k, column, three, edge, face):
    """What corner i's number in a column could be, judging from what is known when its turn comes."""
    n = len(k)
    v = k[:, column].astype(np.int64)
    before = np.r_[0, v[:-1]]
    yield BEFORE, before
    a, b, c = three.T
    across = np.where(edge, v[a] + v[b] - v[c], before)
    if BYTES[column] < 3:
        low, high = (-127, 127) if 3 <= column <= 6 else (0, 256 ** BYTES[column] - 1)
        across = np.clip(across, low, high)
    yield ACROSS, across
    if column > 2:
        # the numbers change evenly across the plane of an earlier triangle
        p = k[:, :3].astype(np.int64)
        e1, e2, d = p[b] - p[a], p[c] - p[a], p - p[a]
        big = np.maximum(np.abs(e1).max(1), np.abs(e2).max(1))
        nrm = np.cross(e1, e2)
        axis = np.argmax(np.abs(nrm), 1)
        i, j = np.array([1, 2, 0])[axis], np.array([2, 0, 1])[axis]
        r = np.arange(n)
        det = nrm[r, axis]
        w1 = d[r, i] * e2[r, j] - d[r, j] * e2[r, i]
        w2 = e1[r, i] * d[r, j] - e1[r, j] * d[r, i]
        w1, w2, det = np.where(det < 0, -w1, w1), np.where(det < 0, -w2, w2), np.abs(det)
        ok = (a >= 0) & (det > 0) & (big < 1 << 13) & (np.abs(d).max(1) < 1 << 13) & (np.abs(w1) <= 8 * det) & (np.abs(w2) <= 8 * det)
        det = np.where(ok, det, 1)
        g = v[a] + _divide(np.where(ok, w1, 0) * (v[b] - v[a]) + np.where(ok, w2, 0) * (v[c] - v[a]), det)
        yield ALONG, np.where(ok, np.clip(g, low, high), across)
    if 3 <= column <= 5:
        yield FACE, _normal(k, face)[:, column - 3]


def _normal(k, face):
    """The direction a triangle faces, times 127."""
    p = k[:, :3].astype(np.int64)
    e1, e2 = p[face[:, 1]] - p[face[:, 0]], p[face[:, 2]] - p[face[:, 0]]
    big = np.maximum(np.abs(e1).max(1), np.abs(e2).max(1))
    ok = big < 1 << 13
    n = np.cross(np.where(ok[:, None], e1, 0), np.where(ok[:, None], e2, 0))
    size = np.sqrt((n * n).sum(1).astype(np.float64))
    return np.rint(n * 127.0 / np.where(size > 0, size, 1)[:, None]).astype(np.int64)


def _planes(z, count):
    return b"".join(((z >> 8 * i) & 255).astype(np.uint8).tobytes() for i in range(count))


def _zigzag(d, count):
    half = 1 << 8 * count - 1
    if count < 3:
        d = ((d + half) & (2 * half - 1)) - half
    z = (d << 1) ^ (d >> 63)
    assert z.min() >= 0 and z.max() < 2 * half
    return z


def mesh(keys, tri, ends=None):
    """keys: the corners' numbers, (n, 19) as in chapters.py; tri: (m, 3). If it is said where each patch of triangles ends,
    they are put into a better order within their patches. Returns the bytes and the same mesh as it will be unpacked."""
    tri = np.ascontiguousarray(tri, np.int64)
    order = np.arange(len(tri))
    if ends is not None:
        _chain(tri, np.asarray(ends, np.int64), order)
    out, old, code, three, edge, face = _number(tri[order], len(keys))
    k = keys[old]
    raw = [struct.pack("<ii", len(k), out.size)]
    ways, blobs, wrong = [], [], {}
    for c in COLUMNS:
        best = None
        for way, g in _guesses(k, c, three, edge, face):
            d = k[:, c].astype(np.int64) - g
            if c in LIKE:
                d = d - wrong[LIKE[c]]
            blob = _planes(_zigzag(d, BYTES[c]), BYTES[c])
            size = len(zlib.compress(blob, 6))
            if best is None or size < best[0]:
                best = size, way, blob, k[:, c].astype(np.int64) - g
        ways.append(best[1])
        blobs.append(best[2])
        wrong[c] = best[3]
    assert code.min() >= 0 and code.max() < 65536
    return b"".join(raw + [bytes(ways), _planes(code, 2)] + blobs), k, out


@nb.njit(cache=True)
def merge(rows, size, extra):
    """Joins neighbours in a row of things that are seen from nearly the same places. rows: bits, two words per thing; size:
    triangles of each; extra: a joint may lead to this many triangles being drawn where they are not in sight (summed over the
    chapters). Returns the number of the joined thing for each."""
    n = len(rows)
    out = np.zeros(n, np.int64)
    a0, a1, na, k = rows[0, 0], rows[0, 1], size[0], 0
    for i in range(1, n):
        b0, b1, nb_ = rows[i, 0], rows[i, 1], size[i]
        u0, u1 = a0 | b0, a1 | b1
        more = na * (_bits(u0 & ~a0) + _bits(u1 & ~a1)) + nb_ * (_bits(u0 & ~b0) + _bits(u1 & ~b1))
        if more <= extra and na + nb_ < 20000:
            a0, a1, na = u0, u1, na + nb_
        else:
            k += 1
            a0, a1, na = b0, b1, nb_
        out[i] = k
    return out


@nb.njit(cache=True)
def _bits(x):
    c = 0
    while x:
        x &= x - np.uint64(1)
        c += 1
    return c


def words(rows):
    """Up to 128 columns of yes and no as two whole numbers."""
    r = np.pad(rows, ((0, 0), (0, 128 - rows.shape[1])))
    return np.packbits(r, axis=1, bitorder="little").view("<u8").reshape(-1, 2).astype(np.uint64)
