# divides a big painted panel into a few pieces for the paint picture, each seen straight from one direction. Without this the
# unwrapping makes hundreds of small pieces whose borders run along panel gaps and creases and break up the lines drawn there.
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from scipy.spatial import cKDTree
from mesh import unit


def divide(V, T, N, axes, lines=None, keep=0.012, limit=66.0):
    """a number for every triangle: which of the directions it is seen from. Borders are short and stay off the given lines
    (their points, for y >= 0); no triangle is seen flatter than limit allows (degrees between its normal and the direction)"""
    axes = unit(np.asarray(axes, float))
    p = V[T]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n = unit(n)
    flat = np.minimum((n @ axes.T), np.einsum("fvk,ak->fav", N[T], axes).min(2))  # the flattest corner counts
    deg = np.degrees(np.arccos(np.clip(flat, -1, 1)))
    cost = area[:, None] * np.clip((deg - 28) / 30, 0, None) ** 2 * 40 + np.where(deg > limit, 1e3, 0)
    e = np.sort(np.stack([T, np.roll(T, -1, 1)], -1), -1).reshape(-1, 2)
    e, k, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    f = np.repeat(np.arange(len(T)), 3)[np.argsort(k.ravel(), kind="stable")]
    i = (np.cumsum(c) - c)[c == 2]
    a, b, e = f[i], f[i + 1], e[c == 2]
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    if lines is not None:
        m = V[e].mean(1)
        w = w * (1 + 30 * np.clip(1 - cKDTree(lines).query(m)[0] / keep, 0, 1))
    L = np.argmin(cost, 1)
    m, S = len(T), 2e6
    cap = lambda x: np.minimum(np.round(x * S), 2e9).astype(np.int64)
    for _ in range(3):  # one direction after the other may take over triangles, always the best possible exchange
        before = L.copy()
        for q in range(len(axes)):
            here = cost[np.arange(m), L]
            to = cost[:, q]
            # exchange as a minimal cut: source side = keeps its direction, sink side = takes the direction q
            d = to - here
            src, snk = np.clip(d, 0, None), np.clip(-d, 0, None)
            same = L[a] == L[b]
            u, v, x = [a, b], [b, a], [w, w]
            # borders between two other directions stay borders unless both sides change
            row = np.concatenate([np.full(m, m), np.arange(m)] + u)
            col = np.concatenate([np.arange(m), np.full(m, m + 1)] + v)
            val = np.concatenate([np.where(L == q, 0, src), np.where(L == q, 1e3, snk)] + [np.where(same | (L[a] == q) | (L[b] == q), z, 0.5 * z) for z in x])
            G = csr_matrix((cap(val).astype(np.int32), (row, col)), shape=(m + 2, m + 2))
            R = G - maximum_flow(G, m, m + 1).flow
            R.data[R.data < 0] = 0
            R.eliminate_zeros()
            keep_ = np.zeros(m + 2, bool)
            keep_[breadth_first_order(R, m, return_predecessors=False)] = True
            new = np.where(keep_[:m], L, q)
            energy = lambda l: cost[np.arange(m), l].sum() + (w * (l[a] != l[b])).sum()
            if energy(new) < energy(L) - 1e-9:
                L = new
        if (L == before).all():
            break
    return L


def views(V, T, N, axes, **k):
    "the panel with its own picture coordinates: every piece as it is seen from its direction. Corners on borders are doubled"
    axes = unit(np.asarray(axes, float))
    L = divide(V, T, N, axes, **k)
    key = (T + len(V) * L[:, None]).ravel()
    u, ix = np.unique(key, return_inverse=True)
    i, l = u % len(V), u // len(V)
    s = unit(np.cross(np.where(np.abs(axes[:, 2:]) > 0.7, [1.0, 0, 0], [0, 0, 1.0]), axes))
    t = np.cross(axes, s)
    P = V[i]
    uv = np.stack([(P * s[l]).sum(1), (P * t[l]).sum(1)], 1) + np.array([10.0, 0]) * l[:, None]
    return P, ix.reshape(-1, 3), N[i], uv, L
