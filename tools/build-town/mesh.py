"""Collects triangles per material and writes them as indexed meshes."""
import numpy as np
import shapely
from scipy.spatial import cKDTree

FINE = 1 / 200  # corners are stored in steps of this (m): export.py
# barrier: as atlas, but cut away in front of the camera; front: photographs of walls, the red of the tint is the number of the page
MATERIALS = ["asphalt", "paving", "grass", "atlas", "roof", "leaf", "barrier", "front"]


class Bag:
    """Triangles: position (m), normal, texture coordinate, colour (tint r g b, 0..1) and shade (0..1)."""

    def __init__(self):
        self.parts = {m: [] for m in MATERIALS}
        self.lit = []  # window panes with light behind them: four corners (m), how bright it is (0..1)

    def add(self, mat, pos, uv=None, col=(1, 1, 1), shade=1.0, normal=None):
        """pos: (n, 3, 3) triangles, counter-clockwise seen from outside. The rest is broadcast to them."""
        p = np.asarray(pos, float).reshape(-1, 3, 3)
        if not len(p):
            return
        if normal is None:
            nr = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            size = np.linalg.norm(nr, axis=1)
            ok = size > 1e-7
            p, nr = p[ok], nr[ok] / size[ok, None]
            nr = np.repeat(nr[:, None], 3, 1)
        else:
            ok = np.ones(len(p), bool)
            nr = np.broadcast_to(np.asarray(normal, float), p.shape) if np.ndim(normal) != 2 or np.shape(normal)[0] != len(p) else np.repeat(np.asarray(normal)[:, None], 3, 1)

        def per_corner(v, k):
            v = np.asarray(v, float)
            if v.ndim == 3 and v.shape[0] == 1:
                v = np.broadcast_to(v, (len(ok), 3, v.shape[2]))
            if v.ndim == 3 or (k == 1 and v.ndim == 2 and v.shape[1] == 3 and v.shape[0] == len(ok)):
                v = v.reshape(len(ok), 3, k)[ok]
            elif v.ndim == 2 and v.shape == (len(ok), k):
                v = np.repeat(v[ok][:, None], 3, 1)
            return np.broadcast_to(v.reshape(v.shape if v.ndim else (1,)), (len(p), 3, k)).copy()

        t = per_corner(uv if uv is not None else (0, 0), 2)
        c = per_corner(col, 3)
        a = per_corner(shade, 1)
        self.parts[mat].append(np.concatenate([p, nr, t, c, a], -1))

    def join(self, parts):
        for m, p in parts.items():
            self.parts[m] += p

    def quads(self, mat, a, b, c, d, uv=None, col=(1, 1, 1), shade=None, normal=None):
        """Quads a b c d, counter-clockwise from outside; uv: (n, 4, 2); shade: (n, 4)."""
        q = np.stack([np.asarray(v, float).reshape(-1, 3) for v in (a, b, c, d)], 1)
        k = [0, 1, 2, 0, 2, 3]
        t = None if uv is None else np.broadcast_to(np.asarray(uv, float), (len(q), 4, 2))[:, k].reshape(-1, 3, 2)
        s = 1.0 if shade is None else np.broadcast_to(np.asarray(shade, float), (len(q), 4))[:, k].reshape(-1, 3)
        cc = np.asarray(col, float)
        if cc.ndim == 2:
            cc = np.repeat(cc, 2, 0)
        nn = None if normal is None else np.repeat(np.broadcast_to(np.asarray(normal, float), (len(q), 3)), 2, 0)
        self.add(mat, q[:, k].reshape(-1, 3, 3), t, cc, s, nn)

    def box(self, mat, centre, size, yaw=0.0, uv=None, col=(1, 1, 1), shade=1.0, bottom=False):
        """A box (size along its own x, y, z), standing on centre's z; every face shows the texture rectangle uv."""
        sx, sy, sz = (v / 2 for v in size)
        ca, sa = np.cos(yaw), np.sin(yaw)
        cx, cy, cz = centre

        def v(x, y, z):
            return (cx + ca * x - sa * y, cy + sa * x + ca * y, cz + z)

        f = [(v(-sx, -sy, 0), v(sx, -sy, 0), v(sx, -sy, 2 * sz), v(-sx, -sy, 2 * sz)), (v(sx, -sy, 0), v(sx, sy, 0), v(sx, sy, 2 * sz), v(sx, -sy, 2 * sz)),
             (v(sx, sy, 0), v(-sx, sy, 0), v(-sx, sy, 2 * sz), v(sx, sy, 2 * sz)), (v(-sx, sy, 0), v(-sx, -sy, 0), v(-sx, -sy, 2 * sz), v(-sx, sy, 2 * sz)),
             (v(-sx, -sy, 2 * sz), v(sx, -sy, 2 * sz), v(sx, sy, 2 * sz), v(-sx, sy, 2 * sz))]
        if bottom:
            f.append((v(-sx, sy, 0), v(sx, sy, 0), v(sx, -sy, 0), v(-sx, -sy, 0)))
        t = [[(uv[0], uv[1]), (uv[2], uv[1]), (uv[2], uv[3]), (uv[0], uv[3])]] * len(f) if uv is not None else None
        a = np.array(f)
        self.quads(mat, a[:, 0], a[:, 1], a[:, 2], a[:, 3], t, col, shade)

    def extrude(self, mat, pts, z, profile, per=1.0, col=(1, 1, 1), uv=None, ends=True, jitter=None):
        """A cross-section pulled along a line. pts: (n, 2); z: ground heights; profile: (offset to the left, height, v, shade)
        from the bottom right over the top to the bottom left; per: metres per texture along the line; uv: one fixed point."""
        pts = np.asarray(pts, float)
        d = np.diff(pts, axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], 1) / (np.linalg.norm(d, axis=1)[:, None] + 1e-12)
        m = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]])
        m[1:-1] /= np.maximum((m[1:-1] ** 2).sum(1), 1.0)[:, None] / 2  # mitred corners
        u = np.r_[0, np.cumsum(np.linalg.norm(d, axis=1))] / per
        q = np.array([np.c_[pts + m * o, z + h] for o, h, _, _ in profile])  # profile point x line point x 3
        a, b = u[:-1] - np.floor(u[:-1]), u[1:] - np.floor(u[:-1])  # start near zero in every piece
        if jitter is not None:
            q = q + jitter
        for i in range(len(profile) - 1):
            v0, v1, s0, s1 = profile[i][2], profile[i + 1][2], profile[i][3], profile[i + 1][3]
            A, B, C, D = q[i, :-1], q[i, 1:], q[i + 1, 1:], q[i + 1, :-1]
            t = [[uv] * 4] if uv is not None else np.stack([np.c_[a, 0 * a + v0], np.c_[b, 0 * a + v0], np.c_[b, 0 * a + v1], np.c_[a, 0 * a + v1]], 1)
            c = col if np.ndim(col) == 1 else np.asarray(col)[:-1]
            self.quads(mat, A, B, C, D, t, c, [[s0, s0, s1, s1]])
        for k, turn in ((0, -1), (-1, 1)) if ends else ():
            c = q[:, k].mean(0)
            fan = np.stack([np.broadcast_to(c, q[1:, k].shape), q[:-1, k], q[1:, k]], 1)[:, ::turn]
            w = np.array([[o, h] for o, h, _, _ in profile])
            tw = np.stack([(w[:, 0] + 1.0) / per, np.array([p[2] for p in profile])], -1)
            mid = tw.mean(0)
            tt = [[uv] * 3] if uv is not None else np.stack([np.broadcast_to(mid, tw[1:].shape), tw[:-1], tw[1:]], 1)[:, ::turn]
            self.add(mat, fan, tt, col if np.ndim(col) == 1 else np.asarray(col)[k], 0.8)

    def mark(self):
        """How much there is by now."""
        return {m: len(p) for m, p in self.parts.items()}

    def weld(self, piece, beside=(), mats=("atlas", "front"), near=0.001, other=0.006):
        """Pieces of a wall meet where one has a corner and the other only an edge. The edge gets that corner, too: otherwise one
        sees through between them here and there, because corners are rounded to half centimetres, and the light would not fit.

        piece: from where to where it is, two results of mark(); beside: others that may touch it; near, other: so far from an edge
        (m) a corner of its own or of another one counts as on it. -> how many triangles were cut up"""
        get = lambda p: {m: np.concatenate(self.parts[m][p[0][m] : p[1][m]]) for m in mats if p[1][m] > p[0][m]}
        new = get(piece)
        if not new:
            return 0
        corners = lambda parts: np.concatenate([t[..., :3].reshape(-1, 3) for t in parts.values()] + [np.zeros((0, 3))])
        V = corners(new)
        lo, hi = V.min(0) - 0.1, V.max(0) + 0.1
        more = np.concatenate([np.zeros((0, 3))] + [corners(get(p)) for p in beside])
        more = more[((more > lo) & (more < hi)).all(1)]
        if len(more):
            away, k = cKDTree(more).query(V)
            V = np.where(away[:, None] < other, more[k], V)  # the same corner of both, but for a few millimetres
            at = 0
            for t in new.values():
                t[..., :3] = V[at : at + 3 * len(t)].reshape(-1, 3, 3)
                at += 3 * len(t)
        keep = np.unique(np.round(np.concatenate([V, more]) / FINE), axis=0, return_index=True)[1]
        reach = np.where(keep < len(V), near, other)
        V = np.concatenate([V, more])[keep]
        tree, cut = cKDTree(V), 0
        for m, t in new.items():
            a, b = t[:, :, :3], t[:, [1, 2, 0], :3]
            way = (b - a).reshape(-1, 3)
            length = np.linalg.norm(way, axis=1)
            found = tree.query_ball_point(((a + b) / 2).reshape(-1, 3), length / 2)
            edge = np.repeat(np.arange(len(found)), [len(f) for f in found])
            v = np.concatenate([np.asarray(f, int) for f in found])
            off = V[v] - a.reshape(-1, 3)[edge]
            f = (off * way[edge]).sum(1) / np.maximum(length[edge], 1e-9) ** 2
            aside = np.linalg.norm(off - way[edge] * f[:, None], axis=1)
            on = (aside < reach[v]) & (f * length[edge] > 2 * near) & ((1 - f) * length[edge] > 2 * near)
            more, none = {}, set()
            for e, k, at in zip(edge[on], v[on], f[on]):
                more.setdefault(e // 3, [[], [], []])[e % 3].append((at, k))
                if np.abs(V[k] - t[e // 3, (e + 2) % 3, :3]).max() < near:
                    none.add(e // 3)  # its third corner lies on the opposite edge: there is nothing of it
            out = [np.zeros((0, 3, t.shape[2]))]
            for i, sides in more.items():
                if i in none:
                    continue
                rings = []
                for c in range(3):
                    p, q = t[i, c], t[i, (c + 1) % 3]
                    own = [p + (q - p) * at for at, _ in sorted(sides[c])]
                    for r, (_, k) in zip(own, sorted(sides[c])):
                        r[:3] = V[k]
                    rings.append([p, *own])
                out.append(_split(rings))
            t = np.concatenate([np.delete(t, list(more), 0)] + [np.array(o).reshape(-1, 3, t.shape[2]) for o in out])
            q = np.round(t[..., :3] / FINE)
            flat = (q == q[:, [1, 2, 0]]).all(2).any(1)  # two of its corners end up in the same place
            a, b = piece[0][m], piece[1][m]
            self.parts[m][a:b] = [t[~flat]] + [t[:0]] * (b - a - 1)  # as many as before
            cut += len(more)
        return cut

    def triangles(self, mat):
        return np.concatenate(self.parts[mat]) if self.parts[mat] else np.zeros((0, 3, 12))


def _split(sides):
    """Cuts a triangle up. sides: for each side the corner it begins at, and the new corners along it."""
    if all(len(s) == 1 for s in sides):
        return [[s[0] for s in sides]]
    size = [np.linalg.norm(sides[(k + 1) % 3][0][:3] - s[0][:3]) if len(s) > 1 else 0 for k, s in enumerate(sides)]
    k = int(np.argmax(size))
    a, b, c = sides[k], sides[(k + 1) % 3], sides[(k + 2) % 3]
    at = [np.linalg.norm(r[:3] - a[0][:3]) for r in a]
    m = 1 + int(np.argmin(np.abs(np.array(at[1:]) - size[k] / 2)))  # the new corner nearest to the middle
    return _split([a[:m], [a[m]], c]) + _split([a[m:], b, [c[0]]])


def triangulate(poly):
    """Counter-clockwise triangles (n, 3, 2) of a polygon."""
    out = []
    for g in getattr(poly, "geoms", [poly]):
        if g.geom_type != "Polygon" or g.area < 1e-4:
            continue
        for t in shapely.constrained_delaunay_triangles(g).geoms:
            out.append(np.asarray(t.exterior.coords)[:3, :2])
    if not out:
        return np.zeros((0, 3, 2))
    t = np.array(out)
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    t[turn < 0] = t[turn < 0][:, ::-1]
    return t[np.abs(turn) > 1e-5]
