"""Cameras of the photos: from a place in the world to a pixel and back (the models of OpenSfM), and the survey's houses as lines and triangles"""

from photos import *
import sys, pickle, numpy as np


def project(cam, X):
    """X (n,3) in the camera's axes (x right, y down, z ahead) -> pixels, valid"""
    w, h = cam["width"], cam["height"]
    big = max(w, h)
    f = cam.get("focal", cam.get("focal_x", 0.85))
    k1, k2 = cam.get("k1", 0), cam.get("k2", 0)
    x, y, z = X.T
    t = cam["projection_type"]
    if t in ("spherical", "equirectangular"):
        lon = np.arctan2(x, z)
        lat = np.arctan2(-y, np.hypot(x, z))
        return np.c_[(lon / (2 * np.pi) + 0.5) * w, (0.5 - lat / np.pi) * h], np.ones(len(X), bool)
    if t == "fisheye":
        r = np.hypot(x, y)
        th = np.arctan2(r, z)
        td = th * (1 + th * th * (k1 + th * th * k2))
        s = f * td / np.maximum(r, 1e-9)
        u, v = s * x, s * y
        ok = th < 1.45
    else:
        zz = np.where(z > 0.05, z, 1.0)
        a, b = x / zz, y / zz
        r2 = a * a + b * b
        d = 1 + r2 * (k1 + r2 * k2)
        u, v = f * d * a, f * d * b
        ok = (z > 0.05) & (r2 < 2.2)
    return np.c_[u * big + w / 2, v * big + h / 2], ok


def edges(B, at, reach=70):
    """the sharp edges of the houses near a place: (n,2,3) and which kind: 1 ridge or gable of a roof, 2 foot or corner of a wall"""
    from collections import defaultdict

    out = []
    kind = []
    for g, d in B:
        c = np.array(g.centroid.coords[0])
        if np.linalg.norm(c - at[:2]) > reach:
            continue
        seen = defaultdict(list)
        for k, rs in (("roof", d["roofs"]), ("wall", d["walls"])):
            for r in rs:
                n = np.cross(r, np.roll(r, -1, 0)).sum(0)
                n /= np.linalg.norm(n) + 1e-9
                for a, b in zip(r, np.roll(r, -1, 0)):
                    seen[tuple(sorted((tuple(np.round(a, 1)), tuple(np.round(b, 1)))))].append((k, n, a, b))
        for l in seen.values():
            if np.linalg.norm(l[0][2] - l[0][3]) < 0.4:
                continue
            if len(l) > 1 and min(abs(l[0][1] @ m[1]) for m in l[1:]) > 0.98:
                continue
            out.append((l[0][2], l[0][3]))
            kind.append(1 if any(m[0] == "roof" for m in l) else 2)
    return np.array(out), np.array(kind)


class Scene:
    def __init__(s, B):
        from mesh import triangulate
        import shapely.geometry as sg, rays

        T = []
        s.own = []
        for i, (g, d) in enumerate(B):
            for j, r in enumerate(d["walls"] + d["roofs"]):
                n = np.cross(r, np.roll(r, -1, 0)).sum(0)
                n /= np.linalg.norm(n) + 1e-12
                u = np.cross(n, [0, 0, 1.0])
                u = np.array([1.0, 0, 0]) if np.linalg.norm(u) < 1e-3 else u / np.linalg.norm(u)
                v = np.cross(n, u)
                o = r[0]
                p = sg.Polygon(np.c_[(r - o) @ u, (r - o) @ v])
                p = p if p.is_valid else p.buffer(0)
                try:
                    t = np.asarray(triangulate(p)).reshape(-1, 3, 2)
                except Exception:
                    continue
                if len(t):
                    T.append(o + t[..., :1] * u + t[..., 1:] * v)
                    s.own += [(i, j)] * len(t)
        s.t = np.concatenate(T)
        s.own = np.array(s.own)
        import embreex.rtcore_scene as rs, embreex.mesh_construction as mc

        s.scene = rs.EmbreeScene()
        mc.TriangleMesh(s.scene, s.t.astype(np.float32))

    def free(s, o, p, slack=0.35):
        """can p (n,3) be seen from o?"""
        d = p - o
        L = np.linalg.norm(d, axis=1)
        t = s.scene.run(np.broadcast_to(o, p.shape).astype(np.float32).copy(), (d / L[:, None]).astype(np.float32), query="DISTANCE")
        return t > L - slack
