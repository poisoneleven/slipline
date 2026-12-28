"""Reads the whole town again from the file that export.py wrote: every triangle and every tree, for sight.py and chapters.py."""
import struct
import zlib

import numpy as np

from export import STEP, UV, UV_WRAP, VERSION
from mesh import MATERIALS

TREES = 14  # the first models: seven detailed trees one metre high, then the same seven in simple
TREE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("height", "<f4"), ("turn", "<f4"), ("model", "u1"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
GATE = np.dtype([("model", "<i4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("yaw", "<f4"), ("from", "<f4"), ("to", "<f4")])


def _undelta16(b, at, n):
    z = np.frombuffer(b, np.uint8, n, at).astype(np.int64) | np.frombuffer(b, np.uint8, n, at + n).astype(np.int64) << 8
    return np.cumsum((z >> 1) ^ -(z & 1)) & 0xFFFF, at + 2 * n


def _undelta8(b, at, n):
    return np.cumsum(np.frombuffer(b, np.uint8, n, at).astype(np.int64)) & 255, at + n


class Mesh:
    """Corners as whole numbers (position in steps, normal ±127, texture in the material's steps, colour 0..255) and triangles."""

    def __init__(self, pos, normal, uv, colour, tri, material):
        self.pos, self.normal, self.uv, self.colour, self.tri, self.material = pos, normal, uv, colour, tri, material

    @staticmethod
    def join(parts):
        base = np.cumsum([0] + [len(p.pos) for p in parts])
        cat = lambda name: np.concatenate([getattr(p, name) for p in parts])
        return Mesh(cat("pos"), cat("normal"), cat("uv"), cat("colour"), np.concatenate([p.tri + b for p, b in zip(parts, base)]), cat("material"))


def _unpack(data, block):
    raw = zlib.decompress(data[block["at"] : block["at"] + block["packed"]], -15)
    at, parts = 1, []
    for _ in range(raw[0]):
        m, nv, ni = struct.unpack_from("<Bii", raw, at)
        at += 9
        cols = []
        for kind in "sssbbbssbbbb":
            v, at = _undelta16(raw, at, nv) if kind == "s" else _undelta8(raw, at, nv)
            cols.append(v)
        tri, at = _undelta16(raw, at, ni)
        normal = ((np.stack(cols[3:6], 1) + 128) & 255) - 128
        parts.append(Mesh(np.stack(cols[:3], 1), normal, np.stack(cols[6:8], 1), np.stack(cols[8:12], 1), tri.reshape(-1, 3), np.full(ni // 3, m, np.int8)))
    n, = struct.unpack_from("<i", raw, at)
    return parts, np.frombuffer(raw, TREE, n, at + 4)


class Town:
    """solid: one mesh of everything but trees and barriers, positions in steps from (0, 0, 0). trees: all of them."""

    def __init__(self, path):
        d = open(path, "rb").read()
        assert d[:4] == b"TOWN"
        version, n, arrays, tiles, models, gates = struct.unpack_from("<6i", d, 4)
        assert version == VERSION, "not the workshop's own file"
        at = 28
        self.length, self.lap = n, {}
        for _ in range(arrays):
            self.lap[d[at : at + 16].rstrip(b"\0").decode()] = np.frombuffer(d, "<f4", n, at + 16).copy()
            at += 16 + 4 * n
        k, = struct.unpack_from("<i", d, at)
        self.notes = d[at + 4 : at + 4 + k].decode()
        at += 4 + k
        table = []
        for _ in range(tiles + models + 1):
            v = struct.unpack_from("<fffffii", d, at)
            table.append({"origin": np.array(v[:3], float), "a": v[3], "b": v[4], "packed": v[5], "size": v[6], "head": v[:5]})
            at += 28
        self.gates = np.frombuffer(d, GATE, gates, at)
        at += GATE.itemsize * gates
        for b in table:
            b["at"] = at
            b["blob"] = d[at : at + b["packed"]]
            at += b["packed"]
        assert at == len(d)
        self.models, self.side = table[tiles:-1], table[-1]
        parts, trees = [], []
        for b in table[:tiles]:
            p, t = _unpack(d, b)
            for q in p:
                q.pos = q.pos + np.round(b["origin"] / STEP).astype(np.int64)
            parts += p
            trees.append(t)
        self.solid = Mesh.join(parts)
        self.trees = np.concatenate(trees)
        # trees only stand in four ways: then the shade inside their crowns and their pictures can be made beforehand
        self.trees["turn"] = np.round(self.trees["turn"] / (np.pi / 2)) % 4 * (np.pi / 2)
        self.shapes = []
        for b in self.models[:TREES]:
            p, _ = _unpack(d, b)
            self.shapes.append([(MATERIALS[q.material[0]], q.pos * b["a"] + b["origin"], q) for q in p])
        self.barriers = [np.concatenate([q.pos[q.tri] * b["a"] + b["origin"] for q in _unpack(d, b)[0]]) if any(self.gates["model"] == TREES + i) else None for i, b in enumerate(self.models[TREES:])]

    def plant(self, k, shape=None):
        """The triangles of a tree where it stands: [(material, corners (n, 3, 3) in metres)]."""
        t = self.trees[k]
        c, s = np.cos(t["turn"]), np.sin(t["turn"])
        out = []
        for m, q, mesh in self.shapes[t["model"] if shape is None else shape]:
            p = np.stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1], q[:, 2]], 1) * t["height"] + [t["x"], t["y"], t["z"]]
            out.append((m, p[mesh.tri]))
        return out


def uv_steps(material):
    return UV.get(material, UV_WRAP)
