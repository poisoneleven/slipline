"""Where each photo was taken, put right by the official walls. The point clouds that come with the photos lie a little off (GPS); their points on house fronts are moved onto the walls of the survey (point to line, robust), for each photo with what it has around it."""

from photos import *
import sys, os, json, glob, zlib, pickle, time, numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

from pyproj import Transformer
from common import E0, N0
from sfmload import load

ECEF = Transformer.from_crs(4978, 4258, always_xy=True)
GEO = Transformer.from_crs(4326, 4978, always_xy=True)
UTM = Transformer.from_crs(4258, 25832, always_xy=True)


def frame(ref):
    """ENU of a cloud -> local metres: scale, rotation about z, shift (fitted, exact to centimetres within some 100 m)"""
    lo, la, al = np.radians(ref["longitude"]), np.radians(ref["latitude"]), ref.get("altitude", 0.0)
    o = np.array(GEO.transform(ref["longitude"], ref["latitude"], al, radians=False))
    s, c, S, C = np.sin(lo), np.cos(lo), np.sin(la), np.cos(la)
    A = np.array([[-s, c, 0], [-S * c, -S * s, C], [C * c, C * s, S]])
    e = np.array([(x, y, 0.0) for x in (-600, 0, 600) for y in (-600, 0, 600)])
    g = e @ A + o
    lon, lat, h = ECEF.transform(*g.T)
    E, N = UTM.transform(lon, lat)
    q = np.stack([E - E0, N - N0], -1)
    a = e[:, 0] + 1j * e[:, 1]
    b = q[:, 0] + 1j * q[:, 1]
    k = ((b - b.mean()) * np.conj(a - a.mean())).sum() / (abs(a - a.mean()) ** 2).sum()
    t = b.mean() - k * a.mean()
    return k, t


class Walls:
    def __init__(s):
        B = pickle.load(open(WORK + "walls1.pkl", "rb"))
        seg = []
        for i, (g, d) in enumerate(B):
            for j, r in enumerate(d["walls"]):
                n = np.cross(np.roll(r, -1, 0), r).sum(0)
                n /= np.linalg.norm(n) + 1e-12
                if abs(n[2]) > 0.3:
                    continue
                u = np.array([-n[1], n[0]])
                L = np.hypot(*u)
                u /= L
                t = r[:, :2] @ u
                a = r[np.argmin(t), :2]
                b = r[np.argmax(t), :2]
                if t.ptp() < 0.8 if hasattr(t, "ptp") else np.ptp(t) < 0.8:
                    continue
                seg.append((i, j, *a, *b, r[:, 2].min(), r[:, 2].max(), *(n[:2] / np.hypot(*n[:2]))))
        s.seg = np.array(seg)
        L = np.hypot(s.seg[:, 4] - s.seg[:, 2], s.seg[:, 5] - s.seg[:, 3])
        pts, own = [], []
        for k, (q, l) in enumerate(zip(s.seg, L)):
            m = max(2, int(l / 0.25))
            f = (np.arange(m) + 0.5) / m
            pts.append(q[2:4] + f[:, None] * (q[4:6] - q[2:4]))
            own += [k] * m
        s.p = np.concatenate(pts)
        s.own = np.array(own)
        s.tree = cKDTree(s.p)
        s.B = B


W = None


def fit(P, c, rounds=((3.0, 8), (1.5, 8), (0.7, 10), (0.4, 10))):
    """moves points P (n,3) onto the walls: x -> c + (1+ds) R(th) (x-c) + d; only what lies on walls counts"""
    x = P[:, :2] - c
    th = 0.0
    k = 0.0
    d = np.zeros(2)
    inl = 0
    res = 9
    for sig, n in rounds:
        for _ in range(n):
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            q = (1 + k) * x @ R.T + c + d
            D, I = W.tree.query(q, distance_upper_bound=3 * sig)
            ok = np.isfinite(D)
            if ok.sum() < 25:
                return None
            w = W.own[I[ok]]
            N = W.seg[w, 8:10]
            e = ((W.p[I[ok]] - q[ok]) * N).sum(1)
            y = q[ok] - c - d
            z = P[ok, 2]
            good = (z > W.seg[w, 6] + 1.0) & (z < W.seg[w, 7] + 0.3)
            g = np.exp(-((D[ok] / sig) ** 2)) * good
            J = np.c_[N, N[:, 1] * y[:, 0] - N[:, 0] * y[:, 1], (N * y).sum(1)]
            H = (J * g[:, None]).T @ J + np.diag([1e-3, 1e-3, 25.0 * sig, 400.0 * sig])
            s = np.linalg.solve(H, (J * g[:, None]).T @ e - np.array([0, 0, 0 * th, 400.0 * sig * k * 0]))
            d = d + s[:2]
            th += s[2]
            k += s[3]
        inl = float(g.sum())
        res = float(np.sqrt((g * e * e).sum() / max(1e-9, g.sum())))
    return d, th, k, inl, res, int(ok.sum())


def clouds():
    P = {p["id"]: p for p in json.load(open(WORK + "photos.json"))}
    of = json.load(open(WORK + "cluster_of.json"))
    by = {}
    for i, p in P.items():
        by[(p["sequence"], p["captured_at"])] = i
    for f in sorted(glob.glob(WORK + "sfm/*.bin")):
        k = os.path.basename(f)[:-4]
        for r in load(k):
            k0, t0 = frame(r["reference_lla"])
            yaw = np.angle(k0)
            s0 = abs(k0)
            r["points"] = r.get("points") or {}
            X = np.array([p["coordinates"] for p in r["points"].values()]).reshape(-1, 3)
            z = k0 * (X[:, 0] + 1j * X[:, 1]) + t0
            Q = np.c_[z.real, z.imag, X[:, 2]]
            col = np.array([p["color"] for p in r["points"].values()])
            shots = []
            for sid, s in r["shots"].items():
                i = by.get((s.get("skey"), round(s["capture_time"] * 1000)))
                Rm = Rot.from_rotvec(s["rotation"]).as_matrix()
                o = -Rm.T @ np.array(s["translation"])
                w = k0 * (o[0] + 1j * o[1]) + t0
                Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
                shots.append(dict(id=i, key=sid, c=np.array([w.real, w.imag, o[2]]), R=Rm @ Rz.T, cam=r["cameras"][s["camera"]], cluster=k))
            yield k, Q, col, shots


if __name__ == "__main__":
    W = Walls()
    print(len(W.seg), "walls")
    t0 = time.time()
    out = []
    for k, Q, col, shots in clouds():
        known = [s for s in shots if s["id"]]
        print(k, len(Q), "points", len(shots), "shots", len(known), "known", end=" ")
        if len(known):
            c = np.mean([s["c"][:2] for s in known], 0)
            zg = np.median([s["c"][2] for s in known])
            print("z camera %.1f" % zg, end=" ")
        out.append((k, Q, col, shots))
        print()
        if time.time() - t0 > 400:
            break
    pickle.dump(out, open(WORK + "clouds.pkl", "wb"))
    ids = {s["id"] for o in out for s in o[3] if s["id"]}
    print(len(out), "clouds", len(ids), "photos", round(time.time() - t0, 1), "s")
