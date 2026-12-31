"""Pulls the pose of a photo onto its picture: the sharp edges of the survey's houses are looked for in the photo, across each edge, and the camera is moved until they fit. From several starts; the one whose edges are found best wins."""

from photos import *
import sys, pickle, time, numpy as np
from cam import *
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation as Rot

SIZE = 1344


class Photo:
    def __init__(s, i, cam):
        im = Image.open(WORK + f"img/{i}.jpg")
        im.draft("RGB", (SIZE, SIZE))
        im = im.convert("RGB").resize((SIZE, round(SIZE * im.height / im.width)), Image.BOX)
        a = np.asarray(im, np.float32)
        s.rgb = a
        g = a @ np.array([0.3, 0.55, 0.15], np.float32)
        s.k = SIZE / cam["width"]
        s.lev = {}
        for sg in (3.0, 1.5, 0.9):
            b = gaussian_filter(g, sg)
            gy, gx = np.gradient(b)
            m = np.hypot(gx, gy)
            t = np.percentile(m, 90) + 0.5
            s.lev[sg] = (gx / t, gy / t)


def samples(E, K, C, R, cam, k, S, h, w, step=0.35):
    P, D, Q = [], [], []
    for (a, b), q in zip(E, K):
        n = max(1, int(np.linalg.norm(b - a) / step))
        f = (np.arange(n) + 0.5) / n
        P.append(a + f[:, None] * (b - a))
        D.append(np.broadcast_to((b - a) / np.linalg.norm(b - a), (n, 3)))
        Q += [q] * n
    P = np.concatenate(P)
    D = np.concatenate(D)
    Q = np.array(Q)
    uv, ok = project(cam, (P - C) @ R.T)
    uv = uv * k
    ok &= (uv[:, 0] > 6) & (uv[:, 0] < w - 6) & (uv[:, 1] > 6) & (uv[:, 1] < h * 0.93)
    P, D, Q = P[ok], D[ok], Q[ok]
    if not len(P):
        return P, D, Q
    see = S.free(C, P)
    return P[see], D[see], Q[see]


def score(ph, P, D, Q, C, R, cam, sg, r):
    """for every sample: how far across the edge the photo has its edge, and how sure"""
    uv, ok = project(cam, (P - C) @ R.T)
    uv2, ok2 = project(cam, (P + D * 0.05 - C) @ R.T)
    uv = uv * ph.k
    t = uv2 * ph.k - uv
    L = np.linalg.norm(t, axis=1)
    ok &= ok2 & (L > 1e-6)
    t = t / np.maximum(L, 1e-9)[:, None]
    n = np.c_[-t[:, 1], t[:, 0]]
    o = np.arange(-r, r + 1)
    X = uv[:, 0, None] + n[:, :1] * o
    Y = uv[:, 1, None] + n[:, 1:] * o
    gx, gy = ph.lev[sg]
    g = map_coordinates(gx, [Y, X], order=1, mode="nearest") * n[:, :1] + map_coordinates(gy, [Y, X], order=1, mode="nearest") * n[:, 1:]
    g = np.minimum(np.abs(g), 2.0)
    return uv, n, o, g, ok


def snap(ph, E, K, S, C, R, cam, rounds=((3.0, 34, 6), (1.5, 16, 7), (0.9, 7, 8)), prior=(1.2, 1.2, 0.6, 2.5, 2.5, 4.0)):
    h, w = ph.rgb.shape[:2]
    C0 = C.copy()
    p = np.zeros(6)
    R0 = R.copy()
    wt = {1: 1.0, 2: 0.7}
    sd = np.array([*prior[:3], *np.radians(prior[3:])])
    last = None

    def place(p):
        return C0 + p[:3], R0 @ Rot.from_rotvec(p[3:]).as_matrix().T

    for sg, r, n in rounds:
        for it in range(n):
            C, R = place(p)
            if it % 3 == 0:
                P, D, Q = samples(E, K, C, R, cam, ph.k, S, h, w)
            if len(P) < 40:
                return None
            uv, nn, o, g, ok = score(ph, P, D, Q, C, R, cam, sg, r)
            a = g * np.exp(-0.5 * (o / (0.55 * r)) ** 2)
            j = a.argmax(1)
            e = o[j].astype(float)
            c = a[np.arange(len(a)), j]
            near = np.linalg.norm(P - C, axis=1)
            q = np.array([wt[x] for x in Q]) * np.minimum(c, 1.0) ** 2 * ok * np.minimum(1, 25 / near)  # far edges count less: they are many
            J = np.zeros((len(P), 6))
            for a_ in range(6):
                d = np.zeros(6)
                d[a_] = 0.02 if a_ < 3 else 0.002
                C1, R1 = place(p + d)
                u1, _ = project(cam, (P - C1) @ R1.T)
                J[:, a_] = ((u1 * ph.k - uv) * nn).sum(1) / d[a_]
            s = max(1.5, 0.35 * r)
            q = q / (1 + (e / s) ** 2) / s**2
            A = (J * q[:, None]).T @ J + np.diag(1 / sd**2)
            p = p + np.linalg.solve(A, (J * q[:, None]).T @ e - p / sd**2)
    C, R = place(p)
    P, D, Q = samples(E, K, C, R, cam, ph.k, S, h, w)
    if len(P) < 40:
        return None
    uv, nn, o, g, ok = score(ph, P, D, Q, C, R, cam, 0.9, 8)
    hit = np.minimum(g[:, 6:11].max(1), 1.0) - np.minimum(np.median(g, 1), 1.0)
    near = np.linalg.norm(P - C, axis=1)
    q = np.minimum(1, 25 / near) * ok
    return C, R, float((hit * q).sum() / q.sum()), int(ok.sum()), p
