"""Where the track lies: from the guard rails on the free map to the edges of the asphalt in the aerial photo.

1. The middle between rails that face each other gives a rough line; its pieces are joined to one lap.
2. Along that line the photo is rolled out, and the two edges of the asphalt are found in it (dynamic programming: the asphalt
   is grey, the grass beside it is not, a white line runs along most of its edges; in the shade of trees colours shift to
   blue). Where trees hide the road or a side road joins, the edges are carried on smoothly.

3. A few places are put right by hand.

    course.py            writes work/course.npz: the lap, one point per metre, with its width
"""
import collections
import heapq
import sys

import numba
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.spatial import Voronoi, cKDTree

from survey import WORK, frame, height, photo, rails, resample

# The Karussell: its rails run round the outside, so the line on its concrete ring is given by hand.
KARUSSELL = np.array([(356830, 5581992.5), (356795, 5581971), (356772.5, 5581960), (356757.5, 5581950), (356748.8, 5581935), (356748, 5581917.5), (356753.8, 5581902.5), (356767.5, 5581891), (356785, 5581888.8), (356802.5, 5581893.8), (356816, 5581907.5), (356825, 5581923.8), (356832.5, 5581940), (356850, 5581960)])
# T13, from the bridge along the grandstand to the first bend: there are no rails on the map, either.
T13 = np.array([(354300, 5578229.3), (354283.3, 5578230.7), (354270, 5578227.7), (354253.3, 5578220), (354233.3, 5578206), (354218, 5578193), (354206.2, 5578185.6), (354193.1, 5578186.5), (354184.4, 5578191), (354176.3, 5578196.3), (354170.6, 5578200.4), (354143.1, 5578223.1), (354125, 5578238.1), (354111.5, 5578250.4), (354090.3, 5578271.3), (354080.3, 5578283.6), (354071.3, 5578295), (354057.8, 5578313.8), (354044.8, 5578332.8), (354036.5, 5578347.5), (354026.5, 5578362), (354013.3, 5578371.7), (354000, 5578374.5), (353986.7, 5578370)])
# Where asphalt beside the track, bare earth or the exits mislead the search, its edges are read off the photo by eye: points on the
# left edge and on the right one opposite, metres east and north of (352000, 5578000).
HAND = [
    ("Adenauer Forst", [(896.9, 3394.4, 904.7, 3392.5), (898.1, 3402.4, 906.4, 3402.4), (896.6, 3411.1, 904.7, 3413.5), (892.4, 3419.1, 899.6, 3423.2), (886.5, 3426.4, 893.0, 3431.3), (879.6, 3433.9, 886.1, 3438.6), (876.1, 3438.2, 883.1, 3442.4), (873.0, 3443.0, 880.5, 3446.6), (870.5, 3448.3, 878.5, 3451.0), (868.8, 3453.9, 877.0, 3455.7), (867.9, 3459.7, 876.2, 3460.5), (867.9, 3465.5, 875.9, 3465.4), (868.5, 3471.2, 876.4, 3470.3), (870.0, 3476.8, 877.6, 3475.0), (871.9, 3482.1, 879.3, 3479.6), (874.5, 3487.2, 881.6, 3483.8), (877.6, 3491.9, 884.5, 3487.6), (881.1, 3496.1, 887.8, 3491.0), (884.7, 3500.0, 891.1, 3494.4), (888.4, 3503.8, 894.5, 3497.7), (895.9, 3510.7, 901.6, 3504.4), (903.4, 3517.4, 908.8, 3511.3), (908.7, 3522.0, 914.0, 3516.0)]),
    ("Hohenrain", [(2425.4, 328.8, 2420.2, 334.5), (2418.1, 322.1, 2412.8, 327.6), (2410.9, 315.2, 2405.5, 320.7), (2404.0, 307.9, 2398.0, 314.1), (2400.8, 304.3, 2394.1, 310.6), (2397.8, 300.8, 2390.2, 306.8), (2395.0, 297.2, 2386.4, 302.6), (2392.1, 293.2, 2383.1, 298.5), (2389.4, 288.8, 2380.4, 294.7), (2386.7, 284.5, 2377.7, 290.8), (2384.1, 280.3, 2375.2, 286.4), (2381.6, 276.2, 2372.8, 281.5), (2379.4, 272.0, 2370.4, 276.6), (2377.1, 267.8, 2368.4, 271.7), (2375.0, 263.5, 2366.6, 266.8), (2372.9, 258.9, 2365.1, 262.0), (2371.0, 254.2, 2363.6, 257.3), (2369.0, 249.5, 2362.1, 252.7), (2366.8, 244.7, 2360.3, 248.4), (2364.2, 239.9, 2358.1, 244.2), (2361.1, 235.4, 2355.5, 240.4), (2357.4, 231.2, 2352.5, 236.8), (2353.1, 227.6, 2348.9, 233.8), (2348.3, 224.6, 2344.9, 231.4), (2343.0, 222.4, 2340.6, 229.7), (2337.6, 221.0, 2336.0, 228.6), (2332.1, 220.4, 2331.3, 228.1), (2326.7, 220.5, 2326.5, 228.0), (2321.4, 221.0, 2321.8, 228.5), (2316.0, 221.8, 2317.3, 229.4), (2306.1, 224.0, 2307.8, 231.9), (2296.7, 225.8, 2297.4, 233.9), (2289.9, 226.4, 2290.2, 234.5), (2284.2, 226.4, 2283.7, 233.8), (2277.8, 225.2, 2276.2, 232.6), (2269.0, 222.0, 2266.0, 229.3), (2262.0, 218.7, 2258.5, 225.8)]),
    ("Breidscheid", [(2260.3, 4591.5, 2268.8, 4588.7), (2263.1, 4600.8, 2271.7, 4598.6), (2264.9, 4610.5, 2274.4, 4608.4), (2265.5, 4615.4, 2275.6, 4613.3), (2266.0, 4620.2, 2276.7, 4618.4), (2266.3, 4624.8, 2277.5, 4623.7), (2266.4, 4629.2, 2277.7, 4629.3), (2266.3, 4633.7, 2277.4, 4634.7), (2266.2, 4638.5, 2276.8, 4639.8), (2266.0, 4643.5, 2276.0, 4644.8), (2265.8, 4648.6, 2275.3, 4649.6), (2265.6, 4653.7, 2274.7, 4654.4), (2265.2, 4658.9, 2274.3, 4659.3), (2265.0, 4669.0, 2274.0, 4669.1)]),
    ("Antoniusbuche", [(3255.7, 1050.6, 3249.7, 1060.7), (3246.9, 1045.6, 3241.2, 1055.8), (3242.5, 1043.0, 3236.9, 1053.4), (3238.0, 1040.2, 3232.5, 1051.3), (3233.5, 1037.5, 3228.2, 1049.3), (3229.2, 1034.7, 3223.7, 1047.4), (3224.9, 1032.6, 3219.0, 1045.3), (3220.8, 1030.5, 3214.2, 1042.9), (3216.8, 1028.2, 3209.6, 1040.3), (3212.8, 1025.8, 3205.0, 1037.6), (3208.6, 1023.4, 3200.6, 1035.1), (3204.3, 1020.8, 3196.3, 1032.5), (3199.9, 1018.2, 3192.0, 1030.1), (3195.6, 1015.5, 3187.8, 1027.6), (3186.8, 1010.2, 3179.5, 1022.7), (3178.0, 1005.1, 3171.0, 1017.8), (3169.2, 1000.1, 3162.5, 1012.7), (3164.9, 997.5, 3158.2, 1010.1), (3160.7, 995.0, 3153.9, 1007.5), (3156.5, 992.3, 3149.5, 1005.0), (3152.2, 989.8, 3145.1, 1002.5), (3148.0, 987.4, 3140.7, 999.9), (3143.8, 984.9, 3136.3, 997.3), (3139.5, 982.6, 3132.0, 994.5), (3135.4, 980.3, 3127.7, 991.6), (3131.2, 977.8, 3123.5, 988.7), (3127.0, 975.1, 3119.4, 985.7), (3122.6, 972.5, 3115.4, 982.8), (3118.3, 969.8, 3111.4, 980.0), (3113.9, 967.2, 3107.4, 977.3), (3107.8, 963.4, 3101.6, 973.7)]),
]
START = np.array([354146.0, 5578220.6])  # metre 0: beside the grandstand, 28 m before the line
RING = (356786, 5581926, 36)  # x, y and size (m) of the Karussell
DU = 0.2  # m between two places across the road


# ------------------------------------------------------------------------------------ the rough line


def pieces():
    """Middle lines between rails that face each other."""
    P = np.vstack([[l.interpolate(t).coords[0] for t in np.arange(0, l.length, 2.0)] for l in rails()])
    P = P[np.unique(np.round(P, 1), axis=0, return_index=True)[1]]
    v = Voronoi(P)
    G = collections.defaultdict(list)
    for (a, b), (i, j) in zip(v.ridge_points, v.ridge_vertices):
        if i < 0 or j < 0:
            continue
        p, q, w = v.vertices[i], v.vertices[j], np.linalg.norm(P[a] - P[b])
        m = (p + q) / 2
        c = (P[a] - m) @ (P[b] - m) / (np.linalg.norm(P[a] - m) * np.linalg.norm(P[b] - m) + 1e-9)
        l = np.linalg.norm(p - q)
        if 6.5 < w < 34 and c < -0.75 and l < 30:
            G[i].append((j, l))
            G[j].append((i, l))

    def farthest(s):
        D, B, H = {s: 0.0}, {}, [(0.0, s)]
        while H:
            d, u = heapq.heappop(H)
            if d > D[u]:
                continue
            for x, l in G[u]:
                if d + l < D.get(x, 1e18):
                    D[x], B[x] = d + l, u
                    heapq.heappush(H, (d + l, x))
        e = max(D, key=D.get)
        return e, D, B

    done, out = set(), []
    for s in list(G):
        if s in done:
            continue
        a, D, _ = farthest(s)
        done |= set(D)
        b, D, B = farthest(a)
        if D[b] < 25:
            continue
        w = [b]
        while w[-1] != a:
            w.append(B[w[-1]])
        out.append(resample(v.vertices[w], closed=False))
    return out


def chain(left, start=(353988.0, 5578362.0)):
    """Joins the pieces to one closed lap, clockwise from T13."""
    unit = lambda v: v / np.linalg.norm(v)
    near = lambda p: min(np.linalg.norm(p[0] - start), np.linalg.norm(p[-1] - start))
    k = min(range(len(left)), key=lambda i: near(left[i]))
    q = left.pop(k)
    line, ring = [q if np.linalg.norm(q[0] - start) < np.linalg.norm(q[-1] - start) else q[::-1]], False
    while left:
        if not ring and np.linalg.norm(line[-1][-1] - (356761, 5581917)) < 8:
            ring = True
            line[-1] = line[-1][: np.argmin(np.linalg.norm(line[-1] - KARUSSELL[0], axis=1))]
            line.append(resample(KARUSSELL, closed=False))
            left = [p for p in left if np.linalg.norm(p.mean(0) - KARUSSELL.mean(0)) > 95 or len(p) > 300]
            r = left.pop(min(range(len(left)), key=lambda i: np.linalg.norm(left[i] - KARUSSELL[-1], axis=1).min()))
            r = r if np.linalg.norm(r[-1] - KARUSSELL[-1]) > np.linalg.norm(r[0] - KARUSSELL[-1]) else r[::-1]
            line.append(r[np.argmin(np.linalg.norm(r - KARUSSELL[-1], axis=1)) + 4 :])
        e, d, best = line[-1][-1], unit(line[-1][-1] - line[-1][-min(15, len(line[-1]))]), None
        for i, p in enumerate(left):
            for r in (p, p[::-1]):
                g, t = r[0] - e, unit(r[min(14, len(r) - 1)] - r[0])
                m = np.linalg.norm(g)
                ahead = g @ d / (m + 1e-9) if m > 6 else 1
                if m < 230 and ahead > 0.2 and t @ d > -0.6:
                    c = m * (2 - ahead) + 12 * (1 - t @ d)
                    if best is None or c < best[0]:
                        best = c, i, r
        if best is None:
            break
        left.pop(best[1])
        line.append(best[2])
    out = [line[0]]
    for a, b in zip(line, line[1:] + line[:1]):  # gaps are bridged by smooth curves
        e, g = a[-1], b[0]
        m = np.linalg.norm(g - e)
        if m > 4:
            ta, tb, t = unit(a[-1] - a[-min(12, len(a))]), unit(b[min(11, len(b) - 1)] - b[0]), np.linspace(0, 1, max(3, int(m)))[1:-1, None]
            out.append((2 * t**3 - 3 * t**2 + 1) * e + (t**3 - 2 * t**2 + t) * m * ta + (-2 * t**3 + 3 * t**2) * g + (t**3 - t**2) * m * tb)
        if b is not line[0]:
            out.append(b)
    lap = resample(np.vstack(out))
    a, b = (int(np.argmin(np.linalg.norm(lap - q, axis=1))) for q in (T13[0], T13[-1]))
    lap = np.vstack([np.roll(lap, -b, 0)[: (a - b) % len(lap)], resample(T13, closed=False)])
    return resample(gaussian_filter1d(resample(lap), 5, axis=0, mode="wrap"))


# ------------------------------------------------------------------------------------ the edges of the asphalt


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def across(p, U):
    t, n = frame(p)
    return p[:, None, 0] + n[:, None, 0] * U, p[:, None, 1] + n[:, None, 1] * U


def look(p, U):
    """At every place beside the line: how much it looks like asphalt, how far that can be trusted, and where a white line may be."""
    x, y = across(p, U)
    c, top = photo(x, y), height("dom1", x, y)
    cover = top - height("dgm1", x, y)
    s = c.sum(-1) + 6
    green, warm, L = (2 * c[..., 1] - c[..., 0] - c[..., 2]) / s, (c[..., 0] - c[..., 2]) / s, s / 3
    lit = np.clip((L - 45) / 45, 0, 1)  # in the shade everything is bluer
    bright = np.where(np.hypot(x - RING[0], y - RING[1]) < RING[2], 250, 172)  # the Karussell's ring is of concrete
    a = _sig((-0.045 + 0.077 * lit - green) / 0.011) * _sig((-0.130 + 0.160 * lit - warm) / 0.014) * _sig((bright - L) / 10)
    rough = np.stack([height("dom1", x + i, y + j) for i in (-1.2, 0, 1.2) for j in (-1.2, 0, 1.2)]).std(0)
    w = np.where(np.isfinite(a) & ~((cover > 1.2) & (rough > 0.35)), 0.45 + 0.55 * lit, 0.0)  # not where a tree is in the way
    k = int(0.6 / DU)
    Ls, r = gaussian_filter1d(np.nan_to_num(L), 2.0, axis=0, mode="wrap"), np.zeros(L.shape, np.float32)
    r[:, k:-k] = Ls[:, k:-k] - np.maximum(0.5 * (Ls[:, 2 * k :] + Ls[:, : -2 * k]), np.minimum(Ls[:, 2 * k :], Ls[:, : -2 * k]))
    return np.nan_to_num(a), np.nan_to_num(w), np.clip(r / (0.10 * Ls + 3), 0, 1) * (w > 0)


@numba.njit(cache=True)
def _best(S, E, nc, W, HW, pc, pw, wp, al, ob):
    """The best middle and width at every metre. S: running sums across the road of how much it looks like asphalt."""
    n, m, nw = S.shape[0], S.shape[1] - 1, len(W)
    best, val, B, off = np.zeros((nc, nw)), np.empty((nc, nw)), np.zeros((n, nc, nw), np.int8), (m - nc) // 2
    for i in range(n):
        for c in range(nc):
            for k in range(nw):
                l, r = c + off - HW[k], c + off + HW[k] + 1
                if l < 0 or r > m:
                    val[c, k] = -1e18
                    continue
                val[c, k] = (S[i, r] - S[i, l]) - (S[i, l] - S[i, max(0, l - ob)]) - (S[i, min(m, r + ob)] - S[i, r]) - wp * (W[k] - 8.6) ** 2 + al * (E[i, l] + E[i, r - 1])
        if i == 0:
            best[:] = val
            continue
        new = np.empty((nc, nw))
        for c in range(nc):
            for k in range(nw):
                bb, bi = -1e18, 0
                for dc in range(max(-3, -c), min(3, nc - 1 - c) + 1):
                    for dk in range(max(-1, -k), min(1, nw - 1 - k) + 1):
                        v = best[c + dc, k + dk] - pc * abs(dc) - pw * abs(dk)
                        if v > bb:
                            bb, bi = v, (dc + 3) * 3 + dk + 1
                new[c, k], B[i, c, k] = bb + val[c, k], bi
        best = new
    at = np.argmax(best)
    c, k = at // nw, at % nw
    C, K = np.empty(n, np.int64), np.empty(n, np.int64)
    for i in range(n - 1, -1, -1):
        C[i], K[i] = c, k
        b = B[i, c, k]
        if i:
            c, k = c + b // 3 - 3, k + b % 3 - 1
    return C, K


def edges(p, reach, shift, pc, pw=0.12, wp=0.05, al=0.7, wrap=150):
    """Metres to the left of the line where the asphalt ends: left edge, right edge; and how sure that is."""
    U = np.arange(-reach, reach + 1e-6, DU)
    idx = np.arange(-wrap, len(p) + wrap) % len(p)
    a, w, E = look(p, U)
    S = np.concatenate([np.zeros((len(p), 1)), np.cumsum((a - 0.5) * w * DU, 1)], 1)
    W = np.arange(6.6, 13.01, 0.4)
    HW, nc = np.round(W / 2 / DU).astype(np.int64), 2 * int(shift / DU) + 1
    C, K = _best(S[idx], E[idx].astype(float), nc, W, HW, pc, pw, wp, al, int(2.6 / DU))
    c, h = (C[wrap:-wrap] - (nc - 1) // 2) * DU, HW[K[wrap:-wrap]] * DU + DU / 2
    # sure: asphalt on one side of the edge, something else on the other, over a metre each
    i, k, out = np.arange(len(p)), int(1.0 / DU), []
    for side in (1, -1):
        e = np.clip(np.round((c + side * h + reach) / DU).astype(int), k, len(U) - k)
        lo, hi = S[i, e] - S[i, e - k], S[i, np.minimum(e + k, len(U))] - S[i, e]
        out.append(np.clip(side * (lo - hi), 0, 1))
    return c + h, c - h, out[0], out[1]


def smooth(v, w, stiff, jump=0.35, rounds=12):
    """A smooth closed curve through v where w says it can be trusted; single jumps are left out."""
    n = len(v)
    m = 400
    idx = np.arange(-m, n + m) % n
    v, w0 = v[idx], w[idx]
    N = len(v)
    D3 = diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(N - 3, N))
    A = stiff * (D3.T @ D3)
    w = w0.copy()
    for _ in range(rounds):
        x = splu((A + diags(w + 1e-6)).tocsc()).solve(w * v)
        w = w0 / (1 + ((v - x) / jump) ** 2) ** 2
    return x[m:-m]


def trace(p, log=print):
    for k, (reach, shift, pc, stiff) in enumerate(((20, 12, 0.12, 3e4), (15, 4, 0.25, 1e4), (14, 2.2, 0.35, 6e3), (13, 1.4, 0.35, 4e3))):
        l, r, sl, sr = edges(p, reach, shift, pc)
        wide = l - r
        odd = np.abs(wide - median_filter(wide, 121, mode="wrap")) > 0.7  # side roads join here
        L, R = smooth(l, np.where(odd, 0.02, 0.03 + sl), stiff), smooth(r, np.where(odd, 0.02, 0.03 + sr), stiff)
        t, n = frame(p)
        mid = (L + R) / 2
        log("pass %d: %d m, moved by %.2f m on average, %.1f at most; %.1f m wide (%.1f to %.1f)" % (k, len(p), np.abs(mid).mean(), np.abs(mid).max(), np.median(L - R), *np.percentile(L - R, (1, 99))))
        q = p + n * mid[:, None]
        half = (L - R) / 2
        c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([q, q[:1]]), axis=0), axis=1))]
        m = int(round(c[-1]))
        s = np.arange(m) * c[-1] / m
        p = np.stack([np.interp(s, c, np.r_[q[:, j], q[0, j]]) for j in (0, 1)], 1)
        half, sure = np.interp(s, c, np.r_[half, half[0]]), np.interp(s, c, np.r_[np.minimum(sl, sr), 0])
    return p, half, sure


def by_hand(p, half):
    """Puts the edges where they were read off by eye."""
    n, (_, left), tree = len(p), frame(p), cKDTree(p)
    edge = []
    for j, side in enumerate((1, -1)):
        v, w = side * half, np.full(n, 0.12)
        for name, rows in HAND:
            q = np.array(rows)[:, 2 * j : 2 * j + 2] + (352000, 5578000)
            k = tree.query((np.array(rows)[:, :2] + np.array(rows)[:, 2:]) / 2 + (352000, 5578000))[1]
            u = ((q - p[k]) * left[k]).sum(-1)
            i = np.arange(k[0], k[-1] + 1)
            assert (np.diff(k) > 0).all(), name
            v[i], w[i] = np.interp(i, k, u), 1.0
        edge.append(smooth(v, w, 4e3, jump=9.0))
    return p + left * ((edge[0] + edge[1]) / 2)[:, None], (edge[0] - edge[1]) / 2


def finish(p, half):
    """An even line: heading and curvature change smoothly, points stay one metre apart."""
    n = len(p)
    pad = 300
    idx = np.arange(-pad, n + pad) % n
    q = gaussian_filter1d(p[idx], 4.0, axis=0)[pad:-pad]
    k = int(np.argmin(np.linalg.norm(q - START, axis=1)))
    q, half = np.roll(q, -k, 0), np.roll(half, -k)
    q2 = resample(q)
    half = np.interp(np.arange(len(q2)) * n / len(q2), np.arange(n + 1), np.r_[half, half[0]])
    d = np.roll(q2, -1, 0) - np.roll(q2, 1, 0)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turns = np.round((h[-1] - h[0]) / (2 * np.pi)) * 2 * np.pi
    e = np.r_[h[-3:] - turns, h, h[:3] + turns]
    curve = gaussian_filter1d(np.gradient(e)[3:-3], 2.0, mode="wrap")
    return q2, h, curve, gaussian_filter1d(half, 4, mode="wrap")


if __name__ == "__main__":
    rough = chain(pieces())
    print("rough lap: %d m" % len(rough), flush=True)
    p, half, sure = trace(rough)
    p, half = by_hand(p, half)
    p, h, k, half = finish(p, half)
    np.savez(WORK + "/course.npz", p=p, heading=h, k=k, half=half)
    print("lap %d m, %.1f m wide on average, tightest bend %.0f m, turns %+.0f degrees" % (len(p), 2 * half.mean(), 1 / np.abs(k).max(), np.degrees(h[-1] - h[0])))
