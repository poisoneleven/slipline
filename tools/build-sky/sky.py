"""The evening sky: clear air, high streaks of ice (cirrus) and a field of cumulus, seen from the ground all around.

sky.py <out folder> <pixels for 180 degrees> <samples per pixel, square root> [key=value ...]
"""

import os, sys, time, json
import numpy as np
from numba import njit, prange
import atmosphere as air, clouds
from PIL import Image

P = dict(
    haze=0.09, height=15.0, azimuth=248.0, seed=7, cover=0.09, cirrus=0.20, base=1.45, bright=0.75, shade=1.0, big=11, flocks=0, part0=0, part1=1, soft=1.0
)
STOPS = np.array([1.5, 3, 5, 8, 12, 17, 24, 33, 45, 60, 90.0])
EYE = 0.1
BEND = 3.0
OCT = 4


def rise(v):
    return (1 - (1 - v) ** (1 / BEND)) * np.pi / 2  # height above the horizon in row v (0..1)


@njit(cache=True)
def hg(g, c):
    return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * c) ** 1.5)


@njit(cache=True)
def sheet(q, x, y):
    n = q.shape[0]
    x = (x % 1.0) * n
    y = (y % 1.0) * n
    i = int(x) % n
    j = int(y) % n
    a = x - int(x)
    b = y - int(y)
    i1 = (i + 1) % n
    j1 = (j + 1) % n
    return (q[i, j] * (1 - a) + q[i1, j] * a) * (1 - b) + (q[i, j1] * (1 - a) + q[i1, j1] * a) * b


@njit(cache=True, parallel=True, fastmath=True)
def draw(
    W,
    H,
    x0,
    x1,
    ss,
    up,
    S,
    V,
    start,
    shape,
    cell,
    foot,
    items,
    bins,
    first,
    NB,
    sunlight,
    skylight,
    soil,
    ice,
    ice_sun,
    ice_sky,
    front,
    left,
    fw,
    fh,
    fup,
    seed,
):
    """items: x, y, z of a cloud's corner (km), which shape, scale, mirrored, nearest and farthest distance."""
    out = np.zeros((H, x1 - x0, 4), np.float32)
    R = 6371.0
    for y in prange(H):
        np.random.seed(seed + y)
        for x in range(x0, x1):
            acc = np.zeros(4)
            for s in range(ss * ss):
                a = (x + (s % ss + np.random.random()) / ss) / W * 2 * np.pi
                v = (y + (s // ss + np.random.random()) / ss) / H
                e = up[0] + 0.0
                f = v * (len(up) - 1)
                i = min(int(f), len(up) - 2)
                e = up[i] * (1 - f + i) + up[i + 1] * (f - i)
                d0, d1, d2 = np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)
                clear = 1.0
                c0 = c1 = c2 = 0.0
                mu = d0 * S[0] + d1 * S[1] + d2 * S[2]
                ph = np.zeros(OCT)
                w = 1.0
                G5 = np.zeros(5)  # what is turned only a little: the bright rims of clouds in front of the sun
                for o in range(OCT):
                    ph[o] = w * hg(0.85 ** (o + 1), mu)
                    w *= 0.72
                # the air in front, between the places where it was worked out
                fx = a / (2 * np.pi) * fw
                ix = int(fx) % fw
                ix1 = (ix + 1) % fw
                gx = fx - int(fx)
                fy = min(max((np.interp(e, fup, np.arange(fh))), 0.0), fh - 1.001)
                iy = int(fy)
                gy = fy - iy
                b = int(a / (2 * np.pi) * NB) % NB
                for q in range(first[b], first[b + 1]):
                    it = items[bins[q]]
                    if clear < 0.004:
                        break
                    k = int(it[3])
                    sc = it[4]
                    mirror = it[5]
                    h = cell[k] * sc
                    n0, n1, n2 = shape[k, 0], shape[k, 1], shape[k, 2]
                    dist = 0.5 * (it[6] + it[7])
                    drop = dist * dist / (2 * R)
                    ox = -it[0]
                    oy = -it[1]
                    oz = EYE - (it[2] - drop)
                    t0 = 0.05
                    t1 = 1e9
                    hit = True
                    for ax in range(3):
                        o_ = ox if ax == 0 else oy if ax == 1 else oz
                        d_ = d0 if ax == 0 else d1 if ax == 1 else d2
                        l_ = (shape[k, ax] - 1.01) * h
                        if abs(d_) < 1e-9:
                            if o_ < 0 or o_ > l_:
                                hit = False
                            continue
                        p = -o_ / d_
                        r = (l_ - o_) / d_
                        if p > r:
                            p, r = r, p
                        t0 = max(t0, p)
                        t1 = min(t1, r)
                    if not hit or t1 <= t0:
                        continue
                    step = h * 0.9
                    t = t0 + step * np.random.random()
                    base = start[k]
                    g0 = g1 = g2 = 0.0
                    was = clear
                    m = 0.0
                    while t < t1 and clear > 0.004:
                        X = (ox + d0 * t) / h
                        Y = (oy + d1 * t) / h
                        Z = (oz + d2 * t) / h
                        if mirror > 0:
                            X, Y = mirrored(X, Y, S, n0, n1)
                        if X < 0 or Y < 0 or Z < 0 or X >= n0 - 1 or Y >= n1 - 1 or Z >= n2 - 1:
                            t += step
                            continue
                        i = int(X)
                        j = int(Y)
                        l = int(Z)
                        p = X - i
                        r = Y - j
                        u = Z - l
                        at = base + ((i * n1 + j) * n2 + l) * 5
                        w000 = (1 - p) * (1 - r) * (1 - u)
                        w001 = (1 - p) * (1 - r) * u
                        w010 = (1 - p) * r * (1 - u)
                        w011 = (1 - p) * r * u
                        w100 = p * (1 - r) * (1 - u)
                        w101 = p * (1 - r) * u
                        w110 = p * r * (1 - u)
                        w111 = p * r * u
                        A = n2 * 5
                        B = n1 * n2 * 5
                        den = (
                            w000 * V[at]
                            + w001 * V[at + 5]
                            + w010 * V[at + A]
                            + w011 * V[at + A + 5]
                            + w100 * V[at + B]
                            + w101 * V[at + B + 5]
                            + w110 * V[at + B + A]
                            + w111 * V[at + B + A + 5]
                        )
                        if den > 0.004:
                            for q_ in range(1, 5):
                                G5[q_] = (
                                    w000 * V[at + q_]
                                    + w001 * V[at + 5 + q_]
                                    + w010 * V[at + A + q_]
                                    + w011 * V[at + A + 5 + q_]
                                    + w100 * V[at + B + q_]
                                    + w101 * V[at + B + 5 + q_]
                                    + w110 * V[at + B + A + q_]
                                    + w111 * V[at + B + A + 5 + q_]
                                )
                            tau = G5[1] * sc
                            hi = G5[3]
                            lo = G5[4]
                            got = clear * (1 - np.exp(-den * clouds_THICK * step))
                            L = 0.0
                            z = 1.0
                            for o in range(OCT):
                                L += ph[o] * np.exp(-tau * z)
                                z *= 0.5
                            L = L * np.pi + G5[2]
                            g0 += got * (L * sunlight[0] + hi * skylight[0] + lo * soil[0])
                            g1 += got * (L * sunlight[1] + hi * skylight[1] + lo * soil[1])
                            g2 += got * (L * sunlight[2] + hi * skylight[2] + lo * soil[2])
                            clear -= got
                            m += got * t
                        t += step
                    if was - clear > 1e-4:
                        m /= was - clear
                        c = np.interp(m, STOPS_, np.arange(len(STOPS_)))
                        i = min(int(c), len(STOPS_) - 2)
                        c -= i
                        g = np.zeros(3)
                        f3 = np.zeros(3)
                        for col in range(3):
                            F = (
                                lambda A: (
                                    (A[iy, ix, i, col] * (1 - gx) + A[iy, ix1, i, col] * gx) * (1 - gy)
                                    + (A[iy + 1, ix, i, col] * (1 - gx) + A[iy + 1, ix1, i, col] * gx) * gy
                                )
                                * (1 - c)
                                + (
                                    (A[iy, ix, i + 1, col] * (1 - gx) + A[iy, ix1, i + 1, col] * gx) * (1 - gy)
                                    + (A[iy + 1, ix, i + 1, col] * (1 - gx) + A[iy + 1, ix1, i + 1, col] * gx) * gy
                                )
                                * c
                            )
                            g[col] = F(left)
                            f3[col] = F(front)
                        c0 += g0 * g[0] + (was - clear) * f3[0]
                        c1 += g1 * g[1] + (was - clear) * f3[1]
                        c2 += g2 * g[2] + (was - clear) * f3[2]
                # ice, high above
                if d2 > 0.01 and clear > 0.004:
                    high = 8.5
                    t = -R * d2 + np.sqrt(R * R * d2 * d2 + 2 * R * high + high * high)
                    X = d0 * t
                    Y = d1 * t
                    q = sheet(ice, X / 150.0 + 0.31, Y / 150.0 + 0.77)
                    slant = min(t / high, 9.0) ** 0.6
                    al = 1 - np.exp(-q * slant)
                    if al > 1e-4:
                        L = (0.7 * hg(0.80, mu) + 0.3 * hg(0.15, mu)) * np.pi * 1.7
                        c = np.interp(t, STOPS_, np.arange(len(STOPS_)))
                        i = min(int(c), len(STOPS_) - 2)
                        for col in range(3):
                            g_ = left[iy, ix, i + 1, col]
                            f_ = front[iy, ix, i + 1, col]
                            val = al * clear * (f_ + g_ * (L * ice_sun[col] + ice_sky[col]))
                            if col == 0:
                                c0 += val
                            elif col == 1:
                                c1 += val
                            else:
                                c2 += val
                        clear *= 1 - al
                acc[0] += c0
                acc[1] += c1
                acc[2] += c2
                acc[3] += 1 - clear
            out[y, x - x0] = acc / (ss * ss)
    return out


@njit(cache=True)
def mirrored(X, Y, S, n0, n1):
    """The place on the other side of the upright plane through the sun and the cloud's middle: there the light is the same."""
    l = np.sqrt(S[0] ** 2 + S[1] ** 2)
    a = S[0] / l
    b = S[1] / l
    x = X - n0 / 2
    y = Y - n1 / 2
    k = 2 * (x * -b + y * a)
    return x - k * -b + n0 / 2, y - k * a + n1 / 2


clouds_THICK = clouds.THICK
STOPS_ = STOPS


@njit(cache=True, parallel=True, fastmath=True)
def smear(q, u, v):
    n = q.shape[0]
    out = np.zeros((n, n), np.float32)
    for i in prange(n):
        for j in range(n):
            x = float(i)
            y = float(j)
            s = 0.0
            w = 0.0
            for k in range(110):
                g = np.exp(-k / 42.0)
                s += g * sheet(q, x / n, y / n)
                w += g
                a = int(x) % n
                b = int(y) % n
                x -= u[a, b] * 1.6
                y -= v[a, b] * 1.6
            out[i, j] = s / w
    return out


def cirrus(rng, n=2048):
    """Ice that falls out of small patches and is drawn out by the wind: noise smeared along slowly turning lines."""
    from scipy.ndimage import map_coordinates

    k = np.hypot(np.fft.fftfreq(n, 1 / n)[:, None], np.fft.rfftfreq(n, 1 / n)[None])
    k[0, 0] = 1

    def noise(lo, slope):
        a = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * np.where(k < lo, (k / lo) ** 2, (k / lo) ** -slope), s=(n, n))
        return (a / a.std()).astype(np.float32)

    turn = 0.55 + 0.5 * noise(1.5, 3.2)
    u, v = np.cos(turn), np.sin(turn)
    seedn = 0.6 * noise(60, 2.0) + 0.6 * noise(25, 2.0)
    seedn = np.maximum(seedn - 0.5, 0) ** 1.2
    X, Y = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32), indexing="ij")
    out = np.zeros((n, n), np.float32)
    w = 0.0
    out = smear(seedn, u.astype(np.float32), v.astype(np.float32))
    where = np.clip((noise(3, 2.4) - 0.15) / 1.1, 0, 1) ** 1.3 * np.clip(0.75 + 0.35 * noise(14, 2.0), 0, 2)
    out = out / np.percentile(out, 97) * where
    return out.astype(np.float32)


def main():
    folder, half, ss = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(folder, exist_ok=True)
    P.update({k: float(v) for k, v in (a.split("=") for a in sys.argv[4:])})
    t0 = time.time()
    say = lambda *a: print("%4.0f s" % (time.time() - t0), *a, flush=True)
    rng = np.random.default_rng(int(P["seed"]))
    S = air.toward(P["height"], P["azimuth"])
    HZ = air.haze(P["haze"])
    T = air.table(HZ)
    M = air.again(T, HZ)
    # clear air
    W, H = 2 * half, half * 3 // 16
    rows = 1024
    v = np.linspace(0, 1, rows)
    up = rise(v)
    fw, fh = 144, 48
    fv = np.linspace(0, 1, fh)
    fup = rise(fv)
    az = np.arange(fw) / fw * 2 * np.pi
    Dn = np.stack([np.sin(az)[None] * np.cos(fup)[:, None], np.cos(az)[None] * np.cos(fup)[:, None], np.repeat(np.sin(fup)[:, None], fw, 1)], -1).reshape(-1, 3)
    front, left = air.skies(Dn, S, T, M, HZ, EYE, STOPS)
    front = front.reshape(fh, fw, -1, 3)
    left = left.reshape(fh, fw, -1, 3)
    clearsky = front[:, :, -1]
    e = np.radians((np.arange(18) + 0.5) * 5)
    a = np.arange(0, 360, 5) * np.pi / 180
    Dh = np.stack([np.sin(a)[None] * np.cos(e)[:, None], np.cos(a)[None] * np.cos(e)[:, None], np.repeat(np.sin(e)[:, None], len(a), 1)], -1).reshape(-1, 3)
    L = air.skies(Dh, S, T, M, HZ, EYE, np.zeros(0))[0][:, 0]
    w = np.repeat(np.cos(e) * np.sin(e), len(a))
    around = (L * w[:, None]).sum(0) / w.sum()
    sun = air.through(EYE, S[2], HZ) / np.pi
    expose = P["bright"] * 0.6 / around[1]
    say("sunlight", (sun * expose).round(2), "sky", (around * expose).round(2))
    # clouds
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.environ.get("PUFFS", here + "/../../smoke/w/") + f for f in ("f11.npz", "f23.npz", "f5.npz", "f42.npz")]
    puffs = clouds.load(files)
    say(len(puffs), "puffs")
    import hashlib, pickle

    keep = os.path.join(
        folder,
        "..",
        "kinds-%s.pkl" % hashlib.md5((repr([P[k] for k in ("height", "azimuth", "seed", "soft")]) + open(clouds.__file__).read()).encode()).hexdigest()[:10],
    )
    kinds, state = pickle.load(open(keep, "rb")) if os.path.exists(keep) else ([], None)
    for i in range(0 if kinds else 32):
        kind = i % 3 if i < 24 else 3
        way = rng.uniform(0, np.pi)
        if kind == 0:
            l = rng.uniform(0.8, 1.6)
            s = (l, l * rng.uniform(0.55, 0.8), l * rng.uniform(0.32, 0.50))
            kw = dict(soft=0.42)
        elif kind == 1:
            l = rng.uniform(0.35, 0.75)
            s = (l, l * rng.uniform(0.5, 0.8), l * rng.uniform(0.25, 0.42))
            kw = dict(soft=0.55, dense=0.85, cells=110)
        elif kind == 3:
            l = rng.uniform(1.7, 2.9)
            s = (l, l * rng.uniform(0.5, 0.7), l * rng.uniform(0.34, 0.50))
            kw = dict(soft=0.38, cells=210)
            way = np.radians(35) + rng.normal(0, 0.5)
        else:
            l = rng.uniform(1.6, 3.0)
            s = (l, l * rng.uniform(0.26, 0.42), l * rng.uniform(0.09, 0.15))
            kw = dict(soft=0.6, dense=0.9, cells=230)
            way = np.radians(35) + rng.normal(0, 0.25)
        kinds.append(clouds.cloud(rng, puffs, *s, way, S, **kw) + (s, kind))
    if state is None:
        pickle.dump((kinds, rng.bit_generator.state), open(keep, "wb"), 4)
    else:
        rng.bit_generator.state = state
    shape = np.array([k[0].shape[:3] for k in kinds])
    start = np.r_[0, np.cumsum([k[0].size for k in kinds])][:-1]
    V = np.concatenate([k[0].ravel() for k in kinds])
    cell = np.array([k[1] for k in kinds])
    foot = np.array([k[2] for k in kinds])
    say(len(kinds), "clouds, %.0f MB" % (V.nbytes / 1e6))
    # where they stand: groups, with gaps between them
    from scipy.ndimage import gaussian_filter

    F = gaussian_filter(rng.standard_normal((256, 256)), 9, mode="wrap")
    F = (F - F.mean()) / F.std()
    items = []
    area = 0.0
    far = 62.0
    tries = 0

    def put(k, x, y, z, sc):
        r, a, s = np.hypot(x, y), np.arctan2(x, y) % (2 * np.pi), kinds[k][3]
        b = shape[k] * cell[k] * sc
        reach = 0.5 * np.hypot(b[0], b[1])
        mid = np.array([x, y, z + s[2] * sc / 2 - r * r / 12742])
        far_ = np.linalg.norm(mid)
        if np.arccos(mid @ S / far_) < np.arctan2(0.5 * s[0] * sc, far_) + np.radians(3.5):
            return 0.0  # nothing stands in front of the sun
        items.append(
            (x - b[0] / 2, y - b[1] / 2, z - foot[k] * sc, k, sc, rng.integers(2), max(r - reach, 0.1), r + reach, a, np.arcsin(min(reach / max(r, 1e-3), 1)))
        )
        return np.pi / 4 * s[0] * s[1] * sc * sc

    while area < P["cover"] * np.pi * far**2 and tries < 60000:
        tries += 1
        r = far * np.sqrt(rng.random())
        a = rng.uniform(0, 2 * np.pi)
        x, y = r * np.sin(a), r * np.cos(a)
        f = F[int(x / 1.1) % 256, int(y / 1.1) % 256]
        if r < 2.6 or rng.random() > np.clip(0.18 + 0.75 * f, 0.02, 1):
            continue
        k = rng.integers(24)
        area += put(k, x, y, P["base"] + rng.normal(0, 0.05) + (0.75 if kinds[k][4] == 2 else 0), rng.uniform(0.7, 1.15))
    for i in range(int(P["big"])):  # some large ones all around, far enough away to be seen whole
        a, r = (i + rng.uniform(0.15, 0.85)) / P["big"] * 2 * np.pi, rng.uniform(8.5, 21)
        put(24 + i % 8, r * np.sin(a), r * np.cos(a), P["base"], rng.uniform(0.85, 1.25))
    for i in range(int(P["flocks"])):  # flocks of small ones, higher up
        a, r, w = rng.uniform(0, 2 * np.pi), 14 + 34 * np.sqrt(rng.random()), rng.uniform(1.6, 4.0)
        mx, my = r * np.sin(a), r * np.cos(a)
        t = np.radians(35) + rng.normal(0, 0.3)
        for j in range(int(rng.integers(25, 80))):
            p, q = rng.normal(0, 1), rng.normal(0, 0.38)
            put(
                [1, 4, 7, 10, 13, 16, 19, 22][rng.integers(8)],
                mx + w * (np.cos(t) * p - np.sin(t) * q),
                my + w * (np.sin(t) * p + np.cos(t) * q),
                4.4 + rng.normal(0, 0.08),
                rng.uniform(0.35, 0.75) * np.exp(-0.25 * p * p),
            )
    items = np.array(items)
    items = items[np.argsort(items[:, 6] + items[:, 7])]
    NB = 720
    lists = [[] for _ in range(NB)]
    for i, it in enumerate(items):
        lo, hi = (it[8] - it[9]) / (2 * np.pi) * NB, (it[8] + it[9]) / (2 * np.pi) * NB
        for b in range(int(np.floor(lo)), int(np.floor(hi)) + 1):
            lists[b % NB].append(i)
    first = np.r_[0, np.cumsum([len(l) for l in lists])]
    bins = np.array([i for l in lists for i in l])
    say(len(items), "clouds in the sky, up to", max(len(l) for l in lists), "behind each other")
    at = air.look(T, 2.0, S[2])
    ice = cirrus(rng) * P["cirrus"]
    ice_sun = air.look(T, 8.5, S[2] + 0.03) / np.pi
    say("ice")
    x0, x1 = int(P["part0"] * W), int(P["part1"] * W)
    img = draw(
        W,
        H,
        x0,
        x1,
        ss,
        up,
        S,
        V,
        start,
        shape,
        cell,
        foot,
        items,
        bins,
        first,
        NB,
        at / np.pi,
        around * np.array([0.85, 0.95, 1.05]) * P["shade"],
        (sun * 0.10 + around * 0.10) * P["shade"],
        ice,
        ice_sun,
        around * 0.40,
        front[:, :, :-1],
        left[:, :, :-1],
        fw,
        fh,
        fup,
        11,
    )
    say("drawn")
    if x1 - x0 < W:
        full = np.zeros((H, W, 4), np.float32)
        full[:, x0:x1] = img
        img = full
    np.savez(folder + "/sky.npz", clouds=img, clear=clearsky, fup=fup, up=up, sun=sun, around=around, expose=expose, S=S, seen=P["azimuth"])
    json.dump(P, open(folder + "/sky.json", "w"))


main()
