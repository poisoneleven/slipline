"""One clean picture of a wall out of all photos that see it"""

from photos import *
import sys, time, numba
from front import *
from scipy.ndimage import distance_transform_edt as edt

HIDE = masks.IN_FRONT + ("construction--barrier--wall", "void--dynamic", "construction--barrier--ambiguous", "object--wire-group")
POSTS = (
    "object--support",
    "object--street-light",
    "object--traffic",
    "information",
    "regulatory",
    "warning",
    "complementary",
    "object--vehicle",
    "human",
    "object--wire-group",
)
SIGNS = ("object--sign", "object--banner")
QD = {d["name"][:4]: d["worth"] for d in DRIVES}  # how good the photos of a drive are
LIN = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)


@functools.lru_cache(48)
def hidden(i):
    a = picture(i)[0].shape
    h = round(1344 * a[0] / a[1])
    ar = masks.areas(i)
    m = masks.mask(i, 1344, h, HIDE, ar)
    m = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8))
    m |= cv2.dilate(masks.mask(i, 1344, h, POSTS, ar).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    m[:3] = m[-3:] = 1
    m[:, :3] = m[:, -3:] = 1
    return m, masks.mask(i, 1344, h, SIGNS).astype(np.uint8)


def look(wall, i, pose, S, ppm, w, h):
    """the wall out of one photo: colours BGR, what is good, signs, pixels of the photo per metre"""
    C, R, cam = pose
    st = max(1, int(round(ppm / 9)))
    # places in the photo are worked out on a coarse grid and filled in between
    gu = np.arange(0, w + st, st)
    gv = np.arange(0, h + st, st)
    P = wall.o + ((gu[None, :, None] + 0.0) / ppm) * wall.u + ((h - gv[:, None, None]) / ppm) * np.array([0, 0, 1.0])
    sh = P.shape[:2]
    P = P.reshape(-1, 3)
    uv, ok = project(cam, (P - C) @ R.T)
    W, H = cam["width"], cam["height"]
    d = C - P
    L = np.linalg.norm(d, axis=1)
    co = (d @ wall.n) / L
    ok &= (uv[:, 0] > -W * 0.3) & (uv[:, 0] < W * 1.3) & (uv[:, 1] > -H * 0.3) & (uv[:, 1] < H * 1.3) & (co > 0.06)
    uv[~ok] = -1e4
    free = ok.copy()
    k = np.flatnonzero(ok)
    if not len(k):
        return None
    free[k] = S.free(C, P[k] + wall.n * 0.06, 0.12)
    f = cam.get("focal", cam.get("focal_x", 0.85)) * max(W, H)
    res = (f / L * co).reshape(sh).astype(np.float32)
    mx, my = np.meshgrid((np.arange(w) + 0.5) / st, (np.arange(h) + 0.5) / st)
    mx, my = mx.astype(np.float32), my.astype(np.float32)
    up = lambda a, b=0: cv2.remap(a.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    U, V = up(uv[:, 0].reshape(sh)), up(uv[:, 1].reshape(sh))
    F = up(free.reshape(sh).astype(np.float32))
    r = up(res)
    good = (F > 0.75) & (U > 2) & (U < W - 3) & (V > 2) & (V < H - 3)
    if good.sum() < 50:
        return None
    s = max(1.0, np.median(r[good]) / ppm)
    lv = int(np.clip(np.round(np.log2(s)), 0, 3))
    pic = picture(i)[lv]
    a = cv2.remap(pic, (U + 0.5) / 2**lv - 0.5, (V + 0.5) / 2**lv - 0.5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    hd, sg = hidden(i)
    q = hd.shape[1] / W
    mm = ((U + 0.5) * q - 0.5, (V + 0.5) * q - 0.5)
    hid = cv2.remap(hd, *mm, cv2.INTER_LINEAR, borderValue=1)
    sig = cv2.remap(sg, *mm, cv2.INTER_NEAREST, borderValue=0)
    return a, good & (hid < 0.5), sig > 0, r


_sift = cv2.SIFT_create(700, contrastThreshold=0.015)


def fit(A, ma, B, mb, ppm):
    """moves B onto A (both pictures of the same wall): a 2x3 matrix from A's to B's pixels, how sure"""
    k = min(1.0, 22 / ppm)
    sm = lambda a: cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    a, b = [cv2.createCLAHE(2.0, (4, 4)).apply(cv2.cvtColor(sm(x), cv2.COLOR_BGR2GRAY)) for x in (A, B)]
    m1, m2 = [cv2.erode(sm(m.astype(np.uint8) * 255), np.ones((3, 3), np.uint8)) for m in (ma, mb)]
    ka, da = _sift.detectAndCompute(a, m1)
    kb, db = _sift.detectAndCompute(b, m2)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None, 0
    pa, pb = np.array([p.pt for p in ka]), np.array([p.pt for p in kb])
    reach = 0.7 * 22
    d = np.linalg.norm(da[:, None] - db[None], axis=2) if len(da) * len(db) < 6e5 else cv2.norm
    d = d + 1e4 * (np.abs(pa[:, None] - pb[None]).max(2) > reach)
    j = d.argmin(1)
    v = d[np.arange(len(d)), j]
    e = d.copy()
    e[np.arange(len(d)), j] = 1e9
    ok = (v < 0.86 * e.min(1)) & (v < 330) & (d.argmin(0)[j] == np.arange(len(d)))
    if ok.sum() < 7:
        return None, int(ok.sum())
    M_, inl = cv2.estimateAffinePartial2D(
        pa[ok].astype(np.float32), pb[j[ok]].astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=1.6, maxIters=3000, confidence=0.995
    )
    n = int(inl.sum()) if M_ is not None else 0
    if (
        n < 7
        or n < 0.3 * ok.sum()
        or abs(np.hypot(M_[0, 0], M_[1, 0]) - 1) > 0.05
        or np.hypot(*(M_ @ np.array([a.shape[1] / 2, a.shape[0] / 2, 1]) - np.array([a.shape[1] / 2, a.shape[0] / 2]))) > 0.55 * 22 * min(1, ppm * k / 22)
    ):
        return None, n
    M_ = M_.astype(np.float64)
    M_[:, 2] /= k
    return M_, n


def gain(A, ma, B, mb):
    """by how much B's light has to be changed to look like A, for each colour"""
    m = ma & mb
    if m.sum() < 400:
        return None
    a, b = LIN[A[m]], LIN[B[m]]
    return np.clip(np.median(a, 0) / np.maximum(np.median(b, 0), 1e-4), 0.33, 3.0)


def compose(wall, PO, SQ, S, near, ppm=None, most=5, note=None):
    """-> picture BGR, share that photos show, mask of what photos show, plaster colour; or None"""
    c = []
    for i in near:
        a, res, co, _ = seen(wall, PO[i], S)
        if a > 0.12 and res > 9 and co > 0.15:
            c.append((a**0.8 * min(res / 40, 1.0) ** 0.6 * (0.25 + co) * QD.get(SQ[i][:4], 0.5), i, a, res, co))
    if not c:
        return None
    c.sort(reverse=True)
    c = c[:most]
    ppm = min(ppm or 48, 1.2 * max(x[3] for x in c))
    w, h = max(8, round(wall.L * ppm)), max(8, round(wall.H * ppm))
    ins = wall.inside(w, h)
    L = []
    for q, i, a, res, co in c:
        l = look(wall, i, PO[i], S, ppm, w, h)
        if l is None:
            continue
        im, ok, sig, r = l
        ok = ok & ins
        if ok.sum() < 0.06 * ins.sum():
            continue
        L.append([im, ok, sig, r, i, q])
    if not L:
        return None
    k0 = max(range(len(L)), key=lambda k: L[k][5] * (L[k][1].sum() / ins.sum()) ** 0.5)
    ref = L.pop(k0)
    L.insert(0, ref)
    A, ma = ref[0], ref[1]
    used = [ref]
    info = [(ref[4], 1.0)]
    for l in L[1:]:
        M_, n = fit(A, ma, l[0], l[1], ppm)
        inf = n
        if M_ is not None:
            for k, (fl, bv) in ((0, (cv2.INTER_CUBIC, 0)),):
                l[k] = cv2.warpAffine(l[k], M_, (w, h), flags=fl | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            l[1] = cv2.warpAffine(l[1].astype(np.uint8), M_, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            l[2] = cv2.warpAffine(l[2].astype(np.uint8), M_, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            l[1] &= ins
        elif (ma & l[1]).sum() > 0.25 * min(ma.sum(), l[1].sum()):
            info.append((l[4], 0))
            continue  # they see the same but don't fit: leave it
        g = gain(A, ma, l[0], l[1])
        if g is not None:
            l[0] = (255 * np.clip(LIN[l[0]] * g, 0, 1) ** (1 / 2.2) + 0.5).astype(np.uint8)
        used.append(l)
        info.append((l[4], n))
        new = l[1] & ~ma
        A = A.copy()
        A[new] = l[0][new]
        ma = ma | l[1]
    # each place from the photo that shows it best; few changes
    Q = []
    for n, l in enumerate(used):
        q = np.minimum(l[3] / ppm, 1.3) ** 0.8 * np.clip(edt(l[1]) / (0.25 * ppm), 0, 1) * (1.45 if n == 0 else 1.0) * QD.get(SQ[l[4]][:4], 0.5)
        Q.append(cv2.GaussianBlur(np.where(l[1], q, 0).astype(np.float32), (0, 0), 0.35 * ppm) * l[1])
    Q = np.array(Q)
    lab = Q.argmax(0)
    any_ = Q.max(0) > 0
    al = np.array([cv2.GaussianBlur(((lab == n) & l[1]).astype(np.float32), (0, 0), 0.06 * ppm) * l[1] for n, l in enumerate(used)])
    al /= np.maximum(al.sum(0), 1e-6)
    out = sum(LIN[l[0]] * a[..., None] for l, a in zip(used, al))
    sig = np.zeros((h, w), bool)
    for n, l in enumerate(used):
        sig |= l[2] & (lab == n)
    return dict(lin=out.astype(np.float32), wall=wall, ok=any_ & ins, ins=ins, sign=sig, ppm=ppm, info=info, ref=used[0][4], w=w, h=h)


def plaster(r):
    """the colour of the wall itself: the most frequent one"""
    p = r["lin"][r["ok"]]
    if len(p) < 50:
        return None
    p = p[:: max(1, len(p) // 20000)]
    y = p @ np.array([0.07, 0.72, 0.21], np.float32)
    lo = np.percentile(y, 35)
    p = p[y >= lo]
    l = np.log(np.maximum(p, 1e-3))
    H, ed = np.histogramdd(l, bins=[np.arange(-6.95, 0.3, 0.12)] * 3)
    H = cv2.GaussianBlur(H.reshape(H.shape[0], -1).astype(np.float32), (3, 1), 0).reshape(H.shape)
    k = np.unravel_index(H.argmax(), H.shape)
    m = np.array([ed[a][k[a]] + 0.06 for a in range(3)])
    d = np.abs(l - m).max(1) < 0.16
    return np.median(p[d], 0) if d.sum() > 10 else np.median(p, 0)


def beside(r, most=2.6):
    """holes get what the same wall shows at the same height somewhere else, where that fits their edge; r['lin'], r['ok'] are changed"""
    A, ok, ins, ppm = r["lin"], r["ok"].copy(), r["ins"], r["ppm"]
    h, w = ok.shape
    k = max(1, int(round(ppm / 16)))
    q = lambda a: cv2.resize(a.astype(np.float32), (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA)
    s = q(ok.astype(np.float32)) > 0.97
    si = q(ins.astype(np.float32)) > 0.5
    a = q(np.where(ok[..., None], np.maximum(A, 1e-3) ** (1 / 2.2), 0))
    a = a / np.maximum(q(ok.astype(np.float32)), 1e-3)[..., None]
    hole = (si & ~s).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    p = ppm / k
    done = 0
    for c in range(1, n):
        x, y, cw, ch, ar = st[c]
        if ar < 3 or cw > most * p * 1.6 or cw > 0.6 * s.shape[1]:
            continue
        m = lab == c
        rim = (cv2.dilate(m.astype(np.uint8), np.ones((2 * max(1, int(0.22 * p)) + 1,) * 2, np.uint8)) > 0) & s
        yy, xx = np.nonzero(m)
        ry, rx = np.nonzero(rim)
        if len(ry) < 4:
            continue
        best = (1e9, 0)
        for d in range(-s.shape[1], s.shape[1]):
            if abs(d) < max(2, cw * 0.5):
                continue
            X = xx + d
            if X.min() < 0 or X.max() >= s.shape[1] or s[yy, X].mean() < 0.985:
                continue
            Z = rx + d
            v = (Z >= 0) & (Z < s.shape[1])
            v[v] &= s[ry[v], Z[v]]
            if v.mean() < 0.6:
                continue
            e = np.abs(a[ry[v], Z[v]] - a[ry[v], rx[v]]).mean() + 0.004 * abs(d) / p
            if e < best[0]:
                best = (e, d)
        if best[0] > 0.085:
            continue
        # copy at full size, with a soft seam
        d = best[1] * k
        M_ = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        M_ = cv2.dilate(M_.astype(np.uint8), np.ones((2 * k + 3,) * 2, np.uint8)) > 0
        src = np.zeros_like(A)
        so = np.zeros((h, w), bool)
        if d > 0:
            src[:, : w - d] = A[:, d:]
            so[:, : w - d] = ok[:, d:]
        else:
            src[:, -d:] = A[:, : w + d]
            so[:, -d:] = ok[:, : w + d]
        t = M_ & so & ins
        g = cv2.GaussianBlur(t.astype(np.float32), (0, 0), max(1.0, 0.05 * ppm))[..., None] * so[..., None]
        g = np.where((t & ~ok)[..., None], 1.0, g * (ok[..., None]))
        A = A * (1 - g) + src * g
        ok |= t
        done += 1
    r["lin"], r["ok"] = A.astype(np.float32), ok
    return done


def eaves(r):
    """under the roof's edge the photo, taken from below, shows gutter, boards and tiles instead of the wall: that strip becomes wall in the shade"""
    A, ok, ins, ppm, wall = r["lin"], r["ok"], r["ins"], r["ppm"], r["wall"]
    h, w = ok.shape
    pl = r["plaster"]
    po = wall.poly
    n = len(po)
    area = 0.5 * sum(po[k][0] * po[(k + 1) % n][1] - po[(k + 1) % n][0] * po[k][1] for k in range(n))
    sh = np.ones((h, w), np.float32)
    cut = np.zeros((h, w), bool)
    low = []
    dev = np.abs(np.log(np.maximum(A, 1e-3) / np.maximum(pl, 1e-3)))
    dev = (dev.max(2) > 0.42) | ~ok
    dev = cv2.medianBlur(dev.astype(np.uint8), 5) > 0
    V, U = np.mgrid[0:h, 0:w]
    X = (U + 0.5) / ppm
    Y = (h - V - 0.5) / ppm
    for k in range(n):
        a, b = po[k], po[(k + 1) % n]
        e = b - a
        L = np.hypot(*e)
        if L < 0.6:
            continue
        e = e / L
        o = np.array([e[1], -e[0]]) * (1 if area > 0 else -1)
        if o[1] < 0.35:
            continue
        sx = np.arange(0.5 / ppm * 2, L, 2 / ppm)
        t = np.arange(0.5, 1.3 * ppm / 2) * 2 / ppm
        gx = a[0] + e[0] * sx[:, None] - o[0] * t
        gy = a[1] + e[1] * sx[:, None] - o[1] * t
        u = np.round(gx * ppm - 0.5).astype(int)
        v = np.round(h - gy * ppm - 0.5).astype(int)
        good = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        d = np.ones(gx.shape, bool)
        d[good] = dev[v[good], u[good]]
        run = np.where(d.all(1), d.shape[1], (~d).argmax(1)) * 2 / ppm
        q = float(np.percentile(run, 28))
        if q < 0.07:
            continue
        q = min(q + 0.07, 1.25)
        D = -((X - a[0]) * o[0] + (Y - a[1]) * o[1])
        S_ = (X - a[0]) * e[0] + (Y - a[1]) * e[1]
        m = (D < q) & (D > -0.1) & (S_ > -0.05) & (S_ < L + 0.05)
        cut |= m
        low.append(round(q, 2))
        near = (D < q + 0.25) & (S_ > -0.3) & (S_ < L + 0.3)
        sh = np.where(near, np.minimum(sh, 0.62 + 0.38 * np.clip((D - 0.1) / (q + 0.15), 0, 1)), sh)
    r["ok"] = ok & ~cut
    r["cut"] = r.get("cut", np.zeros((h, w), bool)) | cut
    r["shade"] = sh
    r["eaves"] = low


def below(r):
    """the foot of the wall, hidden by cars, kerbs and hedges: goes on in the colour of the strip just above, its pattern fading out"""
    A, ok, ins, ppm = r["lin"], r["ok"].copy(), r["ins"], r["ppm"]
    h, w = ok.shape
    o = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((max(3, int(0.2 * ppm)), 1), np.uint8)) > 0
    any_ = o.any(0)
    low = np.where(any_, h - 1 - o[::-1].argmax(0), -1)
    g = low > h * 0.45
    if g.sum() < 0.15 * w:
        return
    x = np.arange(w)
    t = max(3, int(0.3 * ppm))
    C_ = np.zeros((w, 3), np.float32)
    lo = np.interp(x, x[g], low[g]).round().astype(int)
    for u in x[g]:
        C_[u] = np.median(A[max(0, low[u] - t) : low[u] - 1, u], 0)
    k = max(3, int(3.0 * ppm) | 1)
    near = g & (low > h - 1 - 0.6 * ppm)
    gl = np.median(C_[near if near.sum() > 0.15 * w else g], 0)
    far = g & (low < h - 1 - 1.1 * ppm)
    C_[far] = gl if near.sum() > 0.15 * w else C_[far]
    q = x[g]
    c = np.stack([np.interp(x, q, C_[q, n]) for n in range(3)], 1)
    pad = k // 2
    e = np.pad(c, ((pad, pad), (0, 0)), mode="edge")
    st = max(1, k // 31)
    W = np.stack([e[pad + d : pad + d + w] for d in range(-pad, pad + 1, st)])
    c = np.median(W, 0).astype(np.float32)
    for u in range(w):
        a = int(lo[u]) - 2
        n = h - 1 - a
        if n <= 0 or a < t + 2:
            continue
        d = np.arange(1, n + 1)
        f = np.clip(1 - d / t, 0, 1)[:, None] * (1.0 if g[u] else 0.0)
        src = A[np.clip(a - d, max(0, a - t), h - 1), u]
        new = src * f + c[u] * (1 - f)
        m = ins[a + 1 :, u] & ~ok[a + 1 :, u]
        A[a + 1 :, u][m] = new[m]
        r["foot"][a + 1 :, u] |= m


@numba.njit(cache=True)
def _around(a, ok, like, todo, strict, px):
    """for each place without a colour the middle one of those around it at the same height; further away if there are too few"""
    h, w = ok.shape
    out = a.copy()
    buf = np.zeros((h * w, 5), np.float32)
    RU = (1.5, 3.0, 6.0, 200.0, 200.0, 200.0, 200.0)
    RV = (0.25, 0.25, 0.35, 0.35, 0.8, 2.0, 200.0)
    for v in range(h):
        for u in range(w):
            if not todo[v, u]:
                continue
            for s in range(7):
                ru, rv = int(RU[s] * px) + 1, int(RV[s] * px) + 1
                n = 0
                tot = 0.0
                for y in range(max(0, v - rv), min(h, v + rv + 1)):
                    for x in range(max(0, u - ru), min(w, u + ru + 1)):
                        if ok[y, x] and (like[y, x] or not strict[v, u]):
                            q = 1.0 if like[y, x] else 0.2
                            buf[n, 0] = a[y, x, 0] * 0.07 + a[y, x, 1] * 0.72 + a[y, x, 2] * 0.21
                            buf[n, 1] = q
                            buf[n, 2:5] = a[y, x]
                            n += 1
                            tot += q
                if tot >= 0.8 * px * px * (0.6 if s < 4 else 0.3):
                    break
            if n == 0:
                continue
            o = np.argsort(buf[:n, 0])
            c = 0.0
            z = np.zeros(3, np.float32)
            zz = 0.0
            for k in o:
                m = c + buf[k, 1] * 0.5
                c += buf[k, 1]
                if 0.4 * tot <= m <= 0.7 * tot:
                    z += buf[k, 2:5] * buf[k, 1]
                    zz += buf[k, 1]
            if zz == 0:
                k = o[n // 2]
                z += buf[k, 2:5]
                zz = 1.0
            out[v, u] = z / zz
    return out


def fill(r, drop=(), soft=()):
    """what no photo shows gets the colour of the wall at that height, with its grain. drop: rectangles (x0,y0,x1,y1: shares of the picture, from the
    top left) that are not the wall; soft: rectangles with something that must not be readable"""
    h, w = r["ok"].shape
    ppm = r["ppm"]
    ins = r["ins"]
    r["cut"] = np.zeros((h, w), bool)
    r["seen"] = float((r["ok"] & ins).sum() / ins.sum())
    for x0, y0, x1, y1 in drop:
        t = (slice(int(y0 * h), int(np.ceil(y1 * h))), slice(int(x0 * w), int(np.ceil(x1 * w))))
        r["ok"][t] = False
        r["cut"][t] = True
    for x0, y0, x1, y1 in soft:
        r["sign"][int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))] = True
    r["share"] = float((r["ok"] & ins).sum() / ins.sum())
    pl = plaster(r)
    r["plaster"] = pl
    if pl is None:
        r["out"] = r["lin"]
        return r
    eaves(r)
    r["copied"] = beside(r)
    A, ok = r["lin"].copy(), r["ok"]
    hole = ins & ~ok
    e = lambda m: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(m * ppm) + 1,) * 2)
    thin = hole & ~(cv2.dilate(cv2.morphologyEx((hole | ~ins).astype(np.uint8), cv2.MORPH_OPEN, e(0.17)), e(0.04)) > 0)
    G = np.maximum(A, 1e-4) ** (1 / 2.2)
    like = ok & (np.abs(np.log(np.maximum(A, 1e-3) / pl)).max(2) < 0.35)
    # colours on a coarse grid
    k_ = max(1, int(round(ppm / 6)))
    sz = (max(2, w // k_), max(2, h // k_))
    sm = lambda a: cv2.resize(a.astype(np.float32), sz, interpolation=cv2.INTER_AREA)
    o_ = sm(ok)
    g_ = sm(G * ok[..., None]) / np.maximum(o_, 1e-3)[..., None]
    ok_ = o_ > 0.6
    li_ = sm(like) > 0.5 * np.maximum(o_, 0.01)
    li_ &= ok_
    cu_ = sm(r["cut"]) > 0.3
    F = _around(g_.astype(np.float32), ok_, li_, ~ok_ | ~li_, cu_ & (li_.sum() > 20), sz[1] / (h / ppm))
    F = np.where((ok_ & li_)[..., None], g_, F).astype(np.float32)
    F = cv2.GaussianBlur(F, (0, 0), 0.3 * sz[1] / (h / ppm))
    F = cv2.resize(F, (w, h), interpolation=cv2.INTER_LINEAR)
    # no visible seam: right beside what is known the colour of that
    near = ok & (np.abs(G - F).max(2) < 0.13) & (like | ~(cv2.dilate(r["cut"].astype(np.uint8), np.ones((int(0.8 * ppm) | 1,) * 2, np.uint8)) > 0))
    for m_ in (0.9, 0.25):
        q = max(1, int(ppm * m_ / 6))
        sm = lambda a: cv2.resize(a.astype(np.float32), (max(2, w // q), max(2, h // q)), interpolation=cv2.INTER_AREA)
        bl = lambda a: cv2.GaussianBlur(a, (0, 0), m_ * ppm / q)
        n_ = bl(sm(near))
        d_ = bl(sm((G - F) * near[..., None])) / np.maximum(n_, 1e-4)[..., None]
        d_ *= np.clip(n_ / 0.35, 0, 1)[..., None]
        F = F + cv2.resize(d_, (w, h), interpolation=cv2.INTER_LINEAR)
    F = np.maximum(F, 0.01) ** 2.2
    # grain: from the largest even patch
    s = max(8, int(0.8 * ppm))
    q = cv2.boxFilter(like.astype(np.float32), -1, (s, s))
    v0, u0 = (
        np.unravel_index(q[s // 2 : h - s // 2 + 1, s // 2 : w - s // 2 + 1].argmax(), q[s // 2 : h - s // 2 + 1, s // 2 : w - s // 2 + 1].shape)
        if h > s and w > s
        else (0, 0)
    )
    g = A[v0 : v0 + s, u0 : u0 + s]
    if g.shape[0] == s and g.shape[1] == s and like[v0 : v0 + s, u0 : u0 + s].mean() > 0.8:
        g = np.log(np.clip(g / np.maximum(cv2.GaussianBlur(g, (0, 0), s / 8), 1e-3), 0.75, 1.33)).mean(2)
        g = g - g.mean()
        win = np.outer(np.hanning(s), np.hanning(s))
        z = np.zeros((h + s, w + s), np.float32)
        z[:s, :s] = g * win
        sp = np.abs(np.fft.rfft2(z))
        ph = np.fft.rfft2(np.random.default_rng(5).normal(size=z.shape))
        t = np.fft.irfft2(sp * ph / np.maximum(np.abs(ph), 1e-9), s=z.shape)[:h, :w]
        t *= min(g.std(), 0.09) / max(t.std(), 1e-9)
        F = F * np.exp(t)[..., None].astype(np.float32)
    a = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), max(1, 0.05 * ppm))
    a = np.clip(a * 2 - 1, 0, 1) * ok
    B = A * a[..., None] + F * (1 - a[..., None])
    if thin.any() and hole.sum() < 0.2 * ins.sum():
        b8 = (255 * np.clip(np.where(ok[..., None], A, 0), 0, 1) ** (1 / 2.2)).astype(np.uint8)
        i8 = cv2.inpaint(b8, (thin | hole).astype(np.uint8), 3, cv2.INPAINT_TELEA)
        B[thin] = LIN[i8[thin]]
    sg = r["sign"] & ins
    if sg.any():  # writing must not be readable
        s_ = max(3, 0.16 * ppm)
        m = cv2.GaussianBlur(cv2.dilate(sg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 0.04 * ppm)[..., None]
        B = B * (1 - m) + cv2.GaussianBlur(B, (0, 0), s_) * m
    B = B * (r["shade"][..., None] * (1 - a[..., None]) + a[..., None])
    r["out"] = B
    return r


def patch(r, l):
    """by hand: pieces of the finished picture put somewhere else in it. l: (x0,y0,x1,y1, u,v, flip): the rectangle gets what the same picture shows
    from (u,v) on, mirrored if flip is 1; all as shares from the top left. For bricks, plinths, a second window like the first"""
    B = r["out"]
    h, w = B.shape[:2]
    f = max(2, int(0.07 * r["ppm"]))
    sh = r["shade"][..., None]
    for x0, y0, x1, y1, u, v, flip in l:
        a, b = int(x0 * w), int(y0 * h)
        e, g = int(u * w), int(v * h)
        W_ = min(int(np.ceil(x1 * w)), w) - a
        H_ = min(int(np.ceil(y1 * h)), h) - b
        W_ = min(W_, w - e)
        H_ = min(H_, h - g)
        s = B[g : g + H_, e : e + W_] / sh[g : g + H_, e : e + W_]
        s = s[:, ::-1] if flip else s
        ramp = lambda n, lo, hi: np.minimum(
            np.clip((np.arange(n) + 0.5) / f, 0, 1) if lo else 1, np.clip((n - np.arange(n) - 0.5) / f, 0, 1) if hi else 1
        ) * np.ones(n)
        m = (ramp(H_, b > 0, b + H_ < h)[:, None] * ramp(W_, a > 0, a + W_ < w)[None])[..., None]
        B[b : b + H_, a : a + W_] = B[b : b + H_, a : a + W_] * (1 - m) + s * sh[b : b + H_, a : a + W_] * m
    return r


def upright(r):
    """do the lines in the picture run level and upright, as on a house that is where the survey says? share of the edges, 0..1"""
    y = cv2.GaussianBlur(np.clip(r["lin"] @ np.array([0.07, 0.72, 0.21], np.float32), 0, 1) ** (1 / 2.2), (0, 0), max(0.8, 0.02 * r["ppm"]))
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1)
    m = np.hypot(gx, gy)
    ok = cv2.erode(r["ok"].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if ok.sum() < 200:
        return 0.0
    ok &= m > max(np.percentile(m[ok], 80), 0.03)
    if ok.sum() < 60:
        return 0.5
    a = np.degrees(np.arctan2(gy[ok], gx[ok])) % 90
    a = np.minimum(a, 90 - a)
    w = np.minimum(m[ok], 0.6)
    return float((w * (a < 5)).sum() / w.sum())


def show(r):
    return (255 * np.clip(np.where(r["ins"][..., None], r["out"] if "out" in r else r["lin"], 0), 0, 1) ** (1 / 2.2)).astype(np.uint8)
