"""Turns the painted sheets into what graphics cards read (ASTC), each with ever smaller copies for the distance. They travel in
the ring's own file (write.py), so that the game starts without them.

    squeeze.py [name, name, ...]    work/sheets/*.png (all, or only these) -> work/sheets.npz: per sheet its bytes, the lowest row first, and "_size": width, height, copies

In the smaller copies, sheets with cut-out things (leaves, nets, trees) keep the share that is seen of them, or woods and fences
would thin out in the distance.
"""
import os
import sys
import time

import numpy as np
from astc_encoder import ASTCConfig, ASTCContext, ASTCImage, ASTCProfile, ASTCSwizzle, ASTCType
from PIL import Image

from survey import WORK

# texels along a block (fewer: finer), whether it holds colours as screens show them, whether things are cut out in it, whether it repeats
SHEETS = {"leaf": (6, True, True, True), "things": (6, True, False, True), "things-relief": (6, False, False, True), "trees": (5, False, True, False), "paint": (6, False, False, False),
          "passing": (8, True, False, False)}
QUALITY = 95


def smaller(a, repeats):
    """The next smaller copy of a picture whose values may be averaged."""
    h, w = a.shape[:2]
    to = max(1, w // 2), max(1, h // 2)
    m = 8 if repeats and min(w, h) >= 16 else 0
    a = np.pad(a, ((m, m), (m, m), (0, 0)), mode="wrap" if repeats else "edge") if m else a
    size = to[0] + m, to[1] + m
    out = np.stack([np.asarray(Image.fromarray(a[..., k], "F").resize(size, Image.LANCZOS)) for k in range(4)], -1)
    return np.clip(out[m // 2 : m // 2 + to[1], m // 2 : m // 2 + to[0]], 0, 1)


def seen(alpha, share):
    """The alpha channel, stretched so that this share of it is above a half."""
    low, high = 0.0, 4.0
    for _ in range(14):
        mid = (low + high) / 2
        low, high = (mid, high) if (alpha * mid > 0.5).mean() < share else (low, mid)
    return np.clip(alpha * high, 0, 1)


def squeeze(name, threads=4):
    block, colours, cut, repeats = SHEETS[name]
    p = np.asarray(Image.open(WORK + "/sheets/%s.png" % name).convert("RGBA")).astype(np.float32) / 255
    p = p[::-1]
    share = (p[..., 3] > 0.5).mean()
    a = p.copy()
    if colours:
        a[..., :3] = np.where(p[..., :3] <= 0.04045, p[..., :3] / 12.92, ((p[..., :3] + 0.055) / 1.055) ** 2.4)
    context = ASTCContext(ASTCConfig(ASTCProfile.LDR_SRGB if colours else ASTCProfile.LDR, block, block, quality=QUALITY), threads)
    out, copies, off = [], 0, None
    while True:
        q = a.copy()
        if colours:
            q[..., :3] = np.where(a[..., :3] <= 0.0031308, a[..., :3] * 12.92, 1.055 * a[..., :3] ** (1 / 2.4) - 0.055)
        if cut and copies:
            q[..., 3] = seen(q[..., 3], share)
        raw = np.round(q * 255).astype(np.uint8)
        h, w = raw.shape[:2]
        data = context.compress(ASTCImage(ASTCType.U8, w, h, 1, raw.tobytes()), ASTCSwizzle.from_str("RGBA"))
        assert len(data) == -(-w // block) * -(-h // block) * 16
        if not copies:
            back = context.decompress(data, ASTCImage(ASTCType.U8, w, h, 1), ASTCSwizzle.from_str("RGBA")).data
            off = np.abs(np.frombuffer(back, np.uint8).reshape(raw.shape).astype(int) - raw)
        out.append(data)
        copies += 1
        if w == 1 and h == 1:
            return b"".join(out), (p.shape[1], p.shape[0], copies), off
        a = smaller(a, repeats)


if __name__ == "__main__":
    t0 = time.time()
    files = dict(np.load(WORK + "/sheets.npz")) if sys.argv[1:] else {}
    for name in sys.argv[1:] or SHEETS:
        if not os.path.exists(WORK + "/sheets/%s.png" % name):
            continue
        data, size, off = squeeze(name)
        files[name], files[name + "_size"] = np.frombuffer(data, np.uint8), np.array(size)
        print("%5.1f s %-14s %d x %d, %d copies, %.2f MB; off by %.1f of 255 on average, 99 %% within %d" % (time.time() - t0, name, *size, len(data) / 1e6, off.mean(), np.percentile(off, 99)), flush=True)
    np.savez(WORK + "/sheets.npz", **files)
