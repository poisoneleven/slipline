"""Points of a photo by the network DISK, and which points of two photos are the same by LightGlue (both Apache 2.0)"""

from photos import *
import onnxruntime as ort, numpy as np, time, sys, os, json
from PIL import Image

D = WORK + "lg/"
_s = {}


def net(f, threads):
    if f not in _s:
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        o.log_severity_level = 3
        _s[f] = ort.InferenceSession(D + f, o, providers=["CPUExecutionProvider"])
    return _s[f]


def points(i, side=1024, most=2048, threads=1, pano=False):
    """points (full-size pixels), descriptors; none on cars, plants, sky"""
    im = Image.open(WORK + f"img/{i}.jpg")
    W, H = im.size
    im.draft("RGB", (side, side))
    k = side / max(W, H)
    w, h = int(round(W * k / 16)) * 16, int(round(H * k / 16)) * 16
    a = np.asarray(im.convert("RGB").resize((w, h), Image.LANCZOS), np.float32) / 255
    kp, sc, de = net("disk.onnx", threads).run(None, {"image": a.transpose(2, 0, 1)[None]})
    kp, sc, de = kp[0].astype(np.float32), sc[0], de[0]
    from masks import mask, IN_FRONT

    m = mask(i, w, h, IN_FRONT)
    ok = ~m[kp[:, 1].astype(int), kp[:, 0].astype(int)].astype(bool)
    kp, sc, de = kp[ok], sc[ok], de[ok]
    o = np.argsort(-sc)[:most]
    kp, de = kp[o], de[o]
    return (kp + 0.5) * np.array([W / w, H / h], np.float32), de.astype(np.float32), (W, H)


def same(A, B, threads=1):
    n = lambda k, s: ((k - np.array(s, np.float32) / 2) / (max(s) / 2)).astype(np.float32)[None]
    m, s = net("disk_lightglue_fused_cpu.onnx", threads).run(None, dict(kpts0=n(A[0], A[2]), kpts1=n(B[0], B[2]), desc0=A[1][None], desc1=B[1][None]))
    return m, s
