from photos import *
import json, zlib, glob, os, numpy as np


def load(k):
    raw = open(WORK + f"sfm/{k}.bin", "rb").read()
    try:
        raw = zlib.decompress(raw)
    except zlib.error:
        pass
    j = json.loads(raw)
    return j if isinstance(j, list) else [j]
