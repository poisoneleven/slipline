# finish a render: glow around lights, a touch of contrast, darker corners, crisp edges. post.py <in> <out> [bloom] [vignette] [depth]
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

src, dst = sys.argv[1], sys.argv[2]
bloom = float(sys.argv[3]) if len(sys.argv) > 3 else 0.35
vig = float(sys.argv[4]) if len(sys.argv) > 4 else 0.18
a = np.asarray(Image.open(src).convert("RGB")).astype(np.float32) / 255
n = a.shape[0]
deep = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
if deep:  # darker middle tones and fuller colours
    lum = (a * (0.2126, 0.7152, 0.0722)).sum(2, keepdims=True)
    a = np.clip(lum + (a - lum) * (1 + 0.30 * deep), 0, 1) ** (1 + 0.38 * deep)
hot = np.clip((a.max(2, keepdims=True) - 0.86) / 0.14, 0, 1) * a
g = sum(gaussian_filter(hot, (n * r, n * r, 0)) * w for r, w in ((0.006, 0.5), (0.018, 0.3), (0.05, 0.2)))
a = 1 - (1 - a) * (1 - np.clip(g * bloom, 0, 1))
y, x = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1
a *= (1 - vig * np.clip((x * x + y * y - 0.55) / 1.45, 0, 1))[..., None]
a = np.clip(a, 0, 1)
a = a + 0.10 * (a - 0.5) * (1 - np.abs(2 * a - 1))  # gentle contrast in the middle tones
a = a + 0.45 * (a - gaussian_filter(a, (1.1, 1.1, 0)))
a = np.clip(a, 0, 1) * 255 + np.random.default_rng(0).uniform(-0.5, 0.5, a.shape)  # no visible steps in the gradients
Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)).save(dst, optimize=True)
