# paint the S sign's background without visible colour steps and lay the sign on it
import os

import numpy as np
from PIL import Image

O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work", "out", "")
rgb = lambda h: np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], float)
dark = ["#38264F", "#1C1233", "#4A1A34"]
looks = {
    "dark": (dark, "#C23B5C", "icon-5-s-dark"),
    "dark-android": (dark, "#C23B5C", "icon-5-s-dark-android"),
    "coral": (["#FF8468", "#EC5058", "#C92B4E"], "#FFB08E", "icon-6-s-coral"),
}
y, x = (np.mgrid[0:1024, 0:1024] + 0.5) / 1024
t = np.clip((x * 0.55 + y) / (0.55**2 + 1), 0, 1)
r = np.hypot(x - 0.5, y - 0.56) / 0.52
smooth = lambda u: u * u * (3 - 2 * u)
for n, (bg, glow, name) in looks.items():
    a, b, c = map(rgb, bg)
    u = np.where(t < 0.52, t / 0.52, (t - 0.52) / 0.48)[..., None]
    im = np.where((t < 0.52)[..., None], a + (b - a) * smooth(u), b + (c - b) * smooth(u))
    g = (0.62 * np.clip(1 - r, 0, 1) ** 2)[..., None]
    im = im * (1 - g) + rgb(glow) * g
    s = np.asarray(Image.open(O + "s-%s.png" % n).convert("RGBA")).astype(float)
    k = s[..., 3:] / 255
    im = im * (1 - k) + s[..., :3] * k
    im += np.random.default_rng(1).triangular(-1, 0, 1, im.shape)
    Image.fromarray(np.clip(im + 0.5, 0, 255).astype(np.uint8)).save(O + name + ".png", optimize=True)
