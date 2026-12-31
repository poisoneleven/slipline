"""The smallest shapes with eight corners that the pictures of the smoke fit in.

    shapes.py <smoke.png> <SmokeShapes.Generated.cs>

A cloud fills only about half of its square in the sheet. The graphics card has to work out every pixel of the shape that a
puff is drawn in, so for each moment of each look this finds an eight-cornered shape that is as small as possible and holds
the cloud at this moment and at the next one (the game blends from one to the other).
"""

import sys

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from skimage.draw import polygon2mask

CORNERS, ACROSS, MOMENTS, SEEN = 8, 8, 16, 0.060  # thinner than this (the sheet's alpha) nobody sees it


def area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def meet(a, b, c, d):
    """Where the line from a through b meets the one from d through c, ahead of both."""
    u, v = b - a, c - d
    n = u[0] * v[1] - u[1] * v[0]
    if abs(n) < 1e-9:
        return None
    w = d - a
    s = (w[0] * v[1] - w[1] * v[0]) / n
    t = (w[0] * u[1] - w[1] * u[0]) / n
    return a + s * u if s > 1 - 1e-6 and t > 1 - 1e-6 else None


def shape(mask):
    """Corners from -1 to 1, y up, counter-clockwise."""
    w = mask.shape[0]
    y, x = np.nonzero(mask)
    p = np.concatenate([np.stack([x + a, w - y - b], 1) for a in (0, 1) for b in (0, 1)]).astype(float) / w * 2 - 1
    h = p[ConvexHull(p).vertices]
    while len(h) > CORNERS:  # leave out the edge that costs the least: its neighbours are made longer until they meet
        best = None
        n = len(h)
        for i in range(n):
            q = meet(h[i - 1], h[i], h[(i + 1) % n], h[(i + 2) % n])
            if q is None or np.abs(q).max() > 1:
                continue
            more = area(np.stack([h[i], q, h[(i + 1) % n]]))
            if best is None or more < best[0]:
                best = more, i, q
        if best is None:
            raise SystemExit("no such shape")
        _, i, q = best
        k = [j for j in range(n) if j != (i + 1) % n]
        h = h.copy()
        h[i] = q
        h = h[k]
    while len(h) < CORNERS:
        i = int(np.argmax(np.linalg.norm(np.roll(h, -1, 0) - h, axis=1)))
        h = np.insert(h, i + 1, (h[i] + h[(i + 1) % len(h)]) / 2, 0)
    return h


a = np.asarray(Image.open(sys.argv[1]))[..., 3] / 255.0
w = a.shape[1] // ACROSS
looks = a.shape[0] // w // (MOMENTS // ACROSS)
rows, left, lost = [], [], 0.0
cell = lambda look, m: a[(look * 2 + m // ACROSS) * w :, (m % ACROSS) * w :][:w, :w]
for look in range(looks):
    for m in range(MOMENTS):
        both = np.maximum(cell(look, m), cell(look, min(m + 1, MOMENTS - 1)))
        s = np.round(shape(both > SEEN) * 127) / 127
        rows.append(np.round(s * 127).astype(int))
        left.append(area(s) / 4)
        inside = polygon2mask((w, w), np.stack([(1 - s[:, 1]) * w / 2 - 0.5, (s[:, 0] + 1) * w / 2 - 0.5], 1))
        lost = max(lost, float((both * ~inside).max()))
text = "\n".join("            " + " ".join(f"{x}, {y}," for x, y in r) for r in rows)
open(sys.argv[2], "w").write(f"""// Made by tools/build-smoke/shapes.py: do not edit.
namespace Slipline.Core
{{
    static class SmokeShapes
    {{
        /// <summary>For each moment of each look eight corners (x, y; 127 = the edge of its square in the sheet) around the cloud
        /// at this moment and the next. They take up {100 * np.mean(left):.0f} % of the square.</summary>
        public static readonly sbyte[] Corners =
        {{
{text}
        }};
    }}
}}
""")
print(
    f"{looks} looks, the shapes take up {100 * np.mean(left):.0f} % of the squares ({100 * min(left):.0f} to {100 * max(left):.0f} %); the thickest smoke outside of them: {lost:.3f}"
)
