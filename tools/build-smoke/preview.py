"""The sheet as the game lights it: sun from the upper right, sky from above, asphalt behind.

preview.py <folder of light.py> <out.png> [how thick, 1 = as simulated]
"""

import json
import sys

import numpy as np
from PIL import Image

folder, out, thick = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
sheet = np.asarray(Image.open(folder + "/smoke.png")).astype(float) / 255
meta = json.load(open(folder + "/smoke.json"))
right, above, mean = (sheet[..., i] * meta["light"] for i in range(3))
depth = sheet[..., 3] ** 2 * 6 * thick
sun = np.array([0.62, 0.62, 0.48]) ** 2  # its share from the right, from above and from the viewer's side
light = (sun[0] * right + sun[1] * above + sun[2] * (0.41 + 0.1 * np.exp(-depth)))[..., None] * np.array([1, 0.95, 0.86]) * 1.3
light = light + (0.35 * above + 0.65 * mean)[..., None] * np.array([0.72, 0.80, 0.92]) * 0.62
cover = 1 - np.exp(-depth[..., None] * np.array([0.8, 1, 1.25]))  # thin smoke is bluish
colour = np.clip(light * cover + np.array([0.13, 0.125, 0.12]) * np.exp(-depth)[..., None], 0, 1) ** (1 / 2.2)
Image.fromarray((colour * 255).astype(np.uint8)).save(out)
