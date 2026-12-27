# icon 3: the smoking rear wheel, close up
from base import *

res, spp = int(sys.argv[1]), int(sys.argv[2])
out = sys.argv[3]
step = 0.022 if res > 600 else 0.035  # size of the smoke's grid in metres
s = start(res=res, spp=spp)
s.render.threads_mode = "FIXED"
s.render.threads = 4
world(lin("A98BC4"), lin("6A3F78"), lin("24162F"), 0.85)
s.cycles.volume_bounces = 10
r, new = car(paint=lin("D3202F"), metal=0.2, rough=0.34)
for m in bpy.data.materials:  # so close up, a soft clear coat looks better than a mirror
    if m.name.startswith("Paint"):
        m.node_tree.nodes["Principled BSDF"].inputs["Coat Roughness"].default_value = 0.20
plane(90, mat("ground", lin("201030"), 0.38))
wall(
    (-14, 8, 2.0), 60, 40, [(0.0, "FF7A66"), (0.25, "D8485C"), (0.55, "7A2A5C"), (1.0, "2A1846")], 14
).rotation_euler = (math.pi / 2, 0, math.pi / 2)

w = np.array([0.80, 1.41])  # the wheel
rng = np.random.default_rng(7)
B = [(w[0] + 0.02, w[1] + 0.26, 0.07, 0.12, 1.0), (w[0] + 0.05, w[1] + 0.36, 0.11, 0.16, 1.0)]
for k in range(60):
    t = k / 59
    B.append(
        (
            w[0] + 0.05 + rng.normal(0, 0.07 + 0.30 * t),
            w[1] + 0.34 + 2.3 * t + rng.normal(0, 0.10),
            0.10 + 0.72 * t**0.8 * rng.uniform(0.15, 1.35),
            0.13 + 0.40 * t * rng.uniform(0.7, 1.3),
            1 - 0.3 * t,
        )
    )
for k in range(16):  # a little of it is carried round with the tyre, up into the arch
    a = math.radians(-20 + 85 * k / 15)
    B.append(
        (
            w[0] + 0.02 + rng.normal(0, 0.03),
            w[1] + 0.37 * math.cos(a),
            0.32 + 0.37 * math.sin(a),
            0.07 + 0.04 * rng.uniform(0, 1),
            0.55,
        )
    )
lo, hi = (-0.5, 1.3, 0), (2.7, 4.6, 1.9)
smoke(puffs(B, lo, hi, step, rough=0.55, edge=0.32, seed=9, cell=0.26), lo, hi, col=(0.98, 0.94, 0.97), dens=22)
light("AREA", (4.4, -2.0, 3.0), (0.8, 1.45, 0.35), (1, 0.97, 0.95), 230, 1.4)
light("AREA", (2.2, 2.0, 7.0), (0.8, 1.9, 0.6), (1, 0.90, 0.88), 260, 4.0)
light("AREA", (1.4, 6.2, 3.4), (0.8, 2.2, 0.5), lin("FFA08C"), 620, 3.0)
light("AREA", (4.6, 6.2, 3.6), (0.8, 2.2, 0.35), lin("FFF4F2"), 860, 3.6)
camera((4.6, 2.35, 0.50), (0.78, 1.66, 0.42), 108)
render(out)
