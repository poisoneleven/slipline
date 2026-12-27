# icon 1: the car sliding towards the viewer in front of its own smoke
from base import *

res, spp = int(sys.argv[1]), int(sys.argv[2])
out = sys.argv[3]
step = 0.045 if res > 600 else 0.07  # size of the smoke's grid in metres
s = start(res=res, spp=spp)
s.render.threads_mode = "FIXED"
s.render.threads = 4
world(lin("5A3570"), lin("4A2350"), lin("140A20"), 0.7)
yaw = math.radians(36)
r, new = car(paint=lin("E62F3A"), metal=0.2, rough=0.22, steer=math.radians(-31))
r.rotation_euler = (0, 0, yaw)
plane(90, mat("ground", lin("241233"), 0.42))
wall(
    (1.2, 30, 7.0), 90, 60, [(0.0, "FF8468"), (0.20, "F0555A"), (0.42, "8E2F5C"), (0.68, "40205A"), (1.0, "1C1236")], 17
)

# smoke rolls off both rear tyres and piles up behind the car
rng = np.random.default_rng(4)
R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
B = []
for side in (0.73, -0.73):
    w = R @ np.array([side, 1.5])
    for k in range(40):
        t = k / 39
        q = w + np.array([-0.06 + 0.22 * side, 0.9]) * (t * 4.2) + rng.normal(0, 0.10 + 0.62 * t, 2)
        rad = 0.30 + 0.95 * t * rng.uniform(0.7, 1.3)
        B.append((q[0], q[1], 0.12 + rad * 0.6 + rng.uniform(0, 1.0) * t, rad, 1.0 - 0.35 * t))
lo, hi = (-4.8, 0.3, 0), (4.2, 7.4, 3.7)
smoke(
    puffs(B, lo, hi, step, rough=0.55, edge=0.30, seed=3, cell=0.75, octaves=4), lo, hi, col=(0.97, 0.92, 0.96), dens=11
)

lamps(r, 9)
light("AREA", (-6.5, 6.0, 11), (0, 2.6, 1.0), lin("FF7A66"), 5200, 3.5)
light("AREA", (7.0, 5.0, 11), (0, 2.4, 1.0), lin("CDB0FF"), 3600, 3.5)
light("AREA", (-3.5, -7, 8.0), (0, 0, 0.4), (1, 0.96, 0.95), 1500, 4)
light("AREA", (5.0, -5.5, 3.6), (0, 0, 0.5), lin("FFD9D0"), 260, 2)
camera((-0.7, -9.2, 1.45), (0.13, 0, 0.87), 82)
render(out)
