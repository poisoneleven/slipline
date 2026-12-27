# icon 2: from above; the tyre marks draw the S
from base import *
from scipy.ndimage import gaussian_filter1d

res, spp = int(sys.argv[1]), int(sys.argv[2])
out = sys.argv[3]
step = 0.045 if res > 600 else 0.07  # size of the smoke's grid in metres
s = start(res=res, spp=spp)
s.render.threads_mode = "FIXED"
s.render.threads = 4
world((1, 1, 1), (0.95, 0.92, 0.97), (0.6, 0.5, 0.6), 0.45)
s.cycles.volume_bounces = 12
s.cycles.sample_clamp_direct = 3


def arc(c, r, a0, a1, n=90):
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


# the S: from the lower left, round the lower bow, across, round the upper bow, out to the upper right
R, W = 2.05, 0.35
P = np.concatenate(
    [
        np.stack([np.linspace(-3.5, W, 40), np.full(40, -2 * R)], 1),
        arc((W, -R), R, -90, 90)[2:],
        np.stack([np.linspace(W, -W, 12), np.zeros(12)], 1)[1:-1],
        arc((-W, R), R, 270, 90)[2:],
        np.stack([np.linspace(-W + 0.1, 1.9, 30), np.full(30, 2 * R)], 1),
    ]
)
P[:, 0] += P[:, 1] * 0.17
d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
u = np.linspace(0, d[-1], 700)
P = np.stack([np.interp(u, d, P[:, k]) for k in (0, 1)], 1)
P = np.stack([gaussian_filter1d(P[:, k], 12, mode="nearest") for k in (0, 1)], 1)
P[:, 0] -= 0.45
P[:, 1] -= 0.55
t = np.gradient(P, axis=0)
t /= np.linalg.norm(t, axis=1)[:, None]
n = np.stack([-t[:, 1], t[:, 0]], 1)

flat = lambda m: (m.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].__setattr__("default_value", 0), m)[
    1
]
m = flat(mat("mark", lin("2E0F2C"), 0.9))
for q in (0.70, -0.70):
    Q = P + n * q
    k = 26 if q > 0 else 0  # both marks start on one slanted line, like the letters of the title
    ribbon(Q[k:], 0.66, m, z=0.004, slant=0.32)
g = flat(mat("ground", lin("F0555A"), 0.9))
nt, N, L = nodes(g)
b = N["Principled BSDF"]
tc = N.new("ShaderNodeTexCoord")
sx = N.new("ShaderNodeSeparateXYZ")
L.new(tc.outputs["Object"], sx.inputs[0])
ma = N.new("ShaderNodeMapRange")
ma.inputs[1].default_value, ma.inputs[2].default_value = -6.0, 6.0
L.new(sx.outputs[1], ma.inputs[0])
cr = N.new("ShaderNodeValToRGB")
cr.color_ramp.elements[0].color = (*lin("D93450"), 1)
cr.color_ramp.elements[1].color = (*lin("FF7460"), 1)
L.new(ma.outputs[0], cr.inputs[0])
L.new(cr.outputs[0], b.inputs["Base Color"])
plane(60, g)

yaw = math.radians(90 - 30)
sc = 1.32
r, new = car(paint=(0.76, 0.76, 0.78), metal=0.0, rough=0.6, coat=0.0, steer=math.radians(28))
for m in bpy.data.materials:  # seen from straight above, glass and seals would only mirror the sun
    if m.name.startswith(("Glass", "LampGlass", "Parts", "Paint")):
        m.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0
e = P[-1]
r.scale = (sc, sc, sc)
r.location = (e[0] + 0.55, e[1] - 0.15, 0)
r.rotation_euler = (0, 0, yaw)
M = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
rng = np.random.default_rng(5)
B = []
for side in (0.73, -0.73):
    w = M @ np.array([side, 1.5]) * sc + np.array(r.location[:2])
    for k in range(16):
        f = k / 15
        q = w + np.array([-1.0, 0.10]) * (f * 2.3) + rng.normal(0, 0.08 + 0.24 * f, 2)
        B.append((q[0], q[1], 0.35 + 0.3 * f, 0.26 + 0.42 * f * rng.uniform(0.6, 1.2), 1.0 - 0.75 * f))
lo = (float(e[0]) - 5.4, float(e[1]) - 2.6, 0)
hi = (float(e[0]) + 1.6, float(e[1]) + 3.6, 1.7)
smoke(puffs(B, lo, hi, step, rough=0.45, edge=0.45, seed=8, cell=0.5), lo, hi, col=(1.0, 1.0, 1.0), dens=6.5, aniso=0.0)
light("SUN", (-4, 5, 9), (0, 0, 0), (1, 0.97, 0.94), 2.6, math.radians(7))
camera((0, 0, 40), (0, 0, 0), ortho=13.3)
bpy.context.scene.camera.rotation_euler = (0, 0, 0)
render(out)
