# icon 4: night, from behind: burning tail lights, flames out of the exhaust, red-lit smoke
from base import *

res, spp = int(sys.argv[1]), int(sys.argv[2])
out = sys.argv[3]
step = 0.05 if res > 600 else 0.07  # size of the smoke's grid in metres
s = start(res=res, spp=spp)
s.render.threads_mode = "FIXED"
s.render.threads = 4
world(lin("2C1E50"), lin("22163C"), lin("08040F"), 0.6)
r, new = car(paint=lin("1C2F9E"), metal=0.45, rough=0.22, tail=6.5, steer=math.radians(24))
plane(90, mat("ground", lin("150C22"), 0.50))
wall((-8, -26, 4.0), 110, 60, [(0.0, "7A2A55"), (0.25, "4A2058"), (0.55, "22143F"), (1.0, "0D081C")], 24)

# smoke from both rear tyres, drifting off to the left behind the car
rng = np.random.default_rng(12)
B = []
for side in (0.73, -0.73):
    w = np.array([side, 1.45])
    for k in range(5 if side > 0 else 0, 34):
        t = k / 33
        q = w + np.array([-0.85, -0.55]) * (t * 4.6) + rng.normal(0, 0.10 + 0.62 * t, 2)
        rad = 0.24 + 0.85 * t * rng.uniform(0.7, 1.3)
        B.append((q[0], q[1], 0.10 + rad * 0.55 + rng.uniform(0, 1.1) * t, rad, 1.0 - 0.45 * t))
lo, hi = (-6.4, -4.6, 0), (2.2, 3.0, 3.4)
D = puffs(B, lo, hi, step, rough=0.55, edge=0.34, seed=6, cell=0.62)
side = np.linspace(lo[0], hi[0], D.shape[0]) > 0.6  # nothing floats beside the doors
D[side] = 0
smoke(D, lo, hi, col=(0.95, 0.90, 0.96), dens=8)

# flames: one burst for each pair of pipes, blue at the mouth, white-hot inside, orange outside
fl = bpy.data.materials.new("flame")
t, N, L = nodes(fl)
N.clear()
at = N.new("ShaderNodeAttribute")
at.attribute_name = "density"
cr = N.new("ShaderNodeValToRGB")
L.new(at.outputs["Fac"], cr.inputs[0])
e = cr.color_ramp.elements
e[0].position, e[0].color = 0.0, (0, 0, 0, 1)
e[1].position, e[1].color = 1.0, (1.0, 0.72, 0.34, 1)
for pos, col in ((0.10, (0.35, 0.02, 0.01, 1)), (0.35, (1.0, 0.13, 0.015, 1)), (0.65, (1.0, 0.36, 0.05, 1))):
    k = e.new(pos)
    k.color = col
em = N.new("ShaderNodeEmission")
L.new(cr.outputs[0], em.inputs[0])
mu = N.new("ShaderNodeMath")
mu.operation = "MULTIPLY"
mu.inputs[1].default_value = 60
L.new(at.outputs["Fac"], mu.inputs[0])
L.new(mu.outputs[0], em.inputs[1])
o = N.new("ShaderNodeOutputMaterial")
L.new(em.outputs[0], o.inputs["Volume"])
fs = 0.016 if step > 0.06 else 0.010
for sx in (1, -1):
    lo, hi = (sx * 0.43 - 0.36, 2.20, 0.02), (sx * 0.43 + 0.36, 3.34, 0.66)
    n = [int(round((b - a) / fs)) for a, b in zip(lo, hi)]
    X, Y, Z = np.meshgrid(*[np.linspace(a, b, k, dtype=np.float32) for a, b, k in zip(lo, hi, n)], indexing="ij")
    f = np.clip((Y - 2.28) / 0.98, 0, 1)
    nx, nz = fbm(n, 0.16 / fs, 4, 20 + sx, billow=False), fbm(n, 0.16 / fs, 4, 30 + sx, billow=False)
    nn = fbm(n, 0.10 / fs, 4, 40 + sx, billow=False)
    D = np.zeros(n, np.float32)
    for px in (0.3885, 0.4715):
        cx = sx * (px + (0.43 - px) * np.minimum(f * 2.2, 1))
        rr = np.sqrt((X - cx - 0.30 * f * nx) ** 2 + (Z - 0.2785 - 0.05 * f - 0.30 * f * nz) ** 2)
        wd = 0.026 + 0.135 * np.clip(np.sin(np.pi * np.clip(f, 0, 1) ** 0.72), 0, 1) ** 1.2 * (1 + 1.1 * nn)
        D = np.maximum(
            D,
            np.clip(1.15 - rr / np.maximum(wd, 0.008), 0, 1) ** 1.2
            * np.clip((1 - f) * 3.2 + 0.9 * nn, 0, 1)
            * (Y > 2.275),
        )
    v = smoke(D, lo, hi, name="flame%d" % sx)
    for md in v.modifiers:
        for nd in md.node_group.nodes:
            if nd.bl_idname == "GeometryNodeSetMaterial":
                nd.inputs["Material"].default_value = fl
    light("POINT", (sx * 0.43, 2.85, 0.34), (0, 0, 0), (1.0, 0.42, 0.12), 34, 0.12)

light("AREA", (6.0, 1.0, 6.5), (0, 1.0, 0.8), lin("FF8A78"), 380, 1.6)
light("AREA", (-5.0, 5.5, 6.5), (0, 0.8, 0.8), lin("B8A2FF"), 420, 3)
light("AREA", (-2.0, -6.5, 8.0), (-1.5, -1.0, 1.2), lin("FF6A78"), 1500, 4)
camera((3.3, 7.9, 1.12), (-0.46, 0.62, 0.72), 74)
render(out)
