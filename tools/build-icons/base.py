# shared pieces of the icon scenes: the car, its paint, lights, smoke, camera, render
import bpy, math, sys, time, os, numpy as np
from mathutils import Vector, Matrix

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work", "")
lin = lambda h: tuple(
    (
        ((int(h[i : i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4
        if int(h[i : i + 2], 16) / 255 > 0.04045
        else int(h[i : i + 2], 16) / 255 / 12.92
    )
    for i in (0, 2, 4)
)
CORAL, PLUM, NIGHT, LAV, WHITE = lin("EC5A5D"), lin("4D1C33"), lin("221A40"), lin("BFB0DB"), (1, 1, 1)


def start(res=1024, spp=96, exposure=0.0, look="None", view="Standard"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = spp
    s.cycles.use_adaptive_sampling = True
    s.cycles.adaptive_threshold = 0.02
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPENIMAGEDENOISE"
    s.cycles.max_bounces = 8
    s.cycles.volume_bounces = 2
    s.cycles.transparent_max_bounces = 12
    s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
    s.render.threads_mode = "AUTO"
    s.render.resolution_x = s.render.resolution_y = res
    s.render.resolution_percentage = 100
    s.view_settings.view_transform = view
    s.view_settings.exposure = exposure
    try:
        s.view_settings.look = look
    except Exception:
        pass
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGB"
    s.render.use_persistent_data = True
    w = bpy.data.worlds.new("w")
    s.world = w
    return s


def nodes(idb):
    idb.use_nodes = True
    t = idb.node_tree
    return t, t.nodes, t.links


def world(top, mid, low, strength=1.0, seen=None):
    "a soft gradient sky that lights the car; seen = colour the camera sees instead"
    t, N, L = nodes(bpy.context.scene.world)
    N.clear()
    g = N.new("ShaderNodeTexCoord")
    x = N.new("ShaderNodeSeparateXYZ")
    L.new(g.outputs["Generated"], x.inputs[0])
    m = N.new("ShaderNodeMapRange")
    m.inputs[1].default_value = -1
    m.inputs[2].default_value = 1
    L.new(x.outputs[2], m.inputs[0])
    r = N.new("ShaderNodeValToRGB")
    L.new(m.outputs[0], r.inputs[0])
    e = r.color_ramp.elements
    e[0].position = 0.35
    e[0].color = (*low, 1)
    e[1].position = 0.95
    e[1].color = (*top, 1)
    k = e.new(0.55)
    k.color = (*mid, 1)
    b = N.new("ShaderNodeBackground")
    b.inputs[1].default_value = strength
    L.new(r.outputs[0], b.inputs[0])
    o = N.new("ShaderNodeOutputWorld")
    if seen is None:
        L.new(b.outputs[0], o.inputs[0])
        return
    c = N.new("ShaderNodeBackground")
    c.inputs[0].default_value = (*seen, 1)
    p = N.new("ShaderNodeLightPath")
    q = N.new("ShaderNodeMixShader")
    L.new(p.outputs["Is Camera Ray"], q.inputs[0])
    L.new(b.outputs[0], q.inputs[1])
    L.new(c.outputs[0], q.inputs[2])
    L.new(q.outputs[0], o.inputs[0])


def mat(name, col=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, coat=0.0, emit=None, power=0.0):
    m = bpy.data.materials.new(name)
    t, N, L = nodes(m)
    b = N.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*col[:3], 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.03
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = power
    return m


def car(file="audi.glb", paint=CORAL, metal=0.35, rough=0.28, coat=1.0, tail=6.0, glass=None, steer=0.0, spin=0.0):
    "the game's car: nose towards -y, wheels on z = 0. Its paint keeps the drawn gaps"
    old = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=S + file)
    new = [o for o in bpy.data.objects if o not in old]
    root = bpy.data.objects.new("car", None)
    bpy.context.collection.objects.link(root)
    for o in new:
        if o.parent is None:
            o.parent = root
        if o.type == "MESH":
            for p in o.data.polygons:
                p.use_smooth = True
    for m in {k.material for o in new if o.type == "MESH" for k in o.material_slots if k.material}:
        t, N, L = nodes(m)
        b = N.get("Principled BSDF")
        if m.name.startswith("Paint"):
            tex = next((n for n in N if n.type == "TEX_IMAGE"), None)
            b.inputs["Metallic"].default_value = metal
            b.inputs["Roughness"].default_value = rough
            b.inputs["Coat Weight"].default_value = coat
            b.inputs["Coat Roughness"].default_value = 0.02
            for i in ("Base Color", "Metallic", "Roughness"):
                for l in list(b.inputs[i].links):
                    L.remove(l)
            x = N.new("ShaderNodeSeparateColor")
            L.new(tex.outputs[0], x.inputs[0])
            r = N.new("ShaderNodeMapRange")
            r.inputs[1].default_value = 0.05
            r.inputs[2].default_value = 0.55
            L.new(x.outputs[0], r.inputs[0])
            q = N.new("ShaderNodeMix")
            q.data_type = "RGBA"
            q.inputs[6].default_value = (0.002, 0.002, 0.003, 1)
            q.inputs[7].default_value = (*paint, 1)
            L.new(r.outputs[0], q.inputs[0])
            L.new(q.outputs[2], b.inputs["Base Color"])
        elif m.name.startswith("TailLight"):
            b.inputs["Emission Strength"].default_value = tail
        elif m.name.startswith("Glass"):
            for l in list(b.inputs["Base Color"].links):
                L.remove(l)
            b.inputs["Base Color"].default_value = (*(glass or (0.006, 0.006, 0.010)), 1)
            b.inputs["Roughness"].default_value = 0.02
    for o in new:
        if o.name.startswith(("WheelFL", "WheelFR")):
            o.rotation_mode = "XYZ"
            o.rotation_euler = (o.rotation_euler[0], o.rotation_euler[1], o.rotation_euler[2] + steer)
    return root, new


def light(kind, at, to, col, power, size=1.0, size_y=None, spread=None):
    d = bpy.data.lights.new("l", kind)
    d.color = col
    d.energy = power
    if kind == "AREA":
        d.shape = "RECTANGLE" if size_y else "DISK"
        d.size = size
        if size_y:
            d.size_y = size_y
        if spread:
            d.spread = spread
    elif kind == "SUN":
        d.angle = size
    else:
        d.shadow_soft_size = size
    o = bpy.data.objects.new("l", d)
    bpy.context.collection.objects.link(o)
    o.location = at
    o.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    return o


def camera(at, to, lens=50, ortho=None, roll=0.0, shift=(0, 0), fstop=None, focus=None):
    d = bpy.data.cameras.new("c")
    d.lens = lens
    d.sensor_width = 36
    d.shift_x, d.shift_y = shift
    o = bpy.data.objects.new("c", d)
    bpy.context.collection.objects.link(o)
    o.location = at
    q = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_matrix() @ Matrix.Rotation(roll, 3, "Z")
    o.rotation_euler = q.to_euler()
    if ortho:
        d.type = "ORTHO"
        d.ortho_scale = ortho
    if fstop:
        d.dof.use_dof = True
        d.dof.aperture_fstop = fstop
        d.dof.focus_distance = focus or (Vector(to) - Vector(at)).length
    bpy.context.scene.camera = o
    return o


def plane(size, m, z=0.0, at=(0, 0)):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(at[0], at[1], z))
    o = bpy.context.object
    o.data.materials.append(m)
    return o


def ribbon(P, width, m, z=0.003, slant=0.0):
    "a flat strip along the points P (n,2); uv: across, along in metres"
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    w = np.broadcast_to(np.asarray(width, float), len(P)) / 2
    sh = d * (slant * w * np.clip(1 - s / (3 * w), 0, 1))[:, None]
    V = np.concatenate([P + n * w[:, None] + sh, P - n * w[:, None] - sh])
    k = len(P)
    me = bpy.data.meshes.new("r")
    me.from_pydata([(*v, z) for v in V], [], [(i, i + 1, i + 1 + k, i + k)[::-1] for i in range(k - 1)])
    uv = me.uv_layers.new()
    for l in me.loops:
        i = l.vertex_index
        uv.data[l.index].uv = (0 if i < k else 1, s[i % k])
    o = bpy.data.objects.new("r", me)
    bpy.context.collection.objects.link(o)
    me.materials.append(m)
    return o


def smoke(D, lo, hi, col=(0.9, 0.88, 0.95), dens=6.0, aniso=0.2, name="smoke", glow=None):
    "a density grid D (nx,ny,nz) between lo and hi, as a real volume"
    nx, ny, nz = D.shape
    me = bpy.data.meshes.new(name + "g")
    me.vertices.add(D.size)
    a = me.attributes.new("d", "FLOAT", "POINT")
    a.data.foreach_set("value", D.transpose(2, 1, 0).ravel().astype(np.float32))
    g = bpy.data.objects.new(name + "g", me)
    bpy.context.collection.objects.link(g)
    g.hide_render = True
    g.hide_viewport = False
    g.location = (0, 0, -500)
    vm = bpy.data.materials.new(name)
    t, N, L = nodes(vm)
    N.clear()
    v = N.new("ShaderNodeVolumePrincipled")
    v.inputs["Color"].default_value = (*col, 1)
    v.inputs["Density"].default_value = dens
    v.inputs["Anisotropy"].default_value = aniso
    o_ = N.new("ShaderNodeOutputMaterial")
    L.new(v.outputs[0], o_.inputs["Volume"])
    if glow:
        v.inputs["Emission Color"].default_value = (*glow[0], 1)
        v.inputs["Emission Strength"].default_value = glow[1]
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    out = N.new("NodeGroupOutput")
    oi = N.new("GeometryNodeObjectInfo")
    oi.inputs[0].default_value = g
    na = N.new("GeometryNodeInputNamedAttribute")
    na.data_type = "FLOAT"
    na.inputs[0].default_value = "d"
    si = N.new("GeometryNodeSampleIndex")
    si.data_type = "FLOAT"
    si.domain = "POINT"
    L.new(oi.outputs["Geometry"], si.inputs["Geometry"])
    L.new(na.outputs[0], si.inputs["Value"])
    pos = N.new("GeometryNodeInputPosition")
    sx = N.new("ShaderNodeSeparateXYZ")
    L.new(pos.outputs[0], sx.inputs[0])

    def f(op, a, b):
        m = N.new("ShaderNodeMath")
        m.operation = op
        for i, x in enumerate((a, b)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                m.inputs[i].default_value = x
            else:
                L.new(x, m.inputs[i])
        return m.outputs[0]

    ix = [
        f(
            "MINIMUM",
            f(
                "MAXIMUM",
                f(
                    "ROUND",
                    f("MULTIPLY", f("SUBTRACT", sx.outputs[k], float(lo[k])), (n - 1) / float(hi[k] - lo[k])),
                    None,
                ),
                0,
            ),
            n - 1,
        )
        for k, n in enumerate(D.shape)
    ]
    idx = f("ADD", ix[0], f("MULTIPLY", f("ADD", ix[1], f("MULTIPLY", ix[2], ny)), nx))
    ti = N.new("FunctionNodeFloatToInt")
    L.new(idx, ti.inputs[0])
    L.new(ti.outputs[0], si.inputs["Index"])
    vc = N.new("GeometryNodeVolumeCube")
    L.new(si.outputs[0], vc.inputs["Density"])
    vc.inputs["Min"].default_value = lo
    vc.inputs["Max"].default_value = hi
    for k, n in zip(("Resolution X", "Resolution Y", "Resolution Z"), D.shape):
        vc.inputs[k].default_value = n
    sm = N.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = vm
    L.new(vc.outputs[0], sm.inputs[0])
    L.new(sm.outputs[0], out.inputs[0])
    h = bpy.data.meshes.new(name)
    o = bpy.data.objects.new(name, h)
    bpy.context.collection.objects.link(o)
    md = o.modifiers.new("n", "NODES")
    md.node_group = ng
    return o


def fbm(shape, cell, octaves=4, seed=0, gain=0.5, billow=True):
    "smooth fractal noise on a grid; billow gives round puffs with creases"
    from scipy.ndimage import zoom

    r = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    a = 1.0
    tot = 0
    for _ in range(octaves):
        n = [max(int(math.ceil(s / cell)) + 3, 4) for s in shape]
        g = r.random(n).astype(np.float32) * 2 - 1
        z = (
            zoom(g, [cell_ for cell_ in [cell] * 3], order=2)[tuple(slice(0, s) for s in shape)]
            if cell > 1.5
            else r.random(shape).astype(np.float32) * 2 - 1
        )
        if z.shape != tuple(shape):
            z = np.pad(z, [(0, s - k) for s, k in zip(shape, z.shape)], mode="edge")
        out += a * ((np.abs(z) * 2.6 - 0.75) if billow else z)
        tot += a
        a *= gain
        cell /= 2
    return out / tot


def puffs(balls, lo, hi, step, rough=0.55, edge=0.35, seed=1, cell=0.32, octaves=4):
    "union of soft balls (x,y,z,r,density) with a billowing edge -> grid"
    n = [int(round((b - a) / step)) for a, b in zip(lo, hi)]
    X = np.meshgrid(*[np.linspace(a, b, k, dtype=np.float32) for a, b, k in zip(lo, hi, n)], indexing="ij")
    D = np.zeros(n, np.float32)
    w = fbm(n, cell / step, octaves, seed)
    for x, y, z, r, d in balls:
        q = np.sqrt((X[0] - x) ** 2 + (X[1] - y) ** 2 + (X[2] - z) ** 2) / r
        D = np.maximum(D, d * np.clip((1 - q + rough * (w - 0.15)) / edge, 0, 1))
    return D * np.clip(X[2] / 0.03, 0, 1)


def render(name):
    s = bpy.context.scene
    s.render.filepath = S + "out/" + name
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(name, "%.0f s" % (time.time() - t), flush=True)


def wall(at, w, h, stops, radius):
    "a glowing backdrop: colours from the middle outwards, seen by the camera and mirrored in the ground"
    m = bpy.data.materials.new("wall")
    t, N, L = nodes(m)
    N.clear()
    c = N.new("ShaderNodeTexCoord")
    v = N.new("ShaderNodeVectorMath")
    v.operation = "LENGTH"
    L.new(c.outputs["Object"], v.inputs[0])
    q = N.new("ShaderNodeMapRange")
    q.inputs[1].default_value = 0
    q.inputs[2].default_value = radius
    L.new(v.outputs["Value"], q.inputs[0])
    r = N.new("ShaderNodeValToRGB")
    L.new(q.outputs[0], r.inputs[0])
    e = r.color_ramp.elements
    r.color_ramp.interpolation = "EASE"
    e[0].position, e[0].color = stops[0][0], (*lin(stops[0][1]), 1)
    e[1].position, e[1].color = stops[-1][0], (*lin(stops[-1][1]), 1)
    for pos, h_ in stops[1:-1]:
        k = e.new(pos)
        k.color = (*lin(h_), 1)
    b = N.new("ShaderNodeEmission")
    L.new(r.outputs[0], b.inputs[0])
    o = N.new("ShaderNodeOutputMaterial")
    L.new(b.outputs[0], o.inputs[0])
    bpy.ops.mesh.primitive_plane_add(size=1, location=at, rotation=(math.pi / 2, 0, 0))
    p = bpy.context.object
    p.data.transform(Matrix.Diagonal((w, h, 1, 1)))
    p.data.materials.append(m)
    return p


def lamps(root, power, r=0.055, y=-1.86, z=0.565, xs=(0.48, 0.62)):
    "burning headlights behind the lamp glasses"
    m = mat("beam", (0, 0, 0), emit=(1, 0.93, 0.84), power=power)
    for sx in (1, -1):
        for x in xs:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=r, location=(sx * x, y, z))
            o = bpy.context.object
            o.scale = (1, 0.5, 1)
            o.data.materials.append(m)
            o.parent = root
