"""Independent check of what the game leaves out (occlusion culling, sight.py): cameras as the game has them, at places and
angles its lists were not made with. For every pixel of a small picture: is the surface that the complete town shows there
drawn by the game as well?

    dotnet run -c Release --project ../../unity/CoreTests -- --town --lists=work/lists.bin   # what the game draws where
    sight_check.py work/town.bytes work/lists.bin work/tex/leaf.png [cameras per 64 m] [seed]

The town is work/town.bytes as build.py leaves it, with everything in it. On 28 Dec 2026: 2,880 cameras, 0.0015 % of the
pixels missing, 0.07 % at the worst. The worst cameras are drawn into work/sight_check.png, missing places in red.
"""
import multiprocessing, os, sys, time
TOWN, LISTS, LEAF_PICTURE = sys.argv[1:4]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 8; SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 77
import numpy as np
from PIL import Image
from embreex import rtcore_scene
from embreex.mesh_construction import TriangleMesh
from read import Town, TREES
from scipy.spatial import cKDTree
from rays import Rays, LEAF
from export import STEP, UV
t0 = time.time(); H = 144; WD = round(H * 440 / 956)
town = Town(TOWN); lap = town.lap; n = town.length
im = np.asarray(Image.open(LEAF_PICTURE).convert('RGBA'))[..., 3] > 127
s = town.solid; m = s.material == LEAF; corners = lambda t: (s.pos[t] * STEP).astype(np.float32)
leaves, uv, owner, wood, wown = [corners(s.tri[m])], [s.uv[s.tri[m]] / UV['leaf']], [np.full(m.sum(), -1)], [], []
for k in range(len(town.trees)):
    shape = int(town.trees[k]['model']) % (TREES // 2) + TREES // 2
    for (name, p), (_, _, mesh) in zip(town.plant(k, shape), town.shapes[shape]):
        if name == 'leaf': leaves.append(p.astype(np.float32)); uv.append(mesh.uv[mesh.tri] / UV['leaf']); owner.append(np.full(len(p), k))
        else: wood.append(p.astype(np.float32)); wown.append(np.full(len(p), k))
owner = np.concatenate(owner); solid = np.concatenate([corners(s.tri[~m])] + wood); wown = np.concatenate([np.full((~m).sum(), -1)] + wown)
A = Rays(solid, np.concatenate(leaves), np.concatenate(uv), im)
g = np.cross(solid[:, 1] - solid[:, 0], solid[:, 2] - solid[:, 0]).astype(np.float32)

# what the game draws, as its own code reads it (CoreTests --town --lists=)
d = np.memmap(LISTS, '<i4', 'r'); at = 0; blocks = []; C = int(np.ceil(n / 64))
while d[at] >= 0:
    kind, c, total = d[at:at + 3]; at += 3; pos = np.asarray(d[at:at + 3 * c]).reshape(c, 3) * (1 / 200); at += 3 * c
    runs = np.asarray(d[at:at + 3 * C]).reshape(C, 3); at += 3 * C; blocks.append((kind, pos.astype(np.float32), runs, np.asarray(d[at:at + total]))); at += total
b = open(LISTS, 'rb').read()[at * 4 + 4:]; k, = np.frombuffer(b, '<i4', 1); trees = np.frombuffer(b, '<f4', 4 * k, 4).reshape(k, 4); o = 4 + 16 * k; listed = np.zeros((2, k, C), bool)
for _ in range(2):
    things, runs = np.frombuffer(b, '<i4', 2, o); o += 8; count = np.frombuffer(b, 'u1', things, o); o += things
    first, length, ahead = [np.frombuffer(b, 'u1', runs, o + i * runs) for i in range(3)]; o += 3 * runs
    who = np.repeat(np.arange(things), count)
    for w, a, l, h in zip(who, first, length, ahead): listed[1, w, a:a + l] = True; listed[0, w, a:a + h] = True
assert o == len(b)
q, i = cKDTree(trees[:, :2]).query(np.stack([town.trees['x'], town.trees['y']], 1)); game = np.where(q < 0.02, i, -1); assert len(np.unique(game[game >= 0])) == len(trees) == (game >= 0).sum(), ((game >= 0).sum(), len(trees), np.sort(q)[len(trees) - 3:len(trees) + 3])
print('%.0f s: %d trees, %d of them in the game; %d solid triangles, %d leaves' % (time.time() - t0, len(game), (game >= 0).sum(), len(solid), len(owner)), flush=True)

def scene(c, every):
    tri = [p[i[r[c, 0]:r[c, 0] + r[c, 1 if every else 2]].reshape(-1, 3)] for _, p, r, i in blocks]
    q = rtcore_scene.EmbreeScene(); TriangleMesh(q, np.concatenate(tri)); return q

def work(c):
    rng = np.random.default_rng(SEED * 1000 + c); out = []; B = {}
    for j in range(N):
        while True:
            m0 = (c * 64 + rng.random() * 64) % n; i = int(m0); h = lap['heading'][i]; half = lap['half'][i]; side = rng.uniform(-1, 1) * (half - 1)
            travel = h + np.radians(np.clip(rng.normal(0, 13), -40, 40) if j % 4 else rng.uniform(-100, 100)); k = [0.8, 1, 1.3][j % 3]; D = 8.34 * k; car = np.array([lap['x'][i] - np.sin(h) * side, lap['y'][i] + np.cos(h) * side, lap['z'][i]], float)
            eye = car + [-np.cos(travel) * D, -np.sin(travel) * D, 3.84 * k + rng.uniform(-0.3, 0.3)]
            q = np.arange(i - 40, i + 40) % n; near = q[np.argmin(np.hypot(lap['x'][q] - eye[0], lap['y'][q] - eye[1]))]; hh = lap['heading'][near]
            aside = -(eye[0] - lap['x'][near]) * np.sin(hh) + (eye[1] - lap['y'][near]) * np.cos(hh)
            if abs(aside) < 5.5: break
        yaw = travel + np.radians(rng.normal(0, 4)); pitch = np.radians(-20.15 + rng.normal(0, 1.5)); fov = np.radians(rng.uniform(63.2, 86)); wide = np.arctan(np.tan(fov / 2) * 440 / 956)
        every = np.degrees(abs((yaw - hh + np.pi) % (2 * np.pi) - np.pi) + wide) > 67; chapter = near // 64
        f = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]); r = np.array([np.sin(yaw), -np.cos(yaw), 0]); u = np.cross(r, f)
        x, y = np.meshgrid((np.arange(WD) + 0.5) / WD * 2 - 1, 1 - (np.arange(H) + 0.5) / H * 2); y0 = np.tan(fov / 2)
        way = f + r * (x.ravel() * y0 * 440 / 956)[:, None] + u * (y.ravel() * y0)[:, None]; way = (way / np.linalg.norm(way, axis=1, keepdims=True)).astype(np.float32); start = np.tile(eye.astype(np.float32), (len(way), 1))
        # the first surface that shows its front
        what = np.full(len(way), -1); far = np.full(len(way), 700.0, np.float32); live = np.arange(len(way)); gone = np.zeros(len(way), np.float32)
        for _ in range(12):
            if not len(live): break
            w, t = A.first(start[live] + way[live] * gone[live, None], way[live], 700.0)
            back = (w >= 0) & ((g[np.maximum(w, 0)] * way[live]).sum(1) > 0) & (wown[np.maximum(w, 0)] < 0)
            done = ~back; what[live[done]] = w[done]; far[live[done]] = np.where(w[done] == -1, 700.0, gone[live[done]] + t[done]); gone[live[back]] += t[back] + 2e-3; live = live[back]
        tree = np.full(len(way), -1); q = what >= 0; tree[q] = wown[what[q]]; q = what <= -2; tree[q] = owner[-2 - what[q]]
        ok = what == -1; q = tree >= 0; ok[q] = (game[tree[q]] >= 0) & listed[int(every), np.maximum(game[tree[q]], 0), chapter]
        q = np.flatnonzero((what != -1) & (tree < 0))
        if (chapter, every) not in B: B[chapter, every] = scene(chapter, every)
        room = 0.03 + far[q] * 2e-4; e = B[chapter, every].run((start[q] + way[q] * (far[q] - room)[:, None]).astype(np.float32), way[q], (2 * room).astype(np.float32), output=1); ok[q] = e['primID'] >= 0
        bad = ~ok; near_ = bad & (far < 150)
        out.append((c, j, every, bad.mean() * 100, near_.mean() * 100, (bad & (tree >= 0)).mean() * 100, np.median(far[bad]) if bad.any() else 0, eye, yaw, pitch, fov, chapter, what.astype(np.int32), far, bad))
    return out

if __name__ == '__main__':
    with multiprocessing.get_context('fork').Pool(4) as pool: rows = sum(pool.map(work, range(C), chunksize=1), [])
    bad = np.array([r[3] for r in rows]); near = np.array([r[4] for r in rows]); every = np.array([r[2] for r in rows]); tr = np.array([r[5] for r in rows])
    print('%.0f s: %d cameras (%d of them with the complete lists), %d pixels each' % (time.time() - t0, len(rows), every.sum(), H * WD))
    for name, k in (('ahead', ~every), ('all', every)):
        if k.any(): print('  list "%s": missing %.4f %% of all pixels (nearer than 150 m: %.4f %%, trees %.4f %%); per camera 95/99/100 %%: %s' % (name, bad[k].mean(), near[k].mean(), tr[k].mean(), np.percentile(bad[k], [95, 99, 100]).round(3)))
    worst = np.argsort(-bad)[:12]
    for i in worst: r = rows[i]; print('  metre %d camera %d %s: %.2f %% missing, %.2f %% nearer than 150 m, %.2f %% trees, at %.0f m (median)' % (r[0] * 64, r[1], 'all' if r[2] else 'ahead', r[3], r[4], r[5], r[6]))
    tiles = []
    for i in worst[:8]:
        r = rows[i]; far, b, w = r[13], r[14], r[12]; c = np.stack([np.clip(230 - far * 1.2, 40, 230)] * 3, 1); c[w == -1] = (120, 160, 220); c[w <= -2] = c[w <= -2] * (.5, 1, .5); c[b] = (255, 0, 0); tiles.append(c.reshape(H, WD, 3).astype(np.uint8))
    Image.fromarray(np.concatenate(tiles, 1)).resize((WD * 8 * 2, H * 2), 0).save(os.path.join(os.path.dirname(TOWN), 'sight_check.png'))
