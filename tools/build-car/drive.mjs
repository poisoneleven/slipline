// Makes the version of a car that the game shows while driving, from the finished model that stands in the garage:
//   node drive.mjs <model.glb> <out.bytes>
//
//  - What nobody can see from outside, above the ground, is left out: the car is looked at from several hundred places all
//    around, near and far, with the wheels turned and steered differently each time.
//  - The rest is simplified (meshoptimizer) as long as neither the shape nor what it mirrors changes visibly: the error is a
//    distance on the surface; what turns the surface or shifts its picture counts as such a distance, too. What the camera
//    that follows the car never sees (the nose, unless the car spins) may be a little rougher, and so may the cabin, which
//    is seen only through dark glass.
//  - Everything that moves is in one mesh; a number at every corner says which part of the car it belongs to, and the shader
//    turns the parts (Shaders/Car.hlsl). So the whole car takes one draw call for each of its materials.
//  - One more mesh, simpler still and all in one piece, is only there to cast the shadow.
//  - One is what the wet road mirrors: the car as it looks from below the road, for a smaller picture.
//  - And one is the ghost, the see-through car of a recorded run: only the outermost skin, windows and lamp covers included,
//    as it is all drawn like glass. It has neither materials nor pictures.
//
// The file (little endian, read by Core/Cars/DriveFile.cs, same axes as Unity: x right, y up, z ahead):
//   "CAR3", int: check sum of the model (FNV-1a), float: metres that a coordinate of 1 stands for, 4 x 3 floats: middle of the
//   wheels (front left, front right, rear left, rear right), then four times (seen, shadow, mirrored, ghost): int corners, int
//   indices, int pieces; for every piece: int material (MATERIALS), int first index, int indices; the corners (16 bytes: x, y, z
//   and part as signed 16-bit shares, direction as two of them, folded out from an octahedron, picture coordinates as two
//   unsigned ones); the indices (16 bit, padded to 4 bytes).
//   Parts: 0 body, 1-4 what steers with the wheels, 5-8 the wheels.
import fs from 'node:fs';
import { MeshoptSimplifier as Simplifier, MeshoptEncoder as Encoder } from 'meshoptimizer';

const MATERIALS = ['Paint', 'Parts', 'TailLight', 'Plate', 'Tire', 'Glass', 'LampGlass'];
const CLEAR = new Set(['Glass', 'LampGlass']);
const NO_SHADOW = new Set(['Plate', 'LampGlass']);
const WHEELS = ['WheelFL', 'WheelFR', 'WheelRL', 'WheelRR'];
const [, , input, output] = process.argv;
// How far (m) the simpler surface may be from the real one where it is seen only through glass, from elsewhere, and from
// behind the car. 1 mm is less than half a pixel on a phone, seen from where the camera is.
const ERRORS = [0.005, 0.003, 0.0012], GLOSSY = [0.005, 0.002, 0.0008], SHADOW = 0.012, MIRRORED = 0.013, GHOST = 0.01;
// How many metres on the surface the direction of a surface (1 = 57 degrees) and its picture (1 = the whole picture) count.
// Paint and glass mirror the town: turned by a degree, they show something else.
const TURN = { Paint: 0.4, Glass: 0.4 }, PICTURE = { Paint: 2.4, Parts: 0.004, TailLight: 0.25, Plate: 0.3, Tire: 0.1 };
await Promise.all([Simplifier.ready, Encoder.ready]);

// ---------------------------------------------------------------------------------------------- the model

function read(path) {
  const d = fs.readFileSync(path), n = d.readUInt32LE(12), j = JSON.parse(d.toString('utf8', 20, 20 + n)), b = d.subarray(28 + n);
  const get = (i, Type, size) => {
    const a = j.accessors[i], v = j.bufferViews[a.bufferView], at = b.byteOffset + (v.byteOffset ?? 0) + (a.byteOffset ?? 0);
    return new Type(b.buffer.slice(at, at + a.count * size * Type.BYTES_PER_ELEMENT));
  };
  const pieces = [], pivots = new Float32Array(12);
  const add = (node, part) => {
    for (const p of j.meshes[node.mesh].primitives) {
      const at = get(p.attributes.POSITION, Float32Array, 3), normal = get(p.attributes.NORMAL, Float32Array, 3);
      const uv = p.attributes.TEXCOORD_0 === undefined ? new Float32Array(at.length / 3 * 2) : get(p.attributes.TEXCOORD_0, Float32Array, 2);
      // pictures repeat themselves: -1 to 0 shows the same as 0 to 1, but the file only knows the latter
      for (const k of [0, 1]) {
        let least = Infinity; for (let i = k; i < uv.length; i += 2) least = Math.min(least, uv[i]);
        for (let i = k; i < uv.length; i += 2) uv[i] -= Math.floor(least);
      }
      if (uv.some(v => v < 0 || v > 1)) throw new Error('a place outside of the picture: ' + j.materials[p.material].name);
      const index = Uint32Array.from(get(p.indices, j.accessors[p.indices].componentType === 5125 ? Uint32Array : Uint16Array, 1));
      // glTF's x points to the left, Unity's to the right
      for (let i = 0; i < at.length; i += 3) { at[i] = -at[i]; normal[i] = -normal[i]; }
      for (let i = 0; i < index.length; i += 3) [index[i + 1], index[i + 2]] = [index[i + 2], index[i + 1]];
      pieces.push({ part, material: j.materials[p.material].name, at, normal, uv, index });
    }
  };
  for (const node of j.nodes) {
    if (node.name === 'Body') add(node, 0);
    const w = WHEELS.indexOf(node.name);
    if (w < 0) continue;
    pivots.set([-node.translation[0], node.translation[1], node.translation[2]], w * 3);
    for (const c of node.children) add(j.nodes[c], j.nodes[c].name === 'Spin' ? 5 + w : 1 + w);
  }
  for (const p of pieces) if (!MATERIALS.includes(p.material)) throw new Error('unknown material ' + p.material);
  return { pieces, pivots, rough: j.asset.extras?.rough ?? {} };
}

/** Corners of a piece in the car, with the wheels steered and turned (degrees). */
function posed(p, pivots, steer, turn) {
  if (p.part === 0) return p.at;
  const w = (p.part - 1) % 4, a = (w < 2 ? steer : 0) * Math.PI / 180, r = p.part > 4 ? turn * Math.PI / 180 : 0;
  const ca = Math.cos(a), sa = Math.sin(a), cr = Math.cos(r), sr = Math.sin(r), out = new Float32Array(p.at.length);
  for (let i = 0; i < out.length; i += 3) {
    const x = p.at[i], y = p.at[i + 1] * cr - p.at[i + 2] * sr, z = p.at[i + 1] * sr + p.at[i + 2] * cr;
    out[i] = pivots[w * 3] + x * ca + z * sa; out[i + 1] = pivots[w * 3 + 1] + y; out[i + 2] = pivots[w * 3 + 2] - x * sa + z * ca;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------- what can be seen

const SIZE = 1300; // of the pictures

/** Depth picture of the triangles that face the eye; larger = nearer. */
function draw(picture, px, py, near, index) {
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t], b = index[t + 1], c = index[t + 2];
    const x0 = px[a], y0 = py[a], x1 = px[b], y1 = py[b], x2 = px[c], y2 = py[c];
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (!(area < 0)) continue;
    const left = Math.max(0, Math.ceil(Math.min(x0, x1, x2))), right = Math.min(SIZE - 1, Math.floor(Math.max(x0, x1, x2)));
    const low = Math.max(0, Math.ceil(Math.min(y0, y1, y2))), high = Math.min(SIZE - 1, Math.floor(Math.max(y0, y1, y2)));
    for (let y = low; y <= high; y++)
      for (let x = left; x <= right; x++) {
        const v = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / area, w = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / area;
        if (v < 0 || w < 0 || v + w > 1) continue;
        const d = near[a] + (near[b] - near[a]) * v + (near[c] - near[a]) * w, i = y * SIZE + x;
        if (d > picture[i]) picture[i] = d;
      }
  }
}

/** Marks the triangles that are seen: 1 through glass, otherwise "direct" (2, or 3 from where the camera follows the car). */
function look(p, px, py, near, solid, all, focal, direct) {
  const { index, seen } = p;
  for (let t = 0; t < index.length; t += 3) {
    if (seen[t / 3] >= direct) continue;
    const a = index[t], b = index[t + 1], c = index[t + 2];
    const area = (px[b] - px[a]) * (py[c] - py[a]) - (px[c] - px[a]) * (py[b] - py[a]);
    if (!(area < 0)) continue;
    // how much nearer or farther the surface gets from pixel to pixel
    const dx = ((near[b] - near[a]) * (py[c] - py[a]) - (near[c] - near[a]) * (py[b] - py[a])) / area;
    const dy = ((px[b] - px[a]) * (near[c] - near[a]) - (px[c] - px[a]) * (near[b] - near[a])) / area;
    const slope = Math.min(Math.abs(dx) + Math.abs(dy), 40 * near[a] / focal);
    for (let k = 0; k < 7; k++) {
      const u = k === 0 ? 1 / 3 : k < 4 ? (k === 1 ? 0.8 : 0.1) : (k === 4 ? 0.02 : 0.49), v = k === 0 ? 1 / 3 : k < 4 ? (k === 2 ? 0.8 : 0.1) : (k === 5 ? 0.02 : 0.49), w = 1 - u - v;
      const x = Math.round(px[a] * u + px[b] * v + px[c] * w), y = Math.round(py[a] * u + py[b] * v + py[c] * w);
      if (x < 0 || y < 0 || x >= SIZE || y >= SIZE) continue;
      const d = near[a] * u + near[b] * v + near[c] * w, i = y * SIZE + x, room = slope + d * d * 0.004;
      if (d + room >= all[i]) { seen[t / 3] = direct; break; }
      if (seen[t / 3] === 0 && d + room >= solid[i]) seen[t / 3] = 1;
    }
  }
}

function watch({ pieces, pivots }, distances, heights) {
  for (const p of pieces) p.seen = new Uint8Array(p.index.length / 3);
  const solid = new Float32Array(SIZE * SIZE), all = new Float32Array(SIZE * SIZE);
  let k = 0;
  for (const distance of distances)
    for (const up of heights)
      for (let round = 0; round < 24; round++, k++) {
        const e = up * Math.PI / 180, a = (round + (k % 3) / 3) * Math.PI / 12, d = distance;
        const eye = [Math.cos(e) * Math.sin(a) * d, Math.sin(e) * d + 0.5, Math.cos(e) * Math.cos(a) * d];
        const f = [-Math.cos(e) * Math.sin(a), -Math.sin(e), -Math.cos(e) * Math.cos(a)], r = [-Math.cos(a), 0, Math.sin(a)];
        const u = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];
        const focal = SIZE / 2 / Math.tan(Math.asin(Math.min(2.75 / d, 0.8)));
        solid.fill(0);
        for (const p of pieces) {
          const at = posed(p, pivots, [-28, -12, 0, 12, 28][k % 5], k * 37), n = at.length / 3;
          p.px = new Float32Array(n); p.py = new Float32Array(n); p.near = new Float32Array(n);
          for (let i = 0; i < n; i++) {
            const x = at[i * 3] - eye[0], y = at[i * 3 + 1] - eye[1], z = at[i * 3 + 2] - eye[2], w = 1 / (x * f[0] + y * f[1] + z * f[2]);
            p.px[i] = SIZE / 2 + (x * r[0] + z * r[2]) * w * focal;
            p.py[i] = SIZE / 2 + (x * u[0] + y * u[1] + z * u[2]) * w * focal;
            p.near[i] = w;
          }
          if (!CLEAR.has(p.material)) draw(solid, p.px, p.py, p.near, p.index);
        }
        all.set(solid);
        for (const p of pieces) if (CLEAR.has(p.material)) draw(all, p.px, p.py, p.near, p.index);
        const behind = up > 5 && up < 45 && Math.cos(a) < -0.1; // sin and cos of a are to the right of and ahead of the car
        for (const p of pieces) look(p, p.px, p.py, p.near, solid, all, focal, behind ? 3 : 2);
      }
  return k;
}

// ---------------------------------------------------------------------------------------------- simpler

/** Simplifies a list of triangles. Only the corners it uses may be handed over: others at the same place would count as seams. */
function simpler(list, at, error, flags, attributes, weights, lock) {
  const old = [...new Set(list)], number = new Map(old.map((v, i) => [v, i])), own = Uint32Array.from(list, v => number.get(v));
  const pick = (from, size) => { const to = new Float32Array(old.length * size); old.forEach((v, i) => { for (let k = 0; k < size; k++) to[i * size + k] = from[v * size + k]; }); return to; };
  const [index] = attributes ? Simplifier.simplifyWithAttributes(own, pick(at, 3), 3, pick(attributes, weights.length), weights.length, weights, Uint8Array.from(old, v => lock[v]), 0, error, flags)
    : Simplifier.simplify(own, pick(at, 3), 3, 0, error, flags);
  return index.map(v => old[v]);
}

/** Corners at the same place get the same number. */
function places(at) {
  const at32 = Float32Array.from(at, v => Math.round(v * 2e5) / 2e5);
  return Simplifier.generatePositionRemap(at32, 3);
}

/**
 * @param error How far the surface may move; if none is given, as far as fits to where each place is seen from.
 * @param turn How many metres the direction of the surface counts.
 * @param rough How many times further some materials may move; the plain ones by their place in the table, which is 32 wide.
 */
function simplify(p, error, turn = error ? 0.03 : TURN[p.material] ?? 0.02, rough = {}) {
  // what is seen from different places is simplified on its own; and so are the colours of the small parts, which come from
  // a table: halfway between two of its numbers there is another colour
  const groups = new Map();
  for (let t = 0; t < p.seen.length; t++) {
    if (!p.seen[t]) continue;
    const own = p.index.subarray(t * 3, t * 3 + 3), colour = p.material === 'Parts' ? p.uv[own[0] * 2] : 0, key = p.seen[t] + ' ' + colour;
    if (p.material === 'Parts' && own.some(v => p.uv[v * 2] !== colour)) throw new Error('a triangle of two colours');
    const more = rough[p.material === 'Parts' ? Math.floor(colour * 32) : p.material] ?? 1;
    if (!groups.has(key)) groups.set(key, { error: error ?? (p.material in TURN ? GLOSSY : ERRORS)[p.seen[t] - 1] * more, list: [] });
    groups.get(key).list.push(...own);
  }
  const n = p.at.length / 3, attributes = new Float32Array(n * 5);
  for (let i = 0; i < n; i++) attributes.set([p.normal[i * 3], p.normal[i * 3 + 1], p.normal[i * 3 + 2], p.uv[i * 2], p.uv[i * 2 + 1]], i * 5);
  const picture = PICTURE[p.material] ?? 0, weights = [turn, turn, turn, picture, picture];
  // where two of these meet, nothing moves
  const same = places(p.at), of = new Int32Array(n).fill(-1), lock = new Uint8Array(n);
  [...groups.values()].forEach(({ list }, k) => list.forEach(i => { of[same[i]] = of[same[i]] === -1 || of[same[i]] === k ? k : -2; }));
  for (let i = 0; i < n; i++) lock[i] = of[same[i]] === -2 ? 1 : 0;
  const out = [];
  for (const { list, error } of groups.values())
    for (const i of simpler(list, p.at, error, ['ErrorAbsolute', 'Prune', 'Permissive'], attributes, weights, lock)) out.push(i);
  return Uint32Array.from(out);
}

/** Everything that casts a shadow, melted into shells (the body, each wheel): only what the sun can see of it matters. */
function shadow({ pieces, pivots }) {
  const shells = [];
  for (const part of [0, 5, 6, 7, 8]) { // the brakes are inside the wheels
    const at = [], index = [];
    for (const p of pieces) {
      if (p.part !== part || NO_SHADOW.has(p.material)) continue;
      const from = at.length / 3;
      for (const v of p.at) at.push(v);
      for (let t = 0; t < p.seen.length; t++) if (p.seen[t] >= 2) for (let c = 0; c < 3; c++) index.push(from + p.index[t * 3 + c]);
    }
    // gaps between panels close; thin sheets come out with two sides, of which only the outer one is seen
    const shell = Simplifier.remesh(Uint32Array.from(index), Float32Array.from(at), 3, part ? 48 : 255, ['Solve']);
    for (let i = 0; i < shell.length; i++) shell[i] = Math.round(shell[i] * 1e4) / 1e4; // so that neighbours have the same corners
    shells.push({ part, material: 'Paint', at: shell, normal: new Float32Array(shell.length), uv: new Float32Array(shell.length / 3 * 2), index: Simplifier.generatePositionRemap(shell, 3) });
  }
  watch({ pieces: shells, pivots }, [12], [10, 25, 38, 52]);
  for (const s of shells) {
    const seen = s.index.filter((_, i) => s.seen[Math.floor(i / 3)] > 0);
    s.index = simpler(seen, s.at, SHADOW, ['ErrorAbsolute', 'Prune']);
    if (process.env.SAY) console.log('   shell', s.part, s.at.length / 9, '-> outside', seen.length / 3, '->', s.index.length / 3);
    face(s);
  }
  return shells;
}

/** Works out which way the corners of a shell face. Where the two sides of a sheet meet, each side gets its own corners. */
function face(s) {
  const facing = [], sum = new Float32Array(s.at.length), agree = new Float32Array(s.at.length), against = new Float32Array(s.at.length);
  const dot = (g, of, v) => g[0] * of[v] + g[1] * of[v + 1] + g[2] * of[v + 2], corners = f => s.index.forEach((v, i) => f(v * 3, facing[Math.floor(i / 3)], i));
  for (let i = 0; i < s.index.length; i += 3) {
    const [a, b, c] = [s.index[i] * 3, s.index[i + 1] * 3, s.index[i + 2] * 3], e = [0, 1, 2].map(k => s.at[b + k] - s.at[a + k]), f = [0, 1, 2].map(k => s.at[c + k] - s.at[a + k]);
    facing.push([e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]]);
  }
  corners((v, g) => { for (let k = 0; k < 3; k++) sum[v + k] += g[k]; });
  const side = s.index.map(() => 0);
  corners((v, g, i) => { const to = dot(g, sum, v) >= 0 ? agree : against; side[i] = to === agree ? 0 : 1; for (let k = 0; k < 3; k++) to[v + k] += g[k]; });
  const n = s.at.length / 3, twice = of => { const t = new Float32Array(of.length * 2); t.set(of); t.set(of, of.length); return t; };
  s.at = twice(s.at); s.uv = twice(s.uv); s.normal = new Float32Array(s.at.length); s.normal.set(agree); s.normal.set(against, n * 3);
  s.index = s.index.map((v, i) => v + side[i] * n);
}

// ---------------------------------------------------------------------------------------------- the file

const share = v => Math.max(-32767, Math.min(32767, Math.round(v * 32767)));

function pack(pieces, metres) {
  const corners = new Map(), at = [], index = [], draws = [];
  for (const [m, name] of MATERIALS.entries()) {
    const start = index.length;
    for (const p of pieces) {
      if (p.material !== name) continue;
      for (let t = 0; t < p.index.length; t += 3) {
        const own = [];
        for (let c = 0; c < 3; c++) {
          const i = p.index[t + c], [x, y, z] = p.normal.subarray(i * 3, i * 3 + 3), l = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
          let u = x / l, v = z / l;
          if (y < 0) [u, v] = [(1 - Math.abs(v)) * (u < 0 ? -1 : 1), (1 - Math.abs(u)) * (v < 0 ? -1 : 1)];
          const k = [share(p.at[i * 3] / metres), share(p.at[i * 3 + 1] / metres), share(p.at[i * 3 + 2] / metres), p.part, share(u), share(v),
            Math.round(Math.max(0, Math.min(1, p.uv[i * 2])) * 65535), Math.round(Math.max(0, Math.min(1, 1 - p.uv[i * 2 + 1])) * 65535)];
          const key = k.join();
          if (!corners.has(key)) { corners.set(key, corners.size); at.push(k); }
          own.push(corners.get(key));
        }
        const same = (a, b) => at[a][0] === at[b][0] && at[a][1] === at[b][1] && at[a][2] === at[b][2];
        if (!same(own[0], own[1]) && !same(own[1], own[2]) && !same(own[2], own[0])) index.push(...own);
      }
    }
    if (index.length > start) draws.push([m, start, index.length - start]);
  }
  if (at.length > 65535) throw new Error('too many corners for 16-bit indices: ' + at.length);
  // triangles in an order in which the graphics chip meets known corners again soon, material by material
  const ordered = Uint32Array.from(index);
  for (const [, start, count] of draws) {
    const own = ordered.slice(start, start + count), list = [...new Set(own)], back = new Map(list.map((v, i) => [v, i]));
    const [remap, unique] = Encoder.reorderMesh(Uint32Array.from(own, v => back.get(v)), true, false), inverse = new Uint32Array(unique);
    remap.forEach((to, from) => { if (to < unique) inverse[to] = from; });
    // reorderMesh changes the list in place, but only its own copy: redo it on ours
    const mine = Uint32Array.from(own, v => back.get(v));
    Encoder.reorderMesh(mine, true, false);
    mine.forEach((v, i) => { ordered[start + i] = list[inverse[v]]; });
  }
  const place = new Map(), corner = [];
  for (const v of ordered) if (!place.has(v)) { place.set(v, corner.length); corner.push(at[v]); }
  const head = Buffer.alloc(12 + draws.length * 12), body = Buffer.alloc(corner.length * 16), list = Buffer.alloc(Math.ceil(ordered.length / 2) * 4);
  head.writeInt32LE(corner.length, 0); head.writeInt32LE(ordered.length, 4); head.writeInt32LE(draws.length, 8);
  draws.flat().forEach((v, i) => head.writeInt32LE(v, 12 + i * 4));
  corner.forEach((k, i) => k.forEach((v, c) => (c < 6 ? body.writeInt16LE(v, i * 16 + c * 2) : body.writeUInt16LE(v, i * 16 + c * 2))));
  ordered.forEach((v, i) => list.writeUInt16LE(place.get(v), i * 2));
  return { bytes: Buffer.concat([head, body, list]), corners: corner.length, draws };
}

const time = Date.now(), model = read(input), count = p => p.reduce((n, q) => n + q.index.length / 3, 0);
const views = watch(model, [4.6, 7, 12], [1, 9, 17, 26, 38, 55, 78]), seconds = ((Date.now() - time) / 1000).toFixed(1);
const simple = model.pieces.map(p => ({ ...p, index: simplify(p, undefined, undefined, model.rough) })), dark = shadow(model);
const below = { pieces: model.pieces.filter(p => p.material !== 'LampGlass').map(p => ({ ...p })), pivots: model.pivots };
watch(below, [7, 12], [-9, -17, -27, -40]);
for (const p of below.pieces) p.index = simplify(p, MIRRORED);
const ghost = { pieces: model.pieces.map(p => ({ ...p, uv: new Float32Array(p.uv.length) })), pivots: model.pivots };
watch(ghost, [5, 8, 14], [3, 12, 24, 40, 60]);
for (const p of ghost.pieces) { p.seen = p.seen.map(s => (s > 1 ? 2 : 0)); p.index = simplify(p, GHOST, 0.1); p.material = 'Paint'; }
let metres = 0;
for (const p of [...simple, ...dark, ...below.pieces, ...ghost.pieces]) for (const v of p.index) for (let k = 0; k < 3; k++) metres = Math.max(metres, Math.abs(p.at[v * 3 + k]));
const a = pack(simple, metres), b = pack(dark, metres), c = pack(below.pieces, metres), d = pack(ghost.pieces, metres), head = Buffer.alloc(12 + 48);
head.write('CAR3', 0, 'latin1');
head.writeUInt32LE(fs.readFileSync(input).reduce((h, v) => Math.imul(h ^ v, 16777619) >>> 0, 2166136261), 4);
head.writeFloatLE(metres, 8);
model.pivots.forEach((v, i) => head.writeFloatLE(v, 12 + i * 4));
fs.writeFileSync(output, Buffer.concat([head, a.bytes, b.bytes, c.bytes, d.bytes]));
for (const name of MATERIALS) {
  const of = model.pieces.filter(p => p.material === name), to = simple.filter(p => p.material === name);
  const seen = k => String(of.reduce((n, p) => n + p.seen.reduce((m, s) => m + (s === k ? 1 : 0), 0), 0)).padStart(6);
  console.log(`   ${name.padEnd(10)} ${String(count(of)).padStart(6)} triangles, seen from behind ${seen(3)}, from elsewhere ${seen(2)}, through glass ${seen(1)}, never ${seen(0)} -> ${String(count(to)).padStart(6)}`);
}
console.log(`${output.split('/').pop()}: ${count(model.pieces)} -> ${a.draws.reduce((n, d) => n + d[2] / 3, 0)} triangles, ${a.corners} corners, ${a.draws.length} draw calls; shadow ${b.draws.reduce((n, d) => n + d[2] / 3, 0)} triangles, ${b.corners} corners; mirrored ${c.draws.reduce((n, d) => n + d[2] / 3, 0)} triangles, ${c.corners} corners, ${c.draws.length} draw calls; ghost ${d.draws.reduce((n, d) => n + d[2] / 3, 0)} triangles, ${d.corners} corners; `
  + `${Math.round(fs.statSync(output).size / 1024)} KB; ${views} views in ${seconds} s, all ${((Date.now() - time) / 1000).toFixed(1)} s`);
