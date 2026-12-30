// Simplifies the pieces of the ring's ground for the distance: coarse.mjs <in> <out>, called by coarse.py, which says what is in both.
import { readFileSync, writeFileSync } from 'node:fs';
import { MeshoptSimplifier as Simplifier } from 'meshoptimizer';

const [from, to] = process.argv.slice(2);
await Simplifier.ready;
const raw = readFileSync(from), [pieces, corners, indices, numbers] = new Int32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + 16));
let at = raw.byteOffset + 16;
const take = (Type, n) => { const size = n * Type.BYTES_PER_ELEMENT, a = new Type(raw.buffer.slice(at, at + size)); at += size; return a; };
const [error] = take(Float32Array, 1), firstCorner = take(Int32Array, pieces + 1), firstIndex = take(Int32Array, pieces + 1);
const place = take(Float32Array, corners * 3), more = take(Float32Array, corners * numbers), index = take(Uint32Array, indices), fixed = take(Uint8Array, corners);
const out = [], counts = new Int32Array(pieces);
for (let p = 0; p < pieces; p++) {
  const a = firstCorner[p], b = firstCorner[p + 1], own = index.slice(firstIndex[p], firstIndex[p + 1]);
  if (!own.length) continue;
  const xyz = place.slice(a * 3, b * 3), weights = Array(numbers).fill(1 / Simplifier.getScale(xyz, 3)); // so that they count in metres, too
  const [less] = Simplifier.simplifyWithAttributes(own, xyz, 3, more.slice(a * numbers, b * numbers), numbers, weights, fixed.slice(a, b), 0, error, ['ErrorAbsolute', 'Prune']);
  counts[p] = less.length;
  out.push(less);
}
writeFileSync(to, Buffer.concat([Buffer.from(counts.buffer), ...out.map(o => Buffer.from(o.buffer, o.byteOffset, o.byteLength))]));
