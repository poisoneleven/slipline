using System;
using System.Text;

namespace Slipline.Core
{
    /// <summary>What a block of the ring's file holds, in the order in which the file numbers them.</summary>
    public enum RingBlock { Lap, Profile, Light, Crowns, Shape, Floor, Woods, Cuts, Grass, Ground, Things, Nets, Paint, Houses, Air, LeafSheet, ThingsSheet, ThingsRelief, TreeSheet, PaintSheet, CarSun, PassingSheet, PassingFar }

    /// <summary>
    /// The Nordschleife, written by tools/build-ring (write.py describes the format): the lap to drive, metre by metre, and
    /// everything beside it. The lap is cut into pieces of <see cref="piece"/> metres, and everything that is drawn is sorted by
    /// them. What is in sight from a piece is one run of pieces, or a few.
    /// </summary>
    public sealed class RingFile : LapFile
    {
        public const int Version = 3;

        const int Looks = TownFile.Kinds + 2;
        /// <summary>
        /// From this number on, a tree's model is a picture of a whole piece of wood; "way" says which of four. Their
        /// colours are those of two kinds of trees.
        /// </summary>
        const int Groups = TownFile.Shapes;
        static readonly byte[] Like = { 4, 3 };

        public struct Block
        {
            public RingBlock kind;
            public int at, packed, size;
            /// <summary>Of pictures: where a part begins, or their size.</summary>
            public int a, b, c;
        }

        /// <summary>As in the town (<see cref="TownFile.Tree"/>). wide: how wide its crown is, 127 = as such a tree is alone.</summary>
        public struct Tree { public float x, y, z, height; public byte way, model, turns, wide, r, g, b, low, high, sky; }

        /// <summary>What is in sight from each piece, as runs of pieces that may go on over the end of the lap.</summary>
        public sealed class Runs
        {
            /// <summary>Per piece the number of its first run, and once more at the end.</summary>
            public int[] from;
            public ushort[] first, length;
        }

        public readonly int piece, pieces;
        public readonly Block[] blocks;
        /// <summary>Who made the map data; has to be shown in the game.</summary>
        public readonly string notes;
        /// <summary>Over how many metres a tree turns into its picture.</summary>
        public readonly float fade;
        /// <summary>The kinds of trees, and two kinds of whole groups of trees.</summary>
        public readonly TownFile.Look[] looks = new TownFile.Look[Looks];
        public readonly Tree[] trees;
        /// <summary>The first tree of each piece, and the end.</summary>
        public readonly int[] firstTree;
        /// <summary>
        /// The ground close to the camera; all other ground, to be drawn in its coarse version; trees and houses; rails and other
        /// things beside the track: what can be ahead of the camera, and all around it.
        /// </summary>
        public readonly Runs closeAhead, closeAll, groundAhead, groundAll, woodsAhead, woodsAll, thingsAhead, thingsAll;

        public RingFile(byte[] file) : base(file)
        {
            if (file.Length < 24 || Encoding.ASCII.GetString(data, 0, 4) != "RING") throw new FormatException("not a ring file");
            at = 4;
            int version = Int();
            if (version != Version) throw new FormatException($"ring file version {version}, expected {Version}");
            length = Int(); piece = Int();
            int nRows = Int(), nBlocks = Int();
            pieces = (length + piece - 1) / piece;
            int text = Int();
            notes = Encoding.UTF8.GetString(data, at, text); at += text;
            lightWidth = (int)Float(); lightHeight = (int)Float();
            margin = Float(); alongTexels = Float(); inner = Float(); innerTexels = Float(); outerTexels = Float();
            fade = Float(); range = Float();
            rows = new float[nRows];
            for (int i = 0; i < nRows; i++) rows[i] = Float();
            blocks = new Block[nBlocks];
            for (int i = 0; i < nBlocks; i++) blocks[i] = new Block { kind = (RingBlock)Int(), packed = Int(), size = Int(), a = Int(), b = Int(), c = Int() };
            for (int i = 0; i < nBlocks; i++) { blocks[i].at = at; at += blocks[i].packed; }

            foreach (var b in blocks)
                switch (b.kind)
                {
                    case RingBlock.Lap: Open(b); ReadLap(); break;
                    case RingBlock.Profile: Open(b); ReadProfile(b.a, b.b / 1000f); break;
                    case RingBlock.CarSun: carSunRows = b.b / (2 * CarSunHalf); break;
                    case RingBlock.Woods: Open(b); trees = ReadTrees(out firstTree); break;
                    case RingBlock.Cuts:
                        Open(b);
                        closeAhead = ReadRuns(); closeAll = ReadRuns(); groundAhead = ReadRuns(); groundAll = ReadRuns(); woodsAhead = ReadRuns(); woodsAll = ReadRuns(); thingsAhead = ReadRuns(); thingsAll = ReadRuns();
                        break;
                }
        }

        void Open(in Block b) => Open(b.at, b.packed, b.size);

        /// <summary>The bytes of a block (valid until the next one is unpacked).</summary>
        public byte[] Bytes(in Block b) { Open(b); return buffer; }

        /// <summary>The first block of a kind; false if there is none.</summary>
        public bool Find(RingBlock kind, out Block found)
        {
            foreach (var b in blocks) if (b.kind == kind) { found = b; return true; }
            found = default;
            return false;
        }

        // ------------------------------------------------------------------------------------
        // Unpacking

        /// <summary>Numbers that change evenly: stored are the differences of their differences.</summary>
        void Even(float[] o, float step)
        {
            int n = o.Length, v = 0, d = 0, b = at + n, c = at + 2 * n;
            for (int i = 0; i < n; i++) { int z = buffer[at + i] | buffer[b + i] << 8 | buffer[c + i] << 16; d += (z >> 1) ^ -(z & 1); v += d; o[i] = v * step; }
            at += 3 * n;
        }

        void ReadLap()
        {
            lap = new TrackSample[length]; height = new float[length];
            var v = new float[length];
            Even(v, 1e-3f); for (int i = 0; i < length; i++) lap[i].x = v[i];
            Even(v, 1e-3f); for (int i = 0; i < length; i++) lap[i].y = v[i];
            Even(height, 1e-3f);
            Even(v, 1e-5f); for (int i = 0; i < length; i++) lap[i].heading = v[i];
            Even(v, 1e-6f); for (int i = 0; i < length; i++) lap[i].k = v[i];
            Even(v, 1e-3f); for (int i = 0; i < length; i++) lap[i].half = v[i];
            Even(v, 1e-2f); for (int i = 0; i < length; i++) lap[i].hardLeft = v[i];
            Even(v, 1e-2f); for (int i = 0; i < length; i++) lap[i].hardRight = v[i];
            Even(v, 1e-2f); for (int i = 0; i < length; i++) lap[i].roomLeft = v[i];
            Even(v, 1e-2f); for (int i = 0; i < length; i++) lap[i].roomRight = v[i];
            Even(v, 1f); for (int i = 0; i < length; i++) lap[i].openLeft = v[i] > 0.5f;
            Even(v, 1f); for (int i = 0; i < length; i++) lap[i].openRight = v[i] > 0.5f;
            Even(v, 1e-2f); for (int i = 0; i < length; i++) lap[i].sightLeft = v[i];
            Even(v, 1e-2f); for (int i = 0; i < length; i++) lap[i].sightRight = v[i];
        }

        void ReadProfile(int count, float step)
        {
            across = count; acrossStep = step;
            profile = new short[length * across];
            var v = new ushort[length];
            for (int j = 0; j < across; j++) { Shorts(v, length); for (int i = 0; i < length; i++) profile[i * across + j] = (short)v[i]; }
        }

        Runs ReadRuns()
        {
            int n = Int(buffer);
            var count = new byte[pieces]; Bytes(count, pieces);
            var o = new Runs { from = new int[pieces + 1], first = new ushort[n], length = new ushort[n] };
            for (int i = 0; i < pieces; i++) o.from[i + 1] = o.from[i] + count[i];
            if (o.from[pieces] != n) throw new FormatException("damaged list of what is in sight");
            Shorts(o.first, n); Shorts(o.length, n);
            return o;
        }

        Tree[] ReadTrees(out int[] first)
        {
            for (int k = 0; k < Looks; k++, at += 12)
                looks[k] = new TownFile.Look { x = BitConverter.ToUInt16(buffer, at), y = BitConverter.ToUInt16(buffer, at + 2), wide = BitConverter.ToUInt16(buffer, at + 4), r = buffer[at + 6], g = buffer[at + 7], b = buffer[at + 8], leafR = buffer[at + 9], leafG = buffer[at + 10], leafB = buffer[at + 11] };
            int n = Int(buffer);
            var t = new Tree[n];
            var wide = new int[n]; var tall = new ushort[n]; var small = new byte[n];
            Longs(wide, n); for (int i = 0; i < n; i++) t[i].x = wide[i] * Step;
            Longs(wide, n); for (int i = 0; i < n; i++) t[i].y = wide[i] * Step;
            Longs(wide, n); for (int i = 0; i < n; i++) t[i].z = wide[i] * Step;
            Shorts(tall, n); for (int i = 0; i < n; i++) t[i].height = tall[i] * Step;
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].way = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].model = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].turns = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].wide = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].r = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].g = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].b = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].low = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].high = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].sky = small[i];
            var count = new ushort[pieces]; Shorts(count, pieces);
            first = new int[pieces + 1];
            for (int i = 0; i < pieces; i++) first[i + 1] = first[i] + count[i];
            if (first[pieces] != n) throw new FormatException("damaged list of trees");
            return t;
        }

        /// <summary>The shade in the air beside the track, as <see cref="AirFile"/> reads it; null if there is none.</summary>
        public byte[] Beams()
        {
            if (!Find(RingBlock.Air, out var b)) return null;
            Open(b);
            return buffer.AsSpan(0, b.size).ToArray();
        }

        /// <summary>
        /// The grass beside the track, as <see cref="GrassFile"/> reads it; null if there is none. In the file, the bytes of
        /// all squares stand in rows, as differences, because that packs better.
        /// </summary>
        public byte[] Lawns()
        {
            if (!Find(RingBlock.Grass, out var b)) return null;
            Open(b);
            const int wide = GrassFile.Stride;
            int count = BitConverter.ToInt32(buffer, 16), start = b.size - wide * count;
            var o = new byte[b.size];
            Buffer.BlockCopy(buffer, 0, o, 0, start);
            for (int k = 0; k < 6; k += 2) // places: two bytes each
                for (int i = 0, v = 0, low = start + k * count, to = start + k; i < count; i++, to += wide)
                {
                    v += buffer[low + i] | buffer[low + count + i] << 8;
                    o[to] = (byte)v; o[to + 1] = (byte)(v >> 8);
                }
            for (int k = 6; k < wide; k++)
                for (int i = 0, v = 0, from = start + k * count, to = start + k; i < count; i++, to += wide)
                {
                    v = k < 16 ? v + buffer[from + i] : buffer[from + i];
                    o[to] = (byte)v;
                }
            return o;
        }

        /// <summary>
        /// Unpacks a mesh. Its patches are pieces of the lap, one after another; the ground's come with their coarse version.
        /// </summary>
        /// <returns>The first of them. The ground and the houses have one more after the last: the country far around.</returns>
        public int Unpack(in Block b, TownMesh to)
        {
            Open(b);
            ReadMesh(to);
            int first = Int(buffer);
            to.Patches(Int(buffer));
            Shorts(to.size, to.patches);
            to.coarseIndices = 0;
            if (b.kind == RingBlock.Ground) ReadCoarse(to);
            return first;
        }

        void ReadCoarse(TownMesh to)
        {
            to.CoarsePatches();
            Shorts(to.coarseSize, to.patches);
            int n = 0;
            for (int p = 0; p < to.patches; p++) n += to.coarseSize[p];
            to.Coarse(3 * n);
            if (few.Length < n) few = new ushort[n + n / 4];
            Shorts(few, n);
            for (int i = 0, b = at, c = at + 2 * n; i < n; i++)
            {
                int first = few[i];
                to.coarse[3 * i] = (ushort)first;
                to.coarse[3 * i + 1] = (ushort)(first + (buffer[b + i] | buffer[b + n + i] << 8));
                to.coarse[3 * i + 2] = (ushort)(first + (buffer[c + i] | buffer[c + n + i] << 8));
            }
            at += 4 * n;
        }
        ushort[] few = new ushort[0];

        // ------------------------------------------------------------------------------------
        // Trees

        /// <summary>One of the fourteen tree shapes, <see cref="TownFile.ShapeHeight"/> tall.</summary>
        public void Shape(int number, TownMesh to)
        {
            foreach (var b in blocks) if (b.kind == RingBlock.Shape && number-- == 0) { Open(b); ReadMesh(to); return; }
            throw new FormatException("no such tree");
        }

        /// <summary>Texels in a row of the picture with the trees.</summary>
        public const int TreeRow = 512;

        /// <summary>
        /// Everything a shader has to know of each tree, in two texels: place (height in the middle) and size; then tint, light and
        /// how it stands, three small numbers each, and how wide it is.
        /// </summary>
        public float[] TreeTexels(out int height)
        {
            height = (trees.Length * 2 + TreeRow - 1) / TreeRow;
            var o = new float[height * TreeRow * 4];
            for (int i = 0, k = 0; i < trees.Length; i++)
            {
                ref var t = ref trees[i];
                o[k++] = t.x; o[k++] = t.z; o[k++] = t.y; o[k++] = t.height;
                o[k++] = t.r + 256 * (t.g + 256 * t.b); o[k++] = t.low + 256 * (t.high + 256 * t.sky); o[k++] = t.turns + 256 * t.way; o[k++] = t.wide / 127f;
            }
            return o;
        }

        /// <summary>
        /// The trees near a camera that are to be drawn with trunk and leaves, by their shape.
        /// </summary>
        /// <param name="metre">Metre of the lap next to the camera.</param>
        /// <param name="around">Also what the camera does not see.</param>
        /// <param name="lists">For each shape the numbers of its trees, as many as there is room for.</param>
        public void Near(int metre, in GrassView view, bool around, float[][] lists, int[] count)
        {
            Array.Clear(count, 0, count.Length);
            const float farthest = 2f * 255f;
            int here = metre / piece, reach = 1 + (int)(MathF.Min(farthest, nearest) / piece);
            float side = MathF.Sqrt(1f + view.wide * view.wide);
            for (int c = here - reach; c <= here + reach; c++)
            {
                int p = (c % pieces + pieces) % pieces;
                for (int i = firstTree[p]; i < firstTree[p + 1]; i++)
                {
                    ref var t = ref trees[i];
                    if (t.model >= Groups) continue;
                    float dx = t.x - view.x, dy = t.y - view.y, dz = t.z + 0.5f * t.height - view.z, far = 2f * t.turns + fade;
                    if (dx * dx + dy * dy > far * far) continue;
                    if (!around)
                    {
                        float round = 0.6f * t.height, ahead = dx * view.forwardX + dy * view.forwardY + dz * view.forwardZ;
                        if (ahead < -round) continue;
                        float right = MathF.Abs(dx * view.rightX + dy * view.rightY + dz * view.rightZ);
                        if (right > MathF.Max(ahead, 0f) * view.wide + round * side) continue;
                    }
                    var list = lists[t.model]; int n = count[t.model];
                    if (n < list.Length) { list[n] = i; count[t.model] = n + 1; }
                }
            }
        }

        /// <summary>From this far away on every tree is a picture (m).</summary>
        float nearest { get { if (most == 0f) foreach (var t in trees) most = MathF.Max(most, 2f * t.turns + fade); return most; } }
        float most;

        /// <summary>
        /// The trees of some pieces as pictures (see <see cref="TownFile.Pictures"/>), at most 16000 of them. wide, high: of the
        /// sheet with the pictures; tall: of one of them.
        /// </summary>
        /// <returns>The piece to go on with.</returns>
        public int Pictures(int from, int wide, int high, int tall, TownMesh m)
        {
            int to = from, n = 0;
            while (to < pieces && n + firstTree[to + 1] - firstTree[to] <= 16000) { n += firstTree[to + 1] - firstTree[to]; to++; }
            m.Size(n * 4, n * 6);
            m.Patches(to - from);
            for (int p = from; p < to; p++) m.size[p - from] = (ushort)(2 * (firstTree[p + 1] - firstTree[p]));
            for (int i = 0; i < n; i++)
            {
                ref var t = ref trees[firstTree[from] + i];
                int look = t.model < Groups ? t.model % TownFile.Kinds : t.model - Groups + TownFile.Kinds, kind = t.model < Groups ? look : Like[t.model - Groups];
                var l = looks[look];
                int x = (int)MathF.Round(t.x / Step), y = (int)MathF.Round(t.y / Step), z = (int)MathF.Round(t.z / Step);
                for (int j = 0; j < 4; j++)
                {
                    int o = i * 4 + j, right = j == 1 || j == 2 ? 1 : 0, up = j >= 2 ? 1 : 0;
                    m.x[o] = x; m.y[o] = y; m.z[o] = z;
                    m.nx[o] = (sbyte)((right * 2 - 1) * t.wide); m.ny[o] = 0; m.nz[o] = (sbyte)(up * 127); m.kind[o] = (sbyte)(127f * MathF.Min(1f, t.height / 12f));
                    m.u[o] = (ushort)(l.wide * 65535 / wide); m.v[o] = (ushort)MathF.Round(t.height / Step);
                    m.r[o] = t.r; m.g[o] = t.g; m.b[o] = t.b; m.a[o] = t.turns;
                    m.lr[o] = t.low; m.lg[o] = t.high; m.lb[o] = t.sky; m.la[o] = (byte)kind;
                    m.mu[o] = (ushort)((l.x + right * l.wide) * 65535L / wide); m.mv[o] = (ushort)((l.y + (t.way + up) * tall) * 65535L / high);
                }
                int k = i * 6, a = i * 4;
                m.triangles[k] = (ushort)a; m.triangles[k + 1] = (ushort)(a + 1); m.triangles[k + 2] = (ushort)(a + 2);
                m.triangles[k + 3] = (ushort)a; m.triangles[k + 4] = (ushort)(a + 2); m.triangles[k + 5] = (ushort)(a + 3);
            }
            return to;
        }
    }
}
