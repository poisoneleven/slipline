using System;
using System.Text;

namespace Slipline.Core
{
    /// <summary>What a block of the town file holds, in the order in which the file numbers them.</summary>
    public enum TownBlock { Profile, Light, Crowns, Shape, Horizon, Barriers, Woods, Ground, Houses, Hedges, Closed }

    /// <summary>
    /// Corners and triangles, unpacked. The arrays are used again for the next mesh, so they can be longer than their
    /// contents. Groups also say what is seen of them from where: their patches of triangles, one after another, and for each
    /// of them the runs of chapters.
    /// </summary>
    public sealed class TownMesh
    {
        public int corners, indices;
        /// <summary>Position in steps of <see cref="TownFile.Step"/> (x east, y north, z up).</summary>
        public int[] x, y, z;
        /// <summary>Normal, ±127 = ±1.</summary>
        public sbyte[] nx, ny, nz;
        /// <summary>Ground: which of the four surfaces, plus four times how its texture lies (Town.hlsl). Trees: how much the
        /// wind moves the corner.</summary>
        public sbyte[] kind;
        /// <summary>Texture coordinate, in steps (<see cref="TownFile.UvScale"/>).</summary>
        public ushort[] u, v;
        /// <summary>Tint. Fourth: how much of the sky the place sees; of trees, from where on a picture stands in (2 m).</summary>
        public byte[] r, g, b, a;
        /// <summary>Light from around, and how much of the sun reaches the whole tree.</summary>
        public byte[] lr, lg, lb, la;
        /// <summary>Place in the picture that says how much of the sun reaches it.</summary>
        public ushort[] mu, mv;
        public ushort[] triangles;

        public int patches;
        /// <summary>Triangles per patch.</summary>
        public ushort[] size;
        public readonly Sights seen = new Sights();

        static void Room<T>(ref T[] o, int n) { if (o == null || o.Length < n) o = new T[n + n / 4]; }

        /// <summary>Makes room for a mesh of this size.</summary>
        public void Size(int nCorners, int nIndices)
        {
            corners = nCorners; indices = nIndices;
            Room(ref x, corners); Room(ref y, corners); Room(ref z, corners);
            Room(ref nx, corners); Room(ref ny, corners); Room(ref nz, corners); Room(ref kind, corners);
            Room(ref u, corners); Room(ref v, corners);
            Room(ref r, corners); Room(ref g, corners); Room(ref b, corners); Room(ref a, corners);
            Room(ref lr, corners); Room(ref lg, corners); Room(ref lb, corners); Room(ref la, corners);
            Room(ref mu, corners); Room(ref mv, corners);
            Room(ref triangles, indices);
        }

        public void Patches(int n) { patches = n; Room(ref size, n); }
    }

    /// <summary>For a row of things, the chapters each is seen from: as runs of chapters.</summary>
    public sealed class Sights
    {
        public int things, runs;
        /// <summary>Runs per thing.</summary>
        public byte[] count;
        /// <summary>First chapter and length of each run, thing after thing, and for how many of its chapters the thing can lie
        /// ahead of a camera that looks along the road.</summary>
        public byte[] first, length, ahead;

        static void Room(ref byte[] o, int n) { if (o == null || o.Length < n) o = new byte[n + n / 4]; }
        public void Size(int nThings, int nRuns) { things = nThings; runs = nRuns; Room(ref count, things); Room(ref first, runs); Room(ref length, runs); Room(ref ahead, runs); }

        /// <summary>Takes over a part of another list: its things from..to, whose first run is number <paramref name="run"/>.</summary>
        public void Take(Sights all, int from, int to, int run)
        {
            int n = 0;
            for (int i = from; i < to; i++) n += all.count[i];
            Size(to - from, n);
            Array.Copy(all.count, from, count, 0, to - from);
            Array.Copy(all.first, run, first, 0, n); Array.Copy(all.length, run, length, 0, n); Array.Copy(all.ahead, run, ahead, 0, n);
        }
    }

    /// <summary>
    /// The triangles of a few meshes, listed chapter by chapter: what to draw while the camera is there. Each list begins with
    /// what can lie ahead; a camera that looks along the road needs no more than that.
    /// </summary>
    public sealed class ChapterLists
    {
        /// <summary>Per chapter: where its list begins, how long it is, and how long the part ahead is (indices).</summary>
        public readonly int[] first, count, ahead;
        /// <summary>Per chapter the box around the part ahead, then the one around everything: lowest and highest x, y, z (steps).</summary>
        public readonly int[] box;
        public int[] indices = new int[1 << 16];
        public int total;
        readonly int[] front, back;

        public ChapterLists(int chapters)
        {
            first = new int[chapters]; count = new int[chapters]; ahead = new int[chapters]; box = new int[chapters * 12];
            front = new int[chapters]; back = new int[chapters];
        }

        /// <param name="corner">Number of each mesh's first corner.</param>
        public void Build(TownMesh[] meshes, int[] corner, int n)
        {
            int chapters = first.Length;
            Array.Clear(ahead, 0, chapters); Array.Clear(count, 0, chapters);
            for (int i = 0; i < box.Length; i++) box[i] = i % 6 < 3 ? int.MaxValue : int.MinValue;
            for (int q = 0; q < n; q++)
            {
                var m = meshes[q]; var s = m.seen;
                for (int p = 0, run = 0; p < m.patches; p++)
                    for (int k = 0; k < s.count[p]; k++, run++)
                    {
                        int size = 3 * m.size[p], c0 = s.first[run], c1 = c0 + s.length[run];
                        for (int c = c0; c < c1; c++) count[c] += size;
                        c1 = c0 + s.ahead[run];
                        for (int c = c0; c < c1; c++) ahead[c] += size;
                    }
            }
            total = 0;
            for (int c = 0; c < chapters; c++) { front[c] = first[c] = total; back[c] = total + ahead[c]; total += count[c]; }
            if (indices.Length < total) indices = new int[total + total / 8];
            for (int q = 0; q < n; q++)
            {
                var m = meshes[q]; var s = m.seen; int add = corner[q];
                for (int p = 0, run = 0, at = 0; p < m.patches; p++)
                {
                    int size = 3 * m.size[p];
                    int x0 = int.MaxValue, y0 = x0, z0 = x0, x1 = int.MinValue, y1 = x1, z1 = x1;
                    for (int i = at; i < at + size; i++)
                    {
                        int v = m.triangles[i], x = m.x[v], y = m.y[v], z = m.z[v];
                        if (x < x0) x0 = x; if (x > x1) x1 = x;
                        if (y < y0) y0 = y; if (y > y1) y1 = y;
                        if (z < z0) z0 = z; if (z > z1) z1 = z;
                    }
                    for (int k = 0; k < s.count[p]; k++, run++)
                        for (int c = s.first[run], c1 = c + s.length[run], mid = c + s.ahead[run]; c < c1; c++)
                        {
                            var to = c < mid ? front : back; int o = to[c];
                            for (int i = at; i < at + size; i++) indices[o++] = add + m.triangles[i];
                            to[c] = o;
                            for (int b = c < mid ? c * 12 : c * 12 + 6; b < c * 12 + 12; b += 6)
                            {
                                if (x0 < box[b]) box[b] = x0; if (y0 < box[b + 1]) box[b + 1] = y0; if (z0 < box[b + 2]) box[b + 2] = z0;
                                if (x1 > box[b + 3]) box[b + 3] = x1; if (y1 > box[b + 4]) box[b + 4] = y1; if (z1 > box[b + 5]) box[b + 5] = z1;
                            }
                        }
                    at += size;
                }
            }
        }
    }

    /// <summary>
    /// The town file written by tools/build-town (chapters.py describes the format): the lap to drive, metre by metre, and
    /// everything that can be seen from it. The lap is divided into chapters of <see cref="chapter"/> metres; what is not in
    /// sight from anywhere in a chapter is not drawn there.
    /// </summary>
    public sealed class TownFile
    {
        public const int Version = 6;
        /// <summary>Metres per position step.</summary>
        public const float Step = 1f / 200f;
        /// <summary>Trees are stored this tall (m); the seven detailed ones first, then the same seven in simple.</summary>
        public const float ShapeHeight = 64f;
        public const int Shapes = 14, Kinds = 7;

        /// <summary>Repeats of the texture over the range of a coordinate (65535 steps).</summary>
        public static float UvScale(TownBlock kind) => kind == TownBlock.Ground ? 65535f / 640f : kind == TownBlock.Hedges || kind == TownBlock.Woods || kind == TownBlock.Shape ? 65535f / 16384f : 1f;

        public struct Block
        {
            public TownBlock kind;
            public int at, packed, size;
            /// <summary>Of groups: which chapters see them, one bit each. Of pictures: their size and the like.</summary>
            public uint a, b, c;
            public bool In(int chapter) => ((chapter < 32 ? a : chapter < 64 ? b : c) >> (chapter & 31) & 1) != 0;
        }

        /// <summary>way: in which of four directions it stands (quarter turns); turns: from this distance on it is a picture (2 m);
        /// low, high: how much of the sun reaches its lower and upper half; sky: how much of the sky (square root).</summary>
        public struct Tree { public float x, y, z, height; public byte way, model, turns, r, g, b, low, high, sky; }

        /// <summary>A barrier across the street the lap does not take this time. Shown from metre <c>from</c> to <c>to</c>.</summary>
        public struct Gate { public float from, to; public int first, count; }

        /// <summary>
        /// The picture of a kind of tree: where its first view lies (texels), how wide it is, the colour of its bark, and the
        /// colour that the leaves have in their texture (linear, 200 = 1).
        /// </summary>
        public struct Look { public int x, y, wide; public byte r, g, b, leafR, leafG, leafB; }

        public readonly int length, chapter, chapters;
        /// <summary>One lap of road, one sample per metre.</summary>
        public readonly TrackSample[] lap;
        public readonly float[] height;
        public readonly Block[] blocks;
        public readonly Gate[] gates;
        public readonly string notes;
        /// <summary>Heights across the road (cm above its middle), <see cref="across"/> of them per metre of road, right to left.</summary>
        public readonly sbyte[] profile;
        public readonly int across;
        public readonly float acrossStep;

        /// <summary>Size of the light map (texels). Its first rows hold the road, rolled out.</summary>
        public readonly int lightWidth, lightHeight;
        readonly float margin, alongTexels, innerTexels, outerTexels;
        public readonly float inner;
        readonly float[] rows;
        /// <summary>Over how many metres a tree turns into its picture, and the brightest light from around that can be stored.</summary>
        public readonly float fade, range;

        public readonly Tree[] trees;
        public readonly Look[] looks = new Look[Kinds];
        /// <summary>From where each tree is seen as a model, and as a picture.</summary>
        public readonly Sights models = new Sights(), pictures = new Sights();
        /// <summary>The trees that are models somewhere come in groups: the first tree and the first run of each, and the end.</summary>
        public readonly int[] woodsTree, woodsRun;
        const int GroupCorners = 65000;

        byte[] data;
        readonly Inflate inflate = new Inflate();
        byte[] buffer = new byte[1 << 16];
        int at;
        TownMesh[] shapes;

        public TownFile(byte[] file)
        {
            data = file;
            if (Encoding.ASCII.GetString(data, 0, 4) != "TOWN") throw new FormatException("not a town file");
            at = 4;
            int version = Int();
            if (version != Version) throw new FormatException($"town file version {version}, expected {Version}");
            length = Int();
            int arrays = Int(), nGates = Int(), nBlocks = Int();
            chapter = Int(); int nRows = Int();
            chapters = (length + chapter - 1) / chapter;
            lap = new TrackSample[length];
            height = new float[length];
            for (int k = 0; k < arrays; k++)
            {
                string name = Encoding.ASCII.GetString(data, at, 16).TrimEnd('\0'); at += 16;
                for (int i = 0; i < length; i++) Set(ref lap[i], ref height[i], name, Float());
            }
            int text = Int();
            notes = Encoding.UTF8.GetString(data, at, text); at += text;
            lightWidth = (int)Float(); lightHeight = (int)Float();
            margin = Float(); alongTexels = Float(); inner = Float(); innerTexels = Float(); outerTexels = Float();
            fade = Float(); range = Float();
            rows = new float[nRows];
            for (int i = 0; i < nRows; i++) rows[i] = Float();
            gates = new Gate[nGates];
            for (int i = 0; i < nGates; i++) gates[i] = new Gate { from = Float(), to = Float(), first = Int(), count = Int() };
            blocks = new Block[nBlocks];
            for (int i = 0; i < nBlocks; i++) blocks[i] = new Block { kind = (TownBlock)Int(), packed = Int(), size = Int(), a = (uint)Int(), b = (uint)Int(), c = (uint)Int() };
            for (int i = 0; i < nBlocks; i++) { blocks[i].at = at; at += blocks[i].packed; }

            foreach (var b in blocks)
            {
                if (b.kind == TownBlock.Profile)
                {
                    Open(b);
                    across = (int)b.a; acrossStep = b.b / 1000f;
                    profile = new sbyte[length * across];
                    for (int j = 0; j < across; j++) { byte v = 0; for (int i = 0; i < length; i++) { v += buffer[at++]; profile[i * across + j] = (sbyte)v; } }
                }
                else if (b.kind == TownBlock.Woods) { Open(b); trees = ReadTrees(); }
            }
            ReadShapes();
            // the trees in groups that a mesh can hold
            var tree = new System.Collections.Generic.List<int> { 0 }; var run = new System.Collections.Generic.List<int> { 0 };
            int n = 0, runs = 0, last = 0;
            for (int i = 0; i < trees.Length; i++)
            {
                int c = models.count[i] == 0 ? 0 : shapes[trees[i].model].corners;
                if (n + c > GroupCorners) { tree.Add(i); run.Add(runs); n = 0; }
                n += c; runs += models.count[i];
                if (c > 0) last = i + 1;
            }
            tree.Add(last); run.Add(runs);
            woodsTree = tree.ToArray(); woodsRun = run.ToArray();
        }

        static void Set(ref TrackSample s, ref float height, string name, float v)
        {
            switch (name)
            {
                case "x": s.x = v; break;
                case "y": s.y = v; break;
                case "z": height = v; break;
                case "heading": s.heading = v; break;
                case "k": s.k = v; break;
                case "half": s.half = v; break;
                case "hardL": s.hardLeft = v; break;
                case "hardR": s.hardRight = v; break;
                case "roomL": s.roomLeft = v; break;
                case "roomR": s.roomRight = v; break;
                case "tallL": s.sightLeft = v; break;
                case "tallR": s.sightRight = v; break;
                default: throw new FormatException("unknown array " + name);
            }
        }

        int Int() { int v = BitConverter.ToInt32(data, at); at += 4; return v; }
        float Float() { float v = BitConverter.ToSingle(data, at); at += 4; return v; }

        /// <summary>Lets go of the file once everything has been unpacked.</summary>
        public void Close() { data = buffer = null; shapes = null; }

        // ------------------------------------------------------------------------------------
        // Where things are

        public int ChapterAt(float metre) => Math.Max(0, Math.Min(chapters - 1, (int)(metre / chapter)));

        /// <summary>
        /// Where a place on the road lies in the light map (0..1), and how far one metre along the road goes there.
        /// </summary>
        /// <param name="metre">Metre of the lap.</param>
        /// <param name="left">Metres to the left of the middle of the road.</param>
        public void InLight(float metre, float left, out float u, out float v, out float perMetre)
        {
            InRow(Math.Max(0, Math.Min(rows.Length - 1, (int)(metre * rows.Length / length))), metre, left, out double x, out double y);
            u = (float)x; v = (float)y;
            perMetre = alongTexels / lightWidth;
        }
        /// <summary>How far one metre to the left goes in the light map, up to <see cref="inner"/> metres from the middle.</summary>
        public float PerMetreAcross => innerTexels / lightHeight;

        // ------------------------------------------------------------------------------------
        // Unpacking

        /// <summary>Unpacks a block into the buffer and starts to read it.</summary>
        void Open(in Block b)
        {
            if (buffer.Length < b.size) buffer = new byte[Math.Max(b.size, buffer.Length * 2)];
            int n = inflate.Unpack(data, b.at, b.packed, buffer);
            if (n != b.size) throw new FormatException("damaged town file");
            at = 0;
        }

        /// <summary>Bytes of the light map with so many smaller copies.</summary>
        public int LightBytes(int levels)
        {
            int n = 0;
            for (int i = 0; i < levels; i++) n += (lightWidth >> i) * (lightHeight >> i) / 2;
            return n;
        }

        /// <summary>The bytes of a block (valid until the next one is unpacked).</summary>
        public byte[] Bytes(in Block b) { Open(b); return buffer; }

        /// <summary>Unpacks a mesh. Groups come with what is seen of them from where.</summary>
        public void Unpack(in Block b, TownMesh to)
        {
            Open(b);
            ReadMesh(to);
            if (b.kind >= TownBlock.Ground)
            {
                to.Patches(Int(buffer));
                Shorts(to.size, to.patches);
                ReadSights(to.seen, to.patches);
            }
            if (b.kind == TownBlock.Ground) OnTheRoad(to);
        }

        int Int(byte[] from) { int v = BitConverter.ToInt32(from, at); at += 4; return v; }

        void ReadSights(Sights s, int things)
        {
            s.Size(things, Int(buffer));
            Bytes(s.count, things); Bytes(s.first, s.runs); Bytes(s.length, s.runs); Bytes(s.ahead, s.runs);
        }

        // Meshes, as tools/build-town/pack.py describes them: every number is stored as the difference to a guess that is made
        // from corners already known.

        int[] near = new int[0];        // per corner three corners of an earlier triangle; the first is -1 if there is none
        bool[] edge = new bool[0];      // the first two of them share an edge with the corner's own triangle
        int[] own = new int[0];         // per corner the triangle in which it appears first
        int[] value = new int[0], green = new int[0];
        bool[] fits = new bool[0];      // the plane of the three is good enough to follow
        long[] w1 = new long[0], w2 = new long[0], det = new long[0];
        sbyte[] facing = new sbyte[0];

        void ReadMesh(TownMesh m)
        {
            int n = Int(buffer), indices = Int(buffer), ways = at;
            at += Columns;
            m.Size(n, indices);
            if (own.Length < n)
            {
                int k = n + n / 4;
                near = new int[k * 3]; edge = new bool[k]; own = new int[k]; value = new int[k]; green = new int[k];
                fits = new bool[k]; w1 = new long[k]; w2 = new long[k]; det = new long[k]; facing = new sbyte[k * 3];
            }
            // ---- triangles
            var tri = m.triangles; int low = at, high = at + indices, count = 0;
            for (int t = 0; t < indices; t += 3)
            {
                int start = count;
                for (int k = 0; k < 3; k++)
                {
                    int z = buffer[low + t + k] | buffer[high + t + k] << 8;
                    tri[t + k] = (ushort)(z == 0 ? count++ : count - z);
                }
                for (int i = start; i < count; i++)
                {
                    own[i] = t; edge[i] = false;
                    if (t == 0) { near[i * 3] = -1; continue; }
                    near[i * 3] = tri[t - 3]; near[i * 3 + 1] = tri[t - 2]; near[i * 3 + 2] = tri[t - 1];
                    if (count != start + 1 || i != tri[t + 2] || i == tri[t] || i == tri[t + 1]) continue;
                    int a = tri[t], b = tri[t + 1];
                    for (int q = t - 3; q >= 0 && q >= t - 12; q -= 3)
                    {
                        int has = 0, third = -1;
                        for (int k = 0; k < 3; k++) if (tri[q + k] == a || tri[q + k] == b) has++; else third = tri[q + k];
                        if (has != 2) continue;
                        near[i * 3] = a; near[i * 3 + 1] = b; near[i * 3 + 2] = third; edge[i] = true;
                        break;
                    }
                }
            }
            if (count != n) throw new FormatException("damaged mesh in the town file");
            at += 2 * indices;
            // ---- corners, column by column
            Column(m.x, n, 3, buffer[ways], m); Column(m.y, n, 3, buffer[ways + 1], m); Column(m.z, n, 3, buffer[ways + 2], m);
            bool plane = false; for (int c = 3; c < Columns; c++) plane |= buffer[ways + c] == Along;
            if (plane) Planes(m, n);
            if (buffer[ways + 3] == Face || buffer[ways + 4] == Face || buffer[ways + 5] == Face) Facing(m, n);
            for (int c = 3; c < Columns; c++)
            {
                int way = buffer[ways + c], size = c == 7 || c == 8 || c >= 17 ? 2 : 1;
                int face = c - 3;
                // red and blue are stored after green, as differences to how far green was off
                bool like = c == 10 || c == 11 || c == 14 || c == 15, first = c == 9 || c == 13;
                Column(value, n, size, way, m, c < 7, face, like, first);
                switch (c)
                {
                    case 3: To(m.nx, n); break; case 4: To(m.ny, n); break; case 5: To(m.nz, n); break; case 6: To(m.kind, n); break;
                    case 7: To(m.u, n); break; case 8: To(m.v, n); break;
                    case 9: To(m.g, n); break; case 10: To(m.r, n); break; case 11: To(m.b, n); break; case 12: To(m.a, n); break;
                    case 13: To(m.lg, n); break; case 14: To(m.lr, n); break; case 15: To(m.lb, n); break; case 16: To(m.la, n); break;
                    case 17: To(m.mu, n); break; case 18: To(m.mv, n); break;
                }
            }
        }

        const int Columns = 19, Before = 0, Across = 1, Along = 2, Face = 3;

        void To(sbyte[] o, int n) { for (int i = 0; i < n; i++) o[i] = (sbyte)value[i]; }
        void To(byte[] o, int n) { for (int i = 0; i < n; i++) o[i] = (byte)value[i]; }
        void To(ushort[] o, int n) { for (int i = 0; i < n; i++) o[i] = (ushort)value[i]; }

        /// <summary>Reads one number of every corner.</summary>
        void Column(int[] v, int n, int size, int way, TownMesh m, bool signed = false, int face = 0, bool like = false, bool first = false)
        {
            int b1 = size > 1 ? at + n : 0, b2 = size > 2 ? at + 2 * n : 0;
            int lowest = signed ? -127 : 0, highest = signed ? 127 : (1 << 8 * size) - 1, mask = (1 << 8 * size) - 1;
            for (int i = 0; i < n; i++)
            {
                int z = buffer[at + i];
                if (size > 1) z |= buffer[b1 + i] << 8;
                if (size > 2) z |= buffer[b2 + i] << 16;
                int d = (z >> 1) ^ -(z & 1), guess = i > 0 ? v[i - 1] : 0;
                if (way == Face) guess = facing[i * 3 + face];
                else if (way != Before)
                {
                    int k = i * 3;
                    if (way == Along && fits[i])
                    {
                        long a = v[near[k]], over = 2 * (w1[i] * (v[near[k + 1]] - a) + w2[i] * (v[near[k + 2]] - a)) + det[i], under = 2 * det[i];
                        long q = over / under;
                        if (over % under < 0) q--;
                        guess = (int)(a + q);
                    }
                    else if (edge[i]) guess = v[near[k]] + v[near[k + 1]] - v[near[k + 2]];
                    if (size < 3) guess = guess < lowest ? lowest : guess > highest ? highest : guess;
                }
                if (like) d += green[i];
                int now = guess + d;
                if (size < 3) now = signed ? (sbyte)now : now & mask;
                if (first) green[i] = now - guess;
                v[i] = now;
            }
            at += size * n;
        }

        /// <summary>For each corner, how to follow the plane of the three corners near it.</summary>
        void Planes(TownMesh m, int n)
        {
            const int far = 1 << 13;
            for (int i = 0; i < n; i++)
            {
                fits[i] = false;
                int a = near[i * 3], b = near[i * 3 + 1], c = near[i * 3 + 2];
                if (a < 0) continue;
                long ux = m.x[b] - m.x[a], uy = m.y[b] - m.y[a], uz = m.z[b] - m.z[a], vx = m.x[c] - m.x[a], vy = m.y[c] - m.y[a], vz = m.z[c] - m.z[a];
                long dx = m.x[i] - m.x[a], dy = m.y[i] - m.y[a], dz = m.z[i] - m.z[a];
                if (Most(ux, uy, uz) >= far || Most(vx, vy, vz) >= far || Most(dx, dy, dz) >= far) continue;
                long nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, ax = Math.Abs(nx), ay = Math.Abs(ny), az = Math.Abs(nz);
                long d, p, q;
                if (ax >= ay && ax >= az) { d = nx; p = dy * vz - dz * vy; q = uy * dz - uz * dy; }
                else if (ay >= az) { d = ny; p = dz * vx - dx * vz; q = uz * dx - ux * dz; }
                else { d = nz; p = dx * vy - dy * vx; q = ux * dy - uy * dx; }
                if (d == 0) continue;
                if (d < 0) { d = -d; p = -p; q = -q; }
                if (Math.Abs(p) > 8 * d || Math.Abs(q) > 8 * d) continue;
                fits[i] = true; det[i] = d; w1[i] = p; w2[i] = q;
            }
        }

        static long Most(long a, long b, long c) => Math.Max(Math.Abs(a), Math.Max(Math.Abs(b), Math.Abs(c)));

        /// <summary>For each corner, which way the triangle faces in which it appears first.</summary>
        void Facing(TownMesh m, int n)
        {
            int last = -1; sbyte fx = 0, fy = 0, fz = 0;
            for (int i = 0; i < n; i++)
            {
                if (own[i] != last)
                {
                    last = own[i];
                    int a = m.triangles[last], b = m.triangles[last + 1], c = m.triangles[last + 2];
                    long ux = m.x[b] - m.x[a], uy = m.y[b] - m.y[a], uz = m.z[b] - m.z[a], vx = m.x[c] - m.x[a], vy = m.y[c] - m.y[a], vz = m.z[c] - m.z[a];
                    fx = fy = fz = 0;
                    if (Most(ux, uy, uz) < 1 << 13 && Most(vx, vy, vz) < 1 << 13)
                    {
                        long nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                        double size = Math.Sqrt((double)(nx * nx + ny * ny + nz * nz));
                        if (size > 0) { fx = (sbyte)Math.Round(nx * 127.0 / size); fy = (sbyte)Math.Round(ny * 127.0 / size); fz = (sbyte)Math.Round(nz * 127.0 / size); }
                    }
                }
                facing[i * 3] = fx; facing[i * 3 + 1] = fy; facing[i * 3 + 2] = fz;
            }
        }

        // Lists of numbers, stored as differences to the one before, zigzagged, all lowest bytes first

        void Longs(int[] o, int n)
        {
            int v = 0, b = at + n, c = at + 2 * n;
            for (int i = 0; i < n; i++) { int z = buffer[at + i] | buffer[b + i] << 8 | buffer[c + i] << 16; v += (z >> 1) ^ -(z & 1); o[i] = v; }
            at += 3 * n;
        }

        void Shorts(ushort[] o, int n)
        {
            int v = 0, high = at + n;
            for (int i = 0; i < n; i++) { int z = buffer[at + i] | buffer[high + i] << 8; v += (z >> 1) ^ -(z & 1); o[i] = (ushort)v; }
            at += 2 * n;
        }

        void Bytes(byte[] o, int n)
        {
            int v = 0;
            for (int i = 0; i < n; i++) { int z = buffer[at + i]; v += (z >> 1) ^ -(z & 1); o[i] = (byte)v; }
            at += n;
        }

        // ------------------------------------------------------------------------------------
        // The road in the light map

        double[] bend;  // heading at each metre, without jumps, and once more where the lap closes

        /// <summary>
        /// Corners on the road and next to it only come with the number of their row in the light map: where they lie in it is how
        /// far along the lap they are and how far to its left (unroll and strip_texels in light.py).
        /// </summary>
        void OnTheRoad(TownMesh m)
        {
            if (bend == null)
            {
                bend = new double[length + 1];
                for (int i = 0; i < length; i++)
                {
                    double d = i == 0 ? lap[0].heading : lap[i].heading - bend[i - 1];
                    bend[i] = i == 0 ? d : bend[i - 1] + d - Math.Round(d / (2 * Math.PI)) * 2 * Math.PI;
                }
                bend[length] = bend[0] + Math.Round((bend[length - 1] - bend[0]) / (2 * Math.PI)) * 2 * Math.PI;
            }
            double part = (double)length / rows.Length, s = 0; int row = -1; double lastX = 0, lastY = 0;
            for (int i = 0; i < m.corners; i++)
            {
                if (m.mv[i] != 65535) continue;
                double x = m.x[i] * (double)Step, y = m.y[i] * (double)Step;
                if (m.mu[i] != row || Math.Abs(x - lastX) + Math.Abs(y - lastY) > 3)
                {
                    row = m.mu[i];
                    double best = double.MaxValue; int from = (int)(row * part) - 6, to = (int)((row + 1) * part) + 7;
                    for (int j = from; j < to; j++)
                    {
                        var q = lap[(j + length) % length];
                        double d = (q.x - x) * (q.x - x) + (q.y - y) * (q.y - y);
                        if (d < best) { best = d; s = j; }
                    }
                }
                lastX = x; lastY = y;
                double left = 0;
                for (int k = 0; k < 12; k++)
                {
                    int f = (int)Math.Floor(s), j = ((f % length) + length) % length; double t = s - f;
                    var a = lap[j]; var b = lap[(j + 1) % length];
                    double h = bend[j] * (1 - t) + bend[j + 1] * t, dx = x - (a.x * (1 - t) + b.x * t), dy = y - (a.y * (1 - t) + b.y * t);
                    double cos = Math.Cos(h), sin = Math.Sin(h), along = dx * cos + dy * sin;
                    left = dy * cos - dx * sin;
                    s += Math.Max(-3, Math.Min(3, along / Math.Max(1 - a.k * left, 0.3)));
                    if (Math.Abs(along) < 1e-4) break;
                }
                InRow(row, s, left, out double u, out double v);
                m.mu[i] = (ushort)Math.Round(Math.Max(0, Math.Min(1, u)) * 65535); m.mv[i] = (ushort)Math.Round(Math.Max(0, Math.Min(1, v)) * 65535);
            }
        }

        void InRow(int row, double metre, double left, out double u, out double v)
        {
            double near = Math.Max(-inner, Math.Min(inner, left));
            u = (margin + (metre - (double)row * length / rows.Length) * alongTexels) / lightWidth;
            v = (rows[row] + near * innerTexels + (left - near) * outerTexels) / lightHeight;
        }

        // ------------------------------------------------------------------------------------
        // Trees

        Tree[] ReadTrees()
        {
            for (int k = 0; k < Kinds; k++, at += 12)
                looks[k] = new Look { x = BitConverter.ToUInt16(buffer, at), y = BitConverter.ToUInt16(buffer, at + 2), wide = BitConverter.ToUInt16(buffer, at + 4), r = buffer[at + 6], g = buffer[at + 7], b = buffer[at + 8], leafR = buffer[at + 9], leafG = buffer[at + 10], leafB = buffer[at + 11] };
            int n = BitConverter.ToInt32(buffer, at); at += 4;
            var t = new Tree[n];
            var wide = new int[n]; var tall = new ushort[n]; var small = new byte[n];
            Longs(wide, n); for (int i = 0; i < n; i++) t[i].x = wide[i] * Step;
            Longs(wide, n); for (int i = 0; i < n; i++) t[i].y = wide[i] * Step;
            Longs(wide, n); for (int i = 0; i < n; i++) t[i].z = wide[i] * Step;
            Shorts(tall, n); for (int i = 0; i < n; i++) t[i].height = tall[i] * Step;
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].way = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].model = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].turns = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].r = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].g = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].b = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].low = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].high = small[i];
            Bytes(small, n); for (int i = 0; i < n; i++) t[i].sky = small[i];
            ReadSights(models, n); ReadSights(pictures, n);
            return t;
        }

        void ReadShapes()
        {
            shapes = new TownMesh[Shapes];
            int k = 0;
            foreach (var b in blocks) if (b.kind == TownBlock.Shape) { Open(b); ReadMesh(shapes[k++] = new TownMesh()); }
            if (k != Shapes) throw new FormatException($"{k} tree shapes, expected {Shapes}");
        }

        /// <summary>Rows of the picture crowns.png that belong to one of the four ways a tree can stand, and all of its rows.</summary>
        int CrownRows(out int all) { foreach (var b in blocks) if (b.kind == TownBlock.Crowns) { all = (int)b.b; return (int)b.c; } throw new FormatException("no crowns"); }

        /// <summary>
        /// The trees of a group as one mesh, each with its leaves, its trunk and its light where it stands.
        /// </summary>
        public void Plant(int group, TownMesh m)
        {
            int from = woodsTree[group], to = woodsTree[group + 1], corners = 0, indices = 0;
            for (int i = from; i < to; i++) if (models.count[i] > 0) { var s = shapes[trees[i].model]; corners += s.corners; indices += s.indices; }
            m.Size(corners, indices);
            m.Patches(to - from);
            m.seen.Take(models, from, to, woodsRun[group]);
            int rows = CrownRows(out int all);
            int o = 0, k = 0;
            for (int i = from; i < to; i++)
            {
                m.size[i - from] = 0;
                if (models.count[i] == 0) continue;
                var t = trees[i]; var s = shapes[t.model];
                int c = t.way == 0 ? 1 : t.way == 2 ? -1 : 0, q = t.way == 1 ? 1 : t.way == 3 ? -1 : 0;
                float size = t.height / ShapeHeight, wind = 127f * Math.Min(1f, t.height / 12f), top = ShapeHeight / Step, sky = t.sky / 255f;
                int x = (int)MathF.Round(t.x / Step), y = (int)MathF.Round(t.y / Step), z = (int)MathF.Round(t.z / Step), first = o;
                int turn = t.way * rows * 65535 / all;
                for (int j = 0; j < s.corners; j++, o++)
                {
                    m.x[o] = x + (int)MathF.Round((c * s.x[j] - q * s.y[j]) * size);
                    m.y[o] = y + (int)MathF.Round((q * s.x[j] + c * s.y[j]) * size);
                    m.z[o] = z + (int)MathF.Round(s.z[j] * size);
                    m.nx[o] = (sbyte)(c * s.nx[j] - q * s.ny[j]); m.ny[o] = (sbyte)(q * s.nx[j] + c * s.ny[j]); m.nz[o] = s.nz[j];
                    float up = Math.Max(0f, Math.Min(1f, s.z[j] / top));
                    m.kind[o] = (sbyte)(up * up * wind);
                    m.u[o] = s.u[j]; m.v[o] = s.v[j];
                    bool leaf = s.kind[j] != 0;
                    m.r[o] = leaf ? (byte)(s.r[j] * t.r / 255) : s.r[j]; m.g[o] = leaf ? (byte)(s.g[j] * t.g / 255) : s.g[j]; m.b[o] = leaf ? (byte)(s.b[j] * t.b / 255) : s.b[j];
                    m.a[o] = t.turns;
                    m.lr[o] = (byte)(s.lr[j] * sky); m.lg[o] = (byte)(s.lg[j] * sky); m.lb[o] = (byte)(s.lb[j] * sky);
                    m.la[o] = (byte)(t.low + (t.high - t.low) * Math.Max(0f, Math.Min(1f, up * 2f - 0.5f)));
                    m.mu[o] = s.mu[j]; m.mv[o] = (ushort)Math.Min(65535, s.mv[j] + turn);
                }
                for (int j = 0; j < s.indices; j++) m.triangles[k++] = (ushort)(first + s.triangles[j]);
                m.size[i - from] = (ushort)(s.indices / 3);
            }
        }

        /// <summary>
        /// All trees as pictures: four corners each, all of them at the tree's foot. The shader spreads them out (TownTree.shader).
        /// </summary>
        /// <param name="sheet">Side of trees.png (texels).</param>
        /// <param name="tall">Height of a picture in it (texels).</param>
        public void Pictures(int sheet, int tall, TownMesh m)
        {
            int n = trees.Length;
            m.Size(n * 4, n * 6);
            m.Patches(n);
            m.seen.Take(pictures, 0, n, 0);
            for (int i = 0; i < n; i++)
            {
                var t = trees[i]; var l = looks[t.model % Kinds];
                int x = (int)MathF.Round(t.x / Step), y = (int)MathF.Round(t.y / Step), z = (int)MathF.Round(t.z / Step);
                for (int j = 0; j < 4; j++)
                {
                    int o = i * 4 + j, right = j == 1 || j == 2 ? 1 : 0, up = j >= 2 ? 1 : 0;
                    m.x[o] = x; m.y[o] = y; m.z[o] = z;
                    m.nx[o] = (sbyte)(right * 254 - 127); m.ny[o] = (sbyte)(up * 127); m.nz[o] = 0; m.kind[o] = (sbyte)(127f * Math.Min(1f, t.height / 12f));
                    m.u[o] = (ushort)(l.wide * 65535 / sheet); m.v[o] = (ushort)MathF.Round(t.height / Step);
                    m.r[o] = t.r; m.g[o] = t.g; m.b[o] = t.b; m.a[o] = t.turns;
                    m.lr[o] = t.low; m.lg[o] = t.high; m.lb[o] = t.sky; m.la[o] = (byte)(t.model % Kinds);
                    m.mu[o] = (ushort)((l.x + right * l.wide) * 65535L / sheet); m.mv[o] = (ushort)((l.y + (t.way + up) * tall) * 65535L / sheet);
                }
                int k = i * 6, a = i * 4;
                m.triangles[k] = (ushort)a; m.triangles[k + 1] = (ushort)(a + 1); m.triangles[k + 2] = (ushort)(a + 2);
                m.triangles[k + 3] = (ushort)a; m.triangles[k + 4] = (ushort)(a + 2); m.triangles[k + 5] = (ushort)(a + 3);
                m.size[i] = 2;
            }
        }
    }
}
