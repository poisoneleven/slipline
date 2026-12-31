using System;
using System.Collections;
using System.Collections.Generic;
using Slipline.Core;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// The Nürburgring's Nordschleife, made by tools/build-ring. Its file is as large as all of the town, so it is not part of the
    /// game's start: it is fetched and built when somebody chooses this map for the first time (<see cref="Load"/>), and then stays.
    /// How it is drawn: <see cref="RoadWorld"/>. Here every kind of thing is one mesh, sorted by pieces of 64 m, and what is in
    /// sight from somewhere is a few runs of pieces. Ground more than 190 m away is drawn in a version with a third of the
    /// triangles. The trees near the camera are the same fourteen models over and over (instancing); all that has to be known of
    /// each of the ninety thousand trees stands in one picture. Its textures come out of the file, too, except those that the town
    /// has as well (grounds, houses).
    /// </summary>
    [DefaultExecutionOrder(1000)] // after the camera has moved
    public sealed class RingWorld : RoadWorld
    {
        public const string Folder = "Slipline/Ring/", File = "ring.bytes";
        const int Tall = 192;                 // of the pictures of the trees (tools/build-ring/plants.py)
        const int PerDraw = 512, Draws = 2;   // trees per draw call: their list has to fit into every phone's shader registers
        /// <summary>Share of the way that is done once the file is there.</summary>
        const float Fetched = 0.6f;
        /// <summary>Loading goes on for as long as this before the next picture is drawn (ms).</summary>
        const int Slice = 25;

        static readonly int ListId = Shader.PropertyToID("_RingList");

        public override float HazeFrom => 0f;
        public override float HazeTo => 7000f;
        public override float Farthest => 7000f;
        protected override float Thin => 1f;

        /// <summary>Things that are drawn in one go: a mesh, and which of its parts from each piece of the lap.</summary>
        class Batch
        {
            public Mesh mesh;
            public RenderParams how;
            public int mirror; // the pass of its shader for the picture that the wet road mirrors
            public PieceParts.List ahead, all;
            public Bounds[] boxes;
        }

        RingFile file;
        readonly List<Batch> batches = new List<Batch>();
        // the trees near the camera
        readonly Mesh[] shapes = new Mesh[TownFile.Shapes];
        readonly float[][] near = new float[TownFile.Shapes][];
        readonly int[] nears = new int[TownFile.Shapes];
        readonly MaterialPropertyBlock[] blocks = new MaterialPropertyBlock[TownFile.Shapes * Draws];
        readonly Vector4[] packed = new Vector4[PerDraw / 4];
        RenderParams trees;
        int treeMirror;

        /// <summary>The first line says which version of the file belongs to this version of the game, the rest who made the map data.</summary>
        static string[] text;
        static string[] Text => text ??= Resources.Load<TextAsset>(Folder + "ring").text.Split(new[] { '\n' }, 2);
        /// <summary>Who made the map data; has to be shown in the game.</summary>
        public static string Notes => Text[1].Trim();

        public static RingWorld Create(RoadMirror mirror)
        {
            var o = new GameObject("Ring");
            o.SetActive(false); // until it is there, and its map on the screen
            var world = o.AddComponent<RingWorld>();
            world.mirror = mirror;
            return world;
        }

        // ------------------------------------------------------------------------------------
        // Loading

        /// <summary>Everything is there: the map can be driven.</summary>
        public bool Ready => ready;
        /// <summary>0 to 1.</summary>
        public float Progress { get; private set; }
        /// <summary>The file could not be fetched, or is damaged. Load may be tried again.</summary>
        public bool Failed { get; private set; }
        /// <summary>Somebody waits for it. While nobody does, nothing is built, so that no other picture stutters.</summary>
        public bool wanted;
        bool loading;

        /// <summary>Fetches and builds everything, bit by bit. Runs on an object that is active, unlike this one.</summary>
        public IEnumerator Load()
        {
            if (ready || loading) yield break;
            loading = true; Failed = false; Progress = 0f;
            var clock = System.Diagnostics.Stopwatch.StartNew();
            string url = Application.streamingAssetsPath + "/" + File;
            // the number behind the address makes sure that no browser takes an older file for the right one
            url = url.Contains("://") ? url + "?v=" + Text[0].Trim() : "file://" + url;
            byte[] data = null;
            using (var get = UnityWebRequest.Get(url))
            {
                get.SendWebRequest();
                while (!get.isDone) { Progress = Fetched * Mathf.Clamp01(get.downloadProgress); yield return null; }
                if (get.result == UnityWebRequest.Result.Success) data = get.downloadHandler.data;
                else Debug.LogWarning("Slipline: the ring's file could not be fetched: " + get.error);
            }
            if (data == null) { loading = false; Failed = true; yield break; }
            Progress = Fetched;
            yield return null;
            long there = clock.ElapsedMilliseconds, busy = 0;
            var build = Build(data);
            data = null;
            for (bool more = true; more;)
            {
                while (!wanted) yield return null;
                clock.Restart();
                try { while ((more = build.MoveNext()) && clock.ElapsedMilliseconds < Slice) { } }
                catch (Exception e) // damaged, or of another version
                {
                    Debug.LogWarning("Slipline: the ring could not be built: " + e);
                    Discard();
                    loading = false; Failed = true;
                    yield break;
                }
                busy += clock.ElapsedMilliseconds;
                yield return null;
            }
            Progress = 1f;
            loading = false;
            Debug.Log($"Slipline: ring ready (file there after {there} ms, built in {busy} ms); {batches.Count} batches with {Parts} parts; light map {light.width} x {light.height} {light.format}");
        }

        int Parts { get { int n = 0; foreach (var b in batches) n += b.boxes.Length; return n; } }

        void Discard()
        {
            foreach (var b in batches) Destroy(b.mesh);
            batches.Clear();
            if (light != null) Destroy(light);
            file = null;
        }

        IEnumerator Build(byte[] data)
        {
            file = new RingFile(data);
            data = null;
            Lay(file);
            Sorted.corner = new Corner[65536]; Sorted.number = new int[1 << 18];
            float all = 0f, done = 0f;
            foreach (var b in file.blocks) all += b.size;
            void Did(float bytes) { done += bytes; Progress = Mathf.Lerp(Fetched, 0.99f, done / all); }
            yield return null;

            light = Picture("Light", file.lightWidth, file.lightHeight, 3, to =>
            {
                foreach (var b in file.blocks) if (b.kind == RingBlock.Light) { file.Bytes(b).AsSpan(0, b.size).CopyTo(to.Slice(b.a)); Did(b.size); }
            });
            yield return null;
            file.Find(RingBlock.Crowns, out var crown);
            var crowns = Picture("Crowns", crown.a, crown.b, 1, to => file.Bytes(crown).AsSpan(0, crown.size).CopyTo(to));
            Did(crown.size);
            yield return null;
            file.Find(RingBlock.Floor, out var f);
            var floor = Floor(f);
            Look(file.looks, f.b);
            Did(f.size);
            file.Find(RingBlock.CarSun, out var s);
            SunOnCar(file.Bytes(s).AsSpan(0, s.size).ToArray(), s.a, s.b);
            Did(s.size);
            yield return null;
            file.Find(RingBlock.PassingFar, out var d);
            var distances = new Texture2D(d.a, d.b, TextureFormat.R8, false, true) { name = "PassingFar", filterMode = FilterMode.Bilinear };
            file.Bytes(d).AsSpan(0, d.size).CopyTo(distances.GetRawTextureData<byte>().AsSpan());
            distances.Apply(false, true);
            Passing(Sheet(RingBlock.PassingSheet, TextureFormat.ASTC_8x8, true, 1), distances, d.c);
            Did(d.size);
            yield return null;

            const string town = TownWorld.Folder;
            var ground = Paint(Folder + "RingGround", null, light, 1f);
            ground.SetTexture("_Surfaces", Resources.Load<Texture2DArray>(town + "surfaces"));
            ground.SetTexture("_Reliefs", Resources.Load<Texture2DArray>(town + "surfaces-relief"));
            ground.SetTexture("_Water", floor);
            var things = Paint(town + "Town", Sheet(RingBlock.ThingsSheet, TextureFormat.ASTC_6x6, true, 8), light, 1f);
            things.SetTexture("_Relief", Sheet(RingBlock.ThingsRelief, TextureFormat.ASTC_6x6, false, 8));
            yield return null;
            var houses = Paint(town + "Town", Resources.Load<Texture2D>(town + "atlas"), light, 1f);
            houses.SetTexture("_Relief", Resources.Load<Texture2D>(town + "atlas-relief"));
            var leaf = Sheet(RingBlock.LeafSheet, TextureFormat.ASTC_6x6, true, 2);
            var nets = Paint(town + "TownLeaf", leaf, light, 1f);
            yield return null;
            var letters = Sheet(RingBlock.PaintSheet, TextureFormat.ASTC_6x6, false, 8);
            letters.wrapMode = TextureWrapMode.Clamp;
            var paint = Paint(Folder + "RingPaint", letters, light, 1f);
            foreach (string name in new[] { "_Surfaces", "_Reliefs", "_Water" }) paint.SetTexture(name, ground.GetTexture(name)); // the road shows through
            var pictures = Sheet(RingBlock.TreeSheet, TextureFormat.ASTC_5x5, false, 2);
            pictures.wrapMode = TextureWrapMode.Clamp;
            var far = Paint(town + "TownTree", pictures, null, 1f);
            yield return null;

            var m = new TownMesh();
            foreach (var (kind, how) in new[] { (RingBlock.Things, things), (RingBlock.Houses, houses), (RingBlock.Ground, ground), (RingBlock.Paint, paint), (RingBlock.Nets, nets) })
            {
                int corners = 0, triangles = 0, coarse = 0;
                foreach (var b in file.blocks) if (b.kind == kind) { corners += b.a; triangles += b.b; coarse += b.c; }
                if (corners == 0) continue;
                bool tall = kind == RingBlock.Houses;
                var o = new Sorted(how.name, corners, triangles, coarse, file.pieces + (tall || kind == RingBlock.Ground ? 1 : 0));
                foreach (var b in file.blocks)
                {
                    if (b.kind != kind) continue;
                    o.Add(m, file.Unpack(b, m));
                    Did(b.size);
                    yield return null;
                }
                if (kind == RingBlock.Ground) Finish(o, how, (file.closeAhead, file.groundAhead), (file.closeAll, file.groundAll));
                else if (kind == RingBlock.Paint) Finish(o, how, (file.closeAhead, null), (file.closeAll, null));
                else if (tall) Finish(o, how, (file.woodsAhead, null), (file.woodsAll, null));
                else Finish(o, how, (file.thingsAhead, null), (file.thingsAll, null));
                yield return null;
            }

            // trees: far away pictures of themselves, near the camera models
            var stand = new Sorted(far.name, file.trees.Length * 4, file.trees.Length * 2, 0, file.pieces);
            for (int p = 0; p < file.pieces;)
            {
                int first = p;
                p = file.Pictures(first, pictures.width, pictures.height, Tall, m);
                stand.Add(m, first);
                yield return null;
            }
            Finish(stand, far, (file.woodsAhead, null), (file.woodsAll, null));
            yield return null;
            Plant(m, leaf, crowns, (float)crown.c / crown.b);
            yield return null;

            var lawns = file.Lawns();
            if (lawns != null) Grow(lawns);
            yield return null;
            var shade = file.Beams();
            if (shade != null) Shine(shade);
            file.Close();
            Sorted.corner = null; Sorted.number = null;
            ready = true;
        }

        /// <summary>
        /// A picture out of the file, with all its smaller copies, in the form in which phones read it (tools/build-ring/squeeze.py).
        /// Where the graphics card doesn't know that form, Unity unpacks it.
        /// </summary>
        /// <param name="colours">It holds colours as screens show them; otherwise plain numbers.</param>
        /// <param name="sharp">How sharp it stays when it is seen at a flat angle.</param>
        Texture2D Sheet(RingBlock kind, TextureFormat format, bool colours, int sharp)
        {
            if (!file.Find(kind, out var b)) throw new FormatException("no " + kind);
            var o = new Texture2D(b.a, b.b, format, b.c, !colours) { name = kind.ToString(), wrapMode = TextureWrapMode.Repeat, filterMode = FilterMode.Trilinear, anisoLevel = sharp };
            o.LoadRawTextureData(file.Bytes(b).AsSpan(0, b.size).ToArray());
            o.Apply(false, true);
            return o;
        }

        /// <summary>How wet and how worn the track is and where grass grows beside it: laid out like the light map, a quarter as fine.</summary>
        Texture2D Floor(in RingFile.Block b)
        {
            var o = new Texture2D(b.a, b.b, TextureFormat.RGBA32, false, true) { name = "Floor", wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear };
            var from = file.Bytes(b); var to = o.GetRawTextureData<byte>().AsSpan();
            int n = b.a * b.b;
            for (int k = 0; k < 4; k++)
                for (int i = 0; i < n; i++) to[i * 4 + k] = k < b.c ? from[k * n + i] : (byte)255;
            o.Apply(false, true);
            return o;
        }

        /// <summary>A mesh whose triangles are sorted by pieces of the lap. It is filled block by block, as the file has them.</summary>
        sealed class Sorted
        {
            /// <summary>To work on; only there while the ring is built.</summary>
            public static Corner[] corner;
            public static int[] number;

            public readonly Mesh mesh;
            public readonly int corners;
            /// <summary>Per piece the first of its numbers, and the end; likewise in the coarse version, which comes after everything else.</summary>
            public readonly int[] start, coarseStart;
            public readonly Bounds[] boxes;
            readonly bool coarse;
            int cornersDone;

            public Sorted(string name, int corners, int triangles, int coarseTriangles, int pieces)
            {
                mesh = new Mesh { name = name };
                this.corners = corners;
                mesh.SetVertexBufferParams(corners, Layout);
                mesh.SetIndexBufferParams(3 * (triangles + coarseTriangles), IndexFormat.UInt32);
                start = new int[pieces + 1]; boxes = new Bounds[pieces];
                coarse = coarseTriangles > 0;
                if (!coarse) return;
                coarseStart = new int[pieces + 1];
                coarseStart[0] = 3 * triangles;
            }

            /// <param name="first">The piece to which the first patch of the mesh belongs. Blocks come one after another.</param>
            public void Add(TownMesh m, int first)
            {
                Copy(m, corner);
                mesh.SetVertexBufferData(corner, 0, cornersDone, m.corners, 0, Quick);
                int at = start[first];
                Put(m.triangles, m.indices, at);
                for (int p = 0; p < m.patches; p++)
                {
                    int next = at + 3 * m.size[p];
                    start[first + p + 1] = next;
                    boxes[first + p] = Box(m, at - start[first], next - at);
                    at = next;
                }
                for (int p = first + m.patches + 1; p < start.Length; p++) start[p] = at; // until the next block says otherwise
                if (coarse)
                {
                    at = coarseStart[first];
                    Put(m.coarse, m.coarseIndices, at);
                    for (int p = 0; p < m.patches; p++) coarseStart[first + p + 1] = at += 3 * m.coarseSize[p];
                    for (int p = first + m.patches + 1; p < coarseStart.Length; p++) coarseStart[p] = at;
                }
                cornersDone += m.corners;
            }

            void Put(ushort[] from, int n, int at)
            {
                if (number.Length < n) number = new int[n];
                for (int i = 0; i < n; i += 3) // with y and z swapped, triangles turn the other way round
                {
                    number[i] = cornersDone + from[i]; number[i + 1] = cornersDone + from[i + 2]; number[i + 2] = cornersDone + from[i + 1];
                }
                mesh.SetIndexBufferData(number, 0, at, n, Quick);
            }

            static Bounds Box(TownMesh m, int from, int n)
            {
                if (n == 0) return default;
                int x0 = int.MaxValue, y0 = x0, z0 = x0, x1 = int.MinValue, y1 = x1, z1 = x1;
                for (int i = from; i < from + n; i++)
                {
                    int c = m.triangles[i], x = m.x[c], y = m.y[c], z = m.z[c];
                    if (x < x0) x0 = x; if (x > x1) x1 = x;
                    if (y < y0) y0 = y; if (y > y1) y1 = y;
                    if (z < z0) z0 = z; if (z > z1) z1 = z;
                }
                var o = new Bounds();
                o.SetMinMax(new Vector3(x0, z0, y0) * TownFile.Step, new Vector3(x1, z1, y1) * TownFile.Step);
                return o;
            }
        }

        /// <summary>What is drawn of a mesh, ahead of the camera and all around it; second: in its coarse version.</summary>
        void Finish(Sorted o, Material how, (RingFile.Runs fine, RingFile.Runs coarse) ahead, (RingFile.Runs fine, RingFile.Runs coarse) all)
        {
            var parts = new PieceParts();
            PieceParts.List Add((RingFile.Runs fine, RingFile.Runs coarse) see)
            {
                if (see.coarse == null) return parts.Add(file.pieces, (see.fine, o.start));
                var coarse = new int[file.pieces + 1]; // the country far around has none
                Array.Copy(o.coarseStart, coarse, coarse.Length);
                return parts.Add(file.pieces, (see.fine, o.start), (see.coarse, coarse));
            }
            var b = new Batch { mesh = o.mesh, ahead = Add(ahead), all = Add(all), mirror = how.FindPass("Mirror") };
            int n = parts.parts.Count;
            b.boxes = new Bounds[n];
            var cut = new SubMeshDescriptor[n];
            var whole = new Bounds();
            for (int i = 0; i < n; i++)
            {
                var p = parts.parts[i]; var box = new Bounds(); bool any = false;
                for (int k = p.first; k < p.end; k++)
                {
                    if (o.start[k + 1] == o.start[k]) continue;
                    if (any) box.Encapsulate(o.boxes[k]); else box = o.boxes[k];
                    any = true;
                }
                box.Expand(80f); // pictures of trees stand on one point; and the coarse ground is not where the fine is
                b.boxes[i] = box;
                if (i == 0) whole = box; else whole.Encapsulate(box);
                cut[i] = new SubMeshDescriptor(p.from, p.count) { bounds = box, firstVertex = 0, vertexCount = o.corners };
            }
            b.mesh.SetSubMeshes(cut, Quick);
            b.mesh.bounds = whole;
            b.mesh.UploadMeshData(true); // the graphics card has it now
            b.how = How(how, whole);
            batches.Add(b);
        }

        /// <summary>The models of the trees near the camera, and the picture that says where all trees stand.</summary>
        void Plant(TownMesh m, Texture leaf, Texture crowns, float crown)
        {
            var texels = file.TreeTexels(out int high);
            var stand = new Texture2D(RingFile.TreeRow, high, TextureFormat.RGBAFloat, false, true) { name = "Trees", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
            stand.SetPixelData(texels, 0);
            stand.Apply(false, true);
            var look = Paint(Folder + "RingTree", leaf, crowns, TownFile.UvScale(TownBlock.Shape));
            look.SetTexture("_RingTrees", stand);
            look.SetFloat("_RingCrown", crown);
            treeMirror = look.FindPass("Mirror");
            trees = How(look, default);
            var corner = new Corner[65536];
            for (int k = 0; k < shapes.Length; k++)
            {
                file.Shape(k, m);
                Copy(m, corner);
                var mesh = shapes[k] = new Mesh { name = "Tree " + k };
                mesh.SetVertexBufferParams(m.corners, Layout);
                mesh.SetVertexBufferData(corner, 0, 0, m.corners, 0, Quick);
                mesh.SetIndexBufferParams(m.indices, IndexFormat.UInt16);
                mesh.SetIndexBufferData(m.triangles, 0, 0, m.indices, Quick);
                mesh.SetSubMesh(0, new SubMeshDescriptor(0, m.indices) { firstVertex = 0, vertexCount = m.corners }, Quick);
                mesh.bounds = new Bounds(new Vector3(0f, 32f, 0f), Vector3.one * 100f);
                mesh.UploadMeshData(true);
                near[k] = new float[PerDraw * Draws];
                for (int d = 0; d < Draws; d++) { var b = blocks[k * Draws + d] = new MaterialPropertyBlock(); b.SetVectorArray(ListId, packed); }
            }
        }

        // ------------------------------------------------------------------------------------
        // Drawing

        /// <summary>Trees drawn as models in the last frame (for tests).</summary>
        public int NearTrees { get; private set; }

        protected override int Draw(int metre, bool everything, bool mirrored)
        {
            int piece = metre / file.piece;
            foreach (var b in batches)
            {
                var see = everything ? b.all : b.ahead;
                for (int i = see.from[piece]; i < see.from[piece + 1]; i++) { int k = see.part[i]; Draw(ref b.how, b.mesh, k, b.boxes[k], b.mirror, mirrored); }
            }
            file.Near(metre, Grass.Sees(view), everything, near, nears);
            NearTrees = 0;
            trees.worldBounds = new Bounds(view.transform.position, Vector3.one * 1200f);
            for (int k = 0; k < shapes.Length; k++)
                for (int d = 0; d * PerDraw < nears[k]; d++)
                {
                    int from = d * PerDraw, some = Mathf.Min(PerDraw, nears[k] - from);
                    var list = near[k]; var block = blocks[k * Draws + d];
                    for (int i = 0; i < some; i += 4) packed[i / 4] = new Vector4(list[from + i], list[from + i + 1], list[from + i + 2], list[from + i + 3]);
                    block.SetVectorArray(ListId, packed);
                    trees.matProps = block;
                    Graphics.RenderMeshPrimitives(trees, shapes[k], 0, some);
                    if (mirrored) mirror.DrawMany(shapes[k], some, trees.material, treeMirror, block);
                    NearTrees += some;
                }
            return piece;
        }
    }
}
