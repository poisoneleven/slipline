using System;
using System.Collections;
using System.Collections.Generic;
using Slipline.Core;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// The town around the road: ground, houses, gardens and trees from the file made by tools/build-town. It is built once,
    /// while the game loads, and stays for all runs. How it is drawn: <see cref="RoadWorld"/>. Everything that is drawn in the
    /// same way lies in one to four large meshes, whose triangles are listed chapter by chapter, so that a frame needs about
    /// fifteen draw calls for the whole town. Many houses wear the pictures that street photos show of them. Those are large, so
    /// they are fetched while one can play already (<see cref="Sharpen"/>); until then, small copies of them are seen.
    /// </summary>
    [DefaultExecutionOrder(1000)] // after the camera has moved
    public sealed class TownWorld : RoadWorld
    {
        public const string Folder = "Slipline/Town/";
        /// <summary>Corners in one mesh, at most, and how many blocks of the file that can be.</summary>
        const int Most = 4 * 65536, Blocks = 4;
        /// <summary>Barriers are drawn from this far away (m).</summary>
        const float GateRange = 350f;
        const int Tall = 128; // of the pictures of the trees (foliage.py)

        /// <summary>Who made the map data; has to be shown in the game.</summary>
        public string Notes => file.notes;

        /// <summary>Things that are drawn in one go: a mesh with two lists of triangles for each chapter, ahead and all.</summary>
        class Batch
        {
            public Mesh mesh;
            public RenderParams how;
            public int mirror;         // the pass of its shader for the picture that the wet road mirrors
            public int[] ahead, all;   // number of indices per chapter
            public Bounds[] boxes;     // per chapter: ahead, all
        }

        /// <summary>Walls whose pictures are on the same page.</summary>
        class Front
        {
            public int page;
            public Batch walls;
            public Material how;
            public bool sharp; // the picture is there in full
        }

        TownFile file;
        readonly List<Batch> batches = new List<Batch>();
        readonly List<Front> fronts = new List<Front>();
        Batch gates, horizon;
        bool[] closed;

        public static TownWorld Create(RoadMirror mirror)
        {
            var world = new GameObject("Town").AddComponent<TownWorld>();
            world.mirror = mirror;
            world.Open();
            return world;
        }

        void Open()
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var asset = Resources.Load<TextAsset>(Folder + "town");
            file = new TownFile(asset.bytes);
            Resources.UnloadAsset(asset);
            Lay(file);
            closed = new bool[file.gates.Length];
            long read = clock.ElapsedMilliseconds;

            light = Picture(TownBlock.Light, 3);
            var crowns = Picture(TownBlock.Crowns, 1);
            long lit = clock.ElapsedMilliseconds;

            var atlas = Resources.Load<Texture2D>(Folder + "atlas");
            var leaf = Resources.Load<Texture2D>(Folder + "leaf");
            var trees = Resources.Load<Texture2D>(Folder + "trees");
            var ground = Look("TownGround", null, light, TownBlock.Ground);
            ground.SetTexture("_Surfaces", Resources.Load<Texture2DArray>(Folder + "surfaces"));
            ground.SetTexture("_Reliefs", Resources.Load<Texture2DArray>(Folder + "surfaces-relief"));
            var water = Resources.Load<Texture2D>(Folder + "water");
            ground.SetTexture("_Water", water);
            Look(file.looks, water.height);
            var houses = Look("Town", atlas, light, TownBlock.Houses);
            var barrier = Look("TownBarrier", atlas, light, TownBlock.Closed);
            var relief = Resources.Load<Texture2D>(Folder + "atlas-relief");
            houses.SetTexture("_Relief", relief); barrier.SetTexture("_Relief", relief);
            var leaves = Look("TownLeaf", leaf, crowns, TownBlock.Hedges);
            var far = Look("TownTree", trees, null, TownBlock.Profile);

            var lists = new ChapterLists(file.chapters);
            var parts = new TownMesh[Blocks]; var first = new int[Blocks];
            for (int i = 0; i < Blocks; i++) parts[i] = new TownMesh();
            foreach (var (kind, how) in new[] { (TownBlock.Houses, houses), (TownBlock.Ground, ground), (TownBlock.Closed, barrier), (TownBlock.Hedges, leaves) })
            {
                int n = 0, corners = 0;
                foreach (var b in file.blocks)
                {
                    if (b.kind != kind) continue;
                    if (n == Blocks) { batches.Add(Build(parts, first, n, corners, lists, how)); n = corners = 0; }
                    file.Unpack(b, parts[n]);
                    first[n] = corners; corners += parts[n++].corners;
                }
                if (n > 0) batches.Add(Build(parts, first, n, corners, lists, how));
            }
            foreach (var b in file.blocks)
            {
                if (b.kind != TownBlock.Fronts) continue;
                file.Unpack(b, parts[0]); first[0] = 0;
                int page = parts[0].kind[0];
                var look = Look("TownFront", null, light, TownBlock.Fronts);
                var walls = Build(parts, first, 1, parts[0].corners, lists, look);
                look.SetTexture("_BaseMap", Page(file.pageSide, file.pageCopies, to => file.SmallPage(page).CopyTo(to.AsSpan())));
                batches.Add(walls);
                fronts.Add(new Front { page = page, walls = walls, how = look });
            }
            for (int g = 0; g + 1 < file.woodsTree.Length; g += Blocks)
            {
                int n = 0, corners = 0;
                for (; n < Blocks && g + n + 1 < file.woodsTree.Length; n++) { file.Plant(g + n, parts[n]); first[n] = corners; corners += parts[n].corners; }
                batches.Add(Build(parts, first, n, corners, lists, leaves));
            }
            file.Pictures(trees.width, Tall, parts[0]); first[0] = 0;
            batches.Add(Build(parts, first, 1, parts[0].corners, lists, far));
            BuildGates(parts[0], barrier);
            BuildHorizon(parts[0]);
            foreach (var b in file.blocks)
                if (b.kind == TownBlock.CarSun) SunOnCar(file.Bytes(b).AsSpan(0, b.size).ToArray(), (int)b.a, (int)b.b);
            Passing(Resources.Load<Texture2D>(Folder + "beside"), Resources.Load<Texture2D>(Folder + "beside-far"), LapFile.BesideTown);
            var lawns = Resources.Load<TextAsset>(Folder + "grass");
            Grow(lawns.bytes);
            Resources.UnloadAsset(lawns);
            var shade = Resources.Load<TextAsset>(Folder + "air");
            Shine(shade.bytes);
            Resources.UnloadAsset(shade);
            file.Close();
            ready = true;
            OnEnable();
            Debug.Log($"Slipline: town ready in {clock.ElapsedMilliseconds} ms (file {read}, light {lit - read}, {batches.Count} batches {clock.ElapsedMilliseconds - lit}); light map {light.width} x {light.height} {light.format}");
        }

        static Material Look(string shader, Texture texture, Texture light, TownBlock kind) => Paint(Folder + shader, texture, light, TownFile.UvScale(kind));

        // ------------------------------------------------------------------------------------
        // Building

        Texture2D Picture(TownBlock kind, int levels)
        {
            int width = 0, height = 0;
            foreach (var b in file.blocks) if (b.kind == TownBlock.Crowns) { width = (int)b.a; height = (int)b.b; }
            if (kind == TownBlock.Light) { width = file.lightWidth; height = file.lightHeight; }
            return Picture(kind.ToString(), width, height, levels, all =>
            {
                foreach (var b in file.blocks)
                    if (b.kind == kind) file.Bytes(b).AsSpan(0, b.size).CopyTo(all.Slice(kind == TownBlock.Light ? (int)b.a : 0));
            });
        }

        /// <summary>Makes a mesh of a few blocks.</summary>
        Batch Build(TownMesh[] parts, int[] first, int n, int corners, ChapterLists lists, Material how)
        {
            lists.Build(parts, first, n);
            var all = Mesh.AllocateWritableMeshData(1);
            var data = all[0];
            data.SetVertexBufferParams(corners, Layout);
            var to = data.GetVertexData<Corner>().AsSpan();
            for (int q = 0; q < n; q++) Copy(parts[q], to.Slice(first[q]));
            data.SetIndexBufferParams(lists.total, IndexFormat.UInt32);
            Turn(lists.indices, lists.total, data.GetIndexData<int>().AsSpan());

            int chapters = file.chapters;
            var o = new Batch { ahead = (int[])lists.ahead.Clone(), all = (int[])lists.count.Clone(), boxes = new Bounds[chapters * 2] };
            data.subMeshCount = chapters * 2;
            var whole = new Bounds(); bool any = false;
            for (int c = 0; c < chapters; c++)
                for (int k = 0; k < 2; k++)
                {
                    int count = k == 0 ? lists.ahead[c] : lists.count[c];
                    var box = count == 0 ? new Bounds() : Box(lists.box, c * 12 + k * 6);
                    o.boxes[c * 2 + k] = box;
                    if (count > 0) { if (any) whole.Encapsulate(box); else whole = box; any = true; }
                    data.SetSubMesh(c * 2 + k, new SubMeshDescriptor(lists.first[c], count) { bounds = box, firstVertex = 0, vertexCount = corners }, Quick);
                }
            Finish(o, all, how, whole);
            return o;
        }

        static void Turn(int[] from, int n, Span<int> to)
        {
            for (int i = 0; i < n; i += 3) { to[i] = from[i]; to[i + 1] = from[i + 2]; to[i + 2] = from[i + 1]; }
        }

        /// <summary>A box of the file, with room for the wind and for pictures of trees, which stand on one point.</summary>
        static Bounds Box(int[] b, int i)
        {
            var box = new Bounds();
            box.SetMinMax(new Vector3(b[i], b[i + 2], b[i + 1]) * TownFile.Step, new Vector3(b[i + 3], b[i + 5], b[i + 4]) * TownFile.Step);
            box.Expand(1f);
            return box;
        }

        void Finish(Batch o, Mesh.MeshDataArray all, Material how, Bounds whole)
        {
            o.mesh = new Mesh { name = how.name };
            Mesh.ApplyAndDisposeWritableMeshData(all, o.mesh, Quick);
            o.mesh.bounds = whole;
            o.mesh.UploadMeshData(true); // the graphics card has it now
            o.mirror = how.FindPass("Mirror");
            o.how = How(how, whole);
        }

        /// <summary>A mesh without chapters: a list of triangles for each of its parts.</summary>
        Batch Plain(TownMesh m, Material how, int parts, Func<int, (int first, int count)> part)
        {
            var all = Mesh.AllocateWritableMeshData(1);
            var data = all[0];
            data.SetVertexBufferParams(m.corners, Layout);
            Copy(m, data.GetVertexData<Corner>().AsSpan());
            data.SetIndexBufferParams(m.indices, IndexFormat.UInt16);
            var to = data.GetIndexData<ushort>();
            for (int i = 0; i < m.indices; i += 3) { to[i] = m.triangles[i]; to[i + 1] = m.triangles[i + 2]; to[i + 2] = m.triangles[i + 1]; }
            var o = new Batch { all = new int[parts], boxes = new Bounds[parts] };
            data.subMeshCount = parts;
            for (int k = 0; k < parts; k++)
            {
                var (start, count) = part(k);
                Vector3 lo = Vector3.one * float.MaxValue, hi = -lo;
                for (int i = start; i < start + count; i++)
                {
                    int c = m.triangles[i]; var p = new Vector3(m.x[c], m.z[c], m.y[c]) * TownFile.Step;
                    lo = Vector3.Min(lo, p); hi = Vector3.Max(hi, p);
                }
                o.boxes[k].SetMinMax(lo, hi);
                o.all[k] = count;
                data.SetSubMesh(k, new SubMeshDescriptor(start, count) { bounds = o.boxes[k], firstVertex = 0, vertexCount = m.corners }, Quick);
            }
            Finish(o, all, how, new Bounds(Vector3.zero, Vector3.one * 20000f));
            return o;
        }

        void BuildGates(TownMesh m, Material how)
        {
            if (file.gates.Length == 0) return; // no street is used twice
            foreach (var b in file.blocks) if (b.kind == TownBlock.Barriers) file.Unpack(b, m);
            gates = Plain(m, how, file.gates.Length, i => (file.gates[i].first, file.gates[i].count));
        }

        /// <summary>Hills and towers far beyond the town. The shader moves them along with the camera.</summary>
        void BuildHorizon(TownMesh m)
        {
            foreach (var b in file.blocks) if (b.kind == TownBlock.Horizon) file.Unpack(b, m);
            horizon = Plain(m, new Material(Resources.Load<Shader>(Folder + "Horizon")) { name = "Horizon" }, 1, i => (0, m.indices));
        }

        // ------------------------------------------------------------------------------------
        // The photographs of the house fronts

        /// <summary>Pages of photographs that are there in full, and how many there are (for tests).</summary>
        public (int there, int all) Pages { get { int n = 0; foreach (var f in fronts) if (f.sharp) n++; return (n, fronts.Count); } }

        /// <summary>A page of pictures with its ever smaller copies, as phones read it. Where the graphics card doesn't know that form, Unity unpacks it.</summary>
        static Texture2D Page(int side, int copies, Action<NativeArray<byte>> fill)
        {
            var o = new Texture2D(side, side, TextureFormat.ASTC_6x6, copies, false) { name = "Fronts", wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Trilinear, anisoLevel = 8 };
            fill(o.GetRawTextureData<byte>());
            o.Apply(false, true);
            return o;
        }

        /// <summary>
        /// Fetches the pictures in full, page after page: first the one that is needed next along the lap. Runs on an object that is
        /// active, unlike this one while another map is on the screen; then it waits.
        /// </summary>
        public IEnumerator Sharpen()
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            // cards that don't know the form get the pages half as fine, or they would need six times the memory
            int skip = SystemInfo.SupportsTextureFormat(TextureFormat.ASTC_6x6) ? 0 : 1, failed = 0;
            for (var f = Next(); f != null; f = Next())
            {
                while (!isActiveAndEnabled) yield return null;
                f = Next();
                var page = file.pages[f.page];
                string url = Application.streamingAssetsPath + "/" + TownFile.PageFile(f.page);
                // the number behind the address makes sure that no browser takes an older file for the right one
                url = url.Contains("://") ? url + "?v=" + page.stamp.ToString("x8") : "file://" + url;
                using (var get = UnityWebRequest.Get(url))
                {
                    yield return get.SendWebRequest();
                    if (get.result == UnityWebRequest.Result.Success && get.downloadHandler.nativeData.Length == page.bytes)
                    {
                        int side = file.pageSide << TownFile.Halved, copies = file.pageCopies + TownFile.Halved, start = TownFile.PageBytes(side, skip);
                        var before = f.how.GetTexture("_BaseMap");
                        var there = get.downloadHandler;
                        f.how.SetTexture("_BaseMap", Page(side >> skip, copies - skip, to => { if (skip == 0) there.nativeData.CopyTo(to); else there.data.AsSpan(start).CopyTo(to.AsSpan()); }));
                        Destroy(before);
                        f.sharp = true;
                        failed = 0;
                    }
                    else Debug.LogWarning($"Slipline: page {f.page} of the house fronts could not be fetched ({get.error ?? "wrong size"}).");
                }
                if (f.sharp) yield return null;
                else yield return new WaitForSecondsRealtime(Mathf.Min(60f, 2f * ++failed)); // no connection, perhaps: later again
            }
            Debug.Log($"Slipline: {fronts.Count} pages of house fronts there after {clock.ElapsedMilliseconds} ms");
        }

        /// <summary>The page to be fetched next: seen from the chapter where the car is, or from the next ones along the lap.</summary>
        Front Next()
        {
            int here = file.ChapterAt(at);
            for (int d = 0; d < file.chapters; d++)
                foreach (var f in fronts) if (!f.sharp && f.walls.all[(here + d) % file.chapters] > 0) return f;
            return null;
        }

        // ------------------------------------------------------------------------------------
        // Drawing

        /// <summary>Tells where on the lap the car is, and closes the streets that the lap does not take there.</summary>
        public override void LookFrom(float s)
        {
            base.LookFrom(s);
            for (int i = 0; i < closed.Length; i++)
            {
                var g = file.gates[i];
                closed[i] = Road.InLap(at - g.from) <= Road.InLap(g.to - g.from);
            }
        }

        protected override int Draw(int metre, bool everything, bool mirrored)
        {
            int chapter = file.ChapterAt(metre), list = chapter * 2 + (everything ? 1 : 0);
            foreach (var b in batches)
                if ((everything ? b.all : b.ahead)[chapter] > 0) Draw(ref b.how, b.mesh, list, b.boxes[list], b.mirror, mirrored);
            var eye = view.transform.position;
            for (int i = 0; i < closed.Length; i++)
                if (closed[i] && gates.boxes[i].SqrDistance(eye) <= GateRange * GateRange) Draw(ref gates.how, gates.mesh, i, gates.boxes[i], gates.mirror, mirrored);
            return chapter;
        }

        protected override void DrawFar(Vector3 eye)
        {
            horizon.how.worldBounds = new Bounds(eye, Vector3.one * 1000f); // always in view
            Graphics.RenderMesh(horizon.how, horizon.mesh, 0, Matrix4x4.identity);
        }
    }
}
