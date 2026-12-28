using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Slipline.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// The town around the road: ground, houses, gardens and trees from the file made by tools/build-town. It is built once,
    /// while the game loads, and stays for all runs.
    ///
    /// Drawing is kept cheap for phones. The lap is divided into chapters of 64 m, and the file says what can be seen from
    /// anywhere in each of them; nothing else is drawn (occlusion culling), and of that only what lies ahead while the camera
    /// looks along the road (frustum culling). Everything that is drawn in the same way lies in one to four large meshes, whose
    /// triangles are listed chapter by chapter, so that a frame needs about fifteen draw calls for the whole town (batching).
    /// Trees turn into pictures of themselves in the distance (level of detail, impostors). The sun's shadows and the light
    /// that falls in from all around were worked out beforehand (light baking); only the car casts a shadow of its own.
    /// The wet road mirrors all that (planar reflections): it is drawn a second time by <see cref="RoadMirror"/>. In front of
    /// everything lies the light in the air (volumetric light): <see cref="SunAir"/>.
    /// While driving, nothing is built, copied or thrown away.
    /// </summary>
    [DefaultExecutionOrder(1000)] // after the camera has moved
    public sealed class TownWorld : MonoBehaviour
    {
        public const string Folder = "Slipline/Town/";
        /// <summary>Corners in one mesh, at most, and how many blocks of the file that can be.</summary>
        const int Most = 4 * 65536, Blocks = 4;
        /// <summary>Barriers are drawn from this far away (m).</summary>
        const float GateRange = 350f;
        /// <summary>A little less than what the file counts as "ahead": degrees to the side of the way the road goes.</summary>
        const float Ahead = 67f;
        const int Views = 8, Tall = 128; // of the pictures of the trees (foliage.py)

        public TownRoad Road { get; private set; }
        /// <summary>Who made the map data; has to be shown in the game.</summary>
        public string Notes => file.notes;
        /// <summary>The camera the town is drawn for.</summary>
        public Camera view;
        /// <summary>Draws what is behind the camera, too, for this many frames: something is taking a picture all around.</summary>
        public int allAround;
        /// <summary>What was drawn in the last frame (for tests).</summary>
        public int Chapter { get; private set; }
        public bool All { get; private set; }

        /// <summary>Things that are drawn in one go: a mesh with two lists of triangles for each chapter, ahead and all.</summary>
        class Batch
        {
            public Mesh mesh;
            public RenderParams how;
            public int mirror;         // the pass of its shader for the picture that the wet road mirrors
            public int[] ahead, all;   // number of indices per chapter
            public Bounds[] boxes;     // per chapter: ahead, all
        }

        TownFile file;
        readonly List<Batch> batches = new List<Batch>();
        Batch gates, horizon;
        Grass grass;
        bool[] closed;
        float at; // metre of the lap where the car is
        Vector3 car, road = Vector3.up; // where the car stands, and the way the road faces there
        readonly RoadMirror mirror = new RoadMirror();
        /// <summary>What else the wet road mirrors: the car draws itself into the picture.</summary>
        public Action<RoadMirror> alsoMirrored;
        /// <summary>How large the picture is that the road mirrors, compared with the screen (0: none, only the sky).</summary>
        public float MirrorScale { set => mirror.Scale = value; }
        /// <summary>Draw calls and size of that picture in the last frame (for tests).</summary>
        public (int calls, Vector2Int size) Mirrored => (mirror.Calls, mirror.Size);
        SunAir air;
        bool beams = true;
        /// <summary>Beams of the sun in the air: they go with the quality of the graphics.</summary>
        public bool Beams { set { beams = value; if (air != null) air.On = value; } }
        /// <summary>Tiles of the air around the camera whose shade is known (for tests).</summary>
        public int KnownAir => air.On ? air.Known : 0;
        static readonly int StripId = Shader.PropertyToID("_TownStrip"), StripAtId = Shader.PropertyToID("_TownStripAt"), StripWayId = Shader.PropertyToID("_TownStripWay");

        /// <summary>A corner as the graphics card gets it.</summary>
        [StructLayout(LayoutKind.Sequential)]
        struct Corner
        {
            public float x, y, z;
            public sbyte nx, ny, nz, kind;
            public byte r, g, b, a;
            public ushort u, v, mu, mv;
            public byte lr, lg, lb, la;
        }

        static readonly VertexAttributeDescriptor[] Layout =
        {
            new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.Float32, 3),
            new VertexAttributeDescriptor(VertexAttribute.Normal, VertexAttributeFormat.SNorm8, 4),
            new VertexAttributeDescriptor(VertexAttribute.Color, VertexAttributeFormat.UNorm8, 4),
            new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.UNorm16, 4),
            new VertexAttributeDescriptor(VertexAttribute.TexCoord1, VertexAttributeFormat.UNorm8, 4),
        };

        const MeshUpdateFlags Quick = MeshUpdateFlags.DontRecalculateBounds | MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontNotifyMeshUsers;

        public static TownWorld Create()
        {
            var world = new GameObject("Town").AddComponent<TownWorld>();
            world.Open();
            return world;
        }

        void Open()
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            var asset = Resources.Load<TextAsset>(Folder + "town");
            file = new TownFile(asset.bytes);
            Resources.UnloadAsset(asset);
            Road = new TownRoad(file);
            closed = new bool[file.gates.Length];
            long read = clock.ElapsedMilliseconds;

            var light = Picture(TownBlock.Light, 3);
            var crowns = Picture(TownBlock.Crowns, 1);
            Shader.SetGlobalTexture("_TownLight", light); // for the car, see ShadeCar
            long lit = clock.ElapsedMilliseconds;

            var atlas = Resources.Load<Texture2D>(Folder + "atlas");
            var leaf = Resources.Load<Texture2D>(Folder + "leaf");
            var trees = Resources.Load<Texture2D>(Folder + "trees");
            var ground = Look("TownGround", null, light, TownBlock.Ground);
            ground.SetTexture("_Surfaces", Resources.Load<Texture2DArray>(Folder + "surfaces"));
            ground.SetTexture("_Reliefs", Resources.Load<Texture2DArray>(Folder + "surfaces-relief"));
            var water = Resources.Load<Texture2D>(Folder + "water"); // four texels of the light map to one of its own
            ground.SetTexture("_Water", water);
            Shader.SetGlobalVector("_WaterLies", new Vector4(1f, light.height / (4f * water.height), 0f, 0f));
            var houses = Look("Town", atlas, light, TownBlock.Houses);
            var barrier = Look("TownBarrier", atlas, light, TownBlock.Closed);
            var relief = Resources.Load<Texture2D>(Folder + "atlas-relief");
            houses.SetTexture("_Relief", relief); barrier.SetTexture("_Relief", relief);
            var leaves = Look("TownLeaf", leaf, crowns, TownBlock.Hedges);
            var far = Look("TownTree", trees, null, TownBlock.Profile);
            var barks = new Vector4[TownFile.Kinds]; var greens = new Vector4[TownFile.Kinds];
            for (int i = 0; i < TownFile.Kinds; i++)
            {
                var l = file.looks[i];
                barks[i] = ((Color)new Color32(l.r, l.g, l.b, 255)).linear;
                greens[i] = new Vector4(l.leafR, l.leafG, l.leafB, 0f) / 200f;
            }
            Shader.SetGlobalVectorArray("_TownBarks", barks);
            Shader.SetGlobalVectorArray("_TownLeaves", greens);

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
            var lawns = Resources.Load<TextAsset>(Folder + "grass");
            grass = new Grass(lawns.bytes, Resources.Load<Shader>(Folder + "Grass")) { density = density };
            Resources.UnloadAsset(lawns);
            var shade = Resources.Load<TextAsset>(Folder + "air");
            air = new SunAir(shade.bytes, Resources.Load<Shader>(Folder + "Air")) { On = beams };
            Resources.UnloadAsset(shade);
            file.Close();
            Debug.Log($"Slipline: town ready in {clock.ElapsedMilliseconds} ms (file {read}, light {lit - read}, {batches.Count} batches {clock.ElapsedMilliseconds - lit}); light map {light.width} x {light.height} {light.format}");
        }

        static Material Look(string shader, Texture texture, Texture light, TownBlock kind)
        {
            var m = new Material(Resources.Load<Shader>(Folder + shader)) { name = shader };
            if (texture != null) m.SetTexture("_BaseMap", texture);
            if (light != null) m.SetTexture("_LightMap", light);
            m.SetFloat("_UvScale", TownFile.UvScale(kind));
            return m;
        }

        // ------------------------------------------------------------------------------------
        // Building

        /// <summary>
        /// One of the pictures that say how much sun reaches a place. They are stored as phones read them; for other devices
        /// they are unpacked.
        /// </summary>
        Texture2D Picture(TownBlock kind, int levels)
        {
            int width = 0, height = 0;
            foreach (var b in file.blocks) if (b.kind == TownBlock.Crowns) { width = (int)b.a; height = (int)b.b; }
            if (kind == TownBlock.Light) { width = file.lightWidth; height = file.lightHeight; }
            bool packed = SystemInfo.SupportsTextureFormat(TextureFormat.EAC_R);
            var picture = new Texture2D(width, height, packed ? TextureFormat.EAC_R : TextureFormat.R8, levels, true)
            {
                name = kind.ToString(), wrapMode = TextureWrapMode.Clamp, filterMode = levels > 1 ? FilterMode.Trilinear : FilterMode.Bilinear, anisoLevel = levels > 1 ? 8 : 1,
            };
            int bytes = 0;
            for (int i = 0; i < levels; i++) bytes += (width >> i) * (height >> i) / 2;
            var store = packed ? default : new byte[bytes];
            Span<byte> all = packed ? picture.GetRawTextureData<byte>().AsSpan() : store;
            foreach (var b in file.blocks)
                if (b.kind == kind) file.Bytes(b).AsSpan(0, b.size).CopyTo(all.Slice(kind == TownBlock.Light ? (int)b.a : 0));
            for (int i = 1, start = 0; i < levels; i++) // the smaller copies
            {
                int w = width >> i - 1, h = height >> i - 1, next = start + w * h / 2;
                Eac.Shrink(all.Slice(start, w * h / 2), w / 4, h / 4, all.Slice(next));
                start = next;
            }
            if (!packed)
                for (int i = 0, start = 0; i < levels; i++)
                {
                    int w = width >> i, h = height >> i;
                    Eac.Unpack(all.Slice(start), w / 4, h / 4, picture.GetPixelData<byte>(i).AsSpan());
                    start += w * h / 2;
                }
            picture.Apply(false, true);
            return picture;
        }

        /// <summary>
        /// Makes a mesh of a few blocks. The file counts x east, y north, z up; Unity has y up. Swapping them turns the triangles
        /// round, too.
        /// </summary>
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

        static void Copy(TownMesh m, Span<Corner> to)
        {
            for (int i = 0; i < m.corners; i++)
            {
                ref var c = ref to[i];
                c.x = m.x[i] * TownFile.Step; c.y = m.z[i] * TownFile.Step; c.z = m.y[i] * TownFile.Step;
                c.nx = m.nx[i]; c.ny = m.nz[i]; c.nz = m.ny[i]; c.kind = m.kind[i];
                c.r = m.r[i]; c.g = m.g[i]; c.b = m.b[i]; c.a = m.a[i];
                c.u = m.u[i]; c.v = m.v[i]; c.mu = m.mu[i]; c.mv = m.mv[i];
                c.lr = m.lr[i]; c.lg = m.lg[i]; c.lb = m.lb[i]; c.la = m.la[i];
            }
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
            o.how = new RenderParams(how) { receiveShadows = true, shadowCastingMode = ShadowCastingMode.Off, reflectionProbeUsage = ReflectionProbeUsage.Off, lightProbeUsage = LightProbeUsage.Off, worldBounds = whole };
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
        // Drawing

        float density = 1f;
        /// <summary>How dense the grass is (0 to 1): it goes with the quality of the graphics.</summary>
        public float GrassDensity { set { density = value; if (grass != null) grass.density = value; } }
        /// <summary>Tufts of grass drawn in the last frame (for tests).</summary>
        public int Tufts => grass.Shown;

        /// <summary>Tells where on the lap the car is, and closes the streets that the lap does not take there.</summary>
        public void LookFrom(float s)
        {
            at = Road.InLap(s);
            for (int i = 0; i < closed.Length; i++)
            {
                var g = file.gates[i];
                closed[i] = Road.InLap(at - g.from) <= Road.InLap(g.to - g.from);
            }
        }

        /// <summary>
        /// Tells the car's paint how the light map lies under it, so that it gets darker in the shade of a house or a tree.
        /// </summary>
        /// <param name="s">Where the car is on the lap (m), left: how far to the left of the middle of the road.</param>
        public void ShadeCar(float s, float left, float heading, float k, Vector3 car)
        {
            this.car = car;
            float slope = Road.Slope(s);
            road = new Vector3(-slope * Mathf.Cos(heading), 1f, -slope * Mathf.Sin(heading)).normalized;
            file.InLight(Road.InLap(s), 0f, out float u, out float v, out float along);
            Shader.SetGlobalVector(StripId, new Vector4(u, v, along, 1f));
            Shader.SetGlobalVector(StripAtId, new Vector4(car.x, car.y, car.z, left));
            Shader.SetGlobalVector(StripWayId, new Vector4(Mathf.Cos(heading), Mathf.Sin(heading), k, file.PerMetreAcross));
        }

        /// <summary>The car is not in the town: no shade, and no light in the air.</summary>
        void OnDisable()
        {
            Shader.SetGlobalVector(StripId, Vector4.zero);
            air?.Rest();
        }

        void OnDestroy()
        {
            mirror.Close();
            air?.Close();
        }

        void LateUpdate()
        {
            if (view == null) return;
            var cam = view.transform;
            // the metre of the lap next to the camera, which is never far from the car
            var p = cam.position; int metre = 0; float least = float.MaxValue;
            for (int i = -20; i <= 20; i++)
            {
                int j = ((int)at + i + file.length) % file.length; var q = file.lap[j];
                float d = (q.x - p.x) * (q.x - p.x) + (q.y - p.z) * (q.y - p.z);
                if (d < least) { least = d; metre = j; }
            }
            Chapter = file.ChapterAt(metre);
            var way = cam.forward;
            float aside = Mathf.Abs(Mathf.DeltaAngle(Mathf.Atan2(way.z, way.x) * Mathf.Rad2Deg, file.lap[metre].heading * Mathf.Rad2Deg));
            float half = Mathf.Atan(Mathf.Tan(view.fieldOfView * 0.5f * Mathf.Deg2Rad) * view.aspect) * Mathf.Rad2Deg;
            All = allAround > 0 || aside + half > Ahead || Mathf.Abs(way.y) > 0.8f;
            if (allAround > 0) allAround--;

            bool mirrored = mirror.Begin(view, car, road);
            int list = Chapter * 2 + (All ? 1 : 0);
            foreach (var b in batches)
            {
                if ((All ? b.all : b.ahead)[Chapter] == 0) continue;
                b.how.worldBounds = b.boxes[list];
                Graphics.RenderMesh(b.how, b.mesh, list, Matrix4x4.identity);
                if (mirrored) mirror.Draw(b.mesh, list, b.how.material, b.mirror, Matrix4x4.identity);
            }
            for (int i = 0; i < closed.Length; i++)
            {
                if (!closed[i] || gates.boxes[i].SqrDistance(p) > GateRange * GateRange) continue;
                gates.how.worldBounds = gates.boxes[i];
                Graphics.RenderMesh(gates.how, gates.mesh, i, Matrix4x4.identity);
                if (mirrored) mirror.Draw(gates.mesh, i, gates.how.material, gates.mirror, Matrix4x4.identity);
            }
            if (mirrored)
            {
                alsoMirrored?.Invoke(mirror);
                mirror.End(view);
            }
            grass.Draw(view, metre);
            horizon.how.worldBounds = new Bounds(p, Vector3.one * 1000f); // always in view
            Graphics.RenderMesh(horizon.how, horizon.mesh, 0, Matrix4x4.identity);
            var sun = RenderSettings.sun;
            if (sun != null) air.Draw(view, -sun.transform.forward, car.y);
        }
    }
}
