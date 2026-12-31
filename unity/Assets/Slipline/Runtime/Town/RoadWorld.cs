using System;
using System.Runtime.InteropServices;
using Slipline.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// A closed road and everything around it, made beforehand from open map data: the town (<see cref="TownWorld"/>) or the
    /// Nordschleife (<see cref="RingWorld"/>). Here is what both have in common: the road, the grass beside it, the light in the air,
    /// what the wet road mirrors, and which part of the lap is drawn. Only one of them is ever on the screen.
    ///
    /// Drawing is kept cheap for phones. The lap is divided into chapters of 64 m, and the file says what can be seen from
    /// anywhere in each of them; nothing else is drawn (occlusion culling), and of that only what lies ahead while the camera
    /// looks along the road (frustum culling). Everything that is drawn in the same way lies in a few large meshes, whose
    /// triangles are listed in the order of the chapters (batching). Trees turn into pictures of themselves in the distance
    /// (level of detail, impostors). The sun's shadows and the light that falls in from all around were worked out beforehand
    /// (light baking); only the car casts a shadow of its own. The wet road mirrors all that (planar reflections): it is drawn a
    /// second time by <see cref="RoadMirror"/>. What the car mirrors was recorded beforehand (Shaders/Beside.hlsl). In front of
    /// everything lies the light in the air (volumetric light):
    /// <see cref="SunAir"/>. While driving, nothing is built, copied or thrown away.
    /// </summary>
    public abstract class RoadWorld : MonoBehaviour
    {
        /// <summary>A little less than what the files count as "ahead": degrees to the side of the way the road goes.</summary>
        const float Ahead = 67f;

        public TownRoad Road { get; private set; }
        /// <summary>The camera it is drawn for.</summary>
        public Camera view;
        /// <summary>What the wet road mirrors; all worlds share it.</summary>
        public RoadMirror mirror;
        /// <summary>What else the wet road mirrors: the car draws itself into the picture.</summary>
        public Action<RoadMirror> alsoMirrored;
        /// <summary>What was drawn in the last frame (for tests): the chapter in which the camera was, and whether all around it.</summary>
        public int Chapter { get; private set; }
        public bool All { get; private set; }

        /// <summary>Where the haze begins, where nothing is seen any more, and how far the camera looks (m).</summary>
        public virtual float HazeFrom => 150f;
        public virtual float HazeTo => 620f;
        public virtual float Farthest => 700f;
        /// <summary>1 where the haze is thin, as in open country (_TownThin in Town.hlsl).</summary>
        protected virtual float Thin => 0f;

        LapFile file;
        Grass grass;
        SunAir air;
        /// <summary>How much of the sun reaches the ground.</summary>
        protected Texture2D light;
        /// <summary>And how much a car, a metre above the road.</summary>
        Texture2D carSun;
        /// <summary>What stands beside the road, for the car to mirror, and how far away it is: the lap rolled out in rows.</summary>
        Texture2D beside, besideFar;
        /// <summary>Rows in that picture, and texels in the height of each.</summary>
        int besideRows, besideHigh;
        /// <summary>How the picture that says where the road is wet lies on that one.</summary>
        Vector4 waterLies;
        readonly Vector4[] barks = new Vector4[TownFile.Kinds], leaves = new Vector4[TownFile.Kinds];
        protected float at; // metre of the lap where the car is
        Vector3 car, road = Vector3.up; // where the car stands, and the way the road faces there

        static readonly int StripId = Shader.PropertyToID("_TownStrip"), StripAtId = Shader.PropertyToID("_TownStripAt"), StripWayId = Shader.PropertyToID("_TownStripWay"), ThinId = Shader.PropertyToID("_TownThin"), CarSunId = Shader.PropertyToID("_CarSunAt"), BesideId = Shader.PropertyToID("_BesideAt"), BesideWayId = Shader.PropertyToID("_BesideWay");

        // ------------------------------------------------------------------------------------
        // Building

        protected void Lay(LapFile lap) { file = lap; Road = new TownRoad(lap); }

        /// <summary>The kinds of trees, and how large the picture of the wet places is.</summary>
        protected void Look(TownFile.Look[] looks, int waterHeight)
        {
            waterLies = new Vector4(1f, light.height / (4f * waterHeight), 0f, 0f); // four texels of the light map to one of its own
            for (int i = 0; i < TownFile.Kinds; i++)
            {
                var l = looks[i];
                barks[i] = ((Color)new Color32(l.r, l.g, l.b, 255)).linear;
                leaves[i] = new Vector4(l.leafR, l.leafG, l.leafB, 0f) / 200f;
            }
        }

        protected void SunOnCar(byte[] shares, int width, int height)
        {
            carSun = new Texture2D(width, height, TextureFormat.R8, false, true) { name = "Sun on the car", wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear };
            carSun.SetPixelData(shares, 0);
            carSun.Apply(false, true);
        }

        /// <param name="high">Texels in the height of a row.</param>
        protected void Passing(Texture2D picture, Texture2D far, int high)
        {
            beside = picture; besideFar = far;
            besideHigh = high; besideRows = picture.height / high;
            foreach (var t in new[] { picture, far }) { t.wrapModeU = TextureWrapMode.Clamp; t.wrapModeV = TextureWrapMode.Repeat; } // after the last row comes the first
        }

        protected void Grow(byte[] lawns) { grass = new Grass(lawns, Resources.Load<Shader>(TownWorld.Folder + "Grass")) { density = density }; }
        protected void Shine(byte[] shade) { air = new SunAir(shade, Resources.Load<Shader>(TownWorld.Folder + "Air")) { On = beams }; }

        /// <summary>A corner as the graphics card gets it.</summary>
        [StructLayout(LayoutKind.Sequential)]
        protected struct Corner
        {
            public float x, y, z;
            public sbyte nx, ny, nz, kind;
            public byte r, g, b, a;
            public ushort u, v, mu, mv;
            public byte lr, lg, lb, la;
        }

        protected static readonly VertexAttributeDescriptor[] Layout =
        {
            new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.Float32, 3),
            new VertexAttributeDescriptor(VertexAttribute.Normal, VertexAttributeFormat.SNorm8, 4),
            new VertexAttributeDescriptor(VertexAttribute.Color, VertexAttributeFormat.UNorm8, 4),
            new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.UNorm16, 4),
            new VertexAttributeDescriptor(VertexAttribute.TexCoord1, VertexAttributeFormat.UNorm8, 4),
        };

        protected const MeshUpdateFlags Quick = MeshUpdateFlags.DontRecalculateBounds | MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontNotifyMeshUsers;

        /// <summary>
        /// The corners of a mesh for the graphics card. The files count x east, y north, z up; Unity has y up. Swapping them turns
        /// the triangles round, too.
        /// </summary>
        protected static void Copy(TownMesh m, Span<Corner> to)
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

        protected static Material Paint(string shader, Texture texture, Texture light, float scale)
        {
            var m = new Material(Resources.Load<Shader>(shader)) { name = shader.Substring(shader.LastIndexOf('/') + 1) };
            if (texture != null) m.SetTexture("_BaseMap", texture);
            if (light != null) m.SetTexture("_LightMap", light);
            m.SetFloat("_UvScale", scale);
            return m;
        }

        protected static RenderParams How(Material look, Bounds whole) => new RenderParams(look)
        {
            receiveShadows = true, shadowCastingMode = ShadowCastingMode.Off, reflectionProbeUsage = ReflectionProbeUsage.Off, lightProbeUsage = LightProbeUsage.Off, worldBounds = whole,
        };

        protected delegate void Filler(Span<byte> all);

        /// <summary>
        /// One of the pictures that say how much sun reaches a place. They are stored as phones read them; for other devices
        /// they are unpacked.
        /// </summary>
        /// <param name="levels">How many ever smaller copies it has, counting itself.</param>
        protected static Texture2D Picture(string name, int width, int height, int levels, Filler fill)
        {
            bool packed = SystemInfo.SupportsTextureFormat(TextureFormat.EAC_R);
            var picture = new Texture2D(width, height, packed ? TextureFormat.EAC_R : TextureFormat.R8, levels, true)
            {
                name = name, wrapMode = TextureWrapMode.Clamp, filterMode = levels > 1 ? FilterMode.Trilinear : FilterMode.Bilinear, anisoLevel = levels > 1 ? 8 : 1,
            };
            int bytes = 0;
            for (int i = 0; i < levels; i++) bytes += (width >> i) * (height >> i) / 2;
            var store = packed ? default : new byte[bytes];
            Span<byte> all = packed ? picture.GetRawTextureData<byte>().AsSpan() : store;
            fill(all);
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

        // ------------------------------------------------------------------------------------
        // Quality of the graphics

        /// <summary>How large the picture is that the road mirrors, compared with the screen (0: none, only the sky).</summary>
        public float MirrorScale { set => mirror.Scale = value; }
        /// <summary>Draw calls and size of that picture in the last frame (for tests).</summary>
        public (int calls, Vector2Int size) Mirrored => (mirror.Calls, mirror.Size);

        bool beams = true;
        /// <summary>Beams of the sun in the air.</summary>
        public bool Beams { set { beams = value; if (air != null) air.On = value; } }
        /// <summary>Tiles of the air around the camera whose shade is known (for tests).</summary>
        public int KnownAir => air != null && air.On ? air.Known : 0;

        float density = 1f;
        /// <summary>How dense the grass is (0 to 1).</summary>
        public float GrassDensity { set { density = value; if (grass != null) grass.density = value; } }
        /// <summary>Tufts of grass drawn in the last frame (for tests).</summary>
        public int Tufts => grass == null ? 0 : grass.Shown;

        // ------------------------------------------------------------------------------------
        // Drawing

        /// <summary>Tells where on the lap the car is.</summary>
        public virtual void LookFrom(float s) { at = Road.InLap(s); }

        /// <summary>
        /// Tells the car's paint how the light map lies under it, so that it gets darker in the shade of a house or a tree, and
        /// what stands beside it, to be mirrored.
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
            file.InCarSun(Road.InLap(s), out u, out v, out along);
            Shader.SetGlobalVector(CarSunId, new Vector4(u, v, along, file.CarSunAcross));
            float rows = (float)besideRows / file.length; // per metre
            Shader.SetGlobalVector(BesideId, new Vector4(Road.InLap(s) * rows, rows, 1f / besideRows, 1f));
            Shader.SetGlobalVector(BesideWayId, new Vector4(slope, Mathf.Log(besideHigh * 0.5f, 2f), besideHigh, 0f));
        }

        /// <summary>Everything is built.</summary>
        protected bool ready;

        /// <summary>What all shaders have to know while this world is on the screen.</summary>
        protected void OnEnable()
        {
            if (!ready) return;
            Shader.SetGlobalTexture("_TownLight", light); // for the car, see ShadeCar
            Shader.SetGlobalTexture("_CarSun", carSun);
            Shader.SetGlobalTexture("_Beside", beside);
            Shader.SetGlobalTexture("_BesideFar", besideFar);
            Shader.SetGlobalVector("_WaterLies", waterLies);
            Shader.SetGlobalVectorArray("_TownBarks", barks);
            Shader.SetGlobalVectorArray("_TownLeaves", leaves);
            Shader.SetGlobalFloat(ThinId, Thin);
        }

        /// <summary>The car is somewhere else: no shade, nothing beside it to mirror, and no light in the air.</summary>
        protected void OnDisable()
        {
            Shader.SetGlobalVector(StripId, Vector4.zero);
            Shader.SetGlobalVector(BesideId, Vector4.zero);
            Shader.SetGlobalFloat(ThinId, 0f);
            air?.Rest();
        }

        protected void OnDestroy() => air?.Close();

        /// <summary>Draws one of the parts of a mesh, and that a second time for the road to mirror if it does. mirrorPass: below 0 if it never does.</summary>
        protected void Draw(ref RenderParams how, Mesh mesh, int part, in Bounds box, int mirrorPass, bool mirrored)
        {
            how.worldBounds = box;
            Graphics.RenderMesh(how, mesh, part, Matrix4x4.identity);
            if (mirrored && mirrorPass >= 0) mirror.Draw(mesh, part, how.material, mirrorPass, Matrix4x4.identity);
        }

        /// <summary>Draws what is in sight from a metre of the lap.</summary>
        /// <returns>The chapter it lies in.</returns>
        protected abstract int Draw(int metre, bool all, bool mirrored);
        /// <summary>Draws what is so far away that the road does not mirror it.</summary>
        protected virtual void DrawFar(Vector3 eye) { }

        protected void LateUpdate()
        {
            if (view == null || !ready) return;
            var cam = view.transform;
            // the metre of the lap next to the camera, which is never far from the car
            var p = cam.position; int metre = 0; float least = float.MaxValue;
            for (int i = -20; i <= 20; i++)
            {
                int j = ((int)at + i + file.length) % file.length; var q = file.lap[j];
                float d = (q.x - p.x) * (q.x - p.x) + (q.y - p.z) * (q.y - p.z);
                if (d < least) { least = d; metre = j; }
            }
            var way = cam.forward;
            float aside = Mathf.Abs(Mathf.DeltaAngle(Mathf.Atan2(way.z, way.x) * Mathf.Rad2Deg, file.lap[metre].heading * Mathf.Rad2Deg));
            float half = Mathf.Atan(Mathf.Tan(view.fieldOfView * 0.5f * Mathf.Deg2Rad) * view.aspect) * Mathf.Rad2Deg;
            All = aside + half > Ahead || Mathf.Abs(way.y) > 0.8f;

            bool mirrored = mirror.Begin(view, car, road);
            Chapter = Draw(metre, All, mirrored);
            if (mirrored)
            {
                alsoMirrored?.Invoke(mirror);
                mirror.End(view);
            }
            grass?.Draw(view, metre);
            DrawFar(p);
            var sun = RenderSettings.sun;
            if (sun != null) air?.Draw(view, -sun.transform.forward, car.y);
        }
    }
}
