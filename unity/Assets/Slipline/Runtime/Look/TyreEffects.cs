using Slipline.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// Tyre smoke and skid marks from the rear wheels, driven by how hard the rear tyres slide.
    ///  - Smoke: <see cref="TyreSmoke"/> moves the puffs; here they become one mesh, which Smoke.shader lights. Their pictures come
    ///    from a real simulation of smoke (tools/build-smoke). Brown dust instead when the car is on the grass, and grey dust
    ///    while it scrapes along a wall.
    ///  - Skid marks: quads laid along each rear wheel's path. They lie in a few meshes that take turns; the oldest is cleared
    ///    and used again. So only a small mesh changes while the tyres mark the road, and those out of sight are not drawn.
    /// All of it is made once and used for every run (<see cref="Clear"/>): nothing is created or thrown away while driving.
    /// The material of the marks comes from Resources (Skid), made by Slipline → Set Up Project.
    /// </summary>
    [DefaultExecutionOrder(200)] // after the camera has moved: the smoke is sorted and turned as seen from it
    public class TyreEffects : MonoBehaviour
    {
        public VehicleController car;

        [Header("Skid marks")]
        public int sheets = 8;
        [Tooltip("Pieces of marks in each of the meshes.")]
        public int perSheet = 200;
        public float markWidth = 0.24f;
        public float segmentLength = 0.35f;
        [Range(0f, 1f)] public float markOpacity = 0.75f;

        SceneLook look;
        Camera cam;
        readonly TyreSmoke smoke = new TyreSmoke();
        Mesh cloud;
        MeshRenderer cloudShown;
        static readonly int CarId = Shader.PropertyToID("_SmokeCar"), CarWayId = Shader.PropertyToID("_SmokeCarWay");
        /// <summary>What a <see cref="SmokeCorner"/> holds.</summary>
        static readonly VertexAttributeDescriptor[] Layout =
        {
            new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.Float32, 3),
            new VertexAttributeDescriptor(VertexAttribute.Color, VertexAttributeFormat.UNorm8, 4),
            new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.Float32, 4),
            new VertexAttributeDescriptor(VertexAttribute.TexCoord1, VertexAttributeFormat.Float32, 4),
            new VertexAttributeDescriptor(VertexAttribute.TexCoord2, VertexAttributeFormat.Float32, 3),
        };
        const MeshUpdateFlags Quick = MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontRecalculateBounds | MeshUpdateFlags.DontNotifyMeshUsers | MeshUpdateFlags.DontResetBoneBounds;
        const int PerPuff = (TyreSmoke.Corners - 2) * 3;

        class Sheet { public Mesh mesh; public MeshRenderer shown; public Vector3[] at; public Color32[] colours; public Bounds box; public int used; }
        Sheet[] marks;
        int sheet;
        bool skidDirty;
        readonly Vector3[] lastPos = new Vector3[2];
        readonly Vector3[] lastL = new Vector3[2], lastR = new Vector3[2];
        readonly bool[] marking = new bool[2];
        readonly byte[] lastAlpha = new byte[2];

        public static TyreEffects Create(VehicleController car, SceneLook look, Camera cam)
        {
            var go = new GameObject("TyreEffects");
            var fx = go.AddComponent<TyreEffects>();
            fx.car = car; fx.look = look; fx.cam = cam;
            fx.Build();
            return fx;
        }

        void Build()
        {
            // ---- smoke: every puff is a fan of triangles
            var list = new ushort[TyreSmoke.MostShapes * PerPuff];
            for (int i = 0, at = 0; i < TyreSmoke.MostShapes; i++)
                for (int k = 1; k < TyreSmoke.Corners - 1; k++)
                {
                    int first = i * TyreSmoke.Corners;
                    list[at++] = (ushort)first; list[at++] = (ushort)(first + k); list[at++] = (ushort)(first + k + 1);
                }
            cloud = new Mesh { name = "Smoke" };
            cloud.MarkDynamic();
            cloud.SetVertexBufferParams(TyreSmoke.MostShapes * TyreSmoke.Corners, Layout);
            cloud.SetIndexBufferParams(list.Length, IndexFormat.UInt16);
            cloud.SetIndexBufferData(list, 0, 0, list.Length, Quick);
            var smokeGo = new GameObject("Smoke");
            smokeGo.transform.SetParent(transform, false);
            smokeGo.AddComponent<MeshFilter>().sharedMesh = cloud;
            cloudShown = smokeGo.AddComponent<MeshRenderer>();
            cloudShown.shadowCastingMode = ShadowCastingMode.Off;
            cloudShown.receiveShadows = false;
            cloudShown.enabled = false;
            var shader = Resources.Load<Shader>("Slipline/Look/Smoke");
            var sheet = Resources.Load<Texture2D>("Slipline/Look/smoke-puffs");
            if (shader != null && sheet != null)
            {
                var m = new Material(shader) { name = "Smoke" };
                m.SetTexture("_Puffs", sheet);
                cloudShown.sharedMaterial = m;
            }
            else Debug.LogWarning("Slipline: Resources/Slipline/Look: smoke shader or its pictures missing.");

            // ---- skid marks
            var suv = new Vector2[perSheet * 4];
            var tris = new int[perSheet * 6];
            for (int i = 0; i < perSheet; i++)
            {
                int v = i * 4, t = i * 6;
                // vertices: prevL, prevR, curL, curR (driving direction = +along); faces up
                tris[t] = v; tris[t + 1] = v + 2; tris[t + 2] = v + 1;
                tris[t + 3] = v + 1; tris[t + 4] = v + 2; tris[t + 5] = v + 3;
                suv[v] = new Vector2(0, 0); suv[v + 1] = new Vector2(1, 0); suv[v + 2] = new Vector2(0, 1); suv[v + 3] = new Vector2(1, 1);
            }
            var skidMat = Resources.Load<Material>("Slipline/Skid");
            marks = new Sheet[sheets];
            for (int i = 0; i < sheets; i++)
            {
                var go = new GameObject("SkidMarks " + i);
                go.transform.SetParent(transform, false);
                var s = marks[i] = new Sheet { mesh = new Mesh { name = "SkidMarks" }, at = new Vector3[perSheet * 4], colours = new Color32[perSheet * 4] };
                s.mesh.MarkDynamic();
                s.mesh.vertices = s.at; s.mesh.colors32 = s.colours; s.mesh.uv = suv; s.mesh.triangles = tris;
                go.AddComponent<MeshFilter>().sharedMesh = s.mesh;
                var r = s.shown = go.AddComponent<MeshRenderer>();
                r.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                r.receiveShadows = false;
                if (skidMat != null) r.sharedMaterial = skidMat;
                r.enabled = false;
            }
        }

        /// <summary>A fresh start: no smoke in the air, no marks on the road.</summary>
        public void Clear()
        {
            smoke.Clear();
            cloudShown.enabled = false;
            for (int i = 0; i < sheets; i++) Wipe(marks[i]);
            sheet = 0;
            marking[0] = marking[1] = skidDirty = false;
        }

        static void Wipe(Sheet s)
        {
            System.Array.Clear(s.at, 0, s.at.Length);
            System.Array.Clear(s.colours, 0, s.colours.Length);
            s.used = 0;
            s.shown.enabled = false;
        }

        void LateUpdate()
        {
            if (car == null || car.Sim == null) return;
            var sim = car.Sim;
            float dt = Time.deltaTime;
            bool grass = car.Session.onGrass, scraping = car.Session.touching;
            float intensity = TyreSmoke.Slide(sim.DriftDeg, sim.speed);
            smoke.amount = look.Quality == 2 ? 1f : look.Quality == 1 ? 0.8f : 0.55f;
            smoke.Step(dt);

            // how much the ground rises to the east and to the north: the Nordschleife climbs, falls and leans
            var at = car.RenderPosition;
            float east = (car.GroundAt(at + Vector3.right) - car.GroundAt(at + Vector3.left)) * 0.5f, north = (car.GroundAt(at + Vector3.forward) - car.GroundAt(at + Vector3.back)) * 0.5f;
            for (int w = 0; w < 2; w++)
            {
                var p = RearWheel(w);
                var kind = scraping ? TyreSmoke.Kind.Plaster : grass ? TyreSmoke.Kind.Dust : TyreSmoke.Kind.Smoke;
                float hard = scraping ? 0.8f * Mathf.Clamp01(sim.speed / 8f) : grass ? 0.6f * Mathf.Clamp01((sim.speed - 4f) / 10f) : intensity;
                smoke.Emit(w, p.x, p.z, p.y, sim.vx, sim.vy, east, north, hard, kind, dt);
                Skid(w, p, grass ? 0f : intensity);
            }
            ShowSmoke();
            if (skidDirty) Show(marks[sheet]);
        }

        /// <summary>Gives the graphics card the puffs that are in the picture.</summary>
        void ShowSmoke()
        {
            var t = cam.transform; Vector3 at = t.position, f = t.forward, r = t.right, u = t.up, sun = -look.Sun.transform.forward;
            float high = Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
            int n = smoke.List(new SmokeView // the simulation counts y to the north and z up
            {
                x = at.x, y = at.z, z = at.y, forwardX = f.x, forwardY = f.z, forwardZ = f.y, rightX = r.x, rightY = r.z, rightZ = r.y,
                upX = u.x, upY = u.z, upZ = u.y, high = high, wide = high * cam.aspect, sunX = sun.x, sunY = sun.z, sunZ = sun.y,
            });
            cloudShown.enabled = n > 0;
            if (n == 0) return;
            cloud.SetVertexBufferData(smoke.corners, 0, 0, n * TyreSmoke.Corners, 0, Quick);
            cloud.SetSubMesh(0, new SubMeshDescriptor(0, n * PerPuff) { firstVertex = 0, vertexCount = n * TyreSmoke.Corners }, Quick);
            cloud.bounds = new Bounds(car.RenderPosition, new Vector3(160f, 60f, 160f));

            var nose = car.transform.forward; var c = car.RenderPosition;
            Shader.SetGlobalVector(CarId, new Vector4(c.x, c.y, c.z, 1f / 0.45f));
            Shader.SetGlobalVector(CarWayId, new Vector4(nose.x, nose.z, car.tuning.bodyLength * 0.5f - 0.2f, car.tuning.bodyWidth * 0.5f - 0.14f));
        }

        void Show(Sheet s)
        {
            s.mesh.vertices = s.at;
            s.mesh.colors32 = s.colours;
            s.mesh.bounds = s.box;
            s.shown.enabled = true;
            skidDirty = false;
        }

        Vector3 RearWheel(int w)
        {
            var v = car.visual;
            if (v != null && v.RearWheels.Count > w)
            {
                var p = v.RearWheels[w].position; p.y = car.GroundAt(p); return p;
            }
            var t = car.tuning;
            float x = (w == 0 ? -1f : 1f) * t.trackWidth * 0.5f;
            var q = car.transform.TransformPoint(new Vector3(x, 0f, -t.parameters.cgToRear));
            q.y = car.GroundAt(q);
            return q;
        }

        void Skid(int w, Vector3 p, float intensity)
        {
            const float y = 0.03f;
            p.y = car.GroundAt(p) + y;
            bool on = intensity > 0.12f;
            if (!on) { marking[w] = false; return; }
            byte alpha = (byte)(Mathf.Clamp01(intensity * 1.3f) * markOpacity * 255f);
            if (!marking[w])
            {
                marking[w] = true;
                lastPos[w] = p; lastAlpha[w] = 0;
                Edges(p, car.transform.forward, out lastL[w], out lastR[w]);
                return;
            }
            var d = p - lastPos[w];
            if (d.sqrMagnitude < segmentLength * segmentLength) return;
            if (d.sqrMagnitude > 16f) { marking[w] = false; return; } // put back on the road after a crash
            Edges(p, d.normalized, out var l, out var r);
            var s = marks[sheet];
            if (s.used == perSheet) // full: on with the oldest one
            {
                Show(s);
                sheet = (sheet + 1) % sheets;
                s = marks[sheet];
                Wipe(s);
            }
            if (s.used == 0) s.box = new Bounds(p, Vector3.zero);
            int v = s.used++ * 4;
            s.at[v] = lastL[w]; s.at[v + 1] = lastR[w]; s.at[v + 2] = l; s.at[v + 3] = r;
            for (int i = 0; i < 4; i++) s.box.Encapsulate(s.at[v + i]);
            var c0 = new Color32(255, 255, 255, lastAlpha[w]); var c1 = new Color32(255, 255, 255, alpha);
            s.colours[v] = c0; s.colours[v + 1] = c0; s.colours[v + 2] = c1; s.colours[v + 3] = c1;
            lastPos[w] = p; lastL[w] = l; lastR[w] = r; lastAlpha[w] = alpha;
            skidDirty = true;
        }

        void Edges(Vector3 p, Vector3 dir, out Vector3 l, out Vector3 r)
        {
            var side = Vector3.Cross(Vector3.up, dir).normalized * (markWidth * 0.5f); // right of travel
            l = p - side; r = p + side;
        }
    }
}
