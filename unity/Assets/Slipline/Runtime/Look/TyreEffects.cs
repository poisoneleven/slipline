using UnityEngine;

namespace Slipline
{
    /// <summary>
    /// Tyre smoke and skid marks from the rear wheels, driven by how hard the rear tyres slide.
    ///  - Smoke: one world-space particle system, emitted per wheel (billowing, rising, fading puffs).
    ///    Brown dust instead when the car is on the grass, and grey dust while it scrapes along a wall.
    ///  - Skid marks: quads laid along each rear wheel's path. They lie in a few meshes that take turns; the oldest is cleared
    ///    and used again. So only a small mesh changes while the tyres mark the road, and those out of sight are not drawn.
    /// All of it is made once and used for every run (<see cref="Clear"/>): nothing is created or thrown away while driving.
    /// Materials come from Resources (Smoke, Skid), made by Slipline → Set Up Project.
    /// </summary>
    public class TyreEffects : MonoBehaviour
    {
        public VehicleController car;

        [Header("Smoke")]
        public int maxParticles = 360;
        [Tooltip("Puffs per second per wheel at full slide.")]
        public float smokeRate = 38f;
        public Color smokeColor = new Color(0.9f, 0.9f, 0.92f, 0.6f);
        public Color dustColor = new Color(0.55f, 0.47f, 0.34f, 0.55f);
        public Color plasterColor = new Color(0.74f, 0.72f, 0.68f, 0.6f);

        [Header("Skid marks")]
        public int sheets = 8;
        [Tooltip("Pieces of marks in each of the meshes.")]
        public int perSheet = 200;
        public float markWidth = 0.24f;
        public float segmentLength = 0.35f;
        [Range(0f, 1f)] public float markOpacity = 0.75f;

        ParticleSystem smoke;
        readonly float[] emitAcc = new float[2];

        class Sheet { public Mesh mesh; public MeshRenderer shown; public Vector3[] at; public Color32[] colours; public Bounds box; public int used; }
        Sheet[] marks;
        int sheet;
        bool skidDirty;
        readonly Vector3[] lastPos = new Vector3[2];
        readonly Vector3[] lastL = new Vector3[2], lastR = new Vector3[2];
        readonly bool[] marking = new bool[2];
        readonly byte[] lastAlpha = new byte[2];

        public static TyreEffects Create(VehicleController car)
        {
            var go = new GameObject("TyreEffects");
            var fx = go.AddComponent<TyreEffects>();
            fx.car = car;
            fx.Build();
            return fx;
        }

        void Build()
        {
            // ---- smoke
            var smokeGo = new GameObject("Smoke");
            smokeGo.transform.SetParent(transform, false);
            smoke = smokeGo.AddComponent<ParticleSystem>();
            smoke.Stop(true, ParticleSystemStopBehavior.StopEmittingAndClear);
            var main = smoke.main;
            main.playOnAwake = false;
            main.loop = true;
            main.simulationSpace = ParticleSystemSimulationSpace.World;
            main.maxParticles = maxParticles;
            main.startLifetime = new ParticleSystem.MinMaxCurve(1.3f, 2.2f);
            main.startSize = new ParticleSystem.MinMaxCurve(0.7f, 1.2f);
            main.startSpeed = 0f;
            main.startRotation = new ParticleSystem.MinMaxCurve(0f, Mathf.PI * 2f);
            main.gravityModifier = -0.03f;
            var emission = smoke.emission; emission.enabled = false; // emitted from code
            var shape = smoke.shape; shape.enabled = false;

            var col = smoke.colorOverLifetime; col.enabled = true;
            var grad = new Gradient();
            grad.SetKeys(
                new[] { new GradientColorKey(Color.white, 0f), new GradientColorKey(Color.white, 1f) },
                new[] { new GradientAlphaKey(0f, 0f), new GradientAlphaKey(1f, 0.08f), new GradientAlphaKey(0.55f, 0.45f), new GradientAlphaKey(0f, 1f) });
            col.color = grad;

            var size = smoke.sizeOverLifetime; size.enabled = true;
            // small while it passes close to the camera, billowing once it has drifted off to the side
            size.size = new ParticleSystem.MinMaxCurve(1f, new AnimationCurve(new Keyframe(0f, 0.4f), new Keyframe(0.2f, 0.8f), new Keyframe(0.5f, 1.9f), new Keyframe(1f, 3.4f)));

            var rot = smoke.rotationOverLifetime; rot.enabled = true;
            rot.z = new ParticleSystem.MinMaxCurve(-0.7f, 0.7f);

            var drag = smoke.limitVelocityOverLifetime; drag.enabled = true;
            drag.drag = 1.6f;
            drag.limit = 50f;

            var pr = smokeGo.GetComponent<ParticleSystemRenderer>();
            pr.renderMode = ParticleSystemRenderMode.Billboard;
            pr.sortMode = ParticleSystemSortMode.YoungestInFront;
            pr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            pr.receiveShadows = false;
            var smokeMat = Resources.Load<Material>("Slipline/Smoke");
            if (smokeMat != null)
            {
                smokeMat = new Material(smokeMat);
                var puff = ProceduralTextures.Puff();
                if (smokeMat.HasProperty("_BaseMap")) smokeMat.SetTexture("_BaseMap", puff);
                smokeMat.mainTexture = puff;
                pr.sharedMaterial = smokeMat;
            }
            else Debug.LogWarning("Slipline: Resources/Slipline/Smoke material missing; run Slipline → Set Up Project.");
            smoke.Play();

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
            for (int i = 0; i < sheets; i++) Wipe(marks[i]);
            sheet = 0;
            emitAcc[0] = emitAcc[1] = 0f;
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
            // slide intensity from the drift angle (Drifto's smoke starts at 5–6°) and the speed
            float slide = Mathf.Clamp01((sim.DriftDeg - 5f) / 25f);
            float speedK = Mathf.Clamp01((sim.speed - 4f) / 10f);
            float intensity = slide * speedK;
            var vel = new Vector3(sim.vx, 0f, sim.vy);

            for (int w = 0; w < 2; w++)
            {
                var p = RearWheel(w);
                float rate = scraping ? 30f * Mathf.Clamp01(sim.speed / 8f) : grass ? speedK * 22f : intensity * smokeRate;
                emitAcc[w] += rate * dt;
                while (emitAcc[w] >= 1f)
                {
                    emitAcc[w] -= 1f;
                    var ep = new ParticleSystem.EmitParams
                    {
                        position = p + new Vector3(Random.Range(-0.2f, 0.2f), 0.35f, Random.Range(-0.2f, 0.2f)),
                        velocity = vel * 0.18f + new Vector3(Random.Range(-0.8f, 0.8f), Random.Range(0.3f, 0.9f), Random.Range(-0.8f, 0.8f)),
                        startColor = scraping ? plasterColor : grass ? dustColor : smokeColor,
                        applyShapeToPosition = false,
                    };
                    smoke.Emit(ep, 1);
                }
                Skid(w, p, grass ? 0f : intensity);
            }
            if (skidDirty) Show(marks[sheet]);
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
