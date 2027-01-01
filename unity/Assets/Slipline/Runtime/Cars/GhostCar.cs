using Slipline.Core;
using UnityEngine;
using UnityEngine.Rendering;

namespace Slipline
{
    /// <summary>
    /// The car of a recorded run, which one can see through. It drives where the car drove then, from the start of this run on,
    /// touches nothing and throws no shadow. Close to the player's car and to the camera it fades, so that it never hides the road;
    /// at the start, where both cars stand in the same place, there is nothing to be seen of it.
    /// </summary>
    public sealed class GhostCar : MonoBehaviour
    {
        const string ShaderPath = "Slipline/Car/Ghost";
        static readonly Color Tint = new Color(0.55f, 0.78f, 1f);
        static readonly int ColourId = Shader.PropertyToID("_BaseColor");
        // m: up to the first it is not there, from the second on as clear as it gets
        static readonly Vector2 ByPlayer = new Vector2(1.5f, 4.5f), ByCamera = new Vector2(3f, 6.5f);
        const float Leaving = 0.8f; // s: at the end of its run it fades

        readonly CarStance stance = new CarStance();
        Material depth, look;
        DriveModel model;
        CarEntry entry;
        GhostRun run;
        TrackPath track;
        int hint;
        float width, before, spin;

        /// <summary>How much of it there is to see now (0 to 1).</summary>
        public float Seen { get; private set; }

        /// <param name="width">From the left wheels to the right ones (m).</param>
        public static GhostCar Create(float width)
        {
            var ghost = new GameObject("Ghost car").AddComponent<GhostCar>();
            ghost.width = width;
            var shader = Resources.Load<Shader>(ShaderPath);
            ghost.depth = new Material(shader) { name = "Depth", renderQueue = (int)RenderQueue.Transparent - 21 };
            ghost.depth.SetFloat("_Colours", 0f); ghost.depth.SetFloat("_ZWrite", 1f);
            ghost.look = new Material(shader) { name = "Look", renderQueue = (int)RenderQueue.Transparent - 20 };
            return ghost;
        }

        /// <summary>From now on it is the car of this run, on the road that the run went along.</summary>
        public void Begin(GhostRun of, TownRoad road)
        {
            run = of;
            var car = CarCatalog.Get(CarCatalog.IndexOf(run.car));
            if (model == null || entry != car)
            {
                if (model != null) Destroy(model.gameObject);
                model = DriveModel.CreateGhost(transform, entry = car, depth, look);
            }
            track = road.Drive();
            track.Ensure(road.Lap + 100f); // it may join in anywhere on the lap
            hint = -1;
            before = 0f; spin = 0f;
            stance.Rest();
            Show(0f);
        }

        /// <summary>Puts it where it was so many steps of the physics after the start, and a share of the next one.</summary>
        /// <param name="player">Where the player's car is, and the camera.</param>
        public void Follow(int step, float share, Vector3 player, Vector3 camera)
        {
            float now = (step + share) * DriveSession.Dt, left = run.Length - now;
            if (model == null || step < 0 || left <= 0f) { Show(0f); return; }
            float dt = Mathf.Clamp(now - before, 0f, 0.25f);
            before = now;

            var p = run.At(step, share);
            var q = track.Query(p.x, p.y, hint);
            hint = q.index;
            track.Ensure(q.s + 200f);
            track.Trim(q.s);
            stance.Stand(track, q, p.x, p.y, p.x, p.y, p.theta, entry.physics, width, dt);
            stance.Spring(p.ax, p.ay, dt);
            transform.SetPositionAndRotation(stance.Position, stance.Rotation);
            spin = (spin + p.vLong / Mathf.Max(0.2f, entry.wheelRadius) * Mathf.Rad2Deg * dt) % 360f;
            var lean = stance.Lean;
            model.Pose(Quaternion.AngleAxis(lean.y, Vector3.right) * Quaternion.AngleAxis(-lean.x, Vector3.forward), -p.steerAngle * Mathf.Rad2Deg, spin, spin);

            Show(Mathf.Clamp01(left / Leaving) * Far(player, ByPlayer) * Far(camera, ByCamera));
        }

        float Far(Vector3 from, Vector2 limits) => Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(limits.x, limits.y, Vector3.Distance(from, transform.position)));

        void Show(float much)
        {
            Seen = much;
            if (model == null) return;
            bool there = much > 0.01f;
            if (model.gameObject.activeSelf != there) model.gameObject.SetActive(there);
            if (there) look.SetColor(ColourId, new Color(Tint.r, Tint.g, Tint.b, much));
        }

        void OnDestroy() { Destroy(depth); Destroy(look); }
    }
}
