using Slipline.Core;
using UnityEngine;

namespace Slipline
{
    /// <summary>
    /// Drives one car: runs the engine-free <see cref="DriftVehicleSim"/> at a fixed 120 Hz through
    /// <see cref="DriveSession"/> (independent of the frame rate), interpolates it for rendering, and
    /// animates the visuals: body roll and pitch from the simulated accelerations, steered front
    /// wheels and rolling tyres.
    ///
    /// Coordinates: the simulation's ground plane (x, y) maps to Unity (x, z). Its heading θ is
    /// counter-clockwise from +x, which is Unity yaw ψ = 90° − θ. Its height z is Unity's y.
    /// </summary>
    public class VehicleController : MonoBehaviour
    {
        public VehicleTuning tuning;
        public SliderSteering steering;

        [Header("Visuals")]
        [Tooltip("Detailed model (CarVisual.Create). When missing, the placeholder rig below is used.")]
        public CarVisual visual;
        [Tooltip("Placeholder rig (CarRig), only used without a detailed model.")]
        public Transform body;
        public Transform[] frontWheels = new Transform[0];
        public Transform[] rearWheels = new Transform[0];

        [Tooltip("How it stands on the road and leans on its springs.")]
        public CarStance stance = new CarStance();

        [Header("Test scene")]
        [Tooltip("Respawn on the road when the car leaves it (physics test scene).")]
        public bool respawnWhenOffRoad = true;
        public bool botDriving;
        [Tooltip("Long, clean drifts behind the menu (ShowDriver).")]
        public bool showDriving;

        [Header("Game")]
        [Tooltip("False: no steering, feet on the brake (countdown, crash).")]
        public bool controlsEnabled = true;
        [Tooltip("The brake lights shine: while the car waits for the start, and while the player brakes.")]
        public bool brakeLights;

        public DriveSession Session { get; private set; }
        public DriftVehicleSim Sim { get; private set; }
        public float LastSteer { get; private set; }
        public int OffRoadCount { get; private set; }
        public float LastThrottle { get; private set; }
        public float LastBrake { get; private set; }
        /// <summary>Whether the brakes are on (the engine holding the car back doesn't count).</summary>
        public bool Braking { get; private set; }
        /// <summary>The car from the catalogue now fitted (null for the default rig).</summary>
        public CarEntry Entry { get; private set; }

        readonly SteerBot bot = new SteerBot { style = 0.35f }; // any road: developer overlay, checks
        readonly ShowDriver show = new ShowDriver();            // the menu
        bool ownsTuning, parked;
        float wheelSpin, rearSpin;

        public void Init(TrackPath track, float startS, float startSpeed)
        {
            if (tuning == null) tuning = VehicleTuning.CreateDefault();
            Sim = new DriftVehicleSim(tuning.parameters);
            Session = new DriveSession(Sim, track);
            Session.Respawn(startS, startSpeed);
            show.Reset();
            stance.Rest();
            parked = false;
            if (visual != null) visual.Full = false;
            ApplyPose(1f);
        }

        /// <summary>Takes the car off the road: it stands still where it is put, until the next <see cref="Init"/>.</summary>
        public void Park(Vector3 at, Quaternion turn)
        {
            parked = true;
            RenderPosition = at;
            transform.SetPositionAndRotation(at, turn);
            if (visual == null) return;
            if (!visual.Full) visual.Full = true; // to be looked at from close up
            visual.Animate(0f, 0f, 0f, 0f, 0f, false);
        }

        VehicleInput ReadInput(DriveSession s)
        {
            var inp = showDriving ? show.Update(s.car, s.track, s.q, DriveSession.Dt)
                    : botDriving ? VehicleInput.Auto(bot.Update(s.car, s.track, s.q.s, DriveSession.Dt))
                    : steering != null ? VehicleInput.Thumb(steering.Steer, steering.Gas, steering.Brake) : VehicleInput.Auto(0f);
            if (!controlsEnabled) inp = new VehicleInput { brake = 1f }; // waiting for the start, or stopping after a crash
            LastSteer = inp.steer;
            LastThrottle = inp.throttle; LastBrake = inp.brake;
            Braking = inp.brake > VehicleInput.EngineBraking + (Braking ? 0.01f : 0.04f); // a trembling thumb must not make the lights flicker
            return inp;
        }

        void Update()
        {
            if (Session == null || parked) return;
            Sim.p = tuning.parameters; // live inspector edits
            Session.Advance(Time.deltaTime, ReadInput);
            if (Session.offRoad && respawnWhenOffRoad)
            {
                OffRoadCount++;
                Session.Respawn(Session.q.s, 12f);
                show.Reset();
                stance.Land();
            }
            ApplyPose(Session.Alpha);
            AnimateVisuals(Time.deltaTime);
            Headlamps.Shine(Entry, RenderPosition, transform.rotation * Quaternion.AngleAxis(stance.Lean.y, Vector3.right) * Quaternion.AngleAxis(-stance.Lean.x, Vector3.forward));
        }

        /// <summary>World position of the car at render time (interpolated).</summary>
        public Vector3 RenderPosition { get; private set; }
        /// <summary>Heading at render time (rad, simulation convention).</summary>
        public float RenderTheta { get; private set; }

        /// <summary>How fast a wheel has gone up or down a kerb since this was last read (m/s).</summary>
        public float KerbHit { get => stance.KerbHit; set => stance.KerbHit = value; }

        /// <summary>Puts the car where it is between two steps of the physics.</summary>
        void ApplyPose(float alpha)
        {
            var s = Session;
            float x = Mathf.Lerp(s.prevX, Sim.x, alpha);
            float y = Mathf.Lerp(s.prevY, Sim.y, alpha);
            RenderTheta = s.prevTheta + Mathf.DeltaAngle(s.prevTheta * Mathf.Rad2Deg, Sim.theta * Mathf.Rad2Deg) * Mathf.Deg2Rad * alpha;
            stance.Stand(s.track, s.q, s.prevX, s.prevY, x, y, RenderTheta, tuning.parameters, tuning.trackWidth, Time.deltaTime);
            RenderPosition = stance.Position;
            transform.SetPositionAndRotation(stance.Position, stance.Rotation);
        }

        /// <summary>Height of the ground under a world point near the car.</summary>
        public float GroundAt(Vector3 p) => Session != null ? CarStance.GroundAt(Session.track, Session.q, Session.prevX, Session.prevY, p.x, p.z) : 0f;

        /// <summary>Swap the car: handling from the catalogue and its detailed model (placeholder if missing).</summary>
        public void SetCar(CarEntry entry, int paint)
        {
            Entry = entry;
            if (visual != null) Destroy(visual.gameObject);
            foreach (Transform child in transform) Destroy(child.gameObject);
            body = null; frontWheels = new Transform[0]; rearWheels = new Transform[0];
            // work on a copy, so switching cars never rewrites the tuning asset (in the Editor it would persist)
            if (!ownsTuning) { tuning = Instantiate(tuning); ownsTuning = true; }
            tuning.parameters = entry.physics.WithGameTune();
            tuning.displayName = entry.displayName;
            tuning.wheelRadius = entry.wheelRadius;
            tuning.bodyLength = entry.length; tuning.bodyWidth = entry.width; tuning.bodyHeight = entry.height;
            if (Sim != null) Sim.p = tuning.parameters;
            visual = CarVisual.Create(transform, entry, paint);
            if (visual == null) CarRig.Build(this, entry.paints.Length > 0 ? entry.paints[paint % entry.paints.Length].color : Color.grey);
        }

        void AnimateVisuals(float dt)
        {
            stance.Spring(Sim.ax, Sim.ay, dt);
            var lean = stance.Lean;
            if (body != null)
                // positive ay = accelerating left, so the body leans right: in Unity a positive
                // rotation about +Z lifts the right side, hence the minus. Positive X = nose down.
                body.localRotation = Quaternion.Euler(lean.y, 0f, -lean.x);

            float r = Mathf.Max(0.2f, visual != null ? visual.Entry.wheelRadius : tuning.wheelRadius);
            wheelSpin = (wheelSpin + Sim.vLong / r * Mathf.Rad2Deg * dt) % 360f;
            float steerDeg = -Sim.steerAngle * Mathf.Rad2Deg; // positive sim steer = left = negative Unity yaw
            // rear wheels spin faster than the road while sliding under power
            rearSpin = (rearSpin + Sim.vLong * (1f + Sim.rearSliding * 0.35f) / r * Mathf.Rad2Deg * dt) % 360f;
            if (visual != null)
            {
                visual.Animate(lean.x, lean.y, steerDeg, wheelSpin, rearSpin, brakeLights);
                return;
            }
            foreach (var t in frontWheels) if (t) t.localRotation = Quaternion.Euler(wheelSpin, steerDeg, 0f);
            foreach (var t in rearWheels) if (t) t.localRotation = Quaternion.Euler(rearSpin, 0f, 0f);
        }
    }
}
