using System;
using Slipline.Core;
using UnityEngine;

namespace Slipline
{
    /// <summary>
    /// How a car stands on the road and moves on its springs: the player's car and the ghost. On the road's slope, and over
    /// kerbs with each wheel where the ground is under it. Only the kerbs are smoothed a little, as tyres and springs do;
    /// following the slope late would make the car float.
    /// </summary>
    [Serializable]
    public sealed class CarStance
    {
        [Tooltip("Body roll per g of lateral acceleration (degrees). 1.7 as measured in Drifto: about 3° in a hard drift.")]
        public float rollPerG = 1.7f;
        [Tooltip("Body pitch per g of longitudinal acceleration (degrees).")]
        public float pitchPerG = 1.5f;
        public float frequency = 2.2f;
        public float damping = 0.55f;
        const float MaxRoll = 3.2f, MaxPitch = 2f; // degrees, at the most extreme

        public Vector3 Position { get; private set; }
        public Quaternion Rotation { get; private set; } = Quaternion.identity;
        /// <summary>Degrees: x = how far the body leans to the right, y = how far its nose dips.</summary>
        public Vector2 Lean { get; private set; }
        /// <summary>How fast a wheel has gone up or down a kerb since this was last read (m/s).</summary>
        public float KerbHit { get; set; }

        // the ground under the wheels, compared with a level road at the same slope: how much higher, and tilted how
        Vector3 bump; // m, degrees along the car (+ = nose up), degrees across it (+ = left side up)
        Vector4 under; // the same for each wheel (m)
        Vector2 leaning; // how fast the body leans (degrees/s)
        bool settled;

        /// <summary>The car is somewhere else at once: it stands there, instead of easing to the ground.</summary>
        public void Land() => settled = false;

        /// <summary>And its springs are at rest.</summary>
        public void Rest() { settled = false; Lean = leaning = Vector2.zero; }

        /// <summary>Puts the car on the ground.</summary>
        /// <param name="q">The road beside a place nearby, (atX, atY) in simulation coordinates.</param>
        /// <param name="width">From the left wheels to the right ones (m).</param>
        public void Stand(TrackPath track, in TrackQuery q, float atX, float atY, float x, float y, float theta, VehicleParams car, float width, float dt)
        {
            float c = Mathf.Cos(theta), sn = Mathf.Sin(theta), hc = Mathf.Cos(q.heading), hs = Mathf.Sin(q.heading);
            float at = q.s + (x - atX) * hc + (y - atY) * hs, z = track.Z(at), grade = track.Grade(at);

            float front = car.cgToFront, rear = car.cgToRear, side = width * 0.5f;
            var road = q;
            float Wheel(float along, float left)
            {
                float dx = c * along - sn * left, dy = sn * along + c * left;
                return GroundAt(track, road, atX, atY, x + dx, y + dy) - z - grade * (dx * hc + dy * hs);
            }
            float fl = Wheel(front, side), fr = Wheel(front, -side), rl = Wheel(-rear, side), rr = Wheel(-rear, -side);
            var now = new Vector3((fl + fr + rl + rr) * 0.25f,
                                  Mathf.Atan2((fl + fr - rl - rr) * 0.5f, front + rear) * Mathf.Rad2Deg,
                                  Mathf.Atan2((fl + rl - fr - rr) * 0.5f, 2f * side) * Mathf.Rad2Deg);
            var wheels = new Vector4(fl, fr, rl, rr);
            if (settled && dt > 0f)
                for (int i = 0; i < 4; i++) KerbHit = Mathf.Max(KerbHit, Mathf.Abs(wheels[i] - under[i]) / dt);
            under = wheels;
            bump = settled ? Vector3.Lerp(bump, now, 1f - Mathf.Exp(-22f * dt)) : now;
            settled = true;

            Position = new Vector3(x, z + bump.x, y);
            // forwards and to the right on the slope of the road; the kerbs tilt the car on top of that
            var ahead = new Vector3(c, grade * (c * hc + sn * hs), sn);
            var right = new Vector3(sn, grade * (sn * hc - c * hs), -c);
            Rotation = Quaternion.LookRotation(ahead, Vector3.Cross(ahead, right)) * Quaternion.Euler(-bump.y, 0f, -bump.z);
        }

        /// <summary>Height of the ground at a place near (atX, atY), where the road is as q says (simulation coordinates).</summary>
        public static float GroundAt(TrackPath track, in TrackQuery q, float atX, float atY, float x, float y)
        {
            float c = Mathf.Cos(q.heading), sn = Mathf.Sin(q.heading), dx = x - atX, dy = y - atY;
            return track.Ground(q.s + dx * c + dy * sn, q.lateral - dx * sn + dy * c);
        }

        /// <summary>The body on its springs: a damped one pulls it to where the car's acceleration (forward, left; m/s²) leans it.</summary>
        public void Spring(float ax, float ay, float dt)
        {
            var target = new Vector2(Mathf.Clamp(ay / DriftVehicleSim.G * rollPerG, -MaxRoll, MaxRoll), Mathf.Clamp(-ax / DriftVehicleSim.G * pitchPerG, -MaxPitch, MaxPitch));
            float w = 2f * Mathf.PI * frequency;
            var lean = Lean;
            // fixed small steps (semi-implicit): a single big step at a low frame rate or after a
            // hitch would overshoot and grow until the body flipped over
            for (float left = Mathf.Min(dt, 0.25f); left > 0f;)
            {
                float h = Mathf.Min(left, 1f / 240f);
                leaning += ((target - lean) * (w * w) - leaning * (2f * damping * w)) * h;
                lean += leaning * h;
                left -= h;
            }
            Lean = new Vector2(Mathf.Clamp(lean.x, -MaxRoll * 1.5f, MaxRoll * 1.5f), Mathf.Clamp(lean.y, -MaxPitch * 1.5f, MaxPitch * 1.5f));
        }
    }
}
