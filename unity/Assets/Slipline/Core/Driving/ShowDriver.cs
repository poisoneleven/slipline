using System;

namespace Slipline.Core
{
    /// <summary>
    /// Drives the car behind the menu: long drifts that begin and end slowly.
    ///
    /// It looks a few seconds down the road and works out how to turn the steering as gently as possible on the way: the car
    /// may leave the middle of the road a little, its nose should neither swing quickly nor start to swing suddenly. So it
    /// turns in long before a bend, lets the tail come round slowly, and swings over from one bend to the next in one
    /// movement. The plan is made with the handling law itself (<see cref="DriftVehicleSim"/>) and made anew from where the
    /// car really is, twenty times a second. Each time the last plan is improved by one step of Newton's method ("iLQR": the
    /// law is taken as straight lines around the last plan, and for those the best steering can be calculated in one go).
    ///
    /// The speed is the one at which the bends take a good-looking drift. It slows down for them in good time.
    /// </summary>
    public sealed class ShowDriver
    {
        // the plan
        const int Steps = 80;          // of Tick seconds each: four seconds
        const float Tick = 0.05f;      // s
        // what it costs: every metre away from the middle, every change of the drift angle, and every change of how fast the nose turns
        const float Aside = 0.015f;    // per m²
        const float Swing = 1f;        // per (rad/s)²
        const float Sudden = 0.06f;    // per (rad/s²)²

        // the speed
        const float Pretty = 0.56f;    // rad (32°): the drift it wants in a bend
        const float Fastest = 23f;     // m/s
        const float Slowing = 3f;      // m/s²: how gently it slows down for a bend
        const float Ready = 9f;        // m: it has slowed down this far before the bend needs it
        const float Pace = 2f;         // m: the steps in which it looks at the road for that
        const int Around = 5;          // steps to both sides: shorter bends count less, because it cuts them
        const int Ahead = 68;          // steps

        // along the plan: metres left of the road's middle, direction of travel against the road's, drift angle (+ = the nose
        // points left of the travel), how fast the nose turns (rad, rad/s), and what changes that (rad/s²)
        readonly float[] aside = new float[Steps + 1], off = new float[Steps + 1], drift = new float[Steps + 1], turning = new float[Steps + 1];
        readonly float[] push = new float[Steps];
        readonly float[] trial = new float[Steps];
        readonly float[] bend = new float[Steps], speed = new float[Steps], gas = new float[Steps];
        // the best answer: what to change in any case, and for every difference from the plan
        readonly float[] open = new float[Steps];
        readonly float[,] gain = new float[Steps, 4];
        readonly float[,] value = new float[4, 4], next = new float[4, 4], by = new float[4, 4], step = new float[4, 4];
        readonly float[] slope = new float[4], nextSlope = new float[4], steerBy = new float[4], rateBy = new float[4];
        // along the road: the speed it may have there, and what the bend of that place alone would allow ((m/s)²)
        readonly float[] allowed = new float[Ahead + 1], alone = new float[Ahead + 1];

        bool planned;
        float since;  // s since the last plan
        float pedal;  // throttle (positive) or brake (negative), eased

        public void Reset() { planned = false; since = 0f; pedal = 0.5f; }

        /// <summary>The bend of the road around distance s (1/m), as a driver sees it who may cut it a little.</summary>
        static float Bend(TrackPath track, float s)
        {
            float sum = 0f;
            for (int i = -Around; i <= Around; i++) sum += track.CurvatureAt(s + i * Pace);
            return sum / (2 * Around + 1);
        }

        /// <summary>The speed at which it would pass the road at distance s.</summary>
        public static float SpeedAt(DriftVehicleSim car, TrackPath track, float s)
        {
            var d = new ShowDriver();
            d.Speeds(car, track, s);
            return MathF.Sqrt(d.allowed[0]);
        }

        /// <summary>How fast it may be along the road ahead, to have slowed down gently for every bend.</summary>
        void Speeds(DriftVehicleSim car, TrackPath track, float s)
        {
            track.Ensure(s + (Ahead + Around + 1) * Pace);
            float force = car.TurningForce(Pretty, 18f, 0.6f), later = Fastest * Fastest;
            const int ready = (int)(Ready / Pace);
            for (int i = Ahead; i >= 0; i--)
            {
                float near = alone[i] = MathF.Min(Fastest * Fastest, force / MathF.Max(1e-4f, MathF.Abs(Bend(track, s + i * Pace))));
                for (int j = 1; j <= ready && i + j <= Ahead; j++) near = MathF.Min(near, alone[i + j]);
                allowed[i] = later = MathF.Min(later + 2f * Slowing * Pace, near);
            }
        }

        /// <summary>Call once per physics step.</summary>
        public VehicleInput Update(DriftVehicleSim car, TrackPath track, in TrackQuery q, float dt)
        {
            float v = MathF.Max(car.speed, 5f);
            if (!planned)
            {
                Array.Clear(push, 0, Steps); turning[0] = v * q.k;
                Plan(car, track, q, 25);
                planned = true; since = 0f;
            }
            else if (since >= Tick)
            {
                since -= Tick;
                turning[0] = turning[1];
                Array.Copy(push, 1, push, 0, Steps - 1); push[Steps - 1] = 0f;
                Plan(car, track, q, 1);
            }
            pedal += (Pedal(0, car.speed) - pedal) * MathF.Min(1f, 7f * dt);
            float throttle = MathF.Max(0f, pedal), brake = MathF.Max(0f, -pedal);
            float nose = turning[0] + push[0] * since;
            since += dt;
            float full = car.p.turnRate * MathF.Min(1f, v / car.p.turnFullSpeed);
            return new VehicleInput { steer = MathF.Max(-1f, MathF.Min(1f, nose / full)), throttle = throttle, brake = brake };
        }

        /// <summary>Throttle, or brake, for a place ahead (in steps of Pace metres) at a speed.</summary>
        float Pedal(float at, float v)
        {
            int j = Math.Min((int)at, Ahead - 1);
            float most = MathF.Sqrt(allowed[j] + (allowed[j + 1] - allowed[j]) * MathF.Min(1f, at - j));
            return MathF.Max(-1f, MathF.Min(1f, 0.3f + 0.6f * (most - v)));
        }

        /// <summary>Improves the plan from where the car is now.</summary>
        void Plan(DriftVehicleSim car, TrackPath track, in TrackQuery q, int times)
        {
            float travel = car.speed > 0.5f ? MathF.Atan2(car.vy, car.vx) : car.theta;
            aside[0] = q.lateral; off[0] = SteerBot.Wrap(travel - q.heading); drift[0] = -car.slipAngle;
            Look(car, track, q.s);
            float cost = Drive(car, push);
            for (int n = 0; n < times; n++)
            {
                Improve(car);
                bool better = false;
                for (float much = 1f; much > 0.05f && !better; much *= 0.5f)
                {
                    float c = Try(car, much);
                    if (c < cost) { cost = c; better = true; Array.Copy(trial, push, Steps); }
                }
                cost = Drive(car, push);
                if (!better) break;
            }
        }

        /// <summary>The road ahead: its bends, and how fast and with how much gas the car will be there.</summary>
        void Look(DriftVehicleSim car, TrackPath track, float s)
        {
            Speeds(car, track, s);
            float v = MathF.Max(car.speed, 5f), at = 0f;
            for (int i = 0; i < Steps; i++)
            {
                float p = Pedal(at / Pace, v), full = car.SpeedChange(drift[i], v), none = MathF.Min(0f, full);
                gas[i] = MathF.Max(0f, p); speed[i] = v; bend[i] = track.CurvatureAt(s + at);
                at += v * (1f + aside[i] * bend[i]) * Tick;
                v = MathF.Max(5f, v + (p > 0f ? none + (full - none) * p : none + p * 8f) * Tick);
            }
        }

        /// <summary>How far the travel turns towards the nose in one step, and how that changes with the angle between them.</summary>
        float Pulled(DriftVehicleSim car, int i, float angle, out float change)
        {
            float a = MathF.Abs(angle), share = Tick / speed[i], most = car.TurningForce(a, speed[i], gas[i]) * share;
            if (a <= most) { change = 1f; return angle; } // gripping: it goes where the nose points
            const float bit = 0.01f;
            change = (car.TurningForce(a + bit, speed[i], gas[i]) * share - most) / bit;
            return angle > 0f ? most : -most;
        }

        /// <summary>Drives the plan in the head, and says what it costs.</summary>
        float Drive(DriftVehicleSim car, float[] pushes)
        {
            float cost = 0f;
            for (int i = 0; i < Steps; i++) cost += Go(car, i, pushes[i]);
            return cost + End();
        }

        float End() => Aside * 4f * aside[Steps] * aside[Steps] + 4f * off[Steps] * off[Steps];

        float Go(DriftVehicleSim car, int i, float a)
        {
            float v = speed[i], k = bend[i];
            float w = turning[i] + a * Tick, angle = drift[i] + w * Tick;
            float pulled = Pulled(car, i, angle, out _);
            turning[i + 1] = w; drift[i + 1] = angle - pulled;
            off[i + 1] = off[i] + pulled - v * k * (1f + aside[i] * k) * Tick;
            aside[i + 1] = aside[i] + v * 0.5f * (off[i] + off[i + 1]) * Tick;
            float rate = (drift[i + 1] - drift[i]) / Tick;
            return (Aside * aside[i] * aside[i] + Swing * rate * rate + Sudden * a * a) * Tick;
        }

        // the last plan, kept while a changed one is tried
        readonly float[] aside0 = new float[Steps + 1], off0 = new float[Steps + 1], drift0 = new float[Steps + 1], turning0 = new float[Steps + 1];

        /// <summary>Drives a changed plan: what was calculated to be better, or a part of it.</summary>
        float Try(DriftVehicleSim car, float much)
        {
            float cost = 0f;
            for (int i = 0; i < Steps; i++)
            {
                float a = push[i] + much * open[i] + gain[i, 0] * (aside[i] - aside0[i]) + gain[i, 1] * (off[i] - off0[i])
                    + gain[i, 2] * (drift[i] - drift0[i]) + gain[i, 3] * (turning[i] - turning0[i]);
                trial[i] = a; cost += Go(car, i, a);
            }
            return cost + End();
        }

        /// <summary>From the end of the plan back to now: the change of steering that saves the most, if the law were straight lines.</summary>
        void Improve(DriftVehicleSim car)
        {
            Array.Copy(aside, aside0, Steps + 1); Array.Copy(off, off0, Steps + 1); Array.Copy(drift, drift0, Steps + 1); Array.Copy(turning, turning0, Steps + 1);
            Array.Clear(value, 0, 16); Array.Clear(slope, 0, 4);
            value[0, 0] = Aside * 4f; value[1, 1] = 4f; slope[0] = Aside * 4f * aside[Steps]; slope[1] = 4f * off[Steps];
            for (int i = Steps - 1; i >= 0; i--)
            {
                float v = speed[i], k = bend[i];
                Pulled(car, i, drift[i] + turning[i + 1] * Tick, out float g);
                // how the next state changes with this one (by) and with the push (steerBy)
                Array.Clear(by, 0, 16);
                by[1, 0] = -v * k * k * Tick; by[1, 1] = 1f; by[1, 2] = g; by[1, 3] = g * Tick; steerBy[1] = g * Tick * Tick;
                float half = 0.5f * v * Tick;
                by[0, 0] = 1f + half * by[1, 0]; by[0, 1] = half * 2f; by[0, 2] = half * by[1, 2]; by[0, 3] = half * by[1, 3]; steerBy[0] = half * steerBy[1];
                by[2, 2] = 1f - g; by[2, 3] = (1f - g) * Tick; steerBy[2] = (1f - g) * Tick * Tick;
                by[3, 3] = 1f; steerBy[3] = Tick;
                // and how fast the drift angle changes
                float rate = (drift[i + 1] - drift[i]) / Tick;
                rateBy[0] = rateBy[1] = 0f; rateBy[2] = -g / Tick; rateBy[3] = 1f - g; float rateSteer = (1f - g) * Tick;

                // what the rest of the way costs, seen from here
                float uu = Sudden * Tick + Swing * Tick * rateSteer * rateSteer, u = Sudden * Tick * push[i] + Swing * Tick * rate * rateSteer;
                for (int r = 0; r < 4; r++)
                {
                    float line = 0f;
                    for (int c = 0; c < 4; c++) line += value[r, c] * steerBy[c];
                    uu += steerBy[r] * line; u += steerBy[r] * slope[r];
                    for (int c = 0; c < 4; c++) { float sum = 0f; for (int m = 0; m < 4; m++) sum += value[r, m] * by[m, c]; step[r, c] = sum; }
                }
                for (int c = 0; c < 4; c++)
                {
                    float ux = Swing * Tick * rateSteer * rateBy[c];
                    for (int r = 0; r < 4; r++) ux += steerBy[r] * step[r, c];
                    gain[i, c] = -ux / uu;
                }
                open[i] = -u / uu;
                for (int r = 0; r < 4; r++)
                {
                    float sum = Swing * Tick * rate * rateBy[r];
                    for (int m = 0; m < 4; m++) sum += by[m, r] * slope[m];
                    if (r == 0) sum += Aside * Tick * aside[i];
                    nextSlope[r] = sum + gain[i, r] * u;
                    for (int c = 0; c < 4; c++)
                    {
                        float cell = Swing * Tick * rateBy[r] * rateBy[c] - gain[i, r] * uu * gain[i, c];
                        for (int m = 0; m < 4; m++) cell += by[m, r] * step[m, c];
                        next[r, c] = cell;
                    }
                }
                next[0, 0] += Aside * Tick;
                for (int r = 0; r < 4; r++) { slope[r] = nextSlope[r]; for (int c = 0; c < 4; c++) value[r, c] = 0.5f * (next[r, c] + next[c, r]); }
            }
        }
    }
}
