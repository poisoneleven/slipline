using System;
using System.Text;

namespace Slipline.Core
{
    /// <summary>Where the car of a recorded run was at a moment, and how it moved: the same numbers as in <see cref="DriftVehicleSim"/>.</summary>
    public struct GhostPose
    {
        /// <summary>Place (m) and heading (rad).</summary>
        public float x, y, theta;
        /// <summary>Front wheel angle (rad), positive = left.</summary>
        public float steerAngle;
        /// <summary>Speed along the nose (m/s), and how fast it changed in the car's frame (forward, left; m/s²).</summary>
        public float vLong, ax, ay;
    }

    /// <summary>
    /// A run to drive against: it was written down ten times a second (<see cref="GhostRecorder"/>), and in between the car went
    /// along a smooth curve through those places. A lap of the Nordschleife takes up about 40 KB.
    ///
    /// The file: "RUN1", how often it was written down (4 bytes), the score (8), the car's name (its length in one byte), and then
    /// for each time the place, the heading and the front wheels, all in whole <see cref="Metre"/>ths, <see cref="Turn"/>ths and so
    /// on. Place and heading are what they differ from going on as before, the wheels from the time before. A small number needs
    /// fewer bytes: seven bits in each, and the eighth says that more follow.
    /// </summary>
    public sealed class GhostRun
    {
        /// <summary>Steps of the physics from one time to the next, and the seconds that is.</summary>
        public const int Steps = 12;
        public const float Every = Steps * DriveSession.Dt;
        /// <summary>How fine the numbers in the file are: parts of a metre, of a full turn, and of a rad for the front wheels.</summary>
        internal const float Metre = 200f, Turn = 4096f / (2f * MathF.PI), Wheel = 100f;

        public readonly string car;
        public readonly long score;
        readonly float[] x, y, theta, wheel;

        /// <summary>How long it lasted (s).</summary>
        public float Length => (x.Length - 1) * Every;

        public GhostRun(byte[] file)
        {
            if (file.Length < 17 || file[0] != 'R' || file[1] != 'U' || file[2] != 'N' || file[3] != '1') throw new FormatException("not a recorded run");
            int n = BitConverter.ToInt32(file, 4), at = 17 + file[16];
            score = BitConverter.ToInt64(file, 8);
            if (n < 2 || (long)at + 4L * n > file.Length) throw new FormatException("the recorded run is cut off");
            car = Encoding.ASCII.GetString(file, 17, file[16]);
            x = new float[n]; y = new float[n]; theta = new float[n]; wheel = new float[n];
            int px = 0, dx = 0, py = 0, dy = 0, pt = 0, dt = 0, pw = 0;
            for (int i = 0; i < n; i++)
            {
                Follow(ref px, ref dx, Number(file, ref at), i); x[i] = px / Metre;
                Follow(ref py, ref dy, Number(file, ref at), i); y[i] = py / Metre;
                Follow(ref pt, ref dt, Number(file, ref at), i); theta[i] = pt / Turn;
                pw += Number(file, ref at); wheel[i] = pw / Wheel;
            }
            if (at != file.Length) throw new FormatException($"{file.Length - at} bytes too many");
        }

        static void Follow(ref int value, ref int step, int off, int i)
        {
            step = i == 0 ? 0 : step + off;
            value += i == 0 ? off : step;
        }

        static int Number(byte[] file, ref int at)
        {
            uint v = 0;
            for (int shift = 0; shift < 35; shift += 7)
            {
                if (at >= file.Length) throw new FormatException("the recorded run is cut off");
                byte b = file[at++];
                v |= (uint)(b & 127) << shift;
                if (b < 128) return (int)(v >> 1) ^ -(int)(v & 1);
            }
            throw new FormatException("the recorded run is damaged");
        }

        /// <summary>Where the car was so many steps of the physics after the start, and a share of the next one.</summary>
        public GhostPose At(int step, float share)
        {
            int i = Math.Max(0, Math.Min(x.Length - 2, step / Steps));
            float t = MathF.Max(0f, MathF.Min(1f, (step - i * Steps + share) / Steps));
            var p = new GhostPose();
            Curve(x, i, t, out p.x, out float vx, out float ax);
            Curve(y, i, t, out p.y, out float vy, out float ay);
            Curve(theta, i, t, out p.theta, out _, out _);
            p.steerAngle = wheel[i] + (wheel[i + 1] - wheel[i]) * t;
            float c = MathF.Cos(p.theta), s = MathF.Sin(p.theta);
            p.vLong = vx * c + vy * s; p.ax = ax * c + ay * s; p.ay = ay * c - ax * s;
            return p;
        }

        /// <summary>A smooth curve (Catmull-Rom) from number i to the next one: its value, how fast it changes, and how fast that does.</summary>
        static void Curve(float[] v, int i, float t, out float value, out float speed, out float force)
        {
            float b = v[i], c = v[i + 1], a = i > 0 ? v[i - 1] : 2f * b - c, d = i + 2 < v.Length ? v[i + 2] : 2f * c - b;
            // from b on, as differences: at kilometres from the origin there is little room left behind the decimal point
            a -= b; c -= b; d -= b;
            float k1 = 0.5f * (c - a), k2 = 0.5f * (2f * a + 4f * c - d), k3 = 0.5f * (d - a - 3f * c);
            value = b + t * (k1 + t * (k2 + t * k3));
            speed = (k1 + t * (2f * k2 + t * 3f * k3)) / Every;
            force = (2f * k2 + t * 6f * k3) / (Every * Every);
        }
    }

    /// <summary>Writes down a run while it is driven, for <see cref="GhostRun"/>.</summary>
    public sealed class GhostRecorder
    {
        /// <summary>After an hour it stops: nobody waits for that ghost any more.</summary>
        const int Most = 36000;

        byte[] file = new byte[1 << 16];
        int at, marks;
        int px, dx, py, dy, pt, dt, pw;

        public void Start(string car)
        {
            marks = 0; px = dx = py = dy = pt = dt = pw = 0;
            at = Encoding.ASCII.GetBytes("RUN1", 0, 4, file, 0) + 12; // the numbers come at the end
            int name = Encoding.ASCII.GetBytes(car, 0, Math.Min(car.Length, 255), file, at + 1);
            file[at] = (byte)name;
            at += 1 + name;
        }

        /// <summary>Call once per physics step, after the run's own.</summary>
        public void Step(DriftRun run)
        {
            if (run.phase != RunPhase.Driving || run.Steps < marks * GhostRun.Steps || marks >= Most) return;
            if (at + 20 > file.Length) Array.Resize(ref file, file.Length * 2);
            var car = run.session.car;
            Put(ref px, ref dx, (int)MathF.Round(car.x * GhostRun.Metre));
            Put(ref py, ref dy, (int)MathF.Round(car.y * GhostRun.Metre));
            // the heading may start again at the other end of the circle: the shorter way round is the right one
            int turn = (int)MathF.Round(car.theta * GhostRun.Turn), circle = (int)MathF.Round(2f * MathF.PI * GhostRun.Turn);
            Put(ref pt, ref dt, marks == 0 ? turn : pt + ((turn - pt) % circle + circle + circle / 2) % circle - circle / 2);
            int wheel = (int)MathF.Round(car.steerAngle * GhostRun.Wheel);
            Number(wheel - pw); pw = wheel;
            marks++;
        }

        void Put(ref int value, ref int step, int now)
        {
            Number(marks == 0 ? now : now - value - step);
            step = marks == 0 ? 0 : now - value;
            value = now;
        }

        void Number(int n)
        {
            uint v = (uint)(n << 1) ^ (uint)(n >> 31);
            for (; v > 127; v >>= 7) file[at++] = (byte)(v | 128);
            file[at++] = (byte)v;
        }

        /// <summary>The run as a file, or null if it was too short to drive against.</summary>
        public byte[] File(long score)
        {
            if (marks < 2) return null;
            BitConverter.GetBytes(marks).CopyTo(file, 4);
            BitConverter.GetBytes(score).CopyTo(file, 8);
            var done = new byte[at];
            Array.Copy(file, done, at);
            return done;
        }
    }
}
