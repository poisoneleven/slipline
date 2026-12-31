using System;
using System.Runtime.InteropServices;

namespace Slipline.Core
{
    /// <summary>What the smoke is seen from: a camera, in the car's world (x, y on the ground, z up).</summary>
    public struct SmokeView
    {
        public float x, y, z;
        public float forwardX, forwardY, forwardZ, rightX, rightY, rightZ, upX, upY, upZ;
        /// <summary>Tangents of half the angle of view.</summary>
        public float high, wide;
        /// <summary>Where the sun is: a unit vector towards it.</summary>
        public float sunX, sunY, sunZ;
    }

    /// <summary>A corner of a puff, as the graphics card gets it (TyreEffects.Layout, Smoke.shader).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct SmokeCorner
    {
        /// <summary>In Unity's world: y is up.</summary>
        public float x, y, z;
        /// <summary>Its own colour. a: 255 smoke, 0 the shadow of smoke on the ground.</summary>
        public byte r, g, b, a;
        /// <summary>Place in the sheet for the moment before and the one after.</summary>
        public float u, v, u2, v2;
        /// <summary>How much of the moment after; how thick; height above the ground; radius of the puff.</summary>
        public float blend, thick, above, radius;
        /// <summary>The sun as the picture of the puff sees it: from the right, from above, from the viewer's side.</summary>
        public float sunRight, sunUp, sunFront;

        public const int Size = 15 * 4;
    }

    /// <summary>
    /// The smoke of the rear tyres: puffs that leave the tyres, are pulled along in the car's wake, swirl, rise, grow and thin
    /// out. Engine-free, so that the tests can measure it: how much of it there is, and how much work it is to draw.
    ///
    /// Each puff is one of a few real, simulated clouds of smoke that unfold in 16 moments (tools/build-smoke); the shader lights
    /// them. A tyre leaves an unbroken trail: puffs come evenly along its way, however long a frame takes. Most of them
    /// live only briefly and make the dense white smoke at the tyre; every third stays and drifts off as a thin bluish cloud.
    ///
    /// All of it lives in arrays that are made once.
    /// </summary>
    public sealed class TyreSmoke
    {
        public enum Kind : byte { Smoke, Dust, Plaster }

        struct Puff
        {
            public float x, y, z, ground, slopeX, slopeY; // middle of it; the ground below, and how much that rises per metre
            public float vx, vy, vz;
            public float age, life, birth, wider, radius, dense, turn, spin, phase; // birth, radius: its size when it left the tyre and now; wider: how fast it grows at first
            public byte look; public Kind kind; public bool casts; // a shadow
        }

        /// <summary>Most puffs there can be at once.</summary>
        public const int Most = 340;
        /// <summary>Corners of the shape a puff is drawn in: drawn closely around the cloud, so that there is little empty space to draw (<see cref="SmokeShapes"/>).</summary>
        public const int Corners = 8;
        /// <summary>The sheet: this many looks, each with its moments in two rows of eight.</summary>
        public const int Looks = 4, Moments = 16, Across = 8;

        /// <summary>1: as designed; less for slow devices.</summary>
        public float amount = 1f;

        /// <summary>Most shapes there can be to draw: puffs and shadows.</summary>
        public const int MostShapes = Most + Most / 2;

        readonly Puff[] puffs = new Puff[Most];
        readonly float[] depth = new float[Most];
        readonly int[] order = new int[Most];
        readonly Rng rng;
        readonly float[] owed = new float[2], lastX = new float[2], lastY = new float[2], lastZ = new float[2];
        readonly bool[] on = new bool[2];
        int count; float time;

        /// <summary>The corners to draw: shadows on the ground, then the puffs from the farthest to the nearest.</summary>
        public readonly SmokeCorner[] corners = new SmokeCorner[MostShapes * Corners];

        /// <summary>Puffs in the air, and what there is to draw of them, shadows included.</summary>
        public int Count => count;
        public int Shown { get; private set; }
        /// <summary>How often the picture is filled by what there is to draw: 1 = every pixel once.</summary>
        public float Work { get; private set; }

        public TyreSmoke(int seed = 7) { rng = new Rng(seed); }

        /// <summary>No smoke in the air.</summary>
        public void Clear()
        {
            count = 0; Shown = 0; Work = 0f;
            for (int w = 0; w < 2; w++) { owed[w] = 0f; on[w] = false; }
        }

        static float Clamp01(float v) => v < 0f ? 0f : v > 1f ? 1f : v;

        /// <summary>How hard a tyre smokes (0..1) at this drift angle (degrees) and speed (m/s). Drifto's smoke starts at 5 to 6 degrees.</summary>
        public static float Slide(float driftDeg, float speed) => Clamp01((driftDeg - 5f) / 25f) * Clamp01((speed - 4f) / 10f);

        /// <summary>
        /// Lets a rear tyre smoke on its way from where it was a frame ago to here.
        /// </summary>
        /// <param name="wheel">0 or 1.</param>
        /// <param name="x">Where the tyre touches the ground, z: how high that is.</param>
        /// <param name="vx">The car's speed over the ground (m/s).</param>
        /// <param name="slopeX">How much the ground rises per metre along x, and along y.</param>
        /// <param name="hard">0..1, see <see cref="Slide"/>.</param>
        public void Emit(int wheel, float x, float y, float z, float vx, float vy, float slopeX, float slopeY, float hard, Kind kind, float dt)
        {
            float speed = MathF.Sqrt(vx * vx + vy * vy);
            float dx = x - lastX[wheel], dy = y - lastY[wheel], dz = z - lastZ[wheel];
            bool fresh = !on[wheel] || dx * dx + dy * dy > 25f; // the first puff, or the car was put back on the road
            lastX[wheel] = x; lastY[wheel] = y; lastZ[wheel] = z;
            on[wheel] = hard > 0.01f && dt > 0f;
            if (!on[wheel]) { owed[wheel] = 0f; return; }
            if (fresh) { dx = dy = dz = 0f; owed[wheel] = 0.5f; }

            float thin = kind == Kind.Smoke ? 1f : 0.55f;
            float rate = (8f + speed * PerMetre) * (0.62f + 0.38f * hard) * thin * amount; // puffs per second
            float before = owed[wheel];
            owed[wheel] += rate * dt;
            int n = (int)owed[wheel];
            for (int i = 1; i <= n; i++)
            {
                float ago = dt * (1f - Clamp01((i - before) / (rate * dt))); // when in this frame it left the tyre
                Add(x - dx * (ago / dt), y - dy * (ago / dt), z - dz * (ago / dt), vx, vy, speed, slopeX, slopeY, hard, kind, ago);
            }
            owed[wheel] -= n;
        }

        /// <summary>Puffs per metre of a tyre's way when it smokes hardest.</summary>
        const float PerMetre = 3.1f;
        /// <summary>The share of the car's speed that smoke is pulled along with at first.</summary>
        const float Wake = 0.36f;

        void Add(float x, float y, float z, float vx, float vy, float speed, float slopeX, float slopeY, float hard, Kind kind, float ago)
        {
            if (count == Most) return; // never happens at normal frame rates (tests)
            ref var p = ref puffs[count++];
            bool stays = rng.Next() < 0.36f;
            float s = 0.22f + 0.12f * rng.Next();
            p.birth = s * (kind == Kind.Smoke ? 0.85f + 0.25f * hard : 1f);
            p.life = (stays ? rng.Range(1.5f, 2.9f) : rng.Range(0.34f, 0.62f)) * (0.55f + 0.45f * hard);
            p.age = 0f;
            float wake = Wake * rng.Range(0.75f, 1.2f), wild = 0.35f + 0.035f * speed;
            p.vx = vx * wake + wild * rng.Range(-1f, 1f); p.vy = vy * wake + wild * rng.Range(-1f, 1f); p.vz = rng.Range(0.35f, 1.25f);
            p.x = x + rng.Range(-0.09f, 0.09f); p.y = y + rng.Range(-0.09f, 0.09f); p.ground = z; p.z = z + p.birth * rng.Range(0.6f, 0.95f);
            p.slopeX = slopeX; p.slopeY = slopeY;
            p.dense = (0.30f + 0.70f * hard) * rng.Range(0.7f, 1.3f) * (kind == Kind.Smoke ? 1f : 0.42f);
            p.turn = rng.Range(0f, 2f * MathF.PI); p.spin = rng.Range(-0.7f, 0.7f); p.phase = rng.Next() * 1.6f;
            p.look = (byte)Math.Min(Looks - 1, (int)(rng.Next() * Looks)); p.kind = kind; p.casts = rng.Next() < 0.42f;
            p.wider = (0.55f + 0.082f * speed) * rng.Range(0.8f, 1.2f);
            p.radius = p.birth;
            Move(ref p, ago);
        }

        /// <summary>Radius of the picture of a puff, in metres, at this age (s).</summary>
        static float Radius(in Puff p) => p.birth + p.wider * 0.55f * (1f - MathF.Exp(-p.age / 0.55f)) + 0.3f * p.age;

        void Move(ref Puff p, float dt)
        {
            p.age += dt;
            float slow = MathF.Exp(-dt / 0.62f);
            // the air is full of eddies about as large as a car
            float a = 1.15f * p.x + 0.7f * time, b = 1.05f * p.y - 0.6f * time, eddy = 1.5f * dt * MathF.Min(1f, p.age * 3f);
            p.vx = p.vx * slow + eddy * (MathF.Sin(b + 1.9f * MathF.Sin(a * 0.6f)) + 0.35f);
            p.vy = p.vy * slow + eddy * (MathF.Sin(a + 1.7f * MathF.Sin(b * 0.7f)) + 0.15f);
            p.vz = 0.34f + (p.vz - 0.34f) * MathF.Exp(-dt / 0.45f);
            float climb = (p.vx * p.slopeX + p.vy * p.slopeY) * dt; // smoke over a hill goes along with the ground
            p.ground += climb; p.x += p.vx * dt; p.y += p.vy * dt; p.z += climb + p.vz * dt;
            p.radius = Radius(p);
            p.turn += p.spin * dt; p.spin *= MathF.Exp(-dt / 1.2f);
        }

        /// <summary>Lets time pass for all smoke in the air. Call it before <see cref="Emit"/>.</summary>
        public void Step(float dt)
        {
            time += dt;
            for (int i = count - 1; i >= 0; i--)
            {
                ref var p = ref puffs[i];
                if (p.age + dt >= p.life) { puffs[i] = puffs[--count]; continue; }
                Move(ref p, dt);
            }
        }

        /// <summary>How thick a puff is now, as a share of the simulated one.</summary>
        static float Thickness(in Puff p)
        {
            float t = p.age / p.life, fade = 1f - t * t; // the end
            return p.dense * Clamp01(p.age / 0.035f + 0.25f) * MathF.Pow(1f + p.age / 0.30f, -1.25f) * fade * fade;
        }

        /// <summary>
        /// Lists the puffs that are in the picture, the farthest first, in <see cref="corners"/>.
        /// </summary>
        /// <returns>How many shapes, each with <see cref="Corners"/> corners.</returns>
        public int List(in SmokeView v)
        {
            int n = 0; float fill = 0f;
            for (int i = 0; i < count; i++)
            {
                ref var p = ref puffs[i];
                float dx = p.x - v.x, dy = p.y - v.y, dz = p.z - v.z;
                float far = dx * v.forwardX + dy * v.forwardY + dz * v.forwardZ;
                if (far < Nearest || far > 120f) continue;
                float right = dx * v.rightX + dy * v.rightY + dz * v.rightZ, up = dx * v.upX + dy * v.upY + dz * v.upZ, more = p.radius * 1.25f;
                if (MathF.Abs(right) > far * v.wide + more || MathF.Abs(up) > far * v.high + more) continue;
                order[n] = i; depth[n] = -far; n++;
            }
            Array.Sort(depth, order, 0, n);
            Shown = 0;
            for (int k = 0; k < n && Shown < Most / 2; k++)
            {
                ref var p = ref puffs[order[k]];
                float thick = Thickness(p) * Clamp01((-depth[k] - Nearest) / Fading);
                if (p.casts && thick > 0.03f) fill += Shadow(Shown++, p, v, thick * 1.5f);
            }
            for (int k = 0; k < n; k++)
            {
                ref var p = ref puffs[order[k]];
                float thick = Thickness(p) * Clamp01((-depth[k] - Nearest) / Fading);
                if (thick > 0.008f) fill += Put(Shown++, p, v, thick);
            }
            Work = fill;
            return Shown;
        }

        /// <summary>Smoke this close to the camera is not shown at all (m).</summary>
        const float Nearest = 1.7f;
        /// <summary>And over this distance behind that it comes into view.</summary>
        const float Fading = 2.6f;

        /// <summary>Which of the simulated moments a puff shows now: a cloud unfolds quickly at first.</summary>
        static float Moment(in Puff p) => MathF.Min((Moments - 1) * (1f - MathF.Exp(-p.age / 0.45f)) + p.phase, Moments - 1.001f);

        /// <summary>A puff, turned towards the camera.</summary>
        /// <returns>The share of the picture it covers.</returns>
        float Put(int at, in Puff p, in SmokeView v, float thick)
        {
            // it faces the camera, not the plane of the picture: so near the edge of a wide picture it looks as round as a real one
            float fx = p.x - v.x, fy = p.y - v.y, fz = p.z - v.z, far = MathF.Sqrt(fx * fx + fy * fy + fz * fz), one = 1f / MathF.Max(far, 0.01f);
            fx *= one; fy *= one; fz *= one;
            float rx = fy * v.upZ - fz * v.upY, ry = fz * v.upX - fx * v.upZ, rz = fx * v.upY - fy * v.upX; // forward x up = right
            one = 1f / MathF.Max(MathF.Sqrt(rx * rx + ry * ry + rz * rz), 0.01f); rx *= one; ry *= one; rz *= one;
            float ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
            float c = MathF.Cos(p.turn), s = MathF.Sin(p.turn);
            float ax = rx * c + ux * s, ay = ry * c + uy * s, az = rz * c + uz * s, bx = ux * c - rx * s, by = uy * c - ry * s, bz = uz * c - rz * s;

            float moment = Moment(p); int first = (int)moment; float blend = moment - first;
            const float inside = 0.5f / Across; int shape = (p.look * Moments + first) * Corners * 2; var around = SmokeShapes.Corners;
            Cell(p.look, first, out float u0, out float v0); Cell(p.look, first + 1, out float u1, out float v1);
            float sr = v.sunX * ax + v.sunY * ay + v.sunZ * az, su = v.sunX * bx + v.sunY * by + v.sunZ * bz, sf = -(v.sunX * fx + v.sunY * fy + v.sunZ * fz);
            byte r, g, b;
            if (p.kind == Kind.Smoke) { r = 255; g = 255; b = 255; } else if (p.kind == Kind.Dust) { r = 180; g = 158; b = 128; } else { r = 214; g = 206; b = 194; }

            float radius = p.radius;
            for (int i = 0; i < Corners; i++)
            {
                float a = around[shape + i * 2] * (1f / 127f), o = around[shape + i * 2 + 1] * (1f / 127f);
                ref var k = ref corners[at * Corners + i];
                float x = p.x + radius * (ax * a + bx * o), y = p.y + radius * (ay * a + by * o), z = p.z + radius * (az * a + bz * o);
                k.x = x; k.y = z; k.z = y;
                k.u = u0 + a * inside; k.v = v0 + o * inside; k.u2 = u1 + a * inside; k.v2 = v1 + o * inside;
                k.blend = blend; k.thick = thick; k.above = z - p.ground; k.radius = radius;
                k.sunRight = sr; k.sunUp = su; k.sunFront = sf;
                k.r = r; k.g = g; k.b = b; k.a = 255;
            }
            return Covers(at, v);
        }

        /// <summary>The shadow of a puff on the ground.</summary>
        float Shadow(int at, in Puff p, in SmokeView v, float thick)
        {
            float level = MathF.Sqrt(v.sunX * v.sunX + v.sunY * v.sunY), sun = MathF.Max(v.sunZ, 0.1f), nx = level > 1e-3f ? v.sunX / level : 1f, ny = level > 1e-3f ? v.sunY / level : 0f;
            float aside = MathF.Max(0f, p.z - p.ground) * MathF.Min(level / sun, 4f), wide = p.radius * 0.9f, longer = wide * MathF.Min(MathF.Sqrt(1f + level * level / (sun * sun)), 3f);
            float cx = p.x - nx * aside, cy = p.y - ny * aside, c = MathF.Cos(p.turn), s = MathF.Sin(p.turn);
            int moment = (int)Moment(p), shape = (p.look * Moments + moment) * Corners * 2; var around = SmokeShapes.Corners;
            Cell(p.look, moment, out float u, out float w);
            const float inside = 0.5f / Across;
            for (int i = 0; i < Corners; i++)
            {
                float px = around[shape + i * 2] * (1f / 127f), py = around[shape + i * 2 + 1] * (1f / 127f), a = px * c - py * s, o = px * s + py * c;
                ref var k = ref corners[at * Corners + i];
                float dx = nx * longer * a - ny * wide * o, dy = ny * longer * a + nx * wide * o;
                k.x = cx + dx; k.z = cy + dy; k.y = p.ground + 0.045f + p.slopeX * (k.x - p.x) + p.slopeY * (k.z - p.y);
                k.u = k.u2 = u + px * inside; k.v = k.v2 = w + py * inside;
                k.blend = 0f; k.thick = thick; k.above = 1f; k.radius = p.radius;
                k.sunRight = 0f; k.sunUp = 1f; k.sunFront = 0f;
                k.r = k.g = k.b = k.a = 0;
            }
            return Covers(at, v);
        }

        /// <summary>The share of the picture that a shape covers (hardly too much where it goes over the edge).</summary>
        float Covers(int at, in SmokeView v)
        {
            float twice = 0f, lastX = 0f, lastY = 0f, firstX = 0f, firstY = 0f;
            for (int i = 0; i < Corners; i++)
            {
                ref var k = ref corners[at * Corners + i];
                float qx = k.x - v.x, qy = k.z - v.y, qz = k.y - v.z, q = MathF.Max(qx * v.forwardX + qy * v.forwardY + qz * v.forwardZ, 0.2f);
                float px = Limit((qx * v.rightX + qy * v.rightY + qz * v.rightZ) / (q * v.wide)), py = Limit((qx * v.upX + qy * v.upY + qz * v.upZ) / (q * v.high));
                if (i == 0) { firstX = px; firstY = py; } else twice += lastX * py - px * lastY;
                lastX = px; lastY = py;
            }
            return MathF.Abs(twice + lastX * firstY - firstX * lastY) * 0.125f;
        }

        static float Limit(float v) => v < -1f ? -1f : v > 1f ? 1f : v;

        /// <summary>Middle of a moment's picture in the sheet; v from the bottom, as Unity counts.</summary>
        static void Cell(int look, int moment, out float u, out float v)
        {
            u = (moment % Across + 0.5f) / Across; v = 1f - (look * (Moments / Across) + moment / Across + 0.5f) / Across;
        }
    }
}
