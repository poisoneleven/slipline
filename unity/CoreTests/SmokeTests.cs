using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Slipline.Core;

/// <summary>The smoke of the rear tyres: when there is any, whether its trail has gaps, what it hides and how much work it is.</summary>
static class SmokeTests
{
    const float Dt = 1f / 120f, Pitch = 20.15f * MathF.PI / 180f;

    public static void Run(Action<string, bool, string> check)
    {
        check("smoke: a corner is laid out as the graphics card expects it", Marshal.SizeOf<SmokeCorner>() == SmokeCorner.Size && (int)Marshal.OffsetOf<SmokeCorner>("r") == 12 && (int)Marshal.OffsetOf<SmokeCorner>("u") == 16 && (int)Marshal.OffsetOf<SmokeCorner>("blend") == 32 && (int)Marshal.OffsetOf<SmokeCorner>("sunRight") == 48, $"{Marshal.SizeOf<SmokeCorner>()} bytes");
        Trail(check);
        Laps(check);
    }

    /// <summary>A car that slides straight on at this speed and angle for some seconds, at this frame rate.</summary>
    static TyreSmoke Slide(float speed, float degrees, float seconds, int fps, out SmokeView view)
    {
        var smoke = new TyreSmoke(9); float dt = 1f / fps, x = 0f, nose = degrees * MathF.PI / 180f;
        for (int i = 0; i < seconds * fps; i++) { x += speed * dt; Frame(smoke, x, 0f, 0f, speed, 0f, nose, TyreSmoke.Slide(degrees, speed), 0f, dt); }
        view = Behind(x, 0f, 0f, nose, speed);
        return smoke;
    }

    static void Frame(TyreSmoke smoke, float x, float y, float z, float vx, float vy, float nose, float hard, float slope, float dt, TyreSmoke.Kind kind = TyreSmoke.Kind.Smoke)
    {
        smoke.Step(dt); float c = MathF.Cos(nose), s = MathF.Sin(nose);
        for (int w = 0; w < 2; w++) { float side = w == 0 ? 0.74f : -0.74f; smoke.Emit(w, x - c * 1.39f - s * side, y - s * 1.39f + c * side, z, vx, vy, slope, 0f, hard, kind, dt); }
    }

    /// <summary>The camera while driving (ChaseCamera), on an iPhone.</summary>
    static SmokeView Behind(float x, float y, float z, float nose, float speed)
    {
        float c = MathF.Cos(nose), s = MathF.Sin(nose), cp = MathF.Cos(Pitch), sp = MathF.Sin(Pitch), high = MathF.Tan((63.2f + 0.173f * 3.6f * speed) * 0.5f * MathF.PI / 180f), level = MathF.Cos(38f * MathF.PI / 180f), from = 128f * MathF.PI / 180f;
        return new SmokeView
        {
            x = x - c * 8.34f, y = y - s * 8.34f, z = z + 3.84f, forwardX = c * cp, forwardY = s * cp, forwardZ = -sp, rightX = s, rightY = -c, rightZ = 0f, upX = c * sp, upY = s * sp, upZ = cp,
            high = high, wide = high * 440f / 956f, sunX = MathF.Sin(from) * level, sunY = MathF.Cos(from) * level, sunZ = MathF.Sin(38f * MathF.PI / 180f),
        };
    }

    static void Trail(Action<string, bool, string> check)
    {
        var none = Slide(20f, 4f, 2f, 60, out var v); int without = none.Count + none.List(v);
        var some = Slide(20f, 10f, 2f, 60, out v); int little = some.Count; var full = Slide(20f, 30f, 2f, 60, out v); int much = full.Count;
        check("smoke: none while the tyres grip, and more the harder they slide", without == 0 && little > 20 && much > little * 1.2f, $"{without} puffs at 4 degrees, {little} at 10, {much} at 30");

        // the trail right behind the tyres: no empty stretch, whatever the frame rate
        string text = ""; bool even = true; float reference = 0f;
        foreach (int fps in new[] { 120, 60, 30, 15 })
        {
            var smoke = Slide(25f, 30f, 3f, fps, out v); int n = smoke.List(v); float gap = 0f; var at = new float[n]; int m = 0;
            for (int i = 0; i < n; i++) if (smoke.corners[i * TyreSmoke.Corners].a > 0) at[m++] = Middle(smoke, i, 0);
            Array.Sort(at, 0, m); for (int i = 1; i < m; i++) gap = MathF.Max(gap, at[i] - at[i - 1]);
            if (reference == 0f) reference = smoke.Count;
            even &= gap < 0.75f && MathF.Abs(smoke.Count / reference - 1f) < 0.12f; text += $"{fps} fps: {smoke.Count} puffs, gaps up to {gap:0.00} m; ";
        }
        check("smoke: an unbroken trail at any frame rate", even, text);

        // order, numbers, and nothing below the road
        int wrong = 0, bad = 0; float last = 1e9f, worst = 0f; int shown = full.List(Slide(20f, 30f, 2f, 60, out v) != null ? v : v); bool puffs = false;
        for (int i = 0; i < shown; i++)
        {
            ref var k = ref full.corners[i * TyreSmoke.Corners]; bool shadow = k.a == 0; if (!shadow) puffs = true; else if (puffs) wrong++;
            float far = (Middle(full, i, 0) - v.x) * v.forwardX + (Middle(full, i, 2) - v.y) * v.forwardY + (Middle(full, i, 1) - v.z) * v.forwardZ;
            if (!shadow) { worst = MathF.Max(worst, far - last); if (far > last + 0.01f) wrong++; last = far; }
            for (int c = 0; c < TyreSmoke.Corners; c++) { ref var q = ref full.corners[i * TyreSmoke.Corners + c]; if (!float.IsFinite(q.x + q.y + q.z + q.u + q.v + q.u2 + q.v2 + q.blend + q.thick + q.sunRight + q.sunUp + q.sunFront) || MathF.Min(MathF.Min(q.u, q.v), MathF.Min(q.u2, q.v2)) < 0f || MathF.Max(MathF.Max(q.u, q.v), MathF.Max(q.u2, q.v2)) > 1f || q.blend < 0f || q.blend > 1f) bad++; }
        }
        check("smoke: shadows first, then puffs from the farthest to the nearest", shown > 20 && wrong == 0 && bad == 0, $"{shown} shapes, {wrong} out of order (by up to {worst:0.000} m), {bad} corners with impossible numbers");
        full.Clear(); check("smoke: a fresh start leaves none in the air", full.Count == 0 && full.List(v) == 0, "");
    }

    /// <summary>Where the middle of a shape's picture is: its corners fit the cloud closely, so they are not evenly around it.</summary>
    static float Middle(TyreSmoke s, int shape, int axis)
    {
        ref var a = ref s.corners[shape * TyreSmoke.Corners]; ref var b = ref s.corners[shape * TyreSmoke.Corners + 2]; ref var c = ref s.corners[shape * TyreSmoke.Corners + 5];
        float u = 0f, v = 0f; for (int i = 0; i < TyreSmoke.Corners; i++) { ref var k = ref s.corners[shape * TyreSmoke.Corners + i]; u += k.u / TyreSmoke.Corners; v += k.v / TyreSmoke.Corners; }
        u = (MathF.Floor(u * 8f) + 0.5f) / 8f - a.u; v = (MathF.Floor(v * 8f) + 0.5f) / 8f - a.v; // the middle of its square in the sheet
        float bu = b.u - a.u, bv = b.v - a.v, cu = c.u - a.u, cv = c.v - a.v, det = bu * cv - cu * bv, q = (u * cv - cu * v) / det, w = (bu * v - u * bv) / det;
        float A = axis == 0 ? a.x : axis == 1 ? a.y : a.z, B = axis == 0 ? b.x : axis == 1 ? b.y : b.z, C = axis == 0 ? c.x : axis == 1 ? c.y : c.z;
        return A + q * (B - A) + w * (C - A);
    }

    /// <summary>Two laps of the town, driven as wildly as the bot can: what the smoke costs, and what it hides.</summary>
    static void Laps(Action<string, bool, string> check)
    {
        var town = TownTests.Road(); var all = new (float most, double sum, int frames, int crowd, double hidden, int slides, double ms, long made)[2];
        Parallel.For(0, 2, k =>
        {
            var smoke = new TyreSmoke(k + 1); ref var a = ref all[k]; int step = 0; float view = 0f, orbit = 0f; bool first = true; var clock = new Stopwatch(); double ms = 0; long made = 0; float most = 0f; double sum = 0, hidden = 0; int frames = 0, crowd = 0, slides = 0;
            TownTests.Drive(Car.All[k == 0 ? 0 : 2].handling, town, 5f, TownRoad.Line + town.Lap, 400f, new SteerBot(k + 3) { style = 1f }, (s, r) =>
            {
                if (++step % 2 != 0) return; // 60 pictures a second
                var c = s.car; if (first) { view = orbit = c.theta; first = false; }
                view += SteerBot.Wrap(c.theta - view) * (1f - MathF.Exp(-2f * Dt / 0.085f)); orbit += SteerBot.Wrap(c.theta - orbit) * (1f - MathF.Exp(-2f * Dt / 0.13f));
                float z = s.track.Ground(s.q.s, s.q.lateral), hard = TyreSmoke.Slide(c.DriftDeg, c.speed); var v = Behind(c.x, c.y, z, view, c.speed); v.x = c.x - MathF.Cos(orbit) * 8.34f; v.y = c.y - MathF.Sin(orbit) * 8.34f;
                long before = GC.GetAllocatedBytesForCurrentThread(); clock.Restart();
                Frame(smoke, c.x, c.y, z, c.vx, c.vy, c.theta, hard, 0f, 2f * Dt); int n = smoke.List(v);
                ms += clock.Elapsed.TotalMilliseconds; made += GC.GetAllocatedBytesForCurrentThread() - before;
                most = MathF.Max(most, smoke.Work); sum += smoke.Work; frames++; crowd = Math.Max(crowd, smoke.Count);
                if (hard > 0.6f) { slides++; hidden += 1f - Clear(smoke, n, v, c.x, c.y, z + 1.0f); }
            });
            a = (most, sum, frames, crowd, hidden, slides, ms, made);
        });
        for (int k = 0; k < 2; k++)
        {
            var a = all[k]; string who = "smoke, lap " + (k + 1);
            check(who + ": there is always room for more", a.crowd < TyreSmoke.Most - 40, $"at most {a.crowd} puffs of {TyreSmoke.Most}");
            check(who + ": little work for the graphics card", a.sum / a.frames < 1.4 && a.most < 3.6f, $"it fills the picture {a.sum / a.frames:0.00} times on average, {a.most:0.00} times at most ({a.frames} pictures, {100.0 * a.slides / a.frames:0} % of them in a full slide)");
            check(who + ": it never hides the car", a.hidden / Math.Max(1, a.slides) < 0.06, $"in full slides {100 * a.hidden / Math.Max(1, a.slides):0.0} % of the car's windows are behind smoke");
            check(who + ": no memory and hardly any time", a.made == 0 && a.ms / a.frames < 0.25, $"{a.ms / a.frames:0.000} ms a picture, {a.made} bytes");
        }
    }

    /// <summary>How much of a place's light gets through the smoke to the camera.</summary>
    static float Clear(TyreSmoke smoke, int shapes, in SmokeView v, float x, float y, float z)
    {
        float dx = x - v.x, dy = y - v.y, dz = z - v.z, far = MathF.Sqrt(dx * dx + dy * dy + dz * dz), depth = 0f; dx /= far; dy /= far; dz /= far;
        for (int i = 0; i < shapes; i++)
        {
            ref var k = ref smoke.corners[i * TyreSmoke.Corners]; if (k.a == 0) continue;
            float px = Middle(smoke, i, 0) - v.x, py = Middle(smoke, i, 2) - v.y, pz = Middle(smoke, i, 1) - v.z, along = px * dx + py * dy + pz * dz; if (along < 0.5f || along > far) continue;
            float off = MathF.Sqrt(MathF.Max(0f, px * px + py * py + pz * pz - along * along)) / k.radius; if (off < 0.8f) depth += k.thick * 4f * (1f - off * off / 0.64f); // the simulated clouds are about 4 thick in the middle
        }
        return MathF.Exp(-depth);
    }
}
