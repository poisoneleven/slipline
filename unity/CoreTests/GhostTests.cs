using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Slipline.Core;

/// <summary>The ghost: a recorded run has to go exactly the way the car went, in a file small enough to keep.</summary>
static class GhostTests
{
    const float Dt = DriveSession.Dt;

    struct Moment { public float x, y, theta, wheel, vLong, ax, ay; }

    public static void Run(VehicleParams p, Action<string, bool, string> check)
    {
        var said = new List<(string, bool, string)>[3];
        void Job(int k, Action<Action<string, bool, string>> what) { var l = said[k] = new List<(string, bool, string)>(); what((a, b, c) => l.Add((a, b, c))); }
        Parallel.Invoke(
            () => Job(0, c => Repeats("through the town", p, TownTests.Road(), 5f, 240f, 0.1f, c)),
            () => Job(1, c => Repeats("on the Nordschleife", p, RingTests.Road(), 8000f, 150f, 0.1f, c)),
            () => Job(2, c => { Damaged(p, c); Around(c); }));
        foreach (var l in said) foreach (var (a, b, c) in l) check(a, b, c);
    }

    /// <summary>A robot's run is written down, read again, and compared with the run itself at every step of the physics.</summary>
    static void Repeats(string where, VehicleParams p, TownRoad road, float from, float seconds, float reaction, Action<string, bool, string> check)
    {
        var recorder = new GhostRecorder(); recorder.Start("a-car");
        var all = new List<Moment>();
        long before = 0, made = 0;
        var run = TownTests.Drive(p, road, from, 0f, seconds, new SteerBot(7) { reaction = reaction }, (s, r) =>
        {
            before = GC.GetAllocatedBytesForCurrentThread();
            recorder.Step(r);
            made += GC.GetAllocatedBytesForCurrentThread() - before;
            var c = s.car;
            if (r.phase != RunPhase.Countdown && all.Count == r.Steps) all.Add(new Moment { x = c.x, y = c.y, theta = c.theta, wheel = c.steerAngle, vLong = c.vLong, ax = c.ax, ay = c.ay });
        });
        var file = recorder.File(run.scorer.total);
        var ghost = new GhostRun(file);
        int last = (int)(ghost.Length / Dt + 0.5f);
        float off = 0f, turned = 0f, wheel = 0f, speed = 0f, ahead = 0f, left = 0f; double ax = 0, ay = 0, turns = 0; int worst = 0;
        for (int i = 0; i <= last; i++)
        {
            var a = all[i]; var b = ghost.At(i, 0f);
            float d = MathF.Sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)), h = a.theta - b.theta;
            h -= 2f * MathF.PI * MathF.Round(h / (2f * MathF.PI));
            if (d > off) { off = d; worst = i; }
            turned = MathF.Max(turned, MathF.Abs(h)); turns += h * h; wheel = MathF.Max(wheel, MathF.Abs(a.wheel - b.steerAngle));
            speed = MathF.Max(speed, MathF.Abs(a.vLong - b.vLong));
            ahead += (b.ax - ahead) * 10f * Dt; left += (b.ay - left) * 10f * Dt; // the car's own numbers are smoothed like this
            ax += (a.ax - ahead) * (a.ax - ahead); ay += (a.ay - left) * (a.ay - left);
        }
        // between two steps the picture shows the car between its places then; so does the ghost
        float between = 0f;
        for (int i = 100; i < last - 1; i += 7)
        {
            var b = ghost.At(i, 0.5f); float x = (all[i].x + all[i + 1].x) / 2f, y = (all[i].y + all[i + 1].y) / 2f;
            between = MathF.Max(between, MathF.Sqrt((b.x - x) * (b.x - x) + (b.y - y) * (b.y - y)));
        }
        double minute = (file.Length - 30) / (ghost.Length / 60.0);
        check($"ghost: repeats a run {where}", ghost.car == "a-car" && ghost.score == run.scorer.total && run.time - ghost.Length < GhostRun.Every + Dt && off < 0.03f && between < 0.03f && turned < 2f / 57.3f && Math.Sqrt(turns / last) < 0.5 / 57.3 && wheel < 6f / 57.3f && speed < 0.8f,
            $"{ghost.Length:F1} s{(run.Over ? " until it " + run.endReason.ToLowerInvariant() : "")}: never more than {off * 1000f:F0} mm off (at {worst * Dt:F1} s), {turned * 57.3f:F2}° turned ({Math.Sqrt(turns / last) * 57.3:F2}° on average), front wheels {wheel * 57.3f:F1}°, {speed:F2} m/s");
        check($"ghost: leans as the car did {where}", Math.Sqrt(ax / last) < 1.5 && Math.Sqrt(ay / last) < 1.5, $"{Math.Sqrt(ax / last):F2} m/s² off along the car and {Math.Sqrt(ay / last):F2} across it, on average");
        check($"ghost: small and quiet {where}", minute < 3600 && made < 1000, $"{file.Length} bytes, {minute / 1024:F1} KB a minute; {made} bytes of memory while driving");
    }

    /// <summary>A road that is wider than anybody can drive, heading north: nothing gets in the way, and no run ends.</summary>
    static TrackPath Open()
    {
        var road = new TrackPath(0f, 0f, MathF.PI / 2f, 1e6f);
        road.Enqueue(new CurvePiece(10f, 0f, 0f, 1e6f, 0)); road.Ensure(10f);
        return road;
    }

    /// <summary>A file that was cut off or damaged is refused, in a way that the game can deal with, or read as something.</summary>
    static void Damaged(VehicleParams p, Action<string, bool, string> check)
    {
        var recorder = new GhostRecorder(); recorder.Start("osprey-95");
        var ses = new DriveSession(new DriftVehicleSim(p), Open()); ses.Respawn(0f, 0f);
        var run = new DriftRun(ses, 0f);
        for (int i = 0; i < 3000; i++) { ses.StepOnce(run.Controllable ? VehicleInput.Auto(MathF.Sin(i * 0.01f)) : default); run.Step(Dt); recorder.Step(run); }
        var good = recorder.File(1234);
        int refused = 0, read = 0; string wrong = null; var dice = new Random(3);
        void Try(byte[] f)
        {
            try { var g = new GhostRun(f); var at = g.At(dice.Next(-50, 4000), 0.5f); read++; if (g.Length < 0f) wrong ??= "a length below 0"; }
            catch (FormatException) { refused++; }
            catch (Exception e) { wrong ??= e.GetType().Name + ": " + e.Message; }
        }
        for (int n = 0; n < good.Length; n++) Try(good.AsSpan(0, n).ToArray());
        int cut = refused;
        for (int k = 0; k < 4000; k++) { var f = (byte[])good.Clone(); for (int j = dice.Next(1, 4); j > 0; j--) f[dice.Next(f.Length)] = (byte)dice.Next(256); Try(f); }
        check("ghost: a damaged file does no harm", wrong == null && cut == good.Length, wrong ?? $"{cut} of {good.Length} cut-off ones refused; of 4000 with wrong bytes {refused - cut} refused and {read} read as another run");
        var none = new GhostRecorder(); none.Start("a"); check("ghost: no file of a run that never began", none.File(1) == null, "");
    }

    /// <summary>A heading that jumps from half a turn to minus half a turn is no turn at all; and a run's time is exact even after an hour.</summary>
    static void Around(Action<string, bool, string> check)
    {
        var ses = new DriveSession(new DriftVehicleSim(new VehicleParams()), Open());
        var run = new DriftRun(ses, 0f) { phase = RunPhase.Driving };
        var recorder = new GhostRecorder(); recorder.Start("a");
        var way = new List<float>(); float h = 3f;
        for (int i = 0; i < 120 * 60 * 61; i++) // more than an hour: it stops by itself
        {
            h += 0.0035f * MathF.Sin(i * 0.0007f); if (h > MathF.PI) h -= 2f * MathF.PI; if (h < -MathF.PI) h += 2f * MathF.PI;
            ses.car.theta = h; ses.car.x = 4000f + MathF.Cos(i * 0.001f) * 30f; run.Step(Dt); recorder.Step(run); way.Add(h);
        }
        var g = new GhostRun(recorder.File(5)); float most = 0f, jump = 0f, before = g.At(1, 0f).theta;
        for (int i = 2; i < g.Length / Dt - 1; i++) { float t = g.At(i, 0f).theta, d = t - way[i - 1]; d -= 2f * MathF.PI * MathF.Round(d / (2f * MathF.PI)); most = MathF.Max(most, MathF.Abs(d)); jump = MathF.Max(jump, MathF.Abs(t - before)); before = t; }
        check("ghost: turns the short way round", most < 0.5f / 57.3f && jump < 0.5f / 57.3f, $"{most * 57.3f:F2}° off, at most {jump * 57.3f:F2}° from step to step");
        check("ghost: ends after an hour", MathF.Abs(g.Length - 3600f) < 0.2f, $"{g.Length:F1} s");
        check("a run's time is exact", MathF.Abs(run.time - 3660f) < 0.01f && run.Steps == way.Count, $"{run.time:F3} s after {way.Count} steps");
    }
}
