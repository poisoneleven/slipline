using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Slipline.Core;

/// <summary>The town: its file, the closed road through it, and whole laps driven by a robot.</summary>
static class TownTests
{
    const float Dt = DriveSession.Dt;

    static byte[] file;
    public static byte[] File()
    {
        if (file != null) return file;
        using var s = typeof(TownTests).Assembly.GetManifestResourceStream("town.bytes");
        var b = new byte[s.Length];
        for (int at = 0; at < b.Length;) at += s.Read(b, at, b.Length - at);
        return file = b;
    }

    public static TownRoad Road() => new TownRoad(new TownFile(File()));

    public static void Run(VehicleParams p, Action<string, bool, string> check)
    {
        var others = Car.All.Skip(1).ToArray(); // p is as good as the first
        var file = new TownFile(File());
        Contents(file, check);
        Lap(file, check);
        Touches(p, file, check);
        // whole laps, by drivers who react 0.1 s late: the streets must suit the car, everywhere on the lap
        var town = new TownRoad(file);
        var runs = new DriftRun[6]; var views = new View[runs.Length];
        System.Threading.Tasks.Parallel.For(0, runs.Length, k =>
        {
            // the last two react as slowly as most people do: they swing round far more, and may go on after a crash
            bool slow = k > 3, one = k < 2 || slow; var view = views[k] = new View();
            runs[k] = Drive(p, town, 5f, one ? TownRoad.Line + town.Lap : 0f, one ? 400f : 460f, new SteerBot(41 + k) { reaction = slow ? 0.18f : 0.1f }, view.Step, slow ? new List<float>() : null);
        });
        for (int k = 0; k < 4; k++)
        {
            var r = runs[k]; int laps = k < 2 ? 1 : 2;
            check(laps == 1 ? "a lap of the town without a crash" : "two laps of the town without a crash", !r.Over && r.laps == laps && r.scorer.total > 50000 * laps,
                $"{r.Distance / 1000f:F1} km in {r.time:F0} s, {r.laps} lap(s), last one {r.lapTime:F1} s, top {r.topSpeed * 3.6f:F0} km/h, {r.scorer.total} points, best x{r.scorer.bestMult}" + (r.Over ? ", " + r.endReason : ""));
        }
        foreach (var c in others)
        {
            var laps = new DriftRun[2];
            System.Threading.Tasks.Parallel.For(0, laps.Length, k => laps[k] = Drive(c.handling, town, 5f, TownRoad.Line + town.Lap, 460f, new SteerBot(41 + k) { reaction = 0.1f }, size: c));
            check("a lap of the town in the " + c.name, laps.All(r => !r.Over && r.laps == 1 && r.scorer.total > 40000),
                string.Join("; ", laps.Select(r => $"{r.lapTime:F1} s, top {r.topSpeed * 3.6f:F0} km/h, {r.scorer.total} points, best x{r.scorer.bestMult}" + (r.Over ? ", " + r.endReason : ""))));
        }
        Crash(p, town, check);
        foreach (var v in views.Skip(3))
            check("the driving camera stays out of the houses", v.Within < 0.003f && v.Close < 0.01f && v.Turned < 0.3f && v.rate * 57.3f < 230f, v.ToString());
        Menu(town, check);
    }

    /// <summary>All meshes of one kind, in the groups in which the game draws them.</summary>
    public static IEnumerable<TownMesh[]> Meshes(TownFile f, TownBlock kind)
    {
        if (kind == TownBlock.Woods)
        {
            for (int i = 0; i + 1 < f.woodsTree.Length; i++) { var m = new TownMesh(); f.Plant(i, m); yield return new[] { m }; }
            var all = new TownMesh(); f.Pictures(2048, 128, all); yield return new[] { all };
        }
        else foreach (var b in f.blocks) if (b.kind == kind) { var m = new TownMesh(); f.Unpack(b, m); yield return new[] { m }; }
    }

    static readonly TownBlock[] Drawn = { TownBlock.Ground, TownBlock.Houses, TownBlock.Hedges, TownBlock.Closed, TownBlock.Woods, TownBlock.Fronts };

    static void Contents(TownFile f, Action<string, bool, string> check)
    {
        long corners = 0, triangles = 0; int wrong = 0, blocks = 0; string what = "";
        void Fault(bool bad, string why) { if (bad) { wrong++; if (!what.Contains(why)) what += " " + why; } }
        var lists = new ChapterLists(f.chapters); var ahead = new int[f.chapters]; var all = new int[f.chapters]; var ways = new int[8];
        long squeezed = 0, onRoad = 0;
        foreach (var kind in Drawn)
            foreach (var group in Meshes(f, kind))
            {
                var m = group[0]; blocks++;
                corners += m.corners; triangles += m.indices / 3;
                Fault(m.corners == 0 || m.corners > 65536 || m.indices % 3 != 0, "size");
                for (int i = 0; i < m.indices; i++) if (m.triangles[i] >= m.corners) { Fault(true, "index"); break; }
                long sum = 0; int runs = 0;
                for (int i = 0; i < m.patches; i++) { sum += m.size[i]; runs += m.seen.count[i]; Fault(m.seen.count[i] == 0 && m.size[i] > 0 && kind != TownBlock.Woods, "never seen"); }
                Fault(sum * 3 != m.indices, "patches"); Fault(runs != m.seen.runs, "runs");
                for (int i = 0; i < runs; i++) Fault(m.seen.length[i] == 0 || m.seen.first[i] + m.seen.length[i] > f.chapters || m.seen.ahead[i] > m.seen.length[i], "chapters");
                lists.Build(group, new[] { 0 }, 1);
                for (int c = 0; c < f.chapters; c++) { ahead[c] += lists.ahead[c] / 3; all[c] += lists.count[c] / 3; }
                if (kind != TownBlock.Ground) continue;
                // the road lies evenly in the light map
                for (int i = 0; i < m.indices; i += 3)
                {
                    int p = m.triangles[i], q = m.triangles[i + 1], r = m.triangles[i + 2];
                    double ax = (m.x[q] - m.x[p]) * TownFile.Step, ay = (m.y[q] - m.y[p]) * TownFile.Step, bx = (m.x[r] - m.x[p]) * TownFile.Step, by = (m.y[r] - m.y[p]) * TownFile.Step;
                    double u0 = (m.mu[q] - m.mu[p]) / 65535.0 * f.lightWidth, v0 = (m.mv[q] - m.mv[p]) / 65535.0 * f.lightHeight, u1 = (m.mu[r] - m.mu[p]) / 65535.0 * f.lightWidth, v1 = (m.mv[r] - m.mv[p]) / 65535.0 * f.lightHeight;
                    double area = ax * by - ay * bx, texels = (u0 * v1 - v0 * u1) / area;
                    if (area < 0.05 || (m.kind[p] & 3) > 1) continue; // slivers; grass and roofs
                    onRoad++;
                    if (texels > 0.9 && texels < 270 || texels < 270 && area < 8) continue; // 100 per square metre and less beside the road, one far away
                    if (m.mv[p] == m.mv[q] && m.mv[q] == m.mv[r]) continue; // light at the corners only
                    squeezed++;
                }
            }
        int count = 0; foreach (var t in f.trees) { count++; Fault(t.model >= TownFile.Shapes || t.height < 0.5f || t.height > 40f || t.way > 3 || t.turns < 20, "trees"); }
        // a lap that takes no street twice has no barriers that change
        var barriers = new TownMesh(); foreach (var b in f.blocks) if (b.kind == TownBlock.Barriers) f.Unpack(b, barriers);
        Fault(f.gates.Length == 0 != (barriers.indices == 0) || f.gates.Any(g => g.count == 0 || g.first + g.count > barriers.indices), "barriers");
        Array.Sort(ahead); Array.Sort(all);
        check("the town file is complete", wrong == 0 && blocks > 20 && count > 5000 && corners > 1000000,
            $"{blocks} blocks, {f.gates.Length} barriers, {count} trees, {corners / 1000}k corners, {triangles / 1000}k triangles, {wrong} faults{what}");
        check("only what can be seen is drawn", ahead[0] > 5000 && ahead[^1] < 135000 && all[^1] < 195000,
            $"ahead {ahead[ahead.Length / 2] / 1000}k triangles in a typical chapter, at most {ahead[^1] / 1000}k; all around {all[all.Length / 2] / 1000}k, at most {all[^1] / 1000}k");
        check("the road lies evenly in the light map", squeezed < onRoad / 2000 && onRoad > 50000, $"{squeezed} of {onRoad / 1000}k triangles do not");
        Light(f, check);
        Fronts(f, check);
        Mirrored(check);
    }

    /// <summary>The photographed house fronts: every page the walls ask for is there, and is the one this town was made with.</summary>
    static void Fronts(TownFile f, Action<string, bool, string> check)
    {
        string folder = Path.Combine(typeof(TownTests).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>().First(a => a.Key == "Project").Value, "..", "Assets", "StreamingAssets");
        int wrong = 0; double area = 0; long bytes = 0; var used = new HashSet<int>();
        foreach (var group in Meshes(f, TownBlock.Fronts))
        {
            var m = group[0]; used.Add(m.kind[0]);
            for (int i = 0; i < m.corners; i++) if (m.kind[i] != m.kind[0]) wrong++; // a group is drawn with one page
            for (int i = 0; i < m.indices; i += 3)
            {
                int p = m.triangles[i], q = m.triangles[i + 1], r = m.triangles[i + 2];
                double ax = m.x[q] - m.x[p], ay = m.y[q] - m.y[p], az = m.z[q] - m.z[p], bx = m.x[r] - m.x[p], by = m.y[r] - m.y[p], bz = m.z[r] - m.z[p];
                area += Math.Sqrt(Math.Pow(ay * bz - az * by, 2) + Math.Pow(az * bx - ax * bz, 2) + Math.Pow(ax * by - ay * bx, 2)) / 2 * TownFile.Step * TownFile.Step;
            }
        }
        for (int k = 0; k < f.pages.Length; k++)
        {
            string path = Path.Combine(folder, TownFile.PageFile(k));
            if (!System.IO.File.Exists(path)) { wrong++; continue; }
            var page = System.IO.File.ReadAllBytes(path); bytes += page.Length;
            if (page.Length != f.pages[k].bytes || TownFile.Stamp(page) != f.pages[k].stamp || page.Length != TownFile.PageBytes(f.pageSide << TownFile.Halved, f.pageCopies + TownFile.Halved)) { wrong++; continue; }
            var small = f.SmallPage(k); // the end of the page, for the time until all of it is there
            if (!page.AsSpan(page.Length - small.Length).SequenceEqual(small)) wrong++;
        }
        check("the photographed house fronts are complete", wrong == 0 && f.pages.Length > 0 && used.Count == f.pages.Length && used.Min() == 0 && used.Max() == f.pages.Length - 1 && area > 8000,
            $"{area:F0} square metres of walls on {f.pages.Length} pages of {bytes / 1000000f / Math.Max(1, f.pages.Length):F1} MB, {wrong} faults");
    }

    /// <summary>What the car mirrors: two pictures of the same lap, one for the colours and one for the distances.</summary>
    static void Mirrored(Action<string, bool, string> check)
    {
        string folder = Path.Combine(typeof(TownTests).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>().First(a => a.Key == "Project").Value, "..", "Assets", "Slipline", "Resources", "Slipline", "Town");
        (int w, int h, int kind) Size(string name) { var b = System.IO.File.ReadAllBytes(Path.Combine(folder, name)); return (b[18] << 8 | b[19], b[22] << 8 | b[23], b[25]); }
        var a = Size("beside.png"); var d = Size("beside-far.png");
        check("what the car mirrors is rolled out in whole rows", a.w == 4096 && a.h % LapFile.BesideTown == 0 && a.kind == 6 && d.w == a.w / 4 && d.h == a.h / 4 && d.kind == 0,
            $"{a.h / LapFile.BesideTown} rows of {a.w} x {LapFile.BesideTown}, distances {d.w} x {d.h}");
    }

    /// <summary>The light map, and the smaller copies of it that the game makes.</summary>
    static void Light(TownFile f, Action<string, bool, string> check)
    {
        int w = f.lightWidth / 4, h = f.lightHeight / 4;
        var all = new byte[f.LightBytes(3)];
        foreach (var b in f.blocks) if (b.kind == TownBlock.Light) Buffer.BlockCopy(f.Bytes(b), 0, all, (int)b.a, b.size);
        var clock = System.Diagnostics.Stopwatch.StartNew();
        int half = w * h * 8, quarter = half + w * h * 2;
        Eac.Shrink(all.AsSpan(0, half), w, h, all.AsSpan(half)); Eac.Shrink(all.AsSpan(half, quarter - half), w / 2, h / 2, all.AsSpan(quarter));
        double took = clock.Elapsed.TotalMilliseconds;
        var a = new byte[w * h * 16]; Eac.Unpack(all, w, h, a);
        var s = new byte[w * h * 4]; Eac.Unpack(all.AsSpan(half), w / 2, h / 2, s);
        double off = 0; long far = 0, dark = 0, lit = 0;
        for (int y = 0; y < h * 2; y++)
            for (int x = 0; x < w * 2; x++)
            {
                int o = y * 2 * w * 4 + x * 2, v = s[y * w * 2 + x];
                double mean = (a[o] + a[o + 1] + a[o + w * 4] + a[o + w * 4 + 1]) / 4.0, d = Math.Abs(mean - v);
                off += d; if (d > 20) far++;
                if (v < 20) dark++; else if (v > 235) lit++;
            }
        off /= (double)w * h * 4;
        check("the light map gets good smaller copies", off < 1.8 && far < (long)w * h * 4 / 100 && dark > (long)w * h / 2 && lit > (long)w * h / 2,
            $"{f.lightWidth} x {f.lightHeight}, made in {took:F0} ms, off by {off:F2} of 255 on average, {100.0 * far / ((double)w * h * 4):F3}% by more than 20; {100 * lit / ((long)w * h * 4)}% in the sun, {100 * dark / ((long)w * h * 4)}% in the shade");
    }

    static void Lap(TownFile f, Action<string, bool, string> check)
    {
        int n = f.length; float worst = 0f, minR = 999f, slope = 0f, bend = 0f, room = 99f, half = 99f, kink = 0f, kerb = 0f;
        for (int i = 0; i < n; i++)
        {
            var a = f.lap[i]; var b = f.lap[(i + 1) % n];
            float step = MathF.Sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y));
            worst = MathF.Max(worst, MathF.Abs(step - 1f));
            minR = MathF.Min(minR, 1f / MathF.Max(1e-5f, MathF.Abs(a.k)));
            kink = MathF.Max(kink, MathF.Abs(b.k - a.k));
            slope = MathF.Max(slope, MathF.Abs(f.height[(i + 1) % n] - f.height[i]));
            bend = MathF.Max(bend, MathF.Abs(f.height[(i + 2) % n] - 2f * f.height[(i + 1) % n] + f.height[i]));
            room = MathF.Min(room, MathF.Min(a.roomLeft, a.roomRight)); half = MathF.Min(half, a.half);
            for (int j = 0; j < f.across; j++) kerb = MathF.Max(kerb, MathF.Abs((j - (f.across - 1) / 2) * f.acrossStep) < a.half - 0.6f ? MathF.Abs(f.profile[i * f.across + j] * 0.01f) : 0f);
        }
        check("the lap is one closed, smooth road", worst < 0.03f && minR > 24f && kink < 0.012f, $"{n} m, steps within {worst * 100f:F1} cm of a metre, tightest radius {minR:F1} m, curvature changes by up to {kink:F4}/m");
        check("the lap is never too steep or bumpy", slope < 0.12f && bend < 0.015f, $"up to {slope:P1}, {bend * 100f:F1} cm of bend per metre");
        check("the lap leaves room beside the road", room > 1.9f && half > 3f && kerb < 0.3f, $"at least {room:F1} m to the first wall, half width at least {half:F1} m, the asphalt is level to {kerb * 100f:F0} cm");
    }

    /// <summary>Meeting a wall: driving into it is a crash, sliding along it costs some speed and the drift, a tap costs neither.</summary>
    static void Touches(VehicleParams p, TownFile f, Action<string, bool, string> check)
    {
        var town = new TownRoad(f);
        // a long straight with a wall close by
        int at = 0; float straight = -1f;
        for (int i = 0; i < f.length; i++)
        {
            float bend = 0f; bool wall = true;
            for (int j = 0; j < 60; j++) { var q = f.lap[(i + j) % f.length]; bend = MathF.Max(bend, MathF.Abs(q.k)); if (q.roomRight > 4f) wall = false; }
            if (wall && (straight < 0f || bend < straight)) { straight = bend; at = i; }
        }
        (DriveSession s, float before, float end, bool crashed, bool scraped, float turned) Into(float degrees)
        {
            var ses = new DriveSession(new DriftVehicleSim(p), town.Drive()) { bodyLength = 4.479f, bodyWidth = 1.733f };
            ses.Respawn(at + 5f, 0f);
            var c = ses.car; float a = ses.q.heading - degrees * MathF.PI / 180f;
            c.Reset(c.x, c.y, a, 22f);
            bool crashed = false, scraped = false;
            float after = 22f, before = 22f; int hit = -1;
            for (int i = 0; i < 360; i++)
            {
                if (hit < 0) before = c.speed;
                ses.StepOnce(crashed ? new VehicleInput { brake = 1f } : VehicleInput.Auto(0f));
                if (ses.hitWall) crashed = true;
                if (ses.scrapeTime > DriftRun.ScrapeFailTime) scraped = true;
                if (hit < 0 && ses.touching) hit = i;
                if (hit >= 0 && i == hit + 30) after = c.speed;
                if (hit >= 0 && i > hit + 45) break;
            }
            return (ses, before, after, crashed, scraped, (c.theta - a) * 180f / MathF.PI);
        }
        var hard = Into(50f); var light = Into(9f);
        check("driving into a wall is a crash that stops the car there", hard.crashed && hard.end < 0.75f * hard.before && hard.s.wallDistance > -0.5f && hard.turned > 5f,
            $"at 50°: {(hard.crashed ? "crash" : "no crash")}, {hard.before * 3.6f:F0} to {hard.end * 3.6f:F0} km/h, turned {hard.turned:F0}°, {hard.s.wallDistance:F2} m from the wall afterwards");
        check("brushing along a wall is not", !light.crashed && light.end > 0.8f * light.before && light.s.wallDistance > -0.2f,
            $"at 9°: {(light.crashed ? "crash" : "no crash")}, {light.before * 3.6f:F0} to {light.end * 3.6f:F0} km/h, {light.s.wallDistance:F2} m from the wall afterwards");
    }

    /// <summary>A crash is the end of a run: nobody steers, and where the car hits the first wall it stays.</summary>
    static void Crash(VehicleParams p, TownRoad town, Action<string, bool, string> check)
    {
        var ses = new DriveSession(new DriftVehicleSim(p), town.Drive());
        ses.Respawn(5f, 0f);
        var run = new DriftRun(ses, 5f) { lapLength = town.Lap, lineS = TownRoad.Line };
        run.SetBody(4.479f, 1.733f);
        void Go(float seconds) { for (int i = 0; i < (int)(seconds / Dt); i++) { ses.StepOnce(run.Controllable ? VehicleInput.Auto(0f) : default); run.Step(Dt); } }
        for (int i = 0; i < 60 && !run.Over; i++) Go(1f);
        float time = run.time, at = ses.q.s; long points = run.scorer.total;
        Go(3f);
        check("a crash ends the run", run.Over && run.endReason == "CRASHED" && run.time == time && run.scorer.total == points && MathF.Abs(ses.q.s - at) < 60f,
            $"{run.phase} after {time:F0} s and {run.Distance:F0} m: {run.endReason}, 3 s later {ses.q.s - at:F1} m further");
    }

    /// <summary>Behind the menu every drift comes and goes slowly, whichever car it is; behind the other screens the car goes on round the lap.</summary>
    static void Menu(TownRoad town, Action<string, bool, string> check)
    {
        var scenes = new Clip(); var laps = new Clip();
        foreach (var car in Car.All)
        {
            foreach (var (from, to) in ShowReel.Scenes) scenes.Play(car, town, from, to);
            laps.Play(car, town, 5f, town.Lap + 5f);
        }
        check("the drifts behind the menu begin and end slowly", scenes.Clean && scenes.Whole, $"{Car.All.Length} cars, {ShowReel.Scenes.Length} scenes each, {scenes}");
        check("behind the other screens the car goes on round the lap as calmly", laps.Clean, $"{laps}");
    }

    /// <summary>What happens in one or more scenes.</summary>
    sealed class Clip
    {
        public int touches, steps, drifting, drifts; public float side, kerb = -9f, view = 1f, shortest = 99f, least = 1f;
        /// <summary>The quickest that a drift came (s, from nothing to nine tenths of its angle) and the fastest the nose swung (degrees per second).</summary>
        public float soonest = 99f, swing;
        /// <summary>Time before the first drift and after the last one (s).</summary>
        public float before = 99f, after = 99f;

        public bool Clean => touches == 0 && kerb < -0.3f && soonest > 1.05f && swing < 34f;
        /// <summary>Good to look at on its own: whole drifts, with a quiet moment before and after, and nothing between car and camera.</summary>
        public bool Whole => view > 0.99f && before > 1.4f && after > 0.5f && least > 0.35f && shortest > 4f;

        public override string ToString() => $"{steps * Dt:F0} s, drifting {100f * drifting / Math.Max(1, steps):F0}% (at least {least:P0} of each), {drifts} drifts, the quickest comes in {soonest:F2} s, the nose swings at most {swing:F0}°/s, at most {side:F2} m from the middle, {-kerb:F1} m from the kerb, {touches} touches, free view {view:P1}, {before:F1} s before and {after:F1} s after them, shortest {shortest:F1} s";

        public void Play(Car size, TownRoad town, float from, float to)
        {
            var car = new DriftVehicleSim(size.handling);
            var ses = new DriveSession(car, town.Drive()) { bodyLength = size.length, bodyWidth = size.width };
            ses.Respawn(from, ShowDriver.SpeedAt(new DriftVehicleSim(size.handling), ses.track, from));
            var driver = new ShowDriver(); driver.Reset();
            var angle = new List<float>(); // degrees, + = the nose points left of the travel
            for (; ses.q.s < to && angle.Count < 300f / Dt;)
            {
                ses.StepOnce(driver.Update(car, ses.track, ses.q, Dt));
                if (ses.touching || ses.offRoad) touches++;
                side = MathF.Max(side, MathF.Abs(ses.q.lateral)); view = MathF.Min(view, Room(ses, 8f, true));
                float h = car.theta - ses.q.heading; // where the four corners of the body are, seen from the edge of the road
                foreach (float x in new[] { 0.5f, -0.5f }) foreach (float y in new[] { 0.5f, -0.5f })
                    kerb = MathF.Max(kerb, MathF.Abs(ses.q.lateral + MathF.Sin(h) * x * size.length + MathF.Cos(h) * y * size.width) - ses.q.half);
                angle.Add(car.slipAngle * -57.29578f);
            }
            const int Tenth = (int)(0.1f / Dt);
            for (int i = Tenth; i < angle.Count; i++) swing = MathF.Max(swing, MathF.Abs(angle[i] - angle[i - Tenth]) / 0.1f);
            int own = 0, last = -1;
            for (int i = 0; i < angle.Count;)
            {
                if (MathF.Abs(angle[i]) < 8f) { i++; continue; }
                int way = angle[i] > 0f ? 1 : -1, begin = i, end = i; float most = 0f;
                while (begin > 0 && angle[begin] * way > 1.5f) begin--;
                while (end < angle.Count && angle[end] * way >= 8f) most = MathF.Max(most, angle[end++] * way);
                int there = i; while (angle[there] * way < 0.9f * most) there++;
                if (most > 12f) { drifts++; soonest = MathF.Min(soonest, (there - begin) * Dt); }
                if (last < 0) before = MathF.Min(before, begin * Dt);
                own += end - i; last = i = end;
            }
            steps += angle.Count; drifting += own; float t = angle.Count * Dt;
            if (last >= 0) after = MathF.Min(after, t - last * Dt);
            shortest = MathF.Min(shortest, t); least = MathF.Min(least, own * Dt / t);
        }
    }

    /// <summary>Tuning aid: --scenes tries out all parts of the lap as scenes behind the menu and prints the good ones; --scenes 3624:3756 … only looks at these.</summary>
    public static void Scenes(string[] args)
    {
        var data = File(); var town = new TownRoad(new TownFile(data)); int n = (int)(town.Lap / 6f);
        var some = args.Where(a => a.Contains(':')).Select(a => a.Split(':').Select(float.Parse).ToArray()).ToArray();
        foreach (var m in some) { var c = new Clip(); c.Play(Car.All[0], town, m[0], m[1]); Console.WriteLine($"{m[0]:F0}-{m[1]:F0} {(c.Clean ? "calm" : "NOT CALM")} {(c.Whole ? "whole" : "NOT WHOLE")}: {c}"); }
        if (some.Length > 0) return;
        var found = new List<(float from, float to, Clip clip)>();
        System.Threading.Tasks.Parallel.For(0, n, () => new TownRoad(new TownFile(data)), (k, _, road) =>
        {
            float from = k * 6f;
            for (float to = from + 60f; to < from + 300f && to < road.Lap; to += 12f)
            {
                var c = new Clip(); c.Play(Car.All[0], road, from, to);
                if (c.touches > 0 || c.view < 0.99f) break; // longer ones have the same fault
                if (c.Clean && c.Whole) lock (found) found.Add((from, to, c));
            }
            return road;
        }, _ => { });
        // of those that overlap the one with the most drifting
        var taken = new List<(float from, float to, Clip clip)>();
        foreach (var s in found.OrderByDescending(s => s.clip.drifting * ((float)s.clip.drifting / s.clip.steps)))
            if (taken.All(t => s.to < t.from || s.from > t.to)) taken.Add(s);
        foreach (var s in taken.OrderBy(s => s.from)) Console.WriteLine($"({s.from:F0}f, {s.to:F0}f): {s.clip}");
    }

    /// <summary>
    /// A robot's run through the town: until it crashes, gets to a metre of the road (0: none) or the time is up. With a list
    /// for its crashes it goes on after each of them, with a new run from there.
    /// </summary>
    public static DriftRun Drive(VehicleParams p, TownRoad town, float start, float to, float seconds, SteerBot bot, Action<DriveSession, DriftRun> each = null, List<float> crashes = null, Car size = null)
    {
        var car = new DriftVehicleSim(p);
        var track = town.Drive();
        var ses = new DriveSession(car, track);
        DriftRun From(float s, float speed)
        {
            ses.Respawn(s, speed);
            var r = new DriftRun(ses, s) { lapLength = town.Lap, lineS = TownRoad.Line };
            size ??= Car.All[0];
            r.SetBody(size.length, size.width);
            return r;
        }
        var run = From(start, 0f);
        for (int i = 0; i < (int)((seconds + DriftRun.CountdownTime) / Dt) && (to <= 0f || ses.q.s < to); i++)
        {
            ses.StepOnce(run.Controllable ? VehicleInput.Auto(bot.Update(car, track, ses.q.s, Dt)) : default);
            run.Step(Dt);
            each?.Invoke(ses, run);
            if (!run.Over) continue;
            if (crashes == null) break;
            crashes.Add(ses.q.s);
            run = From(ses.q.s, 12f);
            run.phase = RunPhase.Driving; run.countdown = 0f;
        }
        return run;
    }

    /// <summary>Tuning aid: --town drives laps with different drivers and prints where they crash.</summary>
    public static void Explore(VehicleParams p, string[] args)
    {
        var data = File();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var f = new TownFile(data);
        long opened = sw.ElapsedMilliseconds;
        long verts = 0, tris = 0; int trees = 0;
        foreach (var kind in Drawn) foreach (var g in Meshes(f, kind)) { verts += g[0].corners; tris += g[0].indices / 3; }
        trees = f.trees.Length;
        Console.WriteLine($"{f.length} m, {f.blocks.Length} blocks, {f.gates.Length} gates; opened in {opened} ms, all unpacked in {sw.ElapsedMilliseconds - opened} ms: {verts} corners, {tris} triangles, {trees} trees");
        string dump = args.FirstOrDefault(a => a.StartsWith("--dump="));
        if (dump != null) { Dump(f, dump.Substring(7)); return; }
        string lists = args.FirstOrDefault(a => a.StartsWith("--lists="));
        if (lists != null) { Lists(f, lists.Substring(8)); return; }
        float reaction = 0.1f, margin = 1.2f;
        foreach (var a in args) { if (a.StartsWith("--reaction=")) reaction = float.Parse(a.Substring(11)); if (a.StartsWith("--margin=")) margin = float.Parse(a.Substring(9)); }
        var lines = new string[6];
        System.Threading.Tasks.Parallel.For(0, lines.Length, k =>
        {
            var town = new TownRoad(new TownFile(data));
            var crashes = new List<float>(); int drift = 0, n = 0, best = 1; float top = 0, slow = 999, far = 0f; long points = 0;
            var bot = new SteerBot(k + 1) { reaction = reaction, margin = margin };
            int taps = 0; float scraping = 0f, hardest = 0f, nearest = 99f; bool was = false;
            var view = new View();
            var run = Drive(p, town, 5f, 5f + town.Lap, 500f, bot, (s, r) =>
            {
                if (r.Over) points += r.scorer.total;
                best = Math.Max(best, r.scorer.bestMult); far = MathF.Max(far, s.q.s - 5f);
                view.Step(s, r);
                if (s.touching && !was) { taps++; hardest = MathF.Max(hardest, s.impact); }
                was = s.touching; if (was) scraping += Dt; nearest = MathF.Min(nearest, s.wallDistance);
                if (r.Controllable) { n++; if (s.car.DriftDeg > DriftScorer.DriftMinDeg) drift++; top = MathF.Max(top, s.car.speed); if (r.time > 6f) slow = MathF.Min(slow, s.car.speed); }
            }, crashes);
            points += run.scorer.total;
            lines[k] = $"seed {k + 1}: {far:F0} m in {n * Dt:F0} s, {crashes.Count} crashes at [{string.Join(" ", crashes.Select(c => $"{c:F0}"))}], {taps} touches ({scraping:F1} s, up to {hardest:F1} m/s), nearest {nearest:F1} m, drifting {100f * drift / n:F0}%, {slow * 3.6f:F0}-{top * 3.6f:F0} km/h, {points} points, best x{best}\n        camera {view}";
        });
        foreach (var l in lines) Console.WriteLine(l);
    }

    /// <summary>What the game draws from where: the triangles of each chapter, those ahead first, and its trees.</summary>
    static void Lists(TownFile f, string path)
    {
        using var w = new System.IO.BinaryWriter(System.IO.File.Create(path));
        var lists = new ChapterLists(f.chapters);
        foreach (var kind in new[] { TownBlock.Ground, TownBlock.Houses, TownBlock.Hedges, TownBlock.Closed })
            foreach (var g in Meshes(f, kind))
            {
                lists.Build(g, new[] { 0 }, 1);
                w.Write((int)kind); w.Write(g[0].corners); w.Write(lists.total);
                for (int i = 0; i < g[0].corners; i++) { w.Write(g[0].x[i]); w.Write(g[0].y[i]); w.Write(g[0].z[i]); }
                for (int c = 0; c < f.chapters; c++) { w.Write(lists.first[c]); w.Write(lists.count[c]); w.Write(lists.ahead[c]); }
                for (int i = 0; i < lists.total; i++) w.Write(lists.indices[i]);
            }
        w.Write(-1); w.Write(f.trees.Length);
        foreach (var t in f.trees) { w.Write(t.x); w.Write(t.y); w.Write(t.z); w.Write(t.height); }
        foreach (var s in new[] { f.models, f.pictures })
        {
            w.Write(s.things); w.Write(s.runs);
            w.Write(s.count, 0, s.things); w.Write(s.first, 0, s.runs); w.Write(s.length, 0, s.runs); w.Write(s.ahead, 0, s.runs);
        }
    }

    /// <summary>Everything as it was unpacked, for a comparison with what the workshop has written.</summary>
    static void Dump(TownFile f, string path)
    {
        using var w = new System.IO.BinaryWriter(System.IO.File.Create(path));
        foreach (var kind in Drawn.Prepend(TownBlock.Horizon).Prepend(TownBlock.Barriers))
            foreach (var g in Meshes(f, kind))
            {
                var m = g[0];
                w.Write((int)kind); w.Write(m.corners); w.Write(m.indices);
                for (int i = 0; i < m.corners; i++)
                    foreach (int v in new int[] { m.x[i], m.y[i], m.z[i], m.nx[i], m.ny[i], m.nz[i], m.kind[i], m.u[i], m.v[i], m.r[i], m.g[i], m.b[i], m.a[i], m.lr[i], m.lg[i], m.lb[i], m.la[i], m.mu[i], m.mv[i] }) w.Write(v);
                for (int i = 0; i < m.indices; i++) w.Write((int)m.triangles[i]);
            }
    }

    /// <summary>Tuning aid for the scenes behind the menu: one lap by the show driver, and what every 10 m look like.</summary>
    public static void Show(VehicleParams p, string csv)
    {
        var town = new TownRoad(new TownFile(File()));
        var car = new DriftVehicleSim(p);
        var track = town.Drive();
        var ses = new DriveSession(car, track) { bodyLength = 4.479f, bodyWidth = 1.733f };
        ses.Respawn(5f, 15f);
        var d = new ShowDriver(); d.Reset();
        using var w = csv != null ? new System.IO.StreamWriter(csv) : null;
        float side = 0f, nearest = 99f; int touches = 0, i = 0, drifting = 0; string where = "";
        for (; ses.q.s < town.Lap + 5f && i < 600 / Dt; i++)
        {
            var inp = d.Update(car, track, ses.q, Dt);
            ses.StepOnce(inp);
            if (ses.offRoad) { where += $" off at {ses.q.s:F0}"; ses.Respawn(ses.q.s, 12f); d.Reset(); }
            if (ses.touching) touches++;
            if (MathF.Abs(ses.q.lateral) > side) { side = MathF.Abs(ses.q.lateral); }
            nearest = MathF.Min(nearest, ses.wallDistance);
            if (car.DriftDeg > 13f) drifting++;
            if (i % 6 == 0) w?.WriteLine($"{i * Dt:F3},{ses.q.s:F1},{ses.q.lateral:F2},{-car.slipAngle * 57.3f:F2},{car.speed:F2},{inp.steer:F3},{inp.throttle - inp.brake:F2},{ses.q.k:F4},{Room(ses, 12f, true):F2},{Room(ses, 7.6f, true):F2},{Room(ses, 8.34f, false):F2}");
        }
        Console.WriteLine($"show lap: {i * Dt:F0} s, at most {side:F2} m from the middle, nearest wall {nearest:F1} m, {touches} steps touching, drifting {100f * drifting / i:F0}%{where}");
    }

    /// <summary>The driving camera on its way through the streets, 60 times a second as on the phone.</summary>
    sealed class View
    {
        readonly CameraArm arm = new CameraArm();
        float orbit; bool on; int tick, frames, turned, close, within; DriftRun last;
        /// <summary>Most it was turned aside (rad), least of its distance it kept, and how fast it was turned (rad/s).</summary>
        public float most, least = 1f, rate;
        float mostAt, rateAt; // and where (m along the lap)
        /// <summary>Shares of the time: turned aside, closer than usual, and more than 0.3 m inside of a house.</summary>
        public float Turned => (float)turned / Math.Max(1, frames);
        public float Close => (float)close / Math.Max(1, frames);
        public float Within => (float)within / Math.Max(1, frames);

        public void Step(DriveSession s, DriftRun run)
        {
            if (tick++ % 2 != 0) return;
            const float dt = 2f * Dt, length = 8.34f;
            float d = s.car.theta - orbit;
            while (d > MathF.PI) d -= 2f * MathF.PI;
            while (d < -MathF.PI) d += 2f * MathF.PI;
            if (run != last) { last = run; on = false; } // put back on the road
            orbit = on ? orbit + d * (1f - MathF.Exp(-dt / 0.13f)) : s.car.theta;
            bool fresh = !on;
            if (fresh) arm.Reset();
            on = true;
            var q = s.track.Query(s.car.x, s.car.y, s.q.index);
            float before = arm.Turn;
            arm.Update(s.track, q, s.car.x, s.car.y, s.car.vx, s.car.vy, orbit, s.car.theta, length, dt);
            if (!run.Controllable) return;
            frames++;
            if (MathF.Abs(arm.Turn) > 0.02f) turned++;
            if (arm.Share < 0.95f) close++;
            float fast = MathF.Abs(arm.Turn - before) / dt;
            if (MathF.Abs(arm.Turn) > most) { most = MathF.Abs(arm.Turn); mostAt = q.s; }
            if (!fresh && fast > rate) { rate = fast; rateAt = q.s; }
            least = MathF.Min(least, arm.Share);
            float a = orbit + arm.Turn, room = TownRoad.CameraRoom(s.track, q, s.car.x, s.car.y, -MathF.Cos(a) * length, -MathF.Sin(a) * length);
            if ((arm.Share - room) * length > 0.3f) within++;
        }

        public override string ToString() => $"turned aside {Turned:P1} of the time, by up to {most * 57.3f:F0}° (metre {mostAt:F0}) and {rate * 57.3f:F0}°/s (metre {rateAt:F0}); closer {Close:P1} of the time, at least {least:P0} of its distance; in a house {Within:P2} of the time";
    }

    /// <summary>Free share of a camera's arm behind the car: behind its travel (menus) or its nose (driving).</summary>
    static float Room(DriveSession s, float arm, bool travel)
    {
        var c = s.car;
        float a = travel && c.speed > 2f ? MathF.Atan2(c.vy, c.vx) : c.theta;
        var q = s.track.Query(c.x, c.y, s.q.index);
        return TownRoad.CameraRoom(s.track, q, c.x, c.y, -MathF.Cos(a) * arm, -MathF.Sin(a) * arm);
    }
}
