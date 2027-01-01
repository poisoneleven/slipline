using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Threading.Tasks;
using Slipline.Core;

/// <summary>The Nordschleife: its file (ring.bytes), what is drawn from where, and whole laps driven by a robot.</summary>
static class RingTests
{
    const int Room = 1024; // trees of one shape near the camera, at most (RingWorld.cs: PerDraw * Draws)

    static string Assets => Path.Combine(typeof(RingTests).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>().First(a => a.Key == "Project").Value, "..", "Assets");
    public static TownRoad Road() => new TownRoad(new RingFile(File.ReadAllBytes(Path.Combine(Assets, "StreamingAssets", "ring.bytes"))));

    /// <param name="laps">Tuning aid: only drive, and say where drivers crash.</param>
    public static void Run(VehicleParams p, Action<string, bool, string> check, bool laps = false)
    {
        var data = File.ReadAllBytes(Path.Combine(Assets, "StreamingAssets", "ring.bytes"));
        var clock = Stopwatch.StartNew();
        var file = new RingFile(data);
        long read = clock.ElapsedMilliseconds;
        if (laps) { Explore(p, file); return; }
        string text = File.ReadAllText(Path.Combine(Assets, "Slipline", "Resources", "Slipline", "Ring", "ring.txt")), sum = Convert.ToHexString(MD5.HashData(data)).ToLowerInvariant().Substring(0, 12);
        check("ring: the text that comes with the game belongs to this file", text.StartsWith(sum + "\n") && text.Substring(13).Trim() == file.notes, $"{data.Length / 1e6:F1} MB, {sum}; opened in {read} ms");
        // each part on its own, as they take a while; the reader works on one block at a time, so each gets its own
        RingFile Open() => new RingFile(data);
        var jobs = new Action<Action<string, bool, string>>[]
        {
            c => Lap(file, c), c => Meshes(Open(), c), c => Painted(Open(), c), c => Trees(Open(), c), c => Sheets(Open(), c),
            c => { var f = Open(); GrassTests.Run("ring's grass", f, f.Lawns(), 337, c); },
            c => { var f = Open(); AirTests.Run("ring's air", f, Light(f), OnCars(f), f.Beams(), 3, c); },
            c => Drives(p, file, c),
        };
        var said = new List<(string, bool, string)>[jobs.Length];
        Parallel.For(0, jobs.Length, k => { var l = said[k] = new List<(string, bool, string)>(); jobs[k]((a, b, d) => l.Add((a, b, d))); });
        foreach (var l in said) foreach (var (a, b, d) in l) check(a, b, d);
    }

    static byte[] Light(RingFile f)
    {
        int bytes = 0;
        for (int i = 0; i < 3; i++) bytes += (f.lightWidth >> i) * (f.lightHeight >> i) / 2;
        var all = new byte[bytes];
        foreach (var b in f.blocks) if (b.kind == RingBlock.Light) Buffer.BlockCopy(f.Bytes(b), 0, all, b.a, b.size);
        return all;
    }

    static byte[] OnCars(RingFile f) { f.Find(RingBlock.CarSun, out var b); return f.Bytes(b).AsSpan(0, b.size).ToArray(); }

    /// <summary>The course is a closed, smooth road, as wide and as steep as the real one.</summary>
    static void Lap(RingFile f, Action<string, bool, string> check)
    {
        float step = 0f, turn = 0f, steep = 0f, bend = 0f, narrow = 99f, wide = 0f, jump = 0f, low = 1e9f, high = -1e9f, room = 99f;
        for (int i = 0; i < f.length; i++)
        {
            var a = f.lap[i]; var b = f.lap[(i + 1) % f.length];
            float d = MathF.Sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y)), h = b.heading - a.heading;
            h -= 2f * MathF.PI * MathF.Round(h / (2f * MathF.PI));
            step = MathF.Max(step, MathF.Abs(d - 1f)); turn = MathF.Max(turn, MathF.Abs(h - 0.5f * (a.k + b.k)));
            float slope = f.height[(i + 1) % f.length] - f.height[i], before = f.height[i] - f.height[(i + f.length - 1) % f.length];
            steep = MathF.Max(steep, MathF.Abs(slope)); jump = MathF.Max(jump, MathF.Abs(slope - before)); bend = MathF.Max(bend, MathF.Abs(a.k));
            narrow = MathF.Min(narrow, a.half); wide = MathF.Max(wide, a.half); low = MathF.Min(low, f.height[i]); high = MathF.Max(high, f.height[i]);
            room = MathF.Min(room, MathF.Min(a.roomLeft, a.roomRight));
        }
        check("ring: a closed, smooth lap", step < 0.02f && turn < 0.012f && jump < 0.02f && f.length > 20600 && f.length < 21000,
            $"{f.length} m, metres off by up to {step * 100f:F1} cm, bends by {turn:F4}, slopes change by up to {jump * 100f:F1} % a metre");
        check("ring: as steep, as wide and as winding as the real one", steep > 0.13f && steep < 0.2f && bend > 1f / 25f && bend < 1f / 12f && narrow > 3f && wide < 9f && high - low > 280f && high - low < 310f && room >= 0.25f,
            $"up to {steep * 100f:F1} %, tightest bend {1f / bend:F0} m, {narrow * 2f:F1} to {wide * 2f:F1} m wide, {high - low:F0} m between its lowest and its highest place, at least {room:F2} m beside it");
    }

    /// <summary>What is painted on the road lies on it: above it, but by no more than two centimetres, within its edges, and facing up.</summary>
    static void Painted(RingFile f, Action<string, bool, string> check)
    {
        var m = new TownMesh(); var road = new List<(int first, TownMesh mesh)>();
        foreach (var b in f.blocks) if (b.kind == RingBlock.Ground) { var g = new TownMesh(); road.Add((f.Unpack(b, g), g)); }
        int triangles = 0, down = 0, lost = 0; float low = 9f, high = -9f, most = 0f; var metres = new HashSet<int>();
        foreach (var b in f.blocks)
        {
            if (b.kind != RingBlock.Paint) continue;
            int first = f.Unpack(b, m), at = 0;
            for (int p = 0; p < m.patches; p++)
            {
                if (m.size[p] == 0) continue;
                metres.Add(first + p);
                // the road's own triangles of this piece
                var (start, g) = road.Last(r => r.first <= first + p); int from = 0;
                for (int k = start; k < first + p; k++) from += 3 * g.size[k - start];
                int end = from + 3 * g.size[first + p - start];
                for (int i = at; i < at + 3 * m.size[p]; i += 3, triangles++)
                {
                    int a = m.triangles[i], c = m.triangles[i + 1], d = m.triangles[i + 2];
                    if (((double)m.x[c] - m.x[a]) * ((double)m.y[d] - m.y[a]) - ((double)m.y[c] - m.y[a]) * ((double)m.x[d] - m.x[a]) <= 0) down++;
                    if (i / 3 % 5 != 0) continue; // every fifth is measured
                    double x = (m.x[a] + m.x[c] + m.x[d]) / 3.0, y = (m.y[a] + m.y[c] + m.y[d]) / 3.0, z = (m.z[a] + m.z[c] + m.z[d]) / 3.0; bool found = false;
                    for (int j = from; j < end && !found; j += 3)
                    {
                        int u = g.triangles[j], v = g.triangles[j + 1], w = g.triangles[j + 2];
                        if (g.kind[u] != 0 && g.kind[u] != 3) continue; // neither asphalt nor concrete
                        double e1 = g.x[v] - g.x[u], e2 = g.y[v] - g.y[u], e3 = g.x[w] - g.x[u], e4 = g.y[w] - g.y[u], det = e1 * e4 - e2 * e3, q = x - g.x[u], r = y - g.y[u];
                        double s = (q * e4 - r * e3) / det, t = (e1 * r - e2 * q) / det;
                        if (!(s >= -1e-4 && t >= -1e-4 && s + t <= 1.0001)) continue;
                        found = true;
                        float above = (float)(z - (g.z[u] + s * (g.z[v] - g.z[u]) + t * (g.z[w] - g.z[u]))) * TownFile.Step;
                        low = MathF.Min(low, above); high = MathF.Max(high, above);
                    }
                    if (!found) lost++;
                }
                most = MathF.Max(most, m.size[p]); at += 3 * m.size[p];
            }
        }
        check("ring: paint lies on the road", triangles > 5000 && down <= triangles / 500 && lost == 0 && low > 0.002f && high < 0.02f,
            $"{triangles} triangles in {metres.Count} pieces, at most {most} in one; {low * 1000f:F0} to {high * 1000f:F0} mm above it; {down} face down, {lost} beside the road");
    }

    /// <summary>Everything that is drawn: whole, the right way round, and what is in sight from a piece is drawn from it once.</summary>
    static void Meshes(RingFile f, Action<string, bool, string> check)
    {
        var m = new TownMesh(); string wrong = ""; long corners = 0, triangles = 0, coarse = 0; var turned = new long[2]; var faces = new long[2];
        var starts = new Dictionary<RingBlock, int[]>(); int[] coarseStart = null;
        foreach (var kind in new[] { RingBlock.Ground, RingBlock.Houses, RingBlock.Things, RingBlock.Nets, RingBlock.Paint })
        {
            int pieces = f.pieces + (kind == RingBlock.Ground || kind == RingBlock.Houses ? 1 : 0), next = 0;
            var count = new int[pieces]; var fewer = new int[pieces];
            foreach (var b in f.blocks)
            {
                if (b.kind != kind) continue;
                int first = f.Unpack(b, m);
                if (first < next || m.corners != b.a || m.indices != 3 * b.b || m.coarseIndices != 3 * b.c || first + m.patches > pieces) wrong += $" {kind} {first}: {m.corners}/{b.a} corners, {m.indices / 3}/{b.b} triangles, {m.coarseIndices / 3}/{b.c};";
                next = first + m.patches; corners += m.corners; triangles += m.indices / 3; coarse += m.coarseIndices / 3;
                int sum = 0;
                for (int q = 0; q < m.patches; q++) { count[first + q] = m.size[q]; sum += m.size[q]; if (m.coarseIndices > 0) fewer[first + q] = m.coarseSize[q]; }
                if (3 * sum != m.indices) wrong += $" {kind} {first}: patches do not add up;";
                for (int i = 0; i < m.indices; i++) if (m.triangles[i] >= m.corners) { wrong += $" {kind} {first}: a triangle without a corner;"; break; }
                for (int i = 0; i < m.coarseIndices; i++) if (m.coarse[i] >= m.corners) { wrong += $" {kind} {first}: a coarse triangle without a corner;"; break; }
                if (kind != RingBlock.Ground) continue;
                for (int v = 0; v < 2; v++)
                    for (int i = 0; i < (v == 0 ? m.indices : m.coarseIndices); i += 3)
                    {
                        var t = v == 0 ? m.triangles : m.coarse; int a = t[i], c = t[i + 1], d = t[i + 2];
                        double up = ((double)m.x[c] - m.x[a]) * ((double)m.y[d] - m.y[a]) - ((double)m.y[c] - m.y[a]) * ((double)m.x[d] - m.x[a]);
                        faces[v]++; if (up < 0) turned[v]++;
                    }
            }
            starts[kind] = Sums(count, 0);
            if (kind == RingBlock.Ground) coarseStart = Sums(fewer.Take(f.pieces).ToArray(), starts[kind][^1]);
        }
        check("ring: all meshes are whole", wrong == "" && triangles > 900000, $"{corners} corners, {triangles} triangles, {coarse} in the coarse ground{wrong}");
        check("ring: the ground faces up", turned[0] <= faces[0] / 2000 && turned[1] <= faces[1] / 2000, $"{turned[0]} of {faces[0]} triangles don't, {turned[1]} of {faces[1]} in the coarse version");

        // drawn from a piece is what its lists say, once, and both versions of the ground never show the same piece
        int bad = 0, most = 0, parts = 0; long drawn = 0;
        foreach (var (kind, lists) in new (RingBlock, (RingFile.Runs runs, int[] start)[])[]
        {
            (RingBlock.Ground, new[] { (f.closeAhead, starts[RingBlock.Ground]), (f.groundAhead, coarseStart) }), (RingBlock.Ground, new[] { (f.closeAll, starts[RingBlock.Ground]), (f.groundAll, coarseStart) }),
            (RingBlock.Houses, new[] { (f.woodsAhead, starts[RingBlock.Houses]) }), (RingBlock.Houses, new[] { (f.woodsAll, starts[RingBlock.Houses]) }),
            (RingBlock.Things, new[] { (f.thingsAhead, starts[RingBlock.Things]) }), (RingBlock.Things, new[] { (f.thingsAll, starts[RingBlock.Things]) }),
            (RingBlock.Paint, new[] { (f.closeAhead, starts[RingBlock.Paint]) }), (RingBlock.Paint, new[] { (f.closeAll, starts[RingBlock.Paint]) }),
        })
        {
            var cut = new PieceParts(); var see = cut.Add(f.pieces, lists); parts += cut.parts.Count;
            for (int p = 0; p < f.pieces; p++)
            {
                long want = 0; var seen = new HashSet<int>();
                foreach (var (runs, start) in lists)
                {
                    for (int r = runs.from[p]; r < runs.from[p + 1]; r++)
                        for (int k = 0; k < runs.length[r]; k++) { int q = (runs.first[r] + k) % f.pieces; if (!seen.Add(q)) bad++; want += start[q + 1] - start[q]; }
                    if (start.Length > f.pieces + 1) want += start[f.pieces + 1] - start[f.pieces];
                }
                long got = 0;
                for (int i = see.from[p]; i < see.from[p + 1]; i++) got += cut.parts[see.part[i]].count;
                if (got != want) bad++;
                if (kind == RingBlock.Ground && !seen.Contains(p)) bad++; // at least the ground under the car
                most = Math.Max(most, see.from[p + 1] - see.from[p]); drawn += got / 3;
            }
        }
        check("ring: from every piece all that is in sight is drawn, and once", bad == 0 && most <= 8, $"{bad} mistakes; {parts} parts, at most {most} draw calls for one kind of thing");
    }

    static int[] Sums(int[] triangles, int from)
    {
        var o = new int[triangles.Length + 1]; o[0] = from;
        for (int i = 0; i < triangles.Length; i++) o[i + 1] = o[i] + 3 * triangles[i];
        return o;
    }

    /// <summary>
    /// The pictures are there with all their smaller copies, in blocks of 6 x 6 texels (trees: 5 x 5, what the car mirrors: 8 x 8)
    /// and 16 bytes.
    /// </summary>
    static void Sheets(RingFile f, Action<string, bool, string> check)
    {
        string said = ""; bool good = true;
        foreach (var kind in new[] { RingBlock.LeafSheet, RingBlock.ThingsSheet, RingBlock.ThingsRelief, RingBlock.TreeSheet, RingBlock.PaintSheet, RingBlock.PassingSheet })
        {
            if (!f.Find(kind, out var b)) { good = false; said += $" no {kind};"; continue; }
            int n = kind == RingBlock.TreeSheet ? 5 : kind == RingBlock.PassingSheet ? 8 : 6, bytes = 0;
            for (int i = 0; i < b.c; i++) bytes += (Math.Max(1, b.a >> i) + n - 1) / n * ((Math.Max(1, b.b >> i) + n - 1) / n) * 16;
            if (bytes != b.size || Math.Max(b.a, b.b) >> b.c - 1 != 1) good = false;
            said += $" {kind} {b.a} x {b.b}, {b.c} copies, {b.size / 1e6:F1} MB;";
        }
        check("ring: its textures are whole", good, said.Trim());

        // what the car mirrors: the lap in rows, from straight down over the right side, the sky and the left side back to straight down
        f.Find(RingBlock.PassingSheet, out var sheet); f.Find(RingBlock.PassingFar, out var far);
        var away = f.Bytes(far); int rows = far.c > 0 ? sheet.b / far.c : 0, high = far.c / 4, inner = far.a - 16;
        good = rows > 0 && sheet.b == rows * far.c && far.a == sheet.a / 4 && far.b == sheet.b / 4 && far.size == far.a * far.b;
        double Away(int m, float turn) // 0: straight down, 0.25: to the right, 0.5: up, 0.75: to the left
        {
            float at = (float)m / f.length * rows; int row = (int)at;
            return 0.8 * Math.Pow(128, away[(row * high + (int)(turn * high)) * far.a + 8 + (int)((at - row) * inner)] / 255.0);
        }
        int right = 0, wrong = 0; double low = 99, up = 0;
        for (int m = 0; good && m < f.length; m += 3)
        {
            var q = f.lap[m]; low = Math.Min(low, Away(m, 0f)); up = Math.Max(up, Away(m, 0f));
            if (Math.Abs(q.roomLeft - q.roomRight) < 5f || Math.Min(q.roomLeft, q.roomRight) > 9f) continue;
            if (Away(m, 0.23f) < Away(m, 0.77f) == q.roomRight < q.roomLeft) right++; else wrong++; // the nearer rail
        }
        check("ring: the car mirrors what is really beside it", good && right > 400 && wrong < right / 4 && low > 0.9 && up < 1.4,
            $"{rows} rows of {far.c} texels; the nearer rail is on the right side at {right} places, on the wrong one at {wrong}; the road is {low:F2} to {up:F2} m below");
    }

    /// <summary>Every tree is drawn, near the camera as a model and otherwise as a picture.</summary>
    static void Trees(RingFile f, Action<string, bool, string> check)
    {
        var m = new TownMesh(); int pictures = 0, shapes = 0;
        for (int p = 0; p < f.pieces;) { p = f.Pictures(p, 3072, 2304, 192, m); pictures += m.corners / 4; }
        for (int k = 0; k < TownFile.Shapes; k++) { f.Shape(k, m); if (m.indices > 0) shapes++; }
        var texels = f.TreeTexels(out int high);
        check("ring: all trees have a picture, a place and a model", pictures == f.trees.Length && shapes == TownFile.Shapes && texels.Length == high * RingFile.TreeRow * 4 && f.firstTree[f.pieces] == f.trees.Length,
            $"{f.trees.Length} trees, {pictures} pictures, {shapes} models");

        var lists = new float[TownFile.Shapes][]; var count = new int[TownFile.Shapes];
        for (int k = 0; k < lists.Length; k++) lists[k] = new float[Room];
        int full = 0, most = 0, around = 0, places = 0; long all = 0, missed = 0, visible = 0;
        for (int metre = 0; metre < f.length; metre += 41)
        {
            var v = GrassTests.View(f, metre, metre % 2 == 0 ? 0.2f : -0.5f);
            f.Near(metre, v, true, lists, count); int every = count.Sum(); around = Math.Max(around, every); if (count.Max() >= Room) full++;
            f.Near(metre, v, false, lists, count); int n = count.Sum(); most = Math.Max(most, count.Max()); all += n; places++; if (count.Max() >= Room) full++;
            if (metre % 5 != 0) continue;
            var listed = new HashSet<int>(); for (int k = 0; k < lists.Length; k++) for (int i = 0; i < count[k]; i++) listed.Add((int)(lists[k][i] + 0.5f));
            for (int i = 0; i < f.trees.Length; i++) // against every tree there is: whether its middle is in the picture, and near
            {
                var t = f.trees[i]; float x = t.x - v.x, y = t.y - v.y, z = t.z + 0.5f * t.height - v.z, far = 2f * t.turns + f.fade;
                if (t.model >= TownFile.Shapes || x * x + y * y > far * far) continue;
                float deep = x * v.forwardX + y * v.forwardY + z * v.forwardZ;
                if (deep < 0f || MathF.Abs(x * v.rightX + y * v.rightY) > deep * v.wide) continue;
                visible++; if (!listed.Contains(i)) missed++;
            }
        }
        check("ring: the list of trees near the camera has room for all", full == 0, $"{all / places} on average, at most {most} of one shape; all around up to {around}");
        check("ring: no tree in the picture is missing", missed <= visible / 500, $"{missed} of {visible}"); // the lap may pass a wood twice, and then its other side does not count
        var one = GrassTests.View(f, 5000, 0.2f); f.Near(5000, one, false, lists, count);
        var clock = Stopwatch.StartNew(); long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 300; i++) f.Near(5000 + i, one, false, lists, count);
        long made = GC.GetAllocatedBytesForCurrentThread() - before; double each = clock.Elapsed.TotalMilliseconds / 300;
        check("ring: that list takes no memory and hardly any time", made == 0 && each < 1.0, $"{each:0.000} ms, {made} bytes");
    }

    /// <summary>The course suits the cars: careful drivers get round without a crash.</summary>
    static void Drives(VehicleParams p, RingFile f, Action<string, bool, string> check)
    {
        var road = new TownRoad(f);
        var runs = new DriftRun[Car.All.Length];
        Parallel.For(0, runs.Length, k => runs[k] = TownTests.Drive(Car.All[k].handling, road, 5f, TownRoad.Line + road.Lap, 1200f, new SteerBot(41 + k) { reaction = 0.1f }, size: Car.All[k]));
        for (int k = 0; k < runs.Length; k++)
        {
            var r = runs[k];
            check("a lap of the Nordschleife in the " + Car.All[k].name, !r.Over && r.laps == 1 && r.scorer.total > 100000,
                $"{r.Distance / 1000f:F1} km in {r.time / 60f:F1} min, top {r.topSpeed * 3.6f:F0} km/h, {r.scorer.total} points, best x{r.scorer.bestMult}" + (r.Over ? ", " + r.endReason : ""));
        }
    }

    static void Explore(VehicleParams p, RingFile f)
    {
        var lines = new string[8]; var where = new List<float>[lines.Length];
        Parallel.For(0, lines.Length, k =>
        {
            var road = new TownRoad(f); var crashes = where[k] = new List<float>(); int touches = 0, steps = 0, drift = 0; bool was = false; float slow = 99f;
            var run = TownTests.Drive(p, road, 5f, TownRoad.Line + road.Lap, 1500f, new SteerBot(k + 1) { reaction = k < 4 ? 0.1f : 0.18f }, (s, r) =>
            {
                if (s.touching && !was) touches++; was = s.touching;
                if (r.Controllable) { steps++; if (s.car.DriftDeg > DriftScorer.DriftMinDeg) drift++; if (r.time > 6f) slow = MathF.Min(slow, s.car.speed); }
            }, crashes);
            lines[k] = $"driver {k + 1} ({(k < 4 ? "quick" : "slow")}): {steps * DriveSession.Dt / 60f:F1} min, {crashes.Count} crashes at [{string.Join(" ", crashes.Select(c => $"{c:F0}"))}], {touches} touches, drifting {100f * drift / Math.Max(1, steps):F0} %, slowest {slow * 3.6f:F0} km/h";
        });
        foreach (var l in lines) Console.WriteLine(l);
        var all = where.SelectMany(w => w).Select(c => (int)(c % f.length) / 50 * 50).GroupBy(c => c).OrderByDescending(g => g.Count()).Take(20);
        Console.WriteLine("most crashes near: " + string.Join(", ", all.Select(g => $"{g.Key} m ({g.Count()})")));
    }
}
