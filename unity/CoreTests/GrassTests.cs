using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using Slipline.Core;

/// <summary>The lawns along a lap (grass.bytes) and the list of tufts that is made of them in each frame.</summary>
static class GrassTests
{
    const int Most = 1536; // Grass.cs: PerDraw * Draws

    public static void Run(Action<string, bool, string> check)
    {
        string project = typeof(GrassTests).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>().First(a => a.Key == "Project").Value;
        string folder = Path.Combine(project, "..", "Assets", "Slipline", "Resources", "Slipline", "Town");
        Run("grass", new TownFile(File.ReadAllBytes(Path.Combine(folder, "town.bytes"))), File.ReadAllBytes(Path.Combine(folder, "grass.bytes")), 31, check);
    }

    /// <param name="step">Metres from one place that is looked at to the next.</param>
    public static void Run(string name, LapFile town, byte[] lawns, int step, Action<string, bool, string> check)
    {
        var file = new GrassFile(lawns);
        check(name + ": the lawns belong to this lap", file.slices == (town.length + file.slice - 1) / file.slice, $"{file.count} squares ({file.near} small ones), {file.slices} slices of {file.slice} m, lap {town.length} m");

        var list = new float[Most]; var seen = new HashSet<long>(); var listed = new HashSet<long>();
        int most = 0, places = 0, without = 0, thinned = 0; float thinnest = 1f; long blades = 0; int missed = 0, visible = 0, wrong = 0;
        for (int metre = 0; metre < town.length; metre += step)
        {
            var v = View(town, metre, metre % 2 == 0 ? 0f : 0.5f);
            float dense = 1f;
            int n = file.List(metre, v, ref dense, list);
            if (dense < 0.999f) { thinned++; thinnest = MathF.Min(thinnest, dense); }
            most = Math.Max(most, n); blades += n * GrassFile.Tuft; places++; if (n == 0) without++;
            // against every square there is
            listed.Clear(); seen.Clear();
            for (int i = 0; i < n; i++)
            {
                int entry = (int)(list[i] + 0.5f);
                if (!listed.Add(entry)) wrong++;
                if (!Shown(file, entry / GrassFile.Tufts, v, 0.8f * 2f + 1f, out _)) wrong++;
            }
            for (int s = 0; s < file.count; s++)
            {
                if (!Shown(file, s, v, 0f, out long place) || !seen.Add(place)) continue;
                visible++;
                bool found = false;
                for (int k = 0; k < 2 && !found; k++) found = listed.Contains((long)s * GrassFile.Tufts);
                if (!found && !Twin(file, s, place, listed)) missed++;
            }
        }
        check(name + ": the list always has room", most <= Most && thinnest > 0.45f, $"at most {most} tufts of {Most}, on average {blades / places} blades; thinner in {thinned} of {places} places, down to {thinnest * 100:0} %; {without} places without any");
        check(name + ": every square in view is listed", missed <= visible / 1000, $"{missed} of {visible} missing");
        check(name + ": nothing is listed that is out of view, and nothing twice", wrong == 0, $"{wrong} wrong");

        // speed, and nothing thrown away
        var one = View(town, 1500, 0.2f);
        var clock = Stopwatch.StartNew(); long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 400; i++) { float dense = 1f; file.List(1500 + i, one, ref dense, list); }
        long made = GC.GetAllocatedBytesForCurrentThread() - before; double each = clock.Elapsed.TotalMilliseconds / 400;
        check(name + ": the list takes no memory and hardly any time", made == 0 && each < 1.0, $"{each:0.000} ms, {made} bytes");
    }

    /// <summary>The camera behind the car, as while driving; aside: turned by this much (radians).</summary>
    public static GrassView View(LapFile town, int metre, float aside)
    {
        var at = town.lap[metre % town.length];
        float yaw = at.heading + aside, pitch = 20.15f * MathF.PI / 180f, c = MathF.Cos(yaw), s = MathF.Sin(yaw), cp = MathF.Cos(pitch), sp = MathF.Sin(pitch), high = MathF.Tan(40f * MathF.PI / 180f);
        return new GrassView
        {
            x = at.x, y = at.y, z = town.height[metre % town.length] + 3.84f, forwardX = c * cp, forwardY = s * cp, forwardZ = -sp, rightX = s, rightY = -c, rightZ = 0f, upX = c * sp, upY = s * sp, upZ = cp, high = high, wide = high * 440f / 956f,
        };
    }

    /// <summary>Whether the middle of a square is in the picture (or no farther outside than this) and within reach.</summary>
    static bool Shown(GrassFile f, int square, in GrassView v, float more, out long place)
    {
        int o = f.start + square * GrassFile.Stride; float size = f.data[o + 11];
        int a = f.data[o] | f.data[o + 1] << 8, b = f.data[o + 2] | f.data[o + 3] << 8;
        place = (long)a << 24 | (long)b << 4 | (long)size;
        float x = f.lowX + a + size / 2 - v.x, y = f.lowY + b + size / 2 - v.y, z = f.lowZ + (f.data[o + 4] | f.data[o + 5] << 8) * 0.01f - v.z;
        float deep = x * v.forwardX + y * v.forwardY + z * v.forwardZ;
        return MathF.Sqrt(x * x + y * y + z * z) < GrassFile.Reach + more && deep > -more
            && MathF.Abs(x * v.rightX + y * v.rightY + z * v.rightZ) < deep * v.wide + more * 1.5f && MathF.Abs(x * v.upX + y * v.upY + z * v.upZ) < deep * v.high + more * 1.5f;
    }

    /// <summary>Lawns that the lap passes twice are in the file twice: whether the other one is listed.</summary>
    static bool Twin(GrassFile f, int square, long place, HashSet<long> listed)
    {
        foreach (long e in listed)
        {
            if (e % GrassFile.Tufts != 0) continue;
            int o = f.start + (int)(e / GrassFile.Tufts) * GrassFile.Stride;
            if (((long)(f.data[o] | f.data[o + 1] << 8) << 24 | (long)(f.data[o + 2] | f.data[o + 3] << 8) << 4 | f.data[o + 11]) == place) return true;
        }
        return false;
    }
}
