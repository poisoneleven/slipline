using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using Slipline.Core;

/// <summary>
/// The pictures of the courses in the choice of map: lines with few corners, in Core/Track/MapLines.Generated.cs, so that
/// nobody has to fetch a whole map to see its shape. "--lines" writes that file anew from the maps themselves.
/// </summary>
static class MapLineTests
{
    /// <summary>How far a line may be off the road, as a share of its size: on a phone that is a third of a pixel.</summary>
    const float Off = 1f / 600f;

    static (string name, TownRoad road, short[] line)[] Maps => new[] { ("Town", TownTests.Road(), MapLines.Town), ("Ring", RingTests.Road(), MapLines.Ring) };

    /// <summary>Every metre of a lap, from the finishing line back to it: east and north of that line (m).</summary>
    static (float x, float y)[] Lap(TownRoad road)
    {
        var lap = road.file.lap; int from = (int)TownRoad.Line;
        return Enumerable.Range(0, lap.Length + 1).Select(i => lap[(from + i) % lap.Length]).Select(a => (a.x - lap[from].x, a.y - lap[from].y)).ToArray();
    }

    static float Size((float x, float y)[] lap) => MathF.Max(lap.Max(p => p.x) - lap.Min(p => p.x), lap.Max(p => p.y) - lap.Min(p => p.y));

    /// <summary>From a place to the straight way between two others.</summary>
    static float Away((float x, float y) p, (float x, float y) a, (float x, float y) b)
    {
        float wx = b.x - a.x, wy = b.y - a.y, t = Math.Clamp(((p.x - a.x) * wx + (p.y - a.y) * wy) / MathF.Max(wx * wx + wy * wy, 1e-6f), 0f, 1f);
        float dx = a.x + wx * t - p.x, dy = a.y + wy * t - p.y;
        return MathF.Sqrt(dx * dx + dy * dy);
    }

    public static void Run(Action<string, bool, string> check)
    {
        foreach (var (name, road, line) in Maps)
        {
            var lap = Lap(road); float size = Size(lap), most = 0f; int at = 0, n = line.Length / 2;
            (float x, float y) Corner(int i) => (line[i % n * 2], line[i % n * 2 + 1]);
            // along the lap, corner after corner: a metre belongs to the way it is on, or to the next one
            foreach (var p in lap)
            {
                float here = Away(p, Corner(at), Corner(at + 1));
                while (at + 1 < n && Away(p, Corner(at + 1), Corner(at + 2)) <= here) here = Away(p, Corner(++at), Corner(at + 1));
                most = MathF.Max(most, here);
            }
            check($"choice of map: the picture of the course is the lap ({name})", at == n - 1 && most < size * Off + 1f && line[0] == 0 && line[1] == 0 && n < 250,
                $"{n} corners; never more than {most:F1} m off, in a picture of {size:F0} m");
        }
    }

    /// <summary>Takes out every corner that the line does not need (Douglas and Peucker).</summary>
    static IEnumerable<(float x, float y)> Simpler((float x, float y)[] p, float off)
    {
        var keep = new SortedSet<int> { 0, p.Length - 1 }; var open = new Stack<(int, int)>(); open.Push((0, p.Length - 1));
        while (open.Count > 0)
        {
            var (a, b) = open.Pop(); int far = a; float most = off;
            for (int i = a + 1; i < b; i++) { float d = Away(p[i], p[a], p[b]); if (d > most) { most = d; far = i; } }
            if (far > a) { keep.Add(far); open.Push((a, far)); open.Push((far, b)); }
        }
        return keep.Select(i => p[i]);
    }

    public static void Write()
    {
        string project = typeof(MapLineTests).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>().First(a => a.Key == "Project").Value;
        string path = Path.Combine(project, "..", "Assets", "Slipline", "Core", "Track", "MapLines.Generated.cs");
        var s = new StringBuilder("namespace Slipline.Core\n{\n    // Written by \"dotnet run --project unity/CoreTests -- --lines\" from the laps in town.bytes and ring.bytes: for each corner,\n"
            + "    // metres east and north of the finishing line, where the line starts. The last corner is joined to the first.\n    public static class MapLines\n    {\n");
        foreach (var (name, road, _) in Maps)
        {
            var lap = Lap(road); var line = Simpler(lap, Size(lap) * Off).SkipLast(1).Select(p => $"{MathF.Round(p.x)}, {MathF.Round(p.y)}").ToArray();
            s.Append($"        public static readonly short[] {name} =\n        {{\n");
            for (int i = 0; i < line.Length; i += 12) s.Append("            " + string.Join(", ", line.Skip(i).Take(12)) + ",\n");
            s.Append("        };\n");
            Console.WriteLine($"{name}: {line.Length} corners");
        }
        File.WriteAllText(path, s.Append("    }\n}\n").ToString());
    }
}
