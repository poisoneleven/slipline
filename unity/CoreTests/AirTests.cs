using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using Slipline.Core;

/// <summary>The shade in the air along a lap (air.bytes), of which the game makes beams of light.</summary>
static class AirTests
{
    const int Window = 8; // SunAir.cs: Tiles

    public static void Run(Action<string, bool, string> check)
    {
        string project = typeof(AirTests).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>().First(a => a.Key == "Project").Value;
        string folder = Path.Combine(project, "..", "Assets", "Slipline", "Resources", "Slipline", "Town");
        var town = new TownFile(File.ReadAllBytes(Path.Combine(folder, "town.bytes")));
        var all = new byte[town.LightBytes(3)];
        foreach (var b in town.blocks) if (b.kind == TownBlock.Light) Buffer.BlockCopy(town.Bytes(b), 0, all, (int)b.a, b.size);
        var sun = town.blocks.First(b => b.kind == TownBlock.CarSun);
        Run("air", town, all, town.Bytes(sun).AsSpan(0, sun.size).ToArray(), File.ReadAllBytes(Path.Combine(folder, "air.bytes")), 1, check);
    }

    const float Roof = 1.1f; // Car.hlsl: CAR_UP

    /// <param name="all">The light map as it is stored.</param>
    /// <param name="above">The sun on the upper half of cars.</param>
    /// <param name="step">Looks only at every so many metres.</param>
    public static void Run(string name, LapFile town, byte[] all, byte[] above, byte[] bytes, int step, Action<string, bool, string> check)
    {
        var clock = Stopwatch.StartNew();
        var air = new AirFile(bytes);
        double read = clock.Elapsed.TotalMilliseconds;
        double high = Evening.Height * Math.PI / 180, way = Evening.Azimuth * Math.PI / 180;
        check(name + ": the shade belongs to the evening's sun", Math.Abs(air.riseX - Math.Sin(way) * Math.Tan(high)) < 1e-4 && Math.Abs(air.riseY - Math.Cos(way) * Math.Tan(high)) < 1e-4,
            $"it stands {Math.Atan(Math.Sqrt(air.riseX * air.riseX + air.riseY * air.riseY)) * 180 / Math.PI:F1} degrees high");

        // On the road, the air and the light map have to agree about where the sun shines: they were worked out separately. Only at
        // the edges of shadows they can't: one texel of the air covers this much of the road on the way to the sun, and a metre across.
        int w = town.lightWidth, h = town.lightHeight;
        var light = new byte[w * h]; Eac.Unpack(all, w / 4, h / 4, light);
        int Light(float at, float left)
        {
            town.InLight((at % town.length + town.length) % town.length, left, out float u, out float v, out _);
            return light[Math.Clamp((int)(v * h), 0, h - 1) * w + Math.Clamp((int)(u * w), 0, w - 1)];
        }
        float reach = 0.6f * air.texel / (float)Math.Tan(high), aside = 0.6f * air.texel;
        int lit = 0, dark = 0, wrong = 0, sunny = 0, shady = 0, astray = 0, edges = 0;
        const int Row = 4096; int rows = above.Length / Row;
        for (int m = 0; m < town.length; m += 3 * step)
            for (float left = -3f; left <= 3f; left += 1.5f)
            {
                var q = town.lap[m]; float x = q.x - MathF.Sin(q.heading) * left, y = q.y + MathF.Cos(q.heading) * left;
                int value = Light(m, left);

                town.InCarSun(m, out float cu, out float cv, out _);
                int roof = above[Math.Clamp((int)((cv + left * town.CarSunAcross) * rows), 0, rows - 1) * Row + Math.Clamp((int)(cu * Row), 0, Row - 1)];
                if (roof <= 40 || roof >= 215)
                {
                    if (roof >= 215) sunny++; else shady++;
                    if (air.Shade(x, y, town.height[m] + Roof) > town.height[m] + Roof + 0.25f == roof >= 215) astray++;
                }
                if (value > 40 && value < 215) continue;
                bool edge = false; float turn = (float)way + q.heading; // from the road's way to the sun's, to the right
                for (int k = -2; k <= 2 && !edge; k++)
                    for (int c = -1; c <= 1 && !edge; c++)
                    {
                        float along = k * 0.5f * reach, over = c * aside; // to the sun, and to the right of that
                        int there = Light(m + along * MathF.Sin(turn) + over * MathF.Cos(turn), left + along * MathF.Cos(turn) - over * MathF.Sin(turn));
                        edge = value >= 215 ? there < 215 : there > 40;
                    }
                if (edge) { edges++; continue; }
                bool shaded = air.Shade(x, y, town.height[m]) > town.height[m] + 0.25f;
                if (value >= 215) lit++; else dark++;
                if (shaded == value >= 215) wrong++;
            }
        check(name + ": and with the light on the roofs of cars", astray < (sunny + shady) / 20 && sunny > lit && shady > 1000,
            $"{100.0 * sunny / (sunny + shady):F0} % of the lane are sunny up there, {100.0 * lit / (lit + dark):F0} % on the road; {astray} of {sunny + shady} places differ");
        check(name + ": light and shade agree with the light map of the road", wrong < (lit + dark) / 50 && lit > 2000 && dark > 1000,
            $"{air.kept} tiles of {air.Side} m, read in {read:F0} ms; {lit} places in the sun, {dark} in the shade, {wrong} differ; {edges} more lie at the edge of a shadow");

        // Everything a camera sees ahead while driving is there.
        int missing = 0, places = 0;
        for (int m = 0; m < town.length; m += 7 * step)
            for (int a = -4; a <= 4; a++)
                for (float far = 0f; far <= 90f; far += 10f)
                    for (float z = 0f; z <= 12f; z += 4f)
                    {
                        var q = town.lap[m]; float turn = q.heading + a * 0.13f;
                        places++; if (air.Shade(q.x + MathF.Cos(turn) * far, q.y + MathF.Sin(turn) * far, town.height[m] + z) <= air.low) missing++;
                    }
        check(name + ": the whole view along the lap is known", missing < places / 500, $"{missing} of {places} places are not");

        // The piece that the graphics card gets: each ray at its remainder, and nothing thrown away.
        var piece = new byte[air.copies][];
        for (int k = 0; k < piece.Length; k++) piece[k] = new byte[(Window * air.texels >> k) * (Window * air.texels >> k)];
        int off = 0, side = Window * air.texels, known = 0; long made = 0; double took = 0; int turns = 0;
        for (int m = 0; m < town.length; m += 97 * step, turns++)
        {
            var q = town.lap[m]; air.Ray(q.x, q.y, town.height[m], out float side_, out float up);
            int x = (int)MathF.Floor(side_ / air.Side) - Window / 2, y = (int)MathF.Floor(up / air.Side) - Window / 2;
            clock.Restart(); long before = GC.GetAllocatedBytesForCurrentThread();
            int begin = air.Begin(town.height[m]); float lowest = air.low + begin * air.Step;
            known += air.Fill(x, y, Window, begin, piece);
            made += GC.GetAllocatedBytesForCurrentThread() - before; took += clock.Elapsed.TotalMilliseconds;
            for (int j = 0; j < side; j += 5)
                for (int i = 0; i < side; i += 3)
                {
                    int tx = x * air.texels + i, ty = y * air.texels + j; // a place on this ray: on the wall itself
                    float want = Math.Clamp(air.Shade((tx + 0.5f) * air.texel * air.sideX, (tx + 0.5f) * air.texel * air.sideY, (ty + 0.5f) * air.texel), lowest, lowest + air.range);
                    float is_ = lowest + piece[0][((ty % side) + side) % side * side + ((tx % side) + side) % side] / 255f * air.range;
                    if (MathF.Abs(want - is_) > 0.01f) off++;
                }
        }
        check(name + ": the piece around the camera is put together right", off == 0 && made == 0 && took / turns < 1.0 && known > turns * 24,
            $"{off} rays wrong, {took / turns:F3} ms, {made} bytes; {known / (float)turns:F0} of {Window * Window} tiles known on average");
    }
}
