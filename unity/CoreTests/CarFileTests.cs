using System;
using System.IO;
using System.Linq;
using System.Reflection;
using Slipline.Core;

/// <summary>
/// The versions of the cars that are drawn while driving (tools/build-car/drive.mjs): made from the models that are in the
/// garage now, complete, the right way out and light enough.
/// </summary>
static class CarFileTests
{
    public static void Run(Action<string, bool, string> check)
    {
        string project = typeof(CarFileTests).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>().First(a => a.Key == "Project").Value;
        string folder = Path.Combine(project, "..", "Assets", "Slipline", "Resources", "Slipline", "Cars");
        foreach (var car in Car.All)
        {
            var file = new DriveFile(File.ReadAllBytes(Path.Combine(folder, car.id + "-drive.bytes")));
            bool same = file.model == DriveFile.Sum(File.ReadAllBytes(Path.Combine(folder, car.id + ".glb")));
            check($"{car.name}: the version for driving belongs to the model in the garage", same, same ? "same model" : "made from another one: run tools/build-car/drive.mjs");
            Shape(car, file, file.seen, "what is seen", 70000, check);
            Shape(car, file, file.shadow, "its shadow", 24000, check);
            Shape(car, file, file.mirrored, "what the wet road mirrors", 14000, check);
            Shape(car, file, file.ghost, "its ghost", 12000, check);
        }
    }

    static void Shape(Car car, DriveFile file, DriveFile.Shape s, string what, int most, Action<string, bool, string> check)
    {
        short Short(int corner, int k) => BitConverter.ToInt16(file.bytes, s.cornersAt + corner * DriveFile.CornerBytes + k * 2);
        (float x, float y, float z) At(int i)
        {
            int part = Short(i, 3);
            float x = Short(i, 0) / 32767f * file.metres, y = Short(i, 1) / 32767f * file.metres, z = Short(i, 2) / 32767f * file.metres;
            if (part == 0) return (x, y, z);
            int w = (part - 1) % 4 * 3;
            return (x + file.wheels[w], y + file.wheels[w + 1], z + file.wheels[w + 2]);
        }
        (float x, float y, float z) Facing(int i)
        {
            float x = Short(i, 4) / 32767f, z = Short(i, 5) / 32767f, y = 1f - MathF.Abs(x) - MathF.Abs(z), under = MathF.Max(-y, 0f);
            x += x >= 0f ? -under : under; z += z >= 0f ? -under : under;
            float l = MathF.Sqrt(x * x + y * y + z * z);
            return (x / l, y / l, z / l);
        }

        // the pieces follow each other, one for each material, and use only corners that exist
        int next = 0, last = -1, wrong = 0;
        foreach (var p in s.pieces)
        {
            if (p.first != next || p.count % 3 != 0 || p.material <= last || p.material >= DriveFile.Materials.Length) wrong++;
            next += p.count; last = p.material;
        }
        if (next != s.indices) wrong++;
        var index = new int[s.indices];
        for (int i = 0; i < index.Length; i++) index[i] = BitConverter.ToUInt16(file.bytes, s.indicesAt + i * 2);
        wrong += index.Count(i => i >= s.corners);
        for (int i = 0; i < s.corners; i++) if (Short(i, 3) < 0 || Short(i, 3) >= DriveFile.Parts) wrong++;
        check($"{car.name}: the file of {what} is complete", wrong == 0 && s.indices > 0, $"{s.pieces.Length} materials, {s.indices / 3} triangles, {s.corners} corners, {wrong} faults");
        if (wrong > 0) return;

        // the front of a triangle, clockwise in Unity, is where its corners say it faces
        double inside = 0, all = 0;
        float left = 9f, right = -9f, low = 9f, high = -9f, back = 9f, front = -9f;
        for (int t = 0; t < index.Length; t += 3)
        {
            var (a, b, c) = (At(index[t]), At(index[t + 1]), At(index[t + 2]));
            var (u, v) = ((x: b.x - a.x, y: b.y - a.y, z: b.z - a.z), (x: c.x - a.x, y: c.y - a.y, z: c.z - a.z));
            var n = (x: u.y * v.z - u.z * v.y, y: u.z * v.x - u.x * v.z, z: u.x * v.y - u.y * v.x);
            double area = Math.Sqrt(n.x * n.x + n.y * n.y + n.z * n.z), facing = 0;
            for (int k = 0; k < 3; k++) { var f = Facing(index[t + k]); facing += f.x * n.x + f.y * n.y + f.z * n.z; }
            all += area;
            if (facing < 0) inside += area;
            foreach (var p in new[] { a, b, c })
            {
                left = MathF.Min(left, p.x); right = MathF.Max(right, p.x); low = MathF.Min(low, p.y); high = MathF.Max(high, p.y); back = MathF.Min(back, p.z); front = MathF.Max(front, p.z);
            }
        }
        bool below = s == file.mirrored, coarse = below || s == file.ghost; // coarse: drawn from both sides; from below one can't see the roof
        check($"{car.name}: {what} is the right way out", inside < all * (coarse ? 0.01 : 0.002), $"{100 * inside / all:F3} % of the surface inside out");
        float length = front - back, width = right - left; // with its mirrors, and an aerial on the roof
        check($"{car.name}: {what} is as big as the car", MathF.Abs(length - car.length) < 0.04f && high > car.height * (below ? 0.8f : 1f) - 0.03f && high < car.height + 0.2f && width > car.width - 0.03f && width < car.width + 0.35f && low > -0.02f && low < 0.03f,
            $"{length:F2} x {width:F2} x {high - low:F2} m, the data sheet says {car.length:F2} x {car.width:F2} x {car.height:F2}, lowest point {low * 100f:F1} cm above the road");
        // the letters on the number plates: up is up in the picture, and they read from left to right, at the back as at the front
        foreach (var p in s.pieces.Where(p => DriveFile.Materials[p.material] == "Plate"))
        {
            var corners = index.Skip(p.first).Take(p.count).Distinct().ToArray();
            foreach (bool rear in new[] { true, false })
            {
                var plate = corners.Where(i => At(i).z < 0f == rear).ToArray();
                if (plate.Length == 0) continue;
                float U(int i) => BitConverter.ToUInt16(file.bytes, s.cornersAt + i * DriveFile.CornerBytes + 12) / 65535f;
                float V(int i) => BitConverter.ToUInt16(file.bytes, s.cornersAt + i * DriveFile.CornerBytes + 14) / 65535f;
                double Along(Func<int, float> a, Func<int, float> b) { double ma = plate.Average(a), mb = plate.Average(b); return plate.Sum(i => (a(i) - ma) * (b(i) - mb)); }
                bool upright = Along(i => At(i).y, V) > 0, readable = Along(i => At(i).x, U) > 0 == rear;
                check($"{car.name}: the {(rear ? "rear" : "front")} number plate can be read", upright && readable, upright ? readable ? "the right way round" : "mirrored" : "upside down");
            }
        }
        check($"{car.name}: {what} is light", s.indices / 3 <= most, $"{s.indices / 3} triangles, at most {most}");
    }
}
