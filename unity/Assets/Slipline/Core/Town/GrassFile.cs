using System;

namespace Slipline.Core
{
    /// <summary>Where a camera is and what it sees. x east, y north, z up, as in the town's files.</summary>
    public struct GrassView
    {
        public float x, y, z, forwardX, forwardY, forwardZ, rightX, rightY, rightZ, upX, upY, upZ;
        /// <summary>Tangents of half the angle of view.</summary>
        public float wide, high;
    }

    /// <summary>
    /// The lawns along the lap, cut into squares of 1 or 2 m (grass.bytes, made by tools/build-town/grass.py). The graphics card
    /// grows the blades by itself, in tufts of <see cref="Tuft"/> (Shaders/Grass.hlsl); what it has to be told in each frame is
    /// which squares to grow and how many tufts of each. That list is made here.
    /// </summary>
    public sealed class GrassFile
    {
        /// <summary>Bytes per square; blades in a tuft; tufts on a square, at most.</summary>
        public const int Stride = 32, Tuft = 64, Tufts = 16;
        /// <summary>Grass is drawn up to this far away (m).</summary>
        public const float Reach = 46f;
        /// <summary>Blades per m² next to the camera; up to where there are as many; how fast they thin out farther away.</summary>
        public const float Full = 500f, Close = 12f, Fall = 1.8f;
        /// <summary>Slices of the lap that can have a square within reach: how many behind the camera, how many ahead.</summary>
        public const int Behind = 15, Before = 18;

        public readonly int slice, slices, near, count;
        public readonly float lowX, lowY, lowZ;
        public readonly byte[] data;
        /// <summary>Where the squares begin in <see cref="data"/>.</summary>
        public readonly int start;
        readonly int[] first;
        // squares in view and how many blades they want, from the first look at them
        int[] square = new int[4096]; float[] want = new float[4096];

        public GrassFile(byte[] d)
        {
            if (d.Length < 32 || d[0] != 'G' || d[1] != 'R' || d[2] != 'S' || d[3] != '1') throw new FormatException("not a grass file");
            data = d;
            slice = BitConverter.ToInt32(d, 4); slices = BitConverter.ToInt32(d, 8); near = BitConverter.ToInt32(d, 12); count = BitConverter.ToInt32(d, 16);
            lowX = BitConverter.ToSingle(d, 20); lowY = BitConverter.ToSingle(d, 24); lowZ = BitConverter.ToSingle(d, 28);
            first = new int[4 * slices + 1];
            Buffer.BlockCopy(d, 32, first, 0, 4 * first.Length);
            start = 32 + 4 * first.Length;
            if (start + (long)count * Stride != d.Length) throw new FormatException("grass file of the wrong length");
        }

        /// <summary>Blades wanted on a square of this size at this distance.</summary>
        public static float Wanted(float size, float distance, float density)
        {
            float thin = distance > Close ? MathF.Pow(Close / distance, Fall) : 1f;
            return MathF.Min(Full * density * size * size * thin, Tuft * Tufts);
        }

        /// <summary>
        /// Writes down the tufts that a camera sees: the number of the square times <see cref="Tufts"/> plus the number of the
        /// tuft. Returns how many there are. Where wide meadows would need more than the list can hold, the grass gets thinner
        /// everywhere, little by little.
        /// </summary>
        /// <param name="metre">Metre of the lap next to the camera.</param>
        /// <param name="density">How dense the grass should be (1: all of it), and how dense it is.</param>
        public int List(int metre, in GrassView v, ref float density, float[] list)
        {
            int n = 0, here = metre / slice, found = 0;
            float all = 0f;
            float slopeX = MathF.Sqrt(1f + v.wide * v.wide), slopeY = MathF.Sqrt(1f + v.high * v.high);
            for (int group = 0; group < 4; group++)
                for (int k = -Behind; k <= Before; k++)
                {
                    int s = ((here + k) % slices + slices) % slices, end = first[group * slices + s + 1];
                    for (int i = first[group * slices + s]; i < end; i++)
                    {
                        int o = start + i * Stride;
                        float size = data[o + 11], half = size * 0.5f;
                        float x = lowX + (data[o] | data[o + 1] << 8) + half - v.x, y = lowY + (data[o + 2] | data[o + 3] << 8) + half - v.y;
                        float flat = x * x + y * y;
                        if (flat > (Reach + 1f) * (Reach + 1f)) continue;
                        float z = lowZ + (data[o + 4] | data[o + 5] << 8) * 0.01f - v.z;
                        float deep = x * v.forwardX + y * v.forwardY + z * v.forwardZ, round = size * 0.8f + 0.2f; // the square lies in a ball of this size
                        if (deep < -round || MathF.Abs(x * v.rightX + y * v.rightY + z * v.rightZ) > deep * v.wide + round * slopeX
                            || MathF.Abs(x * v.upX + y * v.upY + z * v.upZ) > deep * v.high + round * slopeY) continue;
                        float distance = MathF.Max(MathF.Sqrt(flat + z * z) - size * 0.75f, 0.5f);
                        if (distance > Reach) continue;
                        if (found == square.Length) { Array.Resize(ref square, found * 2); Array.Resize(ref want, found * 2); }
                        square[found] = i;
                        all += want[found++] = Wanted(size, distance, density);
                    }
                }
            // each square's number of tufts is rounded up
            float share = MathF.Min(1f, (list.Length - found) * Tuft / MathF.Max(all, 1f));
            density *= MathF.Max(share, 0f);
            for (int i = 0; i < found; i++)
                for (int t = 0, tufts = (int)MathF.Ceiling(want[i] * share / Tuft); t < tufts && n < list.Length; t++) list[n++] = square[i] * Tufts + t;
            return n;
        }
    }
}
