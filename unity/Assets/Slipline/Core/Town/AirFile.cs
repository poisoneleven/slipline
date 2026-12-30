using System;

namespace Slipline.Core
{
    /// <summary>
    /// How high up the air next to the lap lies in the shade (volumetric light): air.bytes, made by tools/build-town/air.py, where
    /// the file is described. The air is divided into rays of the sun, one for each texel of a large picture; below the height
    /// that the texel stands for, nothing of the sun arrives. The picture is cut into tiles, and only those are there through
    /// which one can look while driving. x east, y north, z up, as in the town's files. On the ring, whose ups and downs are too
    /// much for a byte, each tile counts its heights from a level of its own (tools/build-ring/beams.py).
    /// </summary>
    public sealed class AirFile
    {
        /// <summary>Tiles from west to east and from south to north; the first one's west and south edge, in tiles.</summary>
        public readonly int across, along, west, south;
        /// <summary>Texels along a tile, and the smaller copies of it, the full one included.</summary>
        public readonly int texels, copies;
        /// <summary>Metres per texel; the height at which the rays are counted; what 0 stands for, and how much more 255 (m).</summary>
        public readonly float texel, level, low, range;
        public readonly int kept;
        /// <summary>One step of a height (m).</summary>
        public float Step => range / 255f;
        readonly ushort[] which;
        readonly short[] begins; // for each tile: so many steps above "low" its heights begin; null: none
        readonly byte[] tiles; // one after the other, each with its smaller copies, one byte per texel, row by row from the south
        readonly int each;

        /// <summary>Length of a tile's side (m).</summary>
        public float Side => texels * texel;

        public AirFile(byte[] d)
        {
            if (d.Length < 44 || d[0] != 'A' || d[1] != 'I' || d[2] != 'R' || d[3] != '1' && d[3] != '2') throw new FormatException("not an air file");
            across = BitConverter.ToInt32(d, 4); along = BitConverter.ToInt32(d, 8); west = BitConverter.ToInt32(d, 12); south = BitConverter.ToInt32(d, 16);
            texels = BitConverter.ToInt32(d, 20); copies = BitConverter.ToInt32(d, 24);
            texel = BitConverter.ToSingle(d, 28); level = BitConverter.ToSingle(d, 32); low = BitConverter.ToSingle(d, 36); range = BitConverter.ToSingle(d, 40);
            which = new ushort[across * along];
            Buffer.BlockCopy(d, 44, which, 0, 2 * which.Length);
            foreach (var n in which) kept = Math.Max(kept, n);
            for (int k = 0; k < copies; k++) each += (texels >> k) * (texels >> k);
            int at = 44 + 2 * which.Length;
            if (d[3] == '2') { begins = new short[kept]; Buffer.BlockCopy(d, at, begins, 0, 2 * kept); at += 2 * kept; }
            if (at + (long)kept * each / 2 != d.Length) throw new FormatException("air file of the wrong length");
            tiles = new byte[kept * each];
            for (int i = 0, to = 0; i < kept; i++)
                for (int k = 0; k < copies; k++)
                {
                    int blocks = (texels >> k) / 4, size = (texels >> k) * (texels >> k);
                    Eac.Unpack(d.AsSpan(at, size / 2), blocks, blocks, tiles.AsSpan(to, size));
                    at += size / 2; to += size;
                }
        }

        /// <summary>Where the tile begins in <see cref="tiles"/>, or -1. x and y count tiles from the middle of the town.</summary>
        int Find(int x, int y)
        {
            x -= west; y -= south;
            int n = x < 0 || y < 0 || x >= across || y >= along ? 0 : which[y * across + x];
            return n == 0 ? -1 : (n - 1) * each;
        }

        /// <summary>
        /// Puts together a square of tiles, and its smaller copies. Every tile has its fixed place in it, no matter where the
        /// square begins (what leaves on one side comes in again on the other): so the graphics card finds each ray by its
        /// remainder.
        /// </summary>
        /// <param name="x">The first tile, y too; n: tiles along a side.</param>
        /// <param name="begin">So many steps above "low" the picture's heights begin: <see cref="Begin"/>.</param>
        /// <param name="to">One picture for each copy.</param>
        /// <returns>How many of the tiles are known. The others are lit from top to bottom.</returns>
        public int Fill(int x, int y, int n, int begin, byte[][] to)
        {
            int known = 0;
            for (int j = y; j < y + n; j++)
                for (int i = x; i < x + n; i++)
                {
                    int from = Find(i, j), column = (i % n + n) % n, row = (j % n + n) % n;
                    if (from >= 0) known++;
                    int more = (from < 0 || begins == null ? 0 : begins[from / each]) - begin;
                    for (int k = 0; k < copies; k++)
                    {
                        int side = texels >> k;
                        for (int r = 0; r < side; r++)
                        {
                            var line = to[k].AsSpan((row * side + r) * n * side + column * side, side);
                            if (from < 0) line.Clear();
                            else if (more == 0) tiles.AsSpan(from + r * side, side).CopyTo(line);
                            else for (int c = 0; c < side; c++) line[c] = (byte)Math.Clamp(tiles[from + r * side + c] + more, 0, 255);
                        }
                        if (from >= 0) from += side * side;
                    }
                }
            return known;
        }

        /// <summary>From which step on heights are needed where the road is this high (m).</summary>
        public int Begin(float road) => begins == null ? 0 : Math.Max(0, (int)MathF.Floor((road - 30f - low) / Step));

        /// <summary>
        /// Up to which height (m) nothing of the sun arrives on the ray that goes through this place; the lowest there is where
        /// nothing is known.
        /// </summary>
        /// <param name="slantX">How far to the east a ray gets on its way up by one metre; slantY: to the north.</param>
        public float Shade(float x, float y, float z, float slantX, float slantY)
        {
            x = (x - slantX * (z - level)) / texel; y = (y - slantY * (z - level)) / texel;
            int i = (int)MathF.Floor(x), j = (int)MathF.Floor(y), p = (int)MathF.Floor((float)i / texels), q = (int)MathF.Floor((float)j / texels), from = Find(p, q);
            return low + (from < 0 ? 0f : (tiles[from + (j - q * texels) * texels + i - p * texels] + (begins == null ? 0 : begins[from / each])) * Step);
        }
    }
}
