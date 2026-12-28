using System;

namespace Slipline.Core
{
    /// <summary>
    /// Pictures with one channel as the graphics chips of phones read them (EAC R11): eight bytes for each block of 4 x 4 texels,
    /// a middle value, a factor and a table for the steps around it, and three bits per texel, column by column, highest first.
    /// tools/build-town/eac.py packs them. Rows of blocks begin at the bottom of the picture.
    /// </summary>
    public static class Eac
    {
        static readonly sbyte[] Tables =
        {
            -3, -6, -9, -15, 2, 5, 8, 14, -3, -7, -10, -13, 2, 6, 9, 12, -2, -5, -8, -13, 1, 4, 7, 12, -2, -4, -6, -13, 1, 3, 5, 12,
            -3, -6, -8, -12, 2, 5, 7, 11, -3, -7, -9, -11, 2, 6, 8, 10, -4, -7, -8, -11, 3, 6, 7, 10, -3, -5, -8, -11, 2, 4, 7, 10,
            -2, -6, -8, -10, 1, 5, 7, 9, -2, -5, -8, -10, 1, 4, 7, 9, -2, -4, -8, -10, 1, 3, 7, 9, -2, -5, -7, -10, 1, 4, 6, 9,
            -3, -4, -7, -10, 2, 3, 6, 9, -1, -2, -3, -10, 0, 1, 2, 9, -4, -6, -8, -9, 3, 5, 7, 8, -3, -5, -7, -9, 2, 4, 6, 8,
        };
        /// <summary>The tables tried for smaller copies: an even spread, two groups, and most in one place with a few outside.</summary>
        static readonly int[] Few = { 0, 6, 13 };
        /// <summary>For each of these tables the step that comes nearest to -16, -15.5 ... 15.5.</summary>
        static readonly byte[] Nearest = Find();

        static byte[] Find()
        {
            var o = new byte[Few.Length * 64];
            for (int i = 0; i < o.Length; i++)
            {
                float want = (i % 64 - 32) * 0.5f, best = float.MaxValue;
                for (int j = 0; j < 8; j++) { float d = Math.Abs(Tables[Few[i / 64] * 8 + j] - want); if (d < best) { best = d; o[i] = (byte)j; } }
            }
            return o;
        }

        static int Value(int middle, int factor, int step)
        {
            int v = middle * 8 + 4 + step * factor * 8;
            return v < 0 ? 0 : v > 2047 ? 2047 : v;
        }

        /// <summary>The 16 values (0..2047) of a block, column by column.</summary>
        static void Read(ReadOnlySpan<byte> b, int at, int[] to, int[] eight)
        {
            int middle = b[at], factor = b[at + 1] >> 4, table = (b[at + 1] & 15) * 8;
            for (int k = 0; k < 8; k++) eight[k] = Value(middle, factor, Tables[table + k]);
            int high = b[at + 2] << 16 | b[at + 3] << 8 | b[at + 4], low = b[at + 5] << 16 | b[at + 6] << 8 | b[at + 7];
            for (int k = 0; k < 8; k++) { to[k] = eight[high >> (21 - 3 * k) & 7]; to[8 + k] = eight[low >> (21 - 3 * k) & 7]; }
        }

        /// <summary>The whole picture, one byte per texel. Width and height count blocks.</summary>
        public static void Unpack(ReadOnlySpan<byte> from, int width, int height, Span<byte> to)
        {
            var t = new int[16]; var eight = new int[8];
            for (int y = 0, at = 0; y < height; y++)
                for (int x = 0; x < width; x++, at += 8)
                {
                    Read(from, at, t, eight);
                    int o = (y * width * 4 + x) * 4;
                    for (int k = 0; k < 16; k++) to[o + (k & 3) * width * 4 + (k >> 2)] = (byte)((t[k] * 255 + 1023) / 2047);
                }
        }

        /// <summary>
        /// The next smaller copy of a picture: each texel is the mean of four. Width and height count the larger one's blocks,
        /// and are even.
        /// </summary>
        public static void Shrink(ReadOnlySpan<byte> large, int width, int height, Span<byte> small)
        {
            var t = new int[16]; var q = new int[16]; var eight = new int[8];
            int half = width / 2;
            for (int y = 0; y < height / 2; y++)
                for (int x = 0; x < half; x++)
                {
                    int o = (y * half + x) * 8, a = (y * 2 * width + x * 2) * 8, b = a + 8, c = a + width * 8, d = c + 8;
                    if (Plain(large, a) && Same(large, a, b) && Same(large, a, c) && Same(large, a, d)) { large.Slice(a, 8).CopyTo(small.Slice(o)); continue; }
                    // column by column: the lower left block gives the first half of the first two columns
                    for (int k = 0; k < 4; k++)
                    {
                        Read(large, k == 0 ? a : k == 1 ? b : k == 2 ? c : d, q, eight);
                        for (int i = 0; i < 2; i++)
                            for (int j = 0; j < 2; j++)
                                t[((k & 1) * 2 + i) * 4 + (k >> 1) * 2 + j] = (q[i * 8 + j * 2] + q[i * 8 + j * 2 + 1] + q[i * 8 + 4 + j * 2] + q[i * 8 + 5 + j * 2] + 2) >> 2;
                    }
                    Write(t, small, o);
                }
        }

        /// <summary>All texels of the block are the same.</summary>
        static bool Plain(ReadOnlySpan<byte> b, int at) => b[at + 2] == b[at + 5] && b[at + 3] == b[at + 6] && b[at + 4] == b[at + 7] && (b[at + 2] == 0x92 && b[at + 3] == 0x49 && b[at + 4] == 0x24
            || b[at + 2] == 0x6D && b[at + 3] == 0xB6 && b[at + 4] == 0xDB || b[at + 2] == 0xFF && b[at + 3] == 0xFF && b[at + 4] == 0xFF);
        static bool Same(ReadOnlySpan<byte> b, int p, int q)
        {
            for (int k = 0; k < 8; k++) if (b[p + k] != b[q + k]) return false;
            return true;
        }

        static void Write(int[] t, Span<byte> to, int o)
        {
            int lo = 2047, hi = 0;
            for (int i = 0; i < 16; i++) { if (t[i] < lo) lo = t[i]; if (t[i] > hi) hi = t[i]; }
            if (hi - lo < 9)
            {
                int m = (lo + hi) / 2;
                to[o] = (byte)(m < 9 ? 0 : m > 2038 ? 255 : Math.Max(0, Math.Min(255, (m - 4 + 4) / 8)));
                to[o + 1] = (byte)(m < 9 || m > 2038 ? 1 << 4 : 1 << 4 | 13);
                // steps 3 (all the way down), 7 (up) and 4 (none)
                byte a = (byte)(m < 9 ? 0x6D : m > 2038 ? 0xFF : 0x92), b = (byte)(m < 9 ? 0xB6 : m > 2038 ? 0xFF : 0x49), c = (byte)(m < 9 ? 0xDB : m > 2038 ? 0xFF : 0x24);
                to[o + 2] = to[o + 5] = a; to[o + 3] = to[o + 6] = b; to[o + 4] = to[o + 7] = c;
                return;
            }
            int best = int.MaxValue;
            for (int n = 0; n < Few.Length; n++)
            {
                int k0 = Few[n] * 8, reach = Tables[k0 + 7] - Tables[k0 + 3];
                int factor = Math.Max(1, Math.Min(15, ((hi - lo) / 8 + reach - 1) / reach));
                int middle = Math.Max(0, Math.Min(255, ((lo + hi - 8) - (Tables[k0 + 7] + Tables[k0 + 3]) * factor * 8 + 8) / 16));
                float per = 0.25f / factor; int zero = middle * 8 + 4;
                int off = 0; long bits = 0;
                for (int i = 0; i < 16; i++)
                {
                    int want = (int)((t[i] - zero) * per + 32.5f), step = Nearest[n * 64 + (want < 0 ? 0 : want > 63 ? 63 : want)];
                    int d = Value(middle, factor, Tables[k0 + step]) - t[i];
                    off += d * d; bits = bits << 3 | (long)step;
                }
                if (off >= best) continue;
                best = off;
                to[o] = (byte)middle; to[o + 1] = (byte)(factor << 4 | Few[n]);
                for (int i = 0; i < 6; i++) to[o + 2 + i] = (byte)(bits >> (40 - 8 * i));
            }
        }
    }
}
