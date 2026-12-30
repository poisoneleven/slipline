using System.Collections.Generic;

namespace Slipline.Core
{
    /// <summary>
    /// Cuts a mesh whose triangles are sorted by the pieces of the lap into parts that can be drawn in one go: every run of pieces
    /// that is in sight from somewhere is one of them. They overlap; no corner or triangle is stored twice for that.
    /// </summary>
    public sealed class PieceParts
    {
        /// <summary>The pieces from first to end (without it), and the numbers in the mesh's list of triangles that belong to them.</summary>
        public struct Part { public int first, end, from, count; }

        /// <summary>From each piece of the lap, which parts to draw.</summary>
        public sealed class List
        {
            /// <summary>Per piece the first of its parts, and the end.</summary>
            public int[] from;
            public int[] part;
        }

        public readonly List<Part> parts = new List<Part>();
        readonly Dictionary<long, int> known = new Dictionary<long, int>();

        /// <param name="pieces">Pieces of the lap.</param>
        /// <param name="lists">What is in sight, and per piece the first of its numbers in the list of triangles, and the end. If there
        /// is one piece more than the lap has, that is the country far around, which is always drawn.</param>
        public List Add(int pieces, params (RingFile.Runs runs, int[] start)[] lists)
        {
            var o = new List { from = new int[pieces + 1] };
            var part = new List<int>();
            void Take(int[] start, int first, int end)
            {
                if (start[end] == start[first]) return; // nothing there
                long key = (long)start[first] << 32 | (uint)start[end];
                if (!known.TryGetValue(key, out int n))
                {
                    n = known[key] = parts.Count;
                    parts.Add(new Part { first = first, end = end, from = start[first], count = start[end] - start[first] });
                }
                part.Add(n);
            }
            for (int p = 0; p < pieces; p++)
            {
                foreach (var (runs, start) in lists)
                {
                    for (int r = runs.from[p]; r < runs.from[p + 1]; r++)
                    {
                        int first = runs.first[r], end = first + runs.length[r];
                        if (end <= pieces) { Take(start, first, end); continue; }
                        Take(start, first, pieces); Take(start, 0, end - pieces); // on over the end of the lap
                    }
                    if (start.Length > pieces + 1) Take(start, pieces, pieces + 1);
                }
                o.from[p + 1] = part.Count;
            }
            o.part = part.ToArray();
            return o;
        }
    }
}
