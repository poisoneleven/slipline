using System;

namespace Slipline.Core
{
    /// <summary>
    /// A file with packed blocks of numbers and meshes, as the workshops in tools/build-town and tools/build-ring write them.
    /// </summary>
    public abstract class PackedFile
    {
        /// <summary>Metres per position step.</summary>
        public const float Step = 1f / 200f;

        protected byte[] data;
        readonly Inflate inflate = new Inflate();
        /// <summary>The block that was unpacked last, and where reading goes on: in it, or in the file itself.</summary>
        protected byte[] buffer = new byte[1 << 16];
        protected int at;

        protected PackedFile(byte[] file) { data = file; }

        /// <summary>Lets go of the file once everything has been unpacked.</summary>
        public virtual void Close() { data = buffer = null; }

        /// <summary>Numbers of the file itself.</summary>
        protected int Int() { int v = BitConverter.ToInt32(data, at); at += 4; return v; }
        protected float Float() { float v = BitConverter.ToSingle(data, at); at += 4; return v; }
        protected static int Int32(byte[] from, ref int at) { int v = BitConverter.ToInt32(from, at); at += 4; return v; }
        /// <summary>A number of the block that is open.</summary>
        protected int Int(byte[] from) => Int32(from, ref at);

        /// <summary>Unpacks a block into the buffer and starts to read it.</summary>
        protected void Open(int from, int packed, int size)
        {
            if (buffer.Length < size) buffer = new byte[Math.Max(size, buffer.Length * 2)];
            int n = inflate.Unpack(data, from, packed, buffer);
            if (n != size) throw new FormatException("damaged file");
            at = 0;
        }

        // Meshes, as tools/build-town/pack.py describes them: every number is stored as the difference to a guess that is made
        // from corners already known.

        int[] near = new int[0];        // per corner three corners of an earlier triangle; the first is -1 if there is none
        bool[] edge = new bool[0];      // the first two of them share an edge with the corner's own triangle
        int[] own = new int[0];         // per corner the triangle in which it appears first
        int[] value = new int[0], green = new int[0];
        bool[] fits = new bool[0];      // the plane of the three is good enough to follow
        long[] w1 = new long[0], w2 = new long[0], det = new long[0];
        sbyte[] facing = new sbyte[0];

        protected void ReadMesh(TownMesh m)
        {
            int n = Int(buffer), indices = Int(buffer), ways = at;
            at += Columns;
            m.Size(n, indices);
            if (own.Length < n)
            {
                int k = n + n / 4;
                near = new int[k * 3]; edge = new bool[k]; own = new int[k]; value = new int[k]; green = new int[k];
                fits = new bool[k]; w1 = new long[k]; w2 = new long[k]; det = new long[k]; facing = new sbyte[k * 3];
            }
            // ---- triangles
            var tri = m.triangles; int low = at, high = at + indices, count = 0;
            for (int t = 0; t < indices; t += 3)
            {
                int start = count;
                for (int k = 0; k < 3; k++)
                {
                    int z = buffer[low + t + k] | buffer[high + t + k] << 8;
                    tri[t + k] = (ushort)(z == 0 ? count++ : count - z);
                }
                for (int i = start; i < count; i++)
                {
                    own[i] = t; edge[i] = false;
                    if (t == 0) { near[i * 3] = -1; continue; }
                    near[i * 3] = tri[t - 3]; near[i * 3 + 1] = tri[t - 2]; near[i * 3 + 2] = tri[t - 1];
                    if (count != start + 1 || i != tri[t + 2] || i == tri[t] || i == tri[t + 1]) continue;
                    int a = tri[t], b = tri[t + 1];
                    for (int q = t - 3; q >= 0 && q >= t - 12; q -= 3)
                    {
                        int has = 0, third = -1;
                        for (int k = 0; k < 3; k++) if (tri[q + k] == a || tri[q + k] == b) has++; else third = tri[q + k];
                        if (has != 2) continue;
                        near[i * 3] = a; near[i * 3 + 1] = b; near[i * 3 + 2] = third; edge[i] = true;
                        break;
                    }
                }
            }
            if (count != n) throw new FormatException("damaged mesh");
            at += 2 * indices;
            // ---- corners, column by column
            Column(m.x, n, 3, buffer[ways], m); Column(m.y, n, 3, buffer[ways + 1], m); Column(m.z, n, 3, buffer[ways + 2], m);
            bool plane = false; for (int c = 3; c < Columns; c++) plane |= buffer[ways + c] == Along;
            if (plane) Planes(m, n);
            if (buffer[ways + 3] == Face || buffer[ways + 4] == Face || buffer[ways + 5] == Face) Facing(m, n);
            for (int c = 3; c < Columns; c++)
            {
                int way = buffer[ways + c], size = c == 7 || c == 8 || c >= 17 ? 2 : 1;
                int face = c - 3;
                // red and blue are stored after green, as differences to how far green was off
                bool like = c == 10 || c == 11 || c == 14 || c == 15, first = c == 9 || c == 13;
                Column(value, n, size, way, m, c < 7, face, like, first);
                switch (c)
                {
                    case 3: To(m.nx, n); break; case 4: To(m.ny, n); break; case 5: To(m.nz, n); break; case 6: To(m.kind, n); break;
                    case 7: To(m.u, n); break; case 8: To(m.v, n); break;
                    case 9: To(m.g, n); break; case 10: To(m.r, n); break; case 11: To(m.b, n); break; case 12: To(m.a, n); break;
                    case 13: To(m.lg, n); break; case 14: To(m.lr, n); break; case 15: To(m.lb, n); break; case 16: To(m.la, n); break;
                    case 17: To(m.mu, n); break; case 18: To(m.mv, n); break;
                }
            }
        }

        const int Columns = 19, Before = 0, Across = 1, Along = 2, Face = 3;

        void To(sbyte[] o, int n) { for (int i = 0; i < n; i++) o[i] = (sbyte)value[i]; }
        void To(byte[] o, int n) { for (int i = 0; i < n; i++) o[i] = (byte)value[i]; }
        void To(ushort[] o, int n) { for (int i = 0; i < n; i++) o[i] = (ushort)value[i]; }

        /// <summary>Reads one number of every corner.</summary>
        void Column(int[] v, int n, int size, int way, TownMesh m, bool signed = false, int face = 0, bool like = false, bool first = false)
        {
            int b1 = size > 1 ? at + n : 0, b2 = size > 2 ? at + 2 * n : 0;
            int lowest = signed ? -127 : 0, highest = signed ? 127 : (1 << 8 * size) - 1, mask = (1 << 8 * size) - 1;
            for (int i = 0; i < n; i++)
            {
                int z = buffer[at + i];
                if (size > 1) z |= buffer[b1 + i] << 8;
                if (size > 2) z |= buffer[b2 + i] << 16;
                int d = (z >> 1) ^ -(z & 1), guess = i > 0 ? v[i - 1] : 0;
                if (way == Face) guess = facing[i * 3 + face];
                else if (way != Before)
                {
                    int k = i * 3;
                    if (way == Along && fits[i])
                    {
                        long a = v[near[k]], over = 2 * (w1[i] * (v[near[k + 1]] - a) + w2[i] * (v[near[k + 2]] - a)) + det[i], under = 2 * det[i];
                        long q = over / under;
                        if (over % under < 0) q--;
                        guess = (int)(a + q);
                    }
                    else if (edge[i]) guess = v[near[k]] + v[near[k + 1]] - v[near[k + 2]];
                    if (size < 3) guess = guess < lowest ? lowest : guess > highest ? highest : guess;
                }
                if (like) d += green[i];
                int now = guess + d;
                if (size < 3) now = signed ? (sbyte)now : now & mask;
                if (first) green[i] = now - guess;
                v[i] = now;
            }
            at += size * n;
        }

        /// <summary>For each corner, how to follow the plane of the three corners near it.</summary>
        void Planes(TownMesh m, int n)
        {
            const int far = 1 << 13;
            for (int i = 0; i < n; i++)
            {
                fits[i] = false;
                int a = near[i * 3], b = near[i * 3 + 1], c = near[i * 3 + 2];
                if (a < 0) continue;
                long ux = m.x[b] - m.x[a], uy = m.y[b] - m.y[a], uz = m.z[b] - m.z[a], vx = m.x[c] - m.x[a], vy = m.y[c] - m.y[a], vz = m.z[c] - m.z[a];
                long dx = m.x[i] - m.x[a], dy = m.y[i] - m.y[a], dz = m.z[i] - m.z[a];
                if (Most(ux, uy, uz) >= far || Most(vx, vy, vz) >= far || Most(dx, dy, dz) >= far) continue;
                long nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, ax = Math.Abs(nx), ay = Math.Abs(ny), az = Math.Abs(nz);
                long d, p, q;
                if (ax >= ay && ax >= az) { d = nx; p = dy * vz - dz * vy; q = uy * dz - uz * dy; }
                else if (ay >= az) { d = ny; p = dz * vx - dx * vz; q = uz * dx - ux * dz; }
                else { d = nz; p = dx * vy - dy * vx; q = ux * dy - uy * dx; }
                if (d == 0) continue;
                if (d < 0) { d = -d; p = -p; q = -q; }
                if (Math.Abs(p) > 8 * d || Math.Abs(q) > 8 * d) continue;
                fits[i] = true; det[i] = d; w1[i] = p; w2[i] = q;
            }
        }

        static long Most(long a, long b, long c) => Math.Max(Math.Abs(a), Math.Max(Math.Abs(b), Math.Abs(c)));

        /// <summary>For each corner, which way the triangle faces in which it appears first.</summary>
        void Facing(TownMesh m, int n)
        {
            int last = -1; sbyte fx = 0, fy = 0, fz = 0;
            for (int i = 0; i < n; i++)
            {
                if (own[i] != last)
                {
                    last = own[i];
                    int a = m.triangles[last], b = m.triangles[last + 1], c = m.triangles[last + 2];
                    long ux = m.x[b] - m.x[a], uy = m.y[b] - m.y[a], uz = m.z[b] - m.z[a], vx = m.x[c] - m.x[a], vy = m.y[c] - m.y[a], vz = m.z[c] - m.z[a];
                    fx = fy = fz = 0;
                    if (Most(ux, uy, uz) < 1 << 13 && Most(vx, vy, vz) < 1 << 13)
                    {
                        long nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                        double size = Math.Sqrt((double)(nx * nx + ny * ny + nz * nz));
                        if (size > 0) { fx = (sbyte)Math.Round(nx * 127.0 / size); fy = (sbyte)Math.Round(ny * 127.0 / size); fz = (sbyte)Math.Round(nz * 127.0 / size); }
                    }
                }
                facing[i * 3] = fx; facing[i * 3 + 1] = fy; facing[i * 3 + 2] = fz;
            }
        }

        // Lists of numbers, stored as differences to the one before, zigzagged, all lowest bytes first

        protected void Longs(int[] o, int n)
        {
            int v = 0, b = at + n, c = at + 2 * n;
            for (int i = 0; i < n; i++) { int z = buffer[at + i] | buffer[b + i] << 8 | buffer[c + i] << 16; v += (z >> 1) ^ -(z & 1); o[i] = v; }
            at += 3 * n;
        }

        protected void Shorts(ushort[] o, int n)
        {
            int v = 0, high = at + n;
            for (int i = 0; i < n; i++) { int z = buffer[at + i] | buffer[high + i] << 8; v += (z >> 1) ^ -(z & 1); o[i] = (ushort)v; }
            at += 2 * n;
        }

        protected void Bytes(byte[] o, int n)
        {
            int v = 0;
            for (int i = 0; i < n; i++) { int z = buffer[at + i]; v += (z >> 1) ^ -(z & 1); o[i] = (byte)v; }
            at += n;
        }
    }
}
