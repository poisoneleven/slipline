using System;

namespace Slipline.Core
{
    /// <summary>
    /// A car as it is drawn while driving: one mesh for all that is seen, one for the shadow, one for what the wet road
    /// mirrors, one for the see-through car of a recorded run, and where its parts turn.
    /// tools/build-car/drive.mjs makes the file from the car's model, and says how it is laid out.
    /// </summary>
    public sealed class DriveFile
    {
        /// <summary>0: body, 1-4: what steers with the wheels, 5-8: the wheels (front left, front right, rear left, rear right).</summary>
        public const int Parts = 9;
        /// <summary>Bytes of a corner: x, y, z, part and direction (signed 16-bit shares), place in the picture (unsigned).</summary>
        public const int CornerBytes = 16;
        public static readonly string[] Materials = { "Paint", "Parts", "TailLight", "Plate", "Tire", "Glass", "LampGlass" };

        public struct Piece { public int material, first, count; }

        public sealed class Shape
        {
            /// <summary>How many corners and corner numbers (16 bit), and where in the file they start.</summary>
            public int corners, indices, cornersAt, indicesAt;
            public Piece[] pieces;
        }

        public readonly byte[] bytes;
        /// <summary>Check sum of the model the file was made from (<see cref="Sum"/>).</summary>
        public readonly uint model;
        /// <summary>What a coordinate of 1 stands for (m).</summary>
        public readonly float metres;
        /// <summary>The middle of the wheels: x to the right, y up, z ahead; four times.</summary>
        public readonly float[] wheels = new float[12];
        public readonly Shape seen, shadow, mirrored, ghost;

        public DriveFile(byte[] bytes)
        {
            this.bytes = bytes;
            if (bytes.Length < 64 || bytes[0] != 'C' || bytes[1] != 'A' || bytes[2] != 'R' || bytes[3] != '3') throw new FormatException("not a car to drive");
            model = BitConverter.ToUInt32(bytes, 4);
            metres = BitConverter.ToSingle(bytes, 8);
            for (int i = 0; i < 12; i++) wheels[i] = BitConverter.ToSingle(bytes, 12 + i * 4);
            int at = 60;
            seen = Read(ref at);
            shadow = Read(ref at);
            mirrored = Read(ref at);
            ghost = Read(ref at);
            if (at != bytes.Length) throw new FormatException($"{bytes.Length - at} bytes too many");
        }

        Shape Read(ref int at)
        {
            var s = new Shape { corners = Int(ref at), indices = Int(ref at), pieces = new Piece[Int(ref at)] };
            for (int i = 0; i < s.pieces.Length; i++) s.pieces[i] = new Piece { material = Int(ref at), first = Int(ref at), count = Int(ref at) };
            s.cornersAt = at; at += s.corners * CornerBytes;
            s.indicesAt = at; at += (s.indices + 1) / 2 * 4;
            if (at > bytes.Length) throw new FormatException("the file is cut off");
            return s;
        }

        int Int(ref int at) { at += 4; return BitConverter.ToInt32(bytes, at - 4); }

        /// <summary>Check sum of a file (FNV-1a).</summary>
        public static uint Sum(byte[] file)
        {
            uint h = 2166136261;
            foreach (byte b in file) h = unchecked((h ^ b) * 16777619);
            return h;
        }
    }
}
