using System;

namespace Slipline.Core
{
    /// <summary>
    /// How each place along a lap answers the sound of the player's car, and where its road is wet: worked out beforehand from the
    /// map's own walls, bridges and trees by tools/build-sound/around.py, which follows the sound on its way between them.
    /// </summary>
    public sealed class Surroundings
    {
        public const int Version = 1;
        /// <summary>Echoes from walls are kept apart by how long they take, in so many parts.</summary>
        public const int Times = 5;
        /// <summary>
        /// Where each part of the answer is in the list that <see cref="At"/> fills: walls on the left and on the right, each in the order
        /// of <see cref="later"/>; what goes on sounding in a street; the woods on both sides; and the boom under a bridge.
        /// </summary>
        public const int Left = 0, Right = Times, Street = 2 * Times, Woods = Street + 1, Under = Woods + 2, Parts = Under + 1;

        /// <summary>
        /// How much louder than worked out each part is played. The file's ear is 4 m behind the exhaust. The camera's is 7 m away, where the
        /// car itself is fainter by a factor of 1.7 and its echo is not. What goes on in a street and in the woods is helped a little more,
        /// or the engine would drown it.
        /// </summary>
        const float Walls = 1.7f, Tail = 2.3f, Trees = 4f, Bridge = 0.6f;
        /// <summary>The eaves of houses are overhead, too, as a share of the sky, but only what covers more than that and up to so much is a bridge.</summary>
        const float Eaves = 0.2f, Deck = 0.55f;

        /// <summary>Metres per lap.</summary>
        public readonly int length;
        /// <summary>How much later than the car itself (s) the echoes of walls are heard.</summary>
        public readonly float[] later = new float[Times];

        const int Head = 36 + 4 * Times + 4, Row = 2 * (2 * Times) + 2 + 2 + 1;
        readonly int places, lanes;
        readonly float aside, lane; // m
        readonly byte[] data;       // each column of the table for all places, then the water in each lane for all metres
        readonly float[] loud = new float[256];

        Surroundings(byte[] f)
        {
            if (f.Length < Head || f[0] != 'A' || f[1] != 'R' || f[2] != 'N' || f[3] != 'D') throw new FormatException("not a file of surroundings");
            if (BitConverter.ToInt32(f, 4) != Version) throw new FormatException("surroundings of version " + BitConverter.ToInt32(f, 4) + ", expected " + Version);
            length = BitConverter.ToInt32(f, 8); places = BitConverter.ToInt32(f, 12); lanes = BitConverter.ToInt32(f, 20);
            aside = BitConverter.ToSingle(f, 24); lane = BitConverter.ToSingle(f, 28);
            float floor = BitConverter.ToSingle(f, 32); // dB
            for (int k = 0; k < Times; k++) later[k] = BitConverter.ToSingle(f, 36 + 4 * k);
            int size = BitConverter.ToInt32(f, Head - 4);
            if (BitConverter.ToInt32(f, 16) != Row || size != places * Row + length * lanes) throw new FormatException("surroundings of another shape");
            data = new byte[size];
            if (new Inflate().Unpack(f, Head, f.Length - Head, data) != size) throw new FormatException("surroundings cut short");
            for (int i = 1; i < 256; i++) loud[i] = MathF.Pow(10f, floor * (1f - (i - 1) / 254f) / 20f);
        }

        public static Surroundings Read(byte[] file) => new Surroundings(file);

        /// <summary>What comes back of the car, each part compared with the car's own sound (1: as loud).</summary>
        /// <param name="metre">Where on the lap the car is (m).</param>
        /// <param name="left">How far to the left of the middle of the road (m).</param>
        public void At(float metre, float left, float[] parts)
        {
            float f = metre / length * places;
            int i = (int)MathF.Floor(f); float t = f - i;
            i = (i % places + places) % places;
            int j = (i + 1) % places;
            float right = 0.5f - 0.5f * MathF.Max(-1f, MathF.Min(1f, left / aside)); // 0: in the lane on the left, 1: on the right
            float Loud(int column) => loud[data[column * places + i]] * (1f - t) + loud[data[column * places + j]] * t;
            float Lanes(int one, int other) => Loud(one) * (1f - right) + Loud(other) * right;
            for (int k = 0; k < 2 * Times; k++) parts[k] = Lanes(k, 2 * Times + k) * Walls;
            parts[Street] = Lanes(4 * Times, 4 * Times + 1) * Tail;
            parts[Woods] = Loud(4 * Times + 2) * Trees;
            parts[Woods + 1] = Loud(4 * Times + 3) * Trees;
            int over = (4 * Times + 4) * places;
            float covered = (data[over + i] * (1f - t) + data[over + j] * t) / 255f;
            parts[Under] = MathF.Max(0f, MathF.Min(1f, (covered - Eaves) / (Deck - Eaves))) * Bridge;
        }

        /// <summary>Gives the left and the right ear theirs: who drives the lap the other way round has the left side on the right.</summary>
        /// <param name="along">1: the way the lap goes, 0: across the road, -1: against it.</param>
        public static void Face(float[] parts, float along)
        {
            float swap = MathF.Max(0f, MathF.Min(1f, 0.5f - along));
            if (swap <= 0f) return;
            for (int k = 0; k <= Times; k++)
            {
                int a = k < Times ? Left + k : Woods, b = k < Times ? Right + k : Woods + 1;
                (parts[a], parts[b]) = (parts[a] + (parts[b] - parts[a]) * swap, parts[b] + (parts[a] - parts[b]) * swap);
            }
        }

        /// <summary>How wet the road is under the wheels of a car.</summary>
        public float UnderWheels(float metre, float left) => 0.5f * (Wet(metre, left - 0.75f) + Wet(metre, left + 0.75f));

        /// <summary>How wet the road is in one place: 0 dry, 0.5 a closed film of water, 1 a puddle.</summary>
        public float Wet(float metre, float left)
        {
            float f = metre - 0.5f, g = MathF.Max(0f, MathF.Min(lanes - 1.001f, left / lane + lanes * 0.5f - 0.5f));
            int i = (int)MathF.Floor(f), k = (int)g; float t = f - i, u = g - k;
            i = (i % length + length) % length;
            int j = (i + 1) % length, from = Row * places + k * length, next = from + length;
            return ((data[from + i] * (1f - t) + data[from + j] * t) * (1f - u) + (data[next + i] * (1f - t) + data[next + j] * t) * u) / 255f;
        }
    }
}
