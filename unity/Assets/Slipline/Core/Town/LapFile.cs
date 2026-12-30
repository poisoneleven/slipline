using System;

namespace Slipline.Core
{
    /// <summary>
    /// What is known of every closed road that can be driven lap after lap: its course metre by metre, the heights along and
    /// across it, and how it lies, rolled out, in the picture that says how much of the sun reaches it.
    /// </summary>
    public abstract class LapFile : PackedFile
    {
        /// <summary>Metres per lap.</summary>
        public int length;
        /// <summary>One lap of road, one sample per metre.</summary>
        public TrackSample[] lap;
        public float[] height;
        /// <summary>Heights across the road (cm above its middle), <see cref="across"/> of them per metre of road, right to left.</summary>
        public short[] profile;
        public int across;
        public float acrossStep;

        /// <summary>Size of the light map (texels). Its first rows hold the road, rolled out.</summary>
        public int lightWidth, lightHeight;
        protected float margin, alongTexels, innerTexels, outerTexels;
        public float inner;
        protected float[] rows;
        /// <summary>The brightest light from around that can be stored.</summary>
        public float range;

        protected LapFile(byte[] file) : base(file) { }

        /// <summary>As much room as this means that nothing stands there: the road just ends (m).</summary>
        const float OpenRoom = 5.95f;

        protected static void Set(ref TrackSample s, ref float height, string name, float v)
        {
            switch (name)
            {
                case "x": s.x = v; break;
                case "y": s.y = v; break;
                case "z": height = v; break;
                case "heading": s.heading = v; break;
                case "k": s.k = v; break;
                case "half": s.half = v; break;
                case "hardL": s.hardLeft = v; break;
                case "hardR": s.hardRight = v; break;
                case "roomL": s.roomLeft = v; s.openLeft = v >= OpenRoom; break;
                case "roomR": s.roomRight = v; s.openRight = v >= OpenRoom; break;
                case "tallL": s.sightLeft = v; break;
                case "tallR": s.sightRight = v; break;
                default: throw new FormatException("unknown array " + name);
            }
        }

        /// <summary>
        /// Where a place on the road lies in the light map (0..1), and how far one metre along the road goes there.
        /// </summary>
        /// <param name="metre">Metre of the lap.</param>
        /// <param name="left">Metres to the left of the middle of the road.</param>
        public void InLight(float metre, float left, out float u, out float v, out float perMetre)
        {
            InRow(Math.Max(0, Math.Min(rows.Length - 1, (int)(metre * rows.Length / length))), metre, left, out double x, out double y);
            u = (float)x; v = (float)y;
            perMetre = alongTexels / lightWidth;
        }
        /// <summary>How far one metre to the left goes in the light map, up to <see cref="inner"/> metres from the middle.</summary>
        public float PerMetreAcross => innerTexels / lightHeight;

        protected void InRow(int row, double metre, double left, out double u, out double v)
        {
            double near = Math.Max(-inner, Math.Min(inner, left));
            u = (margin + (metre - (double)row * length / rows.Length) * alongTexels) / lightWidth;
            v = (rows[row] + near * innerTexels + (left - near) * outerTexels) / lightHeight;
        }
    }
}
