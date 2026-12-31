using System;

namespace Slipline.Core
{
    /// <summary>
    /// Gas and brake from the thumb that steers. At its usual height the car has full gas, as always; pulled down a little it
    /// comes off the gas, further down it brakes, the harder the further. Moving back up gives gas again.
    ///
    /// The usual height is not the bar's: it is wherever the thumb rests, and it moves along when the thumb slowly wanders.
    /// A thumb also turns round its joint, so it goes up and down while it only steers, each hand in its own way. Two things
    /// keep that from being taken for a pull. The pedal learns the line along which this thumb steers (a slanted, bent one),
    /// and measures pulls from there. And going down while going mostly sideways is steering, not a pull.
    ///
    /// Heights and distances are shares of the screen's width (0.0137 = 1 mm on the owner's phone): x to the right, from the
    /// middle of the screen; y up, from its bottom edge.
    /// </summary>
    public sealed class ThumbPedal
    {
        /// <summary>This far below the usual height nothing happens yet; from there the gas fades out ...</summary>
        public float slack = 0.062f;
        /// <summary>... until here, a little further the brakes begin, and here they are full on.</summary>
        public float gasOff = 0.117f, brakeFrom = 0.137f, brakeFull = 0.275f;
        /// <summary>A thumb low on the screen has less way to go: its pull is shorter, so that it ends this far above the edge.</summary>
        public float edge = 0.045f;
        /// <summary>Brake over the way pulled: above 1, the first part is gentler.</summary>
        public float curve = 1.3f;
        /// <summary>How fast the usual height follows a thumb that rests higher, or a little lower (s).</summary>
        public float followUp = 0.4f, followDown = 2f;
        /// <summary>Down for each step sideways: up to the first it is steering, from the second a pull.</summary>
        public float steering = 0.45f, pulling = 0.75f;
        /// <summary>For so long steering can still turn out to have been the beginning of a pull (s).</summary>
        public float memory = 0.12f;
        /// <summary>The line along which the thumb steers is learnt from its last movements: over this way sideways (widths).</summary>
        public float learning = 6f;
        /// <summary>Without much to learn from, the line is level.</summary>
        public float doubt = 0.012f;

        /// <summary>0..1.</summary>
        public float Gas { get; private set; } = 1f;
        public float Brake { get; private set; }
        /// <summary>How far the thumb is pulled down, beyond the part where nothing happens (for drawing it).</summary>
        public float Pulled { get; private set; }
        /// <summary>The learnt line: its slant (height for each step to the right) and its bend.</summary>
        public float Slant { get; private set; }
        public float Bend { get; private set; }

        float rest, way = 1f;         // the usual height above the learnt line; how long a pull is, compared with the full one
        float lastX, lastH;           // where the thumb was; h: height above the learnt line
        float goX, goH;               // which way it has been going for the last moments
        float taken;                  // how far down it has gone of late that was taken for steering
        bool pull;
        double n, sx, sxx, sxxx, sxxxx, sy, sxy, sxxy; // sums over the last movements, for fitting the line

        /// <summary>The thumb lands on the screen: that is its usual height for now.</summary>
        public void Land(float x, float y)
        {
            lastX = x; rest = lastH = Above(x, y); goX = goH = taken = 0f; pull = false;
            n = sx = sxx = sxxx = sxxxx = sy = sxy = sxxy = 0.0; // the slant and the bend stay as they are until there is more to go by
            Gas = 1f; Brake = Pulled = 0f;
        }

        /// <summary>The thumb is off the screen: the car drives on by itself.</summary>
        public void Lift() { Gas = 1f; Brake = Pulled = 0f; }

        float Above(float x, float y) => y - Slant * x - Bend * x * x;

        public void Move(float dt, float x, float y)
        {
            if (dt <= 0f) return;
            float dx = x - lastX, h = Above(x, y), dh = h - lastH, keep = MathF.Exp(-dt / 0.05f);
            lastX = x; lastH = h;
            goX = goX * keep + dx; goH = goH * keep + dh;

            taken *= MathF.Exp(-dt / memory);
            if (!pull && dh < 0f && MathF.Abs(goX) > 0.004f)
            {
                float slope = MathF.Max(0f, -goH) / MathF.Abs(goX), arc = dh * Clamp01((pulling - slope) / (pulling - steering));
                rest += arc; taken -= arc;
            }
            float off = h - rest;
            if (off > 0f) rest += off * (1f - MathF.Exp(-dt / followUp));
            else if (off > -slack) rest += off * (1f - MathF.Exp(-dt / followDown));

            float down = rest - h;
            if (!pull) way = MathF.Max(0.35f, MathF.Min(1f, (y + down - edge - slack) / (brakeFull - slack)));
            if (!pull && down > slack) { pull = true; rest += taken; down += taken; taken = 0f; }
            else if (pull && down < slack * 0.8f) pull = false;
            Pulled = MathF.Max(0f, down - slack);
            float far = slack + Pulled / way;
            Gas = 1f - Clamp01((far - slack) / (gasOff - slack));
            Brake = MathF.Pow(Clamp01((far - brakeFrom) / (brakeFull - brakeFrom)), curve);
            if (!pull) Learn(MathF.Abs(dx), x, y);
        }

        /// <summary>Fits height = level + slant × x + bend × x² to where the thumb went, by least squares.</summary>
        void Learn(float way, float x, float y)
        {
            if (way < 1e-4f) return; // a thumb that rests teaches nothing
            double keep = Math.Exp(-way / learning), w = way, xx = x * x;
            n = n * keep + w; sx = sx * keep + w * x; sxx = sxx * keep + w * xx; sxxx = sxxx * keep + w * xx * x; sxxxx = sxxxx * keep + w * xx * xx;
            sy = sy * keep + w * y; sxy = sxy * keep + w * x * y; sxxy = sxxy * keep + w * xx * y;
            // about the averages; "doubt" holds slant and bend back towards what they were as long as there is little to go by
            double mx = sx / n, mq = sxx / n, my = sy / n, d = doubt;
            double a = sxx - n * mx * mx + d, b = sxxx - n * mx * mq, c = sxxxx - n * mq * mq + d * 0.03;
            double p = sxy - n * mx * my + d * Slant, q = sxxy - n * mq * my + d * 0.03 * Bend, det = a * c - b * b;
            if (det < 1e-12) return;
            float slant = Clamp((float)((p * c - q * b) / det), 0.8f), bend = Clamp((float)((q * a - p * b) / det), 2.5f);
            // the new line goes through the thumb's place at the same height above it: nothing jumps
            float before = Above(x, y); Slant = slant; Bend = bend; float shift = Above(x, y) - before;
            rest += shift; lastH += shift;
        }

        static float Clamp(float v, float most) => v < -most ? -most : v > most ? most : v;
        static float Clamp01(float v) => v < 0f ? 0f : v > 1f ? 1f : v;
    }
}
