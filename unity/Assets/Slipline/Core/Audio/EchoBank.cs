using System;

namespace Slipline.Core
{
    /// <summary>
    /// How one short clap sounds when it comes back from a house front, a street, the woods or the underside of a bridge. The player
    /// answers the car's sound with these (convolution), as loud as <see cref="Surroundings"/> says. Made in code at the rate the player
    /// works with. Each keeps the loudness of what goes in, in the tones it lets through.
    /// </summary>
    public static class EchoBank
    {
        /// <summary>All answers, for the left and the right ear each: a front, a street, the woods, under a bridge.</summary>
        public static float[][] All(int rate) => new[]
        {
            Front(rate, 0.71f, 1.63f, 2.97f), Front(rate, 0.83f, 1.41f, 3.31f), Street(rate, 21), Street(rate, 22), Woods(rate, 31), Woods(rate, 32), Under(rate, 41), Under(rate, 42),
        };

        /// <summary>
        /// A house front: a hard slap, made rough by windows, doors and balconies a little nearer or farther away. Many small copies
        /// at uneven times, because one clean copy so soon after the car itself would make it sound as if through a pipe. They come from
        /// three all-passes (delays in ms), which let every tone through equally loud.
        /// </summary>
        static float[] Front(int rate, params float[] delays)
        {
            const float g = 0.6f;
            var a = new float[(int)(rate * 0.032f)];
            a[0] = 1f;
            foreach (float ms in delays)
            {
                int d = (int)(rate * ms * 0.001f);
                var b = new float[a.Length];
                for (int i = 0; i < a.Length; i++) b[i] = -g * a[i] + (i >= d ? a[i - d] + g * b[i - d] : 0f);
                a = b;
            }
            for (int i = 0, n = a.Length / 4; i < n; i++) a[a.Length - 1 - i] *= i / (float)n;
            return Dull(a, rate, 8000f, 8000f);
        }

        /// <summary>What goes on between two rows of houses after the first echoes: a rumble that dies within about a second, the bright tones first.</summary>
        static float[] Street(int rate, int seed) => Dull(Even(Hiss(rate, seed, 1.3f, 1.3f, 0.004f)), rate, 6500f, 1200f);

        /// <summary>The woods: no echo, but a soft breath from everywhere, without bright tones, that comes up and dies slowly.</summary>
        static float[] Woods(int rate, int seed) => Dull(Dull(Even(Hiss(rate, seed, 1.5f, 1.35f, 0.035f)), rate, 3000f, 900f), rate, 3500f, 1500f);

        /// <summary>Under a bridge: the sound runs up and down between road and deck, 5 m apart, so it booms.</summary>
        static float[] Under(int rate, int seed)
        {
            var a = new float[(int)(rate * 0.55f)];
            var rng = new Rng(seed);
            float step = 0.0295f + 0.002f * rng.Next(), loud = 1f; // s there and back
            for (float t = 0.008f; t < 0.5f; t += step * 0.5f, loud *= 0.84f)
                for (int k = 0; k < 24; k++)
                {
                    int i = (int)((t + 0.005f * rng.Next() * rng.Next() * (1f + 6f * t)) * rate);
                    if (i < a.Length) a[i] += (k == 0 ? 1.2f : (rng.Next() * 2f - 1f) * 0.45f) * loud;
                }
            return Dull(Even(a), rate, 4200f, 700f);
        }

        /// <summary>Noise that swells within "rise" seconds and then dies, by 60 dB within "fall" seconds.</summary>
        static float[] Hiss(int rate, int seed, float seconds, float fall, float rise)
        {
            var a = new float[(int)(rate * seconds)];
            var rng = new Rng(seed);
            for (int i = 0; i < a.Length; i++)
            {
                float t = i / (float)rate, end = MathF.Min(1f, (a.Length - i) / (0.1f * rate));
                a[i] = (rng.Next() * 2f - 1f) * (1f - MathF.Exp(-t / rise)) * MathF.Exp(-6.9f * t / fall) * end;
            }
            return a;
        }

        /// <summary>Takes the tones above a limit away, which sinks from the beginning to the end (Hz). Deep tones stay as loud as they are.</summary>
        static float[] Dull(float[] a, int rate, float first, float last)
        {
            float y = 0f, k = 0f;
            for (int i = 0; i < a.Length; i++)
            {
                if (i % 32 == 0) k = 1f - MathF.Exp(-2f * MathF.PI * first * MathF.Pow(last / first, i / (float)a.Length) / rate);
                y += (a[i] - y) * k;
                a[i] = y;
            }
            return a;
        }

        /// <summary>Makes what comes out as loud as what goes in.</summary>
        static float[] Even(float[] a)
        {
            double e = 1e-12;
            foreach (float v in a) e += v * v;
            float g = (float)(1 / Math.Sqrt(e));
            for (int i = 0; i < a.Length; i++) a[i] *= g;
            return a;
        }
    }
}
