using System;

namespace Slipline.Core
{
    /// <summary>The menus' button clicks, generated in code.</summary>
    public static partial class SynthBank
    {
        /// <summary>Menu button click: a short soft tick (kind 0), a confirm (1, two quick notes up) or back (2, one lower note).</summary>
        public static float[] UiClick(int kind)
        {
            int n = (int)(Rate * (kind == 1 ? 0.22f : 0.08f));
            var buf = new float[n];
            var rng = new Rng(31 + kind);
            float[] notes = kind == 1 ? new[] { 1046.5f, 1568f } : kind == 2 ? new[] { 698.5f } : new[] { 1318.5f };
            for (int i = 0; i < n; i++)
            {
                float t = i / (float)Rate;
                float v = 0f;
                for (int k = 0; k < notes.Length; k++)
                {
                    float tk = t - k * 0.06f;
                    if (tk < 0f) continue;
                    v += MathF.Sin(2f * MathF.PI * notes[k] * tk) * MathF.Exp(-tk / 0.035f) * MathF.Min(1f, tk / 0.002f);
                }
                v += (rng.Next() * 2f - 1f) * MathF.Exp(-t / 0.003f) * 0.4f; // the "tick" of the press
                buf[i] = v;
            }
            FadeTail(buf, 0.01f);
            Normalize(buf, 0.5f);
            return buf;
        }
    }
}
