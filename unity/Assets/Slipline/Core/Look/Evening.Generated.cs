namespace Slipline.Core
{
    // Written by tools/build-sky/brightness.py from the calculated evening sky. Linear colours; x points east, y up, z north.
    public static class Evening
    {
        /// <summary>How high the sun stands, and in which direction (degrees; from north, clockwise).</summary>
        public const float Height = 15.0f, Azimuth = 248.0f;
        /// <summary>What a white wall that faces the sun gives off.</summary>
        public static readonly float[] Sunlight = { 2.6159f, 1.7952f, 0.9938f };
        /// <summary>What level ground under the open sky gets from it.</summary>
        public static readonly float[] Sky = { 0.4388f, 0.5087f, 0.6860f };
        /// <summary>The sky straight above.</summary>
        public static readonly float[] Zenith = { 0.1395f, 0.2136f, 0.3767f };
        /// <summary>The haze: its colour with the sun behind, and towards the sun (what is in between: Shaders/Haze.hlsl).</summary>
        public static readonly float[] HazeAway = { 0.4681f, 0.4654f, 0.4613f }, HazeTowards = { 0.7387f, 0.5841f, 0.3870f };
        /// <summary>Light on a car between houses from all around, as Unity's SphericalHarmonicsL2 holds it: red, green, blue.</summary>
        public static readonly float[] Around =
        {
            0.2776f, 0.1303f, -0.0457f, -0.0743f, -0.0594f, -0.0363f, -0.0008f, 0.0551f, 0.0396f,
            0.2883f, 0.1702f, -0.0354f, -0.0639f, -0.0537f, -0.0288f, -0.0031f, 0.0438f, 0.0258f,
            0.3467f, 0.2568f, -0.0197f, -0.0450f, -0.0417f, -0.0174f, -0.0071f, 0.0267f, 0.0020f
        };
    }
}
