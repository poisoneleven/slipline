using UnityEngine;

namespace Slipline
{
    /// <summary>
    /// The headlamps of the player's car: tells everything beside the road where the two lamps are and where they shine to
    /// (Shaders/Lamps.hlsl). They sit in the body: their light sinks with the nose when the car brakes, rises when it pulls away,
    /// and swings to the side in a drift.
    /// </summary>
    public static class Headlamps
    {
        // Far more than real ones have beside the evening sun, where one would hardly see them.
        const float Brightness = 3f;

        static readonly int At = Shader.PropertyToID("_LampAt"), Way = Shader.PropertyToID("_LampWay"),
            Side = Shader.PropertyToID("_LampRight"), Colour = Shader.PropertyToID("_LampColour");

        /// <param name="at">Where the car is: the ground below its centre of mass.</param>
        /// <param name="turn">How its body is turned, its lean included.</param>
        public static void Shine(CarEntry car, Vector3 at, Quaternion turn)
        {
            if (car == null || car.headlamp == Vector3.zero) { Shader.SetGlobalVector(Colour, Vector4.zero); return; }
            Vector3 ahead = turn * Vector3.forward, light = (Vector4)car.headlight.linear * Brightness;
            Shader.SetGlobalVector(At, at + turn * new Vector3(0f, car.headlamp.y, car.headlamp.z));
            Shader.SetGlobalVector(Way, new Vector4(ahead.x, ahead.y, ahead.z, car.headlamp.x));
            Shader.SetGlobalVector(Side, turn * Vector3.right);
            Shader.SetGlobalVector(Colour, light);
        }
    }
}
