// The haze, which glows towards the sun, and the sky as windows, puddles and paint mirror it.
// The evening sky itself: Sky.hlsl. All its light was worked out beforehand (tools/build-sky).
#ifndef SLIPLINE_HAZE_INCLUDED
#define SLIPLINE_HAZE_INCLUDED

// set by SceneLook for the whole scene (linear colours)
half4 _HazeAway;   // colour of the haze with the sun behind
half4 _HazeSun;    // and towards the sun
float4 _HazeWay;   // xy: the way to the sun, seen from above; z, w: sine and cosine of its height
half4 _TownSky;    // light from above
half4 _TownZenith; // colour of the sky straight above

#define SUN_LEAK 0.05h // this share of the sunlight gets into the shade as well (Sun.shadowStrength in SceneLook.cs)

// How much sun there is where a light map says "lit". The maps are a little soft, or the shadows of thin things would look like
// strings of beads (tools/build-town/light.py). Here their edges get sharp again.
half LightMapSun(half lit) { return saturate(lit * 2.0h - 0.5h); }

// way: from the eye to the place, or from there on (as seen from above; any length)
half3 TownHaze(float2 way)
{
    half x = half(dot(way, _HazeWay.xy) * rsqrt(max(dot(way, way), 1e-4))) * 0.5h + 0.5h, x2 = x * x;
    return lerp(_HazeAway.rgb, _HazeSun.rgb, x2 * x2 * x2);
}

// The sky without its clouds, in the direction "way" (one unit long)
half3 TownHeaven(half3 way) { return lerp(TownHaze(way.xz), _TownZenith.rgb, pow(max(way.y, 0.001h), 0.55h)); }

#endif
