// Light in the air (volumetric light). Where the sun gets between houses and trees, the air shines a little, most of all towards
// the sun; behind walls, roofs and leaves it doesn't. That makes beams.
//
// For each frame SunAir.cs draws a small picture (Air.shader). It holds how much light the air sends to the eye on the way to
// certain distances, for a coarse grid of places on the screen. Every surface looks up what lies in front of it: AirLight.
// Where the air lies in the shade was worked out beforehand (tools/build-town/air.py).
#ifndef SLIPLINE_AIR_INCLUDED
#define SLIPLINE_AIR_INCLUDED

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

// The picture: AIR_X times AIR_Y tiles, each the whole screen. The four channels of a tile are four distances, and each tile
// begins with the last distance of the one before: so one look is enough for any distance.
#define AIR_X 3.0
#define AIR_Y 2.0
#define AIR_FIRST 5.0  // the first distance (m)
#define AIR_STEP 5.0   // from one to the next (m)

TEXTURE2D(_Air);
SAMPLER(sampler_Air);
// set by SunAir.cs
float4 _AirEye;    // the camera this picture was made for (other cameras can't use it)
half4 _AirColour;  // colour of the light in the air; alpha: how much of it shows before the sky
float4 _AirInset;  // xy: half a texel of a tile

// The light from the air between the eye and a place.
half3 AirLight(float4 pixel, float distance)
{
    half3 light = 0.0h;
    UNITY_BRANCH if (all(abs(_AirEye.xyz - _WorldSpaceCameraPos) < 0.05))
    {
        float s = clamp((distance - AIR_FIRST) / AIR_STEP, 0.0, AIR_X * AIR_Y * 3.0), tile = min(floor(s / 3.0), AIR_X * AIR_Y - 1.0), row = floor(tile / AIR_X);
        half4 share = saturate(1.0h - abs(half(s - tile * 3.0) - half4(0.0, 1.0, 2.0, 3.0)));
        float2 at = clamp(GetNormalizedScreenSpaceUV(pixel), _AirInset.xy, 1.0 - _AirInset.xy);
        light = _AirColour.rgb * dot(SAMPLE_TEXTURE2D_LOD(_Air, sampler_Air, (at + float2(tile - row * AIR_X, row)) / float2(AIR_X, AIR_Y), 0.0), share);
    }
    return light;
}

#endif
