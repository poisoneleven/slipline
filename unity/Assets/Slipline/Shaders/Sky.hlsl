// The evening sky, worked out beforehand (tools/build-sky): the air, which shines, the clouds in front of it, and the sun.
#ifndef SLIPLINE_SKY_INCLUDED
#define SLIPLINE_SKY_INCLUDED

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Assets/Slipline/Shaders/Haze.hlsl"
#include "Assets/Slipline/Shaders/Shine.hlsl"

// Set by SceneLook. The clouds: below from north over east to south, above the other half of the way round; colours already
// multiplied by alpha, which says how much a cloud hides. The horizon gets more rows than the sky above (pack.py).
TEXTURE2D(_SkyClouds);
SAMPLER(sampler_SkyClouds);
TEXTURE2D(_SkyAir); // from the sun's direction half way round: the other side is the same
SAMPLER(sampler_SkyAir);

#define SKY_WIDE 4096.0 // texels of a half
#define SKY_HIGH 1024.0 // the picture has three quarters of that, but Unity only compresses sides that are powers of two
#define SKY_ENDS 8.0    // of them at both ends: a piece of the other half

float SkyRow(float up) { float e = 1.0 - asin(saturate(up)) * 0.63661977; return 1.0 - e * e * e; }

// way: one unit long, x east, y up, z north; level: which of the smaller copies
half4 SkyClouds(float3 way, float row, float level)
{
    float round = atan2(way.x, way.z) * 0.15915494;
    round -= floor(round);
    float other = step(0.5, round), rim = 0.5 / SKY_HIGH * exp2(level);
    return SAMPLE_TEXTURE2D_LOD(_SkyClouds, sampler_SkyClouds, float2((SKY_ENDS + (round * 2.0 - other) * (SKY_WIDE - 2.0 * SKY_ENDS)) / SKY_WIDE, (other + clamp(row, rim, 1.0 - rim)) * 0.5), level);
}

half3 SkyAir(float3 way, float row)
{
    float side = acos(clamp(dot(way.xz, _HazeWay.xy) * rsqrt(max(dot(way.xz, way.xz), 1e-6)), -1.0, 1.0)) * 0.31830989;
    return SAMPLE_TEXTURE2D_LOD(_SkyAir, sampler_SkyAir, float2(side, row), 0.0).rgb;
}

// The sky as something mirrors it: the simple one, with the clouds.
half3 SkyMirrored(half3 way, float level)
{
    half4 c = SkyClouds(way, SkyRow(way.y), level);
    return TownHeaven(way) * (1.0h - c.a) + c.rgb;
}

struct SkyVaryings
{
    float4 positionCS : SV_POSITION;
    float3 way : TEXCOORD0;
};

SkyVaryings SkyVertex(float4 at : POSITION)
{
    SkyVaryings o;
    o.positionCS = TransformObjectToHClip(at.xyz);
    o.way = at.xyz;
    return o;
}

half4 SkyFragment(SkyVaryings i) : SV_Target
{
    float3 way = normalize(i.way), right = ddx(way), up = ddy(way);
    float row = SkyRow(way.y), off = 1.0 - dot(way, float3(_HazeWay.x * _HazeWay.w, _HazeWay.z, _HazeWay.y * _HazeWay.w));
    half4 clouds = SkyClouds(way, row, clamp(0.5 * log2(max(dot(right, right), dot(up, up))) + log2(SKY_WIDE / 3.14159), 0.0, 4.0));
    // around the sun the air shines, and the lens adds to that; the sun itself is twice as large as in truth, or it would be lost
    float near = 1.0 / (1.0 + off * 2500.0);
    half3 glow = half3(1.0, 0.85, 0.60) * half(0.35 * near * near + 0.12 / (1.0 + off * 130.0)), sun = half3(1.0, 0.88, 0.68) * half(6.0 * smoothstep(7.2e-5, 5.0e-5, off));
    half3 c = (SkyAir(way, row) + glow + sun) * (1.0h - clouds.a) + clouds.rgb + glow * (0.4h * clouds.a);
    return half4(Shine(c), 1.0h);
}

#endif
