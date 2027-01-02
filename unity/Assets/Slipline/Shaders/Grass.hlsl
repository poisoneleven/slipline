// Grass without a mesh of its own: a tuft of 64 blades is drawn many times over, and everything about a blade is worked out here
// from the number of the tuft and the number of the blade (Runtime/Town/Grass.cs, tools/build-town/grass.py).
//
// All light is worked out at the corners; only the car's shadow is looked up per pixel, and only next to the car.
#ifndef SLIPLINE_GRASS_INCLUDED
#define SLIPLINE_GRASS_INCLUDED

#include "Assets/Slipline/Shaders/Town.hlsl"

#define GRASS_REACH 46.0  // m; these five as in GrassFile.cs
#define GRASS_FULL 500.0
#define GRASS_CLOSE 12.0
#define GRASS_FALL 1.8
#define GRASS_MOST 1024.0

TEXTURE2D(_Lawns);          // eight texels for each square of lawn
float4 _GrassLow;           // the corner of the town from which their places are counted
float4 _GrassSee;           // x: how dense the grass is
float4 _GrassList[128];     // for each tuft: number of its square times 16, plus number of the tuft on it

struct GrassVaryings
{
    float4 positionCS : SV_POSITION;
    half4 around : TEXCOORD0; // light from the sky and from around, sent back; distance (m)
    half3 sun : TEXCOORD1;    // sunlight sent back
    float3 positionWS : TEXCOORD2;
};

float4 GrassTexel(int square, int k)
{
    int i = square * 8 + k;
    return round(LOAD_TEXTURE2D_LOD(_Lawns, int2(i & 1023, i >> 10), 0) * 255.0);
}

// Three numbers between 0 and 1 that look like chance (Dave Hoskins, "hash without sine")
float3 GrassChance(float3 p)
{
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.xxy + p.yxx) * p.zyx);
}

GrassVaryings GrassVertex(float3 corner : POSITION, uint tuft : SV_InstanceID)
{
    GrassVaryings o = (GrassVaryings)0;
    int entry = int(_GrassList[tuft >> 2][tuft & 3] + 0.5), square = entry >> 4;
    float k = float(entry & 15) * 64.0 + corner.x;
    float4 a = GrassTexel(square, 0), b = GrassTexel(square, 1), c = GrassTexel(square, 2);
    float size = c.a;
    float2 at = float2(a.x + a.y * 256.0, a.z + a.w * 256.0); // from the low corner: east, north
    float3 h = GrassChance(float3(at, k)), g = GrassChance(float3(at.y + 7.0, at.x + 3.0, k + 11.0)), i = GrassChance(float3(at, 5.0));

    // spread evenly over the square, whatever their number
    float2 u = frac(k * float2(0.7548776662, 0.5698402910) + i.xy + (h.xy - 0.5) * 0.06);
    int2 part = min(int2(u * 8.0), 7);
    int bit = 1 << part.x;
    int lawn = int(GrassTexel(square, 4 + (part.y >> 2))[part.y & 3]) & bit;
    float3 foot = _GrassLow.xyz + float3(at.x + u.x * size, (b.x + b.y * 256.0) * 0.01 + dot(u - 0.5, b.zw - 128.0) * (size * 0.01), at.y + u.y * size);

    float3 e = foot - _WorldSpaceCameraPos;
    float d = length(e);
    float want = min(GRASS_FULL * _GrassSee.x * size * size * min(1.0, pow(GRASS_CLOSE / max(d, 0.1), GRASS_FALL)), GRASS_MOST) * saturate((GRASS_REACH - d) / 9.0);
    float grown = saturate((want - k) / (want * 0.25 + 4.0));
    if (lawn == 0 || grown <= 0.0)
    {
        o.positionCS = float4(0, 0, 0, 1); // no blade here: all corners in one spot
        return o;
    }
    float lit = (int(GrassTexel(square, 6 + (part.y >> 2))[part.y & 3]) & bit) != 0 ? 1.0 : 0.0;

    // higher and lower patches, and lusher and drier ones
    float x = foot.x, y = foot.z;
    float lump = 0.5 + 0.5 * sin(x * 1.9 + 1.7 * sin(y * 1.3)) * sin(y * 2.3 + 1.9 * sin(x * 1.1));
    float field = 0.5 + 0.5 * sin(x * 0.21 + 2.0 * sin(y * 0.13)) * sin(y * 0.17 + 2.0 * sin(x * 0.19));
    float4 fed = GrassTexel(square, 3); // light from around; how tall the grass grows here, 128 = as in a garden
    float tall = (0.075 + 0.075 * lump + 0.05 * field) * (0.55 + 0.7 * h.z) * (fed.a / 128.0) * grown;
    float pixel = d * 2.0 / (abs(UNITY_MATRIX_P._m11) * _ScreenParams.y);
    float wide = max(0.012, pixel * 1.15) * (0.75 + 0.5 * g.x); // never thinner than a pixel, or it would flicker

    float2 way = e.xz / max(length(e.xz), 0.01);
    float sn, cs;
    sincos((g.y - 0.5) * 1.6, sn, cs);
    float3 side = float3(way.y * cs + way.x * sn, 0.0, -way.x * cs + way.y * sn); // more or less across the line of sight
    sincos(g.z * 6.2832, sn, cs);
    float3 rise = float3(cs * tall * (0.15 + 0.6 * h.x), tall, sn * tall * (0.15 + 0.6 * h.x));
    float2 gust = sin(_Time.y * float2(1.3, 1.1) + float2(x, y) * 0.23 + float2(y, x) * 0.11) + 0.5 * sin(_Time.y * float2(5.1, 4.3) + float2(y, x) * 1.7);
    rise.xz += gust * (tall * 0.16);

    float3 n = cross(side, rise);
    n = normalize(n * (n.y < 0.0 ? -1.0 : 1.0));
    n = normalize(n * 0.55 + float3(0.0, 0.8, 0.0)); // a lawn is lit much like the ground it stands on

    float3 light = _MainLightPosition.xyz, sun = _MainLightColor.rgb * (SUN_LEAK + (1.0 - SUN_LEAK) * lit);
    float glow = saturate(dot(e / d, light));
    float gain = saturate(dot(n, light)) * 0.95 + 0.6 * glow * glow * glow + 0.05; // some light shines through
    float3 around = TownAround(half3(fed.rgb / 255.0));

    float3 p, colour;
    bool flower = frac(h.y * 97.0) < 0.022 * saturate(field * 3.0 - 1.4) && tall > 0.05;
    if (flower) // daisies and dandelions
    {
        float w = max(0.030, pixel * 1.7);
        p = foot + rise + side * (corner.y * 0.5 * w) + UNITY_MATRIX_V[1].xyz * (corner.z * 0.8 * w);
        colour = (g.x < 0.5 ? float3(0.80, 0.80, 0.78) : float3(0.80, 0.56, 0.03)) * 1.05;
        gain = 0.8;
    }
    else
    {
        p = foot + side * (corner.y * 0.5 * wide) + rise * corner.z;
        colour = TownLinear(half3(c.rgb / 255.0)) * TOWN_LAWN * 0.401 * lerp(0.42, 1.25, corner.z)
               * float3(0.75 + 0.75 * h.y + 0.25 * field, 0.85 + 0.45 * h.y, 0.7 + 0.6 * h.y);
    }
    o.positionWS = p;
    o.positionCS = TransformWorldToHClip(p);
    o.sun = half3(colour * sun * gain);
    o.around = half4(colour * (around * 0.95 + LampLight(p, half3(n))), d);
    return o;
}

half4 GrassFragment(GrassVaryings i) : SV_Target
{
    half3 sun = i.sun;
#if defined(MAIN_LIGHT_CALCULATE_SHADOWS)
    float2 d = i.positionWS.xz - _TownCar.xz;
    UNITY_BRANCH if (dot(d, d) < TOWN_CAR_SHADOW * TOWN_CAR_SHADOW) sun *= MainLightRealtimeShadow(TransformWorldToShadowCoord(i.positionWS));
#endif
    return half4(TownFog(i.around.rgb + sun, i.around.a, i.positionCS, _HazeAway.rgb), 1.0h);
}
#endif
