// What stands beside the road, as the paint and the windows of the car mirror it. It was recorded beforehand in a scroll
// (tools/build-town/beside.py): the lap rolled out in rows; each column shows what is seen from a metre above the middle of the road,
// straight across it and all around: from the road below over the right side up to the sky, and down again on the left. A second
// picture says how far away that is.
#ifndef SLIPLINE_BESIDE_INCLUDED
#define SLIPLINE_BESIDE_INCLUDED

#include "Assets/Slipline/Shaders/Sky.hlsl"

// Set by RoadWorld.ShadeCar: where the car is in the world, and how far to the left of the middle of the road; the way the road goes
// there, how much it bends, and how much of the light map a metre to the left is.
float4 _TownStripAt, _TownStripWay;

// Metres along the road and to the left of its middle, for a place as far away from the car as d (east, north)
float2 CarPlace(float2 d)
{
    float2 way = _TownStripWay.xy;
    float along = dot(d, way), left = _TownStripAt.w + d.y * way.x - d.x * way.y - 0.5 * _TownStripWay.z * along * along;
    return float2(along / max(1.0 - _TownStripWay.z * left, 0.5), left);
}

TEXTURE2D(_Beside); // half as bright as in truth, already multiplied by alpha: how much is there at all, the rest is sky
SAMPLER(sampler_Beside);
TEXTURE2D(_BesideFar);
SAMPLER(sampler_BesideFar);
float4 _BesideAt;  // the row in which the car is, and how far along it; rows per metre; height of a row; 1 if there is a scroll
float4 _BesideWay; // how much the road climbs; the copy of the picture in which a texel is as large as all that rough things mirror; texels in the height of a row

#define BESIDE_UP 1.0      // m above the road: from here it was seen
#define BESIDE_WIDE 4096.0 // texels of a row
#define BESIDE_ENDS 32.0   // of them at both ends: there the lap already goes on
#define BESIDE_REACH 90.0  // m along the road: farther ahead it is not known how the road goes

// Follows a ray from a place on the car, the way "way", to what it meets beside the road.
// xy: where that is in the scroll; z: how far away it is; w: the copy of the picture that is fine enough for a pixel of the screen
float4 BesideMet(float3 positionWS, float3 way)
{
    float2 d = positionWS.xz - _TownStripAt.xz, road = _TownStripWay.xy;
    float up = positionWS.y - _TownStripAt.y - _BesideWay.x * dot(d, road) - BESIDE_UP;
    float2 aside = float2(way.z * road.x - way.x * road.y, way.y - _BesideWay.x * dot(way.xz, road)); // to the left, up
    float far = min(9.0 / max(length(aside), 0.01), aside.y < 0.0 ? (up + BESIDE_UP) / max(-aside.y, 0.001) : 900.0);
    float2 uv = 0.0, texel = 0.0;
    for (int i = 0; i < 3; i++)
    {
        float near = min(far, BESIDE_REACH);
        float2 place = CarPlace(d + way.xz * near), q = float2(place.y + aside.x * (far - near), up + aside.y * far); // as seen across the road
        float off = max(length(q), 0.01), rise = 0.25 + 0.25 * q.y / off, row = _BesideAt.x + place.x * _BesideAt.y, whole = floor(row);
        rise = q.x > 0.0 ? 1.0 - rise : rise;
        texel = float2(row * (BESIDE_WIDE - 2.0 * BESIDE_ENDS), rise * _BesideWay.z);
        uv = float2((BESIDE_ENDS + (row - whole) * (BESIDE_WIDE - 2.0 * BESIDE_ENDS)) / BESIDE_WIDE, (whole + rise) * _BesideAt.z);
        if (i < 2) far = clamp(far * exp2(SAMPLE_TEXTURE2D_LOD(_BesideFar, sampler_BesideFar, uv, 0.0).r * 7.0 - 0.32193) / off, 0.05, 900.0);
    }
    float2 right = ddx(texel), above = ddy(texel);
    return float4(uv, far, 0.5 * log2(max(max(dot(right, right), dot(above, above)), 1.0)));
}

// What a surface of that roughness mirrors there
half3 BesideSeen(float4 met, float3 way, float rough)
{
    float level = max(_BesideWay.y + 2.0 * log2(rough), 0.0);
    half4 c = SAMPLE_TEXTURE2D_LOD(_Beside, sampler_Beside, met.xy, min(max(level, met.w), 6.0));
    half3 seen = lerp(c.rgb * 2.0h, TownHaze(way.xz) * c.a, half(saturate((met.z - 150.0) / 470.0)));
    return seen + SkyMirrored(way, min(level + 4.35, 8.0)) * (1.0h - c.a);
}

#endif
