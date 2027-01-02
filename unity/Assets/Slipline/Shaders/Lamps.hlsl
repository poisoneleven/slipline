// The car's headlamps: how much of their light gets to a place.
//
// Two dipped beams, as they are in Europe: bright below an edge that lies a little under the height of the lamps, and rises to
// the right, where the pavement is. Above it there is hardly any light. The road, walls, hedges, trees and grass add this light to
// that of the evening; nothing casts shadows in it, as the camera looks from nearly the same side.
#ifndef SLIPLINE_LAMPS_INCLUDED
#define SLIPLINE_LAMPS_INCLUDED

// set by Headlamps.cs; all zero: switched off
float4 _LampAt;     // in the middle between both lamps
float4 _LampWay;    // where they shine to (one unit long); w: half the distance between them (m)
float4 _LampRight;  // to the right, along the line from one to the other (one unit long)
half4 _LampColour;  // and how bright

#define LAMP_REACH 75.0 // m

// n: which way the place faces. What faces up, like the road, gets its light at a slant, but far more of it than in truth: in the
// evening sun one would not see it at all.
half3 LampLight(float3 p, half3 n)
{
    float3 d = p - _LampAt.xyz;
    float far = dot(d, _LampWay.xyz);
    half3 light = 0.0h;
    UNITY_BRANCH if (far > 0.1 && far < LAMP_REACH)
    {
        half y = half(dot(d, cross(_LampWay.xyz, _LampRight.xyz)) / far);
        half2 x = half2((dot(d, _LampRight.xyz) + float2(_LampWay.w, -_LampWay.w)) / far); // seen from the left lamp, and from the right one
        half2 edge = 0.27h * clamp(x, 0.0h, 0.12h) - 0.012h;
        half2 below = smoothstep(edge + 0.010h, edge - 0.006h, y) * 0.96h + 0.04h;
        half2 wide = 1.0h / (1.0h + x * x * 7.0h);
        half reach = half(saturate((LAMP_REACH - far) / 40.0) / (1.0 + far * far / 700.0)), near = smoothstep(-0.36h, -0.09h, y);
        half facing = saturate(0.42h - 0.60h * half(dot(d, n) * rsqrt(dot(d, d))));
        light = _LampColour.rgb * (dot(below * wide * wide, 1.0h) * reach * near * facing);
    }
    return light;
}

#endif
