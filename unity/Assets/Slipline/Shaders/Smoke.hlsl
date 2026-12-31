// Tyre smoke (TyreEffects.cs): pictures of real, simulated clouds of smoke (tools/build-smoke), each as it looks when the light
// comes from the right, from above, and on average from all sides. From these the shader puts together what the game's sun and
// sky make of it, wherever the sun is and however the picture is turned.
//  - Where smoke is thick it is white, where it is thin it scatters more of the blue light than of the red: so its edges and
//    old smoke are bluish, as in photos.
//  - The shade of houses and trees falls on it (CarShade); the smoke itself is darker near the ground, where less sky is seen.
//  - It ends softly where it touches the ground and the car, and it casts a soft shadow on the road.
#ifndef SLIPLINE_SMOKE_INCLUDED
#define SLIPLINE_SMOKE_INCLUDED

#include "Assets/Slipline/Shaders/Car.hlsl"

// What the workshop prints when it makes the sheet: how bright 1 stands for; and how to get the light from the left out of that
// from the right and the average, and the light from below out of that from above and the average.
#define SMOKE_LIGHT 0.832h
#define SMOKE_LEFT half3(0.051, -0.768, 1.713)
#define SMOKE_UNDER half3(-0.060, -0.905, 1.972)
#define SMOKE_SUN 0.60h // how white smoke gets in the sun
#define SMOKE_SKY 0.92h // and in the light of the sky

TEXTURE2D(_Puffs);
SAMPLER(sampler_Puffs);
float4 _SmokeCar;     // where the car is (its middle, on the ground); w: 1 / over how many metres smoke ends at it
float4 _SmokeCarWay;  // xy: the way its nose points (x, z); z, w: half its length and width

struct SmokeAttributes
{
    float3 at : POSITION;
    float4 uv : TEXCOORD0;   // place in the sheet for the moment before and the one after
    float4 state : TEXCOORD1; // how much of the moment after, how thick, height above the ground, radius
    float3 sun : TEXCOORD2;  // the sun, as the picture sees it: from the right, from above, from the viewer's side
    half4 color : COLOR;
};

struct SmokeVaryings
{
    float4 positionCS : SV_POSITION;
    float4 uv : TEXCOORD0;
    float4 state : TEXCOORD1;
    half3 sun : TEXCOORD2;
    half3 light : TEXCOORD3; // the sun's light that gets here
    half3 sky : TEXCOORD6;   // and the light from all around
    float3 car : TEXCOORD4;  // place as seen from the car: forward, up, to the side
    half4 color : TEXCOORD5;  // its own; w: 0 for the shadow of smoke on the ground
};

SmokeVaryings SmokeVertex(SmokeAttributes v)
{
    SmokeVaryings o;
    o.positionCS = TransformWorldToHClip(v.at);
    o.uv = v.uv;
    o.state = v.state;
    o.sun = half3(v.sun);
    half3 sun = _MainLightColor.rgb;
    o.light = lerp(dot(sun, half3(0.3, 0.6, 0.1)).xxx, sun, 0.55h) * (SUN_LEAK + (1.0h - SUN_LEAK) * CarShade(v.at, v.state.z)); // light that is scattered again and again in white smoke ends up whiter
    o.sky = half3(SampleSH(half3(0.0, 0.25, 0.0)));
    float3 d = v.at - _SmokeCar.xyz;
    o.car = float3(dot(d.xz, _SmokeCarWay.xy), d.y, dot(d.xz, float2(-_SmokeCarWay.y, _SmokeCarWay.x)));
    o.color = half4(pow(max(v.color.rgb, 0.001h), 2.2h), v.color.a);
    return o;
}

half4 SmokeFragment(SmokeVaryings i) : SV_Target
{
    UNITY_BRANCH if (i.color.w < 0.5h) // the smoke takes away part of the sun's light, where there is any
    {
        half a = SAMPLE_TEXTURE2D(_Puffs, sampler_Puffs, i.uv.xy).a;
        return half4(0.0h, 0.0h, 0.0h, (1.0h - exp(-a * a * 6.0h * half(i.state.y))) * 0.42h * saturate(i.light.g * 0.5h));
    }
    half4 p = lerp(SAMPLE_TEXTURE2D(_Puffs, sampler_Puffs, i.uv.xy), SAMPLE_TEXTURE2D(_Puffs, sampler_Puffs, i.uv.zw), half(i.state.x));
    p.rgb *= SMOKE_LIGHT;

    // how thick it is here; it ends softly at the ground and at the car
    float3 past = max(abs(i.car - float3(0.0, 0.84, 0.0)) - float3(_SmokeCarWay.z, 0.40, _SmokeCarWay.w), 0.0);
    float low = saturate(i.state.z / (0.10 + 0.16 * i.state.w));
    float depth = p.a * p.a * 6.0 * i.state.y * low * saturate(length(past) * _SmokeCar.w);
    float3 hides = 1.0 - exp(-depth * float3(0.80, 1.0, 1.28));

    // the sun: the light of the two sides it comes from and of the front or the back, by how much it comes from there
    half thin = half(exp(-depth)), left = SMOKE_LEFT.x + SMOKE_LEFT.y * p.r + SMOKE_LEFT.z * p.b, under = SMOKE_UNDER.x + SMOKE_UNDER.y * p.g + SMOKE_UNDER.z * p.b;
    half3 share = i.sun * i.sun;
    half front = i.sun.z > 0.0h ? 0.44h : 0.30h + 0.75h * thin; // through smoke that is thin the sun shines brightly
    half lit = share.x * (i.sun.x > 0.0h ? p.r : left) + share.y * (i.sun.y > 0.0h ? p.g : under) + share.z * front;
    half height = half(saturate(i.state.z * 0.8)); // the higher, the more light: what is above it takes some away
    half3 c = i.light * (lit * (0.7h + 0.3h * height) * SMOKE_SUN) + i.sky * ((0.55h * p.b + 0.45h * p.g) * (0.65h + 0.35h * height) * SMOKE_SKY);
    return half4(Shine(c * i.color.rgb) * half3(hides), half(hides.g));
}
#endif
