// Light in the air (volumetric light): see Shaders/Air.hlsl. SunAir.cs draws the first three passes into a small picture,
// one after the other; the last one lays that light over the sky.
Shader "Slipline/Air"
{
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" "Queue" = "Transparent-60" }
        Cull Off
        ZWrite Off

        HLSLINCLUDE
        #include "Assets/Slipline/Shaders/Air.hlsl"

        struct Varyings
        {
            float4 positionCS : SV_POSITION;
            float2 uv : TEXCOORD0;
        };

        Varyings Whole(uint id : SV_VertexID)
        {
            Varyings o;
            o.positionCS = GetFullScreenTriangleVertexPosition(id);
            o.uv = GetFullScreenTriangleTexCoord(id);
            return o;
        }

        TEXTURE2D(_AirRough); // what the pass before has drawn
        SAMPLER(sampler_AirRough);
        float4 _AirSize;      // xy: texels along the sides of a tile

        float4 Rough(float2 at, float2 tile) { return SAMPLE_TEXTURE2D_LOD(_AirRough, sampler_AirRough, (at + tile) / float2(AIR_X, AIR_Y), 0.0); }
        ENDHLSL

        Pass // How much light the air sends to the eye, up to each distance.
        {
            Name "Light"
            Tags { "LightMode" = "SunAir" }
            ZTest Always
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Whole
            #pragma fragment LightFragment

            #define PACE 1.25    // from one look at the air to the next (m): AIR_FIRST and AIR_STEP are multiples of it
            #define NEAR 14.0    // up to here the light grows: beams right in front of the eye would only flicker past
            #define THINS 14.0   // so many metres higher the haze is thinner by a factor of e
            #define DIMS 0.010   // the haze before it takes away light on its way to the eye (per m)
            #define SOFT 1.2     // height over which light turns into shade (m)
            #define TOWARDS 0.42 // how much more light the haze sends on in the sun's own direction (0: the same all around)

            TEXTURE2D(_AirShade); // how high the shade reaches on each ray of the sun
            SAMPLER(sampler_AirShade);
            float4 _AirCorner, _AirRight, _AirUp; // from the eye to the lower left corner of the picture, and along its sides; corner.w: how much light there is
            float4 _AirWay;    // xyz: towards the sun
            float4 _AirTurn;   // which ray goes through a place (AirFile.Ray): xy: to the side; zw: how much a ray rises on its way to the sun
            float4 _AirLies;   // x: from metres to the picture; y, z: from the picture to heights; w: where the picture ends (m from its middle)
            float4 _AirMiddle; // xy: middle of the part that is known now; z: height of the road

            // how high above the shade this place is (m)
            float Above(float3 p, float copy)
            {
                float2 ray = float2(dot(p.xz, _AirTurn.xy), p.y - dot(p.xz, _AirTurn.zw)), off = abs(ray - _AirMiddle.xy);
                float shade = SAMPLE_TEXTURE2D_LOD(_AirShade, sampler_AirShade, ray * _AirLies.x, copy).r * _AirLies.y + _AirLies.z;
                return p.y - shade + 200.0 * smoothstep(_AirLies.w - 7.0, _AirLies.w, max(off.x, off.y)); // unknown air is lit
            }

            float4 LightFragment(Varyings i) : SV_Target
            {
                float2 cell = i.uv * float2(AIR_X, AIR_Y), tile = floor(cell), at = cell - tile;
#if UNITY_UV_STARTS_AT_TOP
                at.y = 1.0 - at.y;
#endif
                float3 way = normalize(_AirCorner.xyz + _AirRight.xyz * at.x + _AirUp.xyz * at.y);
                float4 until = AIR_FIRST + ((tile.x + tile.y * AIR_X) * 3.0 + float4(0.0, 1.0, 2.0, 3.0)) * AIR_STEP, light = 0.0;
                // nobody sees what is under the road, however it falls and rises
                float reach = min(until.w, (_AirEye.y - _AirMiddle.z + 4.0) / max(-way.y - 0.05, 1e-3));
                int steps = int(reach / PACE + 0.5);
                float before = Above(_AirEye.xyz, 0.0);
                UNITY_LOOP for (int k = 0; k < steps; k++)
                {
                    float t = (float(k) + 0.5) * PACE;
                    float3 p = _AirEye.xyz + way * t;
                    float now = Above(p + way * (0.5 * PACE), max(t * 0.016 - 0.4, 0.0)), high = max(now, before);
                    // Light and shade change somewhere between two looks. This much of the way is lit, whether the looks fall just
                    // before the edge or behind it: so nothing jumps while the car drives.
                    float lit = saturate((high + 0.5 * SOFT) / (high - min(now, before) + SOFT));
                    before = now;
                    light += step(t, until) * (lit * smoothstep(0.0, NEAR, t) * exp(-max(p.y - _AirMiddle.z, 0.0) / THINS - t * DIMS));
                }
                float g = TOWARDS, toward = 1.0 + g * g - 2.0 * g * dot(way, _AirWay.xyz);
                return light * (_AirCorner.w * PACE * (1.0 - g * g) / (toward * sqrt(toward)));
            }
            ENDHLSL
        }

        Pass // All beams run towards the sun: smoothed in that direction they stay, and all that isn't one goes.
        {
            Name "Smooth"
            Tags { "LightMode" = "SunAir" }
            ZTest Always
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Whole
            #pragma fragment SmoothFragment

            #define LOOKS 7 // to each side

            float4 _AirSun; // where the sun is in the picture: xy, divided by z, are 0 to 1 over the picture; w: texels from one look to the next

            float4 SmoothFragment(Varyings i) : SV_Target
            {
                float2 cell = i.uv * float2(AIR_X, AIR_Y), tile = floor(cell), at = cell - tile, inset = 0.5 / _AirSize.xy, sun = _AirSun.xy;
#if UNITY_UV_STARTS_AT_TOP
                sun.y = _AirSun.z - sun.y;
#endif
                float2 way = (sun - at * _AirSun.z) * _AirSize.xy;
                way *= _AirSun.w / (max(length(way), 1e-4) * _AirSize.xy);
                float4 light = 0.0;
                float weight = 0.0;
                for (int k = -LOOKS; k <= LOOKS; k++)
                {
                    float w = exp(-4.0 * float(k * k) / float(LOOKS * LOOKS));
                    light += w * Rough(clamp(at + way * float(k), inset, 1.0 - inset), tile);
                    weight += w;
                }
                return light / weight;
            }
            ENDHLSL
        }

        Pass // Only what is brighter than the air to its left and right is worth seeing: beams, but no veil over the picture.
        {
            Name "Beams"
            Tags { "LightMode" = "SunAir" }
            ZTest Always
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Whole
            #pragma fragment BeamsFragment

            float4 _AirGain; // how much of that is seen: against a wide piece of the air (x) and against a narrow one (y); z: it never gets brighter than this

            // how far aside (in pictures), and how much it counts in the wide and in the narrow piece
            static const float3 Aside[7] =
            {
                float3(0.015, 1.0, 1.0), float3(0.035, 1.0, 0.9), float3(0.06, 1.0, 0.5), float3(0.10, 0.95, 0.0), float3(0.15, 0.8, 0.0), float3(0.21, 0.6, 0.0), float3(0.28, 0.4, 0.0)
            };

            float4 BeamsFragment(Varyings i) : SV_Target
            {
                float2 cell = i.uv * float2(AIR_X, AIR_Y), tile = floor(cell), at = cell - tile, weight = 1.0;
                float inset = 0.5 / _AirSize.x;
                float4 here = Rough(at, tile), wide = here, narrow = here;
                for (int k = 0; k < 7; k++)
                {
                    float4 both = Rough(float2(min(at.x + Aside[k].x, 1.0 - inset), at.y), tile) + Rough(float2(max(at.x - Aside[k].x, inset), at.y), tile);
                    wide += both * Aside[k].y;
                    narrow += both * Aside[k].z;
                    weight += 2.0 * Aside[k].yz;
                }
                float4 beams = max(here - wide / weight.x, 0.0) * _AirGain.x + max(here - narrow / weight.y, 0.0) * _AirGain.y;
                return _AirGain.z * (1.0 - exp(-beams / _AirGain.z)); // the road towards the sun has to stay visible
            }
            ENDHLSL
        }

        Pass // The sky, seen through it.
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            ZTest LEqual
            Blend One One
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex SkyVertex
            #pragma fragment SkyFragment

            float4 SkyVertex(float4 corner : POSITION) : SV_POSITION // one triangle over the whole screen, behind everything
            {
                return float4(corner.xy, UNITY_RAW_FAR_CLIP_VALUE, 1.0);
            }

            half4 SkyFragment(float4 pixel : SV_POSITION) : SV_Target
            {
                return half4(AirLight(pixel, 1e3) * _AirColour.a, 0.0h);
            }
            ENDHLSL
        }
    }
}
