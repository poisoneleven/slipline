// The map "Test": bare concrete in square slabs, with narrow joints between them that show how fast and which way the car goes.
// All of it is worked out from the place on the ground. The light is the town's, see Shaders/Town.hlsl.
Shader "Slipline/Flat Ground"
{
    Properties
    {
        [NoScaleOffset] _Surfaces("Grain: the first of the town's surfaces", 2DArray) = "white" {}
        [NoScaleOffset] _LightMap("How much of the sun gets there: all of it", 2D) = "white" {}
        _UvScale("Pictures of the grain per metre", Float) = 0.125
        [NoScaleOffset] _Reliefs("Their reliefs", 2DArray) = "bump" {}
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" "Queue" = "Geometry" }

        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex SlabVertex
            #pragma fragment SlabFragment
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #include "Assets/Slipline/Shaders/Town.hlsl"

            static const float Slab = 6.0, Joint = 0.035; // m
            static const float Period = 240.0;            // m, as in FlatGround.cs: the mesh moves on by this much at a time
            static const half3 Concrete = half3(0.30, 0.295, 0.28);

            struct SlabVaryings
            {
                float4 positionCS : SV_POSITION;
                float2 at : TEXCOORD0; // place on the mesh (m): small numbers, however far the car goes
                float3 positionWS : TEXCOORD1;
            };

            SlabVaryings SlabVertex(float4 positionOS : POSITION)
            {
                SlabVaryings o;
                o.at = positionOS.xz;
                o.positionWS = TransformObjectToWorld(positionOS.xyz);
                o.positionCS = TransformWorldToHClip(o.positionWS);
                return o;
            }

            half4 SlabFragment(SlabVaryings i) : SV_Target
            {
                float2 pixel = max(fwidth(i.at), 1e-4); // m
                float2 slab = i.at / Slab, id = floor(slab);
                // how much of the pixel lies on a joint: far away they fade instead of flickering
                float2 off = (0.5 - abs(frac(slab) - 0.5)) * Slab;
                float2 covered = saturate((min(off + 0.5 * pixel, 0.5 * Joint) - max(off - 0.5 * pixel, -0.5 * Joint)) / pixel);
                half joint = half(max(covered.x, covered.y));
                // no two slabs were cast alike
                id -= Period / Slab * floor(id / (Period / Slab));
                float chance = frac(sin(dot(id, float2(12.9898, 78.233))) * 43758.5453);
                half tone = half(1.0 + (chance - 0.5) * 0.14 * saturate(1.5 - max(pixel.x, pixel.y) / Slab * 3.0));

                Varyings v;
                v.positionCS = i.positionCS;
                v.uv = float4(i.at * _UvScale, 0, 0);
                v.positionWS = i.positionWS;
                v.normalWS = half3(0, 1, 0);
                v.tint = half4(Concrete * (tone * (1.0h - 0.6h * joint)), 1);
                v.light = half4(sqrt(_TownSky.rgb / TOWN_RANGE), 1); // nothing but sky around
                half3 grain = SAMPLE_TEXTURE2D_ARRAY(_Surfaces, sampler_Surfaces, v.uv.xy, 0).rgb;
                half3 relief = SAMPLE_TEXTURE2D_ARRAY(_Reliefs, sampler_Reliefs, v.uv.xy, 0).rgb;
                return TownLight(v, grain * v.tint.rgb, TownFacing(v.positionWS, v.normalWS, v.uv.xy, relief), relief.b, 0.0h, TOWN_UNKNOWN);
            }
            ENDHLSL
        }
    }
}
