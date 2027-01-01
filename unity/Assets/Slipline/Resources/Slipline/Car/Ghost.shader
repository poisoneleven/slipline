// The car of a recorded run, which one can see through: Runtime/Cars/GhostCar.cs. Everything of it is drawn twice with this
// shader: first only how far away it is, and then its looks. So of all its sheets, one behind the other, just the nearest shows.
Shader "Slipline/Ghost"
{
    Properties
    {
        [MainColor] _BaseColor("Colour (alpha: how much of the ghost there is)", Color) = (0.55, 0.78, 1, 1)
        _Colours("Which colours are drawn: 0 = none, only the depth", Float) = 15
        _ZWrite("Hides what is behind it", Float) = 0
    }
    SubShader
    {
        Tags { "RenderType" = "Transparent" "RenderPipeline" = "UniversalPipeline" "Queue" = "Transparent-20" "IgnoreProjector" = "True" }
        Pass
        {
            Name "Ghost"
            Tags { "LightMode" = "UniversalForward" }
            Blend One OneMinusSrcAlpha, Zero One
            ColorMask [_Colours]
            ZWrite [_ZWrite]
            Cull Off
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex CarVertex
            #pragma fragment GhostFragment
            #define CAR_IN_PARTS
            #define _CarPart _GhostPart // its wheels and its body move on their own
            #include "Assets/Slipline/Shaders/Car.hlsl"

            // Like a car of thin glass: clear where one looks straight at it, bright along its edges, where it also mirrors the sky.
            // It glows by itself, so that it is as easy to see in the shade as in the sun, but fades in the haze far away.
            half4 GhostFragment(Varyings i) : SV_Target
            {
                float3 way = i.positionWS - _WorldSpaceCameraPos;
                float far = length(way);
                half3 v = half3(way / far);
                half3 n = half3(normalize(i.normalWS));
                half along = dot(n, v), edge = 1.0h - abs(along), rim = edge * edge;
                n = along > 0.0h ? -n : n; // glass is the same from both sides
                half there = _BaseColor.a * half(saturate(far * unity_FogParams.z + unity_FogParams.w));
                half a = lerp(0.2h, 0.8h, rim);
                half3 c = _BaseColor.rgb * (0.5h + 0.2h * n.y + 0.6h * rim) + TownHeaven(reflect(v, n)) * (0.1h + 0.5h * rim * edge);
                return half4(c * a, a) * there;
            }
            ENDHLSL
        }
    }
}
