// Tyre smoke: Runtime/Look/TyreEffects.cs draws all of it at once, Shaders/Smoke.hlsl lights it.
Shader "Slipline/Smoke"
{
    Properties
    {
        [NoScaleOffset] _Puffs("Moments of simulated smoke", 2D) = "white" {}
    }
    SubShader
    {
        Tags { "RenderType" = "Transparent" "Queue" = "Transparent+50" "RenderPipeline" = "UniversalPipeline" "IgnoreProjector" = "True" }
        Pass
        {
            Name "Smoke"
            Blend One OneMinusSrcAlpha, Zero One
            ZWrite Off
            Cull Off
            Offset -1, -1
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex SmokeVertex
            #pragma fragment SmokeFragment
            #include "Assets/Slipline/Shaders/Smoke.hlsl"
            ENDHLSL
        }
    }
}
