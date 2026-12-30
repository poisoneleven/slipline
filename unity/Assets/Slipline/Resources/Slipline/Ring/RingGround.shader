// The track, its verges and the land around, drawn together. See Shaders/Ring.hlsl.
Shader "Slipline/Ring Ground"
{
    Properties
    {
        [NoScaleOffset] _Surfaces("Asphalt, paving, grass, roof tiles", 2DArray) = "white" {}
        [NoScaleOffset] _Reliefs("Their reliefs", 2DArray) = "bump" {}
        [NoScaleOffset] _Water("How wet, how bright, how bare", 2D) = "black" {}
        [NoScaleOffset] _LightMap("How much of the sun gets there", 2D) = "white" {}
        _UvScale("Not used here", Float) = 1
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" "Queue" = "Geometry+10" }

        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex RingVertex
            #pragma fragment RingFragment
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #include "Assets/Slipline/Shaders/Ring.hlsl"
            ENDHLSL
        }

        Pass // as the wet track mirrors it: RoadMirror.cs
        {
            Name "Mirror"
            Tags { "LightMode" = "Mirror" }
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex RingVertex
            #pragma fragment RingMirrorFragment
            #include "Assets/Slipline/Shaders/Ring.hlsl"
            ENDHLSL
        }
    }
}
