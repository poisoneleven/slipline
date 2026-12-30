// What fans have painted on the track, drawn onto the road. See Shaders/Ring.hlsl.
Shader "Slipline/Ring Paint"
{
    Properties
    {
        [NoScaleOffset] _BaseMap("Letters and drawings (alpha)", 2D) = "black" {}
        [NoScaleOffset] _Surfaces("Asphalt", 2DArray) = "white" {}
        [NoScaleOffset] _Reliefs("Its relief", 2DArray) = "bump" {}
        [NoScaleOffset] _Water("How wet, how bright, how bare", 2D) = "black" {}
        [NoScaleOffset] _LightMap("How much of the sun gets there", 2D) = "white" {}
        _UvScale("Not used here", Float) = 1
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" "Queue" = "Geometry+20" }

        Pass // the wet track does not mirror it: it lies on it
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            Blend SrcAlpha OneMinusSrcAlpha, Zero One
            ZWrite Off
            Offset -1, -1
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex RingVertex
            #pragma fragment RingPaintFragment
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #include "Assets/Slipline/Shaders/Ring.hlsl"
            ENDHLSL
        }
    }
}
