// Houses and all that belongs to them. Drawn before the ground, much of which they hide. See Shaders/Town.hlsl.
Shader "Slipline/Town"
{
    Properties
    {
        [NoScaleOffset] _BaseMap("Texture (alpha: wall, frame or glass)", 2D) = "white" {}
        [NoScaleOffset] _Relief("Its relief, and how rough it is", 2D) = "bump" {}
        [NoScaleOffset] _LightMap("How much of the sun gets there", 2D) = "white" {}
        _UvScale("Texture repeats over the range of a coordinate", Float) = 1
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
            #pragma vertex HouseVertex
            #pragma fragment TownFragment
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #include "Assets/Slipline/Shaders/Town.hlsl"
            ENDHLSL
        }

        Pass // as the wet road mirrors it: RoadMirror.cs
        {
            Name "Mirror"
            Tags { "LightMode" = "Mirror" }
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HouseVertex
            #pragma fragment TownMirrorFragment
            #include "Assets/Slipline/Shaders/Town.hlsl"
            ENDHLSL
        }
    }
}
