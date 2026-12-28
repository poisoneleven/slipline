// Trees close up, hedges, railings and wire mesh: flat shapes cut out by the texture, seen from both sides. The light map is that
// of the crowns: how much sun gets through a tree to each of its leaves. See Shaders/Town.hlsl.
Shader "Slipline/Town Leaf"
{
    Properties
    {
        [NoScaleOffset] _BaseMap("Texture (alpha: shape)", 2D) = "white" {}
        [NoScaleOffset] _LightMap("How much of the sun gets there", 2D) = "white" {}
        _UvScale("Texture repeats over the range of a coordinate", Float) = 1
    }
    SubShader
    {
        Tags { "RenderType" = "TransparentCutout" "RenderPipeline" = "UniversalPipeline" "Queue" = "AlphaTest+10" }

        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            Cull Off
            AlphaToMask On
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex LeafVertex
            #pragma fragment LeafFragment
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #include "Assets/Slipline/Shaders/Town.hlsl"
            ENDHLSL
        }

        Pass // as the wet road mirrors it: RoadMirror.cs
        {
            Name "Mirror"
            Tags { "LightMode" = "Mirror" }
            Cull Off
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex LeafVertex
            #pragma fragment LeafMirrorFragment
            #include "Assets/Slipline/Shaders/Town.hlsl"
            ENDHLSL
        }
    }
}
