// Trees in the distance: each is a picture of itself, two triangles instead of a hundred and more (billboard impostors).
// See Shaders/Town.hlsl.
Shader "Slipline/Town Tree"
{
    Properties
    {
        [NoScaleOffset] _BaseMap("Sun, light from the sky, wood; alpha: shape", 2D) = "white" {}
    }
    SubShader
    {
        Tags { "RenderType" = "TransparentCutout" "RenderPipeline" = "UniversalPipeline" "Queue" = "AlphaTest+20" }

        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            Cull Off
            AlphaToMask On
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex TreeVertex
            #pragma fragment TreeFragment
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
            #pragma vertex TreeMirrorVertex
            #pragma fragment TreeMirrorFragment
            #include "Assets/Slipline/Shaders/Town.hlsl"
            ENDHLSL
        }
    }
}
