// Streets, pavements, meadows and roofs. Their four textures are the layers of one stack (surfaces.png), so that they are drawn
// together. See Shaders/Town.hlsl.
Shader "Slipline/Town Ground"
{
    Properties
    {
        [NoScaleOffset] _Surfaces("Asphalt, paving, grass, roof tiles", 2DArray) = "white" {}
        [NoScaleOffset] _Reliefs("Their reliefs", 2DArray) = "bump" {}
        [NoScaleOffset] _Water("How wet the road is", 2D) = "black" {}
        [NoScaleOffset] _LightMap("How much of the sun gets there", 2D) = "white" {}
        _UvScale("Texture repeats over the range of a coordinate", Float) = 1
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
            #pragma vertex GroundVertex
            #pragma fragment GroundFragment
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
            #pragma vertex GroundVertex
            #pragma fragment GroundMirrorFragment
            #include "Assets/Slipline/Shaders/Town.hlsl"
            ENDHLSL
        }
    }
}
