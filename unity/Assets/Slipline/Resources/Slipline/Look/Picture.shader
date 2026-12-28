// The last steps of every picture: Runtime/Look/FinalPicture.cs draws them, Shaders/Picture.hlsl says what they do.
Shader "Slipline/Picture"
{
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" }
        ZTest Always
        ZWrite Off
        Cull Off

        Pass
        {
            Name "Glow"
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Vert
            #pragma fragment GlowFragment
            #include "Assets/Slipline/Shaders/Picture.hlsl"
            ENDHLSL
        }

        Pass
        {
            Name "Down"
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Vert
            #pragma fragment DownFragment
            #include "Assets/Slipline/Shaders/Picture.hlsl"
            ENDHLSL
        }

        Pass
        {
            Name "Up"
            Blend One One
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Vert
            #pragma fragment UpFragment
            #include "Assets/Slipline/Shaders/Picture.hlsl"
            ENDHLSL
        }

        Pass
        {
            Name "Picture"
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex Vert
            #pragma fragment PictureFragment
            #include "Assets/Slipline/Shaders/Picture.hlsl"
            ENDHLSL
        }
    }
}
