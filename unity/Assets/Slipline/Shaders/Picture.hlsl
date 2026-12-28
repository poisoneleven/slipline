// The last steps of every picture (FinalPicture.cs): what is brighter than white glows, the colours are set, and the picture
// goes to the screen.
//
// The glow is made in a pile of ever smaller pictures, each half as large as the one before: on the way down each is a softer
// copy of the last one, on the way up each gets the smaller one's added to its own (after Marius Bjørge, "Bandwidth-efficient
// rendering"). So a lamp has a bright, narrow glow and a weak, wide one, and all of it takes a tenth of the picture's pixels.
#ifndef SLIPLINE_PICTURE_INCLUDED
#define SLIPLINE_PICTURE_INCLUDED

#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
#include "Packages/com.unity.render-pipelines.core/Runtime/Utilities/Blit.hlsl"
#include "Assets/Slipline/Shaders/Shine.hlsl"

TEXTURE2D(_Glow);
float4 _Glowing; // x: how strong the glow is; y: how much each picture gets of the next smaller one
float4 _Screen;  // x: 1 if the screen has to be handed sRGB

half3 Old(float2 uv) { return half3(SAMPLE_TEXTURE2D_X_LOD(_BlitTexture, sampler_LinearClamp, uv, 0).rgb); }

half4 GlowFragment(Varyings i) : SV_Target // a quarter of the size: the average of 4 x 4 pixels, each looked at on its own
{
    int2 at = int2(i.positionCS.xy) * 4, last = int2(_BlitTexture_TexelSize.zw) - 1;
    half3 sum = 0.0h;
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) sum += Shining(half3(LOAD_TEXTURE2D_X(_BlitTexture, min(at + int2(x, y), last)).rgb));
    return half4(sum * 0.0625h, 1.0h);
}

half4 DownFragment(Varyings i) : SV_Target
{
    float2 d = _BlitTexture_TexelSize.xy;
    half3 c = Old(i.texcoord) * 4.0h + Old(i.texcoord - d) + Old(i.texcoord + d) + Old(i.texcoord + float2(d.x, -d.y)) + Old(i.texcoord - float2(d.x, -d.y));
    return half4(c * 0.125h, 1.0h);
}

half4 UpFragment(Varyings i) : SV_Target // is added to what is there
{
    float2 d = _BlitTexture_TexelSize.xy * 0.5;
    half3 c = Old(i.texcoord + float2(-2.0 * d.x, 0.0)) + Old(i.texcoord + float2(2.0 * d.x, 0.0)) + Old(i.texcoord + float2(0.0, -2.0 * d.y)) + Old(i.texcoord + float2(0.0, 2.0 * d.y))
            + (Old(i.texcoord - d) + Old(i.texcoord + d) + Old(i.texcoord + float2(d.x, -d.y)) + Old(i.texcoord - float2(d.x, -d.y))) * 2.0h;
    return half4(c * half(_Glowing.y / 12.0), 1.0h);
}

// The colours of the finished picture, set like in a film lab (color grading): what is bright gets white slowly instead of all at
// once, a little more contrast and colour, cooler shadows, warmer light, and corners that are a little darker. c is linear and
// may be brighter than white; what comes out are values for the screen.
half3 Graded(half3 c, float2 uv)
{
    c *= 1.08h;
    half3 s = LinearToSRGB(min(c, 0.7h) + 0.3h * (1.0h - exp(min(0.7h - c, 0.0h) / 0.3h)));
    s = lerp(s, s * s * (3.0h - 2.0h * s), 0.2h);
    half l = dot(s, half3(0.2126h, 0.7152h, 0.0722h)), dark = 1.0h - l;
    s = l + (s - l) * 1.14h + dark * dark * half3(-0.014h, 0.004h, 0.026h) + l * sqrt(l) * half3(0.030h, 0.012h, -0.028h);
    return s * (1.0h - 0.22h * half(smoothstep(0.38, 0.75, length((uv - 0.5) * float2(0.9, 1.0)))));
}

half4 PictureFragment(Varyings i) : SV_Target
{
    half3 glow = half3(SAMPLE_TEXTURE2D_LOD(_Glow, sampler_LinearClamp, i.texcoord, 0).rgb) * half(_Glowing.x);
    half3 c = Graded(Bright(Old(i.texcoord)) + glow, i.texcoord);
    c = saturate(c + (half(InterleavedGradientNoise(i.positionCS.xy, 0)) - 0.5h) / 255.0h); // or soft glows would show steps
    if (_Screen.x < 0.5) c = SRGBToLinear(c);
    return half4(c, 1.0h);
}

#endif
