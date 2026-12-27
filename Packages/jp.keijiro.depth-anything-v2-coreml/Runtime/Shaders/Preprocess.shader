Shader "Hidden/DepthAnythingV2/Preprocess"
{
    Properties
    {
        _MainTex("Source", 2D) = "white" {}
    }

HLSLINCLUDE

#include "UnityCG.cginc"

#define TAP_COUNT 4

sampler2D _MainTex;
float4 _MainTex_TexelSize;

void VertBlit(float4 position : POSITION,
              float2 texCoord : TEXCOORD0,
              out float4 outPosition : SV_Position,
              out float2 outTexCoord : TEXCOORD0)
{
    outPosition = UnityObjectToClipPos(position);
    outTexCoord = texCoord;
}

// The network was trained on 8-bit encoded RGB, so the model sees sRGB-encoded values.
// The sampler decodes sRGB sources in a linear-space project.
float3 EncodeSampledColor(float3 color)
{
#ifdef UNITY_COLORSPACE_GAMMA
    return color;
#else
    return float3(LinearToGammaSpaceExact(color.r),
                  LinearToGammaSpaceExact(color.g),
                  LinearToGammaSpaceExact(color.b));
#endif
}

// Stretches the whole source over the model input. A 1080p or 4K source shrinks by
// several times here, and a single bilinear tap would skip most of its texels and make
// the depth shimmer in motion, so a grid of taps averages the area of each output pixel.
// The explicit gradients cover one tap each, which also selects a matching mip level
// when the source has mipmaps.
float4 FragPreprocess(float4 position : SV_Position,
                      float2 texCoord : TEXCOORD0) : SV_Target
{
    // Core ML expects the top row first in memory.
    texCoord.y = 1 - texCoord.y;
#if UNITY_UV_STARTS_AT_TOP
    if (_MainTex_TexelSize.y < 0) texCoord.y = 1 - texCoord.y;
#endif
    float2 dx = float2(ddx(texCoord.x), 0) / TAP_COUNT;
    float2 dy = float2(0, ddy(texCoord.y)) / TAP_COUNT;

    float3 sum = 0;
    for (int y = 0; y < TAP_COUNT; y++)
    {
        for (int x = 0; x < TAP_COUNT; x++)
        {
            float2 offset = float2(x, y) - (TAP_COUNT - 1) * 0.5;
            float2 uv = texCoord + dx * offset.x + dy * offset.y;
            sum += EncodeSampledColor(tex2Dgrad(_MainTex, uv, dx, dy).rgb);
        }
    }
    return float4(sum / (TAP_COUNT * TAP_COUNT), 1);
}

ENDHLSL

    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" }
        ZTest Always
        ZWrite Off
        Cull Off

        Pass
        {
            Name "PreprocessPass"
            HLSLPROGRAM
            #pragma vertex VertBlit
            #pragma fragment FragPreprocess
            ENDHLSL
        }
    }
}
