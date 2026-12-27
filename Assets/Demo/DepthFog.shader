Shader "Hidden/DepthAnythingV2/DemoDepthFog"
{
    Properties
    {
        _MainTex("Depth", 2D) = "black" {}
        _ColorTex("Presented Color", 2D) = "black" {}
        _FogColor("Fog Color", Color) = (0.1, 0.55, 0.85, 1)
    }

HLSLINCLUDE

#include "UnityCG.cginc"

sampler2D _MainTex;
sampler2D _ColorTex;
float4 _FogColor;

void VertBlit(float4 position : POSITION,
              float2 texCoord : TEXCOORD0,
              out float4 outPosition : SV_Position,
              out float2 outTexCoord : TEXCOORD0)
{
    outPosition = UnityObjectToClipPos(position);
    outTexCoord = texCoord;
}

float4 FragInput(float4 position : SV_Position,
                 float2 texCoord : TEXCOORD0) : SV_Target
{
    return float4(tex2D(_ColorTex, texCoord).rgb, 1);
}

float4 FragDepth(float4 position : SV_Position,
                 float2 texCoord : TEXCOORD0) : SV_Target
{
    float depth = saturate(tex2D(_MainTex, texCoord).r);
#ifndef UNITY_COLORSPACE_GAMMA
    // Cancel the sRGB encoding of the target, so that the pane shows depth as is.
    depth = GammaToLinearSpaceExact(depth);
#endif
    return float4(depth.xxx, 1);
}

float4 FragFog(float4 position : SV_Position,
               float2 texCoord : TEXCOORD0) : SV_Target
{
    // Depth is an inverse distance, 1 at the nearest point and close to 0 far away.
    float depth = tex2D(_MainTex, texCoord).r;
    float3 color = tex2D(_ColorTex, texCoord).rgb;
    return float4(lerp(_FogColor.rgb, color, smoothstep(0, 0.6, depth)), 1);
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
            Name "InputPass"
            HLSLPROGRAM
            #pragma vertex VertBlit
            #pragma fragment FragInput
            ENDHLSL
        }

        Pass
        {
            Name "DepthPass"
            HLSLPROGRAM
            #pragma vertex VertBlit
            #pragma fragment FragDepth
            ENDHLSL
        }

        Pass
        {
            Name "FogPass"
            HLSLPROGRAM
            #pragma vertex VertBlit
            #pragma fragment FragFog
            ENDHLSL
        }
    }
}
