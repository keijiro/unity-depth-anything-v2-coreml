Shader "Hidden/DepthAnythingV2/Output"
{
    Properties
    {
        _MainTex("Depth", 2D) = "black" {}
        _ColorTex("Color", 2D) = "black" {}
        _OutputHasAlpha("Output Has Alpha", Float) = 0
    }

HLSLINCLUDE

#include "UnityCG.cginc"

sampler2D _MainTex;
sampler2D _ColorTex;
float _OutputHasAlpha;

void VertBlit(float4 position : POSITION,
              float2 texCoord : TEXCOORD0,
              out float4 outPosition : SV_Position,
              out float2 outTexCoord : TEXCOORD0)
{
    outPosition = UnityObjectToClipPos(position);
    outTexCoord = texCoord;
}

float4 FragOutput(float4 position : SV_Position,
                  float2 texCoord : TEXCOORD0) : SV_Target
{
    // The model writes the top row first, while the color snapshot already follows
    // Unity's orientation.
    float depth = tex2D(_MainTex, float2(texCoord.x, 1 - texCoord.y)).r;
    if (_OutputHasAlpha > 0.5) return float4(tex2D(_ColorTex, texCoord).rgb, depth);
    return depth.xxxx;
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
            Name "OutputPass"
            HLSLPROGRAM
            #pragma vertex VertBlit
            #pragma fragment FragOutput
            ENDHLSL
        }
    }
}
