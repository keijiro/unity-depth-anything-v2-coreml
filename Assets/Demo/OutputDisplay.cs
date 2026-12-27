using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace DepthAnythingV2.Demo {

public sealed class OutputDisplay : MonoBehaviour
{
    const int InputPass = 0;
    const int DepthPass = 1;
    const int FogPass = 2;

    // The panes are far smaller than a 4K source, so the display copies are capped.
    const int MaxDisplayHeight = 720;

    static readonly Color FogColor = new(0.1f, 0.55f, 0.85f, 1);

    [SerializeField, HideInInspector] Shader _fogShader = null;

    Material _fogMaterial;
    RenderTexture _presentedColorTexture;
    RenderTexture _presentedDepthTexture;
    RenderTexture _inputDisplayTexture;
    RenderTexture _depthDisplayTexture;
    RenderTexture _fogTexture;
    bool _displayDirty;
    bool _repaintRequested;

    internal Texture InputTexture => _inputDisplayTexture;
    internal Texture DepthTexture => _depthDisplayTexture;
    internal Texture CompositeTexture => _fogTexture;

    internal void Initialize()
    {
        if (_fogShader == null) return;
        _fogMaterial = new Material(_fogShader);
        _fogMaterial.SetColor("_FogColor", FogColor);
    }

    internal bool Tick()
    {
        var repaint = _repaintRequested;
        _repaintRequested = false;
        if (!_displayDirty || _fogMaterial == null ||
            _presentedColorTexture == null || _presentedDepthTexture == null)
            return repaint;

        _displayDirty = false;
        _fogMaterial.SetTexture("_ColorTex", _presentedColorTexture);
        Graphics.Blit(
            _presentedDepthTexture,
            _inputDisplayTexture,
            _fogMaterial,
            InputPass
        );
        Graphics.Blit(
            _presentedDepthTexture,
            _depthDisplayTexture,
            _fogMaterial,
            DepthPass
        );
        Graphics.Blit(
            _presentedDepthTexture,
            _fogTexture,
            _fogMaterial,
            FogPass
        );
        return true;
    }

    internal void PresentColor(Texture source)
    {
        var height = Mathf.Min(source.height, MaxDisplayHeight);
        var width = Mathf.Max(1, source.width * height / source.height);
        EnsureDisplayTextures(width, height);
        Graphics.Blit(source, _presentedColorTexture);
        _displayDirty = true;
    }

    internal void PresentDepth(Texture source)
    {
        EnsureDepthTexture(source.width, source.height);
        Graphics.Blit(source, _presentedDepthTexture);
        _displayDirty = true;
    }

    internal void Clear()
    {
        ClearTexture(_presentedColorTexture);
        ClearTexture(_presentedDepthTexture);
        ClearTexture(_inputDisplayTexture);
        ClearTexture(_depthDisplayTexture);
        ClearTexture(_fogTexture);
        _displayDirty = false;
        _repaintRequested = true;
    }

    internal void Release()
    {
        ReleaseDisplayTextures();
        Destroy(_fogMaterial);
        _fogMaterial = null;
        _displayDirty = false;
        _repaintRequested = false;
    }

    // The depth map keeps its own size and precision until the display passes sample it.
    void EnsureDepthTexture(int width, int height)
    {
        if (MatchesSize(_presentedDepthTexture, width, height)) return;
        ReleaseTexture(ref _presentedDepthTexture);
        _presentedDepthTexture = CreateDisplayTexture(
            width,
            height,
            GraphicsFormat.R16_SFloat,
            "Presented Depth"
        );
        ClearTexture(_presentedDepthTexture);
    }

    void EnsureDisplayTextures(int width, int height)
    {
        if (MatchesSize(_presentedColorTexture, width, height)) return;

        ReleaseTexture(ref _presentedColorTexture);
        ReleaseTexture(ref _inputDisplayTexture);
        ReleaseTexture(ref _depthDisplayTexture);
        ReleaseTexture(ref _fogTexture);
        var format = GraphicsFormat.R8G8B8A8_SRGB;
        _presentedColorTexture = CreateDisplayTexture(width, height, format, "Presented Color");
        _inputDisplayTexture = CreateDisplayTexture(width, height, format, "Display Input");
        _depthDisplayTexture = CreateDisplayTexture(width, height, format, "Display Depth");
        _fogTexture = CreateDisplayTexture(width, height, format, "Display Fog");
        ClearTexture(_presentedColorTexture);
        ClearTexture(_inputDisplayTexture);
        ClearTexture(_depthDisplayTexture);
        ClearTexture(_fogTexture);
    }

    static bool MatchesSize(RenderTexture texture, int width, int height) =>
        texture != null && texture.width == width && texture.height == height;

    static RenderTexture CreateDisplayTexture(
        int width,
        int height,
        GraphicsFormat format,
        string name
    )
    {
        var texture = new RenderTexture(width, height, 0, format)
        {
            name = name,
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp
        };
        texture.Create();
        return texture;
    }

    void ReleaseDisplayTextures()
    {
        ReleaseTexture(ref _presentedColorTexture);
        ReleaseTexture(ref _presentedDepthTexture);
        ReleaseTexture(ref _inputDisplayTexture);
        ReleaseTexture(ref _depthDisplayTexture);
        ReleaseTexture(ref _fogTexture);
    }

    static void ReleaseTexture(ref RenderTexture texture)
    {
        if (texture == null) return;
        texture.Release();
        Destroy(texture);
        texture = null;
    }

    static void ClearTexture(RenderTexture texture)
    {
        if (texture == null) return;
        var previous = RenderTexture.active;
        RenderTexture.active = texture;
        GL.Clear(false, true, Color.clear);
        RenderTexture.active = previous;
    }
}

} // namespace DepthAnythingV2.Demo
