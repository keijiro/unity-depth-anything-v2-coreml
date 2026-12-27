using System;
using UnityEngine;

namespace DepthAnythingV2.CoreML
{

public sealed partial class DepthEstimator : MonoBehaviour
{
    // Public properties

    [field:SerializeField]
    public Texture Input { get; set; }

    [field:SerializeField]
    public RenderTexture Output { get; set; }

    public double InferenceTime { get; private set; }

    [field:SerializeField]
    public ComputeUnits ComputeUnits { get; set; } = ComputeUnits.All;

    public bool IsReady =>
        _plugin != IntPtr.Zero && _modelInputTexture != null && _depthTextures != null;

    public string LastError { get; private set; }

    // Public methods

    public bool Process(Texture input) => ProcessFrame(input);

    public void Reset()
    {
        _stateGeneration++;
        _resetRequested = true;
    }
}

} // namespace DepthAnythingV2.CoreML
