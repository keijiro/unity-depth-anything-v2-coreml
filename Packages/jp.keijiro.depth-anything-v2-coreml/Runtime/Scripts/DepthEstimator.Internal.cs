using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

namespace DepthAnythingV2.CoreML
{

public sealed partial class DepthEstimator
{
    // The Core ML model has a fixed size, which its depth output shares.
    const int ModelWidth = 518;
    const int ModelHeight = 392;
    const int DepthSlotCount = 3;
    const string ModelStreamingAssetsPath =
        "Models/DepthAnythingV2SmallF16INT8.mlpackage";
#if UNITY_EDITOR
    const string ModelPackagePath =
        "Runtime/Models/DepthAnythingV2SmallF16INT8.mlpackage";
#endif

    internal ulong OutputVersion { get; private set; }

    // Serialized resources

    [SerializeField, HideInInspector] Shader _preprocessShader = null;
    [SerializeField, HideInInspector] Shader _outputShader = null;

    // Native depth textures remain leased until the command stream reaches the
    // corresponding fence. Releasing one earlier lets native inference overwrite
    // memory that Unity may still be sampling.
    readonly struct DepthLease
    {
        public int SlotIndex { get; }
        public ulong Generation { get; }
        public GraphicsFence Fence { get; }

        public DepthLease(int slotIndex, ulong generation, GraphicsFence fence)
        {
            SlotIndex = slotIndex;
            Generation = generation;
            Fence = fence;
        }
    }

    IntPtr _plugin;
    Task<NativePlugin.CreationResult> _creationTask;
    RenderTexture _modelInputTexture;
    RenderTexture _colorSnapshot;
    RenderTexture _ownedOutput;
    RenderTexture _submittedOutput;
    Texture2D[] _depthTextures;
    readonly List<DepthLease> _depthLeases = new();
    Material _preprocessMaterial;
    Material _outputMaterial;
    bool _readbackPending;
    bool _frameInFlight;
    bool _resetRequested;
    bool _disposed;
    int _stateGeneration;
    ulong _expectedFrameNumber = 1;

    // Frame submission

    bool ProcessFrame(Texture input)
    {
        if (!IsReady || _disposed || _resetRequested || _readbackPending ||
            _frameInFlight || input == null || input.width <= 0 || input.height <= 0 ||
            NativePlugin.CanSubmit(_plugin) == 0 || !EnsureOutput())
            return false;

        Graphics.Blit(input, _modelInputTexture, _preprocessMaterial);

        // The source may be a camera or video texture that advances during inference.
        // An output with alpha pairs color with depth, so it needs the color of this
        // very frame. The snapshot already has the size and format it will be written in.
        _submittedOutput = Output;
        if (GraphicsFormatUtility.HasAlphaChannel(_submittedOutput.graphicsFormat))
        {
            _colorSnapshot = RenderTexture.GetTemporary(
                _submittedOutput.width,
                _submittedOutput.height,
                0,
                _submittedOutput.graphicsFormat
            );
            Graphics.Blit(input, _colorSnapshot);
        }

        _frameInFlight = true;
        _readbackPending = true;
        var generation = _stateGeneration;
        AsyncGPUReadback.Request(
            _modelInputTexture,
            0,
            TextureFormat.BGRA32,
            request => OnReadback(request, generation)
        );
        return true;
    }

    // MonoBehaviour implementation

    void OnEnable()
    {
        _disposed = false;
        _readbackPending = false;
        _frameInFlight = false;
        _resetRequested = false;
        _stateGeneration++;
        _expectedFrameNumber = 1;
        OutputVersion = 0;
        InferenceTime = 0;
        LastError = null;
        EnsureOutput();

        if (SystemInfo.graphicsDeviceType != GraphicsDeviceType.Metal)
        {
            SetError("Unsupported graphics API. Depth Anything requires Metal.");
            return;
        }

        CreateMaterials();
        if (_preprocessMaterial == null || _outputMaterial == null) return;

        var modelPath = GetModelPath();
        var computeUnits = ComputeUnits;
        NativePlugin.EnsureLoaded();
        _creationTask = Task.Run(() => NativePlugin.Create(modelPath, computeUnits));
    }

    void Update()
    {
        ReleaseCompletedDepthSlots();
        CompleteInitialization();
        if (_plugin == IntPtr.Zero) return;

        if (_resetRequested)
        {
            CompleteReset();
            return;
        }

        ReceiveOutput();
        if (!_frameInFlight && !_readbackPending && Input != null)
            Process(Input);
    }

    void OnDisable()
    {
        _disposed = true;
        _stateGeneration++;

        // The extra readback is queued after every output blit and therefore provides
        // a CPU-visible completion point before native external textures are freed.
        if (_depthLeases.Count > 0 && _modelInputTexture != null)
            AsyncGPUReadback.Request(_modelInputTexture);
        if (_readbackPending || _depthLeases.Count > 0)
            AsyncGPUReadback.WaitAllRequests();
        _readbackPending = false;

        if (_plugin != IntPtr.Zero) ReleaseAllDepthSlots();
        FinishFrame();
        ReleaseTexture(ref _modelInputTexture);
        ReleaseOwnedOutput();
        DestroyDepthTextures();
        Destroy(_preprocessMaterial);
        Destroy(_outputMaterial);
        _preprocessMaterial = null;
        _outputMaterial = null;

        if (_plugin != IntPtr.Zero)
        {
            NativePlugin.Destroy(_plugin);
            _plugin = IntPtr.Zero;
        }

        if (_creationTask == null) return;
        var task = _creationTask;
        _creationTask = null;
        task.ContinueWith(completed =>
        {
            if (completed.Status != TaskStatus.RanToCompletion) return;
            if (completed.Result.Handle != IntPtr.Zero)
                NativePlugin.Destroy(completed.Result.Handle);
        });
    }

    // Initialization

    static string GetModelPath()
    {
#if UNITY_EDITOR
        var package = UnityEditor.PackageManager.PackageInfo.FindForAssembly(
            typeof(DepthEstimator).Assembly
        );
        return Path.Combine(package.resolvedPath, ModelPackagePath);
#else
        return Path.Combine(Application.streamingAssetsPath, ModelStreamingAssetsPath);
#endif
    }

    void CreateMaterials()
    {
        if (_preprocessShader != null)
            _preprocessMaterial = new Material(_preprocessShader);
        if (_outputShader != null)
            _outputMaterial = new Material(_outputShader);
        if (_preprocessMaterial == null || _outputMaterial == null)
            SetError("Required Depth Anything shaders could not be loaded.");
    }

    void CompleteInitialization()
    {
        if (_creationTask == null || !_creationTask.IsCompleted) return;

        if (_creationTask.IsFaulted)
        {
            SetError($"Model load failed: {_creationTask.Exception?.GetBaseException().Message}");
            _creationTask = null;
            return;
        }

        var result = _creationTask.Result;
        _creationTask = null;
        if (_disposed)
        {
            if (result.Handle != IntPtr.Zero) NativePlugin.Destroy(result.Handle);
            return;
        }
        if (result.Handle == IntPtr.Zero)
        {
            SetError($"Model load failed: {result.Error}");
            return;
        }

        _plugin = result.Handle;
        var width = NativePlugin.GetInputWidth(_plugin);
        var height = NativePlugin.GetInputHeight(_plugin);
        if (width != ModelWidth || height != ModelHeight)
        {
            SetError($"Unexpected model input size: {width} × {height}.");
            NativePlugin.Destroy(_plugin);
            _plugin = IntPtr.Zero;
            return;
        }

        // The preprocess pass writes sRGB-encoded values itself, so a linear target stores
        // them unchanged for the BGRA readback.
        _modelInputTexture = new RenderTexture(
            width,
            height,
            0,
            RenderTextureFormat.ARGB32,
            RenderTextureReadWrite.Linear
        )
        {
            name = "Depth Anything V2 Model Input",
            filterMode = FilterMode.Point,
            wrapMode = TextureWrapMode.Clamp
        };
        _modelInputTexture.Create();
        if (!CreateDepthTextures())
        {
            NativePlugin.Destroy(_plugin);
            _plugin = IntPtr.Zero;
        }
    }

    bool EnsureOutput()
    {
        if (_ownedOutput != null && Output != _ownedOutput)
            ReleaseOwnedOutput();
        if (Output != null)
            return Output.width > 0 && Output.height > 0;

        _ownedOutput = new RenderTexture(
            ModelWidth,
            ModelHeight,
            0,
            GraphicsFormat.R16_SFloat
        )
        {
            name = "Depth Anything V2 Output",
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp
        };
        _ownedOutput.Create();
        Output = _ownedOutput;
        return true;
    }

    bool CreateDepthTextures()
    {
        var count = NativePlugin.GetDepthSlotCount(_plugin);
        if (count != DepthSlotCount)
        {
            SetError($"Unexpected native depth slot count: {count}.");
            return false;
        }

        _depthTextures = new Texture2D[count];
        for (var index = 0; index < count; index++)
        {
            var result = NativePlugin.GetDepthTexture(
                _plugin,
                index,
                out var width,
                out var height,
                out var pointer
            );
            if (result != 1 || width != ModelWidth ||
                height != ModelHeight || pointer == IntPtr.Zero)
            {
                DestroyDepthTextures();
                SetError($"Could not obtain GPU depth slot {index}.");
                return false;
            }

            _depthTextures[index] = Texture2D.CreateExternalTexture(
                width,
                height,
                TextureFormat.RHalf,
                false,
                true,
                pointer
            );
            _depthTextures[index].name = $"Depth Anything V2 Depth {index}";
            _depthTextures[index].filterMode = FilterMode.Bilinear;
            _depthTextures[index].wrapMode = TextureWrapMode.Clamp;
        }
        return true;
    }

    // Frame processing

    unsafe void OnReadback(AsyncGPUReadbackRequest request, int generation)
    {
        _readbackPending = false;
        if (_disposed || generation != _stateGeneration || _plugin == IntPtr.Zero) return;
        if (request.hasError)
        {
            FinishFrame();
            SetError("GPU readback failed.");
            return;
        }

        var source = request.GetData<byte>();
        var pointer = (IntPtr)NativeArrayUnsafeUtility.GetUnsafeReadOnlyPtr(source);
        var result = NativePlugin.SubmitBgra(
            _plugin,
            pointer,
            ModelWidth,
            ModelHeight,
            ModelWidth * 4
        );
        if (result == 1)
        {
            LastError = null;
            return;
        }

        if (result < 0)
        {
            // Allocation failures are published through the native result mailbox.
            // Keep polling so that error state is consumed instead of permanently
            // blocking CanSubmit with an unread failure.
            SetError("Could not submit the input frame.");
            return;
        }

        FinishFrame();
        SetError("Frame submission was rejected because inference is busy.");
    }

    void ReceiveOutput()
    {
        if (!_frameInFlight) return;
        var result = NativePlugin.TryGetOutputInfo(
            _plugin,
            out var width,
            out var height,
            out var milliseconds,
            out var slotIndex,
            out var generation,
            out var frameNumber,
            out var error
        );
        if (result < 0)
        {
            FinishFrame();
            _expectedFrameNumber++;
            SetError($"Inference failed: {error}");
            return;
        }
        if (result == 0) return;
        if (width != ModelWidth || height != ModelHeight ||
            slotIndex < 0 || slotIndex >= _depthTextures.Length ||
            frameNumber != _expectedFrameNumber)
        {
            FinishFrame();
            SetError("The native plugin returned mismatched depth output metadata.");
            if (slotIndex >= 0)
                NativePlugin.ReleaseDepthSlot(_plugin, slotIndex, generation);
            return;
        }

        var output = _submittedOutput;
        if (output == null || output.width <= 0 || output.height <= 0)
        {
            FinishFrame();
            SetError("The output RenderTexture is no longer valid.");
            NativePlugin.ReleaseDepthSlot(_plugin, slotIndex, generation);
            return;
        }

        // The format decides whether the color survives or every available color channel
        // receives the depth.
        _outputMaterial.SetTexture("_ColorTex", _colorSnapshot);
        _outputMaterial.SetFloat("_OutputHasAlpha", _colorSnapshot != null ? 1 : 0);
        Graphics.Blit(_depthTextures[slotIndex], output, _outputMaterial);
        FinishFrame();

        // RenderTexture.updateCount doesn't change for render-target writes. This
        // counter advances when the matching output blit enters Unity's graphics
        // stream, giving the demo a CPU-visible completion signal without making
        // synchronization part of the public package API.
        OutputVersion++;
        var fence = Graphics.CreateGraphicsFence(
            GraphicsFenceType.CPUSynchronisation,
            SynchronisationStageFlags.AllGPUOperations
        );
        _depthLeases.Add(new DepthLease(slotIndex, generation, fence));
        if (NativePlugin.MarkDepthSlotGpuInFlight(
                _plugin,
                slotIndex,
                generation
            ) != 1)
            SetError("Could not transfer the GPU depth slot.");
        else
            LastError = null;

        InferenceTime = milliseconds;
        _expectedFrameNumber++;
    }

    void FinishFrame()
    {
        ReleaseColorSnapshot();
        _submittedOutput = null;
        _frameInFlight = false;
    }

    void CompleteReset()
    {
        if (_readbackPending) return;
        if (_depthLeases.Count > 0) return;

        ReleaseAllDepthSlots();
        NativePlugin.Reset(_plugin);
        FinishFrame();
        _expectedFrameNumber = 1;
        OutputVersion = 0;
        InferenceTime = 0;
        LastError = null;
        _resetRequested = false;
    }

    // Resource release

    void ReleaseCompletedDepthSlots()
    {
        if (_plugin == IntPtr.Zero) return;
        for (var index = _depthLeases.Count - 1; index >= 0; index--)
        {
            var lease = _depthLeases[index];
            if (!lease.Fence.passed) continue;
            NativePlugin.ReleaseDepthSlot(
                _plugin,
                lease.SlotIndex,
                lease.Generation
            );
            _depthLeases.RemoveAt(index);
        }
    }

    void ReleaseAllDepthSlots()
    {
        foreach (var lease in _depthLeases)
        {
            NativePlugin.ReleaseDepthSlot(
                _plugin,
                lease.SlotIndex,
                lease.Generation
            );
        }
        _depthLeases.Clear();
    }

    void DestroyDepthTextures()
    {
        if (_depthTextures == null) return;
        foreach (var texture in _depthTextures) Destroy(texture);
        _depthTextures = null;
    }

    void ReleaseColorSnapshot()
    {
        if (_colorSnapshot == null) return;
        DetachActive(_colorSnapshot);
        RenderTexture.ReleaseTemporary(_colorSnapshot);
        _colorSnapshot = null;
    }

    void ReleaseOwnedOutput()
    {
        if (_ownedOutput == null) return;
        if (Output == _ownedOutput) Output = null;
        DetachActive(_ownedOutput);
        _ownedOutput.Release();
        Destroy(_ownedOutput);
        _ownedOutput = null;
    }

    static void ReleaseTexture(ref RenderTexture texture)
    {
        if (texture == null) return;
        DetachActive(texture);
        texture.Release();
        Destroy(texture);
        texture = null;
    }

    // Graphics.Blit leaves its destination bound as RenderTexture.active. Releasing
    // that texture while it is still bound leaves later rendering in the frame
    // without a valid target, which happens when the estimator is disabled
    // mid-frame (for example, to restart with other compute units).
    static void DetachActive(RenderTexture texture)
    {
        if (RenderTexture.active == texture) RenderTexture.active = null;
    }

    void SetError(string message) => LastError = message;
}

} // namespace DepthAnythingV2.CoreML
