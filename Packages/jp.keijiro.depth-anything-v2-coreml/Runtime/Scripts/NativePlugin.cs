using System;
using System.Runtime.InteropServices;
using System.Text;

namespace DepthAnythingV2.CoreML
{

public enum ComputeUnits
{
    CpuOnly = 0,
    CpuAndGpu = 1,
    All = 2,
    CpuAndNeuralEngine = 3
}

internal static class NativePlugin
{
    // Keep these declarations aligned with DepthAnythingV2Plugin's C ABI. In
    // particular, the integer return values encode success, retry, and error states
    // rather than bools.
#if UNITY_IOS && !UNITY_EDITOR
    // The iOS build links the static library into the app itself.
    const string LibraryName = "__Internal";
#else
    const string LibraryName = "DepthAnythingV2Plugin";
#endif
    const int ErrorCapacity = 1024;

    internal readonly struct CreationResult
    {
        public IntPtr Handle { get; }
        public string Error { get; }

        public CreationResult(IntPtr handle, string error)
        {
            Handle = handle;
            Error = error;
        }
    }

#if UNITY_EDITOR_OSX || UNITY_STANDALONE_OSX || (UNITY_IOS && !UNITY_EDITOR)
    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2Create",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern IntPtr Create(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string modelPath,
        ComputeUnits computeUnits,
        StringBuilder errorBuffer,
        int errorCapacity
    );

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2Destroy",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern void Destroy(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2Reset",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern void Reset(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2GetInputWidth",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern int GetInputWidth(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2GetInputHeight",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern int GetInputHeight(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2GetDepthSlotCount",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern int GetDepthSlotCount(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2GetDepthTexture",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern int GetDepthTexture(
        IntPtr handle,
        int slotIndex,
        out int width,
        out int height,
        out IntPtr texture
    );

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2CanSubmit",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern int CanSubmit(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2SubmitBGRA",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern int SubmitBgra(
        IntPtr handle,
        IntPtr bgra,
        int width,
        int height,
        int rowBytes
    );

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2TryGetOutputInfo",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern int TryGetOutputInfo(
        IntPtr handle,
        out int width,
        out int height,
        out double inferenceMilliseconds,
        out int slotIndex,
        out ulong generation,
        out ulong frameNumber,
        StringBuilder errorBuffer,
        int errorCapacity
    );

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2MarkDepthSlotGPUInFlight",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern int MarkDepthSlotGpuInFlight(
        IntPtr handle,
        int slotIndex,
        ulong generation
    );

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2ReleaseDepthSlot",
        CallingConvention = CallingConvention.Cdecl
    )]
    internal static extern int ReleaseDepthSlot(
        IntPtr handle,
        int slotIndex,
        ulong generation
    );

    internal static CreationResult Create(string modelPath, ComputeUnits computeUnits)
    {
        var error = new StringBuilder(ErrorCapacity);
        var handle = Create(
            modelPath,
            computeUnits,
            error,
            error.Capacity
        );
        return new CreationResult(handle, error.ToString());
    }

    internal static void EnsureLoaded() => GetDepthSlotCount(IntPtr.Zero);

    internal static int TryGetOutputInfo(
        IntPtr handle,
        out int width,
        out int height,
        out double inferenceMilliseconds,
        out int slotIndex,
        out ulong generation,
        out ulong frameNumber,
        out string message
    )
    {
        var error = new StringBuilder(ErrorCapacity);
        var result = TryGetOutputInfo(
            handle,
            out width,
            out height,
            out inferenceMilliseconds,
            out slotIndex,
            out generation,
            out frameNumber,
            error,
            error.Capacity
        );
        message = error.ToString();
        return result;
    }
#else
    // Stubs for other platforms keep callers platform-agnostic and let the same
    // scenes and assemblies import on unsupported build targets.
    internal static void EnsureLoaded() { }

    internal static CreationResult Create(string modelPath, ComputeUnits computeUnits) =>
        new(IntPtr.Zero, "Depth Anything inference is supported only on macOS and iOS.");

    internal static void Destroy(IntPtr handle) { }
    internal static void Reset(IntPtr handle) { }
    internal static int GetInputWidth(IntPtr handle) => 0;
    internal static int GetInputHeight(IntPtr handle) => 0;
    internal static int GetDepthSlotCount(IntPtr handle) => 0;

    internal static int GetDepthTexture(
        IntPtr handle,
        int slotIndex,
        out int width,
        out int height,
        out IntPtr texture
    )
    {
        width = 0;
        height = 0;
        texture = IntPtr.Zero;
        return -1;
    }

    internal static int CanSubmit(IntPtr handle) => 0;

    internal static int SubmitBgra(
        IntPtr handle,
        IntPtr bgra,
        int width,
        int height,
        int rowBytes
    ) => -1;

    internal static int MarkDepthSlotGpuInFlight(
        IntPtr handle,
        int slotIndex,
        ulong generation
    ) => -1;

    internal static int ReleaseDepthSlot(
        IntPtr handle,
        int slotIndex,
        ulong generation
    ) => -1;

    internal static int TryGetOutputInfo(
        IntPtr handle,
        out int width,
        out int height,
        out double inferenceMilliseconds,
        out int slotIndex,
        out ulong generation,
        out ulong frameNumber,
        out string message
    )
    {
        width = 0;
        height = 0;
        inferenceMilliseconds = 0;
        slotIndex = -1;
        generation = 0;
        frameNumber = 0;
        message = "Depth Anything inference is supported only on macOS and iOS.";
        return -1;
    }
#endif
}

} // namespace DepthAnythingV2.CoreML
