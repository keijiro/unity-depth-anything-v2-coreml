using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using NUnit.Framework;
using DepthAnythingV2.CoreML;
using UnityEditor.PackageManager;
using UnityEngine;
using UnityEngine.TestTools;

namespace DepthAnythingV2.CoreML.Tests.Editor
{

[Category("NativeIntegration")]
[Timeout(120000)]
[UnityPlatform(RuntimePlatform.OSXEditor)]
public sealed class NativePluginIntegrationTests
{
    const string LibraryName = "DepthAnythingV2Plugin";
    const string ModelPackagePath = "Runtime/Models/" +
        "DepthAnythingV2SmallF16INT8.mlpackage";
    const int ErrorCapacity = 1024;
    const int InputWidth = 518;
    const int InputHeight = 392;
    const int DepthSlotCount = 3;

    IntPtr _handle;

    // These declarations intentionally duplicate the runtime ABI. Tests must
    // exercise the plugin directly so wrapper changes cannot hide an ABI regression.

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
    static extern void Destroy(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2Reset",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern void Reset(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2GetInputWidth",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern int GetInputWidth(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2GetInputHeight",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern int GetInputHeight(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2GetDepthSlotCount",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern int GetDepthSlotCount(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2GetDepthTexture",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern int GetDepthTexture(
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
    static extern int CanSubmit(IntPtr handle);

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2SubmitBGRA",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern int SubmitBgra(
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
    static extern int MarkDepthSlotGpuInFlight(
        IntPtr handle,
        int slotIndex,
        ulong generation
    );

    [DllImport(
        LibraryName,
        EntryPoint = "DepthAnythingV2ReleaseDepthSlot",
        CallingConvention = CallingConvention.Cdecl
    )]
    static extern int ReleaseDepthSlot(
        IntPtr handle,
        int slotIndex,
        ulong generation
    );

    [OneTimeSetUp]
    public void CreatePlugin()
    {
        var package = PackageInfo.FindForAssembly(typeof(DepthEstimator).Assembly);
        Assert.That(
            package,
            Is.Not.Null,
            "The Depth Anything V2 Core ML package could not be resolved."
        );
        var modelPath = Path.Combine(package.resolvedPath, ModelPackagePath);
        var error = new StringBuilder(ErrorCapacity);
        _handle = Create(
            modelPath,
            ComputeUnits.All,
            error,
            error.Capacity
        );
        Assert.That(_handle, Is.Not.EqualTo(IntPtr.Zero), $"Native model load failed: {error}");
    }

    [SetUp]
    public void ResetPlugin()
    {
        Reset(_handle);
        Assert.That(CanSubmit(_handle), Is.EqualTo(1));
    }

    [OneTimeTearDown]
    public void DestroyPlugin()
    {
        if (_handle == IntPtr.Zero) return;
        Destroy(_handle);
        _handle = IntPtr.Zero;
    }

    [Test]
    public void ModelReportsExpectedInputDimensions()
    {
        Assert.That(GetInputWidth(_handle), Is.EqualTo(InputWidth));
        Assert.That(GetInputHeight(_handle), Is.EqualTo(InputHeight));
    }

    [Test]
    public void DepthSlotsHaveExpectedLayout()
    {
        var count = GetDepthSlotCount(_handle);
        Assert.That(count, Is.EqualTo(DepthSlotCount));
        for (var index = 0; index < count; index++)
        {
            var result = GetDepthTexture(
                _handle,
                index,
                out var width,
                out var height,
                out var texture
            );
            Assert.That(result, Is.EqualTo(1), $"Depth slot {index} is unavailable.");
            Assert.That(width, Is.EqualTo(InputWidth));
            Assert.That(height, Is.EqualTo(InputHeight));
            Assert.That(texture, Is.Not.EqualTo(IntPtr.Zero));
        }
    }

    [Test]
    public void SubmissionEnforcesBackpressureAndSlotOwnership()
    {
        var pixels = new byte[InputWidth * InputHeight * 4];
        for (var frame = 1; frame <= 2; frame++)
        {
            FillSyntheticFrame(pixels, frame);
            SubmitFrameAndAssertBackpressure(pixels);
            WaitForOutput(
                out var width,
                out var height,
                out _,
                out var slotIndex,
                out var generation,
                out var frameNumber
            );

            Assert.That(width, Is.EqualTo(InputWidth));
            Assert.That(height, Is.EqualTo(InputHeight));
            Assert.That(frameNumber, Is.EqualTo((ulong)frame));
            Assert.That(CanSubmit(_handle), Is.EqualTo(0));
            Assert.That(
                ReleaseDepthSlot(_handle, slotIndex, generation + 1),
                Is.EqualTo(-1),
                "A mismatched generation was accepted."
            );

            Assert.That(
                MarkDepthSlotGpuInFlight(_handle, slotIndex, generation),
                Is.EqualTo(1)
            );
            Assert.That(ReleaseDepthSlot(_handle, slotIndex, generation), Is.EqualTo(1));
            Assert.That(
                ReleaseDepthSlot(_handle, slotIndex, generation),
                Is.EqualTo(0),
                "A double release was accepted."
            );
            Assert.That(CanSubmit(_handle), Is.EqualTo(1));
        }
    }

    [Test]
    public void ResetDiscardsPendingOutputAndRestartsFrameNumber()
    {
        var pixels = new byte[InputWidth * InputHeight * 4];
        FillSyntheticFrame(pixels, 3);
        SubmitFrame(pixels);

        // Reset must wait for this in-flight prediction, discard its unpublished
        // mailbox result, and make the leased inference slot reusable.
        Reset(_handle);
        var error = new StringBuilder(ErrorCapacity);
        var result = TryGetOutputInfo(
            _handle,
            out _,
            out _,
            out _,
            out _,
            out _,
            out _,
            error,
            error.Capacity
        );
        Assert.That(result, Is.EqualTo(0), "Reset left an old output available.");
        Assert.That(CanSubmit(_handle), Is.EqualTo(1));

        FillSyntheticFrame(pixels, 4);
        SubmitFrame(pixels);
        WaitForOutput(
            out _,
            out _,
            out _,
            out var slotIndex,
            out var generation,
            out var frameNumber
        );
        Assert.That(frameNumber, Is.EqualTo(1));
        Assert.That(
            MarkDepthSlotGpuInFlight(_handle, slotIndex, generation),
            Is.EqualTo(1)
        );
        Assert.That(ReleaseDepthSlot(_handle, slotIndex, generation), Is.EqualTo(1));

        Reset(_handle);
        Assert.That(CanSubmit(_handle), Is.EqualTo(1));
    }

    void SubmitFrameAndAssertBackpressure(byte[] pixels)
    {
        var pin = GCHandle.Alloc(pixels, GCHandleType.Pinned);
        try
        {
            Assert.That(
                SubmitBgra(
                    _handle,
                    pin.AddrOfPinnedObject(),
                    InputWidth,
                    InputHeight,
                    InputWidth * 4
                ),
                Is.EqualTo(1)
            );
            Assert.That(CanSubmit(_handle), Is.EqualTo(0));
            Assert.That(
                SubmitBgra(
                    _handle,
                    pin.AddrOfPinnedObject(),
                    InputWidth,
                    InputHeight,
                    InputWidth * 4
                ),
                Is.EqualTo(0),
                "A concurrent submission was not rejected."
            );
        }
        finally
        {
            pin.Free();
        }
    }

    void SubmitFrame(byte[] pixels)
    {
        var pin = GCHandle.Alloc(pixels, GCHandleType.Pinned);
        try
        {
            Assert.That(
                SubmitBgra(
                    _handle,
                    pin.AddrOfPinnedObject(),
                    InputWidth,
                    InputHeight,
                    InputWidth * 4
                ),
                Is.EqualTo(1)
            );
        }
        finally
        {
            pin.Free();
        }
    }

    void WaitForOutput(
        out int width,
        out int height,
        out double milliseconds,
        out int slotIndex,
        out ulong generation,
        out ulong frameNumber
    )
    {
        var timeout = Stopwatch.StartNew();
        var error = new StringBuilder(ErrorCapacity);
        int result;
        do
        {
            result = TryGetOutputInfo(
                _handle,
                out width,
                out height,
                out milliseconds,
                out slotIndex,
                out generation,
                out frameNumber,
                error,
                error.Capacity
            );
            if (result == 0) Thread.Sleep(10);
        }
        while (result == 0 && timeout.Elapsed.TotalSeconds < 60);

        if (result < 0) Assert.Fail($"Native inference failed: {error}");
        Assert.That(result, Is.Not.EqualTo(0), "Native inference timed out.");
    }

    static void FillSyntheticFrame(byte[] pixels, int frame)
    {
        for (var y = 0; y < InputHeight; y++)
        for (var x = 0; x < InputWidth; x++)
        {
            var index = (y * InputWidth + x) * 4;
            pixels[index + 0] = (byte)(64 + frame * 32);
            pixels[index + 1] = (byte)(y * 255 / (InputHeight - 1));
            pixels[index + 2] = (byte)((x + frame * 17) * 255 / (InputWidth + 34));
            pixels[index + 3] = 255;
        }
    }
}

} // namespace DepthAnythingV2.CoreML.Tests.Editor
