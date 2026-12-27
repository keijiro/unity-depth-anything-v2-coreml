# Depth Anything V2 native plugin

This directory contains the native half of the Depth Anything V2 integration for macOS
and iOS. It loads and runs the fixed-shape Core ML model, exposes its depth output as
Metal textures, and presents a C ABI that Unity calls through `NativePlugin.cs`. See
[`Model/README.md`](../Model/README.md) for the model contract.

## Structure

The implementation is split into a C entry point and three internal components:

- `DepthAnythingV2Plugin.mm` is the exported C ABI. It receives Unity's Metal device and
  converts opaque `void *` handles into the internal API without exposing C++ or
  Objective-C types to managed code.
- `DepthAnythingV2Context.hpp` and `DepthAnythingV2Context.mm` coordinate the
  asynchronous request lifecycle. A context owns one model, one texture pool, a serial
  inference queue, and the result mailbox polled by Unity.
- `DepthAnythingV2Model.hpp` and `DepthAnythingV2Model.mm` own Core ML loading,
  signature validation, prediction, and conversion of Unity's BGRA input into a Core
  Video pixel buffer.
- `DepthAnythingV2DepthTexturePool.hpp` and `DepthAnythingV2DepthTexturePool.mm` own the
  IOSurface-backed depth buffers and their Metal texture views. The pool prevents Core
  ML from overwriting a slot while Unity's GPU is still sampling it.

`Info.plist` supplies the bundle metadata used when the compiled binary is installed
under
`Packages/jp.keijiro.depth-anything-v2-coreml/Runtime/Plugins/macOS/DepthAnythingV2Plugin.bundle`.
iOS uses the same sources as a static library, which Unity links into the app, so
`NativePlugin.cs` binds to `__Internal` there.

## Frame lifecycle

Unity first checks `DepthAnythingV2CanSubmit`, then passes a 518 x 392 BGRA frame to
`DepthAnythingV2SubmitBGRA`. The context copies the caller-owned pixels and schedules
Core ML on its serial queue. It accepts one frame at a time.

Core ML writes the depth map directly into one of three IOSurface-backed pool slots.
Unity wraps every slot's `R16Float` Metal texture from `DepthAnythingV2GetDepthTexture`
once at startup. It then polls `DepthAnythingV2TryGetOutputInfo` until it receives the
slot index and its generation token. After queuing render work, Unity marks the slot as
GPU-in-flight and releases it only after the graphics fence completes.

`DepthAnythingV2Reset` drains the inference queue, discards an unpublished result, and
restarts the frame numbering before another source or video loop begins. Slots already
owned by Unity's GPU are still released through their normal fence and generation tokens
before the reset call.

The pool state machine is:

```text
Free -> Inferencing -> Ready -> GPUInFlight -> Free
                       +------------------------> Free
```

The direct `Ready -> Free` path handles results Unity elects not to render. A
generation token distinguishes successive uses of the same slot, preventing a late
fence callback from releasing a newer frame.

The polling API uses `1` for success, `0` when work or a result is not currently
available, and `-1` for invalid input or an inference error. A successful poll does
not consume the result; ownership changes only through
`DepthAnythingV2MarkDepthSlotGPUInFlight` or `DepthAnythingV2ReleaseDepthSlot`.

## Ownership and threading

The serial dispatch queue is the sole caller of `Model::Predict`. Unity calls
submission, polling, and slot release functions from outside that queue.
`Context::mutex` makes its mailbox and the texture-pool state one atomic unit; pool
methods deliberately do not lock on their own.

Core Foundation objects are released explicitly, while Objective-C references use
ARC. `DestroyContext` drains the inference queue before deleting the context because
queued blocks retain raw pointers to context-owned state.

## Building

From the repository root, run:

```sh
./Plugin/build.sh
```

The script reads the Unity version from `ProjectSettings/ProjectVersion.txt`, uses
that Editor's native plugin headers, and builds two binaries:

- A universal arm64/x86_64 bundle for macOS 14 or newer, ad-hoc signed and installed at
  `Packages/jp.keijiro.depth-anything-v2-coreml/Runtime/Plugins/macOS/DepthAnythingV2Plugin.bundle`.
- An arm64 static library for iOS 17 or newer devices, installed at
  `Packages/jp.keijiro.depth-anything-v2-coreml/Runtime/Plugins/iOS/libDepthAnythingV2Plugin.a`.
  Its importer lists the frameworks below, because a static library does not carry them
  into the Xcode project.

The source is Objective-C++17 compiled with ARC and links Foundation, Core ML, Core
Video, IOSurface, and Metal. Loading a source `.mlpackage` or `.mlmodel` compiles it
into the user's cache at `~/Library/Caches/jp.keijiro.depth-anything-v2-coreml/CoreML`
(the app's Caches directory on iOS); remove the matching cached `.mlmodelc` directory
when replacing a model without changing its filename. On iOS this compilation runs on
the first launch after installation.
