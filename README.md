# Depth Anything V2 Core ML Package for Unity

![gif](https://github.com/user-attachments/assets/a0074cd1-ad3e-462e-a66b-1f2d7036085d)

This Unity package runs Depth Anything V2 (Small) monocular depth estimation on
macOS and iOS using Core ML and Metal.

## Running the demo

Open the project with Unity `6000.7.1f1`, then run `Assets/Main.unity`. The
Editor and standalone player require Metal and macOS 14 or newer. The iOS
player requires iOS 17 or newer and runs on devices only, not in the
Simulator.

To use a video file as the source, place it in `Assets/StreamingAssets`. The
demo scans this folder automatically and lists available videos in the source
dropdown.

## Installing the package in your project

The Depth Anything V2 Core ML package (`jp.keijiro.depth-anything-v2-coreml`)
can be installed via the "Keijiro" scoped registry using Package Manager. To add
the registry to your project, please follow [these instructions].

[these instructions]:
  https://gist.github.com/keijiro/f8c7e8ff29bfe63d86b888901b82644c

## DepthEstimator

Add `DepthAnythingV2.CoreML.DepthEstimator` to a GameObject to use the inference
pipeline. `ComputeUnits` selects `CpuOnly`, `CpuAndGpu`, `All`, or
`CpuAndNeuralEngine`; changes take effect the next time the component is
enabled.

Assign a `Texture` to `Input` in the Inspector or from C# for continuous
processing. The estimator stretches each available frame to the model's fixed
518 × 392 input, so the depth map always covers the whole frame and shares its
UV coordinates, whatever the aspect ratio is.

For one-shot input, call `Process` without changing `Input`:

```csharp
if (estimator.IsReady && estimator.Process(sourceTexture))
    Debug.Log("Frame accepted");
```

`Process` returns `false` while the model is loading, inference or reset is in
progress, or the input is invalid. It copies accepted input immediately and
does not retain the supplied texture reference. After the one-shot frame
completes, a configured continuous `Input` resumes automatically.

`Output` accepts an externally owned `RenderTexture` of any size. If it is
omitted, the component creates and owns a 518 × 392 `R16_SFloat` output,
available through the same property. An output format with an alpha channel
receives the input RGB plus the depth in A, both from the same frame. A format
without alpha receives the depth in every available color channel. The component
never destroys an externally supplied output. Prefer a 16-bit float format where
precision matters: 8 bits give the depth only 256 levels.

Call `Reset()` when changing sources or looping a video to discard pending
frames. `InferenceTime` reports the most recently completed Core ML inference
in milliseconds; `IsReady` and `LastError` expose load and error state.

## Depth values

The model estimates relative inverse depth, not distance in meters. The nearest
point of each frame is 1, and values approach 0 with distance.

The model divides every frame by its own maximum. When something enters or
leaves the foreground, the values of the whole frame change with it, so they are
not comparable between frames.

## Performance

Median `InferenceTime` in milliseconds, measured in a release build of the demo
playing a 1080p 30 fps video with Lock-Step Sync enabled:

| Device | All | CPU + GPU | CPU + Neural Engine |
| --- | --- | --- | --- |
| MacBook Pro (M4 Max), macOS 27.3 | 15.4 | 14.5 | 23.6 |

Each value averages the medians of two runs of 300 frames, taken after 60
warm-up frames.

Startup takes longer. With All or CPU + GPU, the first inference after loading
takes about a second, and took over three seconds the first time the player ran.
With CPU + Neural Engine, the first load takes several seconds instead, because
Core ML prepares the model for it.

## Model and attribution

The bundled model, `DepthAnythingV2SmallF16INT8.mlpackage`, is the unmodified 8-bit
quantized model that Apple publishes at
[apple/coreml-depth-anything-v2-small][model]. It is half the size of the FP16
model, with a small loss of accuracy.
[Model/README.md][contract] describes its inputs and outputs, how the package
feeds it, and how it compares with the other variants.

Depth Anything V2 is described in *[Depth Anything V2][paper]* (Yang et al.,
NeurIPS 2024). The model is licensed under the Apache License 2.0. See
[THIRD_PARTY_NOTICES.md][notices] for details.

## Demo presentation synchronization

The demo snapshots each accepted source frame so that each completed depth map
remains paired with the exact frame used for inference.

With **Lock-Step Sync** enabled (the default), the demo waits for inference
before presenting each matched color and depth map, so video advances at the
depth estimation rate and intermediate frames are dropped. When disabled, the
demo presents queued color frames at the source cadence while inference runs
asynchronously. Intermediate frames use the preceding depth map, and
presentation does not advance past the frame currently being processed.

[model]: https://huggingface.co/apple/coreml-depth-anything-v2-small
[paper]: https://arxiv.org/abs/2406.09414
[notices]: Packages/jp.keijiro.depth-anything-v2-coreml/THIRD_PARTY_NOTICES.md
[contract]: Model/README.md
