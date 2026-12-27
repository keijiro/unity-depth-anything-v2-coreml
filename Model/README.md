# Depth Anything V2 model

The package ships `DepthAnythingV2SmallF16INT8.mlpackage` exactly as Apple publishes it
at [apple/coreml-depth-anything-v2-small][hf]. There is no conversion step.
`PackageAssetTests` checks the SHA-256 digests of its files.

To download it again:

```sh
hf download apple/coreml-depth-anything-v2-small \
    --include "DepthAnythingV2SmallF16INT8.mlpackage/*" \
    --local-dir Packages/jp.keijiro.depth-anything-v2-coreml/Runtime/Models
rm -r Packages/jp.keijiro.depth-anything-v2-coreml/Runtime/Models/.cache
```

[hf]: https://huggingface.co/apple/coreml-depth-anything-v2-small

## Model contract

| Feature | Type | Notes |
| --- | --- | --- |
| `image` | Image, 518 × 392, BGRA | sRGB-encoded. The model applies the mean and scale itself. |
| `depth` | Image, 518 × 392, `OneComponent16Half` | Relative inverse depth divided by the frame's maximum. |

The model is an ML Program that stores INT8 weights and computes in FP16. It requires
macOS 14 or iOS 17. It keeps no state between frames. `Plugin/DepthAnythingV2Model.mm`
validates this contract when the model loads.

## Pipeline

| Stage | Where |
| --- | --- |
| Stretch the source to 518 × 392 and encode it to sRGB | `Preprocess.shader` |
| Depth estimation | Core ML |
| Scale the depth map to the output, and pair it with color if the output has alpha | `Output.shader` |

## Design decisions

### Stretching instead of cropping

The input size is fixed at about 4:3, so a 16:9 source has to be either cropped or
stretched. The package stretches it. A center crop would discard a quarter of a 16:9
frame and leave its sides without depth. In a visual comparison of two 16:9 frames,
the stretched input kept the same level of detail as the cropped one. Apple's
published accuracy figures were also measured with stretched images, although those
were already close to 4:3.

### INT8 variant

Apple publishes several precisions of the same network. The weights barely compress
losslessly (FP16 shrinks by 7% with gzip), so a smaller package needs a smaller variant.
INT8 halves the weights. Its mean error stays below one step of an 8-bit depth map, and
it runs as fast as FP16. The alternatives were:

- **FP16** is the most accurate, but twice the size.
- **8-bit palettized (P8)** has a similar size and error to INT8. It is slower on the
  GPU but faster on the Neural Engine. It may suit iOS better, which has not been
  measured.
- **6-bit palettized (P6)** saves only another 6 MB, for about five times the error.

The main drawback of INT8 is the first inference on the GPU after loading, which takes
0.9 s instead of 0.13 s with FP16.

## Measurements

All numbers were measured through the native plugin on an Apple M4 Max running
macOS 27.3.

### Inference time

Median milliseconds per synchronous Core ML prediction. Each value is the middle one of
three runs of 200 predictions, taken after 20 warm-up predictions:

| Variant | All | CPU + GPU | CPU + Neural Engine |
| --- | --- | --- | --- |
| FP16 | 14.9 | 13.4 | 23.7 |
| INT8 (shipped) | 14.9 | 13.3 | 23.3 |
| P8 | 17.1 | 15.3 | 21.0 |
| P6 | 14.9 | 13.3 | 21.0 |

The shipped model takes 45 ms with CPU only.

### Size and accuracy

The reference is Apple's FP32 variant running on the CPU. The test set is 41 images from
COCO val2017 and 90 consecutive frames from each of the two demo videos, all stretched
to 518 × 392. The variants ran on CPU + GPU, and the ranges cover the three sets:

| Variant | `weight.bin` | Mean error | Mean relative error | Added flicker |
| --- | --- | --- | --- | --- |
| FP16 | 49.4 MB | 0.0002–0.0003 | 0.04–0.08% | 3–7% |
| INT8 (shipped) | 25.0 MB | 0.0012–0.0029 | 0.3–1.0% | 14–15% |
| P8 | 24.8 MB | 0.0019–0.0022 | 0.4–0.9% | 10–14% |
| P6 | 18.6 MB | 0.010–0.013 | 2.0–4.8% | 43% |

Errors are in the model's 0 to 1 depth range. The relative error covers only depths
above 0.05. Added flicker is the mean frame-to-frame change of the error, relative to
the mean frame-to-frame change of the reference depth, for the two videos.
