#pragma once

#import <Metal/Metal.h>

#include <cstdint>

namespace DepthAnythingV2
{

struct Context;

// These values are part of the C ABI consumed by ComputeUnits in Unity. Keep
// their numeric representation synchronized when adding a new Core ML mode.
enum class ComputeUnits
{
    CpuOnly = 0,
    CpuAndGpu = 1,
    All = 2,
    CpuAndNeuralEngine = 3
};

void SetMetalDevice(id<MTLDevice> device);

Context *CreateContext(
    const char *modelPath,
    ComputeUnits computeUnits,
    char *errorBuffer,
    int errorCapacity
);
void DestroyContext(Context *context);
void Reset(Context *context);

int GetInputWidth(Context *context);
int GetInputHeight(Context *context);
int GetDepthSlotCount(Context *context);
int GetDepthTextureInfo(
    Context *context,
    int slotIndex,
    int *width,
    int *height,
    void **texture
);

int CanSubmit(Context *context);

// Submission takes a frame already resampled to the model's input size.
// Submission and output polling use 1 for success, 0 for backpressure/no result,
// and -1 for invalid input or an inference error. A successful output remains
// owned by Context until the caller marks it in flight or releases it.
int SubmitBGRA(
    Context *context,
    const uint8_t *bgra,
    int width,
    int height,
    int rowBytes
);
int TryGetOutputInfo(
    Context *context,
    int *width,
    int *height,
    double *inferenceMilliseconds,
    int *slotIndex,
    uint64_t *generation,
    uint64_t *frameNumber,
    char *errorBuffer,
    int errorCapacity
);
int MarkDepthSlotGPUInFlight(Context *context, int slotIndex, uint64_t generation);
int ReleaseDepthSlot(Context *context, int slotIndex, uint64_t generation);

} // namespace DepthAnythingV2
