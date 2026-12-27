#include "DepthAnythingV2Context.hpp"

#include "IUnityGraphics.h"
#include "IUnityGraphicsMetal.h"

// Hide every implementation symbol by default and expose only this C ABI. Keeping
// Objective-C++ and STL types behind opaque handles avoids an ABI dependency in C#.
#define DEPTH_ANYTHING_V2_EXPORT extern "C" __attribute__((visibility("default")))

// iOS links plugins statically, so Unity never calls these unregistered entry points
// there, and their global names would collide with any other plugin's. Registering
// them would need a UnityAppController subclass, which a package cannot own without
// conflicting with the app's. iOS exposes a single Metal device, so the texture pool's
// MTLCreateSystemDefaultDevice fallback already returns the one Unity renders with.
#if !TARGET_OS_IPHONE

DEPTH_ANYTHING_V2_EXPORT void UnityPluginLoad(IUnityInterfaces *interfaces)
{
    // The texture pool must use Unity's Metal device so its native texture handles
    // can be wrapped directly by Texture2D.CreateExternalTexture.
    auto metal = interfaces == nullptr ? nullptr : interfaces->Get<IUnityGraphicsMetalV2>();
    DepthAnythingV2::SetMetalDevice(metal == nullptr ? nil : metal->MetalDevice());
}

DEPTH_ANYTHING_V2_EXPORT void UnityPluginUnload()
{
    DepthAnythingV2::SetMetalDevice(nil);
}

#endif

DEPTH_ANYTHING_V2_EXPORT void *DepthAnythingV2Create(
    const char *modelPath,
    int computeUnits,
    char *errorBuffer,
    int errorCapacity
)
{
    return DepthAnythingV2::CreateContext(
        modelPath,
        static_cast<DepthAnythingV2::ComputeUnits>(computeUnits),
        errorBuffer,
        errorCapacity
    );
}

DEPTH_ANYTHING_V2_EXPORT void DepthAnythingV2Destroy(void *handle)
{
    DepthAnythingV2::DestroyContext(static_cast<DepthAnythingV2::Context *>(handle));
}

DEPTH_ANYTHING_V2_EXPORT void DepthAnythingV2Reset(void *handle)
{
    DepthAnythingV2::Reset(static_cast<DepthAnythingV2::Context *>(handle));
}

DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2GetInputWidth(void *handle)
{
    return DepthAnythingV2::GetInputWidth(
        static_cast<DepthAnythingV2::Context *>(handle)
    );
}

DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2GetInputHeight(void *handle)
{
    return DepthAnythingV2::GetInputHeight(
        static_cast<DepthAnythingV2::Context *>(handle)
    );
}

DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2GetDepthSlotCount(void *handle)
{
    return DepthAnythingV2::GetDepthSlotCount(
        static_cast<DepthAnythingV2::Context *>(handle)
    );
}

// Each depth slot exposes one R16Float texture.
DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2GetDepthTexture(
    void *handle,
    int slotIndex,
    int *width,
    int *height,
    void **texture
)
{
    return DepthAnythingV2::GetDepthTextureInfo(
        static_cast<DepthAnythingV2::Context *>(handle),
        slotIndex,
        width,
        height,
        texture
    );
}

DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2CanSubmit(void *handle)
{
    return DepthAnythingV2::CanSubmit(static_cast<DepthAnythingV2::Context *>(handle));
}

DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2SubmitBGRA(
    void *handle,
    const uint8_t *bgra,
    int width,
    int height,
    int rowBytes
)
{
    return DepthAnythingV2::SubmitBGRA(
        static_cast<DepthAnythingV2::Context *>(handle),
        bgra,
        width,
        height,
        rowBytes
    );
}

DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2TryGetOutputInfo(
    void *handle,
    int *width,
    int *height,
    double *inferenceMilliseconds,
    int *slotIndex,
    uint64_t *generation,
    uint64_t *frameNumber,
    char *errorBuffer,
    int errorCapacity
)
{
    return DepthAnythingV2::TryGetOutputInfo(
        static_cast<DepthAnythingV2::Context *>(handle),
        width,
        height,
        inferenceMilliseconds,
        slotIndex,
        generation,
        frameNumber,
        errorBuffer,
        errorCapacity
    );
}

DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2MarkDepthSlotGPUInFlight(
    void *handle,
    int slotIndex,
    uint64_t generation
)
{
    return DepthAnythingV2::MarkDepthSlotGPUInFlight(
        static_cast<DepthAnythingV2::Context *>(handle),
        slotIndex,
        generation
    );
}

DEPTH_ANYTHING_V2_EXPORT int DepthAnythingV2ReleaseDepthSlot(
    void *handle,
    int slotIndex,
    uint64_t generation
)
{
    return DepthAnythingV2::ReleaseDepthSlot(
        static_cast<DepthAnythingV2::Context *>(handle),
        slotIndex,
        generation
    );
}
