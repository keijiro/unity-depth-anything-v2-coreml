#import "DepthAnythingV2Model.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <chrono>
#include <cstring>

namespace DepthAnythingV2
{
namespace
{

NSString *const InputName = @"image";
NSString *const OutputName = @"depth";

std::string ErrorString(NSError *error)
{
    if (error == nil) return "Unknown Core ML error.";
    return error.localizedDescription.UTF8String ?: "Unknown Core ML error.";
}

bool TryGetMLComputeUnits(ComputeUnits source, MLComputeUnits &destination)
{
    switch (source)
    {
        case ComputeUnits::CpuOnly:
            destination = MLComputeUnitsCPUOnly;
            return true;
        case ComputeUnits::CpuAndGpu:
            destination = MLComputeUnitsCPUAndGPU;
            return true;
        case ComputeUnits::All:
            destination = MLComputeUnitsAll;
            return true;
        case ComputeUnits::CpuAndNeuralEngine:
            destination = MLComputeUnitsCPUAndNeuralEngine;
            return true;
        default:
            return false;
    }
}

bool ValidateImageFeature(
    NSDictionary<NSString *, MLFeatureDescription *> *features,
    NSString *name,
    OSType pixelFormat,
    std::string &error
)
{
    auto description = features[name];
    auto constraint = description.imageConstraint;
    if (description == nil || description.type != MLFeatureTypeImage || constraint == nil ||
        constraint.pixelsWide != InputWidth || constraint.pixelsHigh != InputHeight ||
        constraint.pixelFormatType != pixelFormat || description.isOptional)
    {
        error = "Unexpected Core ML image feature: " +
                std::string(name.UTF8String ?: "<unknown>") + ".";
        return false;
    }
    return true;
}

// Load rejects incompatible models before the first asynchronous request, because the
// input and output sizes are compiled into both the plugin and the Unity component.
bool ValidateModelDescription(MLModel *model, std::string &error)
{
    auto inputs = model.modelDescription.inputDescriptionsByName;
    auto outputs = model.modelDescription.outputDescriptionsByName;
    if (inputs.count != 1 || outputs.count != 1)
    {
        error = "The Depth Anything V2 model must have 1 input and 1 output.";
        return false;
    }
    return ValidateImageFeature(inputs, InputName, kCVPixelFormatType_32BGRA, error) &&
           ValidateImageFeature(
               outputs,
               OutputName,
               kCVPixelFormatType_OneComponent16Half,
               error
           );
}

NSURL *ResolveModelURL(NSString *path, NSError **error)
{
    auto sourceURL = [NSURL fileURLWithPath:path];
    auto extension = path.pathExtension;
    if ([extension caseInsensitiveCompare:@"mlmodel"] != NSOrderedSame &&
        [extension caseInsensitiveCompare:@"mlpackage"] != NSOrderedSame)
        return sourceURL;

    // Compilation is expensive enough to disrupt iteration in the Editor. A stable
    // app-specific cache keeps that cost out of subsequent context creations.
    auto manager = NSFileManager.defaultManager;
    auto cacheRoot = [manager URLsForDirectory:NSCachesDirectory
                                      inDomains:NSUserDomainMask].firstObject;
    if (cacheRoot == nil) return [MLModel compileModelAtURL:sourceURL error:error];

    auto cacheDirectory = [cacheRoot URLByAppendingPathComponent:
        @"jp.keijiro.depth-anything-v2-coreml/CoreML" isDirectory:YES];
    auto cacheName = [[path.lastPathComponent stringByDeletingPathExtension]
        stringByAppendingPathExtension:@"mlmodelc"];
    auto cachedURL = [cacheDirectory URLByAppendingPathComponent:cacheName isDirectory:YES];
    BOOL isDirectory = NO;
    if ([manager fileExistsAtPath:cachedURL.path isDirectory:&isDirectory] && isDirectory)
        return cachedURL;

    if (![manager createDirectoryAtURL:cacheDirectory
           withIntermediateDirectories:YES
                            attributes:nil
                                 error:error])
        return nil;

    auto compiledURL = [MLModel compileModelAtURL:sourceURL error:error];
    if (compiledURL == nil) return nil;

    // Moving, unlike copying, cannot leave a partial model in the cache when the app
    // is terminated midway, and it does not leave a second copy in the temporary folder.
    if ([manager moveItemAtURL:compiledURL toURL:cachedURL error:error]) return cachedURL;

    // Another context or process may have populated the cache after the initial
    // existence check. Its completed directory is equivalent to our compiled copy.
    if ([manager fileExistsAtPath:cachedURL.path isDirectory:&isDirectory] && isDirectory)
    {
        if (error != nullptr) *error = nil;
        return cachedURL;
    }
    return nil;
}

} // namespace

struct Model::Impl
{
    __strong MLModel *model = nil;
};

Model::Model() : _impl(std::make_unique<Impl>())
{
}

Model::~Model() = default;

bool Model::Load(const char *path, ComputeUnits computeUnits, std::string &error)
{
    if (path == nullptr)
    {
        error = "The model path is null.";
        return false;
    }

    MLComputeUnits mlComputeUnits;
    if (!TryGetMLComputeUnits(computeUnits, mlComputeUnits))
    {
        error = "Invalid Core ML compute units value.";
        return false;
    }

    NSError *loadError = nil;
    auto modelURL = ResolveModelURL([NSString stringWithUTF8String:path], &loadError);
    if (modelURL == nil)
    {
        error = ErrorString(loadError);
        return false;
    }

    auto configuration = [MLModelConfiguration new];
    configuration.computeUnits = mlComputeUnits;
    auto model = [MLModel modelWithContentsOfURL:modelURL
                                  configuration:configuration
                                          error:&loadError];
    if (model == nil)
    {
        error = ErrorString(loadError);
        return false;
    }
    if (!ValidateModelDescription(model, error)) return false;

    _impl->model = model;
    return true;
}

bool Model::Predict(
    CVPixelBufferRef input,
    CVPixelBufferRef depthOutput,
    double &inferenceMilliseconds,
    std::string &error
)
{
    NSError *predictionError = nil;
    auto provider = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{InputName: [MLFeatureValue featureValueWithPixelBuffer:input]}
        error:&predictionError];
    if (provider == nil)
    {
        error = ErrorString(predictionError);
        return false;
    }

    // Binding Core ML directly to the pool's IOSurface avoids copying the output and
    // lets Unity sample the same storage through its Metal texture view.
    auto options = [MLPredictionOptions new];
    options.outputBackings = @{OutputName: (__bridge id)depthOutput};
    auto start = std::chrono::steady_clock::now();
    auto prediction = [_impl->model predictionFromFeatures:provider
                                             options:options
                                               error:&predictionError];
    auto end = std::chrono::steady_clock::now();
    if (prediction == nil)
    {
        error = ErrorString(predictionError);
        return false;
    }
    if ([prediction featureValueForName:OutputName].imageBufferValue != depthOutput)
    {
        error = "Core ML rejected the requested depth output backing.";
        return false;
    }

    inferenceMilliseconds =
        std::chrono::duration<double, std::milli>(end - start).count();
    return true;
}

CVPixelBufferRef CreateInputPixelBuffer(
    const uint8_t *bgra,
    int width,
    int height,
    int rowBytes
)
{
    NSDictionary *attributes = @{
        (id)kCVPixelBufferMetalCompatibilityKey: @YES,
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{}
    };
    CVPixelBufferRef buffer = nullptr;
    auto status = CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_32BGRA,
        (__bridge CFDictionaryRef)attributes,
        &buffer
    );
    if (status != kCVReturnSuccess || buffer == nullptr) return nullptr;

    status = CVPixelBufferLockBaseAddress(buffer, 0);
    if (status != kCVReturnSuccess)
    {
        CFRelease(buffer);
        return nullptr;
    }
    auto destination = static_cast<uint8_t *>(CVPixelBufferGetBaseAddress(buffer));
    auto destinationRowBytes = CVPixelBufferGetBytesPerRow(buffer);

    // Core Video may pad destination rows. Copy only active BGRA pixels and advance
    // source and destination independently to preserve both row-stride contracts.
    for (auto y = 0; y < height; y++)
    {
        auto sourceRow = bgra + y * rowBytes;
        auto destinationRow = destination + y * destinationRowBytes;
        std::memcpy(destinationRow, sourceRow, static_cast<size_t>(width * 4));
    }
    CVPixelBufferUnlockBaseAddress(buffer, 0);
    return buffer;
}

} // namespace DepthAnythingV2
