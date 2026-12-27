using System.IO;
using UnityEditor;
using UnityEditor.Build;

namespace DepthAnythingV2.CoreML.Editor
{

internal sealed class ModelBuildProcessor : BuildPlayerProcessor
{
    // The model is an .mlpackage directory. Core ML ignores the .meta files Unity
    // places inside it, so the whole directory is copied as is.
    const string ModelPackagePath =
        "Runtime/Models/DepthAnythingV2SmallF16INT8.mlpackage";
    const string ModelStreamingAssetsPath =
        "Models/DepthAnythingV2SmallF16INT8.mlpackage";

    public override void PrepareForBuild(BuildPlayerContext buildPlayerContext)
    {
        // Other platforms compile the package but cannot run the model.
        var target = buildPlayerContext.BuildPlayerOptions.target;
        if (target != BuildTarget.StandaloneOSX && target != BuildTarget.iOS) return;

        var package = UnityEditor.PackageManager.PackageInfo.FindForAssembly(
            typeof(ModelBuildProcessor).Assembly
        );
        var sourcePath = Path.Combine(package.resolvedPath, ModelPackagePath);
        buildPlayerContext.AddAdditionalPathToStreamingAssets(
            sourcePath,
            ModelStreamingAssetsPath
        );
    }
}

} // namespace DepthAnythingV2.CoreML.Editor
