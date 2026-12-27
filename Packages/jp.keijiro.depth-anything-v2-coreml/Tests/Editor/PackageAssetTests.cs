using System.IO;
using System.Linq;
using System.Security.Cryptography;
using NUnit.Framework;
using UnityEditor;
using UnityEditor.Rendering;
using UnityEngine;
using PackageInfo = UnityEditor.PackageManager.PackageInfo;
#if UNITY_6000_7_OR_NEWER
using Unity.Scripting.LifecycleManagement;
#endif

namespace DepthAnythingV2.CoreML.Tests.Editor
{

// ModelFiles is a constant table that nothing mutates, so there is no state for
// Unity to reset between Play Mode sessions.
#if UNITY_6000_7_OR_NEWER
[NoAutoStaticsCleanup]
#endif
public sealed class PackageAssetTests
{
    const string PackagePath = "Packages/jp.keijiro.depth-anything-v2-coreml";
    const string PreprocessShaderPath = PackagePath + "/Runtime/Shaders/Preprocess.shader";
    const string OutputShaderPath = PackagePath + "/Runtime/Shaders/Output.shader";
    const string PluginPath =
        PackagePath + "/Runtime/Plugins/macOS/DepthAnythingV2Plugin.bundle";
    const string IOSPluginPath =
        PackagePath + "/Runtime/Plugins/iOS/libDepthAnythingV2Plugin.a";
    const string ModelPackagePath =
        "Runtime/Models/DepthAnythingV2SmallF16INT8.mlpackage";

    // An .mlpackage is a directory that also receives Unity's .meta files, so the
    // digests cover each Core ML file. They match the files published by Apple.
    static readonly (string path, string sha256)[] ModelFiles =
    {
        (
            "Manifest.json",
            "4b0fe646aab84e5a50d0f75e4ec7c68f0a0552c917856eaeb9b56376f43adcbb"
        ),
        (
            "Data/com.apple.CoreML/model.mlmodel",
            "9fa7a0f68615638a8f2d25ba79d323cf3ac70b8fe1f69a3a9c7b43b022a3cacd"
        ),
        (
            "Data/com.apple.CoreML/weights/weight.bin",
            "a8b775b4f0f1f843d6d7252eb4487ad2ebbcbcf7e35f3ddab3d98f030b9cbeb5"
        )
    };

    [TestCase(PreprocessShaderPath)]
    [TestCase(OutputShaderPath)]
    public void ShaderCompilesWithoutErrors(string path)
    {
        var shader = LoadAsset<Shader>(path);
        var errors = ShaderUtil.GetShaderMessages(shader)
            .Where(message => message.severity == ShaderCompilerMessageSeverity.Error)
            .Select(message => message.message)
            .ToArray();
        Assert.That(errors, Is.Empty, string.Join("\n", errors));
    }

    [Test]
    public void NativePluginImporterTargetsMacOS()
    {
        var importer = AssetImporter.GetAtPath(PluginPath) as PluginImporter;
        Assert.That(importer, Is.Not.Null);
        Assert.That(importer.GetCompatibleWithAnyPlatform(), Is.False);
        Assert.That(importer.GetCompatibleWithEditor(), Is.True);
        Assert.That(
            importer.GetCompatibleWithPlatform(BuildTarget.StandaloneOSX),
            Is.True
        );
    }

    [Test]
    public void NativePluginImporterTargetsIOS()
    {
        var importer = AssetImporter.GetAtPath(IOSPluginPath) as PluginImporter;
        Assert.That(importer, Is.Not.Null);
        Assert.That(importer.GetCompatibleWithAnyPlatform(), Is.False);
        Assert.That(importer.GetCompatibleWithEditor(), Is.False);
        Assert.That(importer.GetCompatibleWithPlatform(BuildTarget.iOS), Is.True);

        var frameworks = importer
            .GetPlatformData(BuildTarget.iOS, "FrameworkDependencies")
            .Split(';', System.StringSplitOptions.RemoveEmptyEntries);
        Assert.That(
            frameworks,
            Is.SupersetOf(new[] { "CoreML", "CoreVideo", "IOSurface", "Metal" })
        );
    }

    [Test]
    public void ModelMatchesExpectedDigest()
    {
        var package = PackageInfo.FindForAssembly(typeof(DepthEstimator).Assembly);
        Assert.That(package, Is.Not.Null, "The Depth Anything V2 Core ML package could not be resolved.");
        var root = Path.Combine(package.resolvedPath, ModelPackagePath);
        Assert.That(Directory.Exists(root), Is.True, $"The Depth Anything V2 model is missing: {root}");

        var files = Directory.GetFiles(root, "*", SearchOption.AllDirectories)
            .Where(path => Path.GetExtension(path) != ".meta")
            .Select(path => Path.GetRelativePath(root, path).Replace('\\', '/'));
        Assert.That(files, Is.EquivalentTo(ModelFiles.Select(file => file.path)));

        foreach (var (path, sha256) in ModelFiles)
            Assert.That(ComputeSha256(Path.Combine(root, path)), Is.EqualTo(sha256), path);
    }

    static string ComputeSha256(string path)
    {
        using var stream = File.OpenRead(path);
        using var sha256 = SHA256.Create();
        return string.Concat(sha256.ComputeHash(stream).Select(value => value.ToString("x2")));
    }

    static T LoadAsset<T>(string path) where T : Object
    {
        var asset = AssetDatabase.LoadAssetAtPath<T>(path);
        Assert.That(asset, Is.Not.Null, $"{path} could not be loaded as {typeof(T).Name}.");
        return asset;
    }
}

} // namespace DepthAnythingV2.CoreML.Tests.Editor
