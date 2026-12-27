using System;
using System.Linq;
using NUnit.Framework;
using DepthAnythingV2.CoreML;
using DepthAnythingV2.Demo;
using UnityEditor;
using UnityEditor.Rendering;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.UIElements;
using UnityEngine.Video;

namespace DepthAnythingV2.Tests {

public sealed class ProjectConfigurationTests
{
    const string MainScenePath = "Assets/Main.unity";
    const string MainUIPath = "Assets/UI/Main.uxml";
    const string PanelSettingsPath = "Assets/UI/DefaultSettings.asset";
    const string FogShaderPath = "Assets/Demo/DepthFog.shader";
    const string PackagePath = "Packages/jp.keijiro.depth-anything-v2-coreml";
    const string PreprocessShaderPath = PackagePath + "/Runtime/Shaders/Preprocess.shader";
    const string OutputShaderPath = PackagePath + "/Runtime/Shaders/Output.shader";

    [Test]
    public void MainUIHasExpectedElements()
    {
        var root = LoadAsset<VisualTreeAsset>(MainUIPath).Instantiate();
        AssertElement<DropdownField>(root, "sourceDropdown");
        AssertElement<EnumField>(root, "computeDropdown");
        AssertElement<Image>(root, "cameraImage");
        AssertElement<Image>(root, "depthImage");
        AssertElement<Image>(root, "compositeImage");
        AssertElement<Label>(root, "statusLabel");
        AssertElement<Toggle>(root, "lockStepSyncToggle");
    }

    [Test]
    public void FogShaderCompilesWithoutErrors()
    {
        var shader = LoadAsset<Shader>(FogShaderPath);
        var errors = ShaderUtil.GetShaderMessages(shader)
            .Where(message => message.severity == ShaderCompilerMessageSeverity.Error)
            .Select(message => message.message)
            .ToArray();
        Assert.That(errors, Is.Empty, string.Join("\n", errors));
    }

    [Test]
    public void MainSceneIsEnabledForBuild()
    {
        Assert.That(
            EditorBuildSettings.scenes.Any(scene =>
                scene.enabled && scene.path == MainScenePath),
            Is.True,
            $"{MainScenePath} is not enabled in the build settings."
        );
    }

    [Test]
    public void MainSceneHasCompleteDemoController()
    {
        var controller = OpenDemoController();
        var source = GetControllerReference<DemoInput>(
            controller,
            "_source"
        );
        var presentation = GetControllerReference<PresentationPipeline>(
            controller,
            "_presentation"
        );
        var display = GetControllerReference<OutputDisplay>(
            controller,
            "_display"
        );
        var view = GetControllerReference<DemoView>(controller, "_view");

        Assert.That(controller.isActiveAndEnabled, Is.True);
        Assert.That(controller.name, Is.EqualTo("Depth Anything V2 Demo"));
        Assert.That(controller.GetComponents<Component>(), Has.Length.EqualTo(2));
        Assert.That(controller.transform.childCount, Is.EqualTo(4));

        Assert.That(source.name, Is.EqualTo("Input"));
        Assert.That(source.transform.parent, Is.EqualTo(controller.transform));
        Assert.That(source.GetComponent<VideoPlayer>(), Is.Not.Null);

        Assert.That(presentation.name, Is.EqualTo("Inference"));
        Assert.That(presentation.transform.parent, Is.EqualTo(controller.transform));
        Assert.That(presentation.GetComponent<DepthEstimator>(), Is.Not.Null);
        Assert.That(presentation.GetComponent<DepthEstimator>().enabled, Is.True);

        Assert.That(display.name, Is.EqualTo("Output"));
        Assert.That(display.transform.parent, Is.EqualTo(controller.transform));

        Assert.That(view.name, Is.EqualTo("UI"));
        Assert.That(view.transform.parent, Is.EqualTo(controller.transform));
        Assert.That(view.GetComponent<PanelRenderer>(), Is.Not.Null);
    }

    [Test]
    public void DemoControllerReferencesExpectedAssets()
    {
        var controller = OpenDemoController();
        var displayComponent = GetControllerReference<OutputDisplay>(
            controller,
            "_display"
        );
        var presentation = GetControllerReference<PresentationPipeline>(
            controller,
            "_presentation"
        );
        var view = GetControllerReference<DemoView>(controller, "_view");
        var display = new SerializedObject(displayComponent);
        var panel = new SerializedObject(view.GetComponent<PanelRenderer>());
        var estimator = new SerializedObject(
            presentation.GetComponent<DepthEstimator>()
        );

        AssertAssetReference(display, "_fogShader", FogShaderPath);
        AssertAssetReference(panel, "sourceAsset", MainUIPath);
        AssertAssetReference(panel, "m_PanelSettings", PanelSettingsPath);
        AssertAssetReference(estimator, "_preprocessShader", PreprocessShaderPath);
        AssertAssetReference(estimator, "_outputShader", OutputShaderPath);
    }

    [Test]
    public void MainSceneHasActiveCamera()
    {
        var scene = EditorSceneManager.OpenScene(MainScenePath, OpenSceneMode.Single);
        var camera = scene.GetRootGameObjects()
            .SelectMany(root => root.GetComponentsInChildren<Camera>())
            .FirstOrDefault();
        Assert.That(camera, Is.Not.Null, $"{MainScenePath} has no active camera.");
    }

    [Test]
    public void MacOSPlayerSettingsMatchRuntimeRequirements()
    {
        var apis = PlayerSettings.GetGraphicsAPIs(BuildTarget.StandaloneOSX);
        Assert.That(
            EditorUserBuildSettings.activeBuildTarget,
            Is.EqualTo(BuildTarget.StandaloneOSX)
        );
        Assert.That(apis, Is.EqualTo(new[] { GraphicsDeviceType.Metal }));
        Assert.That(
            Version.TryParse(PlayerSettings.macOS.targetOSVersion, out var version) &&
            version >= new Version(14, 0),
            Is.True,
            "The macOS deployment target must be 14.0 or later."
        );
        Assert.That(PlayerSettings.macOS.cameraUsageDescription, Is.Not.Empty);
    }

    [Test]
    public void IOSPlayerSettingsMatchRuntimeRequirements()
    {
        var apis = PlayerSettings.GetGraphicsAPIs(BuildTarget.iOS);
        Assert.That(apis, Is.EqualTo(new[] { GraphicsDeviceType.Metal }));
        Assert.That(
            Version.TryParse(PlayerSettings.iOS.targetOSVersionString, out var version) &&
            version >= new Version(17, 0),
            Is.True,
            "The iOS deployment target must be 17.0 or later."
        );
        Assert.That(PlayerSettings.iOS.cameraUsageDescription, Is.Not.Empty);

        // The demo UI is laid out for a landscape display.
        Assert.That(PlayerSettings.allowedAutorotateToPortrait, Is.False);
        Assert.That(PlayerSettings.allowedAutorotateToPortraitUpsideDown, Is.False);
    }

    [Test]
    public void EditorUsesProjectRenderingConfiguration()
    {
        Assert.That(SystemInfo.graphicsDeviceType, Is.EqualTo(GraphicsDeviceType.Metal));
        Assert.That(
            GraphicsSettings.currentRenderPipeline,
            Is.InstanceOf<UniversalRenderPipelineAsset>()
        );
    }

    static DemoController OpenDemoController()
    {
        var scene = EditorSceneManager.OpenScene(MainScenePath, OpenSceneMode.Single);
        var controllers = scene.GetRootGameObjects()
            .SelectMany(root => root.GetComponentsInChildren<DemoController>(true))
            .ToArray();
        Assert.That(
            controllers,
            Has.Length.EqualTo(1),
            $"{MainScenePath} must contain exactly one Depth Anything V2 demo controller."
        );
        return controllers[0];
    }

    static T LoadAsset<T>(string path) where T : UnityEngine.Object
    {
        var asset = AssetDatabase.LoadAssetAtPath<T>(path);
        Assert.That(asset, Is.Not.Null, $"{path} could not be loaded as {typeof(T).Name}.");
        return asset;
    }

    static T GetControllerReference<T>(
        DemoController controller,
        string propertyName
    ) where T : UnityEngine.Object
    {
        var property = new SerializedObject(controller).FindProperty(propertyName);
        var reference = property?.objectReferenceValue as T;
        Assert.That(
            reference,
            Is.Not.Null,
            $"{nameof(DemoController)}.{propertyName} is not assigned."
        );
        return reference;
    }

    static void AssertElement<T>(VisualElement root, string name) where T : VisualElement
    {
        Assert.That(root.Q(name), Is.InstanceOf<T>(), $"UI element '{name}' has the wrong type.");
    }

    static void AssertAssetReference(
        SerializedObject serializedObject,
        string propertyName,
        string expectedPath
    )
    {
        var property = serializedObject.FindProperty(propertyName);
        var actualPath = property == null ? null :
            AssetDatabase.GetAssetPath(property.objectReferenceValue);
        Assert.That(
            actualPath,
            Is.EqualTo(expectedPath),
            $"{serializedObject.targetObject.GetType().Name}.{propertyName} has the wrong asset."
        );
    }
}

} // namespace DepthAnythingV2.Tests
