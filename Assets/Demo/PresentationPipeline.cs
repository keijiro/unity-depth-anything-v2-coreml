using System.Collections.Generic;
using DepthAnythingV2.CoreML;
using UnityEngine;

namespace DepthAnythingV2.Demo {

[RequireComponent(typeof(DepthEstimator))]
public sealed class PresentationPipeline : MonoBehaviour
{
    const int MaxQueuedFrameCount = 16;
    const long MaxQueuedFrameBytes = 64 * 1024 * 1024;
    const string LockStepSyncPreferenceKey = "DepthAnythingV2.LockStepSync";

    sealed class QueuedFrame
    {
        public ulong Sequence { get; }
        public RenderTexture Snapshot { get; }
        public double FrameInterval { get; }
        public long ByteCount { get; }

        public QueuedFrame(
            ulong sequence,
            RenderTexture snapshot,
            double frameInterval
        )
        {
            Sequence = sequence;
            Snapshot = snapshot;
            FrameInterval = frameInterval;
            ByteCount = (long)snapshot.width * snapshot.height * 4;
        }
    }

    readonly List<QueuedFrame> _presentationQueue = new();
    readonly PresentationScheduler _presentationScheduler = new();
    DepthEstimator _estimator;
    OutputDisplay _display;
    QueuedFrame _submittedBoundary;
    RenderTexture _submittedOutput;
    ulong _submittedOutputVersion;
    ulong _nextSequence;
    long _queuedFrameBytes;
    bool _lockStepSync;
    string _handledInferenceError;

    internal bool LockStepSync => _lockStepSync;
    internal ComputeUnits ComputeUnits => _estimator.ComputeUnits;
    internal string LastError => _estimator?.LastError;
    internal double InferenceTime => _estimator?.InferenceTime ?? 0;

    internal void Initialize(OutputDisplay display)
    {
        _estimator = GetComponent<DepthEstimator>();
        _display = display;
        _handledInferenceError = null;
        _lockStepSync = PlayerPrefs.GetInt(
            LockStepSyncPreferenceKey,
            1
        ) != 0;
        ResetPresentation();
    }

    internal void Release()
    {
        ResetPresentation();
        _estimator = null;
        _display = null;
    }

    internal void SetLockStepSync(bool enabled)
    {
        _lockStepSync = enabled;
        PlayerPrefs.SetInt(LockStepSyncPreferenceKey, enabled ? 1 : 0);
        PlayerPrefs.Save();
        ResetSynchronization();
    }

    internal void SetComputeUnits(ComputeUnits units)
    {
        if (_estimator.ComputeUnits == units) return;
        ResetSynchronization();

        // DepthEstimator reads ComputeUnits only when OnEnable creates the Core ML
        // model, so restart it to load the model on the newly selected units.
        _estimator.enabled = false;
        _estimator.ComputeUnits = units;
        _estimator.enabled = true;
    }

    internal void Enqueue(SourceFrame source)
    {
        var texture = source.Texture;
        if (texture == null || texture.width <= 0 || texture.height <= 0) return;
        if (_presentationQueue.Count > 0)
        {
            var previous = _presentationQueue[^1].Snapshot;
            if (previous.width != texture.width || previous.height != texture.height)
                ResetSynchronization();
        }

        var snapshot = new RenderTexture(
            texture.width,
            texture.height,
            0,
            RenderTextureFormat.ARGB32,
            RenderTextureReadWrite.sRGB
        )
        {
            name = $"Depth Anything V2 Queued Input {_nextSequence}",
            filterMode = FilterMode.Bilinear,
            wrapMode = TextureWrapMode.Clamp
        };
        snapshot.Create();

        // The source textures are mutable camera/video surfaces. A private copy
        // makes the queued color immutable and gives presentation and inference the
        // exact same frame even when the source advances asynchronously.
        Graphics.Blit(texture, snapshot);

        var frame = new QueuedFrame(
            _nextSequence++,
            snapshot,
            source.FrameInterval
        );
        _presentationQueue.Add(frame);
        _queuedFrameBytes += frame.ByteCount;
        PrunePresentationQueue();
    }

    internal void Tick()
    {
        if (HandleInferenceError()) return;

        // OutputVersion advances when the package queues the matching output blit.
        // Copying the depth map afterwards is ordered behind that blit on Unity's
        // graphics stream, so no CPU/GPU stall is needed here.
        if (_submittedBoundary != null &&
            !_presentationScheduler.BoundaryComplete &&
            _estimator.OutputVersion != _submittedOutputVersion)
            _presentationScheduler.MarkBoundaryComplete();

        if (_lockStepSync)
            AdvanceLockStepPresentation();
        else
            AdvanceContinuousPresentation();

        TrySubmitBoundary();
        PrunePresentationQueue();
    }

    internal void ResetSynchronization()
    {
        _estimator?.Reset();
        ResetPresentation();
        ClearTexture(_estimator?.Output);
        _display?.Clear();
    }

    bool HandleInferenceError()
    {
        var error = _estimator?.LastError;
        if (string.IsNullOrEmpty(error))
        {
            _handledInferenceError = null;
            return false;
        }
        if (_submittedBoundary == null || error == _handledInferenceError) return false;

        _handledInferenceError = error;
        ResetSynchronization();
        return true;
    }

    void AdvanceContinuousPresentation()
    {
        if (_submittedBoundary == null) return;

        if (_presentationScheduler.ShouldPresentFirst)
            PresentFrame(_submittedBoundary, true);
        else if (_presentationScheduler.ShouldAdvance(Time.unscaledTimeAsDouble))
            PresentNextFrame();

        if (_presentationScheduler.ShouldCompleteBoundary)
            CompleteBoundary();
    }

    void AdvanceLockStepPresentation()
    {
        if (_submittedBoundary == null ||
            !_presentationScheduler.BoundaryComplete)
            return;

        PresentFrame(_submittedBoundary, false);
        CompleteBoundary();
    }

    void PresentNextFrame()
    {
        foreach (var frame in _presentationQueue)
        {
            if (frame.Sequence <= _presentationScheduler.PresentedSequence ||
                frame.Sequence > _submittedBoundary.Sequence)
                continue;
            PresentFrame(frame, false);
            return;
        }
    }

    void PresentFrame(QueuedFrame frame, bool firstFrame)
    {
        _display.PresentColor(frame.Snapshot);
        _presentationScheduler.Present(
            frame.Sequence,
            Time.unscaledTimeAsDouble,
            frame.FrameInterval,
            firstFrame
        );
        ReleasePresentedFrames();
    }

    void CompleteBoundary()
    {
        // Preserve the finished depth map before a later submission can reuse the
        // output texture.
        _display.PresentDepth(_submittedOutput);
        var completedSequence = _presentationScheduler.CompleteBoundary();
        _submittedBoundary = null;
        _submittedOutput = null;
        ReleaseFramesThrough(completedSequence);
    }

    void TrySubmitBoundary()
    {
        if (_submittedBoundary != null || _presentationQueue.Count == 0) return;

        var frame = _presentationQueue[^1];
        if (!_estimator.Process(frame.Snapshot)) return;

        var output = _estimator.Output;
        if (output == null) return;
        _submittedBoundary = frame;
        _submittedOutput = output;
        _submittedOutputVersion = _estimator.OutputVersion;
        _presentationScheduler.SubmitBoundary(frame.Sequence);

        if (_presentationScheduler.ShouldPresentFirst)
            PresentFrame(frame, true);
        if (_lockStepSync)
            DiscardLockStepIntermediateFrames();
    }

    void PrunePresentationQueue()
    {
        // Boundary and latest frames are the two synchronization anchors. When
        // both must survive, the queue may temporarily exceed the byte budget.
        while (_presentationQueue.Count > MaxQueuedFrameCount ||
               _queuedFrameBytes > MaxQueuedFrameBytes)
        {
            var latest = _presentationQueue[^1];
            var removeIndex = -1;
            for (var index = 0; index < _presentationQueue.Count; index++)
            {
                var frame = _presentationQueue[index];
                if (frame == _submittedBoundary || frame == latest) continue;
                removeIndex = index;
                break;
            }
            if (removeIndex < 0) break;
            ReleaseFrameAt(removeIndex);
        }
    }

    void ReleasePresentedFrames()
    {
        for (var index = _presentationQueue.Count - 1; index >= 0; index--)
        {
            var frame = _presentationQueue[index];
            if (!_presentationScheduler.HasPresentedFrame ||
                frame.Sequence > _presentationScheduler.PresentedSequence ||
                frame == _submittedBoundary)
                continue;
            ReleaseFrameAt(index);
        }
    }

    void ReleaseFramesThrough(ulong sequence)
    {
        for (var index = _presentationQueue.Count - 1; index >= 0; index--)
        {
            if (_presentationQueue[index].Sequence <= sequence)
                ReleaseFrameAt(index);
        }
    }

    void DiscardLockStepIntermediateFrames()
    {
        var latest = _presentationQueue[^1];
        for (var index = _presentationQueue.Count - 1; index >= 0; index--)
        {
            var frame = _presentationQueue[index];
            if (frame == _submittedBoundary || frame == latest) continue;
            ReleaseFrameAt(index);
        }
    }

    void ReleaseFrameAt(int index)
    {
        var frame = _presentationQueue[index];
        _queuedFrameBytes -= frame.ByteCount;

        // The blit in Enqueue leaves the latest snapshot bound as the active target.
        if (RenderTexture.active == frame.Snapshot) RenderTexture.active = null;
        frame.Snapshot.Release();
        Destroy(frame.Snapshot);
        _presentationQueue.RemoveAt(index);
    }

    void ResetPresentation()
    {
        for (var index = _presentationQueue.Count - 1; index >= 0; index--)
            ReleaseFrameAt(index);
        _submittedBoundary = null;
        _submittedOutput = null;
        _submittedOutputVersion = 0;
        _nextSequence = 0;
        _queuedFrameBytes = 0;
        _presentationScheduler.Reset(_lockStepSync);
    }

    static void ClearTexture(RenderTexture texture)
    {
        if (texture == null) return;
        var previous = RenderTexture.active;
        RenderTexture.active = texture;
        GL.Clear(false, true, Color.clear);
        RenderTexture.active = previous;
    }
}

} // namespace DepthAnythingV2.Demo
