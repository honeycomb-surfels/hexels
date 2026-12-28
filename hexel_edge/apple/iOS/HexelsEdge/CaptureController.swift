@preconcurrency import ARKit
import AVFoundation
import Combine
import Darwin
import Foundation
import HexelsMetal
import UIKit
import simd

@MainActor
final class CaptureController: ObservableObject {
    let session = ARSession()
    @Published private(set) var isPreviewing = false
    @Published private(set) var isPaused = false
    @Published private(set) var isCapturing = false
    @Published private(set) var isProcessing = false
    @Published private(set) var status = "Scan a small, static, well-lit scene."
    @Published private(set) var tracking = "Not running"
    @Published private(set) var permissionStatus = "Not requested"
    @Published private(set) var guidance = "Move sideways and around the scene. Avoid people and reflections."
    @Published private(set) var guide = CaptureGuide()
    @Published private(set) var frameCount = 0
    @Published private(set) var pointCount = 0
    @Published private(set) var supportsDepth = false
    @Published private(set) var preparedBundleURL: URL?
    @Published private(set) var capturedMeshURL: URL?
    @Published private(set) var error: String?
    @Published private(set) var settings = CaptureSettings()
    @Published private(set) var translationSpan: Float = 0
    @Published private(set) var overlap: Float?
    var maxFrames: Int { settings.maxFrames }
    var acceptedFrameCount: Int { frameCount }
    var depthAvailable: Bool { supportsDepth }
    var isRecording: Bool { isCapturing }
    var isFinishing: Bool { isProcessing }
    var canFinish: Bool { isCapturing && !isProcessing && frameCount >= 12 && pointCount >= 64 && translationSpan >= 0.12 }
    private var bridge: CaptureSessionBridge?
    private var generation = UUID()
    private var observers: [AnyCancellable] = []
    private var previousIdleTimer: Bool?
    private var isStarting = false
    private var rotation: CaptureRotation = .clockwise

    static var hdFormat: ARConfiguration.VideoFormat? {
        ARWorldTrackingConfiguration.supportedVideoFormats.first { format in
            let size = format.imageResolution
            guard size.width == 1920, size.height >= 1080, size.height <= 1440,
                  format.framesPerSecond == 30 else { return false }
            if #available(iOS 26.0, *) { return format.defaultColorSpace == .sRGB }
            return true
        }
    }

    static var walkthroughFormat: ARConfiguration.VideoFormat? {
        func supported(_ format: ARConfiguration.VideoFormat) -> Bool {
            guard format.imageResolution.width == 3840, format.imageResolution.height == 2160,
                  format.framesPerSecond == 30 else { return false }
            if #available(iOS 26.0, *) { return format.defaultColorSpace == .sRGB }
            return true
        }
        if let recommended = ARWorldTrackingConfiguration.recommendedVideoFormatFor4KResolution, supported(recommended) {
            return recommended
        }
        return ARWorldTrackingConfiguration.supportedVideoFormats.first(where: supported)
    }

    init() {
        observers.append(NotificationCenter.default.publisher(for: UIApplication.didEnterBackgroundNotification).sink { [weak self] _ in
            Task { @MainActor [weak self] in self?.cameraInterrupted() }
        })
        observers.append(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification).sink { [weak self] _ in
            Task { @MainActor [weak self] in self?.interrupt("Capture cancelled after an OS memory warning. Use fewer views or 640 pixels.") }
        })
    }

    func updateRotation(_ value: CaptureRotation) {
        rotation = value
        bridge?.updateRotation(value)
    }

    func confirmDiscard(_ presented: Bool) {
        bridge?.confirmDiscard(presented)
    }

    /// Compose the shot before recording. No recorder, mesh or file exists yet.
    func preview() async {
        guard !isPreviewing, !isCapturing, !isProcessing, !isStarting else { return }
        let token = UUID(); generation = token; error = nil
        isStarting = true
        defer { if generation == token { isStarting = false } }
        do {
            guard ARWorldTrackingConfiguration.isSupported else { throw HexelsError.unavailable("AR world tracking is unavailable on this device") }
            let authorization = AVCaptureDevice.authorizationStatus(for: .video)
            let allowed: Bool
            if authorization == .notDetermined { allowed = await AVCaptureDevice.requestAccess(for:.video) }
            else { allowed = authorization == .authorized }
            guard generation == token, !Task.isCancelled else { return }
            permissionStatus = allowed ? "Granted" : "Denied"
            guard allowed else { throw HexelsError.unavailable("Camera access is required for guided capture. Enable it in Settings to scan.") }
            guard UIApplication.shared.applicationState == .active else { return }
            guard PlatformDeviceState.capabilities().availableMemoryMiB >= 256 else {
                throw HexelsError.resourceLimit("Close other apps to free memory before opening the camera.")
            }
            let config = ARWorldTrackingConfiguration()
            config.videoHDRAllowed = false
            session.run(config, options: [.resetTracking, .removeExistingAnchors])
            isPreviewing = true
        } catch { self.error = error.localizedDescription }
    }

    func start(settings requested: CaptureSettings) {
        guard isPreviewing, !isCapturing, !isProcessing, !isStarting, UIApplication.shared.applicationState == .active else { return }
        let token = UUID(); generation = token; error = nil
        do {
            settings = try requested.validated()
            let capabilities = PlatformDeviceState.capabilities()
            settings.maxSeeds = min(settings.maxSeeds, capabilities.maxPrimitiveCount)
            settings.rotation = rotation
            let requiredHeadroom = settings.isWalkthrough ? 384.0 : 256.0
            guard capabilities.availableMemoryMiB >= requiredHeadroom else {
                throw HexelsError.resourceLimit("Close other apps or select a lower image detail before scanning.")
            }
            let config = ARWorldTrackingConfiguration()
            config.worldAlignment = .gravity
            config.isAutoFocusEnabled = true
            config.videoHDRAllowed = false
            supportsDepth = ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
            if supportsDepth { config.frameSemantics.insert(.sceneDepth) }
            if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) { config.sceneReconstruction = .mesh }
            // Prefer the smallest 30 fps format that preserves the requested detail.
            let formats = ARWorldTrackingConfiguration.supportedVideoFormats.filter {
                let edge = max($0.imageResolution.width, $0.imageResolution.height)
                guard $0.framesPerSecond == 30, edge >= CGFloat(settings.longEdge), edge <= 2048 else { return false }
                if #available(iOS 26.0, *) { return $0.defaultColorSpace == .sRGB }
                return true
            }
            if settings.isWalkthrough {
                guard let format = Self.walkthroughFormat else { throw HexelsError.unavailable("This device has no compatible SDR 4K tracking format") }
                config.videoFormat = format
            } else if settings.longEdge == 1920 {
                guard let format = Self.hdFormat else { throw HexelsError.unavailable("Choose a lower camera resolution on this device.") }
                config.videoFormat = format
            } else if let format = formats.sorted(by: { $0.imageResolution.width*$0.imageResolution.height < $1.imageResolution.width*$1.imageResolution.height }).first {
                config.videoFormat = format
            }
            let recorder = try CaptureSessionBridge(settings:settings, progress: { [weak self] progress in
                Task { @MainActor [weak self] in
                    guard let self, self.generation == token, self.isCapturing, !self.isPaused, progress.frames >= self.frameCount else { return }
                    if progress.frames > self.frameCount, let bridge = self.bridge { self.guide = bridge.latestGuide }
                    self.frameCount = progress.frames; self.pointCount = progress.points; self.translationSpan = progress.span
                    self.tracking = progress.tracking; self.guidance = progress.guidance
                    self.overlap = progress.overlap
                    self.status = "\(progress.frames)/\(self.settings.maxFrames) views saved privately"
                }
            }, interrupted: { [weak self] in
                Task { @MainActor [weak self] in
                    guard let self, self.generation == token else { return }
                    self.cameraInterrupted()
                }
            }, failure: { [weak self] message in
                Task { @MainActor [weak self] in
                    guard let self, self.generation == token else { return }
                    self.interrupt(message)
                }
            })
            // Stop the preview before attaching the recorder. Old preview
            // frames have no place in the new tracking coordinate system.
            session.pause()
            bridge = recorder
            session.delegateQueue = recorder.delegateQueue
            session.delegate = recorder
            frameCount = 0; pointCount = 0; translationSpan = 0; preparedBundleURL = nil; capturedMeshURL = nil
            guide = CaptureGuide(); overlap = nil
            previousIdleTimer = UIApplication.shared.isIdleTimerDisabled; UIApplication.shared.isIdleTimerDisabled = true
            isPreviewing = false; isPaused = false; isCapturing = true; tracking = "Initializing"
            status = "Finding tracking features…"
            guidance = settings.isWalkthrough ? "Start in a doorway. Capture both sides as you move through the rooms, then return to the start." :
                (supportsDepth ? "Move slowly around a small static scene. Keep overlap between views." : "Use textured surfaces and sideways motion for tracked points.")
            session.run(config,options:[.resetTracking,.removeExistingAnchors])
        } catch { self.error = error.localizedDescription; status = error.localizedDescription }
    }

    func finish() async throws -> URL {
        guard canFinish, let bridge else { throw HexelsError.invalid("Capture at least 12 translated views and 64 valid seed cells before finishing") }
        let token = generation
        isProcessing = true; isCapturing = false; session.pause(); bridge.stopAccepting()
        session.delegate = nil
        guide = CaptureGuide()
        status = supportsDepth ? "Checking your views and saving the scene on this device." :
            "Checking for depth between views and saving the scene on this device."
        defer { if generation == token { isProcessing = false }; restoreIdleTimer() }
        do {
            let result = try await withTaskCancellationHandler(operation: { try await bridge.finish() }, onCancel: { bridge.cancel() })
            guard generation == token, !Task.isCancelled else { bridge.cancel(); throw CancellationError() }
            self.bridge = nil
            preparedBundleURL = result.bundle; capturedMeshURL = result.mesh
            status = "Local scene ready. Captured ARKit surface and trained Hexels are separate representations."
            return result.bundle
        } catch {
            bridge.cancel()
            if generation == token { self.bridge = nil; self.error = error.localizedDescription; status = error.localizedDescription }
            throw error
        }
    }

    func cancel() {
        generation = UUID(); session.pause(); session.delegate = nil; bridge?.cancel(); bridge = nil
        guide = CaptureGuide()
        isPreviewing = false; isPaused = false; isCapturing = false; isProcessing = false; isStarting = false; tracking = "Stopped"
        status = "Capture cancelled. Incomplete local capture data is removed."
        restoreIdleTimer()
    }
    private func cameraInterrupted() {
        guard !isProcessing else { return }
        if canFinish {
            // Do not combine cameras from different AR tracking origins.
            session.pause(); bridge?.stopAccepting(); restoreIdleTimer()
            isPaused = true; tracking = "Paused"
            guidance = "Camera paused. Build with the views you saved or close to start over."
        } else if isCapturing {
            interrupt("Tracking was interrupted before there were enough views. Start a new scan.")
        } else if isPreviewing || isStarting { cancel() }
    }
    private func interrupt(_ message: String) {
        guard isPreviewing || isCapturing || isProcessing || isStarting else { return }
        cancel(); error = message; status = message
    }
    private func restoreIdleTimer() {
        if let previousIdleTimer { UIApplication.shared.isIdleTimerDisabled = previousIdleTimer; self.previousIdleTimer = nil }
    }
}

private struct CaptureProgress: Sendable {
    let frames: Int
    let points: Int
    let span: Float
    let tracking: String
    let guidance: String
    let overlap: Float?
}

/// A quick AR callback queue admits at most one payload to one processing queue.
/// Lock protects admission/cancellation only; recorder work never runs under it.
private final class CaptureSessionBridge: NSObject, ARSessionDelegate, @unchecked Sendable {
    let delegateQueue = DispatchQueue(label:"HexelsEdge.capture.delegate",qos:.userInitiated)
    private let processingQueue = DispatchQueue(label:"HexelsEdge.capture.processing",qos:.userInitiated)
    private let lock = NSLock()
    private let recorder: CaptureBundleRecorder
    private let progress: @Sendable (CaptureProgress) -> Void
    private let interrupted: @Sendable () -> Void
    private let failure: @Sendable (String) -> Void
    private var accepting = true, cancelled = false, busy = false
    private var count = 0, points = 0
    private var span: Float = 0
    // Read on demand so a busy UI cannot queue copies of previous clouds.
    private var guide = CaptureGuide()
    var latestGuide: CaptureGuide { lock.withLock { guide } }
    private var nextCandidate = -Double.infinity
    private var previousFrame: (pose: simd_float4x4, timestamp: TimeInterval)? // Delegate queue only.
    private var orientationMatches = true
    private var confirmingDiscard = false
    private var lastGuidance = -Double.infinity
    private var anchors: [UUID: ARMeshAnchor] = [:] // Delegate queue only; bounded below.
    private var droppedMeshes = 0

    init(settings: CaptureSettings, progress: @escaping @Sendable (CaptureProgress) -> Void,
         interrupted: @escaping @Sendable () -> Void,
         failure: @escaping @Sendable (String) -> Void) throws {
        recorder = try CaptureBundleRecorder(settings:settings)
        self.progress = progress; self.interrupted = interrupted; self.failure = failure
        super.init()
    }
    func stopAccepting() { lock.withLock { accepting = false } }
    func updateRotation(_ rotation: CaptureRotation) {
        lock.withLock { orientationMatches = recorder.settings.rotation == rotation }
    }
    func confirmDiscard(_ presented: Bool) {
        lock.withLock { confirmingDiscard = presented }
    }
    func cancel() {
        lock.withLock { accepting = false; cancelled = true; guide = CaptureGuide() }
        processingQueue.async { self.recorder.cancel() }
    }
    private var isCancelled: Bool { lock.withLock { cancelled } }

    private enum Decision {
        case consider(CaptureGuide), skip, advise(String)
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        var tracking: String
        var advice = "Add light or find a surface with more detail."
        switch frame.camera.trackingState {
        case .normal: tracking = "Normal"
        case .notAvailable: tracking = "Unavailable"
        case .limited(let reason):
            switch reason {
            case .initializing: tracking = "Initializing"; advice = "Move gently from side to side to start tracking."
            case .excessiveMotion: tracking = "Too fast"; advice = "Slow down and hold the camera steady."
            case .insufficientFeatures: tracking = "Too few features"
            case .relocalizing: tracking = "Finding position"; advice = "Return to a view you already captured."
            @unknown default: tracking = "Limited"
            }
        }
        let pose = frame.camera.transform
        let cvPose = CaptureGeometry.cvCameraToWorld(arCameraToWorld: pose)
        let previous = previousFrame
        previousFrame = tracking == "Normal" ? (cvPose, frame.timestamp) : nil
        let decision: Decision = lock.withLock {
            guard accepting, !cancelled, !confirmingDiscard, count < recorder.settings.maxFrames else { return .skip }
            let announce = frame.timestamp-lastGuidance >= 0.5
            if !orientationMatches {
                tracking = "Rotated"
                advice = "Turn the device back to its starting orientation."
            }
            guard tracking == "Normal" else {
                guard announce else { return .skip }
                lastGuidance = frame.timestamp
                return .advise(advice)
            }
            guard !busy, frame.timestamp >= nextCandidate else { return .skip }
            lastGuidance = frame.timestamp
            nextCandidate = frame.timestamp + (recorder.settings.isWalkthrough ? 0.65 : 0.45)
            return .consider(guide)
        }
        let latest: CaptureGuide
        switch decision {
        case .skip: return
        case .advise(let note):
            publish(tracking: tracking, guidance: note)
            return
        case .consider(let guide): latest = guide
        }
        let k = frame.camera.intrinsics
        let intrinsics = SIMD4(k[0,0], k[1,1], k[2,0], k[2,1])
        let size = SIMD2(CVPixelBufferGetWidth(frame.capturedImage), CVPixelBufferGetHeight(frame.capturedImage))
        let overlap = latest.overlap(pose: cvPose, intrinsics: intrinsics, size: size)
        if let overlap, overlap < 0.25 {
            publish(tracking: "Low overlap", guidance: "Move back until more of the last view is visible.", overlap: overlap)
            return
        }
        if let note = latest.motionAdvice(pose: cvPose, settings: recorder.settings) {
            publish(tracking: tracking, guidance: note, overlap: overlap)
            return
        }
        let features = frame.rawFeaturePoints?.points ?? []
        if let previous, CapturePixels.likelyMotionBlur(
            previous: previous.pose, current: cvPose, interval: frame.timestamp - previous.timestamp,
            exposure: frame.camera.exposureDuration, intrinsics: intrinsics, size: size,
            longEdge: recorder.settings.longEdge, points: features
        ) {
            nextCandidate = frame.timestamp + 0.15
            publish(tracking: "Too fast", guidance: "Pause briefly or add light for a sharper view.", overlap: overlap)
            return
        }
        let admitted = lock.withLock {
            guard accepting, !cancelled, !confirmingDiscard, orientationMatches else { return false }
            busy = true
            return true
        }
        guard admitted else { return }
        let inverseView = frame.camera.viewMatrix(for:.landscapeRight).inverse
        var orientationError: Float = 0
        for column in 0..<4 { for row in 0..<4 { orientationError = max(orientationError,abs(inverseView[column][row]-pose[column][row])) } }
        let payload = CapturePayload(color:frame.capturedImage,depth:frame.sceneDepth?.depthMap,confidence:frame.sceneDepth?.confidenceMap,
            intrinsics:frame.camera.intrinsics,arCameraToWorld:pose,timestamp:frame.timestamp,
            featurePoints:frame.sceneDepth == nil ? Array(features.prefix(20_000)) : [],landscapePoseError:orientationError)
        processingQueue.async {
            guard !self.isCancelled else { return }
            if let issue = CapturePixels.issue(payload.color) {
                self.lock.withLock { self.busy = false }
                self.publish(tracking: "Waiting", guidance: issue.rawValue, overlap: overlap)
                return
            }
            do {
                try autoreleasepool { try self.recorder.ingest(payload) }
                let guidance = self.recorder.guide.advice(settings: self.recorder.settings, canFinish: self.recorder.canFinish)
                let span = self.recorder.translationSpan
                self.lock.withLock {
                    self.busy = false
                    self.count = self.recorder.frameCount
                    self.points = self.recorder.pointCount
                    self.span = span
                    if self.accepting { self.guide = self.recorder.guide }
                }
                if !self.isCancelled { self.publish(tracking: "Normal", guidance: guidance, overlap: overlap) }
            } catch { self.lock.withLock { self.busy = false; self.accepting = false }; self.failure(error.localizedDescription) }
        }
    }
    private func publish(tracking: String, guidance: String, overlap: Float? = nil) {
        let value = lock.withLock { CaptureProgress(frames:count,points:points,span:span,tracking:tracking,guidance:guidance,overlap:overlap) }
        progress(value)
    }
    func session(_ session: ARSession, didAdd anchors: [ARAnchor]) { updateMeshes(anchors) }
    func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) { updateMeshes(anchors) }
    func session(_ session: ARSession, didRemove anchors: [ARAnchor]) { for anchor in anchors { self.anchors.removeValue(forKey:anchor.identifier) } }
    private func updateMeshes(_ values: [ARAnchor]) {
        guard lock.withLock({ accepting && !cancelled }) else { return }
        for case let anchor as ARMeshAnchor in values {
            let geometry = anchor.geometry
            guard geometry.vertices.format == .float3, geometry.faces.indexCountPerPrimitive == 3,
                  [2,4].contains(geometry.faces.bytesPerIndex), geometry.vertices.count > 0, geometry.faces.count > 0,
                  geometry.vertices.count <= 250_000, geometry.faces.count <= 500_000 else { droppedMeshes += 1; continue }
            let bytes = geometry.vertices.buffer.length+geometry.faces.buffer.length
            let others = anchors.filter { $0.key != anchor.identifier }.values
            let otherBytes = others.reduce(0) { $0+$1.geometry.vertices.buffer.length+$1.geometry.faces.buffer.length }
            let otherVertices = others.reduce(0) { $0+$1.geometry.vertices.count }
            let otherFaces = others.reduce(0) { $0+$1.geometry.faces.count }
            guard anchors[anchor.identifier] != nil || anchors.count < 96, bytes+otherBytes <= 32*1_048_576,
                  geometry.vertices.count+otherVertices <= 250_000, geometry.faces.count+otherFaces <= 500_000 else { droppedMeshes += 1; continue }
            anchors[anchor.identifier] = anchor
        }
    }
    func session(_ session: ARSession, didFailWithError error: Error) { failure("AR capture failed: \(error.localizedDescription)") }
    func sessionWasInterrupted(_ session: ARSession) { interrupted() }

    func finish() async throws -> (bundle: URL, mesh: URL?) {
        try await withCheckedThrowingContinuation { continuation in
            delegateQueue.async {
                if self.isCancelled { continuation.resume(throwing:CancellationError()); return }
                let meshes = self.anchors.sorted { $0.key.uuidString < $1.key.uuidString }.map { _,anchor in
                    let geometry = anchor.geometry
                    return CapturedMeshBuffers(vertices:Data(bytes:geometry.vertices.buffer.contents(),count:geometry.vertices.buffer.length),
                        vertexCount:geometry.vertices.count,vertexStride:geometry.vertices.stride,vertexOffset:geometry.vertices.offset,
                        indices:Data(bytes:geometry.faces.buffer.contents(),count:geometry.faces.buffer.length),triangleCount:geometry.faces.count,
                        indexBytes:geometry.faces.bytesPerIndex,transform:anchor.transform)
                }
                let dropped = self.droppedMeshes
                self.processingQueue.async {
                    do {
                        guard !self.isCancelled else { throw CancellationError() }
                        let result = try autoreleasepool {
                            try self.recorder.finish(meshes: meshes, droppedMeshes: dropped, canMeasureStereo: {
                                PlatformDeviceState.canReconstruct(maxSeeds: self.recorder.settings.maxSeeds)
                            }, isCancelled: { self.isCancelled })
                        }
                        guard !self.isCancelled else { self.recorder.cancel(); throw CancellationError() }
                        continuation.resume(returning:result)
                    } catch { self.recorder.cancel(); continuation.resume(throwing:error) }
                }
            }
        }
    }
}
