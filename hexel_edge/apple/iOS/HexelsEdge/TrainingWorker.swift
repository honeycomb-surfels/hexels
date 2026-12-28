import CryptoKit
import Darwin
import CoreGraphics
import Foundation
import HexelsMetal

struct TrainingPause: Error, LocalizedError {
    let reason: String
    var errorDescription: String? { reason }
}

/// One serialized trainer, bounded image cache, and local benchmark recorder.
actor TrainingWorker {
    struct Inspection: Codable, Equatable, Sendable {
        var position: Float = 0.5
        var yaw: Float = 0
        var pitch: Float = 0
        var zoom: Float = 1
        var photos = true
        var moving = false
        // The orbit can start on another part of the path before a view is pinned.
        var orbitRadius: Float?
        // Older pins have only a path position, yaw, pitch and zoom.
        var offset: CaptureCameraOffset?
    }

    enum InspectionPass: Sendable {
        case standard, motion(longEdge: Int), settled
    }

    struct RenderedView: Sendable {
        let image: CGImage
        let guided: Bool
        let camera: HexelCamera
    }

    struct Snapshot: Sendable {
        let root: URL
        let frameName: String
        let frameCount: Int
        let primitiveCount: Int
        let width: Int
        let height: Int
        let pixels: [SIMD4<Float>]
        let step: Int
        let loss: Float?
        let checkpoint: URL?
        let settings: SceneSettings
        let capabilities: DeviceCapabilities
        let importedPhotoCount: Int?
        let availableTrainingViewCount: Int
        let selectedTrainingViewCount: Int
        let sourceImageLongEdge: Int
        let effectiveImageLongEdge: Int
        let telemetry: DeviceTelemetry?
        let heldOutPSNR: Double?
        let reportURL: URL?
        let capturedSurfaceURL: URL?
        let hexelSurfaceURL: URL?
        let fusedSurfaceURL: URL?
        let previewCamera: HexelCamera
        let earlySurfaceURL: URL?
        let hasHeldOutViews: Bool
        let hasTrainingDepth: Bool
        let canRefitSeeds: Bool
        let photoQuality: PhotoQuality?
        let hasViewColors: Bool
        let detailEdge: Int?
        let nativeTileActive: Bool
        let detailPassSteps: Int
        let supportsNativeDetail: Bool
        let showingReference: Bool
        let isNovelView: Bool
        let previewRevision: Int
    }

    private var bundle: SceneBundle?
    private var trainer: MetalHexelTrainer?
    private var sceneDirectory: URL?
    private var sceneRoot: URL?
    private var capturedSurface: URL?
    private var importedPhotoCount: Int?
    private var previewIndex = 0
    private var novelCamera: HexelCamera?
    private var orbitDistance: Float?
    private var lastLoss: Float?
    private var stream: TrainingStream?
    private var visitedTraining = Set<Int>()
    private var detailFrame: (name: String, image: CaptureColorImage)?
    private var settings = SceneSettings()
    private var capabilities: DeviceCapabilities?
    private var selectedTraining: [Int] = []
    private var edge = 640
    private var detailEdge: Int?
    private var activeDetailEdge: Int?
    private var nativeRefinement: NativeRefinement?
    private var nativeTileActive = false
    private var hasTrainingDepth = false
    private var canRefitSeeds = false
    private var photoQuality: PhotoQuality?
    private var colorFit: ViewColorFit?
    private var showingReference = false
    private var telemetry: DeviceTelemetry?
    private var heldOutPSNR: Double?
    private var report: BenchmarkReport?
    private var reportDirectory: URL?
    private var reportActive = false
    private var requireUnplugged = false
    private var memoryFit = false
    private var lastReportWrite = Date.distantPast
    private var lastMemorySample = Date.distantPast
    private var lastPreviewUpdate = Date.distantPast
    private var previewPixels: [SIMD4<Float>] = []
    private var previewRevision = 0
    private var measuredSteps = 0
    private var measuredSeconds = 0.0

    private var storage: URL { URL.applicationSupportDirectory.appendingPathComponent("HexelsEdge", isDirectory: true) }
    private let nativeCropEdge = 512

    func restoreLastScene() async throws -> Snapshot? {
        try prepareSharedDocuments()
        guard let path = UserDefaults.standard.string(forKey: "lastLocalScene") else { return nil }
        return try await openMemory(path)
    }

    func openMemory(_ path: String) async throws -> Snapshot {
        let root = try MemoryLibrary.resolve(path, storage: storage)
        let metadataURL = root.appendingPathComponent("active_session.json")
        if FileManager.default.fileExists(atPath: metadataURL.path) {
            let metadata = try JSONDecoder().decode(LocalSession.self, from: Data(contentsOf: metadataURL))
            let session = try MemoryLibrary.session(metadata.directory, in: root)
            return try await open(root: root, requested: metadata.settings, session: session)
        }
        // The previous app always used every training view at original resolution.
        let legacy = try SceneBundle(url: root)
        let legacySettings = SceneSettings(preset: .high,
            imageLongEdge: legacy.frames.map { max($0.width, $0.height) }.max() ?? 640,
            trainingViewLimit: legacy.frames.filter { $0.split == "train" }.count, additionalSteps: 10_000)
        return try await open(root: root, requested: legacySettings, session: root)
    }

    func importScene(from source: URL, settings: SceneSettings = SceneSettings()) async throws -> Snapshot {
        try prepareSharedDocuments()
        let accessible = source.startAccessingSecurityScopedResource()
        defer { if accessible { source.stopAccessingSecurityScopedResource() } }
        let captureRoot = storage.appendingPathComponent("Captures").resolvingSymlinksInPath().standardizedFileURL
        let localSource = source.resolvingSymlinksInPath().standardizedFileURL
        let isPrivate = localSource.path.hasPrefix(captureRoot.path + "/") && localSource.lastPathComponent == "scene"
        try validateImportSize(source, needsCopy: !isPrivate)
        if isPrivate {
            try JSONEncoder().encode(LocalSession(settings: settings, directory: "."))
                .write(to: localSource.appendingPathComponent("active_session.json"), options: .atomic)
            let result = try await open(root: localSource, requested: settings, session: localSource)
            let relative = "Captures/" + String(localSource.path.dropFirst(captureRoot.path.count + 1))
            UserDefaults.standard.set(relative, forKey: "lastLocalScene")
            return result
        }
        var directory = storage.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: storage, withIntermediateDirectories: true)
        do {
            try FileManager.default.copyItem(at: source, to: directory)
            try Task.checkCancellation()
            var values = URLResourceValues(); values.isExcludedFromBackup = true
            try directory.setResourceValues(values)
            try JSONEncoder().encode(LocalSession(settings: settings, directory: "."))
                .write(to: directory.appendingPathComponent("active_session.json"), options: .atomic)
            let result = try await open(root: directory, requested: settings, session: directory)
            UserDefaults.standard.set(directory.lastPathComponent, forKey: "lastLocalScene")
            return result
        } catch { try? FileManager.default.removeItem(at: directory); throw error }
    }

    func draft(_ file: URL) async -> [CGImage] {
        guard let url = RelativeDepth.bundledURL, !Task.isCancelled,
              await PlatformDeviceState.capabilities().maxWorkspaceMiB >= 384 else { return [] }
        return (try? MobileScenePreparation.draft(from: file, model: url)) ?? []
    }

    func exportDraftCheck() async throws {
        guard let bundle, let i = selectedTraining.first, bundle.frames[i].split == "train" else {
            throw HexelsError.invalid("The preview requires a training image")
        }
        let start = ProcessInfo.processInfo.systemUptime
        let views = await draft(bundle.url.appendingPathComponent(bundle.frames[i].image))
        try Task.checkCancellation()
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let folder = URL.documentsDirectory.appendingPathComponent("DeviceChecks")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        if !views.isEmpty {
            try BenchmarkImages.writePNG(views[views.count / 2], to: folder.appendingPathComponent("draft.png"))
        }
        let values: [String: Any] = ["view_count": views.count, "elapsed_seconds": elapsed]
        try JSONSerialization.data(withJSONObject: values).write(to: folder.appendingPathComponent("draft.json"), options: .atomic)
    }

    func resumePreparation(_ id: String, settings: SceneSettings,
                           progress: @escaping @Sendable (String) -> Void) async throws -> Snapshot {
        let caps = await PlatformDeviceState.capabilities()
        guard caps.maxWorkspaceMiB >= 128 else { throw HexelsError.resourceLimit("Close other apps to free memory before resuming.") }
        let staging = try MemoryLibrary.resolve(id, storage: storage)
        guard staging.lastPathComponent == ".staging" else { throw HexelsError.invalid("This build is already prepared.") }
        let prepared = try await MobileScenePreparation.resume(staging, maxSeeds: caps.maxPrimitiveCount, progress: progress)
        return try await importPrepared(prepared, settings: settings)
    }

    func registerMedia(_ urls: [URL], settings: SceneSettings, staged: @escaping @Sendable () -> Void = {},
                       progress: @escaping @Sendable (String) -> Void = { _ in }) async throws -> Snapshot {
        let caps = await PlatformDeviceState.capabilities()
        guard caps.maxWorkspaceMiB >= 128 else { throw HexelsError.resourceLimit("Image registration needs at least 128 MiB of admitted workspace") }
        let limit = settings.preset == .quick ? 25_000 : (settings.preset == .balanced ? 50_000 : 150_000)
        let prepared = try await MobileScenePreparation.register(urls, in: storage.appendingPathComponent("Captures"),
            maxSeeds: min(limit, caps.maxPrimitiveCount), fastRegistration: settings.preset == .quick,
            personal: settings.memoryGoal == nil ? nil : settings, staged: staged, progress: progress)
        progress("Opening the 3D scene…")
        var requested = settings
        if requested.preset == .automatic && urls.count >= 128 && caps.maxWorkspaceMiB >= 384 {
            requested = DevicePolicy.settings(for: .adaptive, capabilities: caps)
        } else if requested.preset == .automatic && requested.imageLongEdge == 960 {
            requested.imageLongEdge = min(1024, caps.maxImageLongEdge)
        }
        return try await importPrepared(prepared, settings: requested)
    }

    func rebuildStereo(settings: SceneSettings, repairWalk: Bool = false, useDepth: Bool = false,
                       reuseSeeds: Bool = false) async throws -> Snapshot {
        guard let bundle else { throw HexelsError.invalid("Open a calibrated scene first") }
        let caps = await PlatformDeviceState.capabilities()
        guard caps.maxWorkspaceMiB >= 128 else { throw HexelsError.resourceLimit("RGB stereo needs at least 128 MiB of admitted workspace") }
        releaseImages()
        if reuseSeeds && !canRefitSeeds { throw HexelsError.invalid("Rebuilding needs a guided capture with its original seeds.") }
        let indices = useDepth || reuseSeeds ? bundle.frames.indices.filter { bundle.frames[$0].split == "train" } : selectedTraining
        let prepared = try MobileScenePreparation.rebuild(bundle, training: indices,
            in: storage.appendingPathComponent("Captures"), maxSeeds: caps.maxPrimitiveCount, repairWalk: repairWalk,
            refineCameras: settings.preset == .adaptive && caps.maxWorkspaceMiB >= 384, useDepth: useDepth, reuseSeeds: reuseSeeds)
        return try await importPrepared(prepared, settings: settings)
    }

    private func importPrepared(_ prepared: URL, settings: SceneSettings) async throws -> Snapshot {
        do {
            try Task.checkCancellation()
            return try await importScene(from: prepared, settings: settings)
        } catch {
            // A committed personal scene remains discoverable if admission or opening is interrupted.
            if settings.memoryGoal == nil { try? FileManager.default.removeItem(at: prepared.deletingLastPathComponent()) }
            throw error
        }
    }

    func applySettings(_ requested: SceneSettings) async throws -> Snapshot {
        guard let root = sceneRoot else { throw HexelsError.invalid("Import a scene first") }
        _ = try saveCheckpoint()
        let relative = ".sessions/\(UUID().uuidString)"
        let directory = root.appendingPathComponent(relative, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // Stage the durable selection before committing the live worker. Roll it back on a failed admission.
        let metadataURL = root.appendingPathComponent("active_session.json")
        let previousMetadata = try? Data(contentsOf: metadataURL)
        do {
            try JSONEncoder().encode(LocalSession(settings: requested, directory: relative)).write(to: metadataURL, options: .atomic)
            return try await open(root: root, requested: requested, session: directory)
        } catch {
            if let previousMetadata { try? previousMetadata.write(to: metadataURL, options: .atomic) }
            else { try? FileManager.default.removeItem(at: metadataURL) }
            try? FileManager.default.removeItem(at: directory); throw error
        }
    }

    /// Duration/preset metadata does not change the fitted views or calibrated pixels.
    func updateRuntimeSettings(_ requested: SceneSettings) throws {
        guard let root = sceneRoot, let directory = sceneDirectory else { return }
        var effective = settings
        effective.preset = requested.preset
        effective.memoryGoal = requested.memoryGoal
        effective.refinementStart = requested.refinementStart
        effective.progressive = requested.progressive
        effective.additionalSteps = max(1, min(requested.additionalSteps, 100_000))
        let relative = directory == root ? "." : ".sessions/\(directory.lastPathComponent)"
        try JSONEncoder().encode(LocalSession(settings: effective, directory: relative))
            .write(to: root.appendingPathComponent("active_session.json"), options: .atomic)
        settings = effective
    }

    private func open(root: URL, requested: SceneSettings, session: URL) async throws -> Snapshot {
        let caps = await PlatformDeviceState.capabilities()
        guard caps.supportsMetal else {
            throw HexelsError.unavailable("Training and preview require an Apple7 or newer Metal GPU. Use a compatible physical iPhone or iPad.")
        }
        guard caps.maxWorkspaceMiB >= 32 else {
            throw HexelsError.resourceLimit("The device reports insufficient memory for a training session. Close other apps and retry.")
        }
        let loaded = try SceneBundle(url: root, maximumPrimitives: caps.maxPrimitiveCount)
        let metadata = try Self.sceneMetadata(in: root, trainingViews: loaded.frames.filter { $0.split == "train" }.count)
        let hasLargeSources = loaded.frames.contains { max($0.width, $0.height) > 2048 }
        guard !hasLargeSources || caps.maxWorkspaceMiB >= 128,
              loaded.frames.count <= DevicePolicy.maximumFrames, loaded.frames.allSatisfy({ max($0.width, $0.height) <= 4096 && $0.width * $0.height <= 4096 * 3072 }) else {
            throw HexelsError.resourceLimit("Prepared scene exceeds this device's conservative limits; use fewer seeds or smaller source images.")
        }
        let training = loaded.frames.indices.filter { loaded.frames[$0].split == "train" }
        let sourceEdge = loaded.frames.map { max($0.width, $0.height) }.max() ?? 0
        let checkpoint = session.appendingPathComponent("checkpoint.hexstate")
        let resuming = FileManager.default.fileExists(atPath: checkpoint.path)
        guard let admitted = DevicePolicy.admittedEdge(requested.imageLongEdge, source: sourceEdge,
                                                       capabilities: caps, hasCheckpoint: resuming) else {
            throw HexelsError.resourceLimit("This memory needs more free space in RAM to open at its saved resolution. Close other apps and try again.")
        }
        var effective = requested
        effective.imageLongEdge = admitted
        effective.trainingViewLimit = min(training.count, max(1, min(requested.trainingViewLimit, caps.maxTrainingViews)))
        effective.additionalSteps = max(1, min(requested.additionalSteps, 100_000))
        let selected = DevicePolicy.selectTrainingIndices(training, limit: effective.trainingViewLimit)
        guard !selected.isEmpty else { throw HexelsError.invalid("Scene has no training views") }
        // Leave room for tile lists and the next target. Preserve the exact
        // calibrated size of an existing session when opening its checkpoint.
        if !resuming {
            let candidates = [effective.imageLongEdge, 960, 640, 480, 320, 256, 128, 64, 32]
            let allowed = caps.maxWorkspaceMiB * 1_048_576 * 4 / 5
            guard let fit = candidates.first(where: { candidate in
                candidate <= effective.imageLongEdge && loaded.frames.indices.allSatisfy { index in
                    let frame = loaded.frames[index]
                    let d = DevicePolicy.resizedDimensions(width: frame.width, height: frame.height, longEdge: candidate)
                    return TrainingConfiguration.estimatedBaseBytes(parameterCount: loaded.initialParameters.count,
                        pixelCount: d.width * d.height, loss: frame.split == "train" ? loaded.photometricLoss : .meanSquaredError) <= allowed
                }
            }) else { throw HexelsError.resourceLimit("Insufficient memory for the training model. Reduce the seed count.") }
            effective.imageLongEdge = fit
        }
        // A larger calibrated target is optional. Keep the base grid in the
        // checkpoint identity so an older capture can be refined in place.
        let detailLimit = min(caps.maxImageLongEdge, selected.map {
            max(loaded.frames[$0].width, loaded.frames[$0].height)
        }.max() ?? 0)
        let admitsDetail = detailLimit > effective.imageLongEdge && selected.allSatisfy { index in
            let frame = loaded.frames[index]
            let d = DevicePolicy.resizedDimensions(width: frame.width, height: frame.height, longEdge: detailLimit)
            return TrainingConfiguration.estimatedBaseBytes(parameterCount: loaded.initialParameters.count,
                pixelCount: d.width * d.height, loss: loaded.photometricLoss) <= caps.maxWorkspaceMiB * 1_048_576 * 4 / 5
        }
        let selectedSet = Set(selected)
        var order = loaded.viewOrder.map(Int.init).filter { selectedSet.contains($0) }
        if Set(order) != selectedSet { order = selected }
        let dimensions = loaded.frames.map { frame -> [Int] in
            let d = DevicePolicy.resizedDimensions(width: frame.width, height: frame.height, longEdge: effective.imageLongEdge)
            return [d.width, d.height]
        }
        let selection = try JSONSerialization.data(withJSONObject: ["training": selected, "dimensions": dimensions], options: [.sortedKeys])
        let digest = SHA256.hash(data: selection).map { String(format: "%02x", $0) }.joined()
        let context = "edge2:\(loaded.fingerprint):\(digest)"
        let configuration = TrainingConfiguration(learningRates: TrainingConfiguration.rates(recipe: loaded.recipeHint, loss: loaded.photometricLoss),
            maxIntersections: 4_000_000,
            maxWorkingSetBytes: caps.maxWorkspaceMiB * 1_048_576, visibility: loaded.visibility, photometricLoss: loaded.photometricLoss)
        let targets = try TrainingStream(bundle: loaded, order: order, longEdge: effective.imageLongEdge)
        let engine: MetalHexelTrainer
        if resuming {
            engine = try MetalHexelTrainer.loadCheckpoint(from: checkpoint, configuration: configuration)
            let unchanged = selected == training && zip(loaded.frames, dimensions).allSatisfy { $0.0.width == $0.1[0] && $0.0.height == $0.1[1] }
            guard engine.parameterCount == loaded.initialParameters.count,
                  engine.learningRates == configuration.learningRates,
                  engine.visibility == configuration.visibility,
                  engine.photometricLoss == configuration.photometricLoss,
                  engine.checkpointContext == context || (unchanged && engine.checkpointContext == loaded.fingerprint) else {
                throw HexelsError.invalid("Checkpoint settings differ from the selected views/resolution. Restore the original settings or import a fresh bundle.")
            }
        } else { engine = try MetalHexelTrainer(parameters: loaded.initialParameters, configuration: configuration) }
        engine.checkpointContext = context
        try Task.checkCancellation()
        let first = effective.memoryGoal != nil ? selected[0] : (loaded.frames.firstIndex(where: { $0.split == "test" }) ?? selected[0])
        let camera = Self.camera(loaded.frames[first], longEdge: effective.imageLongEdge)
        let gain = try TrainingExposure.outputGain(camera: camera, bundle: loaded, training: selected, gains: engine.displayGains)
        let firstPixels = try engine.render(camera: camera, background: loaded.background, exposure: gain, viewDependent: true)
        try Task.checkCancellation()
        // Restore the admitted resolution after a relaunch, even if available
        // memory has since increased and a larger target would now fit.
        if effective != requested {
            let relative = session == root ? "." : ".sessions/\(session.lastPathComponent)"
            try JSONEncoder().encode(LocalSession(settings: effective, directory: relative))
                .write(to: root.appendingPathComponent("active_session.json"), options: .atomic)
        }
        bundle = loaded; trainer = engine; sceneRoot = root; sceneDirectory = session
        capturedSurface = metadata.surface
        hasTrainingDepth = metadata.hasDepth
        canRefitSeeds = metadata.guided && loaded.recipeHint == "detail" && loaded.photometricLoss == .meanSquaredError
        detailEdge = admitsDetail ? detailLimit : nil
        let tileBytes = TrainingConfiguration.estimatedBaseBytes(parameterCount: loaded.initialParameters.count,
            pixelCount: NativeRefinement.edge * NativeRefinement.edge, loss: loaded.photometricLoss)
        let sources = selected.map { (index: $0, width: loaded.frames[$0].width, height: loaded.frames[$0].height) }
            .filter { NativeRefinement.eligible(width: $0.width, height: $0.height) }
        // Reserve an RGBA8 decode and its staging copy alongside the tile,
        // including room for the admitted primitive/tile intersection list.
        let decodeBytes = sources.map { 8 * $0.width * $0.height }.max() ?? 0
        nativeRefinement = !sources.isEmpty && tileBytes + decodeBytes + (16 << 20) <= (caps.maxWorkspaceMiB << 20)
            ? NativeRefinement(sources: sources) : nil
        nativeTileActive = false
        activeDetailEdge = nil; memoryFit = false
        colorFit = nil
        photoQuality = resuming ? Self.savedQuality(in: session, context: context, step: engine.stepCount,
            hasViewColors: engine.hasViewColors, fullDetail: engine.supportsFullPhotoDetail,
            heldOut: loaded.frames.filter { $0.split == "test" }) : nil
        importedPhotoCount = metadata.inputs
        settings = effective; capabilities = caps; selectedTraining = selected; stream = targets
        edge = effective.imageLongEdge; previewIndex = first; lastLoss = nil; heldOutPSNR = nil
        orbitDistance = nil
        visitedTraining.removeAll(); detailFrame = nil; showingReference = false; novelCamera = nil
        report = nil; reportDirectory = nil; reportActive = false; measuredSteps = 0; measuredSeconds = 0
        previewPixels = firstPixels; lastPreviewUpdate = Date(); previewRevision += 1
        return try await snapshot(at: previewIndex, reference: false, refresh: false)
    }

    static func camera(_ frame: SceneFrame, longEdge: Int) -> HexelCamera {
        let d = DevicePolicy.resizedDimensions(width: frame.width, height: frame.height, longEdge: longEdge)
        return HexelCamera(width: d.width, height: d.height,
            intrinsics: DevicePolicy.resizedIntrinsics(frame.intrinsics, oldWidth: frame.width, oldHeight: frame.height,
                newWidth: d.width, newHeight: d.height), cameraToWorld: frame.cameraToWorld)
    }

    func releaseImages() {
        stream?.discardPending()
        trainer?.releasePhotoTextures()
        trainer?.releaseTrainingWorkspace()
        orbitDistance = nil
        detailFrame = nil
    }

    private func image(for frame: SceneFrame, bundle: SceneBundle, longEdge: Int? = nil) throws -> [SIMD4<Float>] {
        let d = DevicePolicy.resizedDimensions(width: frame.width, height: frame.height, longEdge: longEdge ?? edge)
        return try autoreleasepool {
            if d.width == frame.width && d.height == frame.height { return try bundle.image(for: frame) }
            return try bundle.previewImage(for: frame, width: d.width, height: d.height)
        }
    }

    func detailPassSteps() -> Int { nativeRefinement?.steps ?? 0 }

    private func crop(_ tile: NativeRefinement.Tile?) -> TrainingStream.Crop? {
        guard let tile else { return nil }
        let edge = NativeRefinement.edge
        return TrainingStream.Crop(frameIndex: tile.index,
            region: ImageRegion(x: tile.x, y: tile.y, width: edge, height: edge))
    }

    func trainBatch(steps: Int, nativeDetail: Bool = false, inspecting: Bool = false) async throws -> Snapshot {
        try Task.checkCancellation()
        guard let bundle, let trainer else { throw HexelsError.invalid("Import a scene first") }
        let refining = memoryFit && trainer.stepCount >= 2_000 && nativeRefinement != nil
        let before = await sampleTelemetry(force: nativeDetail || refining)
        if before.availableMemoryBytes < (nativeDetail ? 192 : 32) * 1_048_576 {
            throw TrainingPause(reason: "Paused for low advisory memory headroom (\(before.availableMemoryBytes / 1_048_576) MiB available). Close other apps before resuming.")
        }
        if let reason = DevicePolicy.pauseReason(thermal: before.thermalState, batteryFraction: before.batteryFraction,
            batteryState: before.batteryState, lowPowerMode: before.lowPowerMode, requireUnplugged: requireUnplugged) {
            throw TrainingPause(reason: reason)
        }
        let start = ProcessInfo.processInfo.systemUptime
        let adaptive = settings.preset == .adaptive
        let personal = memoryFit && adaptive && settings.memoryGoal != nil
        let cacheBytes = personal && !nativeDetail
            ? DevicePolicy.imageCacheBytes(workspaceMiB: capabilities?.maxWorkspaceMiB ?? 0,
                                           availableBytes: before.availableMemoryBytes, inspecting: inspecting) : 0
        if nativeDetail { stream?.discardPending() }
        let detailViews = nativeDetail ? selectedTraining.map { bundle.frames[$0] }.filter(Self.hasDetailSource) : []
        if nativeDetail && detailViews.isEmpty { throw HexelsError.invalid("No selected training views have high-resolution images") }
        var completed = 0
        do {
            for _ in 0..<steps {
                try Task.checkCancellation()
                if nativeDetail {
                    lastLoss = try trainDetailStep(views: detailViews, bundle: bundle, trainer: trainer)
                    nativeTileActive = false
                } else {
                    guard let stream else { throw HexelsError.invalid("Training images are unavailable") }
                    let step = trainer.stepCount
                    let schedule = settings.schedule(views: selectedTraining.count)
                    let useDetail = personal && settings.usesSourceDetail(step: step, availableBytes: before.availableMemoryBytes)
                    // Preserve tile coverage at fair temperatures by lowering
                    // the cost of the alternating full view. Serious heat pauses.
                    let fair = before.thermalState == "fair"
                    let slot = useDetail && (before.thermalState == "nominal" || fair)
                        ? nativeRefinement?.slot(step: step) : nil
                    let requestedEdge = useDetail && !(fair && slot != nil) ? detailEdge : nil
                    if slot != nil { try Self.checkTile() }
                    let sampled = adaptive ? step < schedule.sampled
                                           : bundle.usesSampledGradients(step: step) && settings.preset != .high
                    let recalibrated = personal && step >= 2_000 && trainer.prepareRefinement()
                    let stage = settings.refinement(step: step, recalibrated: recalibrated)
                    let smooth = personal && stage.smooth
                    func update(at limit: Int?, interleave: Bool) throws -> (index: Int, gain: Float) {
                        let tile = interleave ? crop(slot?.current) : nil
                        let next = interleave ? crop(slot?.next) : nil
                        let prefetch = before.availableMemoryBytes >= ((interleave ? 384 : 192) << 20)
                        let cursor = interleave ? (slot?.fullStep ?? step) : step
                        let sample = try stream.sample(step: cursor,
                            coarseSteps: schedule.coarse, prefetch: prefetch, detailLongEdge: limit, crop: tile, nextCrop: next,
                            cacheBudgetBytes: cacheBytes)
                        try Task.checkCancellation()
                        var gain: Float = 1
                        if adaptive && step >= min(448, 2 * selectedTraining.count) {
                            let needsFullView = tile != nil && trainer.exposureGains[sample.frameIndex] == nil
                            let reference = needsFullView ? try stream.exposureSample(frameIndex: sample.frameIndex) : sample
                            gain = try trainer.exposureGain(for: reference, background: bundle.background)
                        }
                        if recalibrated { gain = trainer.displayGains[sample.frameIndex] ?? gain }
                        let pixels = recalibrated ? TrainingExposure.applyFitted(sample.pixels, gain: gain)
                                                  : TrainingExposure.apply(sample.pixels, gain: gain)
                        lastLoss = try trainer.step(camera: sample.camera, target: pixels, background: bundle.background,
                            sampledBackward: sampled, densify: adaptive && !smooth, splitDetails: personal && stage.split,
                            rateScale: personal ? stage.rate : 1,
                            original: adaptive && tile == nil && step >= max(1_000, schedule.coarse) ? sample : nil,
                            smoothLoss: smooth)
                        let frame = bundle.frames[sample.frameIndex]
                        nativeTileActive = tile != nil
                        activeDetailEdge = nativeTileActive ? max(frame.width, frame.height) : limit
                        return (sample.frameIndex, gain)
                    }
                    let trained: (index: Int, gain: Float)
                    do { trained = try update(at: requestedEdge, interleave: slot != nil) }
                    catch HexelsError.resourceLimit where (requestedEdge != nil || slot?.current != nil) && trainer.stepCount == step {
                        // Admission can still fail for an unusually large tile list.
                        if slot?.current != nil { nativeRefinement = nil } else { detailEdge = nil }
                        releaseImages()
                        trained = try update(at: nil, interleave: false)
                    }
                    if reportActive && adaptive {
                        if step < schedule.coarse { report?.coarse_steps += 1 }
                        if abs(trained.gain - 1) > 0.025 { report?.exposure_adjusted_steps += 1 }
                        report?.recycled_hexels += trainer.lastDensifiedCount
                    }
                    if sampled && reportActive { report?.sampled_backward_steps? += 1 }
                    visitedTraining.insert(trained.index)
                }
                heldOutPSNR = nil; photoQuality = nil
                completed += 1
                if trainer.stepCount % 100 == 0 { _ = try saveCheckpoint() }
            }
        } catch {
            accountTraining(seconds: ProcessInfo.processInfo.systemUptime - start, steps: completed)
            _ = await sampleTelemetry(); throw error
        }
        accountTraining(seconds: ProcessInfo.processInfo.systemUptime - start, steps: completed)
        _ = await sampleTelemetry()
        try Task.checkCancellation()
        let livePreview = memoryFit && selectedTraining.count >= 2
        return try await snapshot(at: previewIndex, reference: showingReference,
                                  refresh: !livePreview && Date().timeIntervalSince(lastPreviewUpdate) >= 0.5)
    }

    private static func hasDetailSource(_ frame: SceneFrame) -> Bool {
        NativeRefinement.eligible(width: frame.width, height: frame.height)
    }

    private func detailTestView(_ bundle: SceneBundle) -> SceneFrame? {
        let heldOut = bundle.frames.filter { $0.split == "test" && Self.hasDetailSource($0) }
        return heldOut.isEmpty ? nil : heldOut[heldOut.count / 2]
    }

    private func trainDetailStep(views: [SceneFrame], bundle: SceneBundle, trainer: MetalHexelTrainer) throws -> Float {
        // Keep one decoded RGBA8 view and visit a different tile on each step.
        let cropsPerView = 4
        let step = trainer.stepCount
        let viewIndex = (step / cropsPerView) % views.count
        let frame = views[viewIndex]
        if detailFrame?.name != frame.name {
            detailFrame = nil
            let color = try autoreleasepool { try bundle.detailImage(for: frame) }
            detailFrame = (frame.name, color)
        }
        guard let color = detailFrame?.image else { throw HexelsError.invalid("No decoded detail image") }
        let tiles = try ImageRegion.tiles(width: frame.width, height: frame.height, edge: nativeCropEdge)
        let cycle = step / (views.count * cropsPerView)
        let region = tiles[(cycle * cropsPerView + step % cropsPerView + viewIndex * 11) % tiles.count]
        let target = try color.trainingPixels(in: region, background: bundle.background)
        try Task.checkCancellation()
        return try trainer.step(camera: frame.camera.cropped(to: region), target: target, background: bundle.background)
    }

    private func accountTraining(seconds: Double, steps: Int) {
        measuredSeconds += seconds; measuredSteps += steps
        if reportActive { report!.training_seconds += seconds }
    }

    func sampleTelemetry(force: Bool = false) async -> DeviceTelemetry {
        let elapsed = reportActive ? Date().timeIntervalSince(report!.started_at) : measuredSeconds
        let detailed = force || Date().timeIntervalSince(lastMemorySample) >= 5
        let sample = await PlatformDeviceState.capture(gpuBytes: trainer?.allocatedGPUBytes ?? 0,
            stepMilliseconds: measuredSteps >= 20 ? measuredSeconds / Double(measuredSteps) * 1000 : nil,
            elapsedSeconds: elapsed, previous: telemetry, includeMemory: detailed)
        let transition = telemetry?.batteryState != sample.batteryState || telemetry?.thermalState != sample.thermalState || telemetry?.lowPowerMode != sample.lowPowerMode
        if detailed { lastMemorySample = Date() }
        telemetry = sample
        if reportActive, let directory = reportDirectory {
            if report!.detail_crop_edge == nil { report!.distinct_training_views = visitedTraining.count }
            report!.observe(sample, step: trainer?.stepCount ?? 0)
            if let trainer {
                report?.recordGPUAllocation(trainer.peakAllocatedGPUBytes)
            }
            if detailed || transition {
                do {
                    try BenchmarkReport.appendCSV(sample, step: trainer?.stepCount ?? 0, in: directory)
                    try report!.persist(in: directory); lastReportWrite = Date()
                } catch { report!.invalidateBattery("Telemetry persistence error: \(error.localizedDescription)") }
            }
        }
        return sample
    }

    func beginRun(targetStep: Int, warmupSteps: Int, requireUnplugged: Bool,
                  nativeDetail: Bool = false, recording: Bool = true, personal: Bool = false) async throws {
        guard let bundle, let trainer, let sceneRoot else { throw HexelsError.invalid("Import a scene first") }
        let detailTest = nativeDetail ? detailTestView(bundle) : nil
        if nativeDetail && detailTest == nil { throw HexelsError.invalid("The detail test needs a held-out high-resolution view") }
        let sample = await sampleTelemetry(force: true)
        if let reason = DevicePolicy.pauseReason(thermal: sample.thermalState, batteryFraction: sample.batteryFraction,
            batteryState: sample.batteryState, lowPowerMode: sample.lowPowerMode, requireUnplugged: requireUnplugged) {
            throw TrainingPause(reason: reason)
        }
        // The camera roll only needs the resumable checkpoint. Benchmark
        // reports and duplicate state files belong to the advanced studio.
        self.requireUnplugged = requireUnplugged
        memoryFit = personal
        trainer.resetPeakGPUAllocation()
        measuredSteps = 0; measuredSeconds = 0
        visitedTraining.removeAll(keepingCapacity: true)
        if !recording {
            reportDirectory = nil; report = nil; reportActive = false
            return
        }
        let id = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-") + "_" + UUID().uuidString.prefix(8)
        // New camera scenes keep evaluation photos and geometry private too.
        let captureRoot = storage.appendingPathComponent("Captures").resolvingSymlinksInPath().standardizedFileURL
        let captureScene = sceneRoot.resolvingSymlinksInPath().standardizedFileURL.path.hasPrefix(captureRoot.path + "/")
            || FileManager.default.fileExists(atPath: sceneRoot.appendingPathComponent("capture_summary.json").path)
        let reportRoot = captureScene || nativeDetail ? sceneRoot.appendingPathComponent("reports", isDirectory: true)
                                                     : URL.documentsDirectory.appendingPathComponent("Reports", isDirectory: true)
        var directory = reportRoot.appendingPathComponent(id, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var values = URLResourceValues(); values.isExcludedFromBackup = true; try directory.setResourceValues(values)
        reportDirectory = directory
        report = BenchmarkReport(run_id: id, initial_step: trainer.stepCount, target_step: targetStep,
            last_step: trainer.stepCount, warmup_steps: warmupSteps,
            sampled_backward_steps: 0,
            selected_training_frames: selectedTraining.map { bundle.frames[$0] }.filter { !nativeDetail || Self.hasDetailSource($0) }.map(\.name),
            held_out_frames: detailTest.map { [$0.name] } ?? bundle.frames.filter { $0.split == "test" }.map(\.name),
            image_long_edge: edge, evaluation_long_edge: detailTest.map { max($0.width, $0.height) } ?? evaluationEdge(bundle),
            primitive_count: trainer.parameterCount / 20, settings: settings, bundle_fingerprint: bundle.fingerprint,
            checkpoint_context: trainer.checkpointContext ?? "", detail_crop_edge: nativeDetail ? nativeCropEdge : nil)
        lastReportWrite = .distantPast
        reportActive = true
        _ = await sampleTelemetry(force: true)
        try report!.persist(in: directory)
    }

    /// The geometry checkpoint is durable before allocating the optional
    /// appearance fit. Yield to exploration after each training camera.
    func beginViewColors() throws -> Int {
        guard let trainer, let bundle, trainer.stepCount >= 2_000, !trainer.hasViewColors,
              selectedTraining.count >= 4, (capabilities?.maxWorkspaceMiB ?? 0) >= 192 else { return 0 }
        releaseImages()
        try Self.checkTile()
        guard os_proc_available_memory() >= 192 << 20 else { return 0 }
        let pass = try ViewColorFit(trainer: trainer, bundle: bundle, training: selectedTraining)
        colorFit = pass
        return pass.count
    }

    func advanceViewColors() throws -> Int {
        guard let colorFit else { throw TrainingPause(reason: "Color pass was interrupted.") }
        try Self.checkTile()
        guard os_proc_available_memory() >= 96 << 20 else {
            throw TrainingPause(reason: "More memory is needed to finish fitting colors.")
        }
        let completed = try colorFit.advance()
        if completed == colorFit.count {
            self.colorFit = nil
            photoQuality = nil
        }
        return completed
    }

    func cancelViewColors() { colorFit = nil }

    @discardableResult func finishRun(status: String, reason: String? = nil) async throws -> URL {
        defer { requireUnplugged = false; reportActive = false; memoryFit = false; colorFit = nil }
        releaseImages()
        let saved = try saveCheckpoint()
        _ = await sampleTelemetry(force: true)
        if reportActive, let directory = reportDirectory {
            report!.status = status; report!.stop_reason = reason; report!.ended_at = Date()
            if status == "backgrounded" { report!.invalidateBattery("Run interrupted by backgrounding") }
            if status == "memory_pressure" { report!.invalidateBattery("Run interrupted by an OS memory warning") }
            try report!.persist(in: directory)
            try trainer?.saveCheckpoint(to: directory.appendingPathComponent("final.hexstate"))
        }
        return saved
    }

    func evaluateQuality() async throws -> QualityEvaluation {
        try Task.checkCancellation()
        guard let bundle, let trainer else { throw HexelsError.invalid("Import a scene first") }
        let tests = bundle.frames.filter { $0.split == "test" }
        guard !tests.isEmpty else { throw HexelsError.invalid("This bundle has no held-out views") }
        let fixedEdge = evaluationEdge(bundle)
        let directory = reportActive ? reportDirectory?.appendingPathComponent(String(format: "eval_%06d", trainer.stepCount), isDirectory: true) : nil
        if let directory { try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true) }
        // Keep every score but bound diagnostic PNG writes on large test splits.
        let previews = Set(DevicePolicy.selectTrainingIndices(Array(tests.indices), limit: 8))
        var squared = 0.0, samples = 0, perView: [Double] = [], renderMilliseconds: [Double] = []
        for (index, frame) in tests.enumerated() {
            try Task.checkCancellation()
            let camera = Self.camera(frame, longEdge: fixedEdge)
            let target = try image(for: frame, bundle: bundle, longEdge: fixedEdge)
            try Task.checkCancellation()
            let renderStart = ProcessInfo.processInfo.systemUptime
            let prediction = try trainer.render(camera: camera, background: bundle.background)
            renderMilliseconds.append((ProcessInfo.processInfo.systemUptime - renderStart) * 1000)
            var viewSquared = 0.0
            for (a,b) in zip(prediction, target) {
                let d = a - b; viewSquared += Double(d.x*d.x + d.y*d.y + d.z*d.z)
            }
            squared += viewSquared; samples += target.count * 3
            perView.append(-10 * log10(max(viewSquared / Double(target.count * 3), 1e-20)))
            if let directory, previews.contains(index) {
                try BenchmarkImages.writePNG(prediction, width: camera.width, height: camera.height,
                    to: directory.appendingPathComponent("render_\(index).png"))
                try BenchmarkImages.writePNG(target, width: camera.width, height: camera.height,
                    to: directory.appendingPathComponent("target_\(index).png"))
            }
        }
        let mse = squared / Double(samples)
        let result = QualityEvaluation(step: trainer.stepCount, elapsed_seconds: report.map { Date().timeIntervalSince($0.started_at) } ?? 0,
            pooled_rgb_mse: mse, psnr_db: -10 * log10(max(mse, 1e-20)),
            mean_view_psnr_db: perView.reduce(0,+) / Double(perView.count), per_view_psnr_db: perView, evaluation_long_edge: fixedEdge,
            median_render_ms: renderMilliseconds.sorted()[renderMilliseconds.count / 2])
        heldOutPSNR = result.psnr_db
        if reportActive, let directory = reportDirectory {
            report!.evaluations.append(result)
            if report!.best_psnr_db == nil || result.psnr_db > report!.best_psnr_db! {
                report!.best_psnr_db = result.psnr_db; report!.best_step = trainer.stepCount
                try trainer.saveCheckpoint(to: directory.appendingPathComponent("best.hexstate"))
            }
            try report!.persist(in: directory)
        }
        return result
    }

    func evaluateNativeDetail() async throws -> (psnr: Double, imageURL: URL) {
        guard let bundle, let trainer, let frame = detailTestView(bundle), let directory = reportDirectory, reportActive else {
            throw HexelsError.invalid("Start a detail test with a held-out native-resolution view")
        }
        try await checkDetailHeadroom()
        detailFrame = nil
        let color = try autoreleasepool { try bundle.detailImage(for: frame) }
        let rendering = try trainer.renderTiled(camera: frame.camera, background: bundle.background, target: color,
            tileEdge: nativeCropEdge, check: Self.checkTile)
        guard let mse = rendering.rgbMSE else { throw HexelsError.invalid("Missing reference pixels for 4K evaluation") }
        let psnr = -10 * log10(max(mse, 1e-20))
        let imageURL = directory.appendingPathComponent(String(format: "held_out_native_%06d.png", trainer.stepCount))
        try autoreleasepool { try rendering.image.write(to: imageURL) }
        let result = QualityEvaluation(step: trainer.stepCount, elapsed_seconds: Date().timeIntervalSince(report!.started_at),
            pooled_rgb_mse: mse, psnr_db: psnr, mean_view_psnr_db: psnr, per_view_psnr_db: [psnr],
            evaluation_long_edge: max(frame.width, frame.height), evaluation_width: frame.width, evaluation_height: frame.height)
        report!.evaluations.append(result)
        if report!.best_psnr_db.map({ psnr > $0 }) ?? true {
            report!.best_psnr_db = psnr
            report!.best_step = trainer.stepCount
            try trainer.saveCheckpoint(to: directory.appendingPathComponent("best.hexstate"))
        }
        _ = await sampleTelemetry(force: true)
        try report!.persist(in: directory)
        return (psnr, imageURL)
    }

    func exportUHDView() async throws -> URL {
        guard let bundle, let trainer, let directory = sceneDirectory else { throw HexelsError.invalid("Import a scene first") }
        try await checkDetailHeadroom()
        detailFrame = nil
        let original = bundle.frames[previewIndex].camera
        let camera = try Self.uhdCamera(original)
        let exportCamera: HexelCamera
        if novelCamera != nil {
            let next = (previewIndex + 1) % bundle.frames.count
            exportCamera = try CaptureGeometry.interpolatedCamera(camera, Self.uhdCamera(bundle.frames[next].camera))
        } else {
            exportCamera = camera
        }
        let rendering = try trainer.renderTiled(camera: exportCamera, background: bundle.background,
            tileEdge: nativeCropEdge, exposure: displayExposure(exportCamera, trainer: trainer, bundle: bundle), viewDependent: true,
            check: Self.checkTile)
        let url = directory.appendingPathComponent("view_4k.png")
        let staging = directory.appendingPathComponent(".\(UUID().uuidString).png")
        defer { try? FileManager.default.removeItem(at: staging) }
        try autoreleasepool { try rendering.image.write(to: staging) }
        try Task.checkCancellation()
        if FileManager.default.fileExists(atPath: url.path) { _ = try FileManager.default.replaceItemAt(url, withItemAt: staging) }
        else { try FileManager.default.moveItem(at: staging, to: url) }
        return url
    }

    private static func uhdCamera(_ original: HexelCamera) throws -> HexelCamera {
        let unit = min(original.width / 16, original.height / 9)
        guard unit > 0 else { throw HexelsError.invalid("The camera image is too small for a UHD viewport") }
        let width = unit * 16, height = unit * 9
        let crop = ImageRegion(x: (original.width - width) / 2, y: (original.height - height) / 2, width: width, height: height)
        return try original.cropped(to: crop).resized(width: 3840, height: 2160)
    }

    private func checkDetailHeadroom() async throws {
        try Self.checkTile()
        let sample = await sampleTelemetry(force: true)
        guard sample.availableMemoryBytes >= 192 * 1_048_576 else { throw TrainingPause(reason: "4K detail needs more available memory. Close other apps and try again.") }
        if let reason = DevicePolicy.pauseReason(thermal: sample.thermalState, batteryFraction: sample.batteryFraction,
            batteryState: sample.batteryState, lowPowerMode: sample.lowPowerMode, requireUnplugged: requireUnplugged) {
            throw TrainingPause(reason: reason)
        }
    }

    private static func checkTile() throws {
        try Task.checkCancellation()
        let thermal = ProcessInfo.processInfo.thermalState
        if thermal == .serious || thermal == .critical { throw TrainingPause(reason: "Paused to let the device cool.") }
    }

    private func evaluationEdge(_ bundle: SceneBundle) -> Int {
        min(640, bundle.frames.map { max($0.width,$0.height) }.max() ?? 640)
    }

    func changeView(by offset: Int) async throws -> Snapshot {
        guard let bundle else { throw HexelsError.invalid("Import a scene first") }
        let count = bundle.frames.count
        let candidate = (previewIndex + offset % count + count) % count
        let result = try await snapshot(at: candidate, reference: showingReference, nativeCamera: true)
        previewIndex = candidate; novelCamera = nil; return result
    }
    func setReference(_ reference: Bool) async throws -> Snapshot {
        let result = try await snapshot(at: previewIndex, reference: reference, nativeCamera: true)
        showingReference = reference; novelCamera = nil; return result
    }
    /// Undo the training normalization for display. Keep benchmark metrics
    /// on the unmodified model and let the photo renderer handle its own gain.
    private func displayExposure(_ camera: HexelCamera, trainer: MetalHexelTrainer,
                                 bundle: SceneBundle) throws -> Float {
        try TrainingExposure.outputGain(camera: camera, bundle: bundle, training: selectedTraining,
                                        gains: trainer.displayGains)
    }

    private func renderNovel(_ camera: HexelCamera, trainer: MetalHexelTrainer,
                             bundle: SceneBundle) throws -> (pixels: [SIMD4<Float>], guided: Bool) {
        if trainer.stepCount > 0 && selectedTraining.count >= 4 {
            do {
                return (try trainer.renderPhotoView(camera: camera, bundle: bundle, training: selectedTraining), true)
            } catch HexelsError.resourceLimit {
                // Keep standalone rendering available on lower-memory phones.
            }
        }
        let gain = try displayExposure(camera, trainer: trainer, bundle: bundle)
        return (try trainer.render(camera: camera, background: bundle.background, exposure: gain, viewDependent: true), false)
    }

    func inspectionStart() throws -> Float {
        guard let bundle else { throw HexelsError.invalid("Open a scene to inspect") }
        return try CaptureGeometry.inspectionStart(selectedTraining.map { bundle.frames[$0].camera })
    }

    private struct Opening: Codable {
        let context: String
        let pose: Inspection
    }

    private func validPose(_ pose: Inspection) -> Bool {
        if let offset = pose.offset, !offset.isValid { return false }
        if let radius = pose.orbitRadius, !(0...1_000_000).contains(radius) { return false }
        return selectedTraining.count >= 2 && pose.position.isFinite && pose.position >= 0 &&
            pose.position <= Float(selectedTraining.count - 1) && pose.yaw.isFinite && pose.pitch.isFinite &&
            abs(pose.pitch) <= .pi && (0.5...5).contains(pose.zoom)
    }

    func pinnedView() -> Inspection? {
        guard let url = sceneDirectory?.appendingPathComponent(".opening.json"),
              let info = try? url.resourceValues(forKeys: [.fileResourceTypeKey, .fileSizeKey]),
              info.fileResourceType == .regular, (1...2048).contains(info.fileSize ?? 0),
              let saved = try? JSONDecoder().decode(Opening.self, from: Data(contentsOf: url)),
              saved.context == trainer?.checkpointContext, validPose(saved.pose), !saved.pose.moving else { return nil }
        return saved.pose
    }

    func openingView() throws -> Inspection {
        if let pin = pinnedView() { return pin }
        return Inspection(position: try inspectionStart())
    }

    func pin(_ request: Inspection?) throws {
        guard let directory = sceneDirectory, let context = trainer?.checkpointContext else {
            throw HexelsError.invalid("Open a saved memory before choosing a view.")
        }
        let file = directory.appendingPathComponent(".opening.json")
        if var pose = request {
            guard validPose(pose) else { throw HexelsError.invalid("Move back onto the camera path.") }
            pose.moving = false
            pose.orbitRadius = pose.pitch == 0 && pose.yaw == 0 ? nil : (pose.orbitRadius ?? orbitDistance)
            try JSONEncoder().encode(Opening(context: context, pose: pose)).write(to: file, options: .atomic)
        } else if pinnedView() != nil {
            try FileManager.default.removeItem(at: file)
        }
    }

    /// Check one pair per actor hop so closing the sheet cancels remaining work.
    func checkAngle(pair: Int) throws -> ViewSupport {
        try Self.checkTile()
        guard let bundle, let trainer, pair >= 0, pair < selectedTraining.count - 1 else {
            throw HexelsError.invalid("Choose two neighboring views.")
        }
        return try autoreleasepool {
            try ViewSupport.inspect(bundle: bundle, trainer: trainer,
                left: selectedTraining[pair], right: selectedTraining[pair + 1])
        }
    }

    /// Probe geometry at the opening pose before showing the first automatic
    /// preview. The optimizer can start with large gaps between sparse tracks.
    func previewCoverage(at position: Float) throws -> Float {
        try Self.checkTile()
        guard let bundle, let trainer, selectedTraining.count >= 2,
              position.isFinite, position >= 0, position <= Float(selectedTraining.count - 1) else {
            throw HexelsError.invalid("Choose a camera on the training path")
        }
        let index = min(Int(position), selectedTraining.count - 2)
        let left = Self.camera(bundle.frames[selectedTraining[index]], longEdge: 128)
        let right = try bundle.frames[selectedTraining[index + 1]].camera.resized(width: left.width, height: left.height)
        let probe = try CaptureGeometry.interpolatedCamera(left, right, fraction: position - Float(index))
        let depths = try trainer.renderMedianDepth(camera: probe)
        let covered = depths.reduce(0) { $0 + ($1.y >= 0.65 && $1.x > probe.near ? 1 : 0) }
        return Float(covered) / Float(depths.count)
    }

    /// Each pass uses exactly the same camera transform and field of view.
    /// Resize the calibrated camera, never a bitmap from a previous pass.
    private func inspectionBase(_ request: Inspection, bundle: SceneBundle, trainer: MetalHexelTrainer,
                                longEdge: Int) throws -> HexelCamera {
        let index = min(Int(request.position), selectedTraining.count - 2)
        let left = bundle.frames[selectedTraining[index]]
        let right = bundle.frames[selectedTraining[index + 1]]
        let scale = Double(longEdge) / Double(max(left.width, left.height))
        let base = try left.camera.resized(width: max(1, Int((scale * Double(left.width)).rounded())),
                                           height: max(1, Int((scale * Double(left.height)).rounded())))
        let next = try right.camera.resized(width: base.width, height: base.height)
        let path = try CaptureGeometry.interpolatedCamera(base, next, fraction: request.position - Float(index))
        var viewpoint = path
        let orbiting = request.pitch != 0 || request.yaw != 0
        if !orbiting { orbitDistance = nil }
        else if let radius = request.orbitRadius { orbitDistance = radius }
        if orbiting || request.zoom != 1 {
            // Keep a fixed orbit radius until reset. Reprobing at every path
            // position causes jumps and evicts the four cached source images.
            if orbiting && orbitDistance == nil {
                let resolution = DevicePolicy.resizedDimensions(width: base.width, height: base.height, longEdge: 128)
                let probe = try path.resized(width: resolution.width, height: resolution.height)
                let depths = try trainer.renderMedianDepth(camera: probe)
                    .filter { $0.y > 0.65 && $0.x.isFinite && $0.x > probe.near }
                    .map(\.x).sorted()
                // Shallow orbits retain parallax without swinging a room-scale
                // camera through foreground objects on small finger movements.
                orbitDistance = depths.isEmpty ? 0 : depths[depths.count / 2] * 0.25
            }
            viewpoint = try CaptureGeometry.orbitCamera(path, yaw: request.yaw, pitch: request.pitch,
                distance: orbitDistance ?? 0, zoom: request.zoom)
        }
        return viewpoint
    }

    /// A screen tap picks a surface using only the fitted Hexels. Reject holes
    /// on explicit taps. The initial center can fall back to typical scene depth.
    func focus(_ request: Inspection, at uv: SIMD2<Float>, automatic: Bool = false) throws -> CaptureCameraOffset {
        try Self.checkTile()
        guard let bundle, let trainer, validPose(request), (0...1).contains(uv.x), (0...1).contains(uv.y)
        else { throw HexelsError.invalid("Choose a point inside the scene.") }
        let base = try inspectionBase(request, bundle: bundle, trainer: trainer, longEdge: 192)
        var offset = request.offset ?? CaptureCameraOffset()
        let camera = try offset.camera(from: base)
        let depths = try trainer.renderMedianDepth(camera: camera)
        let x = min(camera.width - 1, Int(uv.x * Float(camera.width)))
        let y = min(camera.height - 1, Int(uv.y * Float(camera.height)))
        func reliable(_ d: SIMD2<Float>) -> Bool { d.x.isFinite && d.x > camera.near && d.y >= 0.6 }
        var patch = [Float]()
        for row in max(0, y - 2)...min(camera.height - 1, y + 2) {
            for col in max(0, x - 2)...min(camera.width - 1, x + 2) {
                let hit = depths[row * camera.width + col]
                if reliable(hit) { patch.append(hit.x) }
            }
        }
        if patch.isEmpty && automatic { patch = depths.filter(reliable).map(\.x) }
        guard !patch.isEmpty else { throw HexelsError.invalid("No surface here. Tap a more detailed area.") }
        patch.sort()
        try offset.focus(at: uv, depth: patch[patch.count / 2], from: base)
        return offset
    }

    func inspect(_ request: Inspection, live: Bool = false, pass: InspectionPass = .standard) throws -> RenderedView {
        try Self.checkTile()
        guard let bundle, let trainer, trainer.stepCount > 0, validPose(request) else {
            throw HexelsError.invalid("Choose a trained scene with at least two views")
        }
        let budget = capabilities?.maxWorkspaceMiB ?? 0
        let limit = capabilities?.maxImageLongEdge ?? 640
        let cell = bundle.frames[selectedTraining[Int(request.position)]]
        let sourceEdge = max(cell.width, cell.height)
        let preview = live ? 512 : (budget >= 512 ? 768 : 512)
        let motion: Bool, tiled: Bool, longEdge: Int
        switch pass {
        case .motion(let edge):
            motion = true; tiled = false
            longEdge = min(sourceEdge, preview, max(320, edge))
        case .settled:
            motion = false
            tiled = budget >= 128 && os_proc_available_memory() >= 192 << 20
            // Keep native framing for slightly wider-than-16:9 cameras.
            let full = max(1920, min(2048, sourceEdge))
            longEdge = tiled ? full : min(sourceEdge, limit)
        case .standard:
            motion = request.moving || live; tiled = false
            let full = budget >= 512 && request.photos ? 2048 : limit
            longEdge = min(sourceEdge, motion ? preview : full)
        }
        let base = try inspectionBase(request, bundle: bundle, trainer: trainer, longEdge: longEdge)
        let camera = try request.offset?.camera(from: base) ?? base
        let guided = request.photos && selectedTraining.count >= 4 && (!live || budget >= 192)
        do {
            let gain = guided ? 1 : try displayExposure(camera, trainer: trainer, bundle: bundle)
            let image: CGImage
            if tiled {
                trainer.releaseTrainingWorkspace()
                let render = try trainer.renderTiled(camera: camera, background: bundle.background,
                    tileEdge: budget >= 384 ? 768 : 512, photos: guided ? (bundle, selectedTraining) : nil,
                    exposure: gain, viewDependent: true) {
                    try Self.checkTile()
                    guard os_proc_available_memory() >= 96 << 20 else {
                        throw HexelsError.resourceLimit("Limited memory for the full view")
                    }
                }
                image = try BenchmarkImages.rgba(render.image.rgba, width: camera.width, height: camera.height)
            } else {
                let pixels = try guided
                    ? trainer.renderPhotoView(camera: camera, bundle: bundle, training: selectedTraining, moving: motion)
                    : trainer.render(camera: camera, background: bundle.background, exposure: gain, viewDependent: true)
                try Task.checkCancellation()
                image = try BenchmarkImages.image(pixels, width: camera.width, height: camera.height)
            }
            try Task.checkCancellation()
            return RenderedView(image: image, guided: guided, camera: camera)
        } catch HexelsError.resourceLimit {
            trainer.releasePhotoTextures()
            if !motion { return try inspect(request, live: live, pass: .motion(longEdge: preview)) }
            if longEdge > 384 { return try inspect(request, live: live, pass: .motion(longEdge: 384)) }
            guard guided else { throw HexelsError.resourceLimit("Insufficient memory to render the scene.") }
            var reduced = request
            reduced.photos = false
            return try inspect(reduced, live: live, pass: .motion(longEdge: 384))
        }
    }

    /// Render from a genuinely new camera; optimization still uses recorded views.
    func novelView() async throws -> Snapshot {
        try Task.checkCancellation()
        guard let bundle, let trainer, bundle.frames.count > 1 else { throw HexelsError.invalid("Open a scene with at least two cameras first") }
        let next = (previewIndex + 1) % bundle.frames.count
        let camera = try CaptureGeometry.interpolatedCamera(Self.camera(bundle.frames[previewIndex], longEdge: edge),
                                                           Self.camera(bundle.frames[next], longEdge: edge))
        let (pixels, guided) = try renderNovel(camera, trainer: trainer, bundle: bundle)
        try Task.checkCancellation()
        guard pixels.count == camera.width * camera.height,
              pixels.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && $0.w.isFinite }) else {
            throw HexelsError.invalid("Synthesized view contains invalid pixels")
        }
        if let sceneDirectory {
            let receipt: [String: Any] = ["schema_version": 1, "optimizer_step": trainer.stepCount,
                "source_camera_index": previewIndex, "next_camera_index": next, "interpolation_fraction": 0.5,
                "width": camera.width, "height": camera.height, "rendered_pixels": pixels.count,
                "all_pixels_finite": true, "has_reference_photo": false,
                "training_photos_for_color": guided ? 4 : 0,
                "used_for_training_or_quality_metrics": false]
            try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys, .prettyPrinted])
                .write(to: sceneDirectory.appendingPathComponent("novel_view_check.json"), options: .atomic)
        }
        novelCamera = camera; showingReference = false
        previewPixels = pixels; lastPreviewUpdate = Date(); previewRevision += 1
        return try await snapshot(at: previewIndex, reference: false, refresh: false)
    }
    func currentStepCount() throws -> Int {
        guard let trainer else { throw HexelsError.invalid("Import a scene first") }; return trainer.stepCount
    }
    func hasViewColors() -> Bool { trainer?.hasViewColors ?? false }
    func currentPhotoQuality() -> PhotoQuality? { photoQuality }
    func hasHeldOutViews() -> Bool { bundle?.frames.contains { $0.split == "test" } ?? false }
    func currentReportURL() -> URL? { reportDirectory?.appendingPathComponent("report.json") }

    struct PhotoQuality: Sendable {
        let mean: Double
        let worst: Double
        let count: Int
        let resolution: String

        init?(scores: [Double], frames: [SceneFrame]) {
            guard let first = frames.first, scores.count == frames.count,
                  let minimum = scores.min(), scores.allSatisfy({ $0.isFinite && (0...200).contains($0) }) else { return nil }
            count = scores.count
            mean = scores.reduce(0, +) / Double(count)
            worst = minimum
            resolution = frames.allSatisfy { $0.width == first.width && $0.height == first.height }
                ? "\(first.width) × \(first.height)" : "source resolution"
        }
    }

    // Changes to visibility and blending invalidate old view scores, but
    // neither change the saved model nor require retraining it.
    private static let photoRendererVersion = 4

    private static func savedQuality(in directory: URL, context: String, step: Int,
                                     hasViewColors: Bool, fullDetail: Bool, heldOut: [SceneFrame]) -> PhotoQuality? {
        struct Receipt: Decodable {
            struct View: Decodable {
                let view: String
                let width, height: Int
                let psnr_db: Double
            }
            let step: Int
            let checkpoint_context: String
            let training_photos_for_color: Int
            let photo_renderer_version: Int
            let view_colors: Bool
            let full_photo_detail: Bool
            let views: [View]
        }
        let url = directory.appendingPathComponent("photo_view_quality.json")
        guard !heldOut.isEmpty, let data = try? MemoryLibrary.boundedData(url, limit: 4 << 20),
              let record = try? JSONDecoder().decode(Receipt.self, from: data),
              record.step == step, record.checkpoint_context == context, record.training_photos_for_color == 4,
              record.photo_renderer_version == photoRendererVersion, record.view_colors == hasViewColors,
              record.full_photo_detail == fullDetail,
              record.views.count == heldOut.count, zip(record.views, heldOut).allSatisfy({ score, frame in
                  score.view == frame.name && score.width == frame.width && score.height == frame.height
              }) else { return nil }
        return PhotoQuality(scores: record.views.map(\.psnr_db), frames: heldOut)
    }

    /// This runs only after committing the checkpoint. Skip the automatic
    /// check on large evaluations and leave manual scoring available.
    func measureMemory() async throws -> PhotoQuality? {
        guard let bundle, selectedTraining.count >= 4 else { return nil }
        let heldOut = bundle.frames.filter { $0.split == "test" }
        guard !heldOut.isEmpty, heldOut.count <= 32,
              heldOut.reduce(0, { $0 + $1.width * $1.height }) <= 64_000_000 else { return nil }
        let state = await sampleTelemetry(force: true)
        guard state.availableMemoryBytes >= 256 << 20,
              DevicePolicy.pauseReason(thermal: state.thermalState, batteryFraction: state.batteryFraction,
                  batteryState: state.batteryState, lowPowerMode: state.lowPowerMode, requireUnplugged: false) == nil
        else { return nil }
        _ = try scorePublishedQuality(photoView: true)
        return photoQuality
    }

    func scorePublishedQuality(photoView: Bool = false) throws -> (meanPSNR: Double, receipt: URL) {
        guard let trainer, let sceneDirectory, let bundle else { throw HexelsError.invalid("Open a scene first") }
        let heldOut = bundle.frames.filter { $0.split == "test" }
        guard !heldOut.isEmpty else { throw HexelsError.invalid("Source-resolution scoring requires held-out views") }
        if photoView { releaseImages() }
        defer { if photoView { releaseImages() } }
        var totalError = 0.0, totalValues = 0
        var scores: [[String: Any]] = []
        for frame in heldOut {
            try Self.checkTile()
            guard os_proc_available_memory() >= 128 << 20 else {
                throw TrainingPause(reason: "Close other apps before checking the saved result.")
            }
            let mse = try autoreleasepool {
                let source = try bundle.detailImage(for: frame)
                if max(frame.width, frame.height) <= 1280 {
                    let result = try photoView
                        ? trainer.renderPhotoView(camera: frame.camera, bundle: bundle, training: selectedTraining)
                        : trainer.render(camera: frame.camera, background: bundle.background)
                    return try Self.clampedMSE(result, source: source, background: bundle.background)
                }
                let evaluated = try trainer.renderTiled(camera: frame.camera, background: bundle.background, target: source,
                    clampForScoring: true, photos: photoView ? (bundle, selectedTraining) : nil, check: Self.checkTile)
                guard let error = evaluated.rgbMSE else { throw HexelsError.invalid("Missing held-out image error") }
                return error
            }
            let count = frame.width * frame.height * 3
            totalValues += count; totalError += Double(count) * mse
            scores.append(["view": frame.name, "width": frame.width, "height": frame.height,
                           "psnr_db": -10 * log10(max(mse, 1e-20))])
        }
        let values = scores.compactMap { $0["psnr_db"] as? Double }
        let mean = values.reduce(0, +) / Double(scores.count)
        let destination = sceneDirectory.appendingPathComponent(photoView ? "photo_view_quality.json" : "source_resolution_quality.json")
        let report: [String: Any] = ["step": trainer.stepCount, "variant": "v1", "model_cells": trainer.parameterCount / 20,
            "render_visibility": trainer.visibility.rawValue, "metric": "clamped float RGB, source calibration",
            "checkpoint_context": trainer.checkpointContext ?? "",
            "view_colors": photoView && trainer.hasViewColors,
            "full_photo_detail": photoView && trainer.supportsFullPhotoDetail,
            "training_photos_for_color": photoView ? 4 : 0, "photo_renderer_version": photoView ? Self.photoRendererVersion : 0,
            "views": scores, "mean_psnr_db": mean, "pooled_psnr_db": -10 * log10(max(totalError / Double(totalValues), 1e-20))]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: destination, options: .atomic)
        if photoView { photoQuality = PhotoQuality(scores: values, frames: heldOut) }
        return (mean, destination)
    }

    private static func clampedMSE(_ result: [SIMD4<Float>], source: CaptureColorImage, background: SIMD3<Float>) throws -> Double {
        let truth = try source.trainingPixels(in: ImageRegion(x: 0, y: 0, width: source.width, height: source.height), background: background)
        var error = 0.0
        for (pixel, expected) in zip(result, truth) {
            for channel in 0..<3 {
                let value = pixel[channel]
                guard value.isFinite else { throw HexelsError.gpu("Nonfinite held-out rendering") }
                let difference = Double(min(1, max(0, value))) - Double(expected[channel])
                error += difference * difference
            }
        }
        return error / Double(truth.count * 3)
    }

    func surfaceTexture(_ mesh: TriangleSurface, for url: URL, view: HexelCamera?) async throws -> SurfaceTexture {
        releaseImages()
        let workspace = await PlatformDeviceState.capabilities().maxWorkspaceMiB
        guard workspace >= 128 else { throw HexelsError.resourceLimit("Limited memory for photo textures") }
        guard let bundle, let sceneDirectory, let trainer,
              url == capturedSurface || url == Self.fusedSurfaceURL(in: sceneDirectory, step: trainer.stepCount) else {
            throw HexelsError.invalid("The surface does not belong to the active scene")
        }
        return try SurfaceTexture.build(surface: mesh, bundle: bundle, training: selectedTraining,
                                        view: view, compact: workspace < 384)
    }

    func fuseTrainedSurface() throws -> URL {
        guard let trainer, trainer.stepCount > 0, let bundle, let sceneDirectory else {
            throw HexelsError.invalid("Refine the current scene before fusing a surface")
        }
        let destination = Self.fusedSurfaceURL(in: sceneDirectory, step: trainer.stepCount)
        let colored = destination.deletingPathExtension().appendingPathExtension("ply")
        if FileManager.default.fileExists(atPath: destination.path),
           FileManager.default.fileExists(atPath: colored.path),
           FileManager.default.fileExists(atPath: destination.appendingPathExtension("json").path) { return destination }
        let workspace = capabilities?.maxWorkspaceMiB ?? 128
        func check() throws {
            try Task.checkCancellation()
            let state = ProcessInfo.processInfo.thermalState
            if state == .serious || state == .critical { throw TrainingPause(reason: "Surface fusion stopped for device thermal pressure.") }
        }
        releaseImages()
        let fineGrid = workspace >= 384 && os_proc_available_memory() >= 384 << 20
        let fused = try V1SurfaceFusion.reconstruct(trainer: trainer, bundle: bundle, training: selectedTraining,
                                                     compact: workspace < 384, fineGrid: fineGrid, check: check)
        try check()
        // Publish both formats and their receipt together, including after cancellation.
        let staging = sceneDirectory.appendingPathComponent(".surface-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: staging) }
        let stagedOBJ = staging.appendingPathComponent(destination.lastPathComponent)
        try SurfaceExport.writeOBJ(fused.surface, to: stagedOBJ)
        try check()
        try SurfaceExport.writePLY(fused.surface, to: staging.appendingPathComponent(colored.lastPathComponent))
        let metadata: [String: Any] = ["step": trainer.stepCount, "views": fused.integratedViews,
            "voxel_size": fused.voxelSize, "active_voxels": fused.activeVoxels,
            "color": "training-view sRGB at predicted surfaces", "colored_ply": colored.lastPathComponent,
            "vertices": fused.surface.vertices.count, "triangles": fused.surface.triangles.count]
        try JSONSerialization.data(withJSONObject: metadata, options: [.prettyPrinted, .sortedKeys])
            .write(to: stagedOBJ.appendingPathExtension("json"), options: .atomic)
        try check()
        try FileManager.default.moveItem(at: staging, to: destination.deletingLastPathComponent())
        return destination
    }

    private static func fusedSurfaceURL(in directory: URL, step: Int) -> URL {
        directory.appendingPathComponent("surface_v2_\(step)", isDirectory: true)
            .appendingPathComponent("fused_surface_step_\(step).obj")
    }

    /// Exercise the same intermediate cameras as Find angles. Keep the images
    /// beside this test fit, outside the Files share and the editable backup.
    func exportAngleCheck() throws {
        guard let sceneDirectory, let trainer, trainer.stepCount > 0,
              selectedTraining.count >= 2 else { throw HexelsError.invalid("Build the memory before checking angles.") }
        defer { releaseImages() }
        let directory = sceneDirectory.appendingPathComponent("angle-check", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var records = [[String: Any]]()
        for pair in DevicePolicy.selectTrainingIndices(Array(0..<(selectedTraining.count - 1)), limit: 8) {
            let support = try checkAngle(pair: pair)
            let start = ProcessInfo.processInfo.systemUptime
            let view = try inspect(Inspection(position: Float(pair) + 0.5), live: true)
            let elapsed = ProcessInfo.processInfo.systemUptime - start
            try BenchmarkImages.writePNG(view.image, to: directory.appendingPathComponent("pair-\(pair).png"))
            records.append(["pair": pair, "coverage": support.coverage, "agreement": support.agreement,
                            "guided": view.guided, "render_ms": elapsed * 1000])
        }
        let pose = try openingView()
        let initial = try inspect(pose)
        try BenchmarkImages.writePNG(initial.image, to: directory.appendingPathComponent("opening.png"))
        let data: [String: Any] = ["step": trainer.stepCount, "views": selectedTraining.count,
            "opening": pose.position, "guided": initial.guided, "angles": records]
        try JSONSerialization.data(withJSONObject: data, options: [.sortedKeys, .prettyPrinted])
            .write(to: directory.appendingPathComponent("angles.json"), options: .atomic)
    }

    func exportDeviceCheck(_ report: URL) throws {
        let directory = URL.documentsDirectory.appendingPathComponent("DeviceChecks", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(contentsOf: report).write(to: directory.appendingPathComponent(report.lastPathComponent), options: .atomic)
    }

    func exportPreparationCheck(includeSeeds: Bool = false) throws {
        guard let bundle else { throw HexelsError.invalid("The local scene is not ready") }
        if includeSeeds {
            let directory = URL.documentsDirectory.appendingPathComponent("DeviceChecks", isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try bundle.initialParameters.withUnsafeBytes {
                try Data($0).write(to: directory.appendingPathComponent("registration_parameters.f32"), options: .atomic)
            }
        }
        try exportDeviceCheck(bundle.url.appendingPathComponent("manifest.json"))
    }

    func exportPreparationFailure(inputCount: Int, message: String) throws {
        let directory = URL.documentsDirectory.appendingPathComponent("DeviceChecks", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let diagnostic: [String: Any] = ["input_files": inputCount, "error": message,
                                        "observed_at": Date().timeIntervalSince1970]
        try JSONSerialization.data(withJSONObject: diagnostic, options: [.sortedKeys])
            .write(to: directory.appendingPathComponent("registration_failure.json"), options: .atomic)
    }

    func exportPage(includePhotos: Bool) throws -> (URL, URL) {
        guard let resources = Bundle.main.resourceURL, let bundle else { throw CocoaError(.fileNoSuchFile) }
        releaseImages()
        let scene = try exportViewer()
        let textures = includePhotos ? OfflineViewer.Textures(bundle: bundle, training: selectedTraining) : nil
        return (scene, try OfflineViewer.write(scene: scene, resources: resources, textures: textures))
    }

    func exportViewer() throws -> URL {
        guard let trainer, let bundle, let sceneDirectory else { throw HexelsError.invalid("Open a scene first") }
        try Task.checkCancellation()
        let destination = sceneDirectory.appendingPathComponent("scene_step_\(trainer.stepCount).hexview")
        try bundle.writeViewer(parameters: trainer.parameters, to: destination)
        return destination
    }

    /// Export learned hard-support surface patches; these do not fuse into a watertight mesh.
    func exportHexelSurface() throws -> URL {
        try Task.checkCancellation()
        guard let trainer, let sceneDirectory, let bundle else { throw HexelsError.invalid("Open or capture a scene first") }
        let destination = sceneDirectory.appendingPathComponent("hexel_surface_step_\(trainer.stepCount).ply")
        if FileManager.default.fileExists(atPath: destination.path) { return destination }
        let parameters = trainer.parameters
        var visible: [Float] = []
        visible.reserveCapacity(parameters.count)
        for offset in stride(from: 0, to: parameters.count, by: 20) {
            let logit = parameters[offset + 18]
            // Cells whose maximum optical opacity is under 1% add little useful surface geometry.
            if logit >= log(Float(0.01) / Float(0.99)) {
                visible.append(contentsOf: parameters[offset..<(offset + 20)])
            }
        }
        guard !visible.isEmpty else { throw HexelsError.invalid("No visible Hexels to export; refine the scene first") }
        let cells = visible.count / 20
        try Task.checkCancellation()
        let description: [String: Any] = [
            "schema_version": 1, "surface_kind": "independent_hexagonal_patches_not_fused_or_watertight",
            "optimizer_step": trainer.stepCount, "bundle_fingerprint": bundle.fingerprint,
            "checkpoint_context": trainer.checkpointContext ?? "", "exported_cells": visible.count / 20,
            "vertices": cells * 7, "triangles": cells * 6,
            "minimum_cell_opacity": 0.01, "optical_alpha_and_soft_tails_exported": false,
            "color": "encoded sRGB vertex colors from trained spatial RGB; clipped to bytes",
        ]
        let metadata = try JSONSerialization.data(withJSONObject: description, options: [.sortedKeys, .prettyPrinted])
        try SurfaceExport.writeHexelPatches(parameters: visible, to: destination, check: { try Task.checkCancellation() })
        do { try metadata.write(to: destination.appendingPathExtension("json"), options: .atomic) }
        catch { try? FileManager.default.removeItem(at: destination); throw error }
        return destination
    }

    /// Optional capture provenance must refer to an actual bounded local file inside this scene.
    private static func sceneMetadata(in root: URL, trainingViews: Int) throws -> (surface: URL?, inputs: Int?, hasDepth: Bool, guided: Bool) {
        let metadata = try Data(contentsOf: root.appendingPathComponent("manifest.json"))
        let manifest = try JSONSerialization.jsonObject(with: metadata) as? [String: Any]
        // Count only the images offered to registration. Reserved views and
        // any later device-specific training limit are separate decisions.
        var inputs: Int?
        if let source = manifest?["provenance"] as? [String: Any], source["sfm"] is [String: Any],
           source["prepared_views"] as? Int == trainingViews,
           let count = source["input_views"] as? Int, count >= trainingViews, count <= DevicePolicy.maximumFrames {
            inputs = count
        }
        let rows = manifest?["frames"] as? [[String: Any]] ?? []
        let depthCount = rows.filter { $0["split"] as? String == "train" && $0["depth_file"] is String }.count
        let source = manifest?["provenance"] as? [String: Any]
        let guided = source?["source"] as? String == "local ARSession guided capture"
            && source?["seed_rgb_and_depth_use_heldout_frames"] as? Bool == false
        let hasDepth = guided && source?["depth_stereo_version"] == nil && (8...256).contains(trainingViews) && depthCount * 2 >= trainingViews
        guard let value = manifest?["captured_surface_file"] else { return (nil, inputs, hasDepth, guided) }
        guard let relative = value as? String, !relative.isEmpty, !relative.hasPrefix("/"),
              !relative.split(separator: "/").contains("..") else {
            throw HexelsError.invalid("Captured surface path must stay inside its scene")
        }
        let parent = root.standardizedFileURL.resolvingSymlinksInPath()
        let candidate = parent.appendingPathComponent(relative).standardizedFileURL.resolvingSymlinksInPath()
        guard candidate.path.hasPrefix(parent.path + "/"), ["obj", "ply"].contains(candidate.pathExtension.lowercased()) else {
            throw HexelsError.invalid("Captured surface must be a local OBJ or PLY inside its scene")
        }
        let properties = try candidate.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard properties.isRegularFile == true, properties.isSymbolicLink != true,
              let size = properties.fileSize, size > 0, size <= 128 * 1024 * 1024 else {
            throw HexelsError.resourceLimit("Captured surface is absent or exceeds its 128 MiB file limit")
        }
        return (candidate, inputs, hasDepth, guided)
    }
    @discardableResult func saveCheckpoint() throws -> URL {
        guard let trainer, let sceneDirectory else { throw HexelsError.invalid("Import a scene first") }
        let url = sceneDirectory.appendingPathComponent("checkpoint.hexstate")
        try trainer.saveCheckpoint(to: url); return url
    }
    func snapshot() async throws -> Snapshot { try await snapshot(at: previewIndex, reference: showingReference) }
    private func snapshot(at index: Int, reference: Bool, refresh: Bool = true, nativeCamera: Bool = false) async throws -> Snapshot {
        // The cached initial snapshot follows the transactional commit and cannot cancel it.
        if refresh || previewPixels.isEmpty { try Task.checkCancellation() }
        guard let bundle, let trainer, let sceneRoot, let sceneDirectory, let capabilities else { throw HexelsError.invalid("Import a scene first") }
        let frame = bundle.frames[index]
        let isNovel = !nativeCamera && !reference && index == previewIndex && novelCamera != nil
        let camera = isNovel ? novelCamera! : Self.camera(frame, longEdge: edge)
        if refresh || previewPixels.isEmpty {
            if isNovel {
                previewPixels = try renderNovel(camera, trainer: trainer, bundle: bundle).pixels
            } else {
                previewPixels = reference ? try image(for: frame, bundle: bundle) :
                    try trainer.render(camera: camera, background: bundle.background,
                                       exposure: displayExposure(camera, trainer: trainer, bundle: bundle), viewDependent: true)
            }
            lastPreviewUpdate = Date(); previewRevision += 1
        }
        let checkpoint = sceneDirectory.appendingPathComponent("checkpoint.hexstate")
        let patchSurface = sceneDirectory.appendingPathComponent("hexel_surface_step_\(trainer.stepCount).ply")
        let fusedSurface = Self.fusedSurfaceURL(in: sceneDirectory, step: trainer.stepCount)
        let early = Self.fusedSurfaceURL(in: sceneDirectory, step: 1000).deletingPathExtension().appendingPathExtension("ply")
        let supportsNativeDetail = detailTestView(bundle) != nil && selectedTraining.contains { Self.hasDetailSource(bundle.frames[$0]) }
        return Snapshot(root: sceneRoot, frameName: isNovel ? "Between views · synthesized viewpoint" : "\(frame.name) (\(frame.split))", frameCount: bundle.frames.count,
            primitiveCount: trainer.parameterCount / 20, width: camera.width, height: camera.height,
            pixels: previewPixels, step: trainer.stepCount, loss: lastLoss,
            checkpoint: FileManager.default.fileExists(atPath: checkpoint.path) ? checkpoint : nil,
            settings: settings, capabilities: capabilities,
            importedPhotoCount: importedPhotoCount,
            availableTrainingViewCount: bundle.frames.filter { $0.split == "train" }.count,
            selectedTrainingViewCount: selectedTraining.count,
            sourceImageLongEdge: bundle.frames.map { max($0.width,$0.height) }.max() ?? 0,
            effectiveImageLongEdge: edge, telemetry: telemetry, heldOutPSNR: heldOutPSNR,
            reportURL: reportDirectory?.appendingPathComponent("report.json"),
            capturedSurfaceURL: capturedSurface,
            hexelSurfaceURL: FileManager.default.fileExists(atPath: patchSurface.path) ? patchSurface : nil,
            fusedSurfaceURL: FileManager.default.fileExists(atPath: fusedSurface.path) ? fusedSurface : nil,
            previewCamera: camera,
            earlySurfaceURL: trainer.stepCount > 1000 && FileManager.default.fileExists(atPath: early.path) ? early : nil,
            hasHeldOutViews: bundle.frames.contains { $0.split == "test" },
            hasTrainingDepth: hasTrainingDepth,
            canRefitSeeds: canRefitSeeds,
            photoQuality: photoQuality, hasViewColors: trainer.hasViewColors, detailEdge: activeDetailEdge,
            nativeTileActive: nativeTileActive, detailPassSteps: detailPassSteps(),
            supportsNativeDetail: supportsNativeDetail,
            showingReference: reference, isNovelView: isNovel, previewRevision: previewRevision)
    }

    private func prepareSharedDocuments() throws {
        var documents = URL.documentsDirectory
        try FileManager.default.createDirectory(at: documents, withIntermediateDirectories: true)
        var values = URLResourceValues(); values.isExcludedFromBackup = true; try documents.setResourceValues(values)
        let directory = documents.appendingPathComponent("Benchmarks", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }
    private func validateImportSize(_ source: URL, needsCopy: Bool) throws {
        let values = try source.resourceValues(forKeys: [.isDirectoryKey,.isSymbolicLinkKey])
        guard values.isDirectory == true, values.isSymbolicLink != true else { throw HexelsError.invalid("Select a prepared scene folder") }
        let keys: Set<URLResourceKey> = [.fileSizeKey,.isSymbolicLinkKey]
        guard let files = FileManager.default.enumerator(at: source, includingPropertiesForKeys: Array(keys)) else { throw HexelsError.invalid("Cannot read scene folder") }
        var bytes = 0, count = 0
        for case let file as URL in files {
            try Task.checkCancellation()
            let values = try file.resourceValues(forKeys: keys)
            guard values.isSymbolicLink != true else { throw HexelsError.invalid("Scene imports cannot contain symbolic links") }
            bytes += values.fileSize ?? 0; count += 1
            guard bytes <= 8 * 1_073_741_824, count <= 10_000 else { throw HexelsError.resourceLimit("Import exceeds 8 GiB or 10,000 files") }
        }
        // Documents is created before validation. Application Support can be
        // absent on the very first import into a clean app container.
        if needsCopy, let free = try URL.documentsDirectory
            .resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity,
            free < bytes + 256 * 1_048_576 {
            throw HexelsError.resourceLimit("Free storage for the scene and at least 256 MiB for checkpoints before importing.")
        }
    }
}
