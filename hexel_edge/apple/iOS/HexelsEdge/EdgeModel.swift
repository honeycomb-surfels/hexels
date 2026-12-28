import Foundation
import HexelsMetal
import Combine
import CoreTransferable
import PhotosUI
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Photos only guarantees access during the transfer. Keep the original bytes
/// (including EXIF) until the caller moves the file into its private batch.
private protocol MediaKind: Sendable { static var type: UTType { get } }
private enum Still: MediaKind { static let type = UTType.image }
private enum Clip: MediaKind { static let type = UTType.movie }

private final class PickedMedia<Kind: MediaKind>: Transferable {
    let url: URL

    private init(copying source: URL) throws {
        url = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(source.pathExtension)
        do { try FileManager.default.copyItem(at: source, to: url) }
        catch { try? FileManager.default.removeItem(at: url); throw error }
    }

    deinit { try? FileManager.default.removeItem(at: url) }

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: Kind.type) { received in
            try Task.checkCancellation()
            return try PickedMedia(copying: received.file)
        }
    }
}

@MainActor
final class EdgeModel: ObservableObject {
    @Published private(set) var image: UIImage?
    private(set) var project: URL?
    @Published private(set) var isBusy = false
    @Published private(set) var isPreparing = false
    @Published private(set) var photoProgress: Double?
    @Published private(set) var draftViews: [CGImage] = []
    @Published private(set) var isTraining = false
    @Published private(set) var status = "Choose photos, capture a scene or open a prepared folder."
    @Published private(set) var frameName = ""
    @Published private(set) var step = 0
    @Published private(set) var loss: Float?
    @Published private(set) var checkpoint: URL?
    @Published var error: String?
    @Published var settings = SceneSettings() {
        didSet {
            guard !isBusy, image != nil,
                  settings.preset != oldValue.preset || settings.additionalSteps != oldValue.additionalSteps else { return }
            let requested = settings
            Task {
                do { try await worker.updateRuntimeSettings(requested) }
                catch { self.error = error.localizedDescription }
            }
        }
    }
    @Published private(set) var capabilities = PlatformDeviceState.capabilities()
    @Published private(set) var telemetry: DeviceTelemetry?
    @Published private(set) var heldOutPSNR: Double?
    @Published private(set) var reportURL: URL?
    @Published private(set) var capturedSurfaceURL: URL?
    @Published private(set) var hexelSurfaceURL: URL?
    @Published private(set) var viewerURL: URL?
    @Published private(set) var pageURL: URL?
    @Published private(set) var fusedSurfaceURL: URL?
    private(set) var previewCamera: HexelCamera?
    @Published private(set) var earlySurfaceURL: URL?
    @Published private(set) var hasHeldOutViews = false
    @Published private(set) var sourceResolutionPSNR: Double?
    @Published private(set) var photoViewPSNR: Double?
    @Published private(set) var viewColorProgress: Double?
    @Published private(set) var hasViewColors = false
    @Published private(set) var photoQuality: TrainingWorker.PhotoQuality?
    @Published private(set) var hasTrainingDepth = false
    @Published private(set) var canRefitSeeds = false
    @Published private(set) var detailEdge: Int?
    @Published private(set) var benchmarkStatus = "Ready"
    @Published private(set) var benchmarkProgress = 0.0
    @Published private(set) var isBenchmarking = false
    @Published private(set) var isEvaluating = false
    @Published private(set) var importedPhotoCount: Int?
    @Published private(set) var availableTrainingViewCount = 0
    @Published private(set) var selectedTrainingViewCount = 0
    @Published private(set) var sourceImageLongEdge = 0
    @Published private(set) var effectiveImageLongEdge = 0
    @Published private(set) var primitiveCount = 0
    @Published private(set) var trainingGoalStep: Int?
    @Published private(set) var trainingProgress = 0.0
    @Published private(set) var estimatedRemainingSeconds: Double?
    @Published private(set) var isShowingReference = false
    @Published private(set) var isNovelView = false
    @Published private(set) var supportsNativeDetail = false
    @Published private(set) var isDetailTesting = false
    @Published private(set) var detailStatus = "Ready"
    @Published private(set) var beforeDetailPSNR: Double?
    @Published private(set) var afterDetailPSNR: Double?
    @Published private(set) var beforeDetailImage: URL?
    @Published private(set) var afterDetailImage: URL?
    @Published private(set) var uhdExportURL: URL?
    @Published private(set) var isExportingUHD = false
    @Published var exploring = false
    @Published private(set) var preparationSaved = false
    var liveInspection = false
    var movingCamera = false
    private var detailPassSteps = 0
    @Published private(set) var nativeTileActive = false
    let worker = TrainingWorker()
    private var task: Task<Void, Never>?
    private var didHandleLaunch = false
    private var runStartStep = 0
    private var backgroundPause = false
    private var previewRevision = -1
    private var memoryWarning: AnyCancellable?
    private var memoryPause = false

    init() {
        memoryWarning = NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)
            .sink { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if self.isBusy {
                        self.memoryPause = true
                        self.task?.cancel()
                    }
                    await self.worker.releaseImages()
                }
            }
    }

    func restore() {
        guard !isBusy, !didHandleLaunch else { return }
        didHandleLaunch = true
        let arguments = ProcessInfo.processInfo.arguments
        if let folder = argument("--benchmark-folder", in: arguments) {
            launchBenchmark(folder: folder, arguments: arguments); return
        }
        if let folder = argument("--registration-folder", in: arguments), let url = localDocumentsFolder(folder) {
            do {
                let files = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles])
                let onlyFiles = try files.filter { try $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true }
                let build = arguments.contains("--build-memory")
                registerMedia(onlyFiles, exportCheck: !build, automatic: build)
            } catch { self.error = error.localizedDescription }
            return
        }
        isBusy = true
        task = Task {
            defer { isBusy = false }
            do {
                if let snapshot = try await worker.restoreLastScene() { try apply(snapshot, resetSettings: true) }
            } catch { self.error = error.localizedDescription }
        }
    }

    func selectPreset(_ preset: QualityPreset) {
        var proposed = DevicePolicy.settings(for: preset, capabilities: capabilities)
        if sourceImageLongEdge > 0 { proposed.imageLongEdge = min(proposed.imageLongEdge, sourceImageLongEdge) }
        if availableTrainingViewCount > 0 { proposed.trainingViewLimit = min(proposed.trainingViewLimit, availableTrainingViewCount) }
        proposed.memoryGoal = settings.memoryGoal
        proposed.refinementStart = settings.refinementStart
        proposed.progressive = settings.progressive
        settings = proposed
    }

    /// A small scene can clamp both preset limits. Do not carry that clamp
    /// into the next import when the last fit already used every view.
    private var newSceneSettings: SceneSettings {
        var requested = settings
        if image != nil {
            requested.memoryGoal = nil
            requested.refinementStart = nil
            requested.progressive = nil
            let defaults = DevicePolicy.settings(for: settings.preset, capabilities: capabilities)
            if requested.trainingViewLimit == availableTrainingViewCount {
                requested.trainingViewLimit = max(defaults.trainingViewLimit, requested.trainingViewLimit)
            }
            if requested.imageLongEdge == sourceImageLongEdge {
                requested.imageLongEdge = max(defaults.imageLongEdge, requested.imageLongEdge)
            }
        }
        return requested
    }

    func importScene(_ url: URL) {
        guard !isBusy else { return }
        isBusy = true; status = "Copying and validating the local scene…"
        let requested = newSceneSettings
        task = Task {
            defer { isBusy = false }
            do { try apply(try await worker.importScene(from: url, settings: requested), resetSettings: true) }
            catch { self.error = error.localizedDescription; status = "Scene import failed." }
        }
    }

    func openMemory(_ item: MemoryItem) {
        if item.isPreparing {
            prepareScene(label: "Resuming \(item.title)…", automatic: true) {
                self.preparationSaved = true
                return try await self.worker.resumePreparation(item.id, settings: self.settings, progress: self.updateStage)
            }
        } else {
            prepareScene(label: "Opening \(item.title)…") {
                try await self.worker.openMemory(item.id)
            }
        }
    }

    func buildCapture(_ url: URL) {
        prepareScene(label: "Preparing your capture…", automatic: true) {
            try await self.worker.importScene(from: url, settings: self.newSceneSettings)
        }
    }

    func registerVideo(_ item: PhotosPickerItem) {
        prepareScene(label: "Getting your video…", automatic: true) {
            guard let clip = try await item.loadTransferable(type: PickedMedia<Clip>.self) else {
                throw HexelsError.invalid("Open this video in Photos to download it first, then try again.")
            }
            defer { withExtendedLifetime(clip) {} }
            try Task.checkCancellation()
            return try await self.worker.registerMedia([clip.url], settings: self.newSceneSettings, staged: self.staged, progress: self.updateStage)
        }
    }

    private var staged: @Sendable () -> Void {
        { [weak self] in
            Task { @MainActor [weak self] in
                if let self, self.isPreparing { self.preparationSaved = true }
            }
        }
    }

    private var updateStage: @Sendable (String) -> Void {
        { [weak self] stage in
            Task { @MainActor [weak self] in
                if let self, self.isPreparing, self.task?.isCancelled == false { self.status = stage }
            }
        }
    }

    func registerPhotos(_ selection: [PhotosPickerItem], automatic: Bool = false) {
        guard (8...256).contains(selection.count) else {
            error = "Choose 8–256 overlapping photos in capture order."
            return
        }
        prepareScene(label: "Preparing \(selection.count) photos…", automatic: automatic) {
            let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
            let files = FileManager.default
            try files.createDirectory(at: directory, withIntermediateDirectories: false)
            defer { try? files.removeItem(at: directory) }
            var urls: [URL] = []
            for (index, item) in selection.enumerated() {
                try Task.checkCancellation()
                self.status = "Importing photo \(index + 1) of \(selection.count)"
                self.photoProgress = Double(index) / Double(selection.count)
                guard let photo = try await item.loadTransferable(type: PickedMedia<Still>.self) else {
                    throw CocoaError(.fileReadUnknown, userInfo: [
                        NSLocalizedDescriptionKey: "Photos could not provide image \(index + 1). Try opening it in Photos or importing it from Files."
                    ])
                }
                try Task.checkCancellation()
                // Registration sorts by filename. Keep the chosen order even
                // for photos from different cameras with duplicate filenames.
                let target = directory.appendingPathComponent(String(format: "%04d", index))
                    .appendingPathExtension(photo.url.pathExtension)
                try withExtendedLifetime(photo) { try files.moveItem(at: photo.url, to: target) }
                urls.append(target)
                if index == 0 { self.draftViews = await self.worker.draft(target) }
            }
            self.photoProgress = nil
            self.status = "Aligning \(urls.count) photos and building 3D geometry…"
            return try await self.worker.registerMedia(urls, settings: self.newSceneSettings, staged: self.staged, progress: self.updateStage)
        }
    }

    func registerMedia(_ urls: [URL], exportCheck: Bool = false, automatic: Bool = false) {
        prepareScene(label: "Reading local files…", automatic: automatic) {
            do {
                let images = urls.filter { $0.pathExtension.lowercased() != "json" }
                if let first = images.first, images.count > 1 {
                    self.draftViews = await self.worker.draft(first)
                }
                let prepared = try await self.worker.registerMedia(urls, settings: self.newSceneSettings, staged: self.staged, progress: self.updateStage)
                if exportCheck {
                    let arguments = ProcessInfo.processInfo.arguments
                    try await self.worker.exportPreparationCheck(includeSeeds: arguments.contains("--registration-export-seeds"))
                    if arguments.contains("--registration-pipeline-check") {
                        return try await self.finishDevicePipelineCheck()
                    }
                }
                return prepared
            } catch {
                if exportCheck || ProcessInfo.processInfo.arguments.contains("--registration-folder") {
                    try? await self.worker.exportPreparationFailure(inputCount: urls.count, message: error.localizedDescription)
                }
                throw error
            }
        }
    }

    func rebuildCapture() {
        guard hasTrainingDepth || canRefitSeeds, !isBusy else { return }
        let requested = DevicePolicy.memorySettings(capabilities: capabilities)
        let depth = hasTrainingDepth
        prepareScene(label: depth ? "Combining photos and depth in a new memory…" : "Preparing a new V1 fit…",
                     buildCopy: true) {
            try await self.worker.rebuildStereo(settings: requested, useDepth: depth, reuseSeeds: !depth)
        }
    }

    func rebuildStereo(repairWalk: Bool = false) {
        guard image != nil else { return }
        prepareScene(label: "Building RGB stereo geometry from the calibrated images…") {
            try await self.worker.rebuildStereo(settings: self.settings, repairWalk: repairWalk)
        }
    }

    private func prepareScene(label: String, automatic: Bool = false, buildCopy: Bool = false,
                              operation: @escaping @MainActor () async throws -> TrainingWorker.Snapshot) {
        guard !isBusy else { return }
        if automatic {
            guard capabilities.supportsMetal else {
                error = "Building a memory needs an iPhone or iPad with Apple7 or newer Metal support."
                return
            }
            settings = DevicePolicy.memorySettings(capabilities: capabilities)
        }
        status = label; isBusy = true; isPreparing = true; preparationSaved = false
        task = Task {
            let previousIdleTimerSetting = UIApplication.shared.isIdleTimerDisabled
            UIApplication.shared.isIdleTimerDisabled = true
            var shouldTrain = false
            defer {
                UIApplication.shared.isIdleTimerDisabled = previousIdleTimerSetting
                isBusy = false; isPreparing = false; photoProgress = nil; draftViews = []
                if shouldTrain && !Task.isCancelled { buildMemory() }
            }
            do {
                try apply(try await operation(), resetSettings: true)
                shouldTrain = (automatic || buildCopy) && step == 0
            }
            catch where Task.isCancelled || error is CancellationError {
                status = preparationSaved ? "Your photos are saved. Tap Resume in Memories to continue." : "Preparation cancelled"
            }
            catch { status = "Preparation stopped"; self.error = error.localizedDescription }
        }
    }

    func applySettings() {
        guard !isBusy, image != nil else { return }
        isBusy = true
        let requested = settings
        task = Task {
            defer { isBusy = false }
            do {
                try apply(try await worker.applySettings(requested), resetSettings: true)
                status = "New fit from prepared seeds. The previous checkpoint is retained."
            } catch { self.error = error.localizedDescription }
        }
    }

    var remaining: Int { max(0, (settings.memoryGoal ?? (step == 0 ? 2_000 : 0)) - step) }

    func buildMemory() {
        guard !isBusy, image != nil else { return }
        let count = settings.memoryBuildSteps(step: step, detailPassSteps: detailPassSteps)
        run(additionalSteps: count, benchmark: false, warmupDelay: 0,
            requireUnplugged: false, minimumSeconds: 0, maximumSeconds: 1800, personal: true)
    }

    func refineMemory(to goal: Int) {
        guard remaining == 0, goal > step, goal <= 30_000 else { return }
        run(additionalSteps: goal - step, benchmark: false, warmupDelay: 0,
            requireUnplugged: false, minimumSeconds: 0, maximumSeconds: 1800, personal: true)
    }

    private func fitViewColors() async throws -> Bool {
        try Task.checkCancellation()
        let count = try await worker.beginViewColors()
        guard count > 0 else { return false }
        viewColorProgress = 0
        defer { viewColorProgress = nil }
        do {
            var done = 0
            while done < count {
                try Task.checkCancellation()
                if liveInspection && movingCamera {
                    try await Task.sleep(for: .milliseconds(60))
                    continue
                }
                done = try await worker.advanceViewColors()
                viewColorProgress = Double(done) / Double(count)
            }
            return true
        } catch {
            await worker.cancelViewColors()
            throw error
        }
    }

    func improveViewColors() {
        guard !isBusy, image != nil, !hasViewColors else { return }
        isBusy = true
        task = Task {
            defer { isBusy = false }
            do {
                guard try await fitViewColors() else {
                    throw TrainingPause(reason: "Color fitting needs four training photos and more available memory.")
                }
                checkpoint = try await worker.saveCheckpoint()
                try apply(try await worker.snapshot())
                status = "View colors saved."
            } catch is CancellationError {
                status = "Stopped fitting colors."
            } catch { self.error = error.localizedDescription }
        }
    }

    func train(additionalSteps: Int) {
        run(additionalSteps: additionalSteps, benchmark: false, warmupDelay: 0,
            requireUnplugged: false, minimumSeconds: 0, maximumSeconds: 1800)
    }

    func startBenchmark(additionalSteps: Int = 30_000, warmupDelay: Int = 30, requireUnplugged: Bool = true) {
        run(additionalSteps: additionalSteps, benchmark: true, warmupDelay: warmupDelay,
            requireUnplugged: requireUnplugged, minimumSeconds: 1200, maximumSeconds: 1800)
    }

    func startDetailTest() {
        guard supportsNativeDetail, step > 0 else { return }
        run(additionalSteps: 256, benchmark: false, warmupDelay: 0,
            requireUnplugged: true, minimumSeconds: 0, maximumSeconds: 600, nativeDetail: true)
    }

    private func run(additionalSteps: Int, benchmark: Bool, warmupDelay: Int,
                     requireUnplugged: Bool, minimumSeconds: Double, maximumSeconds: Double,
                     nativeDetail: Bool = false, exportMatchedMetrics: Bool = false, personal: Bool = false) {
        guard !isBusy, image != nil else { return }
        isBusy = true; isTraining = true; isBenchmarking = benchmark; backgroundPause = false; memoryPause = false
        isDetailTesting = nativeDetail
        if nativeDetail {
            beforeDetailPSNR = nil; afterDetailPSNR = nil
            beforeDetailImage = nil; afterDetailImage = nil
            detailStatus = "Checking the held-out native view"
        }
        runStartStep = step
        let requestedSteps = max(1, min(additionalSteps, 100_000))
        if !nativeDetail { settings.additionalSteps = requestedSteps }
        if personal {
            if step == 0 || step >= (settings.memoryGoal ?? 0) {
                settings.refinementStart = max(2_000, step)
            }
            settings.memoryGoal = step + requestedSteps
        }
        estimatedRemainingSeconds = nil
        let requestedSettings = settings
        let deviceCheck = personal && ProcessInfo.processInfo.arguments.contains("--build-memory")
        var requestedGoal = step + requestedSteps
        trainingGoalStep = requestedGoal; trainingProgress = 0; benchmarkProgress = 0
        task = Task {
            var began = false
            let previousIdleTimerSetting = UIApplication.shared.isIdleTimerDisabled
            UIApplication.shared.isIdleTimerDisabled = true
            defer {
                UIApplication.shared.isIdleTimerDisabled = previousIdleTimerSetting
                isBusy = false; isTraining = false; isBenchmarking = false; isDetailTesting = false; trainingGoalStep = nil
            }
            do {
                try await worker.updateRuntimeSettings(requestedSettings)
                let canEvaluate = personal ? false : await worker.hasHeldOutViews()
                if benchmark && !canEvaluate { throw TrainingPause(reason: "A benchmark needs a prepared scene with fixed held-out views.") }
                let warmup = benchmark ? min(20, requestedSteps) : 0
                if warmup > 0 {
                    benchmarkStatus = "Warming up: excluded from battery measurement"
                    try apply(try await worker.trainBatch(steps: warmup))
                }
                // Warmup updates remain real saved work, but are outside the measured step budget.
                runStartStep = step; requestedGoal = step + requestedSteps; trainingGoalStep = requestedGoal
                if benchmark {
                    for seconds in stride(from: max(0,warmupDelay), through: 1, by: -1) {
                        try Task.checkCancellation()
                        benchmarkStatus = "Unplug the cable · starts in \(seconds)s"
                        telemetry = await worker.sampleTelemetry()
                        try await Task.sleep(for: .seconds(1))
                    }
                }
                try await worker.beginRun(targetStep: requestedGoal, warmupSteps: warmup, requireUnplugged: requireUnplugged,
                                          nativeDetail: nativeDetail, recording: !personal || deviceCheck, personal: personal)
                began = true; benchmarkStatus = benchmark ? "Measuring on this device" : "Training"
                if nativeDetail {
                    detailStatus = "Rendering the baseline native view"
                    let quality = try await worker.evaluateNativeDetail()
                    beforeDetailPSNR = quality.psnr; beforeDetailImage = quality.imageURL
                    detailStatus = "Refining from native-resolution crops"
                } else if canEvaluate { heldOutPSNR = try await worker.evaluateQuality().psnr_db }
                let started = Date()
                var currentStep = step
                var nextEvaluation = currentStep + 1000
                var lastUIUpdate = Date.distantPast
                while true {
                    try Task.checkCancellation()
                    let elapsed = Date().timeIntervalSince(started)
                    if (currentStep >= requestedGoal && elapsed >= minimumSeconds) || elapsed >= maximumSeconds || currentStep - runStartStep >= 100_000 { break }
                    let remaining = currentStep < requestedGoal ? requestedGoal - currentStep : 10
                    // Never queue expensive updates ahead of a moving camera.
                    if personal && liveInspection && movingCamera {
                        try await Task.sleep(for: .milliseconds(60))
                        continue
                    }
                    let batch = personal && liveInspection ? 1 : (personal && currentStep >= 2_000 ? 4 : 10)
                    let snapshot = try await worker.trainBatch(steps: min(batch, remaining, 100_000 - (currentStep - runStartStep)),
                                                               nativeDetail: nativeDetail, live: personal && selectedTrainingViewCount >= 2)
                    currentStep = snapshot.step
                    if Date().timeIntervalSince(lastUIUpdate) >= 0.5 || currentStep == requestedGoal {
                        try apply(snapshot); lastUIUpdate = Date()
                        trainingProgress = min(1, Double(currentStep - runStartStep) / Double(requestedSteps))
                        let timeProgress = minimumSeconds > 0 ? min(1, elapsed / minimumSeconds) : 1
                        benchmarkProgress = benchmark ? min(trainingProgress,timeProgress) : trainingProgress
                        if let milliseconds = telemetry?.stepMilliseconds {
                            let estimate = personal ? requestedSettings.remainingSeconds(views: selectedTrainingViewCount,
                                start: runStartStep, current: currentStep, goal: requestedGoal, meanMilliseconds: milliseconds)
                                : Double(max(0, requestedGoal - currentStep)) * milliseconds / 1000
                            estimatedRemainingSeconds = max(estimate, minimumSeconds - elapsed)
                        }
                    }
                    if !nativeDetail && canEvaluate && currentStep >= nextEvaluation {
                        isEvaluating = true
                        heldOutPSNR = try await worker.evaluateQuality().psnr_db
                        isEvaluating = false; nextEvaluation = currentStep + 1000
                    }
                }
                if nativeDetail {
                    detailStatus = "Rendering the refined native view"
                    let quality = try await worker.evaluateNativeDetail()
                    afterDetailPSNR = quality.psnr; afterDetailImage = quality.imageURL
                } else if canEvaluate {
                    isEvaluating = true
                    heldOutPSNR = try await worker.evaluateQuality().psnr_db
                    isEvaluating = false
                }
                let complete = currentStep >= requestedGoal && Date().timeIntervalSince(started) >= minimumSeconds
                if complete && personal && requestedSettings.preset == .adaptive && currentStep >= 2_000 {
                    checkpoint = try await worker.saveCheckpoint()
                    do { _ = try await fitViewColors() }
                    catch HexelsError.resourceLimit { /* Keep the completed fit on smaller devices. */ }
                }
                try await worker.finishRun(status: complete ? "complete" : "bounded_limit")
                try apply(try await worker.snapshot())
                if complete && personal && hasHeldOutViews && !deviceCheck && !liveInspection {
                    // Scoring is optional. A cancellation here leaves the saved fit complete.
                    isEvaluating = true
                    photoQuality = try? await worker.measureMemory()
                    photoViewPSNR = photoQuality?.mean
                    isEvaluating = false
                }
                if complete && deviceCheck {
                    // The fit is committed. A failed preview cannot invalidate it.
                    do { try await worker.exportAngleCheck() }
                    catch { self.error = error.localizedDescription }
                }
                if complete && exportMatchedMetrics {
                    let score = try await worker.scorePublishedQuality()
                    sourceResolutionPSNR = score.meanPSNR
                    try await worker.exportDeviceCheck(score.receipt)
                    let surface = try await worker.fuseTrainedSurface()
                    fusedSurfaceURL = surface
                    try await worker.exportDeviceCheck(surface.appendingPathExtension("json"))
                }
                if !personal { benchmarkStatus = complete ? "Complete · report saved" : "Stopped at time/step limit · report saved" }
                if nativeDetail { detailStatus = benchmarkStatus }
                status = "Saved locally at step \(step)."
                if complete { trainingProgress = 1; benchmarkProgress = 1 }
            } catch {
                isEvaluating = false
                do {
                    if began {
                        let cause = backgroundPause ? "backgrounded" : (memoryPause ? "memory_pressure" : "paused")
                        checkpoint = try await worker.finishRun(status: cause, reason: error.localizedDescription)
                    } else {
                        checkpoint = try await worker.saveCheckpoint()
                    }
                    let savedStep = try await worker.currentStepCount()
                    hasViewColors = await worker.hasViewColors()
                    if step != savedStep {
                        heldOutPSNR = nil
                        sourceResolutionPSNR = nil
                        photoViewPSNR = nil; photoQuality = nil
                        viewerURL = nil; pageURL = nil; uhdExportURL = nil
                        fusedSurfaceURL = nil; hexelSurfaceURL = nil
                    }
                    step = savedStep
                    reportURL = await worker.currentReportURL()
                    if !Task.isCancelled && UIApplication.shared.applicationState == .active { try apply(try await worker.snapshot()) }
                    if error is CancellationError {
                        status = memoryPause ? "Paused after an OS memory warning. Saved at step \(step)." : "Paused and saved at step \(step)."
                        benchmarkStatus = status
                    } else if let pause = error as? TrainingPause {
                        status = pause.reason; benchmarkStatus = pause.reason
                    } else { self.error = error.localizedDescription; benchmarkStatus = "Stopped · checkpoint saved" }
                } catch { self.error = error.localizedDescription }
                if nativeDetail { detailStatus = self.error ?? benchmarkStatus }
            }
        }
    }

    func stop() {
        backgroundPause = UIApplication.shared.applicationState != .active
        if isPreparing { status = preparationSaved ? "Pausing preparation…" : "Cancelling preparation…" }
        task?.cancel()
    }

    func save() {
        guard !isBusy, image != nil else { return }
        isBusy = true
        task = Task {
            defer { isBusy = false }
            do { checkpoint = try await worker.saveCheckpoint(); status = "Checkpoint saved locally." }
            catch { self.error = error.localizedDescription }
        }
    }

    func exportViewer() {
        guard !isBusy else { return }
        isBusy = true; status = "Preparing 3D file…"
        task = Task {
            defer { isBusy = false }
            do { viewerURL = try await worker.exportViewer() }
            catch is CancellationError { status = "Viewer export paused." }
            catch { self.error = error.localizedDescription }
        }
    }

    func exportPage(includePhotos: Bool) {
        guard !isBusy else { return }
        isBusy = true; status = "Packaging an offline 3D page…"
        task = Task {
            defer { isBusy = false }
            do {
                let (scene, page) = try await worker.exportPage(includePhotos: includePhotos)
                viewerURL = scene
                pageURL = page
            } catch is CancellationError { status = "Export cancelled." }
            catch { self.error = error.localizedDescription }
        }
    }

    func exportHexelSurface() {
        guard !isBusy, image != nil else { return }
        isBusy = true
        task = Task {
            defer { isBusy = false }
            do {
                let surface = try await worker.exportHexelSurface()
                try Task.checkCancellation()
                hexelSurfaceURL = surface
                status = "Surface patches saved locally. They are separate hexagons, not a fused or watertight mesh."
            } catch is CancellationError { status = "Surface export paused." }
            catch { self.error = error.localizedDescription }
        }
    }

    func surfacePreview(_ url: URL, captured: Bool = false) -> SurfacePreviewItem {
        SurfacePreviewItem(url: url, title: captured ? "Captured surface" : "Fused surface",
                           coloredPLY: captured ? nil : url.deletingPathExtension().appendingPathExtension("ply"),
                           camera: previewCamera, worker: worker)
    }

    func fuseTrainedSurface() {
        guard !isBusy, step > 0 else { return }
        isBusy = true; status = "Fusing depth from the trained V1 scene…"
        task = Task {
            defer { isBusy = false }
            do { fusedSurfaceURL = try await worker.fuseTrainedSurface(); status = "Fused surface saved locally" }
            catch is CancellationError { status = "Surface fusion cancelled" }
            catch { status = "Surface fusion stopped"; self.error = error.localizedDescription }
        }
    }

    func scoreSourceResolution(photoView: Bool = false) {
        guard !isBusy, hasHeldOutViews else { return }
        isBusy = true; isEvaluating = true
        task = Task {
            defer { isBusy = false; isEvaluating = false }
            do {
                let score = try await worker.scorePublishedQuality(photoView: photoView).meanPSNR
                if photoView {
                    photoViewPSNR = score
                    photoQuality = await worker.currentPhotoQuality()
                } else { sourceResolutionPSNR = score }
            }
            catch is CancellationError { status = "Quality check cancelled" }
            catch { self.error = error.localizedDescription }
        }
    }

    func exportUHDView(onReady: @escaping (URL) -> Void) {
        guard !isBusy, supportsNativeDetail else { return }
        isBusy = true; isExportingUHD = true
        task = Task {
            defer { isBusy = false; isExportingUHD = false }
            do {
                let export = try await worker.exportUHDView()
                uhdExportURL = export
                onReady(export)
            } catch is CancellationError { status = "4K export paused" }
            catch { self.error = error.localizedDescription }
        }
    }

    func novelView() { performPreview { try await self.worker.novelView() } }
    func nextView() { performPreview { try await self.worker.changeView(by: 1) } }
    func previousView() { performPreview { try await self.worker.changeView(by: -1) } }
    func showReference() { performPreview { try await self.worker.setReference(true) } }
    func showReconstruction() { performPreview { try await self.worker.setReference(false) } }
    func refreshPreview() { performPreview { try await self.worker.snapshot() } }

    private func performPreview(_ operation: @escaping @MainActor () async throws -> TrainingWorker.Snapshot) {
        guard !isBusy, image != nil else { return }
        isBusy = true
        task = Task {
            defer { isBusy = false }
            do { try apply(try await operation()) }
            catch is CancellationError { status = "Preview paused." }
            catch { self.error = error.localizedDescription }
        }
    }

    func evaluateQuality() {
        guard !isBusy, image != nil else { return }
        isBusy = true; isEvaluating = true; memoryPause = false; backgroundPause = false
        task = Task {
            defer { isBusy = false; isEvaluating = false }
            var began = false
            do {
                try await worker.beginRun(targetStep: step, warmupSteps: 0, requireUnplugged: false)
                began = true
                heldOutPSNR = try await worker.evaluateQuality().psnr_db
                try await worker.finishRun(status: "evaluation")
                try apply(try await worker.snapshot())
            } catch {
                if began { _ = try? await worker.finishRun(status: backgroundPause ? "backgrounded" : (memoryPause ? "memory_pressure" : "paused"), reason: error.localizedDescription) }
                reportURL = await worker.currentReportURL()
                if error is CancellationError { status = "Evaluation paused; local checkpoint saved." }
                else { self.error = error.localizedDescription }
            }
        }
    }

    private func launchBenchmark(folder: String, arguments: [String]) {
        guard let url = localDocumentsFolder(folder) else { return }
        let preset = argument("--benchmark-preset", in: arguments).flatMap(QualityPreset.init(rawValue:)) ?? .high
        selectPreset(preset)
        if let edge = argument("--benchmark-image-long-edge", in: arguments).flatMap(Int.init) { settings.imageLongEdge = edge }
        if let views = argument("--benchmark-views", in: arguments).flatMap(Int.init) { settings.trainingViewLimit = views }
        let steps = argument("--benchmark-steps", in: arguments).flatMap(Int.init) ?? 30_000
        let delay = argument("--benchmark-warmup-delay", in: arguments).flatMap(Int.init) ?? 30
        let minimum = argument("--benchmark-min-seconds", in: arguments).flatMap(Double.init) ?? 1200
        let maximum = argument("--benchmark-max-seconds", in: arguments).flatMap(Double.init) ?? 1800
        isBusy = true
        let build = arguments.contains("--build-memory")
        let requested = build ? DevicePolicy.memorySettings(capabilities: capabilities) : settings
        task = Task {
            do {
                try apply(try await worker.importScene(from: url, settings: requested), resetSettings: true)
                if build {
                    isBusy = false
                    if remaining > 0 { buildMemory() }
                    else { try await worker.exportAngleCheck() }
                    return
                }
                if arguments.contains("--benchmark-angle-check") { try await worker.exportAngleCheck() }
                let standalone = arguments.contains("--benchmark-score-source-resolution")
                let guided = arguments.contains("--benchmark-score-photo-guided")
                if standalone {
                    let score = try await worker.scorePublishedQuality()
                    sourceResolutionPSNR = score.meanPSNR
                    try await worker.exportDeviceCheck(score.receipt)
                }
                if guided {
                    let score = try await worker.scorePublishedQuality(photoView: true)
                    photoViewPSNR = score.meanPSNR
                    try await worker.exportDeviceCheck(score.receipt)
                }
                if arguments.contains("--benchmark-depth-draft") {
                    try await worker.exportDraftCheck()
                }
                if arguments.contains("--benchmark-rebuild-stereo") {
                    try apply(try await worker.rebuildStereo(settings: requested,
                        repairWalk: arguments.contains("--benchmark-repair-walk")), resetSettings: true)
                    try await worker.exportPreparationCheck(includeSeeds: arguments.contains("--registration-export-seeds"))
                    if arguments.contains("--benchmark-local-pipeline-check") {
                        try apply(try await finishDevicePipelineCheck())
                    }
                    isBusy = false; return
                }
                if arguments.contains("--benchmark-fuse-trained-surface") {
                    let surface = try await worker.fuseTrainedSurface()
                    fusedSurfaceURL = surface
                    try await worker.exportDeviceCheck(surface.appendingPathExtension("json"))
                    if arguments.contains("--benchmark-export-surface-preview") {
                        let png = try await SurfacePreviewView.renderPhotoPreview(surfacePreview(surface))
                        try png.write(to: URL.documentsDirectory.appendingPathComponent("DeviceChecks/surface_preview.png"),
                                      options: .atomic)
                    }
                }
                if arguments.contains("--benchmark-inspect") {
                    guard step > 0, selectedTrainingViewCount >= 2 else {
                        throw HexelsError.invalid("3D inspection requires a trained scene and two cameras")
                    }
                    if arguments.contains("--benchmark-export-surface-preview") {
                        let start = try await worker.inspectionStart()
                        let frame = try await worker.inspect(.init(position: start))
                        guard let png = UIImage(cgImage: frame.image).pngData() else {
                            throw HexelsError.unavailable("Could not encode the inspection view")
                        }
                        let directory = URL.documentsDirectory.appendingPathComponent("DeviceChecks")
                        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                        try png.write(to: directory.appendingPathComponent("inspection.png"), options: .atomic)
                        let info: [String: Any] = ["step": step, "position": start, "guided": frame.guided,
                            "camera_to_world": frame.camera.cameraToWorld, "intrinsics": frame.camera.intrinsics,
                            "width": frame.camera.width, "height": frame.camera.height]
                        try JSONSerialization.data(withJSONObject: info, options: [.sortedKeys, .prettyPrinted])
                            .write(to: directory.appendingPathComponent("inspection.json"), options: .atomic)
                    }
                    exploring = true
                }
                isBusy = false
                guard !standalone && !guided && !exploring && !arguments.contains("--benchmark-open-only")
                    && !arguments.contains("--benchmark-angle-check")
                    && !arguments.contains("--benchmark-fuse-trained-surface") else { return }
                run(additionalSteps: steps, benchmark: true, warmupDelay: max(0,min(delay,300)),
                    requireUnplugged: !arguments.contains("--benchmark-allow-charging"),
                    minimumSeconds: max(0,min(minimum,1800)), maximumSeconds: max(1,min(maximum,3600)),
                    exportMatchedMetrics: arguments.contains("--benchmark-export-matched-metrics"))
            } catch { isBusy = false; self.error = error.localizedDescription }
        }
    }

    private func finishDevicePipelineCheck() async throws -> TrainingWorker.Snapshot {
        _ = try await worker.trainBatch(steps: 8)
        _ = try await worker.saveCheckpoint()
        let surface = try await worker.fuseTrainedSurface()
        try await worker.exportDeviceCheck(surface.appendingPathExtension("json"))
        return try await worker.novelView()
    }

    private func localDocumentsFolder(_ folder: String) -> URL? {
        let relative = folder.hasPrefix("Documents/") ? String(folder.dropFirst(10)) : folder
        let root = URL.documentsDirectory.standardizedFileURL.resolvingSymlinksInPath()
        let url = root.appendingPathComponent(relative, isDirectory: true).standardizedFileURL.resolvingSymlinksInPath()
        guard !relative.hasPrefix("/"), url.path.hasPrefix(root.path + "/") else {
            error = "Benchmark folder must be inside Documents"
            return nil
        }
        return url
    }

    private func argument(_ name: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: name), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }

    private func apply(_ snapshot: TrainingWorker.Snapshot, resetSettings: Bool = false) throws {
        if snapshot.previewRevision != previewRevision {
            image = UIImage(cgImage: try BenchmarkImages.image(snapshot.pixels, width: snapshot.width,
                                                               height: snapshot.height))
            previewRevision = snapshot.previewRevision
        }
        if hasViewColors != snapshot.hasViewColors {
            hasViewColors = snapshot.hasViewColors
            photoViewPSNR = snapshot.photoQuality?.mean
            uhdExportURL = nil
        }
        if resetSettings || step != snapshot.step { viewerURL = nil; pageURL = nil; uhdExportURL = nil }
        if resetSettings || step != snapshot.step || checkpoint != snapshot.checkpoint {
            sourceResolutionPSNR = nil
            photoViewPSNR = snapshot.photoQuality?.mean
        }
        photoQuality = snapshot.photoQuality
        hasTrainingDepth = snapshot.hasTrainingDepth
        canRefitSeeds = snapshot.canRefitSeeds
        detailEdge = snapshot.detailEdge
        detailPassSteps = snapshot.detailPassSteps
        nativeTileActive = snapshot.nativeTileActive
        frameName = snapshot.frameName; step = snapshot.step
        loss = snapshot.loss; checkpoint = snapshot.checkpoint
        if resetSettings {
            project = snapshot.root
            settings = snapshot.settings
            detailStatus = "Ready"
            beforeDetailPSNR = nil; afterDetailPSNR = nil; beforeDetailImage = nil; afterDetailImage = nil; uhdExportURL = nil
        }
        capabilities = snapshot.capabilities; telemetry = snapshot.telemetry
        heldOutPSNR = snapshot.heldOutPSNR; reportURL = snapshot.reportURL
        capturedSurfaceURL = snapshot.capturedSurfaceURL; hexelSurfaceURL = snapshot.hexelSurfaceURL
        previewCamera = snapshot.previewCamera
        fusedSurfaceURL = snapshot.fusedSurfaceURL; hasHeldOutViews = snapshot.hasHeldOutViews
        earlySurfaceURL = snapshot.earlySurfaceURL
        isNovelView = snapshot.isNovelView
        supportsNativeDetail = snapshot.supportsNativeDetail
        importedPhotoCount = snapshot.importedPhotoCount
        availableTrainingViewCount = snapshot.availableTrainingViewCount
        selectedTrainingViewCount = snapshot.selectedTrainingViewCount
        sourceImageLongEdge = snapshot.sourceImageLongEdge; effectiveImageLongEdge = snapshot.effectiveImageLongEdge
        primitiveCount = snapshot.primitiveCount; isShowingReference = snapshot.showingReference
        status = "\(snapshot.primitiveCount) Hexels · \(snapshot.selectedTrainingViewCount) training images · step \(snapshot.step)"
    }
}
