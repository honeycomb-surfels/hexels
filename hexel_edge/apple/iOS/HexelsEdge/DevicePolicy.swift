import Foundation
import simd

enum QualityPreset: String, CaseIterable, Codable, Identifiable, Sendable {
    case automatic, adaptive, quick, balanced, high
    var id: String { rawValue }
    var title: String { switch self { case .automatic: "Automatic"; case .adaptive: "Adaptive"; case .quick: "Quick"; case .balanced: "Balanced"; case .high: "High quality" } }
    var detail: String {
        switch self {
        case .automatic: "Stream all training views at a resolution chosen for this device."
        case .adaptive: "Start at half resolution and concentrate Hexels on missed detail."
        case .quick: "A small preview with fewer training views and pixels."
        case .balanced: "More detail with a moderate training budget."
        case .high: "Use more of the prepared images and a longer fit."
        }
    }
}

struct LocalSession: Codable {
    var settings: SceneSettings
    var directory: String
}

struct SceneSettings: Codable, Equatable, Sendable {
    var preset: QualityPreset = .automatic
    var imageLongEdge: Int = 960
    var trainingViewLimit: Int = DevicePolicy.maximumFrames
    var additionalSteps: Int = 10_000
    /// Absolute target for the library. Older studio sessions have no pending job.
    var memoryGoal: Int?
    /// Persist the schedule separately from remaining steps so resumes never restart a phase.
    var progressive: Bool?
    /// Absolute step at the start of this detail pass, including after a pause.
    var refinementStart: Int?

    /// A normal phone capture fits one sweep. Large prepared scenes can
    /// continue from the same tile cursor in successive bounded passes.
    func memoryBuildSteps(step: Int, detailPassSteps: Int) -> Int {
        let sweep = preset == .adaptive ? min(8_192, max(0, detailPassSteps)) : 0
        let goal = memoryGoal ?? (step == 0 ? 2_000 : 0)
        if step == 0 && goal == 2_000 && preset == .adaptive { return goal + max(1_000, sweep) }
        return goal > step ? goal - step : max(1_000, sweep)
    }

    func schedule(views: Int) -> (coarse: Int, sampled: Int) {
        guard preset == .adaptive else { return (0, 0) }
        let coarse = min(896, views * 4)
        let sampled = min(1_568, views * 7)
        // Short clips would otherwise spend nearly the entire fit at full resolution.
        // Leave at least 432 dense, full-resolution updates at the end of a new fit.
        return progressive == true ? (max(840, coarse), 1_568) : (coarse, sampled)
    }

    /// Upgrade on refinement only. This leaves the base checkpoint
    /// grid and the frame order alone when an existing fit is resumed.
    func usesSourceDetail(step: Int, availableBytes: UInt64) -> Bool {
        preset == .adaptive && memoryGoal != nil && step >= 2_000 && availableBytes >= 256 << 20
    }

    /// Reserve the end of each pass for settling existing Hexels. Keep
    /// smaller updates while the exposure normalization is changing.
    func refinement(step: Int, recalibrated: Bool) -> (rate: Float, split: Bool, smooth: Bool) {
        guard preset == .adaptive, let goal = memoryGoal, step >= 2_000, step < goal else {
            return (1, false, false)
        }
        if recalibrated { return (0.2, goal - step > 100, false) }
        let start = min(step, max(2_000, refinementStart ?? 2_000))
        let duration = min(3_000, goal - start)
        let fraction = min(1, Float(step - start) / Float(duration))
        let rate = 0.06 + 0.24 * (1 + cos(Float.pi * fraction))
        return (rate, goal - step > max(160, duration / 4), true)
    }

    /// Estimate relative work using the measured half-res, sampled and dense
    /// cost ratios. Wall time comes from this run, including after a resume.
    func remainingSeconds(views: Int, start: Int, current: Int, goal: Int, meanMilliseconds: Double) -> Double {
        guard start < current, current < goal, meanMilliseconds.isFinite, meanMilliseconds > 0 else { return 0 }
        let stages = schedule(views: views)
        func work(_ step: Int) -> Double {
            let coarse = min(step, stages.coarse)
            let sampled = max(0, min(step, stages.sampled) - coarse)
            return 0.5 * Double(coarse) + 0.7 * Double(sampled) + Double(step - coarse - sampled)
        }
        let spent = work(current) - work(start)
        return meanMilliseconds * Double(current - start) / 1000 * (work(goal) - work(current)) / spent
    }
}

struct DeviceCapabilities: Sendable {
    let gpuName: String
    let supportsMetal: Bool
    let physicalMemoryGiB: Double
    let availableMemoryMiB: Double
    let recommendedGPUWorkingSetMiB: Double
    let maxImageLongEdge: Int
    let maxTrainingViews: Int
    let maxPrimitiveCount: Int
    let maxWorkspaceMiB: Int
    var summary: String {
        "\(gpuName) · \(String(format: "%.1f", physicalMemoryGiB)) GB unified memory"
    }
    var recommendationNote: String {
        "Memory-based starting limits. A runtime estimate appears after 20 measured steps; GPU memory guidance is not a RAM entitlement."
    }
}

/// Alternate full views with source-resolution tiles. The grid covers both
/// borders without giving a narrow leftover strip a whole optimizer update.
struct NativeRefinement {
    static let edge = 768
    struct Tile: Equatable {
        let index, x, y: Int
    }
    let tiles: [Tile]
    var steps: Int { 2 * tiles.count }

    static func eligible(width: Int, height: Int) -> Bool {
        (1920...4096).contains(max(width, height)) && min(width, height) >= 1000
    }

    init(sources: [(index: Int, width: Int, height: Int)]) {
        var rounds = [[Tile]]()
        for (view, frame) in sources.enumerated() {
            guard Self.eligible(width: frame.width, height: frame.height) else { continue }
            let edge = Self.edge
            let columns = (frame.width + edge - 1) / edge
            let rows = (frame.height + edge - 1) / edge
            // Adjacent cameras start in different parts of the scene. Each
            // source gets one tile per round until its own grid is complete.
            for round in 0..<(columns * rows) {
                if rounds.count == round { rounds.append([]) }
                let tile = (view + round) % (columns * rows)
                let x = (tile % columns) * (frame.width - edge) / max(1, columns - 1)
                let y = (tile / columns) * (frame.height - edge) / max(1, rows - 1)
                rounds[round].append(Tile(index: frame.index, x: x, y: y))
            }
        }
        tiles = rounds.flatMap { $0 }
    }

    /// Absolute cursors prevent missed cameras in even-length view orders.
    func slot(step: Int) -> (fullStep: Int, current: Tile?, next: Tile?) {
        guard step >= 2_000, !tiles.isEmpty else { return (step, nil, nil) }
        let pair = (step - 2_000) / 2
        let tile = tiles[pair % tiles.count]
        return step.isMultiple(of: 2) ? (2_000 + pair, nil, tile) : (2_000 + pair, tile, nil)
    }
}

enum DevicePolicy {
    // SceneBundle's limit includes held-out frames. Only the current and next
    // training targets need to be resident, regardless of this count.
    static let maximumFrames = 2048

    /// Advisory available memory is sampled again at admission, not cached as free RAM.
    static func capabilities(physicalBytes: UInt64, availableBytes: UInt64,
                             gpuWorkingSetBytes: UInt64, gpuName: String,
                             supportsMetal: Bool) -> DeviceCapabilities {
        let mib: UInt64 = 1_048_576
        let physicalBudget = physicalBytes / 10
        let availableBudget = availableBytes / 3
        let gpuBudget = gpuWorkingSetBytes > 0 ? gpuWorkingSetBytes / 4 : physicalBudget
        let budgetMiB = Int(min(UInt64(768) * mib, physicalBudget, availableBudget, gpuBudget) / mib)
        let boundedBudget = max(0, budgetMiB)
        let high = boundedBudget >= 384
        return DeviceCapabilities(gpuName: gpuName, supportsMetal: supportsMetal,
            physicalMemoryGiB: Double(physicalBytes) / 1_073_741_824,
            availableMemoryMiB: Double(availableBytes) / Double(mib),
            recommendedGPUWorkingSetMiB: Double(gpuWorkingSetBytes) / Double(mib),
            maxImageLongEdge: high ? 1280 : (boundedBudget >= 192 ? 960 : 640),
            maxTrainingViews: maximumFrames,
            maxPrimitiveCount: boundedBudget >= 256 ? 150_000 : (boundedBudget >= 192 ? 50_000 : 25_000),
            maxWorkspaceMiB: boundedBudget)
    }

    static func settings(for preset: QualityPreset, capabilities: DeviceCapabilities) -> SceneSettings {
        let edge: Int, views: Int, steps: Int
        switch preset {
        case .quick: (edge, views, steps) = (320, 12, 1_000)
        case .balanced: (edge, views, steps) = (640, 24, 10_000)
        case .high: (edge, views, steps) = (1280, maximumFrames, 30_000)
        case .adaptive: (edge, views, steps) = (960, maximumFrames, 2_000)
        case .automatic: (edge, views, steps) = (960, maximumFrames, 10_000)
        }
        return SceneSettings(preset: preset, imageLongEdge: min(edge, capabilities.maxImageLongEdge),
                             trainingViewLimit: min(views, capabilities.maxTrainingViews), additionalSteps: steps)
    }

    /// A saved optimizer is tied to the original pixel grid. A temporary
    /// drop in available memory must not silently change that grid.
    static func admittedEdge(_ requested: Int, source: Int, capabilities: DeviceCapabilities,
                             hasCheckpoint: Bool) -> Int? {
        let edge = min(source, max(32, requested))
        if hasCheckpoint && edge > capabilities.maxImageLongEdge { return nil }
        return min(edge, capabilities.maxImageLongEdge)
    }

    static func memorySettings(capabilities: DeviceCapabilities) -> SceneSettings {
        var settings = settings(for: .adaptive, capabilities: capabilities)
        settings.memoryGoal = settings.additionalSteps
        settings.progressive = true
        return settings
    }

    static func imageCacheBytes(workspaceMiB: Int, availableBytes: UInt64, inspecting: Bool) -> Int {
        let availableMiB = Int(availableBytes >> 20)
        guard !inspecting, workspaceMiB >= 192, availableMiB >= 384 else { return 0 }
        return min(64, workspaceMiB / 8, (availableMiB - 256) / 4) << 20
    }

    /// Even coverage of the original training trajectory; held-out indices never enter this list.
    static func selectTrainingIndices(_ training: [Int], limit: Int) -> [Int] {
        guard !training.isEmpty, limit > 0 else { return [] }
        let count = min(training.count, limit)
        if count == training.count { return training }
        if count == 1 { return [training[training.count / 2]] }
        return (0..<count).map { training[Int((Double($0) * Double(training.count - 1) / Double(count - 1)).rounded())] }
    }

    static func resizedDimensions(width: Int, height: Int, longEdge: Int) -> (width: Int, height: Int) {
        let scale = min(1, Double(max(1, longEdge)) / Double(max(width, height)))
        return (max(1, Int((Double(width) * scale).rounded())), max(1, Int((Double(height) * scale).rounded())))
    }

    static func resizedIntrinsics(_ k: [Float], oldWidth: Int, oldHeight: Int,
                                  newWidth: Int, newHeight: Int) -> [Float] {
        let sx = Float(newWidth) / Float(oldWidth), sy = Float(newHeight) / Float(oldHeight)
        return [k[0] * sx, k[1] * sy, (k[2] + 0.5) * sx - 0.5, (k[3] + 0.5) * sy - 0.5]
    }

    static func buildIssue(_ capabilities: DeviceCapabilities, registeringImages: Bool) -> String? {
        guard capabilities.supportsMetal else {
            return "Building a memory requires an iPhone or iPad with Apple7 or newer Metal support."
        }
        let minimum = registeringImages ? 128 : 32
        guard capabilities.maxWorkspaceMiB >= minimum else {
            return "There isn’t enough free memory to start. Close other apps and try again."
        }
        return nil
    }

    /// Require full coverage and well-supported tracks before skipping the larger feature pyramid.
    static func acceptsAlignment(inputs: Int, registered: Int, points: UInt64, track: Double, error: Double) -> Bool {
        (8...256).contains(inputs) && registered == inputs && points >= UInt64(inputs * 64) &&
            track.isFinite && track >= 3 && (0...0.9).contains(error)
    }

    /// Only repair an otherwise continuous walk. Turning the phone or sorting
    /// unrelated views by filename must not be mistaken for a mirrored segment.
    static func acceptsWalkRepair(original: [[Float]], repaired: [[Float]]) -> Bool {
        guard (25...256).contains(original.count), original.count == repaired.count,
              (original + repaired).allSatisfy({ $0.count == 16 && $0.allSatisfy(\.isFinite) }) else { return false }
        func column(_ pose: [Float], _ i: Int) -> SIMD3<Float> { SIMD3(pose[i], pose[i + 4], pose[i + 8]) }
        func distance(_ a: [Float], _ b: [Float]) -> Float { simd_distance(column(a, 3), column(b, 3)) }
        let steps = zip(original, original.dropFirst()).map(distance).sorted()
        let typical = steps[steps.count / 2]
        guard typical > 0 else { return false }
        var breaks = 0, smooth = 0, flipped = false
        for i in original.indices {
            let changed = simd_dot(column(original[i], 2), column(repaired[i], 2)) < 0
            guard i > 0 else {
                if changed { return false }
                continue
            }
            let a = original[i - 1], b = original[i], c = repaired[i - 1], d = repaired[i]
            let forward = simd_dot(column(a, 2), column(b, 2))
            if forward > 0.75 && simd_dot(column(a, 1), column(b, 1)) > 0.75 { smooth += 1 }
            if changed != flipped {
                guard forward < 0, simd_dot(column(c, 2), column(d, 2)) > 0.5,
                      simd_dot(column(c, 1), column(d, 1)) > 0.8,
                      distance(c, d) < min(distance(a, b), typical * 3) else { return false }
                breaks += 1
            }
            flipped = changed
        }
        return !flipped && breaks >= 2 && smooth * 10 >= steps.count * 9
    }

    static func pauseReason(thermal: String, batteryFraction: Double?, batteryState: String,
                            lowPowerMode: Bool, requireUnplugged: Bool) -> String? {
        if thermal == "serious" || thermal == "critical" { return "Paused for device thermal pressure. Resume after it cools." }
        if let batteryFraction, batteryFraction <= 0.15, batteryState == "unplugged" { return "Paused to preserve the last 15% of battery." }
        if lowPowerMode { return "Paused because Low Power Mode is enabled." }
        if requireUnplugged && batteryState != "unplugged" { return "Unplug this device to start a battery benchmark." }
        return nil
    }
}
