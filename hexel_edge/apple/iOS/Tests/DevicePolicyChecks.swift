import Foundation

/// Standalone policy checks: swiftc DevicePolicy.swift DevicePolicyChecks.swift -o /tmp/edge-policy-checks.
@main
struct DevicePolicyChecks {
    static func require(_ condition: Bool, _ message: String) {
        guard condition else { fatalError(message) }
    }

    private static func checkNativeRefinement() {
        let small = NativeRefinement(sources: [(9, 1280, 720)])
        require(small.steps == 0 && small.slot(step: 2_101).fullStep == 2_101,
                "Lower resolution memories must retain their original frame schedule")
        let sources = (0..<224).map { (index: 2 * $0, width: 1920, height: 1080) }
        let pass = NativeRefinement(sources: sources)
        require(pass.steps == 2_688 && pass.slot(step: 1_999).current == nil,
                "A native sweep must visit six tiles per view after the initial build")
        var firstRound = Set<Int>()
        for pair in 0..<(pass.steps / 2) {
            let full = pass.slot(step: 2_000 + 2 * pair)
            let detail = pass.slot(step: 2_001 + 2 * pair)
            require(full.current == nil && full.next == detail.current && detail.next == nil,
                    "The prefetch and training targets disagree")
            require(full.fullStep == 2_000 + pair && detail.fullStep == full.fullStep,
                    "Native detail skipped a full-frame training view")
            if pair < sources.count, let tile = detail.current { firstRound.insert(tile.index) }
        }
        require(firstRound == Set(sources.map(\.index)), "Some views were repeated before others received detail")
        let resumed = NativeRefinement(sources: sources)
        require(pass.slot(step: 2_893).current == resumed.slot(step: 2_893).current &&
                pass.slot(step: 2_001).current == resumed.slot(step: 2_001 + pass.steps).current,
                "A resumed or repeated sweep lost its location")

        let mixed = [(index: 3, width: 1920, height: 1440), (8, 1091, 1961), (14, 3840, 2160)]
        let tiles = NativeRefinement(sources: mixed).tiles
        for (id, width, height) in mixed {
            let source = tiles.filter { $0.index == id }
            let xs = Set(source.map(\.x)).sorted(), ys = Set(source.map(\.y)).sorted()
            let edge = NativeRefinement.edge
            for (axis, extent) in [(xs, width), (ys, height)] {
                require(axis.first == 0 && axis.last == extent - edge &&
                    zip(axis, axis.dropFirst()).allSatisfy { $1 - $0 <= edge }, "Native tile grid left a gap")
            }
            for x in xs {
                for y in ys {
                    require(source.filter { $0.x == x && $0.y == y }.count == 1, "Missing or repeated native tile")
                }
            }
        }
    }

    private static func checkWalkRepair() {
        func walk(reversed: Range<Int>, jump: Float) -> [[Float]] {
            (0..<60).map { index in
                let sign: Float = reversed.contains(index) ? -1 : 1
                let x = Float(index) / 10 + (reversed.contains(index) ? jump : 0)
                return [sign, 0, 0, x, 0, 1, 0, 0, 0, 0, sign, 0, 0, 0, 0, 1]
            }
        }
        let straight = walk(reversed: 0..<0, jump: 0)
        let wrong = walk(reversed: 20..<30, jump: 5)
        require(DevicePolicy.acceptsWalkRepair(original: wrong, repaired: straight), "Paired position and direction errors should be repairable")
        for original in [straight, walk(reversed: 20..<30, jump: 0), walk(reversed: 20..<60, jump: 5)] {
            require(!DevicePolicy.acceptsWalkRepair(original: original, repaired: straight),
                    "Do not repair an ordinary walk, a real turn or an unpaired reversal")
        }
        var discontinuous = straight
        discontinuous[20][3] += 1
        require(!DevicePolicy.acceptsWalkRepair(original: wrong, repaired: discontinuous),
                "Direction alone should not justify a remaining position jump")
        var rolled = straight
        for index in 20..<30 { rolled[index][0] = -1; rolled[index][5] = -1 }
        require(!DevicePolicy.acceptsWalkRepair(original: wrong, repaired: rolled),
                "A repair must preserve continuity of the camera's vertical axis")
        require(!DevicePolicy.acceptsWalkRepair(original: wrong, repaired: Array(straight.dropLast())),
                "Partial results should not replace the registered sequence")
    }

    static func main() {
        checkNativeRefinement()
        require(DevicePolicy.imageCacheBytes(workspaceMiB: 768, availableBytes: 1024 << 20, inspecting: true) == 0,
                "Inspecting a scene should free the training cache for rendering")
        require(DevicePolicy.imageCacheBytes(workspaceMiB: 768, availableBytes: 383 << 20, inspecting: false) == 0 &&
                DevicePolicy.imageCacheBytes(workspaceMiB: 128, availableBytes: 2048 << 20, inspecting: false) == 0,
                "Low headroom or a small workspace must disable image retention")
        require(DevicePolicy.imageCacheBytes(workspaceMiB: 192, availableBytes: 512 << 20, inspecting: false) == 24 << 20 &&
                DevicePolicy.imageCacheBytes(workspaceMiB: 512, availableBytes: 384 << 20, inspecting: false) == 32 << 20 &&
                DevicePolicy.imageCacheBytes(workspaceMiB: 768, availableBytes: .max, inspecting: false) == 64 << 20,
                "The image cache must respect both memory limits and the 64 MiB cap")
        let gib: UInt64 = 1_073_741_824
        let mib: UInt64 = 1_048_576
        let capable = DevicePolicy.capabilities(physicalBytes: 8*gib, availableBytes: 4*gib,
            gpuWorkingSetBytes: 6*gib, gpuName: "Test GPU", supportsMetal: true)
        require(capable.maxWorkspaceMiB <= 768, "Global workspace ceiling exceeded")
        require(capable.maxPrimitiveCount >= 137_414 && capable.maxTrainingViews >= 250,
                "High-memory profile must admit the published Truck V1 workload")
        let phone = DevicePolicy.capabilities(physicalBytes: 4*gib, availableBytes: 600*mib,
            gpuWorkingSetBytes: 3*gib, gpuName: "Phone", supportsMetal: true)
        var memory = DevicePolicy.memorySettings(capabilities: phone)
        require(!memory.usesSourceDetail(step: 1_999, availableBytes: gib) &&
                memory.usesSourceDetail(step: 2_000, availableBytes: gib) &&
                !memory.usesSourceDetail(step: 2_100, availableBytes: 128*mib),
                "Source-detail training must be late and memory bounded")
        require(memory.memoryBuildSteps(step: 0, detailPassSteps: 0) == 3_000 &&
                memory.memoryBuildSteps(step: 0, detailPassSteps: 2_688) == 4_688 &&
                memory.memoryBuildSteps(step: 0, detailPassSteps: 98_304) == 10_192,
                "New adaptive jobs should add at most one bounded sweep")
        var resumed = memory
        resumed.memoryGoal = 4_688
        require(resumed.memoryBuildSteps(step: 0, detailPassSteps: 2_688) == 4_688 &&
                resumed.memoryBuildSteps(step: 2_893, detailPassSteps: 0) == 1_795 &&
                resumed.memoryBuildSteps(step: 4_688, detailPassSteps: 2_688) == 2_688,
                "Preserve the absolute goal until the user chooses another pass")
        require(!memory.refinement(step: 1_999, recalibrated: false).split, "Initial build must leave geometry to settle")
        var refinement = memory
        refinement.memoryGoal = 3_000
        require(refinement.refinement(step: 2_000, recalibrated: false).split && !refinement.refinement(step: 2_900, recalibrated: false).split,
                "Refinement split window or settling interval changed")
        let firstUpdate = refinement.refinement(step: 2_000, recalibrated: false)
        let lastUpdate = refinement.refinement(step: 2_950, recalibrated: false)
        require(firstUpdate.smooth && firstUpdate.rate > 0.53 && lastUpdate.rate < 0.07 && !lastUpdate.split,
                "Detail updates must decay and settle before completion")
        refinement.refinementStart = 3_000
        refinement.memoryGoal = 4_000
        let saved = try! JSONEncoder().encode(refinement)
        let reopened = try! JSONDecoder().decode(SceneSettings.self, from: saved)
        require(abs(reopened.refinement(step: 3_500, recalibrated: false).rate - 0.3) < 1e-6 &&
                !reopened.refinement(step: 3_500, recalibrated: true).smooth,
                "Resume must preserve the rate curve and exposure mode")
        let studio = DevicePolicy.settings(for: .adaptive, capabilities: capable)
        require(!studio.refinement(step: 2_000, recalibrated: false).split && !studio.usesSourceDetail(step: 2_000, availableBytes: gib),
                "Studio benchmarks need a stable calibration")
        memory.additionalSteps = 430
        let persisted = try! JSONEncoder().encode(memory)
        let restored = try! JSONDecoder().decode(SceneSettings.self, from: persisted)
        require(restored.memoryGoal == 2_000 && restored.imageLongEdge <= phone.maxImageLongEdge,
                "Resuming a library fit changed the original target or exceeded the phone limits")
        require(DevicePolicy.settings(for: .high, capabilities: phone).memoryGoal == nil, "Studio sessions should open idle")
        let reduced = DevicePolicy.capabilities(physicalBytes: 4*gib, availableBytes: 410*mib,
            gpuWorkingSetBytes: 3*gib, gpuName: "Constrained", supportsMetal: true)
        require(DevicePolicy.admittedEdge(960, source: 1280, capabilities: reduced, hasCheckpoint: true) == nil,
                "A saved 960-pixel fit must never be reinterpreted at 640 pixels")
        require(DevicePolicy.admittedEdge(960, source: 1280, capabilities: reduced, hasCheckpoint: false) == 640,
                "New fits should still adapt to current memory")
        require(DevicePolicy.admittedEdge(960, source: 1280, capabilities: phone, hasCheckpoint: true) == 960,
                "A saved fit should open again once memory recovers")
        let frames = (0..<1024).filter { !$0.isMultiple(of: 8) }
        let adaptive = DevicePolicy.settings(for: .adaptive, capabilities: capable)
        require(adaptive.imageLongEdge == 960 && adaptive.additionalSteps == 2_000,
                "Adaptive must use the two-thousand-step multiscale schedule")
        for preset in [QualityPreset.automatic, .adaptive, .high] {
            let limit = DevicePolicy.settings(for: preset, capabilities: phone).trainingViewLimit
            require(DevicePolicy.selectTrainingIndices(frames, limit: limit) == frames,
                    "Larger scenes must keep every training view without including the holdout")
        }
        for preset in QualityPreset.allCases {
            let settings = DevicePolicy.settings(for: preset, capabilities: capable)
            require(settings.imageLongEdge <= capable.maxImageLongEdge, "Preset escaped resolution cap")
            require(settings.trainingViewLimit <= capable.maxTrainingViews, "Preset escaped view cap")
            require((1...100_000).contains(settings.additionalSteps), "Preset escaped iteration cap")
        }
        let constrained = DevicePolicy.capabilities(physicalBytes: 8*gib, availableBytes: 12*mib,
            gpuWorkingSetBytes: 6*gib, gpuName: "Test GPU", supportsMetal: true)
        require(constrained.maxWorkspaceMiB <= 4, "Low app headroom must not be rounded up into a larger budget")
        require(constrained.maxPrimitiveCount == 25_000, "Small-memory profile must retain its primitive cap")
        let unsupported = DevicePolicy.capabilities(physicalBytes: 8*gib, availableBytes: 4*gib,
            gpuWorkingSetBytes: 0, gpuName: "Unsupported GPU", supportsMetal: false)
        require(!unsupported.supportsMetal, "Unsupported GPU was promoted by RAM size")

        require(DevicePolicy.buildIssue(unsupported, registeringImages: false) != nil, "Incompatible capture offered")
        require(DevicePolicy.buildIssue(constrained, registeringImages: true) != nil, "Incompatible import offered")
        require(DevicePolicy.buildIssue(capable, registeringImages: true) == nil, "Suitable device rejected")
        memory = DevicePolicy.memorySettings(capabilities: capable)
        require(memory.schedule(views: 16) == (840, 1568), "Short clips should spend a meaningful time at half resolution")
        memory.additionalSteps = 250
        require(memory.schedule(views: 16) == (840, 1568), "Resume moved the schedule boundaries")
        require(memory.schedule(views: 224) == (896, 1568), "Large scene schedule changed")
        let early = memory.remainingSeconds(views: 16, start: 0, current: 200, goal: 2000, meanMilliseconds: 10)
        let late = memory.remainingSeconds(views: 16, start: 1600, current: 1650, goal: 2000, meanMilliseconds: 20)
        require(early > 18 && early < 36 && abs(late - 7) < 0.001, "Estimate ignored resolution changes or resume")
        memory.progressive = nil
        require(memory.schedule(views: 16) == (64, 112), "Existing adaptive fit changed after upgrade")
        require(DevicePolicy.acceptsAlignment(inputs: 16, registered: 16, points: 2133, track: 4.6, error: 0.67),
                "Well-supported calibration should pass")
        for (count, points, track, error) in [(15, 2133, 4.6, 0.67), (16, 80, 4.6, 0.67), (16, 2133, 2.0, 0.67),
                                               (16, 2133, 4.6, 1.5), (16, 2133, 4.6, Double.nan)] {
            require(!DevicePolicy.acceptsAlignment(inputs: 16, registered: count, points: UInt64(points), track: track, error: error),
                    "Insufficient camera support should trigger the full feature pyramid")
        }

        checkWalkRepair()
        let pool = [1, 2, 3, 5, 6]
        require(DevicePolicy.selectTrainingIndices(pool, limit: 3) == [1, 3, 6], "Trajectory coverage changed")
        require(DevicePolicy.selectTrainingIndices(pool, limit: 99) == pool, "Selection duplicates/exceeds available views")
        require(DevicePolicy.selectTrainingIndices(pool, limit: 0).isEmpty, "Zero view budget must not select input")
        require(DevicePolicy.selectTrainingIndices([], limit: 10).isEmpty, "Empty input gained views")
        let size = DevicePolicy.resizedDimensions(width: 1600, height: 1200, longEdge: 320)
        require(size.width == 320 && size.height == 240, "Aspect ratio or size changed")
        let native = DevicePolicy.resizedDimensions(width: 321, height: 123, longEdge: 640)
        require(native.width == 321 && native.height == 123, "Prepared inputs must not be upsampled")
        let k = DevicePolicy.resizedIntrinsics([800, 1000, 319.5, 239.5], oldWidth: 640, oldHeight: 480,
            newWidth: 320, newHeight: 240)
        require(k == [400, 500, 159.5, 119.5], "Half-pixel principal-point mapping changed")

        require(DevicePolicy.pauseReason(thermal: "fair", batteryFraction: 0.8, batteryState: "unplugged",
            lowPowerMode: false, requireUnplugged: true) == nil, "Normal unplugged run unexpectedly pauses")
        require(DevicePolicy.pauseReason(thermal: "serious", batteryFraction: 0.8, batteryState: "unplugged",
            lowPowerMode: false, requireUnplugged: false) != nil, "Serious thermal pressure must pause")
        require(DevicePolicy.pauseReason(thermal: "nominal", batteryFraction: 0.15, batteryState: "unplugged",
            lowPowerMode: false, requireUnplugged: false) != nil, "Low battery must pause")
        require(DevicePolicy.pauseReason(thermal: "nominal", batteryFraction: 0.8, batteryState: "charging",
            lowPowerMode: false, requireUnplugged: true) != nil, "Charging battery test must not begin")
        print("PASS device policy: resource caps, low headroom, presets, held-out-safe subsets, calibration and pause rules")
    }
}
