import CoreVideo
import Darwin
import Foundation
import HexelsMetal
import ImageIO
import simd

struct CaptureSettings: Sendable, Equatable {
    static let walkthroughLongEdge = 3840
    var maxFrames = 48
    var longEdge = 640
    var maxSeeds = 20_000
    var voxelSize: Float = 0.02
    var rotation: CaptureRotation = .native
    var isWalkthrough: Bool { longEdge == Self.walkthroughLongEdge }

    // Reserve a share of the seed budget for each training view along the route.
    var previewBudget: Int { min(maxSeeds, 20_000) }

    var seedShare: Int { max(1, previewBudget / (maxFrames - (maxFrames + 7) / 8)) }
    var samplesPerTrainingFrame: Int {
        isWalkthrough || maxFrames > 64 ? seedShare : 12_000
    }
    var initialQuota: Int { min(samplesPerTrainingFrame, max(64, seedShare)) }

    func validated() throws -> CaptureSettings {
        let allowedFrames = isWalkthrough ? [24, 48, 64, 96] : [24, 48, 64, 128, 256]
        guard allowedFrames.contains(maxFrames), [640, 960, 1280, 1920, Self.walkthroughLongEdge].contains(longEdge),
              (64...100_000).contains(maxSeeds),
              voxelSize.isFinite, (0.005...0.1).contains(voxelSize) else {
            throw HexelsError.invalid("Capture settings exceed the supported resolution, frame, or seed limits")
        }
        return self
    }
}

/// Rebuild a tracked scan from its training observations. Work on a separate
/// accumulator so interruption or pressure leaves the live preview intact.
enum CaptureReconstruction {
    struct Result {
        let cameras: [HexelCamera]
        let parameters: [Float]
        let provenance: [String: Any]
    }

    /// Read only the recorder's numbered sidecars. An imported manifest
    /// must not be able to redirect depth reads or allocate arbitrary buffers.
    static func depth(for frame: [String: Any], in root: URL) throws -> CaptureDepthMap? {
        guard frame["depth_file"] != nil else { return nil }
        let invalid = HexelsError.invalid("The saved depth map does not match its training frame.")
        guard root.isFileURL, frame["split"] as? String == "train", let image = frame["image"] as? String,
              let width = frame["depth_width"] as? Int, let height = frame["depth_height"] as? Int,
              (1...2048).contains(width), (1...2048).contains(height), width * height <= 1_048_576 else { throw invalid }
        let stem = (image as NSString).lastPathComponent as NSString
        let number = stem.deletingPathExtension
        guard number.utf8.count == 5, number.utf8.allSatisfy({ (48...57).contains($0) }),
              try root.appendingPathComponent("depth").resourceValues(forKeys: [.fileResourceTypeKey]).fileResourceType == .directory
        else { throw invalid }
        func read(_ key: String, suffix: String, bytes: Int) throws -> Data {
            let path = "depth/" + number + suffix
            guard frame[key] as? String == path else { throw invalid }
            let url = root.appendingPathComponent(path)
            let info = try url.resourceValues(forKeys: [.fileResourceTypeKey, .fileSizeKey])
            guard info.fileResourceType == .regular, info.fileSize == bytes else { throw invalid }
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            guard let data = try handle.read(upToCount: bytes + 1), data.count == bytes else { throw invalid }
            return data
        }
        let count = width * height
        let bytes = try read("depth_file", suffix: ".f32", bytes: count * 4)
        var meters = [Float](repeating: 0, count: count)
        _ = meters.withUnsafeMutableBytes { bytes.copyBytes(to: $0) } // Little-endian Float32 on Apple.
        let confidence = frame["confidence_file"] == nil ? nil :
            try Array(read("confidence_file", suffix: ".confidence.u8", bytes: count))
        return try CaptureDepthMap(width: width, height: height, meters: meters, confidence: confidence)
    }

    static func build(cameras: [HexelCamera], images: [URL], maxSeeds: Int, voxelSize: Float,
                      canRun: () -> Bool = { true }, isCancelled: () -> Bool = { false },
                      depth: (Int) throws -> CaptureDepthMap?) throws -> Result? {
        guard cameras.count == images.count, (8...256).contains(cameras.count),
              (64...100_000).contains(maxSeeds), images.allSatisfy(\.isFileURL) else { return nil }
        func check() throws {
            try Task.checkCancellation()
            if isCancelled() { throw CancellationError() }
            guard canRun() else { throw HexelsError.resourceLimit("Not enough headroom for a second depth pass.") }
        }
        do {
            try check()
            var seeds = try CaptureSeedAccumulator(voxelSize: voxelSize, maxCells: maxSeeds)
            var observed = [Int]()
            for i in cameras.indices {
                try check()
                if try depth(i) != nil { observed.append(i) }
            }
            guard observed.count >= 4, observed.count * 2 >= cameras.count else { return nil }
            var poses = cameras, adjusted = false, depthCorrections = 0
            if cameras.count <= 64, maxSeeds >= 20_000,
               let refined = try PhotoAdjustment.refine(cameras: cameras, preserveTrackingFrame: true,
                    trainingDepth: depth, didRefineWithDepth: { depthCorrections = $0 },
                    checkResources: check, image: { index in
                        let options = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                       kCGImageSourceCreateThumbnailWithTransform: false,
                                       kCGImageSourceThumbnailMaxPixelSize: 960] as CFDictionary
                        guard let source = CGImageSourceCreateWithURL(images[index] as CFURL, nil),
                              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options)
                        else { throw HexelsError.invalid("Cannot decode a tracked training image.") }
                        return image
                    }) {
                poses = refined
                adjusted = true
            }
            func view(_ index: Int) throws -> HexelsMetal.CaptureView {
                try CapturePixels.stereoView(at: images[index], camera: poses[index])
            }
            // Pool repeat observations from the denser depth pass. Randomize
            // admission within a view so a quota never favors its top rows.
            var state: UInt64 = 4727
            func scatter(_ samples: inout [CaptureSample]) {
                for j in stride(from: samples.count - 1, through: 1, by: -1) {
                    state = state &* 6364136223846793005 &+ 1442695040888963407
                    samples.swapAt(j, Int(state >> 32) % (j + 1))
                }
            }
            var reserve: [CaptureSample] = [], ranges: [Float] = []
            let depthBudget = maxSeeds * 2 / 3
            for (slot, i) in observed.enumerated() {
                try check()
                try autoreleasepool {
                    guard let map = try depth(i) else { return }
                    let image = try view(i)
                    var samples = try CaptureGeometry.depthSamples(depth: map, view: image, stride: 2,
                                                                   minConfidence: 1, maxSamples: 16_384)
                    guard !samples.isEmpty else { return }
                    let m = poses[i].cameraToWorld, center = SIMD3(m[3], m[7], m[11])
                    let z = samples.map { simd_dot($0.position - center, SIMD3(m[2], m[6], m[10])) }.sorted()
                    ranges.append(z[z.count / 2])
                    scatter(&samples)
                    try seeds.add(samples, cellLimit: depthBudget * (slot + 1) / observed.count)
                    reserve.append(contentsOf: samples.suffix(maxSeeds / observed.count))
                }
            }
            guard ranges.count >= 4, ranges.count * 2 >= cameras.count, seeds.cellCount >= 64 else { return nil }
            let lidarCount = seeds.cellCount
            let typical = ranges.sorted()[ranges.count / 2]
            let options = CaptureStereoOptions(proxyLongEdge: 384, maxDisparities: 96,
                minimumDepth: max(0.2, typical * 0.35), maximumDepth: min(8, typical * 2.5))
            let pairs = try CaptureStereo.pairs(cameras: poses, maxPairs: min(64, poses.count), options: options)
            var measured = 0, observations = 0
            for (slot, pair) in pairs.enumerated() {
                try check()
                try autoreleasepool {
                    let quota = (maxSeeds - seeds.cellCount) / (pairs.count - slot)
                    let stereo = try CaptureStereo.measure(first: view(pair.first), second: view(pair.second),
                        maxSamples: min(6_000, max(256, 2 * quota)), options: options,
                        firstDepth: depth(pair.first), secondDepth: depth(pair.second))
                    guard !stereo.samples.isEmpty else { return }
                    measured += 1
                    observations += stereo.samples.count
                    var samples = stereo.samples
                    scatter(&samples)
                    try seeds.add(samples, cellLimit: seeds.cellCount + quota)
                }
            }
            let stereoCells = seeds.cellCount - lidarCount
            try check()
            if seeds.cellCount < maxSeeds { scatter(&reserve) }
            for start in stride(from: 0, to: reserve.count, by: 50_000) where seeds.cellCount < maxSeeds {
                try seeds.add(Array(reserve[start..<min(reserve.count, start + 50_000)]), fillingGapsOnly: true)
            }
            return try Result(cameras: poses, parameters: seeds.parameters(), provenance: [
                "depth_stereo_version": 1,
                "initialization": "confident training depth with calibrated stereo and depth consistency checks",
                "rgb_bundle_adjustment": adjusted && depthCorrections == 0,
                "depth_assisted_pose_corrections": depthCorrections, "training_depth_frames": ranges.count,
                "depth_observation_limit_per_frame": 16_384, "depth_cell_budget_before_stereo": depthBudget,
                "stereo_pairs_attempted": pairs.count, "stereo_pairs_with_samples": measured,
                "stereo_samples": observations, "additional_stereo_cells": stereoCells,
                "seed_samples": seeds.acceptedSamples, "dropped_seed_samples": seeds.droppedSamples,
                "voxel_size_meters": voxelSize, "seed_cells": seeds.cellCount])
        } catch HexelsError.resourceLimit {
            return nil
        }
    }
}

/// Owns at most one frame's pixel buffers. No ARFrame or ARPointCloud is retained.
struct CapturePayload: @unchecked Sendable {
    let color: CVPixelBuffer
    let depth: CVPixelBuffer?
    let confidence: CVPixelBuffer?
    let intrinsics: simd_float3x3
    let arCameraToWorld: simd_float4x4
    let timestamp: TimeInterval
    let featurePoints: [SIMD3<Float>]
    let landscapePoseError: Float
}

struct CapturedMeshBuffers: Sendable {
    let vertices: Data
    let vertexCount: Int
    let vertexStride: Int
    let vertexOffset: Int
    let indices: Data
    let triangleCount: Int
    let indexBytes: Int
    let transform: simd_float4x4
}

/// A small, in-memory view of the measured scene. The route uses all tracked
/// poses, but only training observations contribute color, depth or features.
struct CaptureGuide: Sendable {
    struct Point: Sendable {
        let position: SIMD3<Float>
        let color: SIMD3<Float>
    }

    static let pointLimit = 3_072
    private(set) var points: [Point] = []
    private(set) var route: [SIMD3<Float>] = []
    private(set) var estimatedOverlap: Float?
    private(set) var lateralSpan: Float = 0
    private var reference: [SIMD3<Float>] = []
    private var separatedPositions: [SIMD3<Float>] = []
    private var directions: [SIMD3<Float>] = []
    private var observations = 0
    private var randomState: UInt64 = 4727
    var distinctPositions: Int { separatedPositions.count }

    /// Compare against saved views only. A blurry frame must never become a
    /// movement baseline. Revisiting a doorway is useful for a walkthrough.
    func motionAdvice(pose: simd_float4x4, settings: CaptureSettings) -> String? {
        guard let last = route.last, let previous = directions.last else { return nil }
        let origin = SIMD3(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
        let forward = SIMD3(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
        let alignment = simd_dot(previous, forward)
        guard alignment >= 0.82 else { return "Turn back toward the last view, then move slowly." }
        let spacing: Float = settings.isWalkthrough ? (alignment < 0.98 ? 0.08 : 0.20) : 0.04
        let distance = simd_distance(last, origin)
        if distance < spacing {
            return advice(settings: settings, canFinish: false, remainingStep: spacing - distance)
        }
        if !settings.isWalkthrough, route.indices.contains(where: {
            simd_distance(route[$0], origin) < 0.04 && simd_dot(directions[$0], forward) > 0.996
        }) {
            return "You’ve covered this angle. Try a little higher or lower."
        }
        return nil
    }

    /// Fraction of the previous training samples that project inside this
    /// sensor's frustum. This cannot test visibility behind occluders.
    func overlap(pose: simd_float4x4, intrinsics k: SIMD4<Float>, size: SIMD2<Int>) -> Float? {
        guard reference.count >= 16 else { return nil }
        let inverse = pose.inverse
        var visible = 0
        for point in reference {
            let p = inverse * SIMD4(point, 1)
            guard p.z >= 0.2 else { continue }
            let x = k.x * p.x / p.z + k.z, y = k.y * p.y / p.z + k.w
            if x >= -0.5 && x < Float(size.x) - 0.5 && y >= -0.5 && y < Float(size.y) - 0.5 {
                visible += 1
            }
        }
        return Float(visible) / Float(reference.count)
    }

    mutating func record(pose: simd_float4x4, intrinsics k: SIMD4<Float>, size: SIMD2<Int>,
                         samples: [CaptureSample]?, walkthrough: Bool) {
        let origin = SIMD3(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
        directions.append(SIMD3(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z))
        route.append(origin)
        let delta = origin - route[0]
        lateralSpan = max(lateralSpan, simd_length(simd_cross(delta, directions[0])))
        let spacing: Float = walkthrough ? 0.35 : 0.12
        if separatedPositions.allSatisfy({ simd_distance(origin, $0) >= spacing }) {
            separatedPositions.append(origin)
        }

        estimatedOverlap = overlap(pose: pose, intrinsics: k, size: size)
        guard let samples else { return }
        let count = min(256, samples.count)
        reference = (0..<count).map { samples[$0 * samples.count / count].position }

        // Reservoir sampling gives later views the same chance as early ones
        // without retaining camera buffers or a second full point cloud.
        for sample in samples {
            observations += 1
            let point = Point(position: sample.position, color: sample.color)
            if points.count < Self.pointLimit {
                points.append(point)
            } else {
                randomState = randomState &* 6364136223846793005 &+ 1442695040888963407
                let index = Int((randomState >> 32) % UInt64(observations))
                if index < points.count { points[index] = point }
            }
        }
    }

    func advice(settings: CaptureSettings, canFinish: Bool, remainingStep: Float? = nil) -> String {
        if route.count >= settings.maxFrames {
            return canFinish ? "View limit reached. Build your scene." :
                "Too little movement or scene detail. Cancel and retry with more light and sideways motion."
        }
        if route.count > 1 && reference.count < min(16, settings.samplesPerTrainingFrame) {
            return "Too little detail. Add light or include a textured surface nearby."
        }
        if let estimatedOverlap, estimatedOverlap < 0.55 {
            return "You lost some overlap. Move back slowly until earlier details are in view."
        }
        if settings.isWalkthrough && route.count * 4 >= settings.maxFrames * 3,
           let first = route.first, let last = route.last, simd_distance(first, last) > 0.6 {
            return "Return to your starting doorway, keeping both sides in view."
        }
        if !settings.isWalkthrough && route.count >= 4 && lateralSpan < 0.10 {
            return "Move sideways about 10 cm. Keep the subject centered as you move."
        }
        if !settings.isWalkthrough && route.count >= 8 && distinctPositions * 5 < route.count {
            return "You’re revisiting the same spots. Move to another side of the subject."
        }
        if let remainingStep, remainingStep.isFinite, (0...1).contains(remainingStep) {
            let cm = max(1, Int(ceilf(100 * remainingStep)))
            return "Move another \(cm) cm. Keep the same details in view."
        }
        if settings.isWalkthrough {
            return "Walk slowly. Keep the doorway and part of the previous room in view."
        }
        return canFinish ? "Try a second height to see hidden surfaces, or build now." :
            "Move around the subject slowly. Keep nearby details in view."
    }
}

/// Accessed only by the bridge's single processing queue.
final class CaptureBundleRecorder {
    let settings: CaptureSettings
    let root: URL
    private let staging: URL
    private let recording: FileHandle
    private var imageExtension: String { settings.longEdge >= 1920 || settings.maxFrames > 64 ? "jpg" : "png" }
    private var accumulator: CaptureSeedAccumulator
    private var reserve: [CaptureSample] = []
    private var reserveCandidates = 0
    private var randomState: UInt64 = 1831
    private var frames: [[String: Any]] = []
    private(set) var guide = CaptureGuide()
    private var positions: [SIMD3<Float>] { guide.route }
    private var timestamps: [Double] = []
    private var depthFrames = 0
    private var trainingDepthFrames = 0
    private var sparseFrames = 0
    private var stereoViews: [(camera: HexelCamera, image: URL)] = []
    private var trackedDepths: [Float] = []
    private var maxPoseError: Float = 0
    private var writtenBytes = 0
    private var firstTimestamp: Double?
    private var publishedCount: Int?
    var frameCount: Int { frames.count }
    var pointCount: Int { publishedCount ?? accumulator.cellCount }
    var translationSpan: Float {
        guard let first = positions.first else { return 0 }
        return positions.map { simd_distance(first,$0) }.max() ?? 0
    }
    var canFinish: Bool { frameCount >= 12 && pointCount >= 64 && translationSpan >= 0.12 }

    /// A dense depth map can exhaust the voxel budget in a few frames. Spread
    /// the first pass across the route, then fill gaps from a bounded sample
    /// of the remaining observations if the user finishes a short scan.
    private func addSeeds(_ samples: [CaptureSample], sparse: Bool) throws {
        // Keep capacity for stereo measurements when only camera-facing
        // priors are available. Unused capacity goes back to the reserve.
        let quota = sparse ? min(settings.initialQuota, max(64, settings.initialQuota / 3)) : settings.initialQuota
        guard samples.count > quota else { try accumulator.add(samples, cellLimit: settings.previewBudget); return }
        var selected: [CaptureSample] = []
        selected.reserveCapacity(quota)
        for (index, sample) in samples.enumerated() {
            // Avoid a regular stride that could repeatedly select the same
            // columns of a depth map. This samples without replacement.
            randomState = randomState &* 6364136223846793005 &+ 1442695040888963407
            let draw = Int((randomState >> 32) % UInt64(samples.count - index))
            if draw < quota - selected.count {
                selected.append(sample)
            } else {
                reserveCandidates += 1
                if reserve.count < settings.previewBudget {
                    reserve.append(sample)
                } else {
                    randomState = randomState &* 6364136223846793005 &+ 1442695040888963407
                    let slot = Int((randomState >> 32) % UInt64(reserveCandidates))
                    if slot < reserve.count { reserve[slot] = sample }
                }
            }
        }
        try accumulator.add(selected, cellLimit: settings.previewBudget)
    }

    init(settings: CaptureSettings, storageRoot: URL? = nil) throws {
        self.settings = try settings.validated()
        let base = storageRoot ?? URL.applicationSupportDirectory.appendingPathComponent("HexelsEdge/Captures",isDirectory:true)
        guard base.isFileURL else { throw HexelsError.invalid("Private capture storage must be a local file URL") }
        root = base.appendingPathComponent(UUID().uuidString,isDirectory:true)
        staging = root.appendingPathComponent(".staging", isDirectory: true)
        accumulator = try CaptureSeedAccumulator(voxelSize: settings.voxelSize, maxCells: settings.maxSeeds)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        do {
            var privateRoot = root, values = URLResourceValues(); values.isExcludedFromBackup = true
            try privateRoot.setResourceValues(values)
            // Hold the marker lock before creating .staging. Process death releases
            // it automatically, so another window cannot recover or delete a live scan.
            let marker = root.appendingPathComponent(".recording")
            try Data().write(to: marker, options: .withoutOverwriting)
            recording = try FileHandle(forWritingTo: marker)
            guard flock(recording.fileDescriptor, LOCK_EX | LOCK_NB) == 0 else {
                throw HexelsError.invalid("Unable to start a private camera recording.")
            }
            try recording.write(contentsOf: Data("hexel-scan-1:\(imageExtension)".utf8))
            try FileManager.default.createDirectory(at: staging.appendingPathComponent("images"), withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: staging.appendingPathComponent("depth"), withIntermediateDirectories: true)
        } catch {
            try? FileManager.default.removeItem(at: root)
            throw error
        }
    }

    func ingest(_ payload: CapturePayload) throws {
        guard frames.count < settings.maxFrames else { return }
        guard payload.landscapePoseError < 0.001 else { throw HexelsError.invalid("Native-image camera orientation disagrees with ARKit's landscape view matrix") }
        let rotation = settings.rotation
        let color = try CapturePixels.color(payload.color, longEdge: settings.longEdge, rotation: rotation)
        let rawSize = SIMD2(CVPixelBufferGetWidth(payload.color),CVPixelBufferGetHeight(payload.color))
        if settings.longEdge == 1920, rawSize.x != 1920 || !(1080...1440).contains(rawSize.y) {
            throw HexelsError.invalid("The camera did not deliver the selected HD format")
        }
        if settings.isWalkthrough, rawSize != SIMD2(3840, 2160) {
            throw HexelsError.invalid("The camera did not deliver the selected 3840 × 2160 format")
        }
        let rawK = SIMD4(payload.intrinsics[0,0], payload.intrinsics[1,1], payload.intrinsics[2,0], payload.intrinsics[2,1])
        let orientedK = rotation.intrinsics(rawK, width: rawSize.x, height: rawSize.y)
        let k = try CaptureGeometry.resizedIntrinsics(orientedK, from: rotation.size(rawSize.x, rawSize.y), to: SIMD2(color.width, color.height))
        let pose = rotation.cameraToWorld(CaptureGeometry.cvCameraToWorld(arCameraToWorld: payload.arCameraToWorld))
        let camera = HexelCamera(width:color.width,height:color.height,intrinsics:[k.x,k.y,k.z,k.w],cameraToWorld:CaptureGeometry.rowMajor(pose))
        let view = try HexelsMetal.CaptureView(camera:camera,color:color)
        let index = frames.count, name = String(format:"%05d",index)
        let split = index % 8 == 0 ? "test" : "train"
        let filename = "\(name).\(imageExtension)"
        let imagePath = "images/\(filename)"
        // Only a fully encoded frame receives a numbered name usable for recovery.
        let temporary = staging.appendingPathComponent(".pending.\(imageExtension)")
        try color.write(to: temporary, jpegQuality: imageExtension == "jpg" ? (settings.longEdge == 1920 ? 0.94 : 0.90) : nil)
        writtenBytes += try fileBytes(temporary.lastPathComponent)
        var frame: [String: Any] = ["name":filename,"image":imagePath,"width":color.width,"height":color.height,
            "intrinsics":[k.x,k.y,k.z,k.w],"camera_to_world":CaptureGeometry.rowMajor(pose),"split":split]
        var samples: [CaptureSample]?
        if let buffer = payload.depth {
            let depth = try CapturePixels.depth(buffer, confidence: payload.confidence, rotation: rotation)
            let path = "depth/\(name).f32"
            try writeFloats(depth.meters,to:staging.appendingPathComponent(path))
            writtenBytes += depth.meters.count*4
            frame["depth_file"] = path; frame["depth_width"] = depth.width; frame["depth_height"] = depth.height
            if let confidence = depth.confidence {
                let path = "depth/\(name).confidence.u8"
                try Data(confidence).write(to:staging.appendingPathComponent(path),options:.atomic)
                writtenBytes += confidence.count; frame["confidence_file"] = path
            }
            depthFrames += 1
            if split == "train" {
                samples = try CaptureGeometry.depthSamples(depth:depth,view:view,stride:4,minConfidence:1,
                    maxSamples:settings.samplesPerTrainingFrame)
                trainingDepthFrames += 1
            }
        } else if split == "train" {
            samples = try CaptureGeometry.sparseSamples(worldPoints:payload.featurePoints,view:view,
                maxSamples:settings.samplesPerTrainingFrame)
            sparseFrames += 1
            if min(camera.width, camera.height) >= 32 {
                let inverse = pose.inverse
                let depths = (samples ?? []).map { (inverse * SIMD4($0.position, 1)).z }.sorted()
                if !depths.isEmpty { trackedDepths.append(depths[depths.count / 2]) }
            }
        }
        guard writtenBytes <= 480*1_048_576 else { throw HexelsError.resourceLimit("Private capture exceeds 480 MiB; finish a smaller capture") }
        if let samples { try addSeeds(samples, sparse: payload.depth == nil) }
        try FileManager.default.moveItem(at: temporary, to: staging.appendingPathComponent(imagePath))
        if split == "train", min(camera.width, camera.height) >= 32 {
            stereoViews.append((camera, staging.appendingPathComponent(imagePath)))
        }
        guide.record(pose: pose, intrinsics: k, size: SIMD2(color.width, color.height),
                     samples: samples, walkthrough: settings.isWalkthrough)
        if firstTimestamp == nil { firstTimestamp = payload.timestamp }
        timestamps.append(payload.timestamp-firstTimestamp!)
        maxPoseError = max(maxPoseError,payload.landscapePoseError)
        frames.append(frame)
    }

    /// On devices without LiDAR, estimate surface points from pairs of
    /// training cameras. Keep the measured AR features if stereo lacks support.
    private func addStereo(canRun: () -> Bool, isCancelled: () -> Bool) throws -> (pairs: Int, cells: Int) {
        guard trainingDepthFrames == 0, stereoViews.count >= 2, canRun() else { return (0, 0) }
        let median = trackedDepths.isEmpty ? 1.4 : trackedDepths.sorted()[trackedDepths.count / 2]
        // Keep the stereo range valid for very close or distant tracked features.
        let typical = min(8, max(0.2, median))
        let options = CaptureStereoOptions(minimumDepth: max(0.2, typical * 0.35),
                                           maximumDepth: min(8, typical * 2.5))
        let pairs = try CaptureStereo.pairs(cameras: stereoViews.map(\.camera), maxPairs: 16, options: options)
        let before = pointCount
        var measured = 0
        for (index, pair) in pairs.enumerated() {
            if isCancelled() { throw CancellationError() }
            guard canRun(), pointCount < settings.maxSeeds else { break }
            let quota = max(1, (settings.maxSeeds - pointCount) / (pairs.count - index))
            do {
                try autoreleasepool {
                    let a = stereoViews[pair.first], b = stereoViews[pair.second]
                    let result = try CaptureStereo.measure(
                        first: CapturePixels.stereoView(at: a.image, camera: a.camera),
                        second: CapturePixels.stereoView(at: b.image, camera: b.camera),
                        maxSamples: min(4_000, quota), options: options)
                    if !result.samples.isEmpty {
                        try accumulator.add(result.samples)
                        measured += 1
                    }
                }
            } catch HexelsError.resourceLimit { break }
        }
        return (measured, pointCount - before)
    }

    func finish(meshes: [CapturedMeshBuffers], droppedMeshes: Int, canMeasureStereo: () -> Bool = { true },
                isCancelled: () -> Bool = { false }) throws -> (bundle: URL, mesh: URL?) {
        if isCancelled() { throw CancellationError() }
        guard canFinish else { throw HexelsError.invalid("Need at least 12 accepted views, a 12 cm translated baseline and 64 valid seed cells. Move slowly around a textured static scene.") }
        let training = frames.indices.filter { frames[$0]["split"] as? String == "train" }
        var reconstruction: CaptureReconstruction.Result?
        if trainingDepthFrames > 0, training.count == stereoViews.count {
            reconstruction = try CaptureReconstruction.build(
                cameras: stereoViews.map(\.camera), images: stereoViews.map(\.image),
                maxSeeds: settings.maxSeeds, voxelSize: settings.voxelSize,
                canRun: canMeasureStereo, isCancelled: isCancelled,
                depth: { try CaptureReconstruction.depth(for: frames[training[$0]], in: staging) })
        }
        var stereo = (pairs: 0, cells: 0), reserveUsed = 0
        let parameters: [Float]
        if let reconstruction {
            for (i, camera) in zip(training, reconstruction.cameras) {
                frames[i]["camera_to_world"] = camera.cameraToWorld
            }
            parameters = reconstruction.parameters
        } else {
            stereo = try addStereo(canRun: canMeasureStereo, isCancelled: isCancelled)
            reserveUsed = pointCount < settings.previewBudget ? reserve.count : 0
            if reserveUsed > 0 { try accumulator.add(reserve, fillingGapsOnly: true, cellLimit: settings.previewBudget) }
            parameters = try accumulator.parameters()
        }
        reserve.removeAll()
        publishedCount = parameters.count / 20
        if isCancelled() { throw CancellationError() }
        try writeFloats(parameters,to:staging.appendingPathComponent("parameters.f32"))
        let order = try CaptureGeometry.trainingOrder(training).map(\.littleEndian)
        try order.withUnsafeBytes { try Data($0).write(to:staging.appendingPathComponent("view_order.u32"),options:.atomic) }
        var meshFile: String?
        var meshVertexCount = 0, meshTriangleCount = 0
        if !meshes.isEmpty {
            var vertices: [SIMD3<Float>] = [], triangles: [SIMD3<UInt32>] = []
            for mesh in meshes {
                let surface = try TriangleSurface.fromStridedBuffers(vertices:mesh.vertices,vertexCount:mesh.vertexCount,
                    vertexStride:mesh.vertexStride,vertexOffset:mesh.vertexOffset,indices:mesh.indices,
                    triangleCount:mesh.triangleCount,indexBytes:mesh.indexBytes,transform:mesh.transform)
                guard vertices.count+surface.vertices.count <= 250_000, triangles.count+surface.triangles.count <= 500_000 else {
                    throw HexelsError.resourceLimit("Captured mesh exceeds 250K vertices / 500K triangles; use a smaller area")
                }
                let base = UInt32(vertices.count)
                vertices.append(contentsOf:surface.vertices)
                triangles.append(contentsOf:surface.triangles.map { $0 &+ SIMD3(repeating:base) })
            }
            if !triangles.isEmpty {
                meshFile = "captured_surface.obj"
                let surface = try TriangleSurface(vertices:vertices,triangles:triangles,
                    label:"ARKit captured LiDAR surface, world meters; all-session geometry, not the trained Hexels model")
                try SurfaceExport.writeOBJ(surface,to:staging.appendingPathComponent(meshFile!))
                meshVertexCount = vertices.count; meshTriangleCount = triangles.count
            }
        }
        var provenance: [String: Any] = ["source":"local ARSession guided capture","world_units":"meters",
            "image_orientation":1,"pixel_coordinates":"integer centers; RGB, depth and calibration share the same rotation",
            "sensor_quarter_turns_clockwise":settings.rotation.rawValue,
            "camera_axes":"right/down/forward","tracking_pose_source":"ARKit visual-inertial estimate; all-session observations",
            "seed_rgb_and_depth_use_heldout_frames":false,"initialization":"training-frame confident axial depth or tracked points with optional calibrated stereo",
            "stereo_pairs_with_samples":stereo.pairs,"additional_stereo_cells":stereo.cells,
            "tracking_and_mesh_use_all_session_observations":true,"rgb_and_depth_seed_observations_use_training_split_only":true,
            "sparse_normal_limit":"camera-facing prior; not measured dense normals","pose_orientation_max_absolute_error":maxPoseError,
            "training_order":"shuffled_epochs_v1"]
        if let reconstruction { provenance.merge(reconstruction.provenance) { _, value in value } }
        var manifest: [String: Any] = ["schema_version":1,"variant":"v1","parameter_layout":"hexels_v1_log_wxyz_20",
            "primitive_count":parameters.count/20,"parameters_file":"parameters.f32","view_order_file":"view_order.u32",
            "render_visibility":"published_v1","photometric_loss":"published_v1",
            "background":[0,0,0],"frames":frames,"provenance":provenance]
        if let meshFile { manifest["captured_surface_file"] = meshFile }
        var record: [String: Any] = ["schema_version":1,"frame_count":frameCount,"training_frames":training.count,
            "held_out_frames":frameCount-training.count,"depth_frames":depthFrames,"training_depth_frames":trainingDepthFrames,
            "sparse_training_frames":sparseFrames,"seed_cells":parameters.count/20,"seed_samples":accumulator.acceptedSamples,
            "capture_mode":settings.isWalkthrough ? "walkthrough_uhd" : "compact",
            "source_width":frames[0]["width"] ?? 0,"source_height":frames[0]["height"] ?? 0,
            "seed_samples_per_training_frame_limit":settings.samplesPerTrainingFrame,
            "max_initial_seed_quota_per_training_frame":settings.initialQuota,
            "dropped_seed_samples":accumulator.droppedSamples + reserveCandidates - reserveUsed,"voxel_size_meters":settings.voxelSize,
            "translated_span_meters":translationSpan,"relative_frame_timestamps_seconds":timestamps,
            "first_last_camera_separation_meters":simd_distance(positions[0], positions[positions.count-1]),
            "mesh_vertices":meshVertexCount,"mesh_triangles":meshTriangleCount,"dropped_mesh_updates":droppedMeshes,
            "source_images_uploaded":false,"provenance":provenance]
        if let reconstruction { record.merge(reconstruction.provenance) { _, value in value } }
        try writeJSON(record,to:staging.appendingPathComponent("capture.json"))
        try writeJSON(record,to:staging.appendingPathComponent("capture_summary.json"))
        try writeJSON(manifest,to:staging.appendingPathComponent("manifest.json"))
        let validated = try SceneBundle(url:staging)
        guard validated.initialParameters.count == parameters.count,
              validated.frames.count == frameCount else { throw HexelsError.invalid("Final capture bundle validation differs") }
        // Decode one view for validation and release it before the next view.
        for frame in validated.frames {
            if isCancelled() { throw CancellationError() }
            try autoreleasepool {
                if settings.isWalkthrough { _ = try validated.detailImage(for: frame) }
                else { _ = try validated.image(for: frame, maxDecodedBytes: 64 * 1_048_576) }
            }
        }
        guard let files = FileManager.default.enumerator(at:staging,includingPropertiesForKeys:[.fileSizeKey]) else { throw HexelsError.invalid("Cannot verify private capture file sizes") }
        var totalBytes = 0, fileCount = 0
        for case let file as URL in files {
            totalBytes += try file.resourceValues(forKeys:[.fileSizeKey]).fileSize ?? 0
            fileCount += 1
        }
        guard totalBytes <= 512*1_048_576, fileCount <= 2_000 else { throw HexelsError.resourceLimit("Completed capture exceeds the app's import bounds") }
        if isCancelled() { throw CancellationError() }
        let final = root.appendingPathComponent("scene",isDirectory:true)
        try FileManager.default.moveItem(at:staging,to:final)
        try? FileManager.default.removeItem(at: root.appendingPathComponent(".recording"))
        try? recording.close()
        return (final,meshFile.map { final.appendingPathComponent($0) })
    }

    func cancel() {
        guide = CaptureGuide()
        reserve.removeAll()
        try? FileManager.default.removeItem(at: root)
        try? recording.close()
    }
    private func fileBytes(_ path: String) throws -> Int { try staging.appendingPathComponent(path).resourceValues(forKeys:[.fileSizeKey]).fileSize ?? 0 }
    private func writeFloats(_ values: [Float], to url: URL) throws {
        var data = Data(); data.reserveCapacity(values.count*4)
        for item in values { var bits = item.bitPattern.littleEndian; withUnsafeBytes(of:&bits) { data.append(contentsOf:$0) } }
        try data.write(to:url,options:.atomic)
    }
    private func writeJSON(_ object: [String: Any], to url: URL) throws {
        try JSONSerialization.data(withJSONObject:object,options:[.prettyPrinted,.sortedKeys]).write(to:url,options:.atomic)
    }
}
