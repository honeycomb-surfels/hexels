@preconcurrency import AVFoundation
import ColmapSparse
import CoreGraphics
import Foundation
import HexelsMetal
import ImageIO
import UniformTypeIdentifiers
import simd

/// Prepares one private, bounded scene directory at a time. Every input is a local file.
enum MobileScenePreparation {
    // ColmapSparse 0.1.0 enforces 256 in both its Swift and native entry points.
    private static let maximumViews = 256
    private static let maximumImageEdge = 2048
    private static let stagingBytes = 384 * 1024 * 1024

    private struct Calibration: Decodable {
        struct Photo: Decodable {
            let width: Int
            let height: Int
            let intrinsics: [Float]
        }
        var photographs: [String: Photo]?
        var video_horizontal_fov_degrees: Float?
    }

    private struct View {
        let camera: HexelCamera
        let name: String
        let path: String
        let split: String
    }

    private static func refine(_ views: [View], poses: [HexelCamera], original: [HexelCamera]?,
                               staging: URL) throws -> [View]? {
        guard views.count == poses.count, views.allSatisfy({ $0.split == "train" }) else { return nil }
        let adjusted = try PhotoAdjustment.refine(cameras: poses, original: original, checkResources: checkResources) { index in
            let url = staging.appendingPathComponent(views[index].path)
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let image = thumbnail(source, edge: 1280, orientation: false) else {
                throw HexelsError.invalid("Cannot decode a training image for camera adjustment")
            }
            return image
        }
        guard let adjusted else { return nil }
        return zip(views, adjusted).map { view, camera in
            View(camera: camera, name: view.name, path: view.path, split: view.split)
        }
    }

    static func rebuild(_ bundle: SceneBundle, training: [Int], in captures: URL, maxSeeds: Int,
                        repairWalk: Bool = false, refineCameras: Bool = false,
                        useDepth: Bool = false, reuseSeeds: Bool = false) throws -> URL {
        let (root, staging) = try makeStaging(in: captures)
        do {
            let trainingSet = Set(training)
            guard trainingSet.count == training.count, training.allSatisfy({
                bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train"
            }) else { throw HexelsError.invalid("Rebuilding requires distinct training views.") }
            var views: [View] = []
            var repair: WalkingTrajectory.Correction?
            if repairWalk {
                guard training == Array(bundle.frames.indices), bundle.frames.allSatisfy({ $0.split == "train" }) else {
                    throw HexelsError.invalid("Walk repair needs the entire original photo sequence without reserved views.")
                }
                repair = try WalkingTrajectory.correct(bundle.frames.map(\.camera))
                guard repair != nil else {
                    throw HexelsError.invalid("No paired reversals on a level path could be corrected. The current scene is unchanged.")
                }
            }
            for (index, frame) in bundle.frames.enumerated() where trainingSet.contains(index) || frame.split == "test" {
                try Task.checkCancellation()
                let source = bundle.url.appendingPathComponent(frame.image).resolvingSymlinksInPath()
                guard source.path.hasPrefix(bundle.url.path + "/") else { throw HexelsError.invalid("Stereo source moved outside the scene") }
                let path = "images/\(views.count).\(source.pathExtension.lowercased())"
                try FileManager.default.copyItem(at: source, to: staging.appendingPathComponent(path))
                views.append(View(camera: repair?.cameras[index] ?? frame.camera, name: frame.name, path: path, split: frame.split))
            }
            if reuseSeeds {
                guard !repairWalk, !useDepth, bundle.recipeHint == "detail",
                      training == bundle.frames.indices.filter({ bundle.frames[$0].split == "train" }) else {
                    throw HexelsError.invalid("This fit needs all original training cameras.")
                }
                // Keep the measured seed positions, color and calibration.
                // No optimizer state or exposure estimate carries over.
                return try publish(views: views, root: root, staging: staging, parameters: bundle.initialParameters,
                    background: bundle.background, provenance: [
                        "pose_source": "saved capture", "initialization": "original training seeds",
                        "seed_rgb_and_depth_use_heldout_frames": false, "source_images_uploaded": false])
            }
            if useDepth {
                // Retain the original capture, its mesh and optimizer. Only the
                // new scene receives the corrected training cameras and seeds.
                let raw = try MemoryLibrary.boundedData(bundle.url.appendingPathComponent("manifest.json"), limit: 4 << 20)
                guard !repairWalk, let manifest = try JSONSerialization.jsonObject(with: raw) as? [String: Any],
                      let rows = manifest["frames"] as? [[String: Any]], rows.count == bundle.frames.count,
                      let source = manifest["provenance"] as? [String: Any], source["source"] as? String == "local ARSession guided capture",
                      source["depth_stereo_version"] == nil
                else { throw HexelsError.invalid("Rebuilding with depth needs the original tracked capture.") }
                let originals = training.sorted()
                let indices = views.indices.filter { views[$0].split == "train" }
                let walkthrough = indices.contains { max(views[$0].camera.width, views[$0].camera.height) > 2048 }
                let result = try CaptureReconstruction.build(cameras: indices.map { views[$0].camera },
                    images: indices.map { staging.appendingPathComponent(views[$0].path) },
                    maxSeeds: min(maxSeeds, 100_000), voxelSize: walkthrough || maxSeeds <= 25_000 ? 0.02 : 0.012,
                    canRun: { PlatformDeviceState.canReconstruct(maxSeeds: maxSeeds) }) { slot in
                        let index = originals[slot]
                        guard rows[index]["image"] as? String == bundle.frames[index].image,
                              rows[index]["split"] as? String == "train" else {
                            throw HexelsError.invalid("The capture changed during preparation.")
                        }
                        return try CaptureReconstruction.depth(for: rows[index], in: bundle.url)
                    }
                try checkResources()
                guard let result else {
                    throw HexelsError.invalid("Insufficient depth coverage or free memory to rebuild. Your original is unchanged.")
                }
                for (index, camera) in zip(indices, result.cameras) {
                    let prior = views[index]
                    views[index] = View(camera: camera, name: prior.name, path: prior.path, split: "train")
                }
                var provenance = result.provenance
                provenance["pose_source"] = "ARKit tracking across the capture"
                provenance["world_units"] = "meters"
                provenance["seed_rgb_and_depth_use_heldout_frames"] = false
                provenance["source_images_uploaded"] = false
                return try publish(views: views, root: root, staging: staging, parameters: result.parameters,
                    background: bundle.background, provenance: provenance)
            }
            var adjusted = false
            if repair != nil || (refineCameras && views.allSatisfy({ $0.split == "train" })) {
                // The adjustment must never load reserved images. Original
                // poses provide a stronger prior outside the repaired segment.
                let original = repair == nil ? nil : bundle.frames.map(\.camera)
                if let refined = try refine(views, poses: views.map(\.camera), original: original, staging: staging) {
                    views = refined
                    adjusted = true
                }
            }
            // Discard points triangulated before a correction. Stereo must
            // rebuild geometry in the corrected camera coordinate system.
            return try finish(views: views, sparse: nil, root: root, staging: staging, maxSeeds: maxSeeds,
                              poseSource: repair == nil ? (adjusted ? "RGB bundle adjustment" : "provided calibrated cameras") :
                                (adjusted ? "level walk continuity and RGB bundle adjustment" :
                                            "level walk continuity from ordered camera estimates"),
                              inputViews: views.count, background: bundle.background,
                              calibration: repair.map { ["reoriented_views": $0.reversedCount, "path_jumps": $0.jumpCount,
                                                        "rgb_bundle_adjustment": adjusted] })
        } catch {
            try? FileManager.default.removeItem(at: root)
            throw error
        }
    }

    static func register(_ inputs: [URL], in captures: URL, maxSeeds: Int, fastRegistration: Bool = false,
                         personal: SceneSettings? = nil, staged: @escaping @Sendable () -> Void = {},
                         progress: @escaping @Sendable (String) -> Void = { _ in }) async throws -> URL {
        guard inputs.allSatisfy(\.isFileURL), (1...maximumViews + 1).contains(inputs.count) else {
            throw HexelsError.invalid("Select up to \(maximumViews) local images or one video and optional calibration JSON")
        }
        let calibrationFiles = inputs.filter { $0.pathExtension.lowercased() == "json" }
        guard calibrationFiles.count <= 1 else { throw HexelsError.invalid("Select one calibration JSON") }
        let calibration: Calibration?
        if let file = calibrationFiles.first {
            let scoped = file.startAccessingSecurityScopedResource()
            defer { if scoped { file.stopAccessingSecurityScopedResource() } }
            guard try file.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? Int.max <= 512 * 1024 else {
                throw HexelsError.resourceLimit("Calibration JSON exceeds 512 KiB")
            }
            calibration = try JSONDecoder().decode(Calibration.self, from: Data(contentsOf: file))
        } else {
            calibration = nil
        }
        let media = inputs.filter { $0.pathExtension.lowercased() != "json" }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
        guard Set(media.map(\.lastPathComponent)).count == media.count else {
            throw HexelsError.invalid("Media needs unique filenames")
        }
        let (root, staging) = try makeStaging(in: captures)
        var committed = false
        do {
            var job = PreparationJob()
            // Mark this import before the first copy. A terminated app can expose
            // partial inputs for deletion without mistaking them for a resumable job.
            if personal != nil { try job.save(in: staging) }
            var stagedBytes = 0
            var expectedViews = media.count
            func add(_ image: CGImage, intrinsics k: [Float], original: URL? = nil, name: String? = nil) throws {
                // Reserve room for remaining frames. Keep original bytes when
                // possible and only recompress large files inside staging.
                let allowance = (stagingBytes - stagedBytes) / (expectedViews - job.frames.count)
                let originalBytes = try original?.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? Int.max
                let copy = originalBytes <= allowance ? original : nil
                let ext = copy?.pathExtension.lowercased() ?? "jpg"
                let encodedName = String(format: "%06d", job.frames.count + 1) + "." + ext
                let path = "images/\(encodedName)"
                let target = staging.appendingPathComponent(path)
                if let copy {
                    try FileManager.default.copyItem(at: copy, to: target)
                } else {
                    let pixels = try rgba(image)
                    try pixels.write(to: target, jpegQuality: 0.95)
                    if try target.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? Int.max > allowance {
                        try pixels.write(to: target, jpegQuality: 0.85)
                    }
                }
                stagedBytes += try target.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
                guard stagedBytes <= stagingBytes else {
                    throw HexelsError.resourceLimit("Selected images exceed the 384 MiB local scene preparation budget")
                }
                job.frames.append(.init(file: encodedName, name: name ?? encodedName, width: UInt32(image.width),
                                        height: UInt32(image.height), intrinsics: k))
            }
            let isVideo = media.count == 1 && UTType(filenameExtension: media[0].pathExtension)?.conforms(to: .movie) == true
            if isVideo, let file = media.first {
                let scoped = file.startAccessingSecurityScopedResource()
                defer { if scoped { file.stopAccessingSecurityScopedResource() } }
                let fov = calibration?.video_horizontal_fov_degrees
                if let fov, !fov.isFinite || !(20...120).contains(fov) {
                    throw HexelsError.invalid("Video horizontal field of view must be 20 to 120 degrees.")
                }
                try await ClipSampler.read(file, edge: maximumImageEdge, limit: maximumViews, progress: progress) { image, count in
                    try checkResources()
                    expectedViews = count
                    let focal: Float
                    if let fov {
                        focal = Float(image.width) / (2 * tan(fov * .pi / 360))
                        job.supplied += 1
                    } else {
                        focal = PhotoCalibration.focal(width: image.width, height: image.height, equivalent35mm: nil).pixels
                        job.missing += 1
                    }
                    try add(image, intrinsics: centered(focal, width: image.width, height: image.height))
                }
            } else {
                guard (8...maximumViews).contains(media.count) else {
                    throw HexelsError.invalid("Select 8 to \(maximumViews) overlapping images")
                }
                var check = ClipSampler.PhotoCheck()
                for file in media {
                    try checkResources()
                    try autoreleasepool {
                        // Hold a single document-picker scope even for a 256-photo roll.
                        let scoped = file.startAccessingSecurityScopedResource()
                        defer { if scoped { file.stopAccessingSecurityScopedResource() } }
                        guard let source = CGImageSourceCreateWithURL(file as CFURL, nil),
                              let metadata = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                              let image = thumbnail(source, edge: maximumImageEdge, orientation: true) else {
                            throw HexelsError.invalid("Cannot decode a local image")
                        }
                        if personal != nil { try check.include(image) }
                        let k: [Float]
                        if let info = calibration?.photographs?[file.lastPathComponent] {
                            guard info.width > 0, info.height > 0, info.intrinsics.count == 4,
                                  info.intrinsics.allSatisfy(\.isFinite), min(info.intrinsics[0], info.intrinsics[1]) > 0,
                                  abs(Double(info.width) / Double(info.height) - Double(image.width) / Double(image.height)) < 0.015 else {
                                throw HexelsError.invalid("Calibration must describe the oriented image, including its aspect ratio")
                            }
                            k = DevicePolicy.resizedIntrinsics(info.intrinsics, oldWidth: info.width, oldHeight: info.height,
                                                              newWidth: image.width, newHeight: image.height)
                            job.supplied += 1
                        } else {
                            let exif = metadata[kCGImagePropertyExifDictionary] as? [CFString: Any]
                            let focal = PhotoCalibration.focal(width: image.width, height: image.height,
                                equivalent35mm: (exif?[kCGImagePropertyExifFocalLenIn35mmFilm] as? NSNumber)?.floatValue)
                            if !focal.fromEXIF { job.missing += 1 }
                            k = centered(focal.pixels, width: image.width, height: image.height)
                        }
                        let extensionIsSupported = ["jpg", "jpeg", "png", "heic"].contains(file.pathExtension.lowercased())
                        let unrotated = ((metadata[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1) == 1
                        let originalSize = (metadata[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue == image.width
                            && (metadata[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue == image.height
                        let original = extensionIsSupported && unrotated && originalSize ? file : nil
                        try add(image, intrinsics: k, original: original, name: file.lastPathComponent)
                    }
                }
                if personal != nil { try check.validate() }
            }
            job.video = isVideo
            _ = try PhotoCalibration.shouldRefine(missing: job.missing, supplied: job.supplied)
            if let personal {
                // The session moves with the scene, even if the app closes immediately after the rename.
                try JSONEncoder().encode(LocalSession(settings: personal, directory: "."))
                    .write(to: staging.appendingPathComponent("active_session.json"), options: .atomic)
                try job.save(in: staging)
                committed = true
                staged()
            }
            return try await prepare(job, in: staging, maxSeeds: maxSeeds, quick: fastRegistration,
                                     resumable: committed, progress: progress)
        } catch {
            if !committed { try? FileManager.default.removeItem(at: root) }
            throw error
        }
    }

    static func resume(_ staging: URL, maxSeeds: Int, progress: @escaping @Sendable (String) -> Void) async throws -> URL {
        let job = try MemoryLibrary.preparation(in: staging)
        return try await prepare(job, in: staging, maxSeeds: maxSeeds, quick: false, resumable: true, progress: progress)
    }

    private static func prepare(_ input: PreparationJob, in staging: URL, maxSeeds: Int, quick: Bool,
                                resumable: Bool, progress: @escaping @Sendable (String) -> Void) async throws -> URL {
        try checkResources()
        var job = input
        let root = staging.deletingLastPathComponent()
        let output = root.appendingPathComponent(".colmap", isDirectory: true)
        let sparse = output.appendingPathComponent("sparse/0", isDirectory: true)
        let refine = try PhotoCalibration.shouldRefine(missing: job.missing, supplied: job.supplied)
        var calibrations: [[UInt32]: UInt32] = [:]
        var stored: [String: PreparationJob.Frame] = [:]
        let registration = try job.frames.map { frame in
            let k = frame.intrinsics
            let key = [frame.width, frame.height] + k.map(\.bitPattern)
            let id = calibrations[key] ?? UInt32(calibrations.count + 1)
            calibrations[key] = id
            // COLMAP uses half-integer pixel centers.
            let camera = try SparseCamera(calibrationID: id, width: frame.width, height: frame.height,
                model: .pinhole(fx: Double(k[0]), fy: Double(k[1]), cx: Double(k[2]) + 0.5, cy: Double(k[3]) + 0.5))
            stored[frame.file] = frame
            return try SparseImage(url: staging.appendingPathComponent("images/" + frame.file), camera: camera)
        }
        func options(fast: Bool) -> SparseOptions {
            var options = SparseOptions()
            options.refineIntrinsics = refine
            options.maxImages = UInt32(maximumViews)
            options.maxNumFeatures = min(options.maxNumFeatures, UInt32(786_432 / registration.count))
            options.keyframeStride = max(options.keyframeStride, UInt32((registration.count + 23) / 24))
            if fast {
                options.firstOctave = 0
                options.maxNumFeatures = min(options.maxNumFeatures, quick ? 2_048 : 4_096)
                options.sequentialOverlap = 10
            } else if registration.count > 128 {
                options.sequentialOverlap = 8
            }
            options.maxRuntimeSeconds = max(600, UInt32(registration.count) * 6)
            return options
        }
        func align(fast: Bool, retryRatio: Float? = nil) async throws -> PreparationJob.Alignment {
            try checkResources()
            let inputs: [SparseImage]
            if let ratio = retryRatio {
                inputs = try registration.map { view in
                    let c = view.camera
                    let f = Double(ratio) * Double(max(c.width, c.height))
                    let camera = try SparseCamera(calibrationID: c.calibrationID, width: c.width, height: c.height,
                        model: .pinhole(fx: f, fy: f, cx: Double(c.width) / 2, cy: Double(c.height) / 2))
                    return try SparseImage(url: view.url, camera: camera)
                }
            } else {
                inputs = registration
            }
            if FileManager.default.fileExists(atPath: output.path) { try FileManager.default.removeItem(at: output) }
            progress(retryRatio == nil ? "Finding camera positions in \(registration.count) views…" :
                "Retrying alignment with a narrower field of view…")
            let result = try await SparseReconstructor().reconstruct(images: inputs, outputDirectory: output, options: options(fast: fast)) { update in
                let label: String
                switch update.stage {
                case .preparing: label = "Preparing images"
                case .extracting: label = "Finding details"
                case .matching: label = "Matching views"
                case .mapping: label = "Estimating camera positions"
                case .exporting, .finished: label = "Checking alignment"
                @unknown default: return
                }
                if update.total > 0, update.completed <= update.total {
                    progress("\(label) · \(update.completed) of \(update.total)")
                } else {
                    progress(label + "…")
                }
            }
            return .init(registeredImages: result.registeredImages, points: result.points, observations: result.observations,
                         meanReprojectionError: result.meanReprojectionError, meanTrackLength: result.meanTrackLength,
                         elapsedSeconds: result.elapsedSeconds, fast: fast, retryFocalRatio: retryRatio)
        }
        func validated(_ result: PreparationJob.Alignment) throws -> ColmapSparseModel {
            // Only adjust a single unknown lens. Never move cameras supplied by
            // a calibration file, or a lens initialized from EXIF or a clip.
            let useTracks = !quick && !result.fast && !job.video && maxSeeds >= 50_000 &&
                refine && job.missing == registration.count && job.supplied == 0 &&
                calibrations.count == 1 && (8...96).contains(registration.count) &&
                (0...0.9).contains(result.meanReprojectionError)
            let model = try ColmapSparseModel(directory: sparse, refineSelfCalibration: useTracks,
                                              checkResources: checkResources)
            guard model.views.count == Int(result.registeredImages), model.views.count >= 4 else {
                throw HexelsError.invalid("Camera registration returned inconsistent views")
            }
            if refine {
                try PhotoCalibration.validateFit(cameras: model.views.map(\.camera), meanReprojectionError: result.meanReprojectionError)
            }
            return model
        }

        let result: PreparationJob.Alignment
        let model: ColmapSparseModel
        if let saved = job.alignment {
            progress("Restoring camera positions…")
            result = saved
            model = try validated(saved)
        } else {
            // Ordered clips have dense overlap. Retry with the full feature pyramid
            // if the lower-cost pass loses views, has weak tracks or fails calibration.
            let automatic = resumable && job.video
            func solve() async throws -> (PreparationJob.Alignment, ColmapSparseModel) {
                if automatic {
                    do {
                        let first = try await align(fast: true)
                        if DevicePolicy.acceptsAlignment(inputs: registration.count, registered: Int(first.registeredImages),
                            points: first.points, track: first.meanTrackLength, error: first.meanReprojectionError) {
                            return (first, try validated(first))
                        }
                    } catch SparseError.reconstructionFailed, HexelsError.invalid {
                        try checkResources()
                    }
                    progress("Checking the clip with finer details…")
                }
                do {
                    let final = try await align(fast: quick)
                    return (final, try validated(final))
                } catch {
                    switch error {
                    case SparseError.reconstructionFailed, HexelsError.invalid: break
                    default: throw error
                    }
                    // Long lenses can converge to a distorted wide-angle fit.
                    // Retry once, only when every focal length was a guess.
                    guard !quick, !job.video, job.missing == registration.count, job.supplied == 0 else { throw error }
                    try checkResources()
                    let retry = try await align(fast: false, retryRatio: 2 * PhotoCalibration.initialFocalRatio)
                    return (retry, try validated(retry))
                }
            }
            (result, model) = try await solve()
            if resumable {
                job.alignment = result
                try job.save(in: staging)
            }
        }
        try checkResources()
        var views = try model.views.map { registered in
            guard let frame = stored.removeValue(forKey: registered.name) else {
                throw HexelsError.invalid("Camera registration returned an unknown image")
            }
            return View(camera: registered.camera, name: frame.name, path: "images/" + frame.file, split: "train")
        }
        let config = options(fast: result.fast)
        var lens: [String: Any] = ["refine_focal_length": refine, "camera_groups": calibrations.count,
                                   "supplied_views": job.supplied, "self_calibrated_views": job.missing,
                                   "exif_views": job.video ? 0 : registration.count - job.supplied - job.missing]
        if job.missing > 0 {
            lens["starting_focal_over_long_edge"] = result.retryFocalRatio ?? PhotoCalibration.initialFocalRatio
            lens["retried_focal_length"] = result.retryFocalRatio != nil
        }
        lens["track_refinement"] = model.refinedSelfCalibration
        if model.refinedSelfCalibration {
            lens["retriangulated_points"] = model.points.count
            lens["refined_focal_px"] = Array(model.views[0].camera.intrinsics.prefix(2))
        }
        lens["registration_options"] = ["preset": result.fast ? (quick ? "quick" : "video") : "quality",
                                        "max_features_per_view": config.maxNumFeatures,
                                        "first_octave": config.firstOctave, "sequential_overlap": config.sequentialOverlap,
                                        "keyframe_stride": config.keyframeStride] as [String: Any]
        // Repetitive interiors can align to the opposite wall with low average
        // reprojection error. Require both path continuity and independent RGB
        // matches before replacing any camera or discarding the sparse priors.
        var corrected = false
        if !quick, maxSeeds > 50_000, let repair = try WalkingTrajectory.correct(views.map(\.camera)) {
            let original = views.map(\.camera)
            let poses = original.map(\.cameraToWorld)
            if DevicePolicy.acceptsWalkRepair(original: poses, repaired: repair.cameras.map(\.cameraToWorld)) {
                progress("Checking camera turns against the photos…")
                if let refined = try Self.refine(views, poses: repair.cameras, original: original, staging: staging),
                   DevicePolicy.acceptsWalkRepair(original: poses, repaired: refined.map({ $0.camera.cameraToWorld })) {
                    views = refined
                    corrected = true
                    lens["reoriented_views"] = repair.reversedCount
                    lens["path_jumps"] = repair.jumpCount
                    lens["rgb_bundle_adjustment"] = true
                }
            }
        }
        let scene = try finish(views: views, sparse: corrected ? nil : model, root: root, staging: staging,
                               maxSeeds: maxSeeds, poseSource: corrected ? "level walk continuity and RGB bundle adjustment" :
                                   "COLMAP-Metal incremental SfM and bundle adjustment",
                               inputViews: registration.count, background: .zero, registration: result, calibration: lens, progress: progress)
        // The directory rename in finish commits the scene. Keep every staged
        // image and the sparse model intact until that commit succeeds.
        for frame in stored.values { try? FileManager.default.removeItem(at: scene.appendingPathComponent("images/" + frame.file)) }
        try? FileManager.default.removeItem(at: output)
        if resumable { try? FileManager.default.removeItem(at: root.appendingPathComponent("preparation.json")) }
        return scene
    }

    private static func makeStaging(in captures: URL) throws -> (URL, URL) {
        var root = captures.appendingPathComponent(UUID().uuidString, isDirectory: true)
        let staging = root.appendingPathComponent(".staging", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: staging.appendingPathComponent("images"), withIntermediateDirectories: true)
            var values = URLResourceValues(); values.isExcludedFromBackup = true
            try root.setResourceValues(values)
            return (root, staging)
        } catch { try? FileManager.default.removeItem(at: root); throw error }
    }

    private static func checkResources() throws {
        try Task.checkCancellation()
        switch ProcessInfo.processInfo.thermalState {
        case .serious, .critical: throw TrainingPause(reason: "Preparation stopped for device thermal pressure. Try again after it cools.")
        default: break
        }
    }

    /// A temporary, single-image preview. Its relative scale is intentionally
    /// independent of the cameras and observations used for reconstruction.
    static func draft(from url: URL, model: URL) throws -> [CGImage] {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        try checkResources()
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let photo = thumbnail(source, edge: 640, orientation: true) else { return [] }
        let w = photo.width, h = photo.height
        let camera = HexelCamera(width: w, height: h, intrinsics: centered(Float(max(w,h))*0.75, width: w, height: h),
                                 cameraToWorld: CaptureGeometry.rowMajor(matrix_identity_float4x4))
        let view = try HexelsMetal.CaptureView(camera: camera, color: rgba(photo))
        let rows = try RelativeDepth(url: model).draft(view)
        let engine = try MetalHexelTrainer(parameters: rows,
            configuration: TrainingConfiguration(maxIntersections: 1_000_000, maxWorkingSetBytes: 160 * 1_048_576))
        return try (-4...4).map { index in
            try checkResources()
            return try autoreleasepool {
                let yaw = Float(index) * 0.008 * Float(w) / Float(max(w, h))
                let pose = try CaptureGeometry.orbitCamera(camera, yaw: yaw, pitch: 0, distance: 1.7, zoom: 1.07)
                let pixels = try RelativeDepth.draftPixels(from: view, camera: pose,
                    depth: engine.renderMedianDepth(camera: pose))
                return try BenchmarkImages.image(pixels, width: w, height: h)
            }
        }
    }

    private static func finish(views: [View], sparse: ColmapSparseModel?, root: URL, staging: URL,
                               maxSeeds: Int, poseSource: String, inputViews: Int, background: SIMD3<Float>,
                               registration: PreparationJob.Alignment? = nil, calibration: [String: Any]? = nil,
                               progress: @Sendable (String) -> Void = { _ in }) throws -> URL {
        let training = views.indices.filter { views[$0].split == "train" }
        guard let first = training.first, training.count >= 4 else { throw HexelsError.invalid("At least four calibrated training views are required") }
        let cameras = training.map { views[$0].camera }
        func position(_ camera: HexelCamera) -> SIMD3<Float> {
            SIMD3(camera.cameraToWorld[3], camera.cameraToWorld[7], camera.cameraToWorld[11])
        }
        let origin = position(views[first].camera)
        let span = cameras.map { simd_distance(position($0), origin) }.max() ?? 0
        guard span.isFinite, span >= 0.05 else { throw HexelsError.invalid("The calibrated cameras have insufficient translation for stereo") }
        let cap = min(maxSeeds, max(50_000, min(150_000, training.count * 700)))
        // SfM uses an arbitrary unit baseline. Infer the stereo depth interval in
        // that same gauge from the triangulated camera-z samples.
        var axial: [Float] = []
        let sampleCameras = DevicePolicy.selectTrainingIndices(Array(cameras.indices), limit: 4)
        for index in sampleCameras {
            guard let sparse else { break }
            let camera = cameras[index], pose = camera.cameraToWorld
            let forward = SIMD3(pose[2], pose[6], pose[10]), center = position(camera)
            for point in sparse.points.prefix(10_000) {
                let depth = simd_dot(point.position - center, forward)
                if (0.05...85).contains(depth) { axial.append(depth) }
            }
        }
        axial.sort()
        let minimumDepth = axial.isEmpty ? max(0.08, min(1, span / 40)) : max(0.05, axial[axial.count / 10] * 0.65)
        let maximumDepth = axial.isEmpty ? min(90, max(8, span * 5)) : min(100, max(minimumDepth * 1.5, axial[axial.count * 9 / 10] * 1.4))
        let options = CaptureStereoOptions(proxyLongEdge: 384, maxDisparities: 96,
                                           minimumDepth: minimumDepth, maximumDepth: maximumDepth)
        // Baselines suitable for a nearby subject can leave a distant
        // background with almost no disparity. Give that range its own pairs
        // only if the recovered tracks actually support it.
        var farOptions: CaptureStereoOptions?
        if cap > 50_000, !axial.isEmpty {
            let far = min(100, axial[axial.count * 99 / 100] * 1.5)
            if far > 1.5 * maximumDepth {
                farOptions = CaptureStereoOptions(proxyLongEdge: 384, maxDisparities: 96,
                                                  minimumDepth: maximumDepth * 0.75, maximumDepth: far)
            }
        }
        let pairBudget = min(cap > 50_000 ? 96 : 48, training.count)
        let distant = try farOptions.map {
            try CaptureStereo.pairs(cameras: cameras, maxPairs: pairBudget / 3, options: $0)
        } ?? []
        let pairs = distant + (try CaptureStereo.pairs(cameras: cameras, maxPairs: pairBudget - distant.count, options: options))
        let resolution = 420 * sqrt(max(1, Float(cap) / 50_000))
        var seeds = try CaptureSeedAccumulator(voxelSize: min(0.15, max(0.002, span / resolution)), maxCells: cap)
        // Retain well-localized color tracks even when stereo succeeds. Leave
        // at least two thirds of the table for measured surface orientations.
        let priors = try sparse?.cameraFacingPriors(maxSamples: max(1, cap / 3)) ?? []
        try seeds.add(priors)
        let priorCells = seeds.cellCount
        // Keep all measured stereo points. Fill only unused capacity after
        // the last pair, with equal opportunity across the camera sequence.
        let modelURL = RelativeDepth.bundledURL
        var depthModel = maxSeeds > 50_000 ? modelURL.flatMap { try? RelativeDepth(url: $0) } : nil
        var depthStatus = maxSeeds <= 50_000 ? "disabled" : modelURL == nil ? "missing" :
            depthModel == nil ? "load_failed" : "loaded"
        var candidates: [CaptureSample] = []
        var supportedPairs = 0
        var measured = 0, peakStereoBytes = 0
        func decode(_ view: View) throws -> HexelsMetal.CaptureView {
            guard let source = CGImageSourceCreateWithURL(staging.appendingPathComponent(view.path) as CFURL, nil),
                  let image = thumbnail(source, edge: 768, orientation: false) else { throw HexelsError.invalid("Cannot decode a stereo input") }
            return try HexelsMetal.CaptureView(camera: view.camera.resized(width: image.width, height: image.height), color: rgba(image))
        }
        for (index, pair) in pairs.enumerated() {
            try checkResources()
            progress("Building depth · \(index + 1) of \(pairs.count) pairs")
            try autoreleasepool {
                let left = try decode(views[training[pair.first]])
                let right = try decode(views[training[pair.second]])
                let quota = (cap - priorCells) / pairs.count
                // Reserve at least 3/4 of a share for every later pair. A
                // disjoint early sweep must not exhaust the voxel table.
                let reserved = (pairs.count - index - 1) * quota * 3 / 4
                let budget = min(6_000, max(256, quota + quota / 4))
                let sampleBudget = min(budget, max(1, cap - seeds.cellCount - reserved))
                let range = index < distant.count ? (farOptions ?? options) : options
                let result = try CaptureStereo.measure(first: left, second: right, maxSamples: sampleBudget, options: range)
                if !result.samples.isEmpty {
                    try seeds.add(result.samples); measured += 1
                    if let model = depthModel {
                        do {
                            let extra = try model.supplement(result.samples, first: left, second: right, limit: 256)
                            depthStatus = "ran"
                            candidates.append(contentsOf: extra)
                            if !extra.isEmpty { supportedPairs += 1 }
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            // Keep stereo available if the accelerator cannot admit another inference.
                            depthStatus = "inference_failed"
                            depthModel = nil
                        }
                    }
                    peakStereoBytes = max(peakStereoBytes, result.estimatedScratchBytes)
                }
            }
        }
        guard seeds.cellCount >= 64 else { throw HexelsError.invalid("Stereo could not establish enough consistent geometry. Use sharper, overlapping views with lateral motion.") }
        depthModel = nil
        let stereoCells = seeds.cellCount
        let extraCount = min(candidates.count, cap - stereoCells, cap / 10)
        if extraCount > 0 {
            try seeds.add((0..<extraCount).map { candidates[$0 * candidates.count / extraCount] }, fillingGapsOnly: true)
        }
        let center = cameras.reduce(SIMD3<Float>.zero) { $0 + position($1) } / Float(cameras.count)
        let parameters = try seeds.parameters(wideSceneCenter: distant.isEmpty ? nil : center)
        var provenance: [String: Any] = ["pose_source": poseSource, "stereo_pairs_with_samples": measured,
            "input_views": inputViews, "prepared_views": views.count,
            "relative_depth_status": depthStatus, "relative_depth_pairs": supportedPairs,
            "relative_depth_cells": seeds.cellCount - stereoCells,
            "stereo_pairs_attempted": pairs.count, "peak_stereo_scratch_bytes": peakStereoBytes,
            "stereo_depth_range": [minimumDepth, maximumDepth],
            "stereo_proxy_long_edge": options.proxyLongEdge, "sparse_supplement": !priors.isEmpty,
            "sparse_camera_facing_priors": priors.count, "sparse_prior_cells": priorCells,
            "training_order": "shuffled_epochs_v1",
            "seed_cells": seeds.cellCount, "source_images_uploaded": false]
        if let farOptions {
            provenance["distant_stereo_pairs"] = distant.count
            provenance["distant_depth_range"] = [farOptions.minimumDepth, farOptions.maximumDepth]
        }
        if let calibration { provenance["calibration"] = calibration }
        if let registration {
            provenance["sfm"] = ["version": "0.1.0", "points": registration.points,
                                  "observations": registration.observations,
                                  "mean_reprojection_error_px": registration.meanReprojectionError,
                                  "mean_track_length": registration.meanTrackLength,
                                  "elapsed_seconds": registration.elapsedSeconds]
        }
        return try publish(views: views, root: root, staging: staging, parameters: parameters,
            background: background, provenance: provenance, sampled: sparse != nil && training.count >= 128)
    }

    private static func publish(views: [View], root: URL, staging: URL, parameters: [Float],
                                background: SIMD3<Float>, provenance: [String: Any],
                                sampled: Bool = false) throws -> URL {
        let training = views.indices.filter { views[$0].split == "train" }
        try parameters.withUnsafeBytes { try Data($0).write(to: staging.appendingPathComponent("parameters.f32"), options: .atomic) }
        let order = try CaptureGeometry.trainingOrder(training).map(\.littleEndian)
        try order.withUnsafeBytes { try Data($0).write(to: staging.appendingPathComponent("view_order.u32"), options: .atomic) }
        let frames: [[String: Any]] = views.map { view in
            ["name": view.name, "image": view.path, "split": view.split,
             "width": view.camera.width, "height": view.camera.height, "intrinsics": view.camera.intrinsics,
             "camera_to_world": view.camera.cameraToWorld]
        }
        var manifest: [String: Any] = ["schema_version": 1, "variant": "v1", "parameter_layout": "hexels_v1_log_wxyz_20",
            "primitive_count": parameters.count / 20, "parameters_file": "parameters.f32", "view_order_file": "view_order.u32",
            "gradient_stride": sampled ? 2 : 1,
            "background": [background.x, background.y, background.z], "frames": frames,
            "provenance": provenance]
        manifest["render_visibility"] = "published_v1"
        manifest["photometric_loss"] = "published_v1"
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
            .write(to: staging.appendingPathComponent("manifest.json"), options: .atomic)
        try checkResources()
        let final = root.appendingPathComponent("scene", isDirectory: true)
        try FileManager.default.moveItem(at: staging, to: final)
        return final
    }

    private static func thumbnail(_ source: CGImageSource, edge: Int, orientation: Bool) -> CGImage? {
        CGImageSourceCreateThumbnailAtIndex(source, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: edge, kCGImageSourceCreateThumbnailWithTransform: orientation] as CFDictionary)
    }

    private static func rgba(_ image: CGImage, width: Int? = nil, height: Int? = nil) throws -> CaptureColorImage {
        let width = width ?? image.width, height = height ?? image.height
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = bytes.withUnsafeMutableBytes { raw -> Bool in
            guard let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8,
                      bytesPerRow: width * 4, space: space,
                      bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            context.interpolationQuality = .medium
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw HexelsError.invalid("Cannot decode RGB pixels") }
        return try CaptureColorImage(width: width, height: height, rgba: bytes)
    }

    private static func centered(_ focal: Float, width: Int, height: Int) -> [Float] {
        [focal, focal, Float(width - 1) / 2, Float(height - 1) / 2]
    }
}
