import CryptoKit
import Foundation
import HexelsMetal
import ImageIO
import os

extension MemoryLibrary {
    /// The caller owns the temporary file until the file picker closes.
    func exportArchive(_ id: String, progress: @Sendable (Double) -> Void = { _ in }) throws -> URL {
        try Task.checkCancellation()
        guard !id.hasSuffix("/.staging"), !id.hasSuffix("/.incomplete") else {
            throw HexelsError.invalid("Finish preparing this memory before backing it up.")
        }
        let root = try Self.resolve(id, storage: storage)
        return try MemoryArchive.write(root: root, item: read(id), progress: progress)
    }

    func restoreArchive(from url: URL, progress: @Sendable (Double) -> Void = { _ in }) throws -> MemoryItem {
        try Task.checkCancellation()
        guard url.isFileURL else { throw MemoryArchive.invalid }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let files = FileManager.default
        try files.createDirectory(at: storage, withIntermediateDirectories: true)
        guard try Self.info(storage)?.fileResourceType == .directory else { throw MemoryArchive.invalid }
        // Keep future studio reports with the user's private memory as well.
        let captures = storage.appendingPathComponent("Captures", isDirectory: true)
        try files.createDirectory(at: captures, withIntermediateDirectories: true)
        guard try Self.info(captures)?.fileResourceType == .directory else { throw MemoryArchive.invalid }
        let id = UUID().uuidString
        let destination = captures.appendingPathComponent(id, isDirectory: true)
        // Same-volume temporary storage keeps partial imports out of the library.
        var staging = try files.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                    appropriateFor: storage, create: true)
        defer { try? files.removeItem(at: staging) }
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try staging.setResourceValues(values)
        let scene = staging.appendingPathComponent("scene", isDirectory: true)
        try files.createDirectory(at: scene, withIntermediateDirectories: false)
        do { try MemoryArchive.unpack(url, into: scene, progress: progress) }
        catch is DecodingError { throw MemoryArchive.invalid }
        try Task.checkCancellation()
        try files.moveItem(at: staging, to: destination)
        do {
            let item = try read("Captures/\(id)/scene")
            progress(1)
            return item
        } catch {
            try? files.removeItem(at: destination)
            throw error
        }
    }
}

/// Version 1: magic, UInt32 LE header size, JSON header, original manifest and
/// payloads in manifest order, then SHA-256 of all preceding bytes. No compression,
/// encryption, archive-supplied directory entries, or historical sessions.
enum MemoryArchive {
    private static let magic = Data("HEXMEM01".utf8)
    private static let maximumSize = 8 * 1_073_741_824
    private static let headerLimit = 128 * 1024
    private static let manifestLimit = 4 * 1_048_576
    private static let pending = OSAllocatedUnfairLock(initialState: Set<URL>())
    fileprivate static var invalid: HexelsError { .invalid("This memory is incomplete, damaged or uses an unsupported format.") }

    private struct Header: Codable {
        let metadata: MemoryLibrary.Metadata
        let settings: SceneSettings?
        let opening: Data?
        let capture: Bool
        let checkpoint: Bool
        let sizes: [Int]
    }

    /// Paths are restricted to the scene layout written by capture, preparation
    /// and the bundle tool. A manifest cannot name reports, other jobs or sessions.
    private struct Manifest: Decodable {
        struct Frame: Decodable {
            let image: String
            let depth_file, confidence_file: String?
            let depth_width, depth_height: Int?
        }
        let parameters_file, view_order_file: String
        let primitive_count: Int
        let frames: [Frame]
        let captured_surface_file: String?

        func assets(capture: Bool, checkpoint: Bool) throws -> [(path: String, limit: Int)] {
            guard parameters_file == "parameters.f32", view_order_file == "view_order.u32",
                  (1...150_000).contains(primitive_count), (1...DevicePolicy.maximumFrames).contains(frames.count) else {
                throw invalid
            }
            var result = [("manifest.json", manifestLimit), (parameters_file, primitive_count * 80), (view_order_file, 4_000_000)]
            func append(_ path: String, folders: [String], extensions: [String], limit: Int) throws {
                let parts = path.components(separatedBy: "/")
                guard parts.count == 2, folders.contains(parts[0]), !parts[1].hasPrefix("."),
                      parts[1].utf8.count <= 255, !parts[1].contains("\\"),
                      parts[1].rangeOfCharacter(from: .controlCharacters) == nil,
                      extensions.contains((parts[1] as NSString).pathExtension.lowercased()) else { throw invalid }
                result.append((path, limit))
            }
            for frame in frames {
                try append(frame.image, folders: ["images", "reserved", "heldout"], extensions: ["png", "jpg", "jpeg", "heic"],
                           limit: 128 * 1_048_576)
                if let depth = frame.depth_file {
                    guard let w = frame.depth_width, let h = frame.depth_height,
                          (1...2048).contains(w), (1...2048).contains(h) else { throw invalid }
                    try append(depth, folders: ["depth"], extensions: ["f32"], limit: w * h * 4)
                    if let confidence = frame.confidence_file {
                        try append(confidence, folders: ["depth"], extensions: ["u8"], limit: w * h)
                    }
                } else if frame.confidence_file != nil { throw invalid }
            }
            if let surface = captured_surface_file {
                guard surface == "captured_surface.obj" else { throw invalid }
                result.append((surface, 40 * 1_048_576))
            }
            if capture { result.append(("capture_summary.json", 1_048_576)) }
            if checkpoint { result.append(("checkpoint.hexstate", primitive_count * 264 + 65_540)) }
            guard Set(result.map { $0.0.lowercased() }).count == result.count else { throw invalid }
            return result
        }
    }

    // Initialize once, even if two windows open. Only this directory belongs
    // to the exporter. A picker may point at a file elsewhere in tmp.
    static let exportDirectory: URL = {
        let folder = URL.temporaryDirectory.appendingPathComponent("HexelMemoryExports", isDirectory: true)
        #if os(iOS)
        removeAbandonedExports(in: folder)
        #endif
        return folder
    }()

    static func removeAbandonedExports(in folder: URL) {
        let files = FileManager.default
        guard (try? MemoryLibrary.info(folder))?.fileResourceType == .directory,
              let urls = try? files.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.fileResourceTypeKey]) else { return }
        for url in urls where url.pathExtension == "hexmemory" && url.lastPathComponent.hasPrefix("Hexel-") {
            guard (try? MemoryLibrary.info(url))?.fileResourceType == .regular,
                  !pending.withLock({ $0.contains(url) }) else { continue }
            try? files.removeItem(at: url)
        }
    }

    static func discard(_ url: URL) {
        guard pending.withLock({ $0.remove(url) }) != nil,
              (try? MemoryLibrary.info(url))?.fileResourceType == .regular else { return }
        try? FileManager.default.removeItem(at: url)
    }

    private static func admit(_ bytes: Int, in folder: URL) throws {
        guard (1...maximumSize).contains(bytes) else { throw HexelsError.resourceLimit("Backups are limited to 8 GiB.") }
        let free = try folder.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        guard let free, free >= bytes + 256 * 1_048_576 else {
            throw HexelsError.resourceLimit("Free enough storage for this backup plus 256 MiB of working space.")
        }
    }

    private static func check(_ header: Header, manifest: Manifest) throws -> [String] {
        _ = try MemoryLibrary.validatedTitle(header.metadata.title ?? "")
        if let opening = header.opening {
            guard opening.count <= 2048, try JSONSerialization.jsonObject(with: opening) is [String: Any] else { throw invalid }
        }
        if let s = header.settings {
            guard (1...4096).contains(s.imageLongEdge), (1...DevicePolicy.maximumFrames).contains(s.trainingViewLimit),
                  (1...100_000).contains(s.additionalSteps), (0...Int(UInt32.max)).contains(s.memoryGoal ?? 0),
                  (0...Int(UInt32.max)).contains(s.refinementStart ?? 0) else {
                throw invalid
            }
        }
        let assets = try manifest.assets(capture: header.capture, checkpoint: header.checkpoint)
        guard header.sizes.count == assets.count else { throw invalid }
        for (size, asset) in zip(header.sizes, assets) {
            guard size > 0, size <= asset.limit, !asset.path.hasPrefix("depth/") || size == asset.limit else { throw invalid }
        }
        return assets.map(\.path)
    }

    fileprivate static func write(root: URL, item: MemoryItem, progress: (Double) -> Void) throws -> URL {
        let sessionURL = root.appendingPathComponent("active_session.json")
        let session = try MemoryLibrary.info(sessionURL).map { _ in
            try JSONDecoder().decode(LocalSession.self, from: MemoryLibrary.boundedData(sessionURL, limit: 65_536))
        }
        let active = try MemoryLibrary.session(session?.directory ?? ".", in: root)
        let openingURL = active.appendingPathComponent(".opening.json")
        let opening = try MemoryLibrary.info(openingURL).map { _ in
            try MemoryLibrary.boundedData(openingURL, limit: 2048)
        }
        let hasState = try MemoryLibrary.info(active.appendingPathComponent("checkpoint.hexstate")) != nil
        let raw = try MemoryLibrary.boundedData(root.appendingPathComponent("manifest.json"), limit: manifestLimit)
        let manifest = try JSONDecoder().decode(Manifest.self, from: raw)
        let inputs = try manifest.assets(capture: item.isCapture, checkpoint: hasState).map { asset in
            try Task.checkCancellation()
            return try MemoryLibrary.asset(asset.path, in: asset.path == "checkpoint.hexstate" ? active : root)
        }
        let header = Header(metadata: .init(title: item.title, isFavorite: item.isFavorite), settings: session?.settings,
                            opening: opening, capture: item.isCapture, checkpoint: hasState, sizes: inputs.map(\.size))
        _ = try check(header, manifest: manifest)
        let metadata = try JSONEncoder().encode(header)
        guard metadata.count <= headerLimit else { throw invalid }
        var prefix = magic
        withUnsafeBytes(of: UInt32(metadata.count).littleEndian) { prefix.append(contentsOf: $0) }
        prefix.append(metadata)
        let total = prefix.count + header.sizes.reduce(0, +) + 32
        try admit(total, in: .temporaryDirectory)
        progress(0)
        try validate(root, active: active, header: header, manifest: manifest) { progress(0.4 * $0) }
        // A library title is user-entered text. It must remain one short path component.
        let stem = item.title.unicodeScalars.prefix(40).map { scalar -> String in
            CharacterSet.alphanumerics.contains(scalar) || scalar == " " ? String(scalar) : "-"
        }.joined().trimmingCharacters(in: .whitespaces)
        let filename = "Hexel-\(stem)-\(UUID().uuidString.prefix(8)).hexmemory"
        try FileManager.default.createDirectory(at: exportDirectory, withIntermediateDirectories: true)
        guard try MemoryLibrary.info(exportDirectory)?.fileResourceType == .directory else { throw invalid }
        let url = exportDirectory.appendingPathComponent(filename)
        try Data().write(to: url, options: .withoutOverwriting)
        _ = pending.withLock { $0.insert(url) }
        do {
            let archive = try FileHandle(forWritingTo: url)
            defer { try? archive.close() }
            var digest = SHA256()
            try archive.write(contentsOf: prefix)
            digest.update(data: prefix)
            var completed = prefix.count
            for (i, file) in inputs.enumerated() {
                let input = try FileHandle(forReadingFrom: file.url)
                defer { try? input.close() }
                try transfer(file.size, from: input, to: archive, digest: &digest)
                completed += file.size
                if i.isMultiple(of: max(1, inputs.count / 100)) {
                    progress(0.4 + 0.6 * Double(completed) / Double(total))
                }
            }
            try Task.checkCancellation()
            try archive.write(contentsOf: Data(digest.finalize()))
            try archive.synchronize()
            progress(1)
            return url
        } catch {
            discard(url)
            throw error
        }
    }

    fileprivate static func unpack(_ url: URL, into root: URL, progress: (Double) -> Void) throws {
        guard let info = try MemoryLibrary.info(url), info.fileResourceType == .regular,
              let total = info.fileSize else { throw invalid }
        try admit(total, in: root)
        let archive = try FileHandle(forReadingFrom: url)
        defer { try? archive.close() }
        var digest = SHA256()
        let prefix = try read(12, from: archive)
        guard prefix.prefix(8) == magic else { throw invalid }
        let count = prefix.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self))) }
        guard (1...headerLimit).contains(count) else { throw invalid }
        let data = try read(count, from: archive)
        let header = try JSONDecoder().decode(Header.self, from: data)
        guard let first = header.sizes.first, (1...manifestLimit).contains(first),
              header.sizes.allSatisfy({ (1...maximumSize).contains($0) }),
              12 + count + header.sizes.reduce(0, +) + 32 == total else { throw invalid }
        let raw = try read(first, from: archive)
        let manifest = try JSONDecoder().decode(Manifest.self, from: raw)
        let paths = try check(header, manifest: manifest)
        for block in [prefix, data, raw] { digest.update(data: block) }
        try raw.write(to: root.appendingPathComponent("manifest.json"), options: .withoutOverwriting)
        var completed = 12 + count + first
        for i in paths.indices.dropFirst() {
            try Task.checkCancellation()
            let file = root.appendingPathComponent(paths[i])
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: file, options: .withoutOverwriting)
            let output = try FileHandle(forWritingTo: file)
            defer { try? output.close() }
            try transfer(header.sizes[i], from: archive, to: output, digest: &digest)
            completed += header.sizes[i]
            if i.isMultiple(of: max(1, paths.count / 100)) {
                progress(0.6 * Double(completed) / Double(total))
            }
        }
        guard try read(32, from: archive) == Data(digest.finalize()), try archive.read(upToCount: 1)?.isEmpty != false else {
            throw invalid
        }
        try validate(root, active: root, header: header, manifest: manifest) { progress(0.6 + 0.4 * $0) }
        try JSONEncoder().encode(header.metadata).write(to: root.appendingPathComponent(MemoryLibrary.metadataName))
        try header.opening?.write(to: root.appendingPathComponent(".opening.json"))
        if let settings = header.settings {
            try JSONEncoder().encode(LocalSession(settings: settings, directory: "."))
                .write(to: root.appendingPathComponent("active_session.json"))
        }
    }

    private static func read(_ n: Int, from file: FileHandle) throws -> Data {
        var bytes = Data()
        while bytes.count < n {
            try Task.checkCancellation()
            guard let next = try file.read(upToCount: n - bytes.count), !next.isEmpty else { throw invalid }
            if bytes.isEmpty { bytes = next } else { bytes.append(next) }
        }
        return bytes
    }

    private static func transfer(_ count: Int, from input: FileHandle, to output: FileHandle,
                                 digest: inout SHA256) throws {
        var left = count
        while left > 0 {
            try Task.checkCancellation()
            try autoreleasepool {
                let chunk = try read(min(left, 1_048_576), from: input)
                digest.update(data: chunk)
                try output.write(contentsOf: chunk)
                left -= chunk.count
            }
        }
    }

    private static func validate(_ root: URL, active: URL, header: Header, manifest: Manifest,
                                 progress: (Double) -> Void) throws {
        let scene = try SceneBundle(url: root, maximumPrimitives: 150_000)
        for (i, frame) in scene.frames.enumerated() {
            try Task.checkCancellation()
            if i.isMultiple(of: max(1, scene.frames.count / 100)) {
                progress(0.5 + 0.45 * Double(i) / Double(scene.frames.count))
            }
            try autoreleasepool {
                let url = root.appendingPathComponent(frame.image)
                guard frame.width <= 4096, frame.height <= 4096, frame.width * frame.height <= 4096 * 3072,
                      let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                      let type = CGImageSourceGetType(source) as String?,
                      ["public.png", "public.jpeg", "public.heic", "public.heif"].contains(type),
                      let values = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                      values[kCGImagePropertyPixelWidth] as? Int == frame.width,
                      values[kCGImagePropertyPixelHeight] as? Int == frame.height,
                      CGImageSourceCreateThumbnailAtIndex(source, 0, [
                        kCGImageSourceCreateThumbnailFromImageAlways: true,
                        kCGImageSourceThumbnailMaxPixelSize: 64
                      ] as CFDictionary) != nil else { throw invalid }
            }
        }
        if let surface = manifest.captured_surface_file {
            _ = try SurfaceExport.readCapturedOBJ(from: root.appendingPathComponent(surface))
        }
        if header.capture {
            let summary = try MemoryLibrary.boundedData(root.appendingPathComponent("capture_summary.json"), limit: 1_048_576)
            guard try JSONSerialization.jsonObject(with: summary) is [String: Any] else { throw invalid }
        }
        if header.checkpoint {
            try validateCheckpoint(active.appendingPathComponent("checkpoint.hexstate"), scene: scene, settings: header.settings)
        }
    }

    /// Match TrainingWorker's selected cameras and pixel grid without allocating a GPU trainer.
    private static func validateCheckpoint(_ url: URL, scene: SceneBundle, settings: SceneSettings?) throws {
        struct State: Decodable {
            let schemaVersion, parameterCount, step: Int
            let context: String
            let learningRates: [Float]
            let visibility: HexelVisibility?
            let photometricLoss: HexelPhotometricLoss?
            let exposureGains: [Int: Float]?
            let displayGainTicks: [UInt16]?
            let lockedExposure: Bool?
        }
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        let n = try read(4, from: file).withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self))) }
        guard (1...65_536).contains(n) else { throw invalid }
        let state = try JSONDecoder().decode(State.self, from: read(n, from: file))
        let bytesPerCell = state.schemaVersion == 2 ? 264 : 240
        guard (1...2).contains(state.schemaVersion), state.parameterCount == scene.initialParameters.count,
              (0..<(Int(UInt32.max) - 1)).contains(state.step),
              state.visibility ?? .conservative == scene.visibility,
              state.photometricLoss ?? .meanSquaredError == scene.photometricLoss,
              state.learningRates == TrainingConfiguration.rates(recipe: scene.recipeHint, loss: scene.photometricLoss),
              (state.displayGainTicks ?? []).count <= min(2048, scene.frames.count),
              (state.displayGainTicks ?? []).allSatisfy({ $0 == 0 || (2500...40000).contains($0) }),
              (state.exposureGains ?? [:]).allSatisfy({ scene.frames.indices.contains($0.key) && (0.76...1.3).contains($0.value) }),
              try MemoryLibrary.info(url)?.fileSize == 4 + n + state.parameterCount / 20 * bytesPerCell else { throw invalid }
        let training = scene.frames.indices.filter { scene.frames[$0].split == "train" }
        let selected = DevicePolicy.selectTrainingIndices(training, limit: settings?.trainingViewLimit ?? training.count)
        let dimensions = scene.frames.map { frame in
            let size = DevicePolicy.resizedDimensions(width: frame.width, height: frame.height,
                                                      longEdge: settings?.imageLongEdge ?? 4096)
            return [size.width, size.height]
        }
        let data = try JSONSerialization.data(withJSONObject: ["training": selected, "dimensions": dimensions], options: .sortedKeys)
        let selection = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let original = selected == training && zip(scene.frames, dimensions).allSatisfy { [$0.width, $0.height] == $1 }
        guard state.context == "edge2:\(scene.fingerprint):\(selection)" || (original && state.context == scene.fingerprint)
        else { throw HexelsError.invalid("The active checkpoint doesn't match this memory's photos or settings.") }
        // Validate parameter rows and optimizer moments in bounded, row-aligned blocks.
        for part in 0..<3 {
            var remaining = state.parameterCount / 20
            while remaining > 0 {
                try Task.checkCancellation()
                let rows = min(remaining, 4096)
                let bytes = try read(rows * 80, from: file)
                try bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    var norm: Float = 0
                    for i in 0..<(rows * 20) {
                        let f = raw.loadUnaligned(fromByteOffset: i * 4, as: Float.self)
                        guard f.isFinite, part != 2 || f >= 0 else { throw invalid }
                        if part == 0 {
                            switch i % 20 {
                            case 3, 4, 19: guard abs(f) < 40 else { throw invalid }
                            case 5: norm = f * f
                            case 6, 7: norm += f * f
                            case 8: norm += f * f; guard norm.isFinite, norm > 1e-16 else { throw invalid }
                            default: break
                            }
                        }
                    }
                }
                remaining -= rows
            }
        }
        if state.schemaVersion == 2 {
            var remaining = state.parameterCount / 20
            while remaining > 0 {
                try Task.checkCancellation()
                let rows = min(remaining, 4096)
                let bytes = try read(rows * 24, from: file)
                try bytes.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    for offset in stride(from: 0, to: raw.count, by: 2) {
                        let f = raw.loadUnaligned(fromByteOffset: offset, as: Float16.self)
                        guard f.isFinite, abs(f) <= 32 else { throw invalid }
                    }
                }
                remaining -= rows
            }
        }
    }
}
