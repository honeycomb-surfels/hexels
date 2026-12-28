import CoreGraphics
import Darwin
import Foundation
import ImageIO

struct MemoryItem: Identifiable, Hashable, Sendable {
    /// The relative path already used by lastLocalScene. Container paths change on device.
    let id: String
    let title: String
    let isFavorite: Bool
    let createdAt: Date
    let modifiedAt: Date
    let imageCount: Int
    let step: Int
    let isCapture: Bool
    var memoryGoal: Int?
    var isPreparing: Bool { id.hasSuffix("/.staging") }
    var isIncomplete: Bool { id.hasSuffix("/.incomplete") }
}

/// Once the picker has closed, a build must depend only on its private copies.
/// Camera poses have their own commit point so a depth retry can reuse them.
struct PreparationJob: Codable, Sendable {
    struct Frame: Codable, Sendable {
        let file, name: String
        let width, height: UInt32
        let intrinsics: [Float]
    }
    struct Alignment: Codable, Sendable {
        let registeredImages: UInt32
        let points, observations: UInt64
        let meanReprojectionError, meanTrackLength, elapsedSeconds: Double
        let fast: Bool
        var retryFocalRatio: Float?
    }
    var frames: [Frame] = []
    var missing = 0
    var supplied = 0
    var video = false
    var alignment: Alignment?

    func save(in staging: URL) throws {
        let url = staging.deletingLastPathComponent().appendingPathComponent("preparation.json")
        try JSONEncoder().encode(self).write(to: url, options: .atomic)
    }
}

/// Discover existing private scenes without loading model tensors or hashing every photo.
/// The manifest and active checkpoint remain the source of truth across upgrades.
actor MemoryLibrary {
    let storage: URL
    private let covers = NSCache<NSString, CGImage>()
    static let metadataName = ".hexel-memory.json"
    private static let detailLimit = 65_536

    init(storage: URL = URL.applicationSupportDirectory.appendingPathComponent("HexelsEdge", isDirectory: true)) {
        self.storage = storage
        covers.countLimit = 24
        covers.totalCostLimit = 12 * 1_048_576
    }

    struct Metadata: Codable {
        var title: String?
        var isFavorite = false
    }

    private struct Manifest: Decodable {
        struct Frame: Decodable { let image, split: String }
        let schemaVersion, primitiveCount: Int
        let variant, parameterLayout, parametersFile, viewOrderFile: String
        let frames: [Frame]
    }

    private enum Failure: LocalizedError {
        case unavailable, invalidTitle, missingPhoto, unrecoverable

        var errorDescription: String? {
            switch self {
            case .unavailable: "This memory is missing or incomplete."
            case .invalidTitle: "Enter a name with 1 to 80 characters on a single line."
            case .missingPhoto: "A cover photo isn't available for this memory."
            case .unrecoverable: "This scan needs at least eight complete photos to recover."
            }
        }
    }

    func list() throws -> [MemoryItem] {
        guard try Self.info(storage)?.fileResourceType == .directory else { return [] }
        var items = [MemoryItem]()
        for captures in [false, true] {
            let parent = captures ? storage.appendingPathComponent("Captures", isDirectory: true) : storage
            guard try Self.info(parent)?.fileResourceType == .directory else { continue }
            for name in try FileManager.default.contentsOfDirectory(atPath: parent.path) where Self.isUUID(name) {
                try Task.checkCancellation()
                let id = captures ? "Captures/\(name)/scene" : name
                if let item = autoreleasepool(invoking: { try? read(id) }) {
                    items.append(item)
                } else if captures, let job = try? read("Captures/\(name)/.staging") {
                    items.append(job)
                } else if captures, let project = try? incompleteProject(name) {
                    let date = try Self.info(project.root)?.creationDate ?? .distantPast
                    let capture = project.format != nil
                    let count = (try? Self.recordedFrames(project).count) ?? 0
                    items.append(MemoryItem(id: "Captures/\(name)/.incomplete",
                        title: capture ? "Interrupted scan" : "Incomplete import", isFavorite: false,
                        createdAt: date, modifiedAt: date, imageCount: count, step: 0, isCapture: capture))
                }
            }
        }
        return items.sorted { $0.modifiedAt == $1.modifiedAt ? $0.id < $1.id : $0.modifiedAt > $1.modifiedAt }
    }

    func rename(_ id: String, to title: String) throws -> MemoryItem {
        let name = try Self.validatedTitle(title)
        return try edit(id) { $0.title = name }
    }

    func setFavorite(_ id: String, _ favorite: Bool) throws -> MemoryItem {
        try edit(id) { $0.isFavorite = favorite }
    }

    static func validatedTitle(_ title: String) throws -> String {
        let name = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (1...80).contains(name.count), name.utf8.count <= 2048,
              name.rangeOfCharacter(from: .controlCharacters.union(.newlines)) == nil else {
            throw Failure.invalidTitle
        }
        return name
    }

    /// Keep user edits out of the manifest, whose bytes determine checkpoint compatibility.
    private func edit(_ id: String, change: (inout Metadata) -> Void) throws -> MemoryItem {
        let root = try Self.resolve(id, storage: storage)
        let url = root.appendingPathComponent(Self.metadataName)
        var details = Self.metadata(in: root)
        change(&details)
        try Task.checkCancellation()
        try JSONEncoder().encode(details).write(to: url, options: .atomic)
        return try read(id)
    }

    private static func metadata(in root: URL) -> Metadata {
        let url = root.appendingPathComponent(metadataName)
        guard let data = try? boundedData(url, limit: detailLimit),
              let metadata = try? JSONDecoder().decode(Metadata.self, from: data) else { return Metadata() }
        return metadata
    }

    func read(_ id: String) throws -> MemoryItem {
        let root = try Self.resolve(id, storage: storage)
        let photos = try Self.trainingPhotos(in: root)
        let details = Self.metadata(in: root)
        let capture = try Self.info(root.appendingPathComponent("capture_summary.json"))?.fileResourceType == .regular
        let created = try Self.info(root)?.creationDate ?? .distantPast
        let state = try Self.activeCheckpoint(in: root)
        let modified = try Self.info(state.url)?.contentModificationDate ?? created
        let fallback = created.formatted(.dateTime.month(.abbreviated).day().hour().minute())
        let name = details.title.flatMap { try? Self.validatedTitle($0) }
        return MemoryItem(id: id, title: name ?? fallback, isFavorite: details.isFavorite, createdAt: created,
                          modifiedAt: max(created, modified), imageCount: photos.count,
                          step: (try? Self.step(in: state.url)) ?? 0, isCapture: capture, memoryGoal: state.goal)
    }

    private static func trainingPhotos(in root: URL) throws -> [String] {
        if root.lastPathComponent == ".staging" {
            return try preparation(in: root).frames.map { "images/" + $0.file }
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let data = try boundedData(root.appendingPathComponent("manifest.json"), limit: 16 * 1_048_576)
        let manifest = try decoder.decode(Manifest.self, from: data)
        guard manifest.schemaVersion == 1, manifest.variant == "v1",
              manifest.parameterLayout == "hexels_v1_log_wxyz_20",
              (1...1_000_000).contains(manifest.primitiveCount), (1...2048).contains(manifest.frames.count),
              manifest.frames.allSatisfy({ ($0.split == "train" || $0.split == "test") && validPath($0.image) }),
              try asset(manifest.parametersFile, in: root).size == manifest.primitiveCount * 80 else {
            throw Failure.unavailable
        }
        let orderSize = try asset(manifest.viewOrderFile, in: root).size
        let photos = manifest.frames.compactMap { $0.split == "train" ? $0.image : nil }
        guard (4...4_000_000).contains(orderSize), orderSize.isMultiple(of: 4),
              let first = photos.first, try asset(first, in: root).size > 0 else { throw Failure.unavailable }
        return photos
    }

    /// Decode at display size only when a card appears. Never fall back to held-out photos.
    func thumbnail(_ id: String) throws -> CGImage {
        try Task.checkCancellation()
        let root = try Self.resolve(id, storage: storage)
        if let cached = covers.object(forKey: id as NSString) { return cached }
        let photos = try Self.trainingPhotos(in: root)
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: 512
        ]
        for index in [photos.count / 2, 0, photos.count - 1] {
            try Task.checkCancellation()
            guard let file = try? Self.asset(photos[index], in: root), file.size <= 128 * 1_048_576,
                  let source = CGImageSourceCreateWithURL(file.url as CFURL, nil),
                  let cover = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { continue }
            covers.setObject(cover, forKey: id as NSString, cost: cover.bytesPerRow * cover.height)
            return cover
        }
        throw Failure.missingPhoto
    }

    /// Count archived runs and the capture's private registration files as well as the scene.
    func storageBytes(_ id: String) throws -> Int64 {
        let project = try projectDirectory(id)
        let keys: Set<URLResourceKey> = [.fileResourceTypeKey, .fileSizeKey]
        guard let files = FileManager.default.enumerator(at: project, includingPropertiesForKeys: Array(keys)) else {
            throw Failure.unavailable
        }
        var total: Int64 = 0
        for case let url as URL in files {
            try Task.checkCancellation()
            let values = try url.resourceValues(forKeys: keys)
            // DirectoryEnumerator never follows links. skipDescendants() here
            // would skip the next real directory after a link on Apple platforms.
            if values.fileResourceType == .regular { total += Int64(values.fileSize ?? 0) }
        }
        return total
    }

    /// Only call after confirmation and closing any active worker for this memory.
    func remove(_ id: String) throws {
        let project = try projectDirectory(id)
        try FileManager.default.removeItem(at: project)
        covers.removeObject(forKey: id as NSString)
    }

    private typealias Incomplete = (root: URL, format: String?)

    /// Recheck ownership at action time. A stale card must never touch a
    /// published scene or a recorder still running in another window.
    private func incompleteProject(_ name: String) throws -> Incomplete {
        guard Self.isUUID(name), try Self.info(storage)?.fileResourceType == .directory else { throw Failure.unavailable }
        let project = try Self.directory(["Captures", name], in: storage)
        guard try Self.info(project.appendingPathComponent("scene")) == nil,
              try Self.info(project.appendingPathComponent(".staging"))?.fileResourceType == .directory else {
            throw Failure.unavailable
        }
        let preparation = try Self.info(project.appendingPathComponent("preparation.json"))
        let marker = project.appendingPathComponent(".recording")
        guard let info = try Self.info(marker) else {
            guard preparation?.fileResourceType == .regular else { throw Failure.unavailable }
            return (project, nil)
        }
        guard preparation == nil, info.fileResourceType == .regular, (info.fileSize ?? Int.max) <= 64 else {
            throw Failure.unavailable
        }
        let handle = try FileHandle(forReadingFrom: marker)
        defer { try? handle.close() }
        // Publication may have moved .staging while we opened the marker.
        guard flock(handle.fileDescriptor, LOCK_EX | LOCK_NB) == 0,
              try Self.info(project.appendingPathComponent("scene")) == nil,
              let data = try handle.read(upToCount: 64),
              let format = ["jpg", "png"].first(where: { data == Data("hexel-scan-1:\($0)".utf8) }) else {
            throw Failure.unavailable
        }
        return (project, format)
    }

    /// The camera atomically renames each completed frame into this sequence.
    /// Never enumerate arbitrary files or include an encoder's pending output.
    private static func recordedFrames(_ project: Incomplete) throws -> [URL] {
        guard let format = project.format else { return [] }
        let images = try directory([".staging", "images"], in: project.root)
        var urls: [URL] = []
        var remaining = 480 * 1_048_576
        for index in 0...256 {
            try Task.checkCancellation()
            let name = String(format: "%05d", index) + "." + format
            let file = images.appendingPathComponent(name)
            guard let values = try info(file) else { break }
            guard index < 256, values.fileResourceType == .regular, let size = values.fileSize,
                  size > 0, size <= min(remaining, 32 * 1_048_576) else { throw Failure.unrecoverable }
            remaining -= size
            urls.append(file)
        }
        return urls
    }

    /// Return only the original RGB files for a separate photo import.
    /// The interrupted recording remains untouched until explicitly deleted.
    func recoveryPhotos(_ id: String) throws -> [URL] {
        let parts = id.components(separatedBy: "/")
        guard parts.count == 3, parts[0] == "Captures", parts[2] == ".incomplete" else { throw Failure.unavailable }
        let project = try incompleteProject(parts[1])
        let urls = try Self.recordedFrames(project)
        guard (8...256).contains(urls.count) else { throw Failure.unrecoverable }
        let jpeg = project.format == "jpg"
        let expected = jpeg ? "public.jpeg" : "public.png"
        // ImageIO can decode a thumbnail and report success even for a
        // truncated stream. Require the recorder's JPEG EOI or PNG IEND.
        let end = jpeg ? Data([0xff, 0xd9]) : Data([0, 0, 0, 0, 73, 69, 78, 68, 0xae, 0x42, 0x60, 0x82])
        for url in urls {
            try Task.checkCancellation()
            try autoreleasepool {
                let file = try FileHandle(forReadingFrom: url)
                defer { try? file.close() }
                let size = try file.seekToEnd()
                guard size > UInt64(end.count) else { throw Failure.unrecoverable }
                try file.seek(toOffset: size - UInt64(end.count))
                guard try file.read(upToCount: end.count) == end,
                      let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                      CGImageSourceGetType(source) as String? == expected,
                      CGImageSourceGetStatus(source) == .statusComplete,
                      let values = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                      let w = values[kCGImagePropertyPixelWidth] as? Int,
                      let h = values[kCGImagePropertyPixelHeight] as? Int,
                      (32...3840).contains(w), (32...3840).contains(h), w * h <= 3840 * 2160,
                      CGImageSourceCreateThumbnailAtIndex(source, 0, [
                        kCGImageSourceCreateThumbnailFromImageAlways: true,
                        kCGImageSourceThumbnailMaxPixelSize: 64
                      ] as CFDictionary) != nil else { throw Failure.unrecoverable }
            }
        }
        return urls
    }

    private func projectDirectory(_ id: String) throws -> URL {
        let parts = id.components(separatedBy: "/")
        if parts.count == 3, parts[0] == "Captures", parts[2] == ".incomplete" {
            let project = try incompleteProject(parts[1])
            guard (try? read("Captures/\(parts[1])/.staging")) == nil else { throw Failure.unavailable }
            return project.root
        }
        let root = try Self.resolve(id, storage: storage)
        return id.hasPrefix("Captures/") ? root.deletingLastPathComponent() : root
    }

    static func preparation(in staging: URL) throws -> PreparationJob {
        let root = staging.deletingLastPathComponent()
        let url = root.appendingPathComponent("preparation.json")
        let job = try JSONDecoder().decode(PreparationJob.self, from: boundedData(url, limit: 2 * 1_048_576))
        guard (8...256).contains(job.frames.count), (0...job.frames.count).contains(job.missing),
              (0...job.frames.count - job.missing).contains(job.supplied) else { throw Failure.unavailable }
        var bytes = 0
        for (index, frame) in job.frames.enumerated() {
            let prefix = String(format: "%06d.", index + 1)
            guard ["jpg", "jpeg", "png", "heic"].contains(where: { prefix + $0 == frame.file }),
                  (32...2048).contains(frame.width), (32...2048).contains(frame.height),
                  frame.intrinsics.count == 4, frame.intrinsics.allSatisfy(\.isFinite),
                  min(frame.intrinsics[0], frame.intrinsics[1]) > 0 else { throw Failure.unavailable }
            let size = try asset("images/" + frame.file, in: staging).size
            guard size > 0, size <= 384 * 1_048_576 - bytes else { throw Failure.unavailable }
            bytes += size
        }
        if job.alignment != nil {
            let sparse = try directory([".colmap", "sparse", "0"], in: root)
            for name in ["images.bin", "cameras.bin", "points3D.bin"] {
                guard try asset(name, in: sparse).size > 0 else { throw Failure.unavailable }
            }
        }
        return job
    }

    /// Check each component before descending. Never canonicalize an untrusted link into its target.
    static func resolve(_ id: String, storage: URL) throws -> URL {
        let parts = id.components(separatedBy: "/")
        guard isUUID(id) || (parts.count == 3 && parts[0] == "Captures" && isUUID(parts[1]) && ["scene", ".staging"].contains(parts[2])),
              try info(storage)?.fileResourceType == .directory else { throw Failure.unavailable }
        let root = try directory(parts, in: storage)
        if root.lastPathComponent == ".staging" {
            guard try info(root.deletingLastPathComponent().appendingPathComponent("scene")) == nil else {
                throw Failure.unavailable
            }
            guard try info(root.deletingLastPathComponent().appendingPathComponent("preparation.json"))?.fileResourceType == .regular else {
                throw Failure.unavailable
            }
        } else if try info(root.appendingPathComponent("manifest.json"))?.fileResourceType != .regular {
            throw Failure.unavailable
        }
        for name in ["active_session.json", metadataName] {
            if let value = try info(root.appendingPathComponent(name)),
               value.fileResourceType != .regular || (value.fileSize ?? 0) > detailLimit { throw Failure.unavailable }
        }
        _ = try session(".", in: root)
        return root
    }

    static func session(_ path: String, in root: URL) throws -> URL {
        let parts = path.components(separatedBy: "/")
        guard path == "." || (parts.count == 2 && parts[0] == ".sessions" && isUUID(parts[1])),
              try info(root)?.fileResourceType == .directory else { throw Failure.unavailable }
        let folder = path == "." ? root : try directory(parts, in: root)
        if let state = try info(folder.appendingPathComponent("checkpoint.hexstate")), state.fileResourceType != .regular {
            throw Failure.unavailable
        }
        return folder
    }

    private static func activeCheckpoint(in root: URL) throws -> (url: URL, goal: Int?) {
        struct Settings: Decodable { let memoryGoal: Int? }
        struct Session: Decodable {
            let directory: String
            let settings: Settings?
        }
        let url = root.appendingPathComponent("active_session.json")
        var folder = root
        var goal: Int?
        if try info(url) != nil {
            let active = try JSONDecoder().decode(Session.self, from: boundedData(url, limit: detailLimit))
            folder = try session(active.directory, in: root)
            goal = active.settings?.memoryGoal
        }
        return (folder.appendingPathComponent("checkpoint.hexstate"), goal)
    }

    /// Read just the length-prefixed checkpoint header. The trainer validates the
    /// full state, optimizer and scene fingerprint when the user opens the memory.
    private static func step(in url: URL) throws -> Int {
        struct Header: Decodable { let schemaVersion, parameterCount, step: Int }
        guard let size = try info(url)?.fileSize else { return 0 }
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        guard let prefix = try file.read(upToCount: 4), prefix.count == 4 else { throw Failure.unavailable }
        let length = prefix.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self))) }
        guard (1...detailLimit).contains(length), let data = try file.read(upToCount: length),
              data.count == length else { throw Failure.unavailable }
        let header = try JSONDecoder().decode(Header.self, from: data)
        let bytesPerCell = header.schemaVersion == 2 ? 264 : 240
        guard (1...2).contains(header.schemaVersion), (1...20_000_000).contains(header.parameterCount),
              header.parameterCount.isMultiple(of: 20), size == 4 + length + header.parameterCount / 20 * bytesPerCell,
              (0..<(Int(UInt32.max) - 1)).contains(header.step) else { throw Failure.unavailable }
        return header.step
    }

    private static func isUUID(_ name: String) -> Bool {
        name.utf8.count == 36 && UUID(uuidString: name)?.uuidString == name.uppercased()
    }

    private static func validPath(_ path: String) -> Bool {
        !path.contains("\0") && path.components(separatedBy: "/").allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }

    private static func directory(_ parts: [String], in parent: URL) throws -> URL {
        var url = parent
        for component in parts {
            url.appendPathComponent(component, isDirectory: true)
            guard try info(url)?.fileResourceType == .directory else { throw Failure.unavailable }
        }
        return url
    }

    static func asset(_ path: String, in root: URL) throws -> (url: URL, size: Int) {
        guard validPath(path) else { throw Failure.unavailable }
        var parts = path.components(separatedBy: "/")
        let name = parts.removeLast()
        let url = try directory(parts, in: root).appendingPathComponent(name, isDirectory: false)
        guard let values = try info(url), values.fileResourceType == .regular,
              let size = values.fileSize else { throw Failure.unavailable }
        return (url, size)
    }

    static func boundedData(_ url: URL, limit: Int) throws -> Data {
        guard let values = try info(url), values.fileResourceType == .regular,
              let size = values.fileSize, size <= limit else { throw Failure.unavailable }
        return try Data(contentsOf: url)
    }

    static func info(_ url: URL) throws -> URLResourceValues? {
        do {
            return try url.resourceValues(forKeys: [.fileResourceTypeKey, .fileSizeKey, .creationDateKey, .contentModificationDateKey])
        } catch CocoaError.fileReadNoSuchFile { return nil }
    }
}
