import CoreGraphics
import Darwin
import Foundation
import ImageIO

/// Standalone macOS checks, built alongside MemoryLibrary.swift with Swift 6.
@main
struct MemoryLibraryChecks {
    static func require(_ condition: Bool, _ message: String) {
        guard condition else { fatalError(message) }
    }

    @MainActor static func rejects(_ action: () async throws -> Void, _ message: String) async {
        do { try await action() } catch { return }
        fatalError(message)
    }

    static func photo(_ url: URL, width: Int, height: Int) throws {
        let type = url.pathExtension == "jpg" ? "public.jpeg" : "public.png"
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
              let image = context.makeImage(),
              let output = CGImageDestinationCreateWithURL(url as CFURL, type as CFString, 1, nil)
        else { throw CocoaError(.fileWriteUnknown) }
        CGImageDestinationAddImage(output, image, nil)
        require(CGImageDestinationFinalize(output), "Failed to create fixture photo")
    }

    static func scene(_ root: URL, image: String = "images/train.png") throws {
        try FileManager.default.createDirectory(at: root.appendingPathComponent("images"), withIntermediateDirectories: true)
        try photo(root.appendingPathComponent("images/train.png"), width: 1024, height: 512)
        try photo(root.appendingPathComponent("images/test.png"), width: 8, height: 16)
        try Data(count: 80).write(to: root.appendingPathComponent("parameters.f32"))
        try Data(count: 4).write(to: root.appendingPathComponent("view_order.u32"))
        let manifest: [String: Any] = [
            "schema_version": 1, "primitive_count": 1, "variant": "v1", "parameter_layout": "hexels_v1_log_wxyz_20",
            "parameters_file": "parameters.f32", "view_order_file": "view_order.u32",
            "frames": [["split": "train", "image": image], ["split": "test", "image": "images/test.png"]]
        ]
        try JSONSerialization.data(withJSONObject: manifest).write(to: root.appendingPathComponent("manifest.json"))
    }

    static func checkpoint(_ root: URL, step: Int) throws {
        let header = try JSONSerialization.data(withJSONObject: ["schemaVersion": 1, "step": step, "parameterCount": 20])
        var data = withUnsafeBytes(of: UInt32(header.count).littleEndian) { Data($0) }
        data.append(header)
        data.append(Data(count: 240))
        try data.write(to: root.appendingPathComponent("checkpoint.hexstate"))
    }

    @MainActor static func interruptedScan(in storage: URL, library: MemoryLibrary, format: String) async throws {
        let files = FileManager.default
        let project = "Captures/\(UUID().uuidString)"
        let id = project + "/.incomplete"
        let root = storage.appendingPathComponent(project)
        let images = root.appendingPathComponent(".staging/images")
        try files.createDirectory(at: images, withIntermediateDirectories: true)
        let marker = root.appendingPathComponent(".recording")
        let frames = (0..<10).map { images.appendingPathComponent(String(format: "%05d", $0) + "." + format) }
        for url in frames.prefix(7) { try photo(url, width: 96, height: 64) }
        await rejects({ try await library.remove(id) }, "Unmarked storage was deletable")
        let other = root.appendingPathComponent("other")
        try Data("hexel-scan-1:\(format)".utf8).write(to: other)
        try files.createSymbolicLink(at: marker, withDestinationURL: other)
        await rejects({ try await library.remove(id) }, "A linked marker authorized deletion")
        try files.removeItem(at: marker)
        try files.moveItem(at: other, to: marker)
        let active = try FileHandle(forWritingTo: marker)
        require(flock(active.fileDescriptor, LOCK_EX | LOCK_NB) == 0, "Cannot acquire fixture recorder lock")
        require(try await !library.list().contains { $0.id == id }, "Active recording appeared as an interrupted scan")
        await rejects({ try await library.remove(id) }, "Deleted an active scan")
        try active.close()
        await rejects({ _ = try await library.recoveryPhotos(id) }, "Tried reconstruction with only seven frames")
        for url in frames.dropFirst(7) { try photo(url, width: 96, height: 64) }
        try Data([1, 2]).write(to: root.appendingPathComponent(".staging/.pending.\(format)"))
        try Data([1]).write(to: images.appendingPathComponent("other.\(format)"))
        let card = try await library.list().first { $0.id == id }
        require(card?.isCapture == true && card?.title == "Interrupted scan" && card?.imageCount == 10,
                "Missing interrupted scan or wrong frame count")
        let recovered = try await library.recoveryPhotos(id)
        require(recovered.map(\.path) == frames.map(\.path), "Recovered incomplete images or changed the camera order")
        require(files.fileExists(atPath: marker.path), "Recovering photos removed the source recording")
        let committed = root.appendingPathComponent("scene")
        try files.createDirectory(at: committed, withIntermediateDirectories: false)
        await rejects({ _ = try await library.recoveryPhotos(id) }, "Recovered an already published scene")
        await rejects({ try await library.remove(id) }, "Stale recovery card removed a published scene")
        try files.removeItem(at: committed)
        let original = try Data(contentsOf: frames[8])
        try original.dropLast().write(to: frames[8])
        await rejects({ _ = try await library.recoveryPhotos(id) }, "Recovered a truncated image")
        try files.removeItem(at: frames[8])
        try files.createSymbolicLink(at: frames[8], withDestinationURL: frames[0])
        await rejects({ _ = try await library.recoveryPhotos(id) }, "Followed a frame symlink")
        try await library.remove(id)
        require(!files.fileExists(atPath: root.path), "Deleting an interrupted recording left private photos behind")
    }

    static func main() async throws {
        let files = FileManager.default
        let scratch = files.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        let storage = scratch.appendingPathComponent("HexelsEdge", isDirectory: true)
        defer { try? files.removeItem(at: scratch) }
        let library = MemoryLibrary(storage: storage)
        require(try await library.list().isEmpty, "First launch must show an empty library")

        let id = UUID().uuidString
        let root = storage.appendingPathComponent(id, isDirectory: true)
        let captureID = "Captures/\(UUID().uuidString)/scene"
        let capture = storage.appendingPathComponent(captureID, isDirectory: true)
        try scene(root)
        try checkpoint(root, step: 12)
        try scene(capture)
        try Data("{}".utf8).write(to: capture.appendingPathComponent("capture_summary.json"))
        try checkpoint(capture, step: 100)
        let path = ".sessions/\(UUID().uuidString)"
        let session = capture.appendingPathComponent(path, isDirectory: true)
        try files.createDirectory(at: session, withIntermediateDirectories: true)
        try checkpoint(session, step: 200)
        let active: [String: Any] = ["directory": path, "settings": ["memoryGoal": 2000]]
        try JSONSerialization.data(withJSONObject: active).write(to: capture.appendingPathComponent("active_session.json"))
        try scene(storage.appendingPathComponent("Captures/\(UUID().uuidString)/.staging"))
        try scene(storage.appendingPathComponent(UUID().uuidString), image: "../\(id)/images/train.png")
        let incomplete = storage.appendingPathComponent(UUID().uuidString)
        try scene(incomplete)
        try Data().write(to: incomplete.appendingPathComponent("parameters.f32"))
        let items = try await library.list()
        require(items.count == 2, "Staging folders, traversal and failed imports must be skipped")
        require(items.first?.id == captureID && items.first?.step == 200 && items.first?.memoryGoal == 2000,
                "Show the latest active checkpoint and goal instead of an archived step")
        require(items.first?.isCapture == true && items.last?.step == 12 && items.last?.memoryGoal == nil,
                "Legacy scenes and live captures must coexist")
        require(items.allSatisfy { !$0.title.isEmpty && $0.imageCount == 1 }, "Count only training photos")
        require(try MemoryLibrary.session(".", in: root) == root, "Legacy session must resolve to the root")

        let original = try Data(contentsOf: root.appendingPathComponent("manifest.json"))
        _ = try await library.rename(id, to: "  Cliffs 🌊  ")
        _ = try await library.setFavorite(id, true)
        let saved = try await MemoryLibrary(storage: storage).list().first { $0.id == id }
        require(saved?.title == "Cliffs 🌊" && saved?.isFavorite == true, "Edits must survive relaunch")
        require(try Data(contentsOf: root.appendingPathComponent("manifest.json")) == original, "Renamed the signed inputs")
        for invalid in ["  ", "Two\nlines", String(repeating: "a", count: 81)] {
            await rejects({ _ = try await library.rename(id, to: invalid) }, "Accepted an invalid name")
        }
        let cover = try await library.thumbnail(id)
        require(cover.width == 512 && cover.height == 256, "Cover must use a bounded training photo")
        try Data().write(to: root.appendingPathComponent("images/train.png"))
        await rejects({ _ = try await MemoryLibrary(storage: storage).thumbnail(id) }, "Used held-out data for cover")

        let privateRoot = capture.deletingLastPathComponent()
        let before = try await library.storageBytes(captureID)
        try Data(count: 512).write(to: privateRoot.appendingPathComponent(".colmap"))
        try files.createSymbolicLink(at: privateRoot.appendingPathComponent("outside"), withDestinationURL: root)
        require(try await library.storageBytes(captureID) == before + 512, "Count private files without following links")
        let link = UUID().uuidString
        try files.createSymbolicLink(at: storage.appendingPathComponent(link), withDestinationURL: root)
        for unsafe in ["", ".", "../", "Captures", "\(id)/", "Captures/../\(id)", "Captures/\(id)/../scene", link] {
            await rejects({ try await library.remove(unsafe) }, "Removed an unowned path")
        }
        let linkedSession = ".sessions/\(UUID().uuidString)"
        try files.createSymbolicLink(at: capture.appendingPathComponent(linkedSession), withDestinationURL: root)
        for unsafe in ["../\(id)", ".sessions/..", path + "/.", linkedSession] {
            await rejects({ _ = try MemoryLibrary.session(unsafe, in: capture) }, "Accepted an unsafe checkpoint path")
        }
        let pendingID = "Captures/\(UUID().uuidString)/.staging"
        let pending = storage.appendingPathComponent(pendingID)
        let photos = pending.appendingPathComponent("images")
        try files.createDirectory(at: photos, withIntermediateDirectories: true)
        var job = PreparationJob()
        for i in 1...8 {
            let file = String(format: "%06d.png", i)
            try photo(photos.appendingPathComponent(file), width: 96, height: 64)
            job.frames.append(.init(file: file, name: file, width: 96, height: 64, intrinsics: [80, 80, 47.5, 31.5]))
        }
        await rejects({ _ = try MemoryLibrary.resolve(pendingID, storage: storage) }, "Uncommitted inputs appeared in the library")
        try PreparationJob().save(in: pending)
        let partial = try await library.list().filter(\.isIncomplete)
        require(partial.count == 1, "Interrupted copy must be deletable")
        await rejects({ _ = try await library.recoveryPhotos(partial[0].id) }, "Confused a photo import with a scan")
        try job.save(in: pending)
        await rejects({ try await library.remove(partial[0].id) }, "Stale incomplete import removed a valid job")
        let paused = try await library.list().filter(\.isPreparing)
        require(paused.count == 1 && paused[0].imageCount == 8, "Missing paused import")
        require(try await library.thumbnail(pendingID).width == 96, "Missing staged thumbnail")
        let first = job.frames[0]
        job.frames[0] = .init(file: "../outside.png", name: first.name, width: 96, height: 64, intrinsics: first.intrinsics)
        try job.save(in: pending)
        await rejects({ _ = try MemoryLibrary.preparation(in: MemoryLibrary.resolve(pendingID, storage: storage)) }, "Accepted a path outside the staged photos")
        job.frames[0] = first
        try job.save(in: pending)
        try await library.remove(pendingID)
        require(!files.fileExists(atPath: pending.deletingLastPathComponent().path), "Deleting a paused build left private images")
        try await interruptedScan(in: storage, library: library, format: "png")
        try await interruptedScan(in: storage, library: library, format: "jpg")

        try await library.remove(captureID)
        require(!files.fileExists(atPath: privateRoot.path) && files.fileExists(atPath: root.path),
                "Deletion must remove the whole private capture and preserve other scenes")
        try await library.remove(id)
        await rejects({ _ = try await library.thumbnail(id) }, "Returned a cached cover after deletion")
    }
}
