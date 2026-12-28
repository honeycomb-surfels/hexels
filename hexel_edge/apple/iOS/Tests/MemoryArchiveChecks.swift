import CoreGraphics
import CryptoKit
import Foundation
import HexelsMetal
import ImageIO

/// Standalone Mac checks using the production Metal optimizer and scene reader.
@main
struct MemoryArchiveChecks {
    static func require(_ condition: Bool, _ message: String) {
        if !condition { fatalError(message) }
    }

    @MainActor static func rejects(_ action: () async throws -> Void) async {
        do { try await action() } catch { return }
        fatalError("Unexpected backup or restore success")
    }

    static func makeScene(_ root: URL) throws {
        let files = FileManager.default
        for folder in ["images", "heldout", "depth"] {
            try files.createDirectory(at: root.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        var frames = [[String: Any]]()
        for i in 0..<2 {
            let name = "\(i).png"
            let image = (i == 0 ? "images/" : "heldout/") + name
            guard let context = CGContext(data: nil, width: 32, height: 32, bitsPerComponent: 8, bytesPerRow: 0,
                                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
                  let destination = CGImageDestinationCreateWithURL(root.appendingPathComponent(image) as CFURL,
                                                                    "public.png" as CFString, 1, nil) else {
                throw CocoaError(.fileWriteUnknown)
            }
            context.setFillColor(red: CGFloat(i), green: 0.5, blue: 0.8, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: 32, height: 32))
            CGImageDestinationAddImage(destination, context.makeImage()!, nil)
            require(CGImageDestinationFinalize(destination), "Failed to encode photo")
            frames.append(["name": name, "image": image, "width": 32, "height": 32,
                           "intrinsics": [30, 30, 15.5, 15.5],
                           "camera_to_world": [1,0,0,i, 0,1,0,0, 0,0,1,0, 0,0,0,1], "split": i == 0 ? "train" : "test"])
        }
        frames[0]["depth_file"] = "depth/0.f32"
        frames[0]["depth_width"] = 640
        frames[0]["depth_height"] = 480
        frames[0]["confidence_file"] = "depth/0.confidence.u8"
        try Data(count: 640 * 480 * 4).write(to: root.appendingPathComponent("depth/0.f32"))
        try Data(repeating: 2, count: 640 * 480).write(to: root.appendingPathComponent("depth/0.confidence.u8"))
        let p: [Float] = [0,0,2, -1,-1, 1,0,0,0, 0.5,0.6,0.7, 0,0,0,0,0,0, 0,0]
        try p.withUnsafeBytes { try Data($0).write(to: root.appendingPathComponent("parameters.f32")) }
        try Data(count: 4).write(to: root.appendingPathComponent("view_order.u32"))
        let manifest: [String: Any] = [
            "schema_version": 1, "variant": "v1", "parameter_layout": "hexels_v1_log_wxyz_20",
            "primitive_count": 1, "parameters_file": "parameters.f32", "view_order_file": "view_order.u32",
            "background": [0,0,0], "frames": frames, "captured_surface_file": "captured_surface.obj"
        ]
        try JSONSerialization.data(withJSONObject: manifest, options: .withoutEscapingSlashes)
            .write(to: root.appendingPathComponent("manifest.json"))
        try Data("v 0 0 1\nv 1 0 1\nv 0 1 1\nf 1 2 3\n".utf8).write(to: root.appendingPathComponent("captured_surface.obj"))
        try Data("{}".utf8).write(to: root.appendingPathComponent("capture_summary.json"))
    }

    static func main() async throws {
        let files = FileManager.default
        let scratch = files.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? files.removeItem(at: scratch) }
        let exports = scratch.appendingPathComponent("HexelMemoryExports")
        try files.createDirectory(at: exports, withIntermediateDirectories: true)
        let abandoned = exports.appendingPathComponent("Hexel-Interrupted.hexmemory")
        let saved = scratch.appendingPathComponent("Hexel-Saved.hexmemory")
        let unrelated = exports.appendingPathComponent("other.hexmemory")
        for file in [abandoned, saved, unrelated] { try Data([42]).write(to: file) }
        let link = exports.appendingPathComponent("Hexel-Link.hexmemory")
        try files.createSymbolicLink(at: link, withDestinationURL: saved)
        MemoryArchive.removeAbandonedExports(in: exports)
        require(!files.fileExists(atPath: abandoned.path), "Abandoned export still present")
        for file in [saved, unrelated, link] { require(files.fileExists(atPath: file.path), "Unrelated file removed") }
        let source = scratch.appendingPathComponent("source")
        let id = "Captures/\(UUID().uuidString)/scene"
        let root = source.appendingPathComponent(id)
        let library = MemoryLibrary(storage: source)
        try makeScene(root)
        let memory = try await library.rename(id, to: "On the lake")
        _ = try await library.setFavorite(id, true)
        let storage = scratch.appendingPathComponent("restored")
        let restored = MemoryLibrary(storage: storage)
        let untrained = try await library.exportArchive(id)
        defer { MemoryArchive.discard(untrained) }
        let first = try await restored.restoreArchive(from: untrained)
        require(first.isCapture && first.isFavorite && first.step == 0 && first.title == memory.title, "Lost metadata")
        let session = ".sessions/\(UUID().uuidString)"
        let active = root.appendingPathComponent(session)
        try files.createDirectory(at: active, withIntermediateDirectories: true)
        let settings = SceneSettings(preset: .adaptive, imageLongEdge: 32, trainingViewLimit: 1,
                                     additionalSteps: 2000, memoryGoal: 2000, progressive: true)
        try JSONEncoder().encode(LocalSession(settings: settings, directory: session))
            .write(to: root.appendingPathComponent("active_session.json"))
        let scene = try SceneBundle(url: root)
        let trainer = try MetalHexelTrainer(parameters: scene.initialParameters)
        let selection = try JSONSerialization.data(withJSONObject: ["training": [0], "dimensions": [[32,32], [32,32]]],
                                                   options: .sortedKeys)
        let key = SHA256.hash(data: selection).map { String(format: "%02x", $0) }.joined()
        trainer.checkpointContext = "edge2:\(scene.fingerprint):\(key)"
        let frame = scene.frames[0]
        let pixels = try scene.image(for: frame)
        try trainer.step(camera: frame.camera, target: pixels, background: scene.background)
        let originalState = active.appendingPathComponent("checkpoint.hexstate")
        try trainer.saveCheckpoint(to: originalState)
        let opening = Data(#"{"context":"fixture","pose":{"position":0.75}}"#.utf8)
        try opening.write(to: active.appendingPathComponent(".opening.json"))
        let secret = Data("EXCLUDED PRIVATE REPORT".utf8)
        try secret.write(to: root.appendingPathComponent("checkpoint.hexstate"))
        try secret.write(to: active.appendingPathComponent("report.json"))
        let backup = try await library.exportArchive(id)
        defer { MemoryArchive.discard(backup) }
        require(backup.lastPathComponent.hasPrefix("Hexel-On the lake-") && backup.pathExtension == "hexmemory",
                "Backups need a recognizable project name")
        let bytes = try Data(contentsOf: backup)
        require(bytes.range(of: secret) == nil, "Inactive checkpoint or report leaked")
        let copy = try await restored.restoreArchive(from: backup)
        let target = storage.appendingPathComponent(copy.id)
        require(copy.step == 1 && copy.memoryGoal == 2000 && copy.id != first.id, "Active session lost or previous restore overwritten")
        require(copy.id.hasPrefix("Captures/"), "Future studio reports must stay in private storage")
        let sessionData = try Data(contentsOf: target.appendingPathComponent("active_session.json"))
        let restoredSession = try JSONDecoder().decode(LocalSession.self, from: sessionData)
        require(restoredSession.directory == "." && restoredSession.settings == settings, "Session must point to restored root")
        require(try Data(contentsOf: target.appendingPathComponent(".opening.json")) == opening, "Lost the pinned view")
        for path in ["manifest.json", "parameters.f32", "view_order.u32", "images/0.png", "heldout/1.png",
                     "depth/0.f32", "depth/0.confidence.u8", "capture_summary.json", "captured_surface.obj"] {
            require(try Data(contentsOf: root.appendingPathComponent(path)) == Data(contentsOf: target.appendingPathComponent(path)),
                    "Bytes changed for \(path)")
        }
        let state = target.appendingPathComponent("checkpoint.hexstate")
        require(try Data(contentsOf: state) == Data(contentsOf: originalState), "Optimizer state changed")
        let restoredScene = try SceneBundle(url: target)
        require(restoredScene.fingerprint == scene.fingerprint, "Scene fingerprint changed")
        let resumed = try MetalHexelTrainer.loadCheckpoint(from: state)
        try resumed.step(camera: frame.camera, target: pixels, background: scene.background)
        require(resumed.stepCount == 2, "Cannot continue training")

        let bad = scratch.appendingPathComponent("bad.hexmemory")
        var changed = bytes
        changed[changed.count - 40] ^= 1
        var oversized = bytes
        oversized.replaceSubrange(8..<12, with: [255,255,255,255])
        var invalidState = Data(bytes.dropLast(32))
        withUnsafeBytes(of: Float.nan) { invalidState.replaceSubrange((invalidState.count-4)..., with: $0) }
        invalidState.append(Data(SHA256.hash(data: invalidState)))
        for data in [changed, Data(bytes.dropLast()), bytes + Data([0]), oversized, invalidState] {
            try data.write(to: bad)
            await rejects { _ = try await restored.restoreArchive(from: bad) }
        }
        // A correctly checksummed archive still cannot choose its output paths.
        changed = Data(bytes.dropLast(32))
        let path = changed.range(of: Data("images/0.png".utf8))!
        changed.replaceSubrange(path, with: Data("../rogue.png".utf8))
        changed.append(Data(SHA256.hash(data: changed)))
        try changed.write(to: bad)
        await rejects { _ = try await restored.restoreArchive(from: bad) }
        let linked = scratch.appendingPathComponent("link.hexmemory")
        try files.createSymbolicLink(at: linked, withDestinationURL: backup)
        await rejects { _ = try await restored.restoreArchive(from: linked) }
        await rejects { _ = try await library.exportArchive("Captures/\(UUID().uuidString)/.staging") }
        let interrupted = Task {
            try await restored.restoreArchive(from: backup) { _ in withUnsafeCurrentTask { $0?.cancel() } }
        }
        await rejects { _ = try await interrupted.value }
        let interruptedExport = Task {
            try await library.exportArchive(id) { progress in
                if progress > 0.4 { withUnsafeCurrentTask { $0?.cancel() } }
            }
        }
        await rejects { _ = try await interruptedExport.value }
        require(try await restored.list().count == 2, "Failed or interrupted restore published a memory")
        let pin = active.appendingPathComponent(".opening.json")
        try Data(count: 2049).write(to: pin)
        await rejects { _ = try await library.exportArchive(id) }
        try opening.write(to: pin)
        let sessionURL = root.appendingPathComponent("active_session.json")
        let originalSession = try Data(contentsOf: sessionURL)
        try JSONEncoder().encode(LocalSession(settings: settings, directory: "../outside")).write(to: sessionURL)
        await rejects { _ = try await library.exportArchive(id) }
        try originalSession.write(to: sessionURL)
        let outside = scratch.appendingPathComponent("outside")
        let photo = root.appendingPathComponent("images/0.png")
        try files.moveItem(at: photo, to: outside)
        try files.createSymbolicLink(at: photo, withDestinationURL: outside)
        await rejects { _ = try await library.exportArchive(id) }
        MemoryArchive.discard(bad)
        require(files.fileExists(atPath: bad.path), "Cleanup touched unrelated data")
        MemoryArchive.discard(backup)
        require(!files.fileExists(atPath: backup.path), "Temporary export not removed")
        print("Memory archive checks passed")
    }
}
