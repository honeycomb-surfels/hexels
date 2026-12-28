import AVFoundation
import CoreGraphics
import Foundation
import HexelsMetal

/// Run with MemoryMovie, ClipSampler and the shared engine on macOS.
@main
struct MovieChecks {
    static func frame(offset: Int = 0) throws -> CGImage {
        var rgba = [UInt8]()
        for y in 0..<72 {
            for x in 0..<128 {
                let outsideCrop = x < 24 + offset || x >= 104 + offset
                rgba += outsideCrop ? [0, 255, 0, 255] : (y < 36 ? [255, 0, 0, 255] : [0, 0, 255, 255])
            }
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let rgb = CGColorSpace(name: CGColorSpace.sRGB),
              let image = CGImage(width: 128, height: 72, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: 512, space: rgb, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
            throw MemoryMovie.Problem.encoder
        }
        return image
    }

    static func verify(_ movie: MemoryMovie, file: URL) async throws {
        let asset = AVURLAsset(url: file)
        let duration = try await asset.load(.duration)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let audio = try await asset.loadTracks(withMediaType: .audio)
        precondition(tracks.count == 1 && audio.isEmpty)
        let rate = try await tracks[0].load(.nominalFrameRate)
        precondition(abs(duration.seconds - Double(movie.seconds)) < 0.001)
        precondition(abs(rate - Float(MemoryMovie.frameRate)) < 0.001)
        let generator = AVAssetImageGenerator(asset: asset)
        let (image, _) = try await generator.image(at: .zero)
        precondition(image.width == movie.format.width && image.height == movie.format.height)
        var rgba = [UInt8](repeating: 0, count: 8)
        rgba.withUnsafeMutableBytes { ptr in
            let context = CGContext(data: ptr.baseAddress, width: 1, height: 2, bitsPerComponent: 8, bytesPerRow: 4,
                                    space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: 1, height: 2))
        }
        precondition(rgba[0] > rgba[2] + 40 && rgba[6] > rgba[4] + 40)
        if movie.format == .portrait { precondition(rgba[1] < 20 && rgba[5] < 20) }
    }

    static func main() async throws {
        try await checkMovies()
    }

    private static func checkMovies() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("scene.mp4")
        let image = try frame()
        var photos = ClipSampler.PhotoCheck()
        let flat = try frame(offset: 256)
        for _ in 0..<12 {
            try photos.include(flat)
            try photos.include(image)
        }
        precondition(photos.count == 1)
        do {
            try photos.validate()
            preconditionFailure("Duplicate and blank images must not count as a complete roll")
        } catch HexelsError.invalid { }
        for offset in 1...7 { try photos.include(frame(offset: offset)) }
        try photos.validate()

        let short = MemoryMovie()
        let tall = MemoryMovie(motion: .glide, format: .portrait)
        let center = MemoryMovie.Pose(position: 222.5, yaw: 0.2, pitch: 0.05)
        for i in 0..<short.frameCount {
            let pose = short.pose(at: i, around: center, views: 224)
            precondition(pose.position == center.position)
            precondition(abs(pose.yaw - center.yaw) < 0.11 && abs(pose.pitch - center.pitch) < 0.04)
        }
        for count in [2, 12, 224, 2048] {
            let shots = (0..<tall.frameCount).map { tall.pose(at: $0, around: center, views: count) }
            let path = shots.map(\.position)
            precondition(path == path.sorted() && path.first! > 0 && path.last! < Float(count - 1))
            precondition(Int(path.first!) == Int(path.last!))
            precondition(shots.first!.zoom == 1 && shots.last!.zoom > 1.17)
        }
        try await short.write(to: file, render: { _ in image }, progress: { _, _ in })
        try await verify(short, file: file)
        var accepted = 0
        do {
            try await ClipSampler.read(file, edge: 320, limit: 12, progress: { _ in }) { _, _ in accepted += 1 }
            fatalError("A static clip supplied duplicate training views")
        } catch HexelsError.invalid {
            precondition(accepted < 2)
        }
        let first = try Data(contentsOf: file)
        do {
            try await tall.write(to: file, render: { i in
                if i == 6 { throw CancellationError() }
                return image
            }, progress: { _, _ in })
            fatalError("Movie cancellation was ignored")
        } catch is CancellationError {}
        let retained = try Data(contentsOf: file)
        let names = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        precondition(first == retained && names == ["scene.mp4"])
        try await tall.write(to: file, render: { _ in image }, progress: { _, _ in })
        try await verify(tall, file: file)
        let moving = try (0..<12).map { try frame(offset: $0 * 2 - 12) }
        try await short.write(to: file, render: { moving[$0 / 12] }, progress: { _, _ in })
        var selected = 0
        try await ClipSampler.read(file, edge: 320, limit: 12, progress: { _ in }) { frame, count in
            precondition(frame.width == 320 && frame.height == 180 && count == 12)
            selected += 1
        }
        precondition(selected == 12)
        print("PASS clip sampling, static rejection, movie timing, framing, color, cancellation and replacement")
    }
}
