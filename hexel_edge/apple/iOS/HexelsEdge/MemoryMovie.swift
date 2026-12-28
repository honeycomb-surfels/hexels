import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation

/// A bounded, silent H.264 export. The caller supplies one rendered 3D view
/// per frame. No original image, camera pose, location or audio is embedded.
struct MemoryMovie: Sendable, Equatable {
    enum Motion: String, CaseIterable, Sendable {
        case orbit = "Orbit"
        case glide = "Glide"
    }

    enum Format: String, CaseIterable, Sendable {
        case wide = "Wide"
        case square = "Square"
        case portrait = "Portrait"

        var width: Int { switch self { case .wide: 1280; case .square: 960; case .portrait: 720 } }
        var height: Int { switch self { case .wide: 720; case .square: 960; case .portrait: 1280 } }
        var ratio: CGFloat { CGFloat(width) / CGFloat(height) }
    }

    struct Pose: Sendable {
        var position: Float
        var yaw: Float
        var pitch: Float
        var zoom: Float = 1
    }

    enum Problem: LocalizedError {
        case storage, hot, encoder, stalled, lowMemory

        var errorDescription: String? {
            switch self {
            case .storage: "Free at least 96 MB, then try again."
            case .hot: "Let your device cool down before creating a movie."
            case .encoder: "Couldn’t encode this movie. Close other apps and try again."
            case .stalled: "The video encoder stopped responding. Please try again."
            case .lowMemory: "Photo texture needs more memory. Try the Hexels appearance."
            }
        }
    }

    static let frameRate: Int32 = 24
    var motion = Motion.orbit
    var format = Format.wide
    var seconds: Int { motion == .orbit ? 6 : 10 }
    var frameCount: Int { seconds * Int(Self.frameRate) }

    /// Orbit loops without a duplicate end frame. Glide stays within one
    /// calibrated camera pair so turns between adjacent shots cannot jolt it.
    func pose(at frame: Int, around center: Pose, views: Int) -> Pose {
        let index = max(0, min(frameCount - 1, frame))
        var result = center
        switch motion {
        case .orbit:
            let angle = 2 * Float.pi * Float(index) / Float(frameCount)
            result.yaw += 0.108 * sin(angle)
            result.pitch += 0.036 * sin(2 * angle)
        case .glide:
            let start = min(Float(max(0, views - 2)), max(0, floor(center.position)))
            let t = Float(index) / Float(frameCount - 1)
            let ease = 0.5 - 0.5 * cos(Float.pi * t)
            result.position = start + 0.01 + 0.98 * ease
            result.zoom = min(5, center.zoom * (1 + 0.18 * ease))
        }
        return result
    }

    private static func checkResources(at directory: URL) throws {
        try Task.checkCancellation()
        switch ProcessInfo.processInfo.thermalState {
        case .serious, .critical: throw Problem.hot
        default: break
        }
        if let free = try directory.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity,
           free < 96 * 1_048_576 { throw Problem.storage }
    }

    /// Stage beside the last good clip. Cancellation or an encoder error
    /// leaves that clip intact. Callers own the private scene directory.
    func write(to destination: URL, render: @Sendable (Int) async throws -> CGImage,
               progress: @MainActor @Sendable (Int, CGImage) -> Void) async throws {
        let directory = destination.deletingLastPathComponent()
        try Self.checkResources(at: directory)
        let partial = directory.appendingPathComponent(".\(UUID().uuidString).mp4")
        let writer = try AVAssetWriter(outputURL: partial, fileType: .mp4)
        let files = FileManager.default
        defer {
            if writer.status == .writing { writer.cancelWriting() }
            try? files.removeItem(at: partial)
        }
        let compression: [String: Any] = [
            AVVideoAverageBitRateKey: 8_000_000,
            AVVideoExpectedSourceFrameRateKey: Self.frameRate,
            AVVideoMaxKeyFrameIntervalKey: Self.frameRate,
        ]
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: format.width, AVVideoHeightKey: format.height,
            AVVideoCompressionPropertiesKey: compression
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        let attributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: format.width,
            kCVPixelBufferHeightKey as String: format.height,
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attributes)
        guard writer.canAdd(input) else { throw Problem.encoder }
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? Problem.encoder }
        writer.startSession(atSourceTime: .zero)
        guard let pool = adaptor.pixelBufferPool else { throw Problem.encoder }
        for i in 0..<frameCount {
            try Task.checkCancellation()
            if i % Int(Self.frameRate) == 0 { try Self.checkResources(at: directory) }
            let deadline = ContinuousClock.now.advanced(by: .seconds(15))
            while !input.isReadyForMoreMediaData {
                guard writer.status == .writing else { throw writer.error ?? Problem.encoder }
                guard ContinuousClock.now < deadline else { throw Problem.stalled }
                try await Task.sleep(for: .milliseconds(5))
            }
            let image = try await render(i)
            try Task.checkCancellation()
            try autoreleasepool {
                let buffer = try pixelBuffer(for: image, pool: pool)
                let time = CMTime(value: CMTimeValue(i), timescale: Self.frameRate)
                guard adaptor.append(buffer, withPresentationTime: time) else { throw writer.error ?? Problem.encoder }
            }
            if i % 4 == 0 || i == frameCount - 1 { await progress(i + 1, image) }
        }
        writer.endSession(atSourceTime: CMTime(value: CMTimeValue(frameCount), timescale: Self.frameRate))
        input.markAsFinished()
        await writer.finishWriting()
        try Task.checkCancellation()
        guard writer.status == .completed else { throw writer.error ?? Problem.encoder }
        if files.fileExists(atPath: destination.path) {
            _ = try files.replaceItemAt(destination, withItemAt: partial)
        } else {
            try files.moveItem(at: partial, to: destination)
        }
    }

    private func pixelBuffer(for image: CGImage, pool: CVPixelBufferPool) throws -> CVPixelBuffer {
        var pixelBuffer: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixelBuffer) == kCVReturnSuccess,
              let buffer = pixelBuffer, CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess else {
            throw Problem.encoder
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        guard let base = CVPixelBufferGetBaseAddress(buffer), let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: base, width: format.width, height: format.height,
                                      bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                                      space: space, bitmapInfo: bitmapInfo) else { throw Problem.encoder }
        let width = CGFloat(format.width), height = CGFloat(format.height)
        let scale = max(width / CGFloat(image.width), height / CGFloat(image.height))
        let w = CGFloat(image.width) * scale, h = CGFloat(image.height) * scale
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: (width - w) / 2, y: (height - h) / 2, width: w, height: h))
        return buffer
    }
}
