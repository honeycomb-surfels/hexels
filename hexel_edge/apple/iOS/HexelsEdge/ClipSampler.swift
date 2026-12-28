@preconcurrency import AVFoundation
import CoreGraphics
import Foundation
import HexelsMetal

/// Keep the clip in capture order. Retain one decoded frame and one small
/// luma signature at a time, irrespective of the length of the recording.
enum ClipSampler {
    /// A compact, deterministic equality check for duplicate stills. Keep
    /// subtle camera motion, even when the video sampling threshold would skip it.
    struct PhotoCheck {
        private var useful = Set<Signature>()
        var count: Int { useful.count }

        mutating func include(_ image: CGImage) throws {
            guard count < 8 else { return }
            let sample = try Signature(image)
            if sample.isDistinct(from: nil) { useful.insert(sample) }
        }

        func validate() throws {
            guard count >= 8 else {
                throw HexelsError.invalid("Found \(count) distinct photos with visible detail. Choose at least 8 overlapping views of one still subject. Step sideways between shots.")
            }
        }
    }

    struct Signature: Hashable {
        private let pixels: [UInt8]
        let contrast: Double

        init(_ image: CGImage) throws {
            let width = 96, height = 72
            var samples = [UInt8](repeating: 0, count: width * height)
            try samples.withUnsafeMutableBytes { bytes in
                guard let context = CGContext(data: bytes.baseAddress, width: width, height: height,
                    bitsPerComponent: 8, bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                    bitmapInfo: CGImageAlphaInfo.none.rawValue) else { throw HexelsError.invalid("Cannot read image pixels") }
                context.interpolationQuality = .medium
                context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            }
            var edges = 0
            for y in 1..<(height - 1) {
                for x in 1..<(width - 1) {
                    let i = y * width + x
                    edges += abs(4 * Int(samples[i]) - Int(samples[i-1]) - Int(samples[i+1])
                        - Int(samples[i-width]) - Int(samples[i+width]))
                }
            }
            pixels = samples
            contrast = Double(edges) / Double((width - 2) * (height - 2))
        }

        func isDistinct(from previous: Signature?) -> Bool {
            guard contrast >= 1.5 else { return false }
            guard let previous else { return true }
            var change = 0
            for i in pixels.indices {
                change += abs(Int(pixels[i]) - Int(previous.pixels[i]))
            }
            return change >= 2 * pixels.count
        }
    }

    static func read(_ url: URL, edge: Int, limit: Int, progress: @Sendable (String) -> Void,
                     consume: (CGImage, Int) throws -> Void) async throws {
        let asset = AVURLAsset(url: url)
        let duration = try await asset.load(.duration).seconds
        guard duration.isFinite, duration >= 1, duration <= 300 else {
            throw HexelsError.invalid("Select a local clip between 1 second and 5 minutes.")
        }
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: edge, height: edge)
        generator.requestedTimeToleranceBefore = CMTime(value: 1, timescale: 30)
        generator.requestedTimeToleranceAfter = CMTime(value: 1, timescale: 30)
        let count = min(limit, max(12, Int(duration * 4)))
        var previous: Signature?
        var used = 0
        for index in 0..<count {
            try Task.checkCancellation()
            progress("Choosing video frames · \(index + 1) of \(count)")
            // Look a little farther along the path when the first frame is
            // blurred or too similar. Never fill a pause with duplicate views.
            for phase in [0.38, 0.77] {
                let time = CMTime(seconds: duration * (Double(index) + phase) / Double(count), preferredTimescale: 600)
                let image = try await generator.image(at: time).image
                try Task.checkCancellation()
                let signature = try Signature(image)
                guard signature.isDistinct(from: previous) else { continue }
                try autoreleasepool { try consume(image, count) }
                previous = signature
                used += 1
                break
            }
        }
        guard used >= 8 else {
            throw HexelsError.invalid("Found \(used) of the 8 distinct frames needed. Try a longer clip in good light and walk sideways around a still subject.")
        }
    }
}
