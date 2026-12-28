import CoreML
import CoreVideo
import Foundation
import simd
import Vision

/// Optional, local Depth Anything V2 Small inference. Model output is relative
/// inverse depth. It has no metric scale without independent observations.
public final class RelativeDepth {
    private let model: MLModel
    private let image: MLImageConstraint
    public static var bundledURL: URL? {
        Bundle.main.url(forResource: "DepthAnythingV2SmallF16", withExtension: "mlmodelc",
                        subdirectory: "DepthModels")
    }

    public init(url: URL) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        let depth = try MLModel(contentsOf: url, configuration: configuration)
        guard let input = depth.modelDescription.inputDescriptionsByName["image"]?.imageConstraint,
              input.pixelsWide == 518, input.pixelsHigh == 392 else {
            throw HexelsError.invalid("Expected Depth Anything V2 Small with a 518 × 392 input")
        }
        model = depth
        image = input
    }

    private func predict(_ view: CaptureView) throws -> [Float] {
        let rgb = view.color
        guard let provider = CGDataProvider(data: Data(rgb.rgba) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let input = CGImage(width: rgb.width, height: rgb.height, bitsPerComponent: 8, bitsPerPixel: 32,
                                  bytesPerRow: 4 * rgb.width, space: space,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else {
            throw HexelsError.invalid("Cannot create a depth input image")
        }
        let value = try MLFeatureValue(cgImage: input, constraint: image, options: [.cropAndScale: VNImageCropAndScaleOption.scaleFill.rawValue])
        let prediction = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": value]))
        guard let map = prediction.featureValue(for: "depth")?.imageBufferValue,
              CVPixelBufferGetWidth(map) == 518, CVPixelBufferGetHeight(map) == 392,
              CVPixelBufferGetPixelFormatType(map) == kCVPixelFormatType_OneComponent16Half,
              CVPixelBufferLockBaseAddress(map, .readOnly) == kCVReturnSuccess else {
            throw HexelsError.invalid("Invalid relative depth output")
        }
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { throw HexelsError.invalid("Depth buffer is empty") }
        var result = [Float]()
        result.reserveCapacity(518 * 392)
        for y in 0..<392 {
            let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(map)).assumingMemoryBound(to: Float16.self)
            for x in 0..<518 { result.append(Float(row[x])) }
        }
        guard result.allSatisfy(\.isFinite) else { throw HexelsError.invalid("Nonfinite relative depth") }
        return result
    }

    /// Fit disparity against camera-Z measurements. Discard outliers, refit,
    /// and reject views with weak depth variation or insufficient agreement.
    public static func calibration(_ pairs: [SIMD2<Float>]) -> SIMD2<Float>? {
        let valid = pairs.filter { $0.x.isFinite && $0.y.isFinite && $0.y > 0 }
        guard valid.count >= 64 else { return nil }
        let sorted = valid.sorted { $0.x < $1.x }
        let n = sorted.count / 4
        func median(_ a: ArraySlice<SIMD2<Float>>) -> Float { a.map(\.y).sorted()[a.count/2] }
        let delta = sorted[sorted.count - n/2].x - sorted[n/2].x
        guard delta > 1e-5 else { return nil }
        let slope = (median(sorted.suffix(n)) - median(sorted.prefix(n))) / delta
        guard slope.isFinite, slope > 0 else { return nil }
        let offsets = valid.map { $0.y - slope * $0.x }.sorted()
        var fit = SIMD2(slope, offsets[valid.count/2])
        for tolerance: Float in [0.22, 0.12, 0.08] {
            let good = valid.filter { abs($0.x * fit.x + fit.y - $0.y) <= tolerance * $0.y }
            guard good.count >= max(48, valid.count / 2) else { return nil }
            let mean = good.reduce(.zero, +) / Float(good.count)
            var sums = SIMD2<Float>.zero
            for p in good { sums += (p - mean) * (p.x - mean.x) }
            guard sums.x > 1e-6, sums.y > 0 else { return nil }
            let m = sums.y / sums.x
            guard m.isFinite, m * delta > 0.1 * mean.y else { return nil }
            fit = SIMD2(m, mean.y - mean.x * m)
        }
        return fit
    }

    /// Use well supported patches to fill small stereo gaps. A candidate needs
    /// both local depth anchors and a color match in the other training view.
    public func supplement(_ samples: [CaptureSample], first: CaptureView, second: CaptureView,
                           limit: Int) throws -> [CaptureSample] {
        guard limit > 0, limit <= 2048, samples.count >= 64 else { return [] }
        let values = try predict(first)
        let a = try first.camera.resized(width: 518, height: 392)
        let b = second.camera
        var anchors = [(Int, Int, SIMD2<Float>)]()
        for s in samples {
            let p = a.cameraPoint(s.position)
            guard p.z >= a.near else { continue }
            let x = a.intrinsics[0] * p.x / p.z + a.intrinsics[2] + 0.5
            let y = a.intrinsics[1] * p.y / p.z + a.intrinsics[3] + 0.5
            guard x >= 0, y >= 0, x < 518, y < 392 else { continue }
            let d = values[Int(y) * 518 + Int(x)]
            anchors.append((Int(x), Int(y), SIMD2(d, 1 / p.z)))
        }
        guard let fit = Self.calibration(anchors.map { $0.2 }) else { return [] }
        var support = [[Float]](repeating: [], count: 17 * 13)
        for (x, y, pair) in anchors where abs(pair.x * fit.x + fit.y - pair.y) < 0.06 * pair.y {
            support[(y / 32) * 17 + x / 32].append(pair.y)
        }
        let depth = values.enumerated().map { i, value -> Float in
            let local = support[(i / 518 / 32) * 17 + i % 518 / 32]
            let inv = value * fit.x + fit.y
            guard local.count >= 2, inv > 0 else { return 0 }
            var votes = 0
            for measured in local where abs(measured - inv) <= 0.12 * measured {
                votes += 1
                if votes == 2 { return 1 / inv }
            }
            return 0
        }
        let map = try CaptureDepthMap(width: 518, height: 392, meters: depth)
        let candidates = try CaptureGeometry.depthSamples(depth: map, view: first, stride: 3, maxSamples: 8_000,
                                                         depthRange: 0.2...100)
        let checked = candidates.filter { sample in
            let p = b.cameraPoint(sample.position), k = b.intrinsics
            guard p.z >= b.near else { return false }
            let uv = SIMD2(k[0]*p.x/p.z + k[2], k[1]*p.y/p.z + k[3])
            guard let rgb = second.color.color(at: uv) else { return false }
            return simd_distance_squared(sample.color, rgb) < 0.012
        }
        let count = min(limit, checked.count)
        return (0..<count).map { checked[$0 * checked.count / count] }
    }

    /// Reproject the first photo at the draft Hexels' camera-Z intersections.
    /// Missing rays and pixels outside the observed image stay untextured.
    public static func draftPixels(from view: CaptureView, camera: HexelCamera,
                                   depth: [SIMD2<Float>]) throws -> [SIMD4<Float>] {
        try camera.validate()
        guard depth.count == camera.width * camera.height else {
            throw HexelsError.invalid("Draft depth dimensions differ from the preview camera")
        }
        let k = camera.intrinsics, source = view.camera.intrinsics
        let right = camera.right / k[0], down = camera.down / k[1]
        let corner = camera.forward - k[2] * right - k[3] * down
        var result = [SIMD4<Float>](repeating: SIMD4(0.08, 0.08, 0.08, 1), count: depth.count)
        for y in 0..<camera.height {
            let row = corner + Float(y) * down
            for x in 0..<camera.width {
                let i = y * camera.width + x, z = depth[i].x
                guard z.isFinite, z >= camera.near, depth[i].y > 0 else { continue }
                let point = view.camera.cameraPoint(camera.origin + z * (row + Float(x) * right))
                guard point.z >= view.camera.near else { continue }
                let uv = SIMD2(source[0] * point.x / point.z + source[2], source[1] * point.y / point.z + source[3])
                if let rgb = view.color.color(at: uv) { result[i] = SIMD4(rgb, 1) }
            }
        }
        return result
    }

    /// Single-view parallax for the temporary import preview. The arbitrary
    /// display range and the resulting Hexels never enter the training bundle.
    public func draft(_ view: CaptureView) throws -> [Float] {
        let values = try predict(view)
        let sorted = values.sorted()
        let low = sorted[sorted.count/50], high = sorted[sorted.count*49/50]
        guard high - low > 1e-5 else { throw HexelsError.invalid("No usable depth variation") }
        let depths = values.map { 1 / (0.25 + 0.75 * max(0, min(1, ($0 - low) / (high - low)))) }
        let map = try CaptureDepthMap(width: 518, height: 392, meters: depths)
        let samples = try CaptureGeometry.depthSamples(depth: map, view: view, stride: 3, maxSamples: 25_000)
        var seeds = try CaptureSeedAccumulator(voxelSize: 0.006, maxCells: 25_000)
        // Relative depth gradients at object boundaries can turn patches
        // edge-on. Keep the draft patches parallel to the source image.
        try seeds.add(samples.map {
            CaptureSample(position: $0.position, normal: -view.camera.forward, color: $0.color, radius: $0.radius)
        })
        var rows = try seeds.parameters(wideSceneCenter: view.camera.origin)
        for i in stride(from: 0, to: rows.count, by: 20) {
            rows[i+3] += log(2.0 as Float)
            rows[i+4] += log(2.0 as Float)
            rows[i+18] = 3
        }
        return rows
    }
}
