import Foundation
import simd

/// Keep one target decoding while Metal trains on its predecessor. The serial
/// producer also bounds outstanding work when a run pauses or changes schedule.
public final class TrainingStream {
    public struct Sample: Sendable {
        public let camera: HexelCamera
        public let pixels: [SIMD4<Float>]
        public let frameIndex: Int
    }

    public struct Crop: Sendable {
        public let frameIndex: Int
        public let region: ImageRegion

        public init(frameIndex: Int, region: ImageRegion) {
            self.frameIndex = frameIndex
            self.region = region
        }
    }

    private struct Target: Equatable {
        let index, edge: Int
        let region: ImageRegion?
    }

    private let bundle: SceneBundle
    private let order: [Int]
    private let selected: Set<Int>
    private let longEdge: Int
    private let queue = DispatchQueue(label: "io.hexels.training-images", qos: .userInitiated)
    private var pending: (target: Target, result: Result<Sample, Error>)?
    private var cached: [Int: (edge: Int, rgba: [UInt8])] = [:]
    private var cachedBytes = 0

    public init(bundle: SceneBundle, order: [Int], longEdge: Int = 8192) throws {
        guard !order.isEmpty, (1...8192).contains(longEdge),
              order.allSatisfy({ bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train" }) else {
            throw HexelsError.invalid("Training requires a valid sequence of training cameras")
        }
        self.bundle = bundle
        self.order = order
        selected = Set(order)
        self.longEdge = longEdge
    }

    /// The step indexes the full-frame sequence. Interleaved crops can use
    /// the same cursor as the previous frame and prefetch the next one.
    public func sample(step: Int, coarseSteps: Int = 0, prefetch: Bool = true,
                       detailLongEdge: Int? = nil, crop: Crop? = nil, nextCrop: Crop? = nil,
                       cacheBudgetBytes: Int = 0) throws -> Sample {
        let limit = detailLongEdge ?? longEdge
        guard (longEdge...8192).contains(limit) else { throw HexelsError.invalid("Invalid detail image size") }
        guard step >= 0, step < Int.max, coarseSteps >= 0 else { throw HexelsError.invalid("Invalid training step") }
        func target(_ cursor: Int, _ crop: Crop?) throws -> Target {
            if let crop {
                guard selected.contains(crop.frameIndex), (1...1024).contains(crop.region.width),
                      (1...1024).contains(crop.region.height) else {
                    throw HexelsError.invalid("A native crop requires a selected training view and bounded dimensions")
                }
                return Target(index: crop.frameIndex, edge: 0, region: crop.region)
            }
            let index = order[cursor % order.count]
            return Target(index: index, edge: effectiveEdge(index: index, coarse: cursor < coarseSteps, limit: limit), region: nil)
        }
        let request = try target(step, crop)
        let budget = max(0, cacheBudgetBytes)
        let current: Sample = try queue.sync {
            if cachedBytes > budget { clearCache() }
            if let pending, pending.target == request {
                self.pending = nil
                return try pending.result.get()
            }
            // If a memory or thermal limit changed, free the previous
            // prefetch before starting a replacement decode.
            pending = nil
            return try decode(request, budget: budget)
        }
        if prefetch {
            let next = try target(step + 1, nextCrop)
            if next == request {
                queue.sync { pending = (next, .success(current)) }
            } else {
                queue.async { [self] in
                    pending = (next, Result { try decode(next, budget: budget) })
                }
            }
        }
        return current
    }

    public func discardPending() {
        queue.sync {
            pending = nil
            clearCache()
        }
    }

    private func clearCache() {
        cached.removeAll()
        cachedBytes = 0
    }

    /// A crop must never set the exposure for its entire source photograph.
    public func exposureSample(frameIndex: Int) throws -> Sample {
        guard selected.contains(frameIndex) else { throw HexelsError.invalid("Unknown training view") }
        let edge = effectiveEdge(index: frameIndex, coarse: false, limit: 160)
        return try queue.sync { try decode(Target(index: frameIndex, edge: edge, region: nil)) }
    }

    private func effectiveEdge(index: Int, coarse: Bool, limit: Int) -> Int {
        let frame = bundle.frames[index]
        let edge = min(limit, max(frame.width, frame.height))
        return coarse ? min(edge, max(128, edge / 2)) : edge
    }

    private func decode(_ target: Target, budget: Int = 0) throws -> Sample {
        try autoreleasepool {
            let index = target.index, edge = target.edge
            let frame = bundle.frames[index]
            if let region = target.region {
                let camera = try frame.camera.cropped(to: region)
                let source = try bundle.detailImage(for: frame)
                let pixels = try source.trainingPixels(in: region, background: bundle.background)
                return Sample(camera: camera, pixels: pixels, frameIndex: index)
            }
            let sourceEdge = max(frame.width, frame.height)
            let camera: HexelCamera
            if sourceEdge == edge {
                camera = frame.camera
            } else {
                let scale = Double(edge) / Double(sourceEdge)
                let width = max(1, Int((Double(frame.width) * scale).rounded()))
                let height = max(1, Int((Double(frame.height) * scale).rounded()))
                camera = try frame.camera.resized(width: width, height: height)
            }
            let rgba: [UInt8]
            if budget > 0, let hit = cached[index], hit.edge == edge {
                rgba = hit.rgba
            } else {
                if budget > 0, let previous = cached.removeValue(forKey: index) {
                    cachedBytes -= previous.rgba.capacity
                }
                rgba = try sourceEdge == edge ? bundle.imageRGBA(for: frame)
                    : bundle.previewRGBA(for: frame, width: camera.width, height: camera.height)
                if rgba.capacity <= budget - cachedBytes {
                    cached[index] = (edge, rgba)
                    cachedBytes += rgba.capacity
                }
            }
            return Sample(camera: camera, pixels: bundle.floatPixels(rgba), frameIndex: index)
        }
    }
}

/// Estimate a scalar sRGB exposure correction after the model has seen the
/// scene. Reject clipped pixels, low opacity and inconsistent luminance ratios.
/// Only the transient training target is rescaled. Originals remain untouched.
public enum TrainingExposure {
    /// Estimate model / source luminance from an existing full-view training
    /// pass. The target must be the original RGB, before exposure adjustment.
    /// Ignore dark pixels, clipped highlights and rays with little coverage.
    public static func fittedGain(prediction: UnsafeBufferPointer<SIMD4<Float>>, target: [SIMD4<Float>],
                                  width: Int, height: Int) -> Float? {
        guard (1...8192).contains(width), (1...8192).contains(height),
              prediction.count == width * height, target.count == prediction.count else { return nil }
        let scale = min(1, 160.0 / Double(max(width, height)))
        let w = max(1, Int((Double(width) * scale).rounded()))
        let h = max(1, Int((Double(height) * scale).rounded()))
        let weights = SIMD4<Float>(0.25, 0.65, 0.1, 0)
        var ratios = [Float]()
        ratios.reserveCapacity(w * h)
        for y in 0..<h {
            let row = (2*y + 1) * height / (2*h) * width
            for x in 0..<w {
                let index = row + (2*x + 1) * width / (2*w)
                let p = prediction[index]
                guard p.w >= 0.25 else { continue }
                let a = simd_dot(p, weights), b = simd_dot(target[index], weights)
                if a > 0.04 && a < 1.15 && b > 0.02 && b < 0.97 { ratios.append(b / a) }
            }
        }
        guard ratios.count >= max(32, w * h / 16) else { return nil }
        ratios.sort()
        return 1 / min(2.3, max(0.4, ratios[ratios.count / 2]))
    }

    /// Invert the local exposure normalization for a novel camera. Only
    /// stored scalar gains and training poses are needed at display time.
    public static func outputGain(camera: HexelCamera, bundle: SceneBundle, training: [Int],
                                  gains: [Int: Float]) throws -> Float {
        try camera.validate()
        guard !training.isEmpty, training.count <= bundle.frames.count,
              Set(training).count == training.count,
              training.allSatisfy({ bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train" }) else {
            throw HexelsError.invalid("Exposure requires distinct training views")
        }
        guard !gains.isEmpty else { return 1 }
        let centers = training.map { bundle.frames[$0].camera.origin }
        let center = centers.reduce(SIMD3<Float>.zero, +) / Float(centers.count)
        let radius = max(0.01, centers.map { simd_distance($0, center) }.sorted()[centers.count / 2])
        let neighbors = try training.map { index -> (cost: Float, logGain: Float) in
            let gain = gains[index] ?? 1
            guard (0.25...4).contains(gain) else { throw HexelsError.invalid("Invalid exposure gain") }
            let source = bundle.frames[index].camera
            let cost = simd_distance(camera.origin, source.origin) / radius
                + simd_distance_squared(camera.forward, source.forward)
            return (cost, abs(gain - 1) > 0.025 ? log(gain) : 0)
        }.sorted { $0.cost < $1.cost }.prefix(4)
        // An unfamiliar position or viewing direction has no reliable local
        // exposure estimate. Fade smoothly back to the model's own color.
        guard let nearest = neighbors.first, nearest.cost < 0.4 else { return 1 }
        let t = min(1, (0.4 - nearest.cost) / 0.18)
        var total: Float = 0, weighted: Float = 0
        for (cost, logGain) in neighbors {
            let weight = 1 / max(1e-6, cost * cost * cost)
            weighted += weight * logGain
            total += weight
        }
        return min(4, max(0.25, exp(-t * t * (3 - 2 * t) * weighted / total)))
    }

    public static func gain(_ pixels: [SIMD4<Float>], _ camera: HexelCamera, _ engine: MetalHexelTrainer, _ background: SIMD3<Float>) throws -> Float {
        try camera.validate()
        guard camera.width * camera.height == pixels.count else { throw HexelsError.invalid("Exposure requires a calibrated RGB view") }
        let scale = min(1, 160.0 / Double(max(camera.width, camera.height)))
        let w = max(1, Int(Double(camera.width) * scale)), h = max(1,Int(Double(camera.height) * scale))
        let probe = try camera.resized(width: w, height: h)
        let pred = try engine.render(camera: probe, background: background)
        var ratios: [Float] = []
        let weights = SIMD4<Float>(0.25, 0.65, 0.1, 0)
        for y in 0..<h {
            let row = (2*y+1) * camera.height / (2*h) * camera.width
            for x in 0..<w {
                let p = pred[y*w+x]
                guard p.w > 0.94 else { continue }
                let a = simd_dot(p, weights), b = simd_dot(pixels[row+(2*x+1)*camera.width/(2*w)],weights)
                if a > 0.1 && b > 0.1 && a < 0.9 && b < 0.9 { ratios.append(a/b) }
            }
        }
        guard ratios.count >= max(64, w*h/8) else { return 1 }
        ratios.sort()
        let mid = ratios[ratios.count/2]
        guard ratios[ratios.count*3/4] - ratios[ratios.count/4] < 0.32*mid else { return 1 }
        return min(1.3, max(0.76, pow(mid, 0.75)))
    }
    public static func needsCalibration(_ gains: [Int: Float]) -> Bool {
        let outliers = gains.values.filter { !(0.76...1.3).contains($0) }.count
        return outliers >= 4 && 10 * outliers >= gains.count
    }

    public static func applyFitted(_ pixels: [SIMD4<Float>], gain: Float) -> [SIMD4<Float>] {
        guard (0.4...2.5).contains(gain), abs(gain - 1) > 0.025 else { return pixels }
        let scale = SIMD4<Float>(gain, gain, gain, 1)
        return pixels.map { simd_min($0 * scale, SIMD4<Float>(repeating: 1)) }
    }

    public static func apply(_ pixels: [SIMD4<Float>], gain: Float) -> [SIMD4<Float>] {
        guard (0.76...1.3).contains(gain) else { return pixels }
        return applyFitted(pixels, gain: gain)
    }
}
