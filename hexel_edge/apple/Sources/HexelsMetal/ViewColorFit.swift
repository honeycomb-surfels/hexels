import Foundation
import simd

/// Fit a regularized first-order color residual per Hexel. One call to
/// advance consumes one training photo. A cancelled pass publishes nothing.
public final class ViewColorFit {
    private struct Observations {
        typealias Vector = SIMD4<Float>
        var directions = simd_float4x4(diagonal: .zero)
        var colors = simd_float4x4(diagonal: .zero)

        mutating func add(_ vote: Vector, direction: SIMD3<Float>) {
            // A large patch in one close photo should not overwhelm all
            // other angles. Give tiny, grazing projections less influence.
            let x = Vector(direction, 1)
            let a = x * (vote.w / (vote.w + 3))
            let b = vote / (vote.w + 3)
            directions += simd_float4x4(a * x.x, a * x.y, a * x.z, a)
            colors += simd_float4x4(b * x.x, b * x.y, b * x.z, b)
        }

        func coefficients() -> simd_float4x4 {
            let mass = directions.columns.3.w
            guard mass > 2 else { return simd_float4x4(diagonal: .zero) }
            let ridge: Float = 0.02 * (1 + mass / 40)
            let prior = Vector(ridge, ridge, ridge, 0.3 * ridge)
            return (colors * (directions + simd_float4x4(diagonal: prior)).inverse).transpose
        }
    }

    private let trainer: MetalHexelTrainer
    private let stream: TrainingStream
    private let background: SIMD3<Float>
    private let gains: [Int: Float]
    private let step: Int
    private var evidence: [Observations]
    private var position = 0
    public let count: Int

    public init(trainer: MetalHexelTrainer, bundle: SceneBundle, training: [Int]) throws {
        guard trainer.stepCount > 0, training.count >= 4, training.count <= bundle.frames.count,
              Set(training).count == training.count, trainer.parameterCount == bundle.initialParameters.count else {
            throw HexelsError.invalid("Color refinement needs a fitted scene and distinct training photos")
        }
        let cells = trainer.parameterCount / 20
        guard cells <= 150_000 else { throw HexelsError.resourceLimit("Too many Hexels for view color refinement") }
        // Bound work on externally prepared rolls while covering the entire path.
        count = min(training.count, 256)
        guard training.allSatisfy({ bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train" }) else {
            throw HexelsError.invalid("Color refinement requires training cameras")
        }
        let n = count
        let selected = (0..<n).map { training[$0 * (training.count - 1) / (n - 1)] }
        self.trainer = trainer
        stream = try TrainingStream(bundle: bundle, order: selected, longEdge: 640)
        background = bundle.background
        gains = trainer.displayGains
        step = trainer.stepCount
        evidence = Array(repeating: Observations(), count: cells)
    }

    /// Returns the number of completed views. Only one pass may use a trainer at a time.
    @discardableResult public func advance() throws -> Int {
        try Task.checkCancellation()
        guard trainer.stepCount == step, position < count else {
            throw HexelsError.invalid("The fitted model changed or its color pass already finished")
        }
        let sample = try stream.sample(step: position, prefetch: false)
        let gain = gains[sample.frameIndex] ?? 1
        let target = TrainingExposure.applyFitted(sample.pixels, gain: gain)
        let camera = sample.camera
        try trainer.observeColors(camera: camera, target: target, background: background,
                                  reserved: evidence.count * MemoryLayout<Observations>.stride) { parameters, votes in
            for i in evidence.indices where votes[i].w >= 0.01 {
                let j = i * 20
                let center = SIMD3(parameters[j], parameters[j+1], parameters[j+2])
                let delta = camera.origin - center
                guard simd_length_squared(delta) > 1e-12 else { continue }
                evidence[i].add(votes[i], direction: simd_normalize(delta))
            }
        }
        position += 1
        if position == count {
            var coefficients = [SIMD4<Float16>]()
            coefficients.reserveCapacity(evidence.count * 3)
            for i in evidence.indices {
                if i.isMultiple(of: 4096) { try Task.checkCancellation() }
                let solution = evidence[i].coefficients()
                for c in 0..<3 {
                    let row = solution[c]
                    let valid = row.x.isFinite && row.y.isFinite && row.z.isFinite && row.w.isFinite
                    coefficients.append(valid && simd_reduce_max(abs(row)) < 32 ? SIMD4<Float16>(row) : .zero)
                }
            }
            try trainer.installViewColors(coefficients)
            evidence.removeAll()
        }
        return position
    }
}
