import CryptoKit
import Foundation
import HexelsMetal

/// Evaluate a frozen all-view mobile fit. Only camera queries and references
/// come from the paired bundle. The renderer sees the original training set.
func scoreDevice(_ options: Options, original: SceneBundle, output: URL,
                 configuration: TrainingConfiguration) throws {
    guard let path = options.values["resume"], let paired = options.values["evaluation"],
          options.values["long-edge"] != nil else {
        throw HexelsError.invalid("score-device needs --resume, --evaluation and --long-edge")
    }
    let edge = try options.positive("long-edge", default: 0)
    let training = Array(original.frames.indices)
    let dimensions = original.frames.map { frame in
        let scale = min(1, Double(edge) / Double(max(frame.width, frame.height)))
        return [frame.width, frame.height].map { max(1, Int((Double($0) * scale).rounded())) }
    }
    let selection = try JSONSerialization.data(withJSONObject: ["training": training, "dimensions": dimensions],
                                               options: [.sortedKeys])
    let digest = SHA256.hash(data: selection).map { String(format: "%02x", $0) }.joined()
    let trainer = try MetalHexelTrainer.loadCheckpoint(from: URL(fileURLWithPath: path), configuration: configuration)
    guard original.frames.allSatisfy({ $0.split == "train" }), trainer.stepCount > 0,
          trainer.checkpointContext == "edge2:\(original.fingerprint):\(digest)",
          trainer.parameterCount == original.initialParameters.count,
          trainer.learningRates == configuration.learningRates, trainer.visibility == configuration.visibility,
          trainer.photometricLoss == configuration.photometricLoss else {
        throw HexelsError.invalid("Expected an all-view device fit at the saved resolution for this training bundle")
    }

    let evaluation = try SceneBundle(url: URL(fileURLWithPath: paired))
    let held = evaluation.frames.dropFirst(training.count)
    guard !held.isEmpty, held.allSatisfy({ $0.split == "test" }),
          Set(evaluation.frames.map(\.name)).count == evaluation.frames.count,
          original.viewOrder == evaluation.viewOrder, original.initialParameters == evaluation.initialParameters else {
        throw HexelsError.invalid("Expected the original scene with uniquely named test views appended")
    }
    func hash(_ frame: SceneFrame, in scene: SceneBundle) throws -> SHA256.Digest {
        try autoreleasepool {
            let file = scene.url.appendingPathComponent(frame.image)
            return SHA256.hash(data: try Data(contentsOf: file, options: .mappedIfSafe))
        }
    }
    var seen = Set<SHA256.Digest>()
    for (a, b) in zip(original.frames, evaluation.frames) {
        let photo = try hash(a, in: original)
        guard a.name == b.name, a.split == b.split, a.width == b.width, a.height == b.height,
              a.cameraToWorld == b.cameraToWorld, a.intrinsics == b.intrinsics,
              try hash(b, in: evaluation) == photo else {
            throw HexelsError.invalid("Evaluation bundle changed a training image or camera")
        }
        seen.insert(photo)
    }
    for frame in held {
        guard try seen.insert(hash(frame, in: evaluation)).inserted else {
            throw HexelsError.invalid("A test image duplicates a training or test photo")
        }
    }

    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    for guided in [false, true] {
        let mode = guided ? "guided" : "standalone"
        var squared = 0.0, samples = 0, scores = [Double]()
        for (index, frame) in held.enumerated() {
            try autoreleasepool {
                let target = try evaluation.detailImage(for: frame)
                let render = try trainer.renderTiled(camera: frame.camera, background: original.background,
                    target: target, tileEdge: max(frame.width, frame.height) > 1280 ? 512 : 1024,
                    clampForScoring: true, photos: guided ? (original, training) : nil)
                guard let mse = render.rgbMSE, mse.isFinite else { throw HexelsError.gpu("Invalid RGB error") }
                let count = frame.width * frame.height * 3
                samples += count
                squared += mse * Double(count)
                scores.append(-10 * log10(max(mse, 1e-20)))
                try render.image.write(to: output.appendingPathComponent("\(mode)_\(index).png"))
            }
        }
        let result: [String: Any] = ["renderer": mode, "step": trainer.stepCount, "views": held.map(\.name),
            "mean_view_psnr_db": scores.reduce(0, +) / Double(scores.count), "per_view_psnr_db": scores,
            "pooled_psnr_db": -10 * log10(max(squared / Double(samples), 1e-20)),
            "device": trainer.deviceName, "bundle_fingerprint": original.fingerprint]
        try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appendingPathComponent("\(mode).json"), options: .atomic)
        try record(result)
    }
}
