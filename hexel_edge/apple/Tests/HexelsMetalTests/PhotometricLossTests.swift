import Foundation
import HexelsMetal
import Metal

private func referencePhotometricLoss(_ prediction: [SIMD4<Double>], _ target: [SIMD4<Double>],
                                      width: Int, height: Int, smooth: Bool) -> Double {
    let gaussian = (-5...5).map { exp(-Double($0 * $0) / 4.5) }
    let denominator = pow(gaussian.reduce(0, +), 2)
    var total = 0.0
    for row in 0..<height {
        for column in 0..<width {
            for channel in 0..<3 {
                var a = 0.0, b = 0.0, aa = 0.0, bb = 0.0, ab = 0.0
                for dy in -5...5 where (0..<height).contains(row + dy) {
                    for dx in -5...5 where (0..<width).contains(column + dx) {
                        let index = (row + dy) * width + column + dx
                        let x = prediction[index][channel], y = target[index][channel]
                        let weight = gaussian[dy + 5] * gaussian[dx + 5] / denominator
                        a += weight * x; b += weight * y
                        aa += weight * x * x; bb += weight * y * y; ab += weight * x * y
                    }
                }
                let luminance = (2 * a * b + 0.0001) / (a * a + b * b + 0.0001)
                let contrast = (2 * (ab - a * b) + 0.0009) / (aa + bb - a*a - b*b + 0.0009)
                let index = row * width + column
                let delta = prediction[index][channel] - target[index][channel]
                let error = smooth ? sqrt(delta * delta + 0.0025) - 0.05 : abs(delta)
                total += 0.8 * error + 0.2 * (1 - luminance * contrast)
            }
        }
    }
    return total / Double(3 * width * height)
}

func testPublishedPhotometricLossMatchesReference() throws {
    guard MTLCreateSystemDefaultDevice() != nil else { throw VerificationSkip("Metal is unavailable") }
    let reference = ReferenceCamera()
    let camera = HexelCamera(width: reference.width, height: reference.height, intrinsics: reference.intrinsics,
                             cameraToWorld: reference.cameraToWorld)
    let parameters = IndependentReference.fixture()
    let target = IndependentReference.target(camera: reference)
    let configuration = TrainingConfiguration(photometricLoss: .publishedV1)
    let engine = try MetalHexelTrainer(parameters: parameters.map(Float.init), configuration: configuration)
    let required = TrainingConfiguration.estimatedBaseBytes(parameterCount: engine.parameterCount,
        pixelCount: target.count, loss: .publishedV1)
    try expectEqual(required, 24 * parameters.count + 224 * target.count)
    try expectEqual(TrainingConfiguration.estimatedBaseBytes(parameterCount: 20, pixelCount: .max,
        loss: .publishedV1), Int.max)
    let tooSmall = try MetalHexelTrainer(parameters: parameters.map(Float.init),
        configuration: TrainingConfiguration(maxWorkingSetBytes: required, photometricLoss: .publishedV1))
    try expectThrows(try tooSmall.lossAndGradients(camera: camera,
        target: target.map { SIMD4<Float>($0) }, background: .zero))
    for smooth in [false, true] {
        let actual = try engine.lossAndGradients(camera: camera, target: target.map { SIMD4<Float>($0) },
                                                 background: SIMD3<Float>(IndependentReference.background), smoothLoss: smooth)
        func loss(_ parameters: [Double]) -> Double {
            let rendered = IndependentReference.render(parameters: parameters, camera: reference)
            return referencePhotometricLoss(rendered, target, width: camera.width, height: camera.height, smooth: smooth)
        }
        try expectEqual(Double(actual.loss), loss(parameters), accuracy: 8e-6)
        let epsilon = 1e-5
        for index in [0, 3, 9, 13, 18, 19] {
            var left = parameters, right = parameters
            left[index] -= epsilon; right[index] += epsilon
            let expected = (loss(right) - loss(left)) / (2 * epsilon)
            try expectEqual(Double(actual.gradients[index]), expected, accuracy: 4e-5)
        }
    }
    var gains = Dictionary(uniqueKeysWithValues: (0..<40).map { ($0, Float(1)) })
    for i in 0..<3 { gains[i] = 1.6 }
    try expect(!TrainingExposure.needsCalibration(gains), "Sparse outliers changed the calibration")
    gains[3] = 0.6
    try expect(TrainingExposure.needsCalibration(gains), "Missed consistent exposure shifts")

    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: directory) }
    let url = directory.appendingPathComponent("state.hexstate")
    try engine.saveCheckpoint(to: url)
    try expectEqual(try MetalHexelTrainer.loadCheckpoint(from: url).photometricLoss, .publishedV1)
}
