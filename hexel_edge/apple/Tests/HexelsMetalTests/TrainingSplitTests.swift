import Foundation
import HexelsMetal
import Metal

func testAdaptiveDetailSplitting() throws {
    guard MTLCreateSystemDefaultDevice() != nil else { throw VerificationSkip("Metal is unavailable") }
    let camera = HexelCamera(width: 15, height: 13, intrinsics: [32,32,7,6],
        cameraToWorld: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1])
    let plane: [Float] = [0,0,3, 0,0, 1,0,0,0, 0.5,0.5,0.5, 0,0,0, 0,0,0, 4,log(12)]
    var faint = plane
    faint[2] = 2
    faint[18] = -4.8
    let pixels = (0..<(camera.width * camera.height)).map { i -> SIMD4<Float> in
        let color: Float = i % camera.width < 7 ? 0.3 : 0.7
        return SIMD4(color, color, color, 1)
    }
    let checkpoint = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: checkpoint) }
    // Start one step before the first eligible split without running 2,000
    // unrelated updates. Give both rows nonzero moments in the V1 fixture.
    func fixture(rates: [Float]) throws -> MetalHexelTrainer {
        let header = try JSONSerialization.data(withJSONObject: [
            "schemaVersion": 1, "parameterCount": 40, "step": 1999, "learningRates": rates
        ])
        var length = UInt32(header.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(header)
        let values = plane + faint + [Float](repeating: 0.001, count: 80)
        values.withUnsafeBytes { data.append(contentsOf: $0) }
        try data.write(to: checkpoint)
        return try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
    }
    var rates = [Float](repeating: 0.00001, count: 20)
    rates[0] = 0
    let frozen = try fixture(rates: rates)
    for _ in 0..<2 { try frozen.step(camera: camera, target: pixels, background: .zero, splitDetails: true) }
    try expectEqual(frozen.lastSplitCount, 0)
    rates[0] = rates[1]
    let trainer = try fixture(rates: rates)
    try trainer.step(camera: camera, target: pixels, background: .zero, splitDetails: true)
    try expectEqual(trainer.lastSplitCount, 0)
    try expect(trainer.parameters[38] < -4)
    try trainer.saveCheckpoint(to: checkpoint)
    // Resuming at the scheduled step must still obey opt-in and reject uniform
    // residuals. Opacity alone is not evidence of missing detail.
    let disabled = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
    try disabled.step(camera: camera, target: pixels, background: .zero)
    try expectEqual(disabled.lastSplitCount, 0)
    let flat = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
    try flat.step(camera: camera, target: Array(repeating: SIMD4(1,1,1,1), count: pixels.count),
                  background: .zero, splitDetails: true)
    try expectEqual(flat.lastSplitCount, 0)
    let split = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
    try split.step(camera: camera, target: pixels, background: .zero, splitDetails: true)
    try expectEqual(split.lastDensifiedCount, 1)
    try expectEqual(split.lastSplitCount, 1)
    try expectEqual(split.parameterCount, 40)
    let rows = split.parameters
    try expect(rows[0] < -0.25 && rows[20] > 0.25)
    try expect(rows[3] < 0 && rows[23] < 0)
    try expectEqual(rows[4], rows[24])
    try expectEqual(rows[2], rows[22], accuracy: 0.001)
    try expect(rows[9] < rows[29])
    let opacity = 1 / (1 + exp(-rows[18]))
    try expectEqual(1 - (1 - opacity) * (1 - opacity), 1 / (1 + exp(-trainer.parameters[18])), accuracy: 0.00001)
    let before = try disabled.lossAndGradients(camera: camera, target: pixels, background: .zero).loss
    let after = try split.lossAndGradients(camera: camera, target: pixels, background: .zero).loss
    try expectLessThan(after, before)
    let momentBytes = 2 * split.parameterCount * MemoryLayout<Float>.size
    let original = try Data(contentsOf: checkpoint)
    try expect(original.suffix(momentBytes).contains { $0 != 0 })
    try split.saveCheckpoint(to: checkpoint)
    let saved = try Data(contentsOf: checkpoint)
    try expect(saved.suffix(momentBytes).allSatisfy { $0 == 0 })
    let restored = try MetalHexelTrainer.loadCheckpoint(from: checkpoint)
    try expectEqual(restored.parameters, rows)
    try expectThrows(restored.step(camera: camera, target: pixels, background: .zero, rateScale: .nan))
    try expectEqual(restored.stepCount, 2_001)
    try restored.step(camera: camera, target: pixels, background: .zero, splitDetails: true, rateScale: 0.2)
    try expectEqual(restored.lastSplitCount, 0)
    try split.step(camera: camera, target: pixels, background: .zero)
    let scaled = restored.parameters, full = split.parameters
    for i in rows.indices {
        try expectEqual(scaled[i] - rows[i], 0.2 * (full[i] - rows[i]), accuracy: 0.000001)
    }
}
