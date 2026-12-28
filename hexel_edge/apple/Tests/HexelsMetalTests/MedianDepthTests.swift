import Foundation
import Metal
import HexelsMetal

func testMetalMedianDepthCrossing() throws {
    guard MTLCreateSystemDefaultDevice() != nil else {
        throw VerificationSkip("A physical Metal device is required for GPU verification")
    }
    func plane(depth: Float, opacity: Float) -> [Float] {
        [0, 0, depth, log(0.25), log(0.25), 1, 0, 0, 0,
         0.5, 0.5, 0.5, 0, 0, 0, 0, 0, 0, log(opacity / (1 - opacity)), log(24)]
    }
    let reference = ReferenceCamera(width: 3, height: 3, fx: 2, fy: 2, cx: 1, cy: 1, origin: .zero)
    let camera = HexelCamera(width: 3, height: 3, intrinsics: reference.intrinsics,
                            cameraToWorld: reference.cameraToWorld)
    for (nearOpacity, expectedDepth): (Float, Float) in [(0.25, 3), (0.8, 2)] {
        // Submit the farther plane first to exercise center-depth sorting.
        let input = plane(depth: 3, opacity: 0.5) + plane(depth: 2, opacity: nearOpacity)
        let trainer = try MetalHexelTrainer(parameters: input,
                                            configuration: TrainingConfiguration(visibility: .publishedV1))
        let depth = try trainer.renderMedianDepth(camera: camera)
        let rgba = try trainer.render(camera: camera, background: .zero)
        try expectEqual(depth.count, 9)
        try expectEqual(depth[0], .zero)
        try expectEqual(depth[4].x, expectedDepth, accuracy: 1e-5)
        try expectEqual(depth[4].y, 1 - (1 - nearOpacity) * 0.5, accuracy: 1e-5)
        for (sample, color) in zip(depth, rgba) {
            try expectEqual(sample.y, color.w, accuracy: 1e-7)
        }
    }
}
