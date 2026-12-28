import CoreGraphics
import Foundation
import HexelsMetal

func testPhotoCalibration() throws {
    try testPhotoAdjustment()
    let wide = PhotoCalibration.focal(width: 640, height: 480, equivalent35mm: nil)
    try expectEqual(wide.fromEXIF, false)
    try expectEqual(wide.pixels, 480)
    try expectEqual(PhotoCalibration.focal(width: 480, height: 640, equivalent35mm: .nan).pixels, wide.pixels)
    let exif = PhotoCalibration.focal(width: 640, height: 480, equivalent35mm: 24)
    try expectEqual(exif.fromEXIF, true)
    try expectEqual(exif.pixels, 24 * 800 / sqrt(Float(36 * 36 + 24 * 24)), accuracy: 1e-4)
    try expectEqual(try PhotoCalibration.shouldRefine(missing: 42, supplied: 0), true)
    try expectEqual(try PhotoCalibration.shouldRefine(missing: 0, supplied: 42), false)
    try expectEqual(try PhotoCalibration.shouldRefine(missing: 0, supplied: 0), false)
    try expectThrows(try PhotoCalibration.shouldRefine(missing: 41, supplied: 1))

    let identity: [Float] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    let camera = HexelCamera(width: 640, height: 480, intrinsics: [500, 510, 319.5, 239.5], cameraToWorld: identity)
    let secondLens = HexelCamera(width: 320, height: 240, intrinsics: [250, 250, 159.5, 119.5], cameraToWorld: identity)
    let supported = Array(repeating: camera, count: 4)
    try PhotoCalibration.validateFit(cameras: supported, meanReprojectionError: 0.65)
    try expectThrows(try PhotoCalibration.validateFit(cameras: supported + [secondLens], meanReprojectionError: 0.65))
    try expectThrows(try PhotoCalibration.validateFit(cameras: supported, meanReprojectionError: 2.5))
    let distorted = HexelCamera(width: 640, height: 480, intrinsics: [500, 850, 320, 240], cameraToWorld: identity)
    try expectThrows(try PhotoCalibration.validateFit(cameras: Array(repeating: distorted, count: 4), meanReprojectionError: 0.65))
}

/// A short section of a level walk is registered against the opposite wall.
func testWalkingTrajectory() throws {
    func path(reversed: Range<Int>, shifted: Bool = true, linear: Bool = false) -> [HexelCamera] {
        (0..<60).map { i in
            let flipped = reversed.contains(i)
            let sign: Float = flipped ? -1 : 1
            let x = Float(i) / 10
            let z: Float = linear ? 0 : 0.4 * sin(x)
            let jump: Float = flipped && shifted ? 12 : 0
            return HexelCamera(width: 640, height: 480, intrinsics: [500, 500, 320, 240],
                cameraToWorld: [sign, 0, 0, sign * x + jump, 0, 1, 0, 1, 0, 0, sign, sign * z, 0, 0, 0, 1])
        }
    }
    let input = path(reversed: 20..<30)
    let result = try requireValue(WalkingTrajectory.correct(input))
    try expectEqual(result.reversedCount, 10)
    try expectEqual(result.jumpCount, 2)
    for i in input.indices {
        try expectEqual(result.cameras[i].cameraToWorld[0], 1, accuracy: 1e-4)
        try expectEqual(result.cameras[i].cameraToWorld[3], Float(i)/10, accuracy: 0.001)
        try expectEqual(result.cameras[i].intrinsics, input[i].intrinsics)
        if !(20..<30).contains(i) { try expectEqual(result.cameras[i].cameraToWorld, input[i].cameraToWorld) }
    }
    for other in [path(reversed: 0..<0), path(reversed: 50..<60), path(reversed: 4..<10),
                  path(reversed: 20..<30, linear: true), Array(input.prefix(20))] {
        let unchanged = try WalkingTrajectory.correct(other)
        try expect(unchanged == nil)
    }
}

/// Two textured planes move by 2 and 4 pixels per view. One initial camera
/// has an erroneous pitch. Registration must keep the supplied lens fixed.
private func testPhotoAdjustment() throws {
    let width = 360, height = 240
    let poses = (0..<12).map { i -> HexelCamera in
        let pitch: Float = i == 5 ? 0.012 : 0
        return HexelCamera(width: width, height: height, intrinsics: [200, 200, 179.5, 119.5],
            cameraToWorld: [1, 0, 0, Float(i) * 0.04, 0, cos(pitch), -sin(pitch), 0,
                            0, sin(pitch), cos(pitch), 0, 0, 0, 0, 1])
    }
    var rng: UInt64 = 91845
    let texture = (0..<((width + 48) * height)).map { _ -> UInt8 in
        rng = rng &* 6364136223846793005 &+ 1
        return UInt8(rng >> 56)
    }
    func render(_ i: Int, blank: Bool = false) throws -> CGImage {
        var bytes = [UInt8]()
        for y in 0..<height {
            let offset = y * (width + 48) + i * (y < height / 2 ? 2 : 4)
            bytes += texture[offset..<offset + width]
        }
        if blank { bytes = Array(repeating: 32, count: bytes.count) }
        let provider = try requireValue(CGDataProvider(data: Data(bytes) as CFData))
        return try requireValue(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
            bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: [], provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }
    func image(_ i: Int) throws -> CGImage { try render(i) }
    let result = try requireValue(PhotoAdjustment.refine(cameras: poses, image: image))
    try expectLessThan(abs(result[5].cameraToWorld[6]), 0.006)
    try expectEqual(result.map(\.intrinsics), poses.map(\.intrinsics))
    let tracked = try requireValue(PhotoAdjustment.refine(cameras: poses, preserveTrackingFrame: true, image: image))
    try expectLessThan(abs(tracked[5].cameraToWorld[6]), 0.006)
    try expectEqual(tracked.map(\.intrinsics), poses.map(\.intrinsics))
    // The LiDAR samples and reserved cameras remain in the original metric frame.
    func spread(_ cameras: [HexelCamera]) -> Float {
        var sum: Float = 0
        for axis in [3, 7, 11] {
            let values = cameras.map { $0.cameraToWorld[axis] }
            let mean = values.reduce(0, +) / Float(cameras.count)
            for v in values { sum += (v - mean) * (v - mean) }
        }
        return sum
    }
    for axis in [3, 7, 11] {
        try expectEqual(tracked.map { $0.cameraToWorld[axis] }.reduce(0, +),
                        poses.map { $0.cameraToWorld[axis] }.reduce(0, +), accuracy: 1e-5)
    }
    try expectEqual(spread(tracked), spread(poses), accuracy: 1e-5)
    let stationary = try PhotoAdjustment.refine(cameras: Array(repeating: poses[0], count: 12), image: image)
    try expect(stationary == nil)
    try expectThrows(try PhotoAdjustment.refine(cameras: poses, checkResources: { throw CancellationError() }, image: image))

    // Motion along the epipolar line is invisible to an image-pair check.
    // A confident neighboring depth map makes this translation observable,
    // even with a featureless frame elsewhere in the training sequence.
    var shifted = poses
    var shiftedTransform = poses[4].cameraToWorld
    shiftedTransform[3] = poses[5].cameraToWorld[3] + 0.025
    shifted[5] = HexelCamera(width: width, height: height, intrinsics: poses[5].intrinsics,
                             cameraToWorld: shiftedTransform)
    let meters = [Float](repeating: 4, count: 2700) + [Float](repeating: 2, count: 2700)
    let measured = try CaptureDepthMap(width: 90, height: 60, meters: meters,
                                       confidence: Array(repeating: 2, count: meters.count))
    let unreliable = try CaptureDepthMap(width: 90, height: 60, meters: meters,
                                         confidence: Array(repeating: 0, count: meters.count))
    func partial(_ i: Int) throws -> CGImage {
        try render(i, blank: i == 8)
    }
    var corrected = 0
    let local = try requireValue(PhotoAdjustment.refine(cameras: shifted, preserveTrackingFrame: true,
        trainingDepth: { $0 == 5 ? nil : measured }, didRefineWithDepth: { corrected = $0 }, image: partial))
    try expectEqual(corrected, 1)
    try expectEqual(local.map(\.intrinsics), shifted.map(\.intrinsics))
    try expectEqual(local[5].cameraToWorld[3], 0.2, accuracy: 0.002)
    for i in shifted.indices where i != 5 {
        try expectEqual(local[i].cameraToWorld, shifted[i].cameraToWorld)
    }
    let weak = try PhotoAdjustment.refine(cameras: shifted, preserveTrackingFrame: true,
        trainingDepth: { $0 == 4 ? measured : unreliable }, image: partial)
    try expect(weak == nil)
}
