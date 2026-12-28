import Foundation
import HexelsMetal
import simd

private func stereoFixture(origin: SIMD3<Float>, yaw: Float = 0, flat: Bool = false,
                           steppedPlane: SIMD3<Float>? = nil) throws -> CaptureView {
    let width = 192, height = 112
    let focal: Float = 144
    let principal = SIMD2<Float>(95.5, 55.5)
    let rotation = simd_float3x3(simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0)))
    let world = simd_float4x4(columns: (SIMD4(rotation.columns.0, 0), SIMD4(rotation.columns.1, 0),
                                      SIMD4(rotation.columns.2, 0), SIMD4(origin, 1)))
    let camera = HexelCamera(width: width, height: height, intrinsics: [focal, focal, principal.x, principal.y],
                            cameraToWorld: CaptureGeometry.rowMajor(world))
    var rgba = [UInt8]()
    rgba.reserveCapacity(width * height * 4)
    for y in 0..<height {
        for x in 0..<width {
            let ray = rotation * SIMD3((Float(x) - principal.x) / focal, (Float(y) - principal.y) / focal, 1)
            let n = steppedPlane ?? SIMD3(0, 0, 1)
            let distance: Float = steppedPlane != nil && ray.y > 0 ? 1.55 : 2
            let point = origin + (distance - simd_dot(n, origin)) / simd_dot(n, ray) * ray
            let fine = 24 * sin(23 * point.x + 17 * point.y)
            let coarse = 29 * cos(8 * point.x - 13 * point.y)
            let mixed = 42 * sin(31 * point.y - 19 * point.x) * cos(13 * point.x + 27 * point.y)
            let gray = UInt8(flat ? 128 : max(0, min(255, 128 + fine + coarse + mixed)))
            rgba += [gray, gray, gray, 255]
        }
    }
    return try CaptureView(camera: camera, color: CaptureColorImage(width: width, height: height, rgba: rgba))
}

func testStereoRecoversTexturedPlane() throws {
    let first = try stereoFixture(origin: .zero)
    let second = try stereoFixture(origin: SIMD3(0.23, 0.025, 0.012), yaw: 0.075)
    let options = CaptureStereoOptions(proxyLongEdge: 192, minimumDepth: 0.8, maximumDepth: 4)
    let result = try CaptureStereo.measure(first: first, second: second, maxSamples: 1_000, options: options)
    try expectGreaterThan(result.samples.count, 900, "Reliable sampling should use the requested seed budget")
    try expectLessThan(result.samples.count, 1_001)
    try expectGreaterThan(result.consistentPixels, 5_000)
    try expectGreaterThan(result.reliablePixels, result.samples.count)
    try expectLessThan(result.estimatedScratchBytes, 5 * 1024 * 1024)
    let depths = result.samples.map { abs($0.position.z - 2) }.sorted()
    try expectLessThan(depths[depths.count / 2], 0.045)
    try expectLessThan(depths[9 * depths.count / 10], 0.13)
    let meters = [Float](repeating: 0.5, count: 32 * 24)
    let foreground = try CaptureDepthMap(width: 32, height: 24, meters: meters,
                                         confidence: [UInt8](repeating: 2, count: meters.count))
    let unknown = try CaptureDepthMap(width: 32, height: 24, meters: meters,
                                      confidence: [UInt8](repeating: 0, count: meters.count))
    let occluded = try CaptureStereo.measure(first: first, second: second, maxSamples: 1_000, options: options,
                                            secondDepth: foreground)
    let holes = try CaptureStereo.measure(first: first, second: second, maxSamples: 1_000, options: options,
                                         firstDepth: unknown)
    try expect(occluded.samples.isEmpty, "A confident foreground must veto matches behind it")
    try expectEqual(holes.samples.count, result.samples.count, "Missing LiDAR coverage should still admit valid RGB matching")
    try expectGreaterThan(result.samples.filter { $0.normal.z < -0.9 }.count, result.samples.count / 2)
    var seeds = try CaptureSeedAccumulator(voxelSize: 0.05, maxCells: 1_000)
    try seeds.add(result.samples)
    try expectEqual(try seeds.parameters().count, seeds.cellCount * 20)

    let plane = SIMD3<Float>(0.55, -0.28, 1)
    let left = try stereoFixture(origin: .zero, steppedPlane: plane)
    let right = try stereoFixture(origin: SIMD3(0.24, 0, 0), steppedPlane: plane)
    let angled = try CaptureStereo.measure(first: left, second: right, maxSamples: 2_000, options: options)
    let expected = -simd_normalize(plane)
    let edge = angled.samples.filter { abs($0.position.y) < 6 * $0.position.z / 144 }
    for group in [angled.samples, edge] {
        try expectGreaterThan(group.count, 60)
        let agreement = group.map { simd_dot($0.normal, expected) }.sorted()
        try expectGreaterThan(agreement[group.count / 2], 0.96)
        try expect(group.allSatisfy { abs(simd_length($0.normal) - 1) < 1e-5 })
    }
}

func testStereoRejectsAmbiguousAndBudgetInvalidInputs() throws {
    let first = try stereoFixture(origin: .zero, flat: true)
    let second = try stereoFixture(origin: SIMD3(0.22, 0, 0), flat: true)
    let rotation = try stereoFixture(origin: .zero, yaw: 0.2, flat: true)
    let forward = try stereoFixture(origin: SIMD3(0, 0, 0.24), flat: true)
    let pairs = try CaptureStereo.pairs(cameras: [first.camera, rotation.camera, forward.camera], maxPairs: 2)
    try expect(pairs.isEmpty, "Rotation and forward motion do not form a stable lateral stereo pair")
    let measurable = try CaptureStereo.pairs(cameras: [first.camera, second.camera], maxPairs: 2)
    try expectEqual(measurable.count, 1)
    let estimate = try CaptureStereo.measure(first: first, second: second, maxSamples: 200)
    try expectGreaterThan(estimate.overlappingPixels, 0)
    try expectEqual(estimate.consistentPixels, 0, "Flat images cannot constrain disparity")
    try expect(estimate.samples.isEmpty)
    try expectThrows(try CaptureStereo.measure(first: first, second: second, maxSamples: 50_001))
    try expectThrows(try CaptureStereo.measure(first: first, second: second, maxSamples: 10,
                                                options: CaptureStereoOptions(proxyLongEdge: 4_096)))
}

func testStereoLargeSceneAndPartialDisparityBlocks() throws {
    let first = try stereoFixture(origin: .zero)
    let second = try stereoFixture(origin: SIMD3(0.22, 0, 0))
    let cameras = (0..<2_048).map { index in
        var pose = first.camera.cameraToWorld
        pose[3] = Float(index) * 0.01
        return HexelCamera(width: first.camera.width, height: first.camera.height,
                           intrinsics: first.camera.intrinsics, cameraToWorld: pose)
    }
    let pairs = try CaptureStereo.pairs(cameras: cameras, maxPairs: 48)
    let keys = pairs.map { min($0.first, $0.second) * cameras.count + max($0.first, $0.second) }
    try expectEqual(pairs.count, 48)
    try expectEqual(Set(keys).count, 48)
    try expect(pairs.contains { $0.first > 2_000 }, "Include the end of long trajectories")
    try expectThrows(try CaptureStereo.pairs(cameras: cameras + [second.camera], maxPairs: 48))

    // Check both sides of the SIMD block boundary on a plane at z = 2.
    for count in [16, 17, 31, 32, 33, 95, 96] {
        let options = CaptureStereoOptions(proxyLongEdge: 192, maxDisparities: count, minimumDepth: 0.25, maximumDepth: 4)
        let result = try CaptureStereo.measure(first: first, second: second, maxSamples: 500, options: options)
        try expectEqual(result.testedDisparities, count)
        try expectGreaterThan(result.samples.filter { abs($0.position.z - 2) < 0.05 }.count, 350)
    }
}
