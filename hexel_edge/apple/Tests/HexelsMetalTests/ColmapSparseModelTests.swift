import Foundation
import HexelsMetal
import simd

private extension Data {
    mutating func appendLE<T: FixedWidthInteger>(_ value: T) {
        var littleEndian = value.littleEndian
        Swift.withUnsafeBytes(of: &littleEndian) { append(contentsOf: $0) }
    }

    mutating func appendDoubles(_ values: [Double]) {
        for value in values { appendLE(value.bitPattern) }
    }
}

func testColmapSparseModelBinary() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: directory) }

    let camerasURL = directory.appendingPathComponent("cameras.bin")
    let imagesURL = directory.appendingPathComponent("images.bin")
    let pointsURL = directory.appendingPathComponent("points3D.bin")
    var cameras = Data()
    cameras.appendLE(UInt64(2))
    cameras.appendLE(UInt32(7))
    cameras.appendLE(Int32(1))
    cameras.appendLE(UInt64(640))
    cameras.appendLE(UInt64(480))
    cameras.appendDoubles([500, 510, 320.5, 240.5])
    cameras.appendLE(UInt32(8))
    cameras.appendLE(Int32(0))
    cameras.appendLE(UInt64(320))
    cameras.appendLE(UInt64(240))
    cameras.appendDoubles([250, 159.5, 119.5])
    try cameras.write(to: camerasURL)

    func image(_ id: UInt32, _ filename: String, cameraID: UInt32, pose: [Double], pointIDs: [Int64]) -> Data {
        var record = Data()
        record.appendLE(id)
        record.appendDoubles(pose)
        record.appendLE(cameraID)
        record.append(contentsOf: filename.utf8)
        record.append(0)
        record.appendLE(UInt64(pointIDs.count))
        for pointID in pointIDs {
            record.appendDoubles([123.5, 97.5])
            record.appendLE(pointID)
        }
        return record
    }

    let quarterTurn = sqrt(0.5)
    func imageFile(firstName: String = "a.png") -> Data {
        var records = Data()
        records.appendLE(UInt64(2))
        records.append(image(42, "b.png", cameraID: 8, pose: [1, 0, 0, 0, 0, 0, 0], pointIDs: [100, 101]))
        records.append(image(17, firstName, cameraID: 7,
                             pose: [quarterTurn, 0, 0, quarterTurn, 1, 2, 3], pointIDs: [-1, 100, 100]))
        return records
    }
    try imageFile().write(to: imagesURL)

    func point(_ id: UInt64, tracks: [(imageID: UInt32, observation: UInt32)],
               depth: Double = 4, error: Double = 0.125) -> Data {
        var record = Data()
        record.appendLE(id)
        record.appendDoubles([1, 2, depth])
        record.append(contentsOf: [0, 128, 255])
        record.appendDoubles([error])
        record.appendLE(UInt64(tracks.count))
        for (imageID, observation) in tracks {
            record.appendLE(imageID)
            record.appendLE(observation)
        }
        return record
    }

    func pointFile(secondImageID: UInt32 = 42, secondImageObservation: UInt32 = 0) -> Data {
        var records = Data()
        records.appendLE(UInt64(2))
        records.append(point(100, tracks: [(17, 1), (17, 2), (secondImageID, secondImageObservation)]))
        records.append(point(101, tracks: [(42, 1)]))
        return records
    }
    try pointFile().write(to: pointsURL)

    let model = try ColmapSparseModel(directory: directory)
    try expectEqual(model.views.map(\.name), ["a.png", "b.png"])
    try expectEqual(model.views.map(\.imageID), [17, 42])
    try expectEqual(model.views.map(\.observations), [2, 2])
    let multiLens = try ColmapSparseModel(directory: directory, refineSelfCalibration: true)
    try expect(!multiLens.refinedSelfCalibration)
    try expectEqual(multiLens.views.map(\.camera.intrinsics), model.views.map(\.camera.intrinsics))
    let view = model.views[0]
    try expectEqual(view.camera.intrinsics, [500, 510, 320, 240])
    try expectEqual(view.camera.width, 640)
    try expectEqual(view.camera.height, 480)
    try expectEqual(model.views[1].camera.intrinsics, [250, 250, 159, 119])
    let expectedTransform: [Float] = [0, 1, 0, -2, -1, 0, 0, 1, 0, 0, 1, -3, 0, 0, 0, 1]
    for (value, expected) in zip(view.camera.cameraToWorld, expectedTransform) {
        try expectEqual(value, expected, accuracy: 1e-6)
    }
    try expectEqual(model.points.count, 1)
    let seed = model.points[0]
    try expectEqual(seed.position, SIMD3(1, 2, 4))
    try expectEqual(seed.color, SIMD3(0, 128.0 / 255.0, 1))
    try expectEqual(seed.reprojectionError, 0.125)
    try expectEqual(seed.trackLength, 3)
    let priors = try model.cameraFacingPriors(maxSamples: 100)
    try expectEqual(priors.count, 1)
    try expectEqual(priors[0].color, seed.color)
    // Its first supporting camera is at (-2, 1, -3).
    try expectEqual(priors[0].normal.z, -7 / sqrt(Float(59)), accuracy: 1e-6)
    try expectThrows(try model.cameraFacingPriors(maxSamples: 50_001))

    for (depth, error) in [(1e8, 0.1), (Double.nan, 1), (4, -1), (4, Double.greatestFiniteMagnitude)] {
        var mixed = Data()
        mixed.appendLE(UInt64(2))
        mixed.append(point(100, tracks: [(17, 1), (42, 0)], depth: depth, error: error))
        mixed.append(point(101, tracks: [(17, 2), (42, 1)]))
        try mixed.write(to: pointsURL)
        let filtered = try ColmapSparseModel(directory: directory)
        try expectEqual(filtered.points.count, 1)
        try expectEqual(filtered.points[0].position, seed.position)
    }
    var unusable = Data()
    unusable.appendLE(UInt64(1))
    unusable.append(point(100, tracks: [(17, 1), (42, 0)], error: -1))
    try unusable.write(to: pointsURL)
    try expectThrows(try ColmapSparseModel(directory: directory))

    try Data(pointFile().dropLast()).write(to: pointsURL)
    try expectThrows(try ColmapSparseModel(directory: directory))
    try pointFile(secondImageID: 99).write(to: pointsURL)
    try expectThrows(try ColmapSparseModel(directory: directory))
    try pointFile(secondImageObservation: 99).write(to: pointsURL)
    try expectThrows(try ColmapSparseModel(directory: directory))
    try pointFile().write(to: pointsURL)
    try imageFile(firstName: "../outside.png").write(to: imagesURL)
    try expectThrows(try ColmapSparseModel(directory: directory))
}

/// A single lens sees the same points at several distinct depths. One stored
/// rotation is slightly off. No photos or camera priors are used for the fix.
func testColmapTrackRefinement() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: directory) }
    let count = 10
    var lens = Data()
    lens.appendLE(UInt64(1))
    lens.appendLE(UInt32(1))
    lens.appendLE(Int32(1))
    lens.appendLE(UInt64(640))
    lens.appendLE(UInt64(480))
    lens.appendDoubles([501, 499, 320.5, 240.5])
    try lens.write(to: directory.appendingPathComponent("cameras.bin"))

    let points = (0..<64).map { i -> SIMD3<Double> in
        let x = (Double(i % 8) - 3.5) * 0.23
        let y = (Double(i / 8) - 3.5) * 0.19
        return SIMD3(x, y, 3.0 + Double(i % 5) * 0.5)
    }
    var tracks = Data()
    tracks.appendLE(UInt64(points.count))
    for (i, p) in points.enumerated() {
        tracks.appendLE(UInt64(i + 1))
        tracks.appendDoubles([p.x, p.y, p.z + 0.15])
        tracks.append(contentsOf: [35, 70, 150])
        tracks.appendDoubles([0.4])
        tracks.appendLE(UInt64(count))
        for j in 1...count {
            tracks.appendLE(UInt32(j))
            tracks.appendLE(UInt32(i))
        }
    }
    try tracks.write(to: directory.appendingPathComponent("points3D.bin"))
    func writeImages(collapsed: Bool) throws {
        var images = Data()
        images.appendLE(UInt64(count))
        for i in 0..<count {
            let t = collapsed ? 0 : Double(i) - 4.5
            let c = SIMD3(0.10 * t, 0.18 * sin(t), 0.20 * cos(t))
            let truth = simd_quatd(angle: 0.10 * t, axis: SIMD3(0, 1, 0))
            let pose = simd_quatd(angle: i == 3 ? 0.004 : 0, axis: SIMD3(1, 0, 0)) * truth
            let offset = -pose.act(c)
            images.appendLE(UInt32(i + 1))
            images.appendDoubles([pose.real, pose.imag.x, pose.imag.y, pose.imag.z, offset.x, offset.y, offset.z])
            images.appendLE(UInt32(1))
            images.append(contentsOf: "\(i).jpg".utf8)
            images.append(0)
            images.appendLE(UInt64(points.count))
            for (j, p) in points.enumerated() {
                let q = truth.act(p - c)
                images.appendDoubles([320.5 + 500 * q.x / q.z, 240.5 + 500 * q.y / q.z])
                images.appendLE(Int64(j + 1))
            }
        }
        try images.write(to: directory.appendingPathComponent("images.bin"))
    }
    try writeImages(collapsed: false)
    let original = try ColmapSparseModel(directory: directory)
    let adjusted = try ColmapSparseModel(directory: directory, refineSelfCalibration: true)
    try expect(!original.refinedSelfCalibration && adjusted.refinedSelfCalibration)
    try expectEqual(adjusted.views.map(\.name), original.views.map(\.name))
    try expectEqual(adjusted.points.map(\.color), original.points.map(\.color))
    let focal = adjusted.views[0].camera.intrinsics
    try expectEqual(Array(focal.suffix(2)), [320, 240])
    try expectLessThan(abs(focal[0] - 500), 1)
    try expectLessThan(abs(focal[1] - 500), 1)
    try expectLessThan(abs(adjusted.views[3].camera.cameraToWorld[6]), 0.001)
    try expectLessThan(abs(adjusted.points[0].position.z - 3), 0.05)
    try expect(adjusted.points.allSatisfy { $0.reprojectionError < 0.2 })
    do {
        _ = try ColmapSparseModel(directory: directory, refineSelfCalibration: true) { throw CancellationError() }
        throw VerificationFailure(description: "Refinement ignored cancellation")
    } catch is CancellationError {}

    try writeImages(collapsed: true)
    let degenerate = try ColmapSparseModel(directory: directory)
    let preserved = try ColmapSparseModel(directory: directory, refineSelfCalibration: true)
    try expect(!preserved.refinedSelfCalibration)
    try expectEqual(preserved.views.map(\.camera.cameraToWorld), degenerate.views.map(\.camera.cameraToWorld))
    try expectEqual(preserved.points.map(\.position), degenerate.points.map(\.position))
}
