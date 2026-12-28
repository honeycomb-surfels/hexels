import HexelsMetal

/// Three observed pixels cover half a cell. Preserve the diagonal boundary
/// without constructing a surface across the unobserved fourth corner.
func testObservedSurfaceTetrahedra() throws {
    let camera = HexelCamera(width: 2, height: 2, intrinsics: [2.5, 2.5, 0, 0],
                             cameraToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    let sample = SIMD2<Float>(2.5, 1)
    let view = try V1DepthView(camera: camera, depthAlpha: [sample, sample, .zero, sample])
    let surface = try V1SurfaceFusion.fuse(views: [view], voxelSize: 1).surface
    try expectGreaterThan(surface.triangles.count, 0)
    try expect(surface.vertices.allSatisfy { $0.x >= $0.y && abs($0.z - 2.5) < 1e-6 })

    let isolated = try V1DepthView(camera: camera, depthAlpha: [sample, .zero, .zero, .zero])
    try expectThrows(try V1SurfaceFusion.fuse(views: [isolated], voxelSize: 1))

    let many = Array(repeating: view, count: 160)
    let large = try V1SurfaceFusion.fuse(views: many, voxelSize: 1)
    try expectEqual(large.integratedViews, many.count)
    try expectThrows(try V1SurfaceFusion.fuse(views: many + [view], voxelSize: 1))
    try testDenseSurfaceSupport()
}

/// The larger plane survives component filtering. The detached patch has
/// a different color so a stale vertex index is observable after compaction.
private func testDenseSurfaceSupport() throws {
    let camera = HexelCamera(width: 80, height: 64, intrinsics: [27, 27, 40, 32],
                             cameraToWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    var depths = [SIMD2<Float>](repeating: .zero, count: camera.width * camera.height)
    var colors = [SIMD4<Float>](repeating: SIMD4(1, 0, 0, 1), count: depths.count)
    for i in depths.indices {
        let x = i % camera.width, y = i / camera.width
        if x >= 20 {
            depths[i] = SIMD2(2.137, 1)
            colors[i] = SIMD4(0, 1, 0, 1)
        } else if (4...6).contains(x), (4...6).contains(y) {
            depths[i] = SIMD2(2.137, 1)
        }
    }
    let frame = try V1DepthView(camera: camera, depthAlpha: depths, colors: colors)
    let single = try V1SurfaceFusion.fuse(views: [frame], voxelSize: 0.08)
    try expect(single.surface.vertices.contains { $0.x < -2 })
    let result = try V1SurfaceFusion.fuse(views: Array(repeating: frame, count: 64),
                                         voxelSize: 0.08, minimumSurfaceViews: 3).surface
    try expectGreaterThan(result.triangles.count, 10_000)
    try expect(result.vertices.allSatisfy { $0.x > -2 && abs($0.z - 2.137) < 1e-5 })
    try expect(try requireValue(result.colors).allSatisfy { $0.y > 0.99 && $0.x < 0.01 })
}
