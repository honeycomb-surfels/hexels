import Foundation
import HexelsMetal

func testObservedV1SurfaceFusion() throws {
    let depth: Float = 2.137
    let width = 64, height = 48
    let focal: Float = 60
    let cx: Float = 31.5, cy: Float = 23.5
    let views = try [-0.1, 0.1].enumerated().map { index, offset -> V1DepthView in
        let origin = Float(offset)
        let camera = HexelCamera(width: width, height: height, intrinsics: [focal, focal, cx, cy],
            cameraToWorld: [1, 0, 0, origin, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
        let samples = (0..<(width * height)).map { pixel -> SIMD2<Float> in
            let worldX = origin + (Float(pixel % width) - cx) * depth / focal
            return worldX < 0 ? SIMD2(depth, 1) : .zero
        }
        let color: SIMD4<Float> = index == 0 ? SIMD4(1, 0, 0, 1) : SIMD4(0, 1, 0, 1)
        return try V1DepthView(camera: camera, depthAlpha: samples, colors: Array(repeating: color, count: samples.count))
    }
    let result = try V1SurfaceFusion.fuse(views: views, voxelSize: 0.08, maximumVoxels: 10_000)
    let cameras = [views[0].camera, views[0].camera, views[1].camera]
    try expectEqual(V1SurfaceFusion.coverageIndices(cameras: cameras, limit: 2), [0, 2])
    let empty = try V1DepthView(camera: views[1].camera, depthAlpha: Array(repeating: .zero, count: width * height))
    try expectThrows(try V1SurfaceFusion.fuse(views: [views[0], empty], voxelSize: 0.08, minimumSurfaceViews: 2))
    let paired = try V1SurfaceFusion.fuse(views: views, voxelSize: 0.08, minimumSurfaceViews: 2)
    try expectGreaterThan(paired.surface.triangles.count, 10)
    try expect(paired.surface.vertices.allSatisfy { abs($0.z - depth) < 1e-5 })
    try expectEqual(result.integratedViews, 2)
    try expectGreaterThan(result.surface.triangles.count, 10)
    try expect(result.surface.vertices.allSatisfy { abs($0.z - depth) < 1e-5 })
    try expect(result.surface.vertices.allSatisfy { $0.x <= 0.04 }, "Unknown half-plane must stay open")
    let normals = try requireValue(result.surface.normals)
    for face in result.surface.triangles {
        try expect(normals[Int(face.x)].z < -0.99 && normals[Int(face.y)].z < -0.99 && normals[Int(face.z)].z < -0.99)
    }
    let colors = try requireValue(result.surface.colors)
    let interior = result.surface.vertices.indices.first { i in
        let vertex = result.surface.vertices[i]
        return abs(vertex.x + 0.4) < 0.05 && abs(vertex.y) < 0.06
    }
    try expectEqual(colors[try requireValue(interior)], SIMD3(0.5, 0.5, 0))
    let automatic = try V1SurfaceFusion.fuse(views: views, maximumVoxels: 4_000)
    try expect(automatic.activeVoxels <= 4_000)
    try expect(automatic.surface.vertices.allSatisfy { abs($0.z - depth) < 1e-5 })
    try expectThrows(try V1SurfaceFusion.fuse(views: views, voxelSize: 0.02, maximumVoxels: 64))
    try expectThrows(try V1SurfaceFusion.fuse(views: views, check: { throw CancellationError() }))
    // A tightly framed plane can resolve the finer spacing. Wide shots
    // and smaller workspaces retain the normal grid.
    let close = HexelCamera(width: 16, height: 16, intrinsics: [400, 400, 7.5, 7.5],
                            cameraToWorld: cameras[0].cameraToWorld)
    let flat = try V1DepthView(camera: close, depthAlpha: Array(repeating: SIMD2(depth, 1), count: 256))
    let stack = Array(repeating: flat, count: 24)
    let normal = try V1SurfaceFusion.fuse(views: stack)
    let fine = try V1SurfaceFusion.fuse(views: stack, maximumVoxels: 400_000)
    try expectEqual(fine.voxelSize, normal.voxelSize / 2, accuracy: 1e-6)
    try expectGreaterThan(fine.surface.triangles.count, normal.surface.triangles.count)
    try expect(fine.surface.vertices.allSatisfy { abs($0.z - depth) < 1e-5 })
    try testFineSurfaceSupport()
    try testDenseSurfaceRejectsNearOutliers()
}

private func testFineSurfaceSupport() throws {
    // Multiple rays from a single photograph can hit the same fine cell.
    // Only the wall has support in other frames.
    func scan(wallWidth: Int, stray: Bool, scattered: Bool = false) throws -> [V1DepthView] {
        try (0..<36).map { frame in
            let camera = HexelCamera(width: 48, height: 24, intrinsics: [800, 800, 23.5, 11.5],
                cameraToWorld: [1, 0, 0, Float(frame) * 0.0001, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
            var samples = [SIMD2<Float>](repeating: .zero, count: camera.width * camera.height)
            for i in samples.indices {
                let x = i % camera.width
                if x < wallWidth {
                    samples[i] = SIMD2(2.137, 1)
                } else if frame == 0 && stray {
                    samples[i] = SIMD2(scattered ? 1.4 + Float(i % 13) * 0.03 : 1.4, 1)
                }
            }
            return try V1DepthView(camera: camera, depthAlpha: samples)
        }
    }
    let clean = try V1SurfaceFusion.fuse(views: scan(wallWidth: 32, stray: false),
                                          maximumVoxels: 400_000, minimumSurfaceViews: 3)
    let noisy = try V1SurfaceFusion.fuse(views: scan(wallWidth: 32, stray: true),
                                          maximumVoxels: 400_000, minimumSurfaceViews: 3)
    try expectEqual(noisy.activeVoxels, clean.activeVoxels)
    try expectEqual(noisy.surface.triangles.count, clean.surface.triangles.count)
    let unfiltered = try V1SurfaceFusion.fuse(views: scan(wallWidth: 32, stray: true),
        voxelSize: noisy.voxelSize, maximumVoxels: 400_000, minimumSurfaceViews: 3)
    try expectGreaterThan(unfiltered.activeVoxels, noisy.activeVoxels)

    // With almost no overlap, fall back to the ordinary activation grid.
    let sparse = try scan(wallWidth: 6, stray: true, scattered: true)
    let fallback = try V1SurfaceFusion.fuse(views: sparse, maximumVoxels: 400_000, minimumSurfaceViews: 3)
    let reference = try V1SurfaceFusion.fuse(views: sparse, voxelSize: fallback.voxelSize,
        maximumVoxels: 400_000, minimumSurfaceViews: 3)
    try expectEqual(fallback.activeVoxels, reference.activeVoxels)
    try expectEqual(fallback.surface.triangles.count, reference.surface.triangles.count)
}

private func testDenseSurfaceRejectsNearOutliers() throws {
    // A short close-up sequence predicts a floating patch in front of a flat wall.
    let wall: Float = 2.037
    let views = try (0..<64).map { i -> V1DepthView in
        let x = Float(i - 32) * 0.002
        let z: Float = i < 8 ? 1.5 : 0
        let depth: Float = i < 8 ? 0.37 : wall
        let camera = HexelCamera(width: 24, height: 24, intrinsics: [22, 22, 11.5, 11.5],
            cameraToWorld: [1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, z, 0, 0, 0, 1])
        return try V1DepthView(camera: camera, depthAlpha: Array(repeating: SIMD2(depth, 1), count: 24 * 24))
    }
    let result = try V1SurfaceFusion.fuse(views: views, voxelSize: 0.04, minimumSurfaceViews: 3)
    let center = result.surface.vertices.filter { abs($0.x) < 0.1 && abs($0.y) < 0.1 }
    try expect(!center.isEmpty, "Rejecting a close-up must preserve the wall behind it")
    try expect(center.allSatisfy { abs($0.z - wall) < 0.01 })
}
