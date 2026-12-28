import Foundation
import simd

/// In-memory, top-down sRGB atlas. Each triangle uses one training photo.
/// A vertex shared by two photos gets separate UVs on either side of the seam.
public struct SurfaceTexture: Sendable {
    public let width, height: Int
    public let rgba: Data
    public let sourceVertices: [UInt32]
    public let uv: [SIMD2<Float>]
    public let indices: [UInt32]
    public let uncovered: [UInt32]

    public static func build(surface: TriangleSurface, bundle: SceneBundle, training: [Int],
                             view: HexelCamera? = nil, compact: Bool = false) throws -> SurfaceTexture {
        guard !training.isEmpty, Set(training).count == training.count,
              training.allSatisfy({ bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train" }) else {
            throw HexelsError.invalid("Surface textures require distinct training views")
        }
        try Task.checkCancellation()
        var frames = training.map { bundle.frames[$0] }
        if let view {
            try view.validate()
            let scale = max(1e-6, frames.map { simd_distance_squared(view.origin, $0.camera.origin) }.max() ?? 0)
            func distance(_ frame: SceneFrame) -> Float {
                simd_distance_squared(view.origin, frame.camera.origin) / scale
                    + simd_distance_squared(view.forward, frame.camera.forward)
            }
            if let first = frames.indices.min(by: { distance(frames[$0]) < distance(frames[$1]) }) {
                frames.swapAt(0, first)
            }
        }
        let selected = V1SurfaceFusion.coverageIndices(cameras: frames.map(\.camera), limit: compact ? 8 : 16)
        let cameras = try selected.map { i in
            let frame = frames[i]
            let ratio = min(1, Float(compact ? 640 : 1024) / Float(max(frame.width, frame.height)))
            return try frame.camera.resized(width: max(1, Int((Float(frame.width) * ratio).rounded())),
                                            height: max(1, Int((Float(frame.height) * ratio).rounded())))
        }
        let columns = min(4, cameras.count)
        let tileWidth = cameras.map(\.width).max()!, tileHeight = cameras.map(\.height).max()!
        let width = columns * tileWidth, height = ((cameras.count + columns - 1) / columns) * tileHeight
        var atlas = Data(count: width * height * 4)
        var owner = [Int8](repeating: -1, count: surface.triangles.count)
        var best = [Float](repeating: 0, count: owner.count)
        func project(_ point: SIMD3<Float>, _ camera: HexelCamera) -> SIMD3<Float> {
            let q = camera.cameraPoint(point), k = camera.intrinsics
            guard q.z >= camera.near else { return .zero }
            return SIMD3(q.x / q.z * k[0] + k[2], q.y / q.z * k[1] + k[3], q.z)
        }
        for (slot, camera) in cameras.enumerated() {
            try Task.checkCancellation()
            let frame = frames[selected[slot]]
            let pixels = try autoreleasepool {
                try bundle.decodeRGBA(frame: frame, width: camera.width, height: camera.height,
                                      thumbnail: camera.width < frame.width || camera.height < frame.height)
            }
            let x = slot % columns * tileWidth, y = slot / columns * tileHeight
            atlas.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
                pixels.withUnsafeBytes { src in
                    for row in 0..<camera.height {
                        dst.baseAddress!.advanced(by: ((row + y) * width + x) * 4).copyMemory(
                            from: src.baseAddress!.advanced(by: row * camera.width * 4), byteCount: camera.width * 4)
                    }
                }
            }
            let points = surface.vertices.map { project($0, camera) }
            let depth = try Visibility(points: points, faces: surface.triangles, camera: camera, compact: compact)
            func inside(_ p: SIMD3<Float>) -> Bool {
                p.z > 0 && p.x >= 0 && p.y >= 0 && p.x <= Float(camera.width - 1) && p.y <= Float(camera.height - 1)
            }
            for (index, face) in surface.triangles.enumerated() {
                if index.isMultiple(of: 4096) { try Task.checkCancellation() }
                let i = Int(face.x), j = Int(face.y), k = Int(face.z)
                guard inside(points[i]), inside(points[j]), inside(points[k]) else { continue }
                let a = surface.vertices[i], b = surface.vertices[j], c = surface.vertices[k]
                let center = (a + b + c) / 3
                let p = project(center, camera)
                guard inside(p), depth.visible(p) else { continue }
                let normal: SIMD3<Float>
                if let n = surface.normals { normal = n[i] + n[j] + n[k] }
                else { normal = simd_cross(b - a, c - a) }
                let facing = simd_dot(simd_normalize(normal), simd_normalize(camera.origin - center))
                guard facing.isFinite else { continue }
                // Favour detail, nearby viewpoints and continuity with the fused color.
                var score = max(0.04, max(facing, -0.2 * facing)) * camera.intrinsics[0] / p.z
                // A close-up can have many more pixels per triangle and still
                // project the wrong side of a depth edge. Prefer matching rays
                // near the opening pose while retaining coverage around the back.
                if let view {
                    let ray = view.origin - center
                    let distance = max(1e-8, simd_length_squared(ray))
                    let baseline = simd_distance_squared(camera.origin, view.origin) / distance
                    let angle = simd_distance_squared(ray / sqrt(distance), simd_normalize(camera.origin - center))
                    score /= 0.0025 + angle + 0.04 * baseline
                }
                let offset = (Int(p.y.rounded()) * camera.width + Int(p.x.rounded())) * 4
                guard pixels[offset + 3] > 0 else { continue }
                if let colors = surface.colors {
                    let photo = SIMD3(Float(pixels[offset]), Float(pixels[offset+1]), Float(pixels[offset+2])) / 255
                    let target = (colors[i] + colors[j] + colors[k]) / 3
                    score /= 1 + 4 * simd_distance_squared(photo, target)
                }
                if score > best[index] { best[index] = score; owner[index] = Int8(slot) }
            }
        }
        var vertices = [UInt32](), indices = [UInt32](), uv = [SIMD2<Float>](), uncovered = [UInt32]()
        for (index, face) in surface.triangles.enumerated() where owner[index] < 0 {
            uncovered.append(contentsOf: [face.x, face.y, face.z])
        }
        for (slot, camera) in cameras.enumerated() {
            try Task.checkCancellation()
            var remap = [UInt32](repeating: .max, count: surface.vertices.count)
            let origin = SIMD2(Float(slot % columns * tileWidth) + 0.5, Float(slot / columns * tileHeight) + 0.5)
            for (index, face) in surface.triangles.enumerated() where owner[index] == slot {
                for corner in 0..<3 {
                    let v = Int(face[corner])
                    if remap[v] == .max {
                        let p = project(surface.vertices[v], camera)
                        remap[v] = UInt32(vertices.count)
                        vertices.append(face[corner])
                        uv.append((origin + SIMD2(p.x, p.y)) / SIMD2(Float(width), Float(height)))
                    }
                    indices.append(remap[v])
                }
            }
        }
        return SurfaceTexture(width: width, height: height, rgba: atlas, sourceVertices: vertices,
                              uv: uv, indices: indices, uncovered: uncovered)
    }

    /// A small inverse-depth buffer rejects faces hidden by nearer parts of this mesh.
    private struct Visibility {
        let scale: Float
        let width: Int
        var nearest: [Float]

        init(points: [SIMD3<Float>], faces: [SIMD3<UInt32>], camera: HexelCamera, compact: Bool) throws {
            let s = min(1, (compact ? 256 : 512) / Float(max(camera.width, camera.height)))
            scale = s
            width = Int(ceil(Float(camera.width) * s))
            let height = Int(ceil(Float(camera.height) * s))
            nearest = .init(repeating: 0, count: width * height)
            let projected = points.map { SIMD3(($0.x + 0.5) * s - 0.5, ($0.y + 0.5) * s - 0.5, 1 / $0.z) }
            for (index, face) in faces.enumerated() {
                if index.isMultiple(of: 4096) { try Task.checkCancellation() }
                let a = projected[Int(face.x)], b = projected[Int(face.y)], c = projected[Int(face.z)]
                let u = b - a, v = c - a, det = u.x * v.y - u.y * v.x
                guard a.z.isFinite, b.z.isFinite, c.z.isFinite, det.isFinite, abs(det) > 1e-6 else { continue }
                let lo = simd_max(.zero, simd_min(a, simd_min(b, c)))
                let hi = simd_min(SIMD3(Float(width - 1), Float(height - 1), 0), simd_max(a, simd_max(b, c)))
                guard ceil(lo.x) <= hi.x, ceil(lo.y) <= hi.y else { continue }
                for y in Int(ceil(lo.y))...Int(hi.y) {
                    for x in Int(ceil(lo.x))...Int(hi.x) {
                        let dx = Float(x) - a.x, dy = Float(y) - a.y
                        let f = (dx * v.y - dy * v.x) / det, g = (dy * u.x - dx * u.y) / det
                        if f >= 0, g >= 0, f + g <= 1 {
                            let p = y * width + x
                            nearest[p] = max(nearest[p], a.z + f * u.z + g * v.z)
                        }
                    }
                }
            }
        }

        func visible(_ p: SIMD3<Float>) -> Bool {
            let x = Int((p.x + 0.5) * scale), y = Int((p.y + 0.5) * scale)
            return nearest[y * width + x] * p.z <= 1.025
        }
    }
}
