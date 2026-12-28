import Foundation
import simd

/// A compact calibrated render. Depth is camera-z in scene units, with accumulated alpha in .y.
public struct V1DepthView: Sendable {
    public let camera: HexelCamera
    fileprivate let samples: [SIMD2<Float>]
    fileprivate let rgb: [UInt8]?

    public init(camera: HexelCamera, depthAlpha: [SIMD2<Float>], colors: [SIMD4<Float>]? = nil) throws {
        try camera.validate()
        let count = camera.width * camera.height
        guard count <= 262_144, depthAlpha.count == count, colors == nil || colors?.count == count else {
            throw HexelsError.invalid("Mesh fusion needs compact matching depth, alpha and RGB images")
        }
        self.camera = camera
        samples = depthAlpha
        rgb = colors.map { source in
            var bytes: [UInt8] = []
            bytes.reserveCapacity(count * 3)
            for color in source {
                for index in 0..<3 {
                    let value = color[index]
                    bytes.append(value.isFinite ? UInt8((min(1, max(0, value)) * 255).rounded()) : 0)
                }
            }
            return bytes
        }
    }
}

public struct V1FusedSurface: Sendable {
    public let surface: TriangleSurface
    public let voxelSize: Float
    public let activeVoxels: Int
    public let integratedViews: Int
}

/// Sparse projective TSDF fusion of V1 median depths. Only fully observed tetrahedra produce faces.
public enum V1SurfaceFusion {
    private typealias GridPoint = SIMD3<Int32>
    private static let maximumViews = 160
    private static let denseViewCount = 64

    private struct DepthEstimate {
        var sdfSum: Float = 0
        var sdfWeight: Float = 0
        var nearViews: Int = 0
        var rgbSum: SIMD3<Float> = .zero
        var rgbWeight: Float = 0

        var value: Float { sdfSum / sdfWeight }
        var color: SIMD3<Float> { rgbWeight > 0 ? rgbSum / rgbWeight : SIMD3(repeating: 0.58) }
    }

    private static let corners: [GridPoint] = [
        SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(1, 1, 0), SIMD3(0, 1, 0),
        SIMD3(0, 0, 1), SIMD3(1, 0, 1), SIMD3(1, 1, 1), SIMD3(0, 1, 1),
    ]
    private static let tetrahedra: [[Int]] = [
        [0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6],
    ]

    /// Pick cameras by spatial and angular coverage, independent of file order.
    /// Greedy farthest-point sampling needs only a distance per input camera.
    public static func coverageIndices(cameras: [HexelCamera], limit: Int) -> [Int] {
        guard let first = cameras.first, limit > 0 else { return [] }
        guard cameras.count > limit else { return Array(cameras.indices) }
        let radius2 = max(1e-8, cameras.map { simd_distance_squared(first.origin, $0.origin) }.max() ?? 0)
        var distances = Array(repeating: Float.infinity, count: cameras.count)
        var result = [0]
        while result.count < limit {
            let reference = cameras[result.last!]
            var next = 0
            for i in cameras.indices {
                let position = simd_distance_squared(cameras[i].origin, reference.origin) / radius2
                let direction = simd_distance_squared(cameras[i].forward, reference.forward)
                distances[i] = min(distances[i], position + direction * 0.25)
                if distances[i] > distances[next] { next = i }
            }
            guard distances[next] > 1e-10 else { break }
            result.append(next)
        }
        return result
    }

    /// Color only with calibrated training pixels. Depth always comes from
    /// the fitted model. Bound stored RGB + depth independently of scene size.
    public static func reconstruct(trainer: MetalHexelTrainer, bundle: SceneBundle, training: [Int],
                                   compact: Bool = false, fineGrid: Bool = false,
                                   check: () throws -> Void = {}) throws -> V1FusedSurface {
        guard !training.isEmpty, training.count <= bundle.frames.count,
              Set(training).count == training.count,
              training.allSatisfy({ bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train" }) else {
            throw HexelsError.invalid("Fusion requires distinct training views")
        }
        let indices = coverageIndices(cameras: training.map { bundle.frames[$0].camera },
                                      limit: compact ? 12 : maximumViews)
        let order = indices.map { training[$0] }
        // Preserve the four-million-pixel cap for square and mixed-aspect rolls.
        var edge = compact ? 256 : 384
        while order.reduce(0, { sum, index in
            let frame = bundle.frames[index]
            let aspect = Double(min(frame.width, frame.height)) / Double(max(frame.width, frame.height))
            return sum + edge * max(1, Int((Double(edge) * aspect).rounded()))
        }) > 4_000_000 { edge -= 16 }
        let stream = try TrainingStream(bundle: bundle, order: order, longEdge: edge)
        let views = try indices.indices.map { i in
            try check()
            return try autoreleasepool {
                let sample = try stream.sample(step: i, prefetch: false)
                var depth = try trainer.renderMedianDepth(camera: sample.camera)
                // With broad camera coverage, prefer opaque rays over isolated
                // hits from the tail of the compositing distribution.
                if indices.count > 24 {
                    let minimumAlpha: Float = indices.count >= denseViewCount ? 0.65 : 0.7
                    for pixel in depth.indices where depth[pixel].y < minimumAlpha { depth[pixel] = .zero }
                }
                return try V1DepthView(camera: sample.camera, depthAlpha: depth, colors: sample.pixels)
            }
        }
        let budget = compact ? 120_000 : (fineGrid && views.count >= 24 ? 400_000 : 240_000)
        return try fuse(views: views, maximumVoxels: budget,
                        minimumSurfaceViews: views.count >= 36 ? 3 : (views.count >= 6 ? 2 : 1), check: check)
    }

    /// For automatic resolution, retries with larger voxels when a requested scene exceeds the working-set budget.
    public static func fuse(views: [V1DepthView], voxelSize: Float? = nil, maximumVoxels: Int = 240_000,
                            minimumSurfaceViews: Int = 1,
                            check: () throws -> Void = {}) throws -> V1FusedSurface {
        guard let first = views.first, views.count <= maximumViews, (64...400_000).contains(maximumVoxels),
              minimumSurfaceViews >= 1, minimumSurfaceViews <= views.count,
              views.reduce(0, { $0 + $1.samples.count }) <= 4_000_000,
              voxelSize.map({ $0.isFinite && $0 > 0 }) ?? true else {
            throw HexelsError.resourceLimit("Select fewer compact mesh views or a valid voxel budget")
        }
        var distances: [Float] = []
        for view in views {
            try check()
            var sampled = 0
            for sample in view.samples where valid(sample, near: view.camera.near, far: .greatestFiniteMagnitude) {
                if sampled.isMultiple(of: 32) { distances.append(sample.x) }
                sampled += 1
            }
        }
        guard !distances.isEmpty else { throw HexelsError.invalid("No confident V1 depths to fuse") }
        distances.sort()
        // Dense rolls often have isolated, extremely distant hits. Avoid
        // letting these force a coarser grid over the entire scene.
        let dense = views.count >= denseViewCount && minimumSurfaceViews >= 3
        let percentile = Int(Double(distances.count - 1) * (dense ? 0.95 : 0.98))
        let depthLimit = min(Float.greatestFiniteMagnitude, distances[percentile] * (dense ? 1.1 : 1.25))
        let medianDepth = distances[distances.count / 2]
        // A finer grid can capture thin edges where many views overlap.
        // Avoid starting below the median pixel footprint on wide lenses.
        var spacing: Float = 0.006
        if maximumVoxels > 240_000 && views.count >= 24 {
            let focal = views.map { min($0.camera.intrinsics[0], $0.camera.intrinsics[1]) }.sorted()
            spacing = min(spacing, max(0.003, 1 / focal[focal.count / 2]))
        }
        var size = voxelSize ?? max(1e-6, medianDepth * spacing)
        let origin = first.camera.origin
        let usesColor = views.contains { $0.rgb != nil }
        var lastOversized: Float?
        var usableFallback: Float?
        var refinements = dense ? 2 : 1
        var paired = voxelSize == nil && maximumVoxels > 240_000 && views.count >= 36 && minimumSurfaceViews >= 3
        let attempts = voxelSize == nil ? (paired ? 11 : 10) : 1
        for attempt in 0..<attempts {
            do {
                let (points, index) = try activate(views: views, origin: origin, size: size,
                                                  far: depthLimit, limit: maximumVoxels, paired: paired, check: check)
                if paired && points.isEmpty {
                    // Sparse overlap needs the ordinary grid. Still require
                    // multi-view support when extracting its zero crossings.
                    paired = false
                    continue
                }
                if let lastOversized, refinements > 0, attempt + 2 < attempts,
                   points.count < maximumVoxels * 3 / 4 {
                    // Bisect the last interval while leaving room to retry the known fit.
                    usableFallback = size
                    size = (lastOversized + size) * 0.5
                    refinements -= 1
                    continue
                }
                let positions = points.map { origin + SIMD3<Float>($0) * size }
                let (estimates, contributingViews) = try integrate(views: views, positions: positions,
                                                                   size: size, far: depthLimit, medianDepth: medianDepth,
                                                                   dense: dense, check: check)
                let surface = try extract(points: points, index: index, positions: positions,
                                          estimates: estimates, usesColor: usesColor,
                                          minimumSurfaceViews: minimumSurfaceViews, dense: dense, check: check)
                return V1FusedSurface(surface: surface, voxelSize: size, activeVoxels: points.count,
                                      integratedViews: contributingViews)
            } catch HexelsError.resourceLimit where voxelSize == nil {
                if let fallback = usableFallback {
                    size = fallback
                    usableFallback = nil
                    refinements = 0
                } else {
                    lastOversized = size
                    size *= 1.65
                }
            }
        }
        throw HexelsError.resourceLimit("V1 mesh exceeds the voxel or triangle budget. Select fewer views or use a larger voxel size.")
    }

    private static func valid(_ sample: SIMD2<Float>, near: Float, far: Float) -> Bool {
        sample.x.isFinite && sample.x > near && sample.x <= far && sample.y >= 0.5 && sample.y <= 1
    }

    private static func activate(views: [V1DepthView], origin: SIMD3<Float>, size: Float, far: Float, limit: Int,
                                 paired: Bool, check: () throws -> Void) throws -> ([GridPoint], [GridPoint: Int]) {
        var index: [GridPoint: Int] = [:]
        var points: [GridPoint] = []
        // At most 160 views. Store the first observer until another frame
        // corroborates a fine cell. UInt8.max means its corners are active.
        var occupied = [GridPoint: UInt8]()
        var activeCells = 0
        for (frameIndex, view) in views.enumerated() {
            let camera = view.camera, k = camera.intrinsics
            let u = camera.right / k[0], v = camera.down / k[1]
            let center = camera.origin - origin
            let base = camera.forward - u * k[2] - v * k[3]
            let stride = max(1, Int((Double(view.samples.count) / 12_000).squareRoot()))
            for y in Swift.stride(from: frameIndex % stride, to: camera.height, by: stride) {
                if (y / stride).isMultiple(of: 16) { try check() }
                let start = base + v * Float(y)
                for x in Swift.stride(from: (frameIndex / stride) % stride, to: camera.width, by: stride) {
                    let sample = view.samples[y * camera.width + x]
                    guard valid(sample, near: camera.near, far: far) else { continue }
                    let p = (center + (start + u * Float(x)) * sample.x) / size
                    guard p.x.isFinite, p.y.isFinite, p.z.isFinite,
                          simd_reduce_max(simd_abs(p)) < 1_000_000 else { continue }
                    // Activate exactly the cell that contains this observation.
                    // A 3x3x3 halo spends most of the grid on empty space.
                    let cell = GridPoint(Int32(floor(p.x)), Int32(floor(p.y)), Int32(floor(p.z)))
                    if let first = occupied[cell] {
                        if first == .max || first == UInt8(frameIndex) { continue }
                    } else if paired {
                        guard occupied.count < limit else { throw HexelsError.resourceLimit("V1 surface cell limit reached") }
                        occupied[cell] = UInt8(frameIndex)
                        continue
                    }
                    occupied[cell] = .max
                    activeCells += 1
                    for corner in corners {
                        let key = cell &+ corner
                        if index[key] != nil { continue }
                        guard points.count < limit else { throw HexelsError.resourceLimit("V1 surface voxel limit reached") }
                        index[key] = points.count
                        points.append(key)
                    }
                }
            }
        }
        // Avoid discarding most of a sparse scan to keep a small, dense patch.
        if paired && activeCells * 8 < occupied.count { return ([], [:]) }
        return (points, index)
    }

    private static func integrate(views: [V1DepthView], positions: [SIMD3<Float>], size: Float, far: Float,
                                  medianDepth: Float, dense: Bool, check: () throws -> Void) throws -> ([DepthEstimate], Int) {
        let truncation = size * (dense ? 5 : (views.count > 24 ? 3 : 2))
        var estimates = [DepthEstimate](repeating: DepthEstimate(), count: positions.count)
        var contributingViews = 0
        for view in views {
            let camera = view.camera, k = camera.intrinsics
            let r = camera.right, d = camera.down, f = camera.forward, center = camera.origin
            let right = Float(camera.width) - 0.5, bottom = Float(camera.height) - 0.5
            var contributed = false
            for i in positions.indices {
                if i.isMultiple(of: 4096) { try check() }
                let relative = positions[i] - center
                let z = simd_dot(relative, f)
                guard z > camera.near else { continue }
                let x = simd_dot(relative, r) * k[0] / z + k[2]
                let y = simd_dot(relative, d) * k[1] / z + k[3]
                guard x >= -0.5, x < right, y >= -0.5, y < bottom else { continue }
                let pixel = Int(y + 0.5) * camera.width + Int(x + 0.5)
                let sample = view.samples[pixel]
                guard valid(sample, near: camera.near, far: far) else { continue }
                let distance = sample.x - z
                guard distance >= -truncation else { continue }
                // Cap projected-area weighting at the median depth. A close-up
                // with a bad depth must not outweigh dozens of agreeing cameras.
                var weight = sample.y
                if dense {
                    let band = 0.5 * size
                    let scale = min(1, medianDepth / z)
                    weight *= scale * scale
                    if abs(distance) > band { weight *= band / abs(distance) }
                }
                guard weight > 0 else { continue }
                contributed = true
                estimates[i].sdfSum += min(1, distance / truncation) * weight
                estimates[i].sdfWeight += weight
                if abs(distance) <= truncation {
                    estimates[i].nearViews += 1
                    guard let rgb = view.rgb else { continue }
                    let offset = pixel * 3
                    let color = SIMD3(Float(rgb[offset]), Float(rgb[offset + 1]), Float(rgb[offset + 2])) / 255
                    estimates[i].rgbSum += color * weight
                    estimates[i].rgbWeight += weight
                }
            }
            if contributed { contributingViews += 1 }
        }
        return (estimates, contributingViews)
    }

    private static func extract(points: [GridPoint], index: [GridPoint: Int], positions: [SIMD3<Float>],
                                estimates: [DepthEstimate], usesColor: Bool, minimumSurfaceViews: Int, dense: Bool,
                                check: () throws -> Void) throws -> TriangleSurface {
        var vertices: [SIMD3<Float>] = []
        var colors: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var faces: [SIMD3<UInt32>] = []
        var edgeIndices: [UInt64: UInt32] = [:]

        func edge(_ a: Int, _ b: Int) throws -> UInt32 {
            let va = estimates[a].value, vb = estimates[b].value
            let t = va / (va - vb)
            let first = t == 1 ? b : a, second = t == 0 ? a : b
            let key = (UInt64(min(first, second)) << 32) | UInt64(max(first, second))
            if let index = edgeIndices[key] { return index }
            guard vertices.count < 350_000 else { throw HexelsError.resourceLimit("V1 surface vertex limit reached") }
            let index = UInt32(vertices.count)
            edgeIndices[key] = index
            vertices.append(positions[a] + (positions[b] - positions[a]) * t)
            normals.append(.zero)
            if usesColor { colors.append(estimates[a].color * (1 - t) + estimates[b].color * t) }
            return index
        }

        func triangle(_ a: UInt32, _ b: UInt32, _ c: UInt32, toward outside: SIMD3<Float>) throws {
            let i = Int(a), j = Int(b), k = Int(c)
            let raw = simd_cross(vertices[j] - vertices[i], vertices[k] - vertices[i])
            let length = simd_length(raw)
            guard length > 0, length.isFinite else { return }
            guard faces.count < 1_000_000 else { throw HexelsError.resourceLimit("V1 surface face limit reached") }
            let forward = simd_dot(raw, outside) >= 0
            let normal = (forward ? raw : -raw) / length
            normals[i] += normal
            normals[j] += normal
            normals[k] += normal
            faces.append(forward ? SIMD3(a, b, c) : SIMD3(a, c, b))
        }

        var ids = [Int](repeating: 0, count: 8)
        for i in points.indices {
            if i.isMultiple(of: 4096) { try check() }
            guard estimates[i].sdfWeight > 0 else { continue }
            var negative = 0
            for corner in corners.indices {
                ids[corner] = -1
                guard let id = index[points[i] &+ corners[corner]], estimates[id].sdfWeight > 0 else {
                    continue
                }
                if estimates[id].sdfSum < 0 {
                    // Free-space observations alone cannot corroborate an isolated surface.
                    guard estimates[id].nearViews >= minimumSurfaceViews else { continue }
                    negative += 1
                }
                ids[corner] = id
            }
            guard negative > 0, negative < 8 else { continue }
            for tetra in tetrahedra {
                // An unobserved corner only invalidates tetrahedra touching it.
                guard tetra.allSatisfy({ ids[$0] >= 0 }) else { continue }
                let cells = tetra.map { ids[$0] }
                let inside = cells.filter { estimates[$0].sdfSum < 0 }
                let outside = cells.filter { estimates[$0].sdfSum >= 0 }
                guard !inside.isEmpty, !outside.isEmpty else { continue }
                let direction = positions[outside[0]] - positions[inside[0]]
                if inside.count == 1 || outside.count == 1 {
                    let single = inside.count == 1 ? inside[0] : outside[0]
                    let spread = inside.count == 1 ? outside : inside
                    try triangle(edge(single, spread[0]), edge(single, spread[1]), edge(single, spread[2]), toward: direction)
                } else {
                    let a = try edge(inside[0], outside[0]), b = try edge(inside[0], outside[1])
                    let c = try edge(inside[1], outside[0]), d = try edge(inside[1], outside[1])
                    try triangle(a, b, d, toward: direction)
                    try triangle(a, d, c, toward: direction)
                }
            }
        }
        try check()
        guard !faces.isEmpty else { throw HexelsError.invalid("No connected V1 depth samples formed an observed surface") }
        if dense, faces.count >= 10_000 {
            try removeIslands(vertices: &vertices, normals: &normals, colors: &colors, faces: &faces, check: check)
        }
        return try TriangleSurface(vertices: vertices, normals: normals.map { normal in
            simd_length_squared(normal) > 1e-12 ? simd_normalize(normal) : SIMD3(0, 0, 1)
        }, colors: usesColor ? colors : nil, triangles: faces,
        label: "V1 surface fused from predicted median depth in scene coordinates")
    }

    /// Cull tiny disconnected pieces only when the scan contains a dominant surface.
    /// Compact all vertex attributes together so discarded points cannot affect the bounds.
    private static func removeIslands(vertices: inout [SIMD3<Float>], normals: inout [SIMD3<Float>],
                                      colors: inout [SIMD3<Float>], faces: inout [SIMD3<UInt32>],
                                      check: () throws -> Void) throws {
        var parent = Array(vertices.indices)
        func root(_ index: UInt32) -> Int {
            var i = Int(index)
            while parent[i] != i {
                parent[i] = parent[parent[i]]
                i = parent[i]
            }
            return i
        }
        for (i, face) in faces.enumerated() {
            if i.isMultiple(of: 4096) { try check() }
            let a = root(face.x), b = root(face.y), c = root(face.z)
            let first = min(a, b, c)
            parent[a] = first; parent[b] = first; parent[c] = first
        }
        var counts = [Int](repeating: 0, count: vertices.count)
        for face in faces { counts[root(face.x)] += 1 }
        guard let largest = counts.max(), largest > faces.count / 2 else { return }
        let threshold = min(1_000, largest / 200)
        faces.removeAll { counts[root($0.x)] < threshold }
        var remap = [UInt32](repeating: 0, count: vertices.count)
        var next = 0
        for i in vertices.indices {
            if i.isMultiple(of: 4096) { try check() }
            guard counts[root(UInt32(i))] >= threshold else { continue }
            remap[i] = UInt32(next)
            vertices[next] = vertices[i]
            normals[next] = normals[i]
            if !colors.isEmpty { colors[next] = colors[i] }
            next += 1
        }
        vertices.removeLast(vertices.count - next)
        normals.removeLast(normals.count - next)
        if !colors.isEmpty { colors.removeLast(colors.count - next) }
        for i in faces.indices {
            let face = faces[i]
            faces[i] = SIMD3(remap[Int(face.x)], remap[Int(face.y)], remap[Int(face.z)])
        }
    }
}
