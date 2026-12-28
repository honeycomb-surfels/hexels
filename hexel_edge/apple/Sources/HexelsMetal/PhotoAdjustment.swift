import Accelerate
import CoreGraphics
import Foundation
import simd

/// Optional camera refinement for image-only reconstructions.
/// All cameras and decoded input images must belong to the training split.
public enum PhotoAdjustment {
    private typealias V = SIMD3<Double>
    private typealias M = simd_double3x3
    private struct Pose {
        var rotation: M
        var center: V
        let focal: SIMD2<Double>
        let principal: SIMD2<Double>
        init(_ camera: HexelCamera) {
            rotation = M(columns: (V(camera.right), V(camera.down), V(camera.forward)))
            center = V(camera.origin)
            focal = SIMD2(Double(camera.intrinsics[0]), Double(camera.intrinsics[1]))
            principal = SIMD2(Double(camera.intrinsics[2]), Double(camera.intrinsics[3]))
        }
        func ray(_ p: SIMD2<Double>) -> V {
            V((p - principal) / focal, 1)
        }
    }

    private struct Features {
        var rays: [V] = []
        var descriptors: [Float] = []
    }

    private static func describe(_ image: CGImage, camera: HexelCamera) throws -> Features {
        let w = image.width
        let h = image.height
        guard w >= 48, h >= 48, max(w, h) <= 1536 else { return Features() }
        var pixels = [UInt8](repeating: 0, count: w * h)
        try pixels.withUnsafeMutableBytes { bytes in
            guard
                let ctx = CGContext(
                    data: bytes.baseAddress, width: w, height: h, bitsPerComponent: 8,
                    bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)
            else {
                throw HexelsError.invalid("Unable to read camera calibration pixels")
            }
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        guard abs(Double(camera.width) / Double(camera.height) - Double(w) / Double(h)) < 0.015 else {
            return Features()
        }
        let pose = Pose(camera)
        let scale = SIMD2(Double(camera.width) / Double(w), Double(camera.height) / Double(h))
        var output = Features()
        var blocks: [(Float, Int)] = []
        var gradient = [SIMD2<Float>](repeating: .zero, count: w * h)
        for i in w..<(w * (h - 1)) {
            gradient[i] = SIMD2(
                Float(pixels[i + 1]) - Float(pixels[i - 1]), Float(pixels[i + w]) - Float(pixels[i - w]))
        }
        // Keep strong, well distributed corners with texture in both directions.
        let tile = max(8, Int(sqrt(Double(w * h) / 1750)))
        for y in stride(from: 14, to: h - 14, by: tile) {
            for x in stride(from: 14, to: w - 14, by: tile) {
                var best: Float = 500
                var position = 0
                for r in y..<min(y + tile, h - 14) {
                    for i in (r * w + x)..<(r * w + min(x + tile, w - 14)) {
                        if simd_length_squared(gradient[i]) < 64 { continue }
                        var sum = SIMD3<Float>.zero
                        for d in [-w, 0, w] {
                            for j in i + d - 1...i + d + 1 {
                                let g = gradient[j]
                                sum += SIMD3(g.x * g.x, g.x * g.y, g.y * g.y)
                            }
                        }
                        let score = (sum.x * sum.z - sum.y * sum.y) / (sum.x + sum.z)
                        if score > best {
                            best = score
                            position = i
                        }
                    }
                }
                if position > 0 { blocks.append((best, position)) }
            }
        }
        // Upright 4x4 cells of signed gradient histograms with root normalization.
        for (_, i) in blocks.sorted(by: { $0.0 > $1.0 }).prefix(1050) {
            let p = SIMD2(Double(i % w), Double(i / w))
            output.rays.append(pose.ray((p + 0.5) * scale - 0.5))
            var desc = [Float](repeating: 0, count: 64)
            for y in 0..<24 {
                for x in 0..<24 {
                    let g = gradient[i + (y - 12) * w + x - 12]
                    let j = (y / 6 * 4 + x / 6) * 4
                    desc[j] += max(0, g.x)
                    desc[j + 1] += max(0, -g.x)
                    desc[j + 2] += max(0, g.y)
                    desc[j + 3] += max(0, -g.y)
                }
            }
            let total = desc.reduce(0, +)
            output.descriptors.append(contentsOf: desc.map { sqrt($0 / total) })
        }
        return output
    }

    private struct Match {
        let i, j: Int
        let a, b: V
    }

    private static func matches(_ a: Features, _ b: Features, i: Int, j: Int) -> [Match] {
        let m = a.rays.count
        let n = b.rays.count
        guard min(m, n) >= 20 else { return [] }
        var similarity = [Float](repeating: 0, count: m * n)
        var transpose = [Float](repeating: 0, count: n * 64)
        vDSP_mtrans(b.descriptors, 1, &transpose, 1, 64, vDSP_Length(n))
        vDSP_mmul(a.descriptors, 1, transpose, 1, &similarity, 1, vDSP_Length(m), vDSP_Length(n), 64)
        var result: [Match] = []
        for row in 0..<m {
            var best: Float = 0
            var second: Float = 0
            var index = 0
            for col in 0..<n {
                let v = similarity[row * n + col]
                if v > best {
                    second = best
                    best = v
                    index = col
                } else if v > second {
                    second = v
                }
            }
            // Apply nearest-neighbor ratio tests in both directions.
            if best > 0.9, (1 - best) < 0.68 * (1 - second) {
                var next: Float = 0
                for k in 0..<m where k != row { next = max(next, similarity[k * n + index]) }
                if (1 - best) >= 0.78 * (1 - next) { continue }
                result.append(Match(i: i, j: j, a: a.rays[row], b: b.rays[index]))
            }
        }
        return result
    }

    /// Backproject only confident interior LiDAR samples. On a depth edge the
    /// nearest depth texel may represent a different surface from the RGB ray.
    private static func landmarks(_ rays: [V], camera: HexelCamera, pose: Pose, depth: CaptureDepthMap) -> [V: V] {
        // Depth is axial camera Z and must share the orientation and crop of RGB.
        let scale = SIMD2(Double(depth.width) / Double(camera.width), Double(depth.height) / Double(camera.height))
        guard abs(scale.x / scale.y - 1) < 0.03 else { return [:] }
        var result = [V: V]()
        for ray in rays {
            let p = (SIMD2(ray.x, ray.y) * pose.focal + pose.principal + 0.5) * scale
            guard p.x >= 1, p.x < Double(depth.width - 1), p.y >= 1, p.y < Double(depth.height - 1) else { continue }
            let index = Int(p.y) * depth.width + Int(p.x)
            let z = depth.meters[index]
            guard (0.25...8).contains(z), depth.confidence?[index] != 0,
                  [-1, 1, -depth.width, depth.width].allSatisfy({
                      depth.confidence?[index + $0] != 0 && abs(depth.meters[index + $0] - z) < 0.03 * z
                  }) else { continue }
            result[ray] = pose.center + pose.rotation * (ray * Double(z))
        }
        return result
    }

    private struct Anchor {
        let world, ray: V
    }

    /// Correct one tracked camera against independent 3D measurements in
    /// neighboring training frames. Hold entire source views out of the fit.
    private static func correctTracked(_ camera: HexelCamera, groups: [[Anchor]]) -> HexelCamera? {
        guard groups.count >= 4 else { return nil }
        let initial = Pose(camera)
        // Express thresholds at the same scale as the feature thumbnails.
        let focal = initial.focal * min(1, 960 / Double(max(camera.width, camera.height)))
        func error(_ pose: Pose, _ points: [Anchor]) -> Double {
            let errors = points.map { anchor -> Double in
                let v = pose.rotation.transpose * (anchor.world - pose.center)
                guard v.z > Double(camera.near) else { return .infinity }
                return simd_length(SIMD2(v.x / v.z - anchor.ray.x, v.y / v.z - anchor.ray.y) * focal)
            }.sorted()
            return errors[errors.count / 2]
        }
        let before = groups.map { error(initial, $0) }
        guard before.filter({ (1.15...18).contains($0) }).count * 3 >= 2 * groups.count else { return nil }
        let fit = groups.indices.filter { !$0.isMultiple(of: 4) }.flatMap { groups[$0] }
        let quadrants = Set(fit.map { ($0.ray.x < 0 ? 1 : 0) + ($0.ray.y < 0 ? 2 : 0) })
        guard quadrants.count >= 3 else { return nil }
        var pose = initial
        var total = [Double](repeating: 0, count: 6)
        // Robust perspective-n-point fit. Keep source points, intrinsics and
        // the metric world frame fixed while solving for this pose alone.
        for cutoff in [8.0, 6, 4, 3, 2, 1.5] {
            var h = [Double](repeating: 0, count: 36)
            var b = [Double](repeating: 0, count: 6)
            for anchor in fit {
                let v = pose.rotation.transpose * (anchor.world - pose.center)
                guard v.z > Double(camera.near) else { continue }
                let x = v.x / v.z, y = v.y / v.z
                let residual = SIMD2(x - anchor.ray.x, y - anchor.ray.y) * focal
                let w = 1 / (1 + simd_length_squared(residual) / (cutoff * cutoff))
                for axis in 0..<2 {
                    let a = (axis == 0 ? V(1, 0, -x) : V(0, 1, -y)) * (focal[axis] / v.z)
                    let r = simd_cross(a, v)
                    let g = SIMD8(r.x, r.y, r.z, -a.x, -a.y, -a.z, 0, 0)
                    for j in 0..<6 {
                        b[j] -= w * g[j] * residual[axis]
                        for k in 0...j { h[j * 6 + k] += w * g[j] * g[k] }
                    }
                }
            }
            for j in 0..<6 {
                let prior = j < 3 ? 10_000.0 : 2_500.0
                h[j * 6 + j] += prior
                b[j] -= prior * total[j]
            }
            guard solve(h, &b) else { return nil }
            for j in 0..<6 { total[j] += b[j] }
            let r = V(b[0], b[1], b[2])
            pose.center += pose.rotation * V(b[3], b[4], b[5])
            if simd_length(r) > 1e-12 {
                pose.rotation = pose.rotation * M(simd_quatd(angle: simd_length(r), axis: simd_normalize(r)))
            }
        }
        let rotation = pose.rotation.transpose * initial.rotation
        guard simd_distance(pose.center, initial.center) <= 0.035,
              rotation[0].x + rotation[1].y + rotation[2].z > 1 + 2 * cos(0.025) else { return nil }
        // Every reserved source must improve, along with most of the fit.
        var improved = 0
        for i in groups.indices {
            if error(pose, groups[i]) < min(1.5, before[i] * 0.55) { improved += 1 }
            else if i.isMultiple(of: 4) { return nil }
        }
        guard 3 * improved >= 2 * groups.count else { return nil }
        var out = camera.cameraToWorld
        for row in 0..<3 {
            for col in 0..<3 { out[4 * row + col] = Float(pose.rotation[col][row]) }
            out[4 * row + 3] = Float(pose.center[row])
        }
        let result = HexelCamera(width: camera.width, height: camera.height, intrinsics: camera.intrinsics,
                                 cameraToWorld: out, near: camera.near)
        guard (try? result.validate()) != nil else { return nil }
        return result
    }

    /// Pass the initial model when correcting an ordered walk. Trust
    /// cameras that were unaffected by the continuity repair more strongly.
    /// For tracked scans, pass only registered depth from the same training
    /// frames. A nil result leaves the existing model and all its priors intact.
    public static func refine(
        cameras: [HexelCamera], original: [HexelCamera]? = nil,
        preserveTrackingFrame: Bool = false,
        trainingDepth: (Int) throws -> CaptureDepthMap? = { _ in nil },
        didRefineWithDepth: (Int) -> Void = { _ in },
        checkResources: () throws -> Void = {},
        image: (Int) throws -> CGImage
    ) throws -> [HexelCamera]? {
        guard (8...256).contains(cameras.count) else { return nil }
        for camera in cameras { try camera.validate() }
        guard original == nil || original?.count == cameras.count else { return nil }
        let adjusted = cameras.indices.map { i in
            if let original { return original[i].cameraToWorld != cameras[i].cameraToWorld }
            return false
        }
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: .seconds(75))
        func check() throws -> Bool {
            try Task.checkCancellation()
            try checkResources()
            return clock.now < deadline
        }
        let poses = cameras.map(Pose.init)
        let center = poses.map(\.center).reduce(.zero, +) / Double(poses.count)
        let extent = poses.map { simd_distance($0.center, center) }.sorted()[poses.count / 2]
        guard extent > 1e-4 else { return nil }
        var features: [Features] = []
        var world = [[V: V]](repeating: [:], count: cameras.count)
        var anchors = [[[Anchor]]](repeating: [], count: cameras.count)
        for i in cameras.indices {
            guard try check() else { return nil }
            let f = try autoreleasepool { try describe(image(i), camera: cameras[i]) }
            guard preserveTrackingFrame || f.rays.count >= 20 else { return nil }
            if preserveTrackingFrame, cameras.count <= 64, let depth = try trainingDepth(i) {
                world[i] = landmarks(f.rays, camera: cameras[i], pose: poses[i], depth: depth)
            }
            features.append(f)
        }
        // Include temporal neighbors and views of similar parts of the scene.
        var edges: [Match] = [], validation: [Match] = []
        for i in cameras.indices {
            guard try check() else { return nil }
            let a = poses[i]
            var candidates: [(Int, Double)] = []
            for j in cameras.indices where j != i {
                let b = poses[j]
                let dot = simd_dot(a.rotation[2], b.rotation[2])
                guard dot > 0.35 else { continue }
                let v = (a.center - b.center) / extent + a.rotation[2] - b.rotation[2]
                candidates.append((j, dot - simd_length_squared(v)))
            }
            let first = candidates.filter { abs($0.0 - i) <= 5 && $0.0 > i }
            let other = candidates.filter { abs($0.0 - i) > 5 }.sorted { $0.1 > $1.1 }.prefix(6)
            for (j, _) in first + other where j > i {
                let rows = matches(features[i], features[j], i: i, j: j)
                guard rows.count >= 10 else { continue }
                if !world[i].isEmpty || !world[j].isEmpty {
                    let toI = rows.prefix(128).compactMap { o in world[j][o.b].map { Anchor(world: $0, ray: o.a) } }
                    let toJ = rows.prefix(128).compactMap { o in world[i][o.a].map { Anchor(world: $0, ray: o.b) } }
                    if toI.count >= 16 { anchors[i].append(toI) }
                    if toJ.count >= 16 { anchors[j].append(toJ) }
                }
                // The RGB-only fallback has its own validation pairs. Both
                // methods use training images exclusively.
                if preserveTrackingFrame && (3 * i + j).isMultiple(of: 5) {
                    validation += rows.prefix(256)
                } else {
                    edges += rows.prefix(256)
                }
            }
        }
        if preserveTrackingFrame {
            // Only repair isolated outliers. If many poses disagree, the
            // neighbors cannot safely serve as fixed metric references.
            var output = cameras
            var corrected = 0
            for i in cameras.indices where anchors[i].count >= 4 {
                guard try check() else { return nil }
                if let camera = correctTracked(cameras[i], groups: anchors[i]) {
                    output[i] = camera
                    corrected += 1
                }
            }
            if corrected > 0, corrected * 4 <= cameras.count {
                didRefineWithDepth(corrected)
                return output
            }
            guard features.allSatisfy({ $0.rays.count >= 20 }) else { return nil }
        }
        guard edges.count >= 20 * cameras.count, try check() else { return nil }
        guard var solved = try optimize(poses, edges, extent, adjusted, check), try check() else { return nil }
        if preserveTrackingFrame {
            guard validation.count >= cameras.count * 8 else { return nil }
            // Pose-only bundle adjustment cannot recover global scale,
            // rotation or translation. Keep the ARKit gauge for LiDAR, the
            // captured mesh, and all unchanged evaluation cameras.
            let mean = solved.reduce(V.zero) { $0 + $1.center } / Double(solved.count)
            var rotation = SIMD4<Double>.zero, before = 0.0, after = 0.0
            for i in poses.indices {
                let q = simd_quatd(poses[i].rotation * solved[i].rotation.transpose)
                rotation += q.real < 0 ? -q.vector : q.vector
                before += simd_length_squared(poses[i].center - center)
                after += simd_length_squared(solved[i].center - mean)
            }
            guard after > 1e-10, simd_length_squared(rotation) > 1e-10 else { return nil }
            let basis = M(simd_quatd(vector: simd_normalize(rotation)))
            for i in solved.indices {
                solved[i].rotation = basis * solved[i].rotation
                solved[i].center = center + (basis * (solved[i].center - mean)) * sqrt(before / after)
                let r = poses[i].rotation.transpose * solved[i].rotation
                guard r[0].x + r[1].y + r[2].z > 1 + 2 * cos(0.012),
                      simd_distance(poses[i].center, solved[i].center) <= min(0.02, extent * 0.025)
                else { return nil }
            }
            guard validate(cameras, poses, solved, validation, extent, adjusted) != nil else { return nil }
        }
        return validate(cameras, poses, solved, edges, extent, adjusted)
    }

    private struct Observation: Hashable {
        let i: Int
        let ray: V
    }
    private struct Track {
        var xyz: V
        let observations: [Observation]
    }
    private static func outer(_ a: V, _ b: V) -> M {
        M(columns: (a * b.x, a * b.y, a * b.z))
    }
    // Triangulate only tracks with a unique observation per camera.
    private static func tracks(_ edges: [Match], _ poses: [Pose], _ extent: Double) -> [Track] {
        var ids = [Observation: Int]()
        var items = [Observation]()
        var parent = [Int]()
        func root(_ o: Observation) -> Int {
            guard var i = ids[o] else {
                let k = parent.count
                parent.append(k)
                ids[o] = k
                items.append(o)
                return k
            }
            while i != parent[i] {
                parent[i] = parent[parent[i]]
                i = parent[i]
            }
            return i
        }
        for e in edges {
            let p = poses[e.i]
            let q = poses[e.j]
            let u = p.rotation * e.a
            let v = q.rotation * e.b
            let t = q.center - p.center
            let normal = simd_cross(u, v)
            guard abs(simd_dot(t, normal)) < 0.06 * simd_length(simd_cross(t, v)),
                simd_dot(simd_cross(t, v), normal) > 0
            else { continue }
            let a = root(Observation(i: e.i, ray: e.a))
            let b = root(Observation(i: e.j, ray: e.b))
            if a != b { parent[b] = a }
        }
        var groups = [[Observation]](repeating: [], count: parent.count)
        for o in items {
            let i = root(o)
            groups[i].append(o)
        }
        var result: [Track] = []
        for group in groups where (2...20).contains(group.count) {
            guard Set(group.map(\.i)).count == group.count else { continue }
            var h = M(diagonal: V(repeating: 1e-9))
            var b = V.zero
            for o in group {
                let p = poses[o.i]
                let ray = simd_normalize(p.rotation * o.ray)
                let q = matrix_identity_double3x3 - outer(ray, ray)
                h += q
                b += q * p.center
            }
            let x = h.inverse * b
            let valid = group.filter { o in
                let p = poses[o.i]
                let v = p.rotation.transpose * (x - p.center)
                return v.z > extent * 0.03 && v.z < extent * 15 && simd_length(v / v.z - o.ray) < 0.07
            }
            if valid.count >= 2 { result.append(Track(xyz: x, observations: valid)) }
        }
        return result
    }

    private static func solve(_ matrix: [Double], _ rhs: inout [Double]) -> Bool {
        let n = rhs.count
        var rows: [Int32] = []
        var cols: [Int32] = []
        var values: [Double] = []
        for i in 0..<n {
            for j in 0...i where matrix[n * i + j] != 0 {
                rows.append(Int32(i))
                cols.append(Int32(j))
                values.append(matrix[n * i + j])
            }
        }
        var attributes = SparseAttributes_t()
        attributes.kind = SparseSymmetric
        attributes.triangle = SparseLowerTriangle
        let a = SparseConvertFromCoordinate(Int32(n), Int32(n), values.count, 1, attributes, rows, cols, values)
        defer { SparseCleanup(a) }
        let factors = SparseFactor(SparseFactorizationCholesky, a)
        defer { SparseCleanup(factors) }
        guard factors.status == SparseStatusOK else { return false }
        rhs.withUnsafeMutableBufferPointer { buffer in
            let vector = DenseVector_Double(count: Int32(n), data: buffer.baseAddress!)
            SparseSolve(factors, vector)
        }
        return rhs.allSatisfy(\.isFinite)
    }

    private struct Block {
        let index: Int
        let value: M
    }
    private struct Elimination {
        let left: M
        let right: V
        let start: Int
    }

    // Jointly solve camera rotations, translations and world points.
    // Eliminate each point before solving the dense camera system, then
    // back-substitute. Intrinsics and principal points stay fixed.
    private static func optimize(
        _ base: [Pose], _ edges: [Match], _ extent: Double,
        _ adjusted: [Bool], _ check: () throws -> Bool
    ) throws -> [Pose]? {
        var poses = base
        var points = tracks(edges, poses, extent)
        guard points.count >= base.count * 12 else { return nil }
        let n = poses.count * 6
        var total = [Double](repeating: 0, count: n)
        for iteration in 0..<20 {
            if iteration == 6 || iteration == 12 {
                let limit = iteration == 6 ? 24.0 : 9.0
                points = points.compactMap { p in
                    let valid = p.observations.filter { o in
                        let s = poses[o.i]
                        let v = s.rotation.transpose * (p.xyz - s.center)
                        return v.z > 0.03 * extent && v.z < extent * 15
                            && simd_length(v / v.z - o.ray) * s.focal.x < limit
                    }
                    return valid.count >= 2 ? Track(xyz: p.xyz, observations: valid) : nil
                }
            }
            guard try check() else { return nil }
            let cutoff: Double = iteration < 6 ? 14 : (iteration < 12 ? 5 : 1.75)
            // Cauchy reweighting with a decreasing pixel cutoff.
            var h = [Double](repeating: 0, count: n * n)
            var rhs = [V](repeating: .zero, count: n / 3)
            var blocks = [Block]()
            var inverse = [Elimination]()
            func add(_ row: Int, _ col: Int, _ matrix: M) {
                for a in 0..<3 {
                    let index = (3 * row + a) * n + 3 * col
                    h[index] += matrix[0][a]
                    h[index + 1] += matrix[1][a]
                    h[index + 2] += matrix[2][a]
                }
            }
            for track in points {
                var H = M(diagonal: V(repeating: 1e-6))
                var b = V.zero
                let first = blocks.count
                for o in track.observations {
                    let p = poses[o.i]
                    let v = p.rotation.transpose * (track.xyz - p.center)
                    guard v.z > extent * 0.02 else { continue }
                    let x = v.x / v.z
                    let y = v.y / v.z
                    let e = (SIMD2(x, y) - SIMD2(o.ray.x, o.ray.y)) * p.focal
                    let d = simd_length(e)
                    let w = 1 / (1 + d * d / (cutoff * cutoff))
                    let ax = V(1, 0, -x) * (p.focal.x / v.z)
                    let ay = V(0, 1, -y) * (p.focal.y / v.z)
                    let rx = simd_cross(ax, v)
                    let ry = simd_cross(ay, v)
                    let px = p.rotation * ax
                    let py = p.rotation * ay
                    let m = 2 * o.i
                    let ar = (outer(rx, rx) + outer(ry, ry)) * w
                    let at = (outer(ax, ax) + outer(ay, ay)) * w
                    let rt = (outer(rx, ax) + outer(ry, ay)) * (-w)
                    add(m, m, ar)
                    add(m + 1, m + 1, at)
                    add(m, m + 1, rt)
                    add(m + 1, m, rt.transpose)
                    rhs[m] -= (rx * e.x + ry * e.y) * w
                    rhs[m + 1] += (ax * e.x + ay * e.y) * w
                    H += (outer(px, px) + outer(py, py)) * w
                    b -= (px * e.x + py * e.y) * w
                    blocks.append(Block(index: m, value: -rt * p.rotation.transpose))
                    blocks.append(Block(index: m + 1, value: -at * p.rotation.transpose))
                }
                let last = blocks.count
                let inv = (H + M(diagonal: V(H[0].x, H[1].y, H[2].z) * 0.00001)).inverse
                inverse.append(Elimination(left: inv, right: b, start: first))
                for j in first..<last {
                    let block = blocks[j]
                    let left = block.value * inv
                    rhs[block.index] -= left * b
                    for k in first..<last {
                        add(block.index, blocks[k].index, -(left * blocks[k].value.transpose))
                    }
                }
            }
            var delta = rhs.flatMap { [$0.x, $0.y, $0.z] }
            for k in 0..<n {
                let damping = iteration < 6 ? 1e5 : (iteration < 12 ? 2e4 : 4e3)
                let units = k % 6 < 3 ? 1 : 1 / (extent * extent)
                let prior = (adjusted[k / 6] ? 1.0 : 200.0) * units * damping
                h[k * n + k] += prior + h[k * n + k] * 0.0001
                delta[k] -= prior * total[k]
            }
            guard solve(h, &delta) else { return nil }
            func step(_ k: Int) -> V { V(delta[k * 3], delta[k * 3 + 1], delta[k * 3 + 2]) }
            for k in 0..<n { total[k] += delta[k] }
            for i in poses.indices {
                let angle = step(2 * i)
                poses[i].center += poses[i].rotation * step(2 * i + 1)
                if simd_length(angle) > 1e-12 {
                    poses[i].rotation =
                        poses[i].rotation * M(simd_quatd(angle: simd_length(angle), axis: simd_normalize(angle)))
                }
            }
            for i in points.indices {
                let eq = inverse[i]
                let last = i + 1 == points.count ? blocks.count : inverse[i + 1].start
                var v = eq.right
                for j in eq.start..<last {
                    v -= blocks[j].value.transpose * step(blocks[j].index)
                }
                points[i].xyz += eq.left * v
            }
        }
        return poses
    }

    // Check the same correspondences before and after fitting, including
    // matches omitted from triangulation. A robust Sampson cost bounds
    // the influence of isolated mismatches and repeated textures.
    private static func validate(
        _ cameras: [HexelCamera], _ base: [Pose], _ poses: [Pose], _ edges: [Match],
        _ extent: Double, _ adjusted: [Bool]
    ) -> [HexelCamera]? {
        func cost(_ poses: [Pose], _ edge: Match) -> Double {
            let p = poses[edge.i]
            let q = poses[edge.j]
            let u = p.rotation * edge.a
            let v = q.rotation * edge.b
            let t = q.center - p.center
            let a = p.rotation.transpose * simd_cross(v, t)
            let b = q.rotation.transpose * simd_cross(t, u)
            let denom = simd_length_squared(SIMD2(a.x, a.y) / p.focal) + simd_length_squared(SIMD2(b.x, b.y) / q.focal)
            guard denom > 1e-15 else { return 1 }
            let e = simd_dot(t, simd_cross(u, v))
            return e * e / (9 * denom + e * e)
        }
        var before = 0.0
        var after = 0.0
        var globalBefore = 0.0
        var globalAfter = 0.0
        let repairing = adjusted.contains(true)
        var counts = [Int](repeating: 0, count: cameras.count)
        for edge in edges {
            let initial = cost(base, edge)
            let v = cost(poses, edge)
            if !repairing || adjusted[edge.i] || adjusted[edge.j] {
                before += initial
                after += v
            }
            if simd_distance(base[edge.i].center, base[edge.j].center) > 0.02 * extent {
                globalBefore += initial
                globalAfter += v
            }
            if v < 0.5 {
                counts[edge.i] += 1
                counts[edge.j] += 1
            }
        }
        // Tiny baselines make normalized epipolar distances ill-conditioned.
        // Require both the target group and the broader scene to improve.
        guard after < 0.98 * before, globalAfter < globalBefore else { return nil }
        for i in cameras.indices {
            let r = poses[i].rotation * base[i].rotation.transpose
            let angle = acos(min(1, max(-1, (r[0].x + r[1].y + r[2].z - 1) / 2)))
            let shift = simd_distance(base[i].center, poses[i].center) / extent
            guard counts[i] >= 10, angle <= (adjusted[i] ? 0.15 : 0.04), shift <= (adjusted[i] ? 0.10 : 0.03) else {
                return nil
            }
        }
        let result = zip(cameras, poses).map { camera, pose in
            var out = camera.cameraToWorld
            for row in 0..<3 {
                for col in 0..<3 { out[4 * row + col] = Float(pose.rotation[col][row]) }
                out[4 * row + 3] = Float(pose.center[row])
            }
            return HexelCamera(
                width: camera.width, height: camera.height, intrinsics: camera.intrinsics, cameraToWorld: out,
                near: camera.near)
        }
        for camera in result { guard (try? camera.validate()) != nil else { return nil } }
        return result
    }

    /// Corresponding keypoints on two training photos in integer-center source pixels.
    struct TrackMatch {
        let i, j: Int
        let a, b: SIMD2<Double>
    }

    /// Estimate a small correction to a shared, automatically estimated lens and its
    /// poses. Reserve whole pairs of training photos for the acceptance check. The
    /// principal point stays fixed and no new image decoding or matching is needed.
    static func refineSharedLens(
        cameras: [HexelCamera], pairs: [TrackMatch], checkResources: () throws -> Void
    ) throws -> [HexelCamera]? {
        guard (8...96).contains(cameras.count), (100 * cameras.count...120_000).contains(pairs.count),
              let first = cameras.first, cameras.allSatisfy({ $0.intrinsics == first.intrinsics &&
                $0.width == first.width && $0.height == first.height }) else { return nil }
        for camera in cameras { try camera.validate() }
        let base = cameras.map(Pose.init)
        var poses = base
        let center = base.reduce(V.zero) { $0 + $1.center } / Double(base.count)
        let radius = sqrt(base.reduce(0.0) { $0 + simd_length_squared($1.center - center) } / Double(base.count))
        guard radius > 1e-4 else { return nil }
        let f0 = poses[0].focal
        var lens = f0
        let lensIndex = 6 * cameras.count
        let n = lensIndex + 2
        var total = [Double](repeating: 0, count: n)
        var validation: [TrackMatch] = []
        var training: [TrackMatch] = []
        var counts = Array(repeating: 0, count: cameras.count)
        let principal = poses[0].principal
        // Squared Sampson distance in pixels. Divide the epipolar residual
        // by its image-space gradient to compare views with different baselines.
        func squaredError(_ o: TrackMatch) -> Double {
            let p = poses[o.i], q = poses[o.j]
            let x = p.rotation * V((o.a - principal) / lens, 1)
            let y = q.rotation * V((o.b - principal) / lens, 1)
            let t = q.center - p.center
            let gx = p.rotation.transpose * simd_cross(y, t)
            let gy = q.rotation.transpose * simd_cross(t, x)
            let denom = simd_length_squared(SIMD2(gx.x, gx.y) / lens) + simd_length_squared(SIMD2(gy.x, gy.y) / lens)
            let r = simd_dot(t, simd_cross(x, y))
            return denom > 1e-15 ? r * r / denom : .infinity
        }
        for o in pairs {
            guard poses.indices.contains(o.i), poses.indices.contains(o.j), o.i != o.j else { return nil }
            guard squaredError(o) <= 3.5 * 3.5 else { continue }
            if (o.i + 4 * o.j).isMultiple(of: 7) { validation.append(o) }
            else { training.append(o); counts[o.i] += 1; counts[o.j] += 1 }
        }
        guard validation.count >= 10 * cameras.count, counts.allSatisfy({ $0 >= 24 }) else { return nil }
        func cost(_ sample: [TrackMatch]) -> Double {
            var result = 0.0
            for o in sample {
                let e = squaredError(o)
                result += e.isFinite ? e / (0.25 + e) : 1
            }
            return result / Double(sample.count)
        }
        let original = cost(validation)
        guard original > 1e-6 else { return nil }
        for iteration in 0..<10 {
            try Task.checkCancellation()
            try checkResources()
            // Cauchy weights in pixels. Tighten the scale as the poses settle.
            let cutoff = max(0.25, 0.60 * pow(0.70, Double(iteration)))
            var H = [Double](repeating: 0, count: n * n)
            var b = [Double](repeating: 0, count: n)
            for o in training {
                let p = poses[o.i], q = poses[o.j]
                let u = (o.a - principal) / lens, v = (o.b - principal) / lens
                let x = p.rotation * V(u, 1), y = q.rotation * V(v, 1)
                let t = q.center - p.center
                let gt = simd_cross(x, y)
                let hx = simd_cross(y, t), hy = simd_cross(t, x)
                let gx = p.rotation.transpose * hx
                let gy = q.rotation.transpose * hy
                let ax = SIMD2(gx.x, gx.y) / lens, ay = SIMD2(gy.x, gy.y) / lens
                let denom = simd_length_squared(ax) + simd_length_squared(ay)
                guard denom > 1e-15 else { continue }
                let r = simd_dot(gt, t)
                let w = 1 / (denom + r * r / (cutoff * cutoff))
                let a = simd_cross(x, hx), c = simd_cross(y, hy)
                let f = -ax * u - ay * v
                // Two world-frame rotation and center increments, then fx and fy.
                let g = SIMD16(a.x, a.y, a.z, -gt.x, -gt.y, -gt.z, c.x, c.y, c.z, gt.x, gt.y, gt.z, f.x, f.y, 0, 0)
                let offsetI = 6 * o.i, offsetJ = 6 * o.j - 6
                for k in 0..<14 {
                    let row = k + (k < 6 ? offsetI : (k < 12 ? offsetJ : lensIndex - 12))
                    let wr = w * g[k]
                    b[row] -= wr * r
                    for l in 0..<14 {
                        let col = l + (l < 6 ? offsetI : (l < 12 ? offsetJ : lensIndex - 12))
                        H[n * row + col] += wr * g[l]
                    }
                }
            }
            // Soft priors on changes from the mapper solution resolve the
            // global similarity ambiguity without pinning a particular view.
            for k in 0..<n {
                let sigma = k >= lensIndex ? 0.0035 * f0[k - lensIndex] : (k % 6 < 3 ? 0.02 : radius * 0.016)
                let w = 1 / (sigma * sigma)
                H[k * n + k] += w + H[k * n + k] * 1e-5
                b[k] -= w * total[k]
            }
            guard solve(H, &b) else { return nil }
            for k in 0..<n { total[k] += b[k] }
            lens += SIMD2(b[lensIndex], b[lensIndex + 1])
            guard simd_reduce_max(abs(lens / f0 - 1)) <= 0.08 else { return nil }
            for i in poses.indices {
                let j = 6 * i
                let r = V(b[j], b[j + 1], b[j + 2])
                let d = V(b[j + 3], b[j + 4], b[j + 5])
                if simd_length(r) > 1e-12 {
                    poses[i].rotation = M(simd_quatd(angle: simd_length(r), axis: simd_normalize(r))) * poses[i].rotation
                }
                poses[i].center += d
                guard simd_distance(poses[i].center, base[i].center) < 0.08 * radius else { return nil }
            }
        }
        guard cost(validation) < 0.99 * original, simd_reduce_max(abs(lens / f0 - 1)) <= 0.02 else { return nil }
        for (p, q) in zip(poses, base) {
            let r = p.rotation.transpose * q.rotation
            guard r[0].x + r[1].y + r[2].z > 1 + 2 * cos(0.02),
                  simd_distance(p.center, q.center) <= 0.03 * radius else { return nil }
        }
        let result = zip(cameras, poses).map { camera, pose -> HexelCamera in
            var out = camera.cameraToWorld
            for row in 0..<3 {
                for col in 0..<3 { out[4 * row + col] = Float(pose.rotation[col][row]) }
                out[4 * row + 3] = Float(pose.center[row])
            }
            let k = [Float(lens.x), Float(lens.y), camera.intrinsics[2], camera.intrinsics[3]]
            return HexelCamera(width: camera.width, height: camera.height, intrinsics: k, cameraToWorld: out, near: camera.near)
        }
        for camera in result { guard (try? camera.validate()) != nil else { return nil } }
        return result
    }
}
