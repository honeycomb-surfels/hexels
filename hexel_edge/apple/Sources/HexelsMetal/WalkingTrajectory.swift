import Foundation
import simd

/// Detect a mirrored section of an ordered, approximately level camera walk.
/// This prior only applies to a continuous sweep. It is unsuitable for unordered photos.
public enum WalkingTrajectory {
    public struct Correction: Sendable {
        public let cameras: [HexelCamera]
        public let reversedCount: Int
        public let jumpCount: Int
    }

    /// Cameras must follow capture order at approximately regular intervals.
    public static func correct(_ cameras: [HexelCamera]) throws -> Correction? {
        guard cameras.count <= 2048 else {
            throw HexelsError.invalid("Too many views for a walking sequence")
        }
        for camera in cameras { try camera.validate() }
        guard cameras.count >= 25 else { return nil }
        var centers = cameras.map { SIMD3<Double>($0.origin) }
        guard let normal = planeNormal(centers) else { return nil }
        let edges = 0..<(cameras.count - 1)
        let rotations = cameras.map { simd_double3x3(columns: (SIMD3<Double>($0.right),
                                                                SIMD3<Double>($0.down), SIMD3<Double>($0.forward))) }
        func angle(_ a: simd_double3x3, _ b: simd_double3x3) -> Double {
            let relative = a.transpose * b
            let cosine = (relative[0].x + relative[1].y + relative[2].z - 1) / 2
            return acos(max(-1, min(1, cosine)))
        }
        func fastEdges() -> [Bool] {
            let speed = edges.map { simd_distance(centers[$0 + 1], centers[$0]) }
            let ordered = speed.sorted()
            let k = 0.8 * Double(speed.count - 1)
            let limit = 1.9 * (ordered[Int(k)] + (ordered[Int(k)+1] - ordered[Int(k)]) * (k - floor(k)))
            return speed.map { $0 > limit }
        }
        // Require a translation jump and a substantial improvement in rotation.
        let halfTurn = simd_double3x3(columns: (2 * normal.x * normal, 2 * normal.y * normal,
                                               2 * normal.z * normal)) - matrix_identity_double3x3
        let fast = fastEdges()
        let breaks = edges.map { i in
            let turn = angle(rotations[i], rotations[i + 1])
            guard turn > .pi / 2, fast[i] else { return false }
            return angle(rotations[i], halfTurn * rotations[i + 1]) + .pi / 12 < turn
        }
        var reversed = [false]
        for jump in breaks { reversed.append(reversed.last! != jump) }
        let count = reversed.filter { $0 }.count
        guard count > 0, count * 10 <= 3 * cameras.count, reversed.last == false else { return nil }
        var corrected = rotations
        for i in cameras.indices where reversed[i] {
            corrected[i] = halfTurn * rotations[i]
            centers[i] = halfTurn * centers[i]
        }

        // Estimate the displacement across each break from motion on both
        // sides. Long, uninterrupted runs anchor the integrated trajectory.
        let excessive = fastEdges()
        let jumps = edges.filter { breaks[$0] || excessive[$0] }
        let boundaries = [0] + jumps.map { $0 + 1 } + [cameras.count]
        let stable = zip(boundaries, boundaries.dropFirst()).map { $0..<$1 }.filter {
            $0.count >= 10 && !reversed[$0.lowerBound]
        }
        guard stable.count >= 2, let first = stable.first, let last = stable.last,
              !reversed[..<first.lowerBound].contains(true), !reversed[last.upperBound...].contains(true) else { return nil }
        let jumpSet = Set(jumps)
        var velocity = edges.map { (centers[$0 + 1] - centers[$0]) }
        for i in jumps {
            if let a = edges[..<i].last(where: { !jumpSet.contains($0) }),
               let b = edges[(i + 1)...].first(where: { !jumpSet.contains($0) }) {
                velocity[i] = (velocity[a] + velocity[b]) * 0.5
            }
        }
        var path = [centers[0]], weight = [0.0]
        for i in edges {
            path.append(path[i] + velocity[i])
            weight.append(weight[i] + (jumpSet.contains(i) ? 1 : 0) + 0.01)
        }
        let anchors = stable.map { range -> (Double, SIMD3<Double>) in
            let residuals = range.map { centers[$0] - path[$0] }
            func median(_ axis: Int) -> Double {
                let values = residuals.map { $0[axis] }.sorted()
                return 0.5 * (values[values.count / 2] + values[(values.count - 1) / 2])
            }
            return (weight[range].reduce(0, +) / Double(range.count), SIMD3(median(0), median(1), median(2)))
        }
        var result = cameras
        for segment in 0..<(stable.count - 1) {
            let gap = stable[segment].upperBound..<stable[segment+1].lowerBound
            guard reversed[gap].contains(true) else { continue }
            let (a, start) = anchors[segment], (b, end) = anchors[segment+1]
            for i in gap {
                let t = min(1, max(0, (weight[i] - a) / (b - a)))
                let center = path[i] + start + (end - start) * t
                let camera = cameras[i]
                var pose = camera.cameraToWorld
                for row in 0..<3 {
                    for col in 0..<3 { pose[4 * row + col] = Float(corrected[i][col][row]) }
                    pose[4 * row + 3] = Float(center[row])
                }
                result[i] = HexelCamera(width: camera.width, height: camera.height, intrinsics: camera.intrinsics,
                                         cameraToWorld: pose, near: camera.near)
                try result[i].validate()
            }
        }
        return Correction(cameras: result, reversedCount: count, jumpCount: jumps.count)
    }

    /// Inverse iteration finds the least-variance axis. Reject linear and
    /// nonplanar trajectories where a horizontal plane is not well defined.
    private static func planeNormal(_ points: [SIMD3<Double>]) -> SIMD3<Double>? {
        let mean = points.reduce(.zero, +) / Double(points.count)
        var cov = simd_double3x3(diagonal: .zero)
        for point in points {
            let x = point - mean
            cov += simd_double3x3(columns: (x.x * x, x.y * x, x.z * x))
        }
        let trace = cov[0].x + cov[1].y + cov[2].z
        guard trace.isFinite && trace > 0 else { return nil }
        let inverse = (cov + simd_double3x3(diagonal: SIMD3(repeating: trace * 1e-9))).inverse
        var axis = [inverse[0], inverse[1], inverse[2]].max { simd_length_squared($0) < simd_length_squared($1) }!
        for _ in 0..<8 { axis = simd_normalize(inverse * axis) }
        let small = simd_dot(axis, cov * axis)
        let sum = trace - small
        let squares = (0..<3).map { simd_length_squared(cov[$0]) }.reduce(0, +) - small * small
        let middle = (sum - sqrt(max(0, 2 * squares - sum * sum))) / 2
        guard middle > 1e-4 * trace, small <= 0.04 * middle else { return nil }
        return axis
    }
}
