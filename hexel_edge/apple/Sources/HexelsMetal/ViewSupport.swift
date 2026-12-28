import Foundation
import simd

/// A diagnostic on training images, never an estimate of held-out image quality.
public struct ViewSupport: Sendable {
    /// Fraction of the image covered by sufficiently opaque Hexels.
    public let coverage: Float
    /// Fraction of the whole image where two photos also agree in color.
    public let agreement: Float

    /// Probe the midpoint of neighboring training cameras. Compare the two
    /// photos directly at the predicted surface, before any texture blending.
    public static func inspect(bundle: SceneBundle, trainer: MetalHexelTrainer, left: Int, right: Int) throws -> ViewSupport {
        guard left != right, [left, right].allSatisfy({
            bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train"
        }) else { throw HexelsError.invalid("A coverage check needs two distinct training photos.") }

        let a = bundle.frames[left], b = bundle.frames[right]
        let scale = min(1, 128 / Double(max(a.width, a.height)))
        let w = max(1, Int((Double(a.width) * scale).rounded()))
        let h = max(1, Int((Double(a.height) * scale).rounded()))
        let first = try a.camera.resized(width: w, height: h)
        let second = try b.camera.resized(width: w, height: h)
        let pose = try CaptureGeometry.interpolatedCamera(first, second)
        let depth = try trainer.renderMedianDepth(camera: pose)
        func source(_ frame: SceneFrame) throws -> (HexelCamera, [SIMD4<Float>]) {
            let width = min(frame.width, w), height = min(frame.height, h)
            let pixels = try bundle.previewImage(for: frame, width: width, height: height)
            return (try frame.camera.resized(width: width, height: height), pixels)
        }
        try Task.checkCancellation()
        let lhs = try source(a)
        try Task.checkCancellation()
        return try measure(camera: pose, depth: depth, left: lhs, right: source(b))
    }

    public static func measure(camera: HexelCamera, depth: [SIMD2<Float>],
                               left: (HexelCamera, [SIMD4<Float>]), right: (HexelCamera, [SIMD4<Float>])) throws -> ViewSupport {
        try camera.validate()
        for (source, pixels) in [left, right] {
            try source.validate()
            guard pixels.count == source.width * source.height else { throw HexelsError.invalid("Photo dimensions changed") }
        }
        guard depth.count == camera.width * camera.height else { throw HexelsError.invalid("Missing depth pixels") }

        func color(_ point: SIMD3<Float>, _ source: (HexelCamera, [SIMD4<Float>])) -> SIMD3<Float>? {
            let (view, pixels) = source
            let q = view.cameraPoint(point), k = view.intrinsics
            guard q.z > view.near else { return nil }
            let u = (q.x / q.z * k[0] + k[2]).rounded(), v = (q.y / q.z * k[1] + k[3]).rounded()
            guard u >= 0, v >= 0, u < Float(view.width), v < Float(view.height) else { return nil }
            let rgb = pixels[Int(v) * view.width + Int(u)]
            return rgb.w > 0.9 ? SIMD3(rgb.x, rgb.y, rgb.z) : nil
        }

        let k = camera.intrinsics
        var covered = 0, consistent = 0
        for (i, value) in depth.enumerated() {
            guard value.y >= 0.65, value.x.isFinite, value.x > camera.near else { continue }
            covered += 1
            let x = (Float(i % camera.width) - k[2]) / k[0]
            let y = (Float(i / camera.width) - k[3]) / k[1]
            let ray = camera.forward + x * camera.right + y * camera.down
            let point = camera.origin + value.x * ray
            guard let a = color(point, left), let b = color(point, right) else { continue }
            // Tolerate mild exposure differences and one-pixel sampling errors.
            let difference = simd_abs(a - b)
            if difference.x + difference.y + difference.z <= 0.36 { consistent += 1 }
        }
        return ViewSupport(coverage: Float(covered) / Float(depth.count),
                           agreement: Float(consistent) / Float(depth.count))
    }
}
