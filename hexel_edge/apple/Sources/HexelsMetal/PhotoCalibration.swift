import Foundation

/// Pinhole initialization for oriented photos. The mapper jointly fits focal
/// lengths across shared camera groups when one or more EXIF values are absent.
public enum PhotoCalibration {
    // ~67° long-axis field of view. Only an initial value for bundle adjustment.
    public static let initialFocalRatio: Float = 0.75

    public static func focal(width: Int, height: Int, equivalent35mm: Float?) -> (pixels: Float, fromEXIF: Bool) {
        if let mm = equivalent35mm, mm.isFinite, (8...400).contains(mm) {
            return (mm * hypot(Float(width), Float(height)) / hypot(Float(36), Float(24)), true)
        }
        return (initialFocalRatio * Float(max(width, height)), false)
    }

    /// COLMAP-Metal 0.1.0 only exposes one refinement flag for the entire roll.
    /// Never silently optimize an explicit per-image calibration.
    public static func shouldRefine(missing: Int, supplied: Int) throws -> Bool {
        guard missing == 0 || supplied == 0 else {
            throw HexelsError.invalid("Some photos lack calibration. Include their intrinsics or select photos alone for automatic calibration.")
        }
        return missing > 0
    }

    /// Reject unsupported lens fits before their depths enter stereo fusion.
    public static func validateFit(cameras: [HexelCamera], meanReprojectionError: Double) throws {
        let failure = HexelsError.invalid("Unreliable focal estimate. Use overlapping photos at fixed zoom with sideways motion, or provide calibration.")
        guard !cameras.isEmpty, (0...2).contains(meanReprojectionError) else { throw failure }
        var supports: [[UInt32]: Int] = [:]
        for camera in cameras {
            let k = camera.intrinsics
            let edge = Float(max(camera.width, camera.height))
            // Square sensor pixels should give similar fx and fy even in portrait.
            guard k.count == 4, k.allSatisfy(\.isFinite), edge > 0,
                  min(k[0], k[1]) >= 0.2 * edge, max(k[0], k[1]) <= 5 * edge,
                  max(k[0], k[1]) <= 1.1 * min(k[0], k[1]) else { throw failure }
            supports[k.map(\.bitPattern), default: 0] += 1
        }
        guard supports.values.allSatisfy({ $0 >= 3 }) else { throw failure }
    }
}
