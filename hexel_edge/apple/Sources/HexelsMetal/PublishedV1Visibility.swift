import simd

/// Tile coverage for the fixed-population FP32 V1 checkpoints in the paper.
/// Those checkpoints used the intersection of the historical projected circle
/// bounds and the alpha-cutoff hexagon bounds, with center-depth culling.
enum PublishedV1Visibility {
    private static let tileSize: Float = 16
    private static let hexRadius: Float = 2 / sqrt(3)
    private static let log254: Float = 5.537334267
    private static let filterRadius: Float = 0.707106

    private static func tileRange(center: Float, radius: Float, count: Int) -> Range<Int> {
        let first = Int(max(0, min(Float(count), (center - radius) / tileSize)))
        let end = Int(max(0, min(Float(count), (center + radius + tileSize - 1) / tileSize)))
        return first..<max(first, end)
    }

    static func tiles(camera: HexelCamera, center: SIMD3<Float>, axisU: SIMD3<Float>, axisV: SIMD3<Float>,
                      opacity: Float, softness: Float, tilesX: Int, tilesY: Int) -> (Range<Int>, Range<Int>)? {
        guard center.z > camera.near, opacity >= 1 / 255 else { return nil }
        let k = camera.intrinsics
        // Homogeneous pixel numerators and denominator in local (u, v, 1) coordinates.
        let x = k[0] * SIMD3(axisU.x, axisV.x, center.x)
        let y = k[1] * SIMD3(axisU.y, axisV.y, center.y)
        let depth = SIMD3(axisU.z, axisV.z, center.z)
        let pixelX = x + k[2] * depth
        let pixelY = y + k[3] * depth
        let cutoff = hexRadius * (1 + log254 / softness)
        let circle = SIMD3(cutoff * cutoff, cutoff * cutoff, -1)
        let determinant = simd_dot(circle, depth * depth)
        guard determinant.isFinite, determinant != 0 else { return nil }
        let weights = circle / determinant
        let centerX = simd_dot(weights, pixelX * depth)
        let centerY = simd_dot(weights, pixelY * depth)
        let extentX = sqrt(max(1e-4, centerX * centerX - simd_dot(weights, pixelX * pixelX)))
        let extentY = sqrt(max(1e-4, centerY * centerY - simd_dot(weights, pixelY * pixelY)))
        let floorRadius = cutoff * filterRadius
        let enclosingRadius = ceil(max(extentX, extentY, floorRadius))
        let radiusX = determinant < 0 ? min(enclosingRadius, ceil(max(extentX, floorRadius)) + 1) : enclosingRadius
        let radiusY = determinant < 0 ? min(enclosingRadius, ceil(max(extentY, floorRadius)) + 1) : enclosingRadius
        guard centerX.isFinite, centerY.isFinite, radiusX.isFinite, radiusY.isFinite else { return nil }
        let historicalX = tileRange(center: centerX, radius: radiusX, count: tilesX)
        let historicalY = tileRange(center: centerY, radius: radiusY, count: tilesY)
        guard !historicalX.isEmpty, !historicalY.isEmpty else { return nil }

        let margin = opacity > 1 / 255 ? log(255 * (1 + 8 * Float.ulpOfOne) * opacity - 1) / softness : log254 / softness
        let apothem = 1 + margin
        let padded = apothem + 4e-5 * max(1, abs(apothem))
        guard padded > 0 else { return nil }
        let radius = hexRadius * padded
        let edge = radius * 0.5
        var lower = SIMD2<Float>(repeating: .infinity)
        var upper = SIMD2<Float>(repeating: -.infinity)
        func include(_ point: SIMD3<Float>, depth z: Float) {
            let xy = SIMD2(simd_dot(point, pixelX), simd_dot(point, pixelY)) / z
            lower = simd_min(lower, xy)
            upper = simd_max(upper, xy)
        }
        func clip(_ start: SIMD3<Float>, _ end: SIMD3<Float>) {
            let startZ = simd_dot(start, depth)
            let endZ = simd_dot(end, depth)
            if startZ >= camera.near { include(start, depth: startZ) }
            if (startZ < camera.near) != (endZ < camera.near) {
                let t = (camera.near - startZ) / (endZ - startZ)
                include(start + t * (end - start), depth: camera.near)
            }
        }
        let a = SIMD3(radius, 0, 1), b = SIMD3(edge, padded, 1), c = SIMD3(-edge, padded, 1)
        let d = SIMD3(-radius, 0, 1), e = SIMD3(-edge, -padded, 1), f = SIMD3(edge, -padded, 1)
        clip(a, b); clip(b, c); clip(c, d)
        clip(d, e); clip(e, f); clip(f, a)
        let size = SIMD2(Float(camera.width), Float(camera.height))
        guard lower.x <= size.x, lower.y <= size.y, upper.x >= -1, upper.y >= -1 else { return nil }
        lower = simd_max(lower - 1, SIMD2(repeating: -tileSize))
        upper = simd_min(upper + 1, size + tileSize)
        let midpoint = (lower + upper) * 0.5
        let halfWidth = (upper - lower) * 0.5
        let alphaX = tileRange(center: midpoint.x, radius: ceil(halfWidth.x) + 1, count: tilesX)
        let alphaY = tileRange(center: midpoint.y, radius: ceil(halfWidth.y) + 1, count: tilesY)
        let xTiles = alphaX.clamped(to: historicalX)
        let yTiles = alphaY.clamped(to: historicalY)
        return xTiles.isEmpty || yTiles.isEmpty ? nil : (xTiles, yTiles)
    }
}
