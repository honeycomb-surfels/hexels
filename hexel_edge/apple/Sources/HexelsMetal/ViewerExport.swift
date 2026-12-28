import Foundation

extension SceneBundle {
    /// Portable inference asset. Omit source media, identifiers, splits and optimizer state.
    public func writeViewer(parameters: [Float], to url: URL) throws {
        guard parameters.count == initialParameters.count else {
            throw HexelsError.invalid("Viewer model population differs from scene")
        }
        try Self.validateParameters(parameters)
        let cameras: [[String: Any]] = frames.map { frame in
            ["width": frame.width, "height": frame.height, "intrinsics": frame.intrinsics,
             "camera_to_world": frame.cameraToWorld, "near": frame.camera.near]
        }
        let metadata: [String: Any] = ["version": 1, "primitive_count": parameters.count / 20,
            "published_v1": visibility == .publishedV1, "frames": cameras,
            "background": [background.x, background.y, background.z]]
        var header = try JSONSerialization.data(withJSONObject: metadata, options: .sortedKeys)
        while !header.count.isMultiple(of: 4) { header.append(0x20) }
        var data = Data("HEXVIEW1".utf8)
        data.reserveCapacity(12 + header.count + parameters.count * 4)
        withUnsafeBytes(of: UInt32(header.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(header)
        // All supported Apple targets store Float32 in little-endian order.
        parameters.withUnsafeBytes { data.append(contentsOf: $0) }
        try data.write(to: url, options: .atomic)
    }
}
