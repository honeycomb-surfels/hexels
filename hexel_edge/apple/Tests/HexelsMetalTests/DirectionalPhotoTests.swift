import Foundation
import HexelsMetal
import Metal

/// A plane whose apparent red and blue intensities change oppositely with
/// viewing direction. The training cameras are unbalanced around the target.
/// A weighted average is biased even though the geometry is correct.
func testDirectionalPhotoInterpolation() throws {
    guard MTLCreateSystemDefaultDevice() != nil else { throw VerificationSkip("Metal is unavailable") }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let side = 33
    let k: [Float] = [32,32,16,16]
    func pose(_ x: Float) -> [Float] { [1,0,0,x, 0,1,0,0, 0,0,1,0, 0,0,0,1] }
    let camera = HexelCamera(width: side, height: side, intrinsics: k, cameraToWorld: pose(0))
    let plane: [Float] = [0, 0, 3, log(5), log(5), 1, 0, 0, 0, 0.5, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 6, log(12)]
    try plane.withUnsafeBytes { try Data($0).write(to: root.appendingPathComponent("parameters.f32")) }
    try Data([0,0,0,0]).write(to: root.appendingPathComponent("view_order.u32"))
    var frames = [[String: Any]]()
    let offsets: [Float] = [-0.42, 0.18, 0.21, 0.24]
    for (i, x) in offsets.enumerated() {
        let name = "source-\(i).png"
        let red = UInt8((255 * (0.5 + x / sqrt(9 + x * x))).rounded())
        let pixel: [UInt8] = [red, 192, 255 - red, 255]
        let image = try CaptureColorImage(width: side, height: side,
            rgba: Array(repeating: pixel, count: side * side).flatMap { $0 })
        try image.write(to: root.appendingPathComponent(name))
        frames.append(["name": name, "image": name, "width": side, "height": side,
                       "intrinsics": k, "camera_to_world": pose(x), "split": "train"])
    }
    let manifest: [String: Any] = [
        "schema_version": 1, "variant": "v1", "parameter_layout": "hexels_v1_log_wxyz_20",
        "primitive_count": 1, "parameters_file": "parameters.f32",
        "view_order_file": "view_order.u32", "background": [0,0,0], "frames": frames
    ]
    try JSONSerialization.data(withJSONObject: manifest).write(to: root.appendingPathComponent("manifest.json"))
    let bundle = try SceneBundle(url: root)
    let engine = try MetalHexelTrainer(parameters: plane)
    let training = Array(frames.indices)
    let preview = try engine.renderPhotoView(camera: camera, bundle: bundle, training: training, moving: true)
    let full = try engine.renderPhotoView(camera: camera, bundle: bundle, training: training)
    let center = full.count / 2
    for channel in [0, 2] {
        try expectEqual(full[center][channel], 0.5, accuracy: 0.02)
    }
    try expectEqual(try engine.renderPhotoView(camera: camera, bundle: bundle, training: training, moving: true), preview)

    // Turn the target 37 degrees. The left still sees the constant green
    // channel shared by all four photos. The right has no photo support.
    let turned = HexelCamera(width: side, height: side, intrinsics: k,
        cameraToWorld: [0.8,0,0.6,0, 0,1,0,0, -0.6,0,0.8,0, 0,0,0,1])
    let projected = try engine.renderPhotoView(camera: turned, bundle: bundle, training: training)
    let untextured = try engine.render(camera: turned, background: bundle.background)
    try expectGreaterThan(full[center].y, 0.64)
    try expectEqual(projected[center - 14].y, full[center].y, accuracy: 0.035)
    try expectEqual(projected[center + 9].y, untextured[center + 9].y, accuracy: 0.001)
}

/// Narrow stripes on a front-facing plane translate an integer number of
/// pixels in each source. A tile at native focal length should resolve them.
func testNativePhotoTile() throws {
    guard MTLCreateSystemDefaultDevice() != nil else { throw VerificationSkip("Metal is unavailable") }
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let width = 1281, height = 129
    let k: [Float] = [640,640,640,64]
    func pose(_ pixels: Int) -> [Float] {
        [1,0,0,3 * Float(pixels) / k[0], 0,1,0,0, 0,0,1,0, 0,0,0,1]
    }
    let plane: [Float] = [0, 0, 3, log(5), log(5), 1, 0, 0, 0, 0.5, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 6, log(12)]
    try plane.withUnsafeBytes { try Data($0).write(to: root.appendingPathComponent("parameters.f32")) }
    try Data([0,0,0,0]).write(to: root.appendingPathComponent("view_order.u32"))
    var frames = [[String: Any]]()
    for shift in [-2,-1,1,2] {
        let name = "source-\(shift).png"
        let row = (0..<width).flatMap { x -> [UInt8] in
            let gray: UInt8 = (x + shift).isMultiple(of: 2) ? 224 : 32
            return [gray, gray, gray, 255]
        }
        let pixels = Array(repeating: row, count: height).flatMap { $0 }
        let image = try CaptureColorImage(width: width, height: height, rgba: pixels)
        try image.write(to: root.appendingPathComponent(name))
        frames.append(["name": name, "image": name, "width": width, "height": height,
                       "intrinsics": k, "camera_to_world": pose(shift), "split": "train"])
    }
    let manifest: [String: Any] = [
        "schema_version": 1, "variant": "v1", "parameter_layout": "hexels_v1_log_wxyz_20",
        "primitive_count": 1, "parameters_file": "parameters.f32",
        "view_order_file": "view_order.u32", "background": [0,0,0], "frames": frames
    ]
    try JSONSerialization.data(withJSONObject: manifest).write(to: root.appendingPathComponent("manifest.json"))
    let bundle = try SceneBundle(url: root)
    let engine = try MetalHexelTrainer(parameters: plane)
    let full = HexelCamera(width: width, height: height, intrinsics: k, cameraToWorld: pose(0))
    let tile = try full.cropped(to: ImageRegion(x: 624, y: 48, width: 33, height: 33))
    let sources = Array(frames.indices)
    let preview = try engine.renderPhotoView(camera: tile, bundle: bundle, training: sources, moving: true)
    let still = try engine.renderPhotoView(camera: tile, bundle: bundle, training: sources)
    let center = still.count / 2
    try expectGreaterThan(still[center].x - still[center+1].x, 0.60)
    try expectEqual(try engine.renderPhotoView(camera: tile, bundle: bundle, training: sources, moving: true), preview)
}
