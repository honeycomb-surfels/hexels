import Foundation
import HexelsMetal
import ImageIO
import UniformTypeIdentifiers

/// Only bundle scripts from the app. Scene data and optional, re-encoded
/// training images go in inert templates, never into executable script.
enum OfflineViewer {
    struct Textures {
        let bundle: SceneBundle
        let training: [Int]
    }

    static func write(scene: URL, resources: URL, textures: Textures? = nil) throws -> URL {
        func text(_ filename: String) throws -> String {
            try String(contentsOf: resources.appendingPathComponent(filename), encoding: .utf8)
        }
        let html = try text("index.html")
        guard let body = html.range(of: "<body>"), let end = html.range(of: "</body>"),
              body.upperBound < end.lowerBound else { throw CocoaError(.fileReadCorruptFile) }
        let size = try scene.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        // The phone exports at most 150k cells and a 4 MiB camera table.
        guard (12...17_000_000).contains(size) else { throw CocoaError(.fileReadTooLarge) }
        let payload = try Data(contentsOf: scene, options: .mappedIfSafe)
        guard payload.count == size, payload.starts(with: "HEXVIEW1".utf8) else { throw CocoaError(.fileReadCorruptFile) }
        let nonce = UUID().uuidString
        let scripts = try ["scene.js", "renderer.js", "viewer.js"].map(text).joined(separator: "\n")
        let prefix = """
        <!doctype html>
        <html lang="en">
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
        <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'nonce-\(nonce)'; style-src 'nonce-\(nonce)'; base-uri 'none'; form-action 'none'">
        <title>Hexel Edge · 3D memory</title>
        <!--
        \(try text("LICENSE"))
        -->
        <style nonce="\(nonce)">\(try text("style.css"))</style>
        \(html[body.lowerBound..<end.lowerBound])
        <template id="memory">
        """
        let suffix = """
        <script nonce="\(nonce)">
        \(scripts)
        </script></body></html>
        """
        try Task.checkCancellation()
        var page = Data(prefix.utf8)
        page.reserveCapacity(size * 4 / 3 + (textures == nil ? 100_000 : 11_500_000))
        page.append(payload.base64EncodedData())
        page.append(contentsOf: "</template>".utf8)
        if let textures { try appendPhotos(textures, to: &page) }
        page.append(contentsOf: suffix.utf8)
        try Task.checkCancellation()
        let name = textures == nil ? "Memory.html" : "Memory with photos.html"
        let destination = scene.deletingLastPathComponent().appendingPathComponent(name)
        try page.write(to: destination, options: .atomic)
        return destination
    }

    private static func appendPhotos(_ input: Textures, to page: inout Data) throws {
        let bundle = input.bundle, selected = input.training
        guard selected.count >= 4, selected.allSatisfy({
            bundle.frames.indices.contains($0) && bundle.frames[$0].split == "train"
        }) else { throw HexelsError.invalid("Photo texture needs at least four training views.") }
        // Include the opening pair even when the evenly spaced subset skips it.
        let start = try CaptureGeometry.inspectionStart(selected.map { bundle.frames[$0].camera })
        let i = min(selected.count - 2, max(0, Int(start)))
        var indices = DevicePolicy.selectTrainingIndices(selected, limit: selected.count <= 24 ? 24 : 22)
        for index in [selected[i], selected[i+1]] where !indices.contains(index) { indices.append(index) }
        page.append(contentsOf: #"<template id="textures">["#.utf8)
        var total = 0
        for (offset, index) in indices.enumerated() {
            try Task.checkCancellation()
            switch ProcessInfo.processInfo.thermalState {
            case .critical, .serious: throw HexelsError.resourceLimit("Let the device cool down before exporting photos.")
            default: break
            }
            try autoreleasepool {
                let frame = bundle.frames[index]
                let d = DevicePolicy.resizedDimensions(width: frame.width, height: frame.height, longEdge: 960)
                let pixels = try bundle.previewImage(for: frame, width: d.width, height: d.height)
                let image = try BenchmarkImages.image(pixels, width: d.width, height: d.height)
                let bytes = NSMutableData()
                guard let output = CGImageDestinationCreateWithData(bytes, UTType.jpeg.identifier as CFString, 1, nil) else {
                    throw CocoaError(.fileWriteUnknown)
                }
                // ImageIO writes new dimensions and color space, omitting source metadata.
                CGImageDestinationAddImage(output, image, [kCGImageDestinationLossyCompressionQuality: 0.84] as CFDictionary)
                guard CGImageDestinationFinalize(output) else { throw CocoaError(.fileWriteUnknown) }
                total += bytes.length
                guard total <= 8 * 1_048_576 else {
                    throw HexelsError.resourceLimit("The photo page is too large. Choose Hexels only or share a movie.")
                }
                if offset > 0 { page.append(44) }
                page.append(contentsOf: "{\"index\":\(index),\"data\":\"".utf8)
                page.append((bytes as Data).base64EncodedData())
                page.append(contentsOf: "\"}".utf8)
            }
        }
        page.append(contentsOf: "]</template>".utf8)
    }
}
