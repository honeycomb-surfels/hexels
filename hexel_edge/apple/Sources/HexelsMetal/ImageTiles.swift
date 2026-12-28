import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// A rectangle in native image coordinates, with its origin in the top left.
public struct ImageRegion: Sendable, Equatable {
    public let x: Int
    public let y: Int
    public let width: Int
    public let height: Int

    public init(x: Int, y: Int, width: Int, height: Int) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    func validate(inWidth width: Int, height: Int) throws {
        guard self.width > 0, self.height > 0, self.width <= width, self.height <= height,
              x >= 0, y >= 0, x <= width - self.width, y <= height - self.height else {
            throw HexelsError.invalid("Image crop extends outside its calibrated frame")
        }
    }

    public static func tiles(width: Int, height: Int, edge: Int = 512) throws -> [ImageRegion] {
        guard (1...4096).contains(width), (1...4096).contains(height), (64...1024).contains(edge) else {
            throw HexelsError.invalid("Tiled image dimensions or tile edge exceed supported bounds")
        }
        return stride(from: 0, to: height, by: edge).flatMap { y in
            stride(from: 0, to: width, by: edge).map { x in
                ImageRegion(x: x, y: y, width: min(edge, width - x), height: min(edge, height - y))
            }
        }
    }
}

public extension HexelCamera {
    func cropped(to region: ImageRegion) throws -> HexelCamera {
        try validate()
        try region.validate(inWidth: width, height: height)
        return HexelCamera(width: region.width, height: region.height,
            intrinsics: [intrinsics[0], intrinsics[1], intrinsics[2] - Float(region.x), intrinsics[3] - Float(region.y)],
            cameraToWorld: cameraToWorld, near: near)
    }

    func resized(width newWidth: Int, height newHeight: Int) throws -> HexelCamera {
        try validate()
        let k = try CaptureGeometry.resizedIntrinsics(SIMD4(intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3]),
            from: SIMD2(width, height), to: SIMD2(newWidth, newHeight))
        return HexelCamera(width: newWidth, height: newHeight, intrinsics: [k.x, k.y, k.z, k.w],
            cameraToWorld: cameraToWorld, near: near)
    }
}

public extension CaptureColorImage {
    /// ImageIO inputs and captured camera pixels use premultiplied encoded sRGB.
    func trainingPixels(in region: ImageRegion, background: SIMD3<Float>) throws -> [SIMD4<Float>] {
        try region.validate(inWidth: width, height: height)
        return (0..<(region.width * region.height)).map { index in
            let offset = ((region.y + index / region.width) * width + region.x + index % region.width) * 4
            let alpha = Float(rgba[offset + 3]) / 255
            return SIMD4(Float(rgba[offset]) / 255 + (1 - alpha) * background.x,
                         Float(rgba[offset + 1]) / 255 + (1 - alpha) * background.y,
                         Float(rgba[offset + 2]) / 255 + (1 - alpha) * background.z, 1)
        }
    }

    func write(to url: URL, jpegQuality: Double? = nil) throws {
        let format = jpegQuality == nil ? UTType.png : UTType.jpeg
        var properties: [CFString: Any] = [kCGImagePropertyOrientation: 1]
        if let jpegQuality { properties[kCGImageDestinationLossyCompressionQuality] = jpegQuality }
        guard let color = CGColorSpace(name: CGColorSpace.sRGB),
              let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4, space: color,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, format.identifier as CFString, 1, nil) else {
            throw HexelsError.invalid("Cannot create the image export")
        }
        CGImageDestinationAddImage(destination, image, properties as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { throw HexelsError.invalid("Cannot save the image export") }
    }
}

public extension MetalHexelTrainer {
    /// Keeps only one tile of Float32 pixels and one full RGBA8 image in memory.
    /// Optional MSE uses the raw float render, before encoding the output.
    func renderTiled(camera: HexelCamera, background: SIMD3<Float>, target: CaptureColorImage? = nil,
                     tileEdge: Int = 512, clampForScoring: Bool = false,
                     photos: (bundle: SceneBundle, training: [Int])? = nil,
                     exposure: Float = 1, viewDependent: Bool = false,
                     check: () throws -> Void = {}) throws -> (image: CaptureColorImage, rgbMSE: Double?) {
        try camera.validate()
        guard (0.25...4).contains(exposure), photos == nil || exposure == 1 else {
            throw HexelsError.invalid("Photo rendering manages its own exposure. Use a standalone gain between 0.25 and 4.")
        }
        guard target == nil || (target!.width == camera.width && target!.height == camera.height) else {
            throw HexelsError.invalid("Tiled evaluation target dimensions differ from the camera")
        }
        let tiles = try ImageRegion.tiles(width: camera.width, height: camera.height, edge: tileEdge)
        var bytes = [UInt8](repeating: 255, count: camera.width * camera.height * 4)
        var squared = 0.0
        for region in tiles {
            try check()
            try autoreleasepool {
                let tile = try camera.cropped(to: region)
                let pixels: [SIMD4<Float>]
                if let photos {
                    pixels = try renderPhotoView(camera: tile, bundle: photos.bundle, training: photos.training)
                } else {
                    pixels = try render(camera: tile, background: background, exposure: exposure, viewDependent: viewDependent)
                }
                let reference = try target?.trainingPixels(in: region, background: background)
                for (index, pixel) in pixels.enumerated() {
                    let offset = ((region.y + index / region.width) * camera.width + region.x + index % region.width) * 4
                    for channel in 0..<3 {
                        let value = pixel[channel]
                        guard value.isFinite else { throw HexelsError.gpu("Tiled render contains an invalid pixel") }
                        bytes[offset + channel] = UInt8((min(1, max(0, value)) * 255).rounded())
                    }
                    if let reference {
                        for channel in 0..<3 {
                            let prediction = clampForScoring ? min(1, max(0, pixel[channel])) : pixel[channel]
                            let difference = Double(prediction) - Double(reference[index][channel])
                            squared += difference * difference
                        }
                    }
                }
            }
        }
        try check()
        return (try CaptureColorImage(width: camera.width, height: camera.height, rgba: bytes),
                target == nil ? nil : squared / Double(camera.width * camera.height * 3))
    }
}
