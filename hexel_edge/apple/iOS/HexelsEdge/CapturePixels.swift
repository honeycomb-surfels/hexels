import CoreVideo
import Foundation
import HexelsMetal
import ImageIO
import simd

/// Quarter turns from ARKit's landscape-right sensor to the chosen framing.
/// Transform pixel centers, calibration and camera axes together. World points
/// and axial depth values are unchanged by a roll about the optical axis.
enum CaptureRotation: Int, Sendable, CaseIterable {
    case native, clockwise, halfTurn, counterclockwise

    func size(_ width: Int, _ height: Int) -> SIMD2<Int> {
        rawValue.isMultiple(of: 2) ? SIMD2(width, height) : SIMD2(height, width)
    }

    func index(_ x: Int, _ y: Int, _ width: Int, _ height: Int) -> Int {
        switch self {
        case .native: y * width + x
        case .clockwise: x * height + height - 1 - y
        case .halfTurn: (height - 1 - y) * width + width - 1 - x
        case .counterclockwise: (width - 1 - x) * height + y
        }
    }

    func intrinsics(_ k: SIMD4<Float>, width: Int, height: Int) -> SIMD4<Float> {
        let flippedX = Float(width - 1) - k.z, flippedY = Float(height - 1) - k.w
        switch self {
        case .native: return k
        case .clockwise: return SIMD4(k.y, k.x, flippedY, k.z)
        case .halfTurn: return SIMD4(k.x, k.y, flippedX, flippedY)
        case .counterclockwise: return SIMD4(k.y, k.x, k.w, flippedX)
        }
    }

    func cameraToWorld(_ cv: simd_float4x4) -> simd_float4x4 {
        let (right, down, forward, origin) = cv.columns
        switch self {
        case .native: return cv
        case .clockwise: return simd_float4x4(columns: (-down, right, forward, origin))
        case .halfTurn: return simd_float4x4(columns: (-right, -down, forward, origin))
        case .counterclockwise: return simd_float4x4(columns: (down, -right, forward, origin))
        }
    }
}

enum CapturePixels {
    // Decode the 709 transfer once. A 16-bit index keeps quantization below
    // one output code without two power functions per channel per pixel.
    private static let rec709ToSRGB: [UInt8] = (0...65_535).map { index in
        let encoded = Float(index) / 65_535
        let linear = encoded < 0.081 ? encoded / 4.5 : pow((encoded + 0.099) / 1.099, 1 / 0.45)
        let value = linear <= 0.0031308 ? 12.92 * linear : 1.055 * pow(linear, 1 / 2.4) - 0.055
        return UInt8((min(1, max(0, value)) * 255).rounded())
    }

    enum Issue: String {
        case dark = "Add light or turn toward a brighter surface."
        case bright = "Move out of the glare. Keep bright lights out of frame."
        case detail = "Hold still for a moment. Include a textured surface."
    }

    static func likelyMotionBlur(previous: simd_float4x4, current: simd_float4x4,
                                 interval: TimeInterval, exposure: TimeInterval,
                                 intrinsics k: SIMD4<Float>, size: SIMD2<Int>, longEdge: Int,
                                 points: [SIMD3<Float>]) -> Bool {
        guard (1.0 / 240...0.1).contains(interval), exposure > 0, exposure <= 0.1,
              min(size.x, size.y, longEdge) > 0, k.x > 0, k.y > 0, points.count >= 8 else { return false }
        let before = previous.inverse, now = current.inverse
        let focal = SIMD2(k.x, k.y), center = SIMD2(k.z, k.w)
        func project(_ p: SIMD4<Float>) -> SIMD2<Float>? {
            guard p.z >= 0.2 else { return nil }
            let pixel = focal * SIMD2(p.x, p.y) / p.z + center
            guard pixel.x >= 0, pixel.x < Float(size.x), pixel.y >= 0, pixel.y < Float(size.y) else { return nil }
            return pixel
        }
        let edge = max(size.x, size.y)
        let scale = Float(min(1, exposure / interval)) * Float(min(edge, longEdge, 1280)) / Float(edge)
        var visible = 0, blurred = 0
        let count = min(64, points.count)
        for index in 0..<count {
            let point = SIMD4(points[index * points.count / count], 1)
            guard let a = project(before * point), let b = project(now * point) else { continue }
            visible += 1
            if simd_distance(a, b) * scale > 3 { blurred += 1 }
        }
        return visible >= 8 && blurred * 2 > visible
    }

    /// Cheap preflight on the luma plane. A gradual luminance ramp has little
    /// local contrast relative to a wider neighborhood, even in a bright image.
    /// Only reject frames with almost no sharp edges. Never retain a fingerprint.
    static func issue(_ buffer: CVPixelBuffer) -> Issue? {
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        let format = CVPixelBufferGetPixelFormatType(buffer)
        let videoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        guard videoRange || format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
              CVPixelBufferGetPlaneCount(buffer) == 2, min(width, height) >= 32,
              max(width, height) <= 4096, CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let row = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        guard row >= width, let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
        let y = base.assumingMemoryBound(to: UInt8.self)
        let radius = max(1, max(width, height) / 1600)
        let margin = 3 * radius
        func edge(_ i: Int, _ offset: Int) -> Bool {
            let narrow = abs(Int(y[i + offset]) - Int(y[i - offset]))
            let wide = abs(Int(y[i + 3 * offset]) - Int(y[i - 3 * offset]))
            return narrow >= 14 && 5 * narrow >= 3 * wide
        }
        var samples = 0, dark = 0, bright = 0, edges = 0
        let dx = max(1, width / 96), dy = max(1, height / 64)
        for v in stride(from: margin, to: height - margin, by: dy) {
            let start = margin + (v / dy) % dx
            for u in stride(from: start, to: width - margin, by: dx) {
                let i = v * row + u
                samples += 1
                if y[i] < (videoRange ? 32 : 18) { dark += 1 }
                if y[i] > (videoRange ? 225 : 244) { bright += 1 }
                if edge(i, radius) || edge(i, radius * row) { edges += 1 }
            }
        }
        if dark * 10 > 9 * samples { return .dark }
        if bright * 10 > 9 * samples { return .bright }
        return edges * 500 < samples ? .detail : nil
    }

    static func color(_ buffer: CVPixelBuffer, longEdge: Int, rotation: CaptureRotation = .native) throws -> CaptureColorImage {
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        guard width > 0, height > 0, width <= 4096, height <= 4096 else { throw HexelsError.resourceLimit("Camera image exceeds capture bounds") }
        let size = DevicePolicy.resizedDimensions(width: width, height: height, longEdge: longEdge)
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { throw HexelsError.invalid("Camera image is unavailable") }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let format = CVPixelBufferGetPixelFormatType(buffer)
        let full = format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        guard full || format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
              CVPixelBufferGetPlaneCount(buffer) == 2,
              let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let uvBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else {
            throw HexelsError.invalid("Unsupported AR camera pixel format; expected two-plane YCbCr")
        }
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let uvStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        let uvWidth = CVPixelBufferGetWidthOfPlane(buffer, 1), uvHeight = CVPixelBufferGetHeightOfPlane(buffer, 1)
        guard yStride >= width, uvStride >= uvWidth * 2, uvWidth > 0, uvHeight > 0 else { throw HexelsError.invalid("Invalid camera plane strides") }
        let yBytes = yBase.assumingMemoryBound(to: UInt8.self), uvBytes = uvBase.assumingMemoryBound(to: UInt8.self)
        let attachment = CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil) as? String
        let primaries = CVBufferCopyAttachment(buffer,kCVImageBufferColorPrimariesKey,nil) as? String
        let transfer = CVBufferCopyAttachment(buffer,kCVImageBufferTransferFunctionKey,nil) as? String
        let chroma = CVBufferCopyAttachment(buffer,kCVImageBufferChromaLocationTopFieldKey,nil) as? String
        guard primaries == nil || primaries == (kCVImageBufferColorPrimaries_ITU_R_709_2 as String),
              transfer == nil || transfer == (kCVImageBufferTransferFunction_sRGB as String) || transfer == (kCVImageBufferTransferFunction_ITU_R_709_2 as String) else {
            throw HexelsError.invalid("Camera wide-gamut/HDR color encoding is unsupported by this bounded sRGB capture")
        }
        let chromaOrigin: SIMD2<Float>
        if chroma == nil || chroma == (kCVImageBufferChromaLocation_Center as String) { chromaOrigin = SIMD2(0.5,0.5) }
        else if chroma == (kCVImageBufferChromaLocation_Left as String) { chromaOrigin = SIMD2(0,0.5) }
        else if chroma == (kCVImageBufferChromaLocation_TopLeft as String) { chromaOrigin = .zero }
        else if chroma == (kCVImageBufferChromaLocation_Top as String) { chromaOrigin = SIMD2(0.5,0) }
        else { throw HexelsError.invalid("Unsupported interlaced camera chroma registration") }
        let coefficients: SIMD4<Float>
        if attachment == (kCVImageBufferYCbCrMatrix_ITU_R_709_2 as String) {
            coefficients = SIMD4(1.5748, -0.187324, -0.468124, 1.8556)
        } else if attachment == nil || attachment == (kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String) {
            coefficients = SIMD4(1.402, -0.344136, -0.714136, 1.772)
        } else { throw HexelsError.invalid("Unsupported camera YCbCr color matrix") }
        let conversion = transfer == (kCVImageBufferTransferFunction_ITU_R_709_2 as String) ? rec709ToSRGB : nil
        func sample(_ bytes: UnsafePointer<UInt8>, _ stride: Int, _ w: Int, _ h: Int, _ x: Float, _ y: Float, _ channels: Int, _ channel: Int) -> Float {
            let left = Int(floor(x)), top = Int(floor(y))
            let x0 = max(0,min(w-1,left)), x1 = max(0,min(w-1,left+1))
            let y0 = max(0,min(h-1,top)), y1 = max(0,min(h-1,top+1))
            let a = x-Float(left), b = y-Float(top)
            return (1-b)*((1-a)*Float(bytes[y0*stride+x0*channels+channel])+a*Float(bytes[y0*stride+x1*channels+channel]))
                + b*((1-a)*Float(bytes[y1*stride+x0*channels+channel])+a*Float(bytes[y1*stride+x1*channels+channel]))
        }
        var rgba = [UInt8](repeating: 255, count: size.width * size.height * 4)
        for y in 0..<size.height { for x in 0..<size.width {
            let sx = (Float(x)+0.5)*Float(width)/Float(size.width)-0.5
            let sy = (Float(y)+0.5)*Float(height)/Float(size.height)-0.5
            let luma = sample(yBytes,yStride,width,height,sx,sy,1,0)
            let ux = (sx-chromaOrigin.x)*Float(uvWidth)/Float(width)
            let uy = (sy-chromaOrigin.y)*Float(uvHeight)/Float(height)
            let cb = (sample(uvBytes,uvStride,uvWidth,uvHeight,ux,uy,2,0)-128)/(full ? 255 : 224)
            let cr = (sample(uvBytes,uvStride,uvWidth,uvHeight,ux,uy,2,1)-128)/(full ? 255 : 224)
            let value = (luma-(full ? 0 : 16))/(full ? 255 : 219)
            let rgb = SIMD3(value+coefficients.x*cr, value+coefficients.y*cb+coefficients.z*cr, value+coefficients.w*cb)
            let offset = rotation.index(x, y, size.width, size.height) * 4
            for channel in 0..<3 {
                let encoded = min(1, max(0, rgb[channel]))
                if let conversion {
                    rgba[offset + channel] = conversion[Int((encoded * 65_535).rounded())]
                } else {
                    rgba[offset + channel] = UInt8((encoded * 255).rounded())
                }
            }
        } }
        let output = rotation.size(size.width, size.height)
        return try CaptureColorImage(width: output.x, height: output.y, rgba: rgba)
    }

    static func depth(_ buffer: CVPixelBuffer, confidence: CVPixelBuffer?, rotation: CaptureRotation = .native) throws -> CaptureDepthMap {
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        guard width > 0, height > 0, width <= 1024, height <= 1024,
              CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_DepthFloat32 else { throw HexelsError.invalid("Unsupported scene-depth layout") }
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { throw HexelsError.invalid("Camera depth is unavailable") }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer), CVPixelBufferGetBytesPerRow(buffer) >= width * 4 else { throw HexelsError.invalid("Invalid depth stride") }
        var meters = [Float](repeating: 0, count: width*height)
        let depthRow = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<height { for x in 0..<width {
            meters[rotation.index(x, y, width, height)] = base.loadUnaligned(fromByteOffset: y * depthRow + x * 4, as: Float.self)
        } }
        var values: [UInt8]?
        if let confidence {
            guard CVPixelBufferGetWidth(confidence) == width, CVPixelBufferGetHeight(confidence) == height,
                  CVPixelBufferGetPixelFormatType(confidence) == kCVPixelFormatType_OneComponent8 else { throw HexelsError.invalid("Depth confidence shape differs") }
            guard CVPixelBufferLockBaseAddress(confidence, .readOnly) == kCVReturnSuccess else { throw HexelsError.invalid("Depth confidence is unavailable") }
            defer { CVPixelBufferUnlockBaseAddress(confidence, .readOnly) }
            guard let data = CVPixelBufferGetBaseAddress(confidence), CVPixelBufferGetBytesPerRow(confidence) >= width else { throw HexelsError.invalid("Invalid confidence stride") }
            let row = CVPixelBufferGetBytesPerRow(confidence)
            var codes = [UInt8](repeating: 0, count: width * height)
            for y in 0..<height { for x in 0..<width {
                codes[rotation.index(x, y, width, height)] = data.load(fromByteOffset: y * row + x, as: UInt8.self)
            } }
            values = codes
        }
        let output = rotation.size(width, height)
        return try CaptureDepthMap(width: output.x, height: output.y, meters: meters, confidence: values)
    }

    /// Decode one already-oriented sRGB training image. ImageIO can subsample
    /// the JPEG before allocating a full-resolution RGB buffer.
    static func stereoView(at url: URL, camera: HexelCamera) throws -> HexelsMetal.CaptureView {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: false,
            kCGImageSourceThumbnailMaxPixelSize: min(512, max(camera.width, camera.height))
        ]
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw HexelsError.invalid("Could not read the saved camera image.")
        }
        let w = image.width, h = image.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        try rgba.withUnsafeMutableBytes { pixels in
            let format = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            guard let context = CGContext(data: pixels.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                          bytesPerRow: w * 4, space: space, bitmapInfo: format) else {
                throw HexelsError.resourceLimit("Not enough memory to prepare a depth pair.")
            }
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return try HexelsMetal.CaptureView(camera: camera.resized(width: w, height: h),
                                          color: CaptureColorImage(width: w, height: h, rgba: rgba))
    }
}
